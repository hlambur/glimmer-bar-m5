"""Glimmer projections using the original 4-bit values, offsets and scales."""
from pathlib import Path
import os

import mlx.core as mx

# Each lane reads four adjacent words, one per 8-channel strip in a 32x32 tile.
_pack = mx.fast.metal_kernel("pack4", ["p"], ["w"], source="""
    uint i = thread_position_in_grid.x, lane = i/4 % 32, stride = p_shape[1];
    uint r = ((lane>>2)&4) | ((lane>>1)&3), c = ((lane>>1)&4) | ((lane&1)<<1);
    uint row = (i / (stride*8)) * 32 + (i%4) * 8 + c;
    uint pos = row * stride + (i/128) % (stride/16) * 16 + r/2;
    uint word = 0;
    for (uint j = 0; j < 4; j++) {
        uint pair = uint(p[pos+4*j]) | (uint(p[pos+stride+4*j]) << 16);
        word |= ((pair >> (4*(r%2))) & 0x000f000f) << (4*j);
    }
    w[i] = word;
""")

_verify = mx.fast.metal_kernel("project8", ["X", "w", "so", "S", "R"], ["Y"],
    header="#include <metal_simdgroup_matrix>\n#define LIFT 1\n",
    source="""
    uint tid=thread_position_in_grid.x, lane=thread_index_in_simdgroup;
    uint G=K/256, base=thread_position_in_grid.y*8*ROWS;
    auto x=X+base*K; auto xs=R+base; auto sums=S+base*G;
    auto meta=reinterpret_cast<device const half2 *>(so);
    auto out=Y+base*N;
""" + Path(__file__).with_name("verify.metal").read_text())


MODE = os.getenv("BAR_PROJECTION", "native")
GROUP = int(os.getenv("BAR_GROUP", "128"))
SKIP_SUMS = os.getenv("BAR_SKIP_SUMS", "0") == "1"
I8_SHORT = os.getenv("BAR_I8_SHORT","auto")
I8_LONG = os.getenv("BAR_I8_LONG","auto")
I8_DRAFT = int(os.getenv("BAR_I8_DRAFT","0"))
REF_DRAFT = os.getenv("BAR_REF_DRAFT","0") == "1"
if REF_DRAFT and (MODE != "i8" or I8_DRAFT):
    raise ValueError("Reference draft requires the i8 target with BAR_I8_DRAFT=0")
if I8_DRAFT not in range(8):
    raise ValueError("BAR_I8_DRAFT must be a bit mask from 0 through 7")
if MODE not in ("metal", "native", "dual", "i8") or GROUP not in (64, 128):
    raise ValueError("Unsupported projection mode or group size")

if MODE == "i8":
    import projection_metal as integer

def pack(p, scale, offset, *, draft=False, shared=False):
    n, stride = p.shape
    assert n % 64 == 0 and stride % 128 == 0
    # The optional assistant-only experiment changes intermediate rounding,
    # never the weights. The target still evaluates every proposed output.
    draft_integer = draft and (I8_DRAFT & (4 if stride*2 == 33280 else 2))
    if MODE == "i8" and (not draft or draft_integer):
        # A single cooperative register layout serves both bulk prefill and
        # narrow verification. Only the shared vocabulary output also needs
        # a native matrix for the assistant's unquantized FP16 activations.
        blocks = integer.pack(p,scale,offset,layout="reg")
        if not shared or I8_DRAFT & 1:
            return blocks
    # Preserve all original INT4 codes. MLX affine kernels take two (or four)
    # identical groups per trained 256-channel group and a pre-scaled offset.
    if MODE != "metal" and not REF_DRAFT:
        copies = 256 // GROUP
        native = (mx.contiguous(p).view(mx.uint32),
                  mx.repeat(scale, copies, axis=1),
                  mx.repeat(scale * offset, copies, axis=1))
        if MODE == "native":
            return native
        if MODE == "i8":
            return native if draft else (*blocks,*native)
    w, = _pack(inputs=[p], output_shapes=[(n, stride//4)], output_dtypes=[mx.uint32],
               grid=(p.size//4, 1, 1), threadgroup=(256, 1, 1))
    custom = w, mx.stack([scale.T, offset.T], axis=-1)
    if REF_DRAFT:
        # The vocabulary projection is shared. The target consumes the first
        # pair of arrays and the original assistant consumes the final pair.
        return custom if draft else (*blocks,*custom)
    return custom if MODE == "metal" else (*custom, *native)


# One threadgroup per token. Each SIMD group sums the 256 codes it writes.
_quantize = mx.fast.metal_kernel("quantize8", ["x"], ["q", "scale", "sums"], source="""
    uint row = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup, sg = tid/32;
    threadgroup float peaks[T];
    float peak = 0;
    // Keep a lane's values through the peak reduction, including fused SwiGLU.
    x += row*G*256*(GLU ? 2 : 1);
    constexpr uint B = (G+T-1)/T;
    float a[B][8];
    #pragma unroll
    for (uint b = 0; b < B; b++) if (b*T+sg < G) {
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            uint i = (b*T+sg)*256+j*32+lane;
            float v = x[i];
            if (GLU) {
                float s = 1 / (1 + metal::precise::exp(abs(v)));
                v = ((v < 0) ? s : 1-s) * v * x[i+G*256];
            }
            a[b][j] = v;
            peak = max(peak, abs(v));
        }
    }
    peak = simd_max(peak);
    if (!lane) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = float(half(max(simd_max(peaks[lane%T])/127.f, 0x1p-24f)));
    if (!tid) scale[row] = s;
    #pragma unroll
    for (uint b = 0; b < B; b++) if (b*T+sg < G) {
        uint g = row*G+b*T+sg;
        float sum = 0;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            float v = clamp(rint(a[b][j]/s), -127.f, 127.f);
            // Write contiguous 8x32 tiles directly for large prompt batches.
            uint i = TILED ? ((row/8*G+b*T+sg)*8+j)*8+row%8 : g*8+j;
            q[i*32+lane] = half(v);
            if (WRITE_SUMS) sum += v;
        }
        if (WRITE_SUMS) {
            sum = simd_sum(sum);
            if (!lane) sums[g] = sum;
        }
    }
""")


def linear(x, weights, *, draft=False, swiglu=False):
    m, k = x.shape
    if MODE == "i8" and (not draft or (not REF_DRAFT and len(weights)==2)):
        if draft:
            x = x.astype(mx.float32)
        n = weights[0].shape[0]
        if m <= 16:
            mode = I8_SHORT
            if mode == "auto":
                mode = "r4" if n >= 32768 else "u2"
        else:
            mode = I8_LONG
            if mode == "auto":
                mode = "rx2" if n >= 32768 and m >= 128 else "r2x2"
            if mode in ("joint","j4x2","j8x4"):
                import projection_joint
                if mode == "joint":
                    wm = 2 if m <= 32 else 8 if swiglu and m >= 256 else 4
                else:
                    wm = 4 if mode == "j4x2" else 8
                return projection_joint.linear(x,weights[:2],swiglu=swiglu,wm=wm,steps=wm//2)
        if mode in ("rx2","r2x2","r4x2","rx4"):
            return integer.linear(x,weights[:2],swiglu=swiglu,
                    wk={"r2x2":2,"r4x2":4}.get(mode,1),mr=4 if mode == "rx4" else 2)
        if mode in ("r1","r2","r4","r8","r16","u1","u2","u4"):
            return integer.linear(x,weights[:2],swiglu=swiglu,wk=int(mode[1:]),prefetch=mode[0]=="u")
        raise ValueError("Invalid integer tile")
    if (MODE in ("native","i8") and not REF_DRAFT) or (MODE == "dual" and m >= 32):
        if draft:
            x = x.astype(mx.float16)
        else:
            if swiglu:
                k //= 2
            threads = min(26, k//256)*32
            x, scale, _ = _quantize(
                inputs=[x], template=[("G", k//256), ("T", threads//32), ("GLU", swiglu), ("TILED", False), ("WRITE_SUMS", not SKIP_SUMS)],
                output_shapes=[(m, k), (m, 1), (1,) if SKIP_SUMS else (m, k//256)],
                output_dtypes=[mx.float16, mx.float32, mx.float32],
                grid=(m*threads, 1, 1), threadgroup=(threads, 1, 1))
        y = mx.quantized_matmul(x, *weights[-3:], bits=4, group_size=GROUP).astype(mx.float32)
        return y if draft else y * scale
    w, so = weights[-2:] if REF_DRAFT else weights[:2]
    n = w.shape[0]
    if m % 8:
        x = mx.pad(x, [(0, -m % 8), (0, 0)])
    rows = x.shape[0]
    tiles = next(t for t in (4, 3, 2, 1) if rows % (8*t) == 0)
    tiled = tiles == 4 and not draft
    if draft:
        x, scale = x.astype(mx.float16), mx.ones((rows, 1))
        sums = x.astype(mx.float32).reshape(rows, -1, 256).sum(axis=-1)
    else:
        if swiglu:
            k //= 2
        # 26 SIMD groups cover 6,656 channels in one pass and 19,968 in three.
        threads = min(26, k//256)*32
        x, scale, sums = _quantize(
            inputs=[x], template=[("G", k//256), ("T", threads//32), ("GLU", swiglu), ("TILED", tiled), ("WRITE_SUMS", True)],
            output_shapes=[(rows, k), (rows, 1), (rows, k//256)],
            output_dtypes=[mx.float16, mx.float32, mx.float32],
            grid=(rows*threads, 1, 1), threadgroup=(threads, 1, 1))
    y, = _verify(inputs=[x, w, so, sums, scale],
                 template=[("K", k), ("N", n), ("STRIPS", 4), ("ROWS", tiles), ("TILED", tiled)],
                 output_shapes=[(rows, n)], output_dtypes=[mx.float32],
                 grid=(n, rows//(8*tiles), 1), threadgroup=(64, 1, 1))
    return y[:m]
