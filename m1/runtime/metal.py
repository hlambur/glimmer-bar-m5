"""M1 Max packed 4-bit projections. The on-disk Meta weights are unchanged."""

import os
from pathlib import Path

import mlx.core as mx

# Each lane reads four adjacent words, one per 8-channel strip in a 32x32 tile.
_pack = mx.fast.metal_kernel(
    "pack4",
    ["p"],
    ["w"],
    source="""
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
""",
)

_verify = mx.fast.metal_kernel(
    "m1_project",
    ["X", "w", "so", "S", "R"],
    ["Y"],
    header="#include <metal_simdgroup_matrix>\n#define LIFT 1\n",
    source="""
    uint tid=thread_position_in_grid.x, lane=thread_index_in_simdgroup;
    uint slice=thread_position_in_grid.z;
    uint G=K/256, base=thread_position_in_grid.y*8*ROWS;
    auto x=X+base*K; auto xs=R+base; auto sums=S+base*G;
    auto meta=reinterpret_cast<device const half2 *>(so);
    // Only eight-row verification is partitioned. Do not specialize
    // every prompt length and pay the Metal compiler again at each size.
    auto out=Y+(base+slice*8)*N;
"""
    + Path(__file__).with_name("m1.metal").read_text(),
)


def pack(p, scale, offset):
    n, stride = p.shape
    assert n % 64 == 0 and stride % 128 == 0
    (w,) = _pack(
        inputs=[p],
        output_shapes=[(n, stride // 4)],
        output_dtypes=[mx.uint32],
        grid=(p.size // 4, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return w, mx.stack([scale.T, offset.T], axis=-1)


# One threadgroup per token. Each SIMD group sums the 256 codes it writes.
_quantize = mx.fast.metal_kernel(
    "quantize8",
    ["x"],
    ["q", "scale", "sums"],
    source="""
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
            // Each 8x8 fragment is contiguous for the projection shader.
            if (TILED) {
                uint tile = (row/8*G+b*T+sg)*8+j;
                q[((tile*4+lane/8)*8+row%8)*8+lane%8] = half(v);
            } else {
                q[(g*8+j)*32+lane] = half(v);
            }
            sum += v;
        }
        sum = simd_sum(sum);
        if (!lane) sums[g] = sum;
    }
""",
)


SPLIT = int(os.getenv("BAR_SPLIT", "1"))
DRAFT_SPLIT = int(os.getenv("BAR_DRAFT_SPLIT", "0"))
STRIPS = int(os.getenv("BAR_STRIPS", "8"))
if STRIPS not in (4, 8):
    raise ValueError("M1 strips must be 4 or 8")


def target_tiles(rows):
    # A pair of eight-row fragments uses the same prepacked path as
    # narrow verification. Larger batches prefer shared 32- or 24-row tiles.
    if rows == 16:
        return 1
    return next(t for t in (4, 3, 2, 1) if rows % (8 * t) == 0)


def linear(x, weights, *, draft=False, swiglu=False):
    w, so = weights
    m, k = x.shape
    n = w.shape[0]
    if m % 8:
        x = mx.pad(x, [(0, -m % 8), (0, 0)])
    rows = x.shape[0]
    tiles = 2 if draft and rows == 16 else target_tiles(rows)
    # Two or more full 32-row tiles amortize a separate dispatch for the
    # tail when it would otherwise force the whole batch down to 8 or 16.
    if not draft and rows > 64 and tiles <= 2:
        parts = mx.split(x, [rows // 32 * 32], axis=0)
        return mx.concatenate([linear(t, weights, swiglu=swiglu) for t in parts])[:m]
    tiled = tiles in (1, 4) and not draft
    if draft:
        x, scale = x.astype(mx.float16), mx.ones((rows, 1))
        sums = x.astype(mx.float32).reshape(rows, -1, 256).sum(axis=-1)
    else:
        if swiglu:
            k //= 2
        # 26 SIMD groups cover 6,656 channels in one pass and 19,968 in three.
        threads = min(26, k // 256) * 32
        x, scale, sums = _quantize(
            inputs=[x],
            template=[("G", k // 256), ("T", threads // 32), ("GLU", swiglu), ("TILED", tiled)],
            output_shapes=[(rows, k), (rows, 1), (rows, k // 256)],
            output_dtypes=[mx.float16, mx.float32, mx.float32],
            grid=(rows * threads, 1, 1),
            threadgroup=(threads, 1, 1),
        )
    # Eight output strips amortize activation loads. Parallelize long input
    # dimensions only for narrow batches. Wider batches fill the GPU already.
    strips, splits = (STRIPS if not draft and tiles == 1 else 4), 1
    if rows == 8 and (not draft or DRAFT_SPLIT):
        strips = STRIPS
        if (DRAFT_SPLIT if draft else SPLIT) and n < 65536:
            splits = min(k // 256, 8 if k >= 19968 else 2)
    (y,) = _verify(
        inputs=[x, w, so, sums, scale],
        template=[
            ("K", k),
            ("N", n),
            ("STRIPS", strips),
            ("ROWS", tiles),
            ("TILED", tiled),
            ("NS", splits),
        ],
        output_shapes=[(splits, rows, n)],
        output_dtypes=[mx.float32],
        grid=(n * 4 // strips, rows // (8 * tiles), splits),
        threadgroup=(64, 1, 1),
    )
    return (y[0] if splits == 1 else y.sum(axis=0))[:m]
