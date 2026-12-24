"""Experimental M5 NAX projections for the Glimmer target model only.

For each original 256-channel group, compute
    s_w * (int32_dot(q_x, unsigned_int4_w) + o_w * sum(q_x))
and apply the activation's FP16-rounded row scale after accumulation in FP32.
No weight rounding, clipping, recentering or expansion is needed on disk.

The MPP descriptors and lane coordinates follow Apple MLX 0.33's
quantized_nax.h and steel/attn/nax.h. The register path additionally measures
the compiler's right-hand integer cooperative-tensor order once per process.
All layouts retain two INT4 codes per byte. Use one layout at deployment.
"""
from functools import lru_cache

import numpy as np


@lru_cache(None)
def _mlx():
    # Keep the CPU layout test entirely independent of Metal initialization.
    import mlx.core as mx
    return mx


_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define GL_UNROLL _Pragma("clang loop unroll(full)")
"""


@lru_cache(None)
def _quantizer():
    # Match the target's peak, SwiGLU and rounding operations. Swizzle each
    # 8-channel strip into even then odd bytes to load a cooperative A fragment
    # with one uint2 read. No transpose or sums pass over the activation.
    return _mlx().fast.metal_kernel("glimmer_i8_rows", ["x"], ["Q", "Scale", "Sums"],
        source="""
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, sg = tid/32;
    threadgroup float peaks[T];
    constexpr uint B = (G+T-1)/T;
    float reg[B][8];
    float peak = 0;
    x += row*G*256*(GLU ? 2 : 1);
    #pragma unroll
    for (uint b=0; b<B; b++) if (b*T+sg<G) {
        #pragma unroll
        for (uint j=0; j<8; j++) {
            uint i = (b*T+sg)*256 + j*32 + lane;
            float v = x[i];
            if (GLU) {
                float s = 1 / (1 + metal::precise::exp(abs(v)));
                v = ((v < 0) ? s : 1-s) * v * x[i+G*256];
            }
            reg[b][j] = v;
            peak = max(peak,abs(v));
        }
    }
    peak = simd_max(peak);
    if (lane == 0) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = float(half(max(simd_max(peaks[lane%T])/127.f, 0x1p-24f)));
    if (tid == 0) Scale[row] = s;
    const uint dst = (lane & 24) + ((lane & 7) >> 1) + 4*(lane & 1);
    #pragma unroll
    for (uint b=0; b<B; b++) if (b*T+sg<G) {
        uint g = row*G + b*T + sg;
        float total = 0;
        #pragma unroll
        for (uint j=0; j<8; j++) {
            float v = clamp(rint(reg[b][j]/s), -127.f, 127.f);
            Q[g*256+j*32+dst] = int8_t(v);
            total += v;
        }
        total = simd_sum(total);
        if (lane == 0) Sums[g] = total;
    }
    """)


def quantize(x, swiglu=False):
    """Return swizzled INT8 codes, row scales and per-256 activation sums."""
    mx = _mlx()
    m, width = x.shape
    k = width // (2 if swiglu else 1)
    if m <= 0 or k <= 0 or k % 256 or width != k * (2 if swiglu else 1):
        raise ValueError("Expected non-empty [M, K] or [M, 2K], K divisible by 256")
    g = k // 256
    t = min(26, g)
    return _quantizer()(
        inputs=[x], template=[("G",g), ("T",t), ("GLU",swiglu)],
        output_shapes=[(m,k), (m,1), (m,g)],
        output_dtypes=[mx.int8, mx.float32, mx.float32],
        grid=(m*t*32,1,1), threadgroup=(t*32,1,1))


_COORD = """
    const int lane = thread_index_in_simdgroup;
    const int fm = ((lane>>2)&4) | ((lane>>1)&3);
    const int fn = (((lane>>2)&2) | (lane&1))*4;
"""

_MMA = """
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t,int8_t,int>();
"""

_REG = """
    auto b = op.template get_right_input_cooperative_tensor<int8_t,int8_t,int>();
    using rhs_t = metal::remove_addrspace_t<decltype(b)>;
"""

_STAGE = """
    // Alternate two buffers. Every reuse follows the next buffer's barrier.
    constexpr int LD = 32*STEPS + 16;
    threadgroup int8_t ws[2*BN*LD] __attribute__((aligned(16)));
    using rhs_ext = extents<int, 32, BN>;
    using rhs_t = tensor<threadgroup int8_t, rhs_ext, tensor_inline>;
"""

_C = """
    auto C = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>,rhs_t,int>();
"""


def _address_table(probe, k):
    """Map each register element to the corresponding source byte and shift."""
    p = np.asarray(probe, dtype=np.int64)
    if p.shape != (2,32,32):
        raise ValueError("Expected a 32x32 MPP probe")
    # p[0,K,N] = SIMD lane, p[1,K,N] = B register slot.
    if np.any(p < 0) or np.any(p >= 32):
        raise ValueError("Unexpected MPP integer register indices")
    dest = 32*p[0] + p[1]
    if np.unique(dest).size != 1024:
        raise ValueError("MPP register probe did not yield a bijection")
    kk, nn = np.indices((32,32))
    # The A fragment assigns channels 0,2,..30 to slots 0..15, then odds.
    address = nn*(k//2) + kk%16
    table = np.empty(1024,dtype=np.uint32)
    table[dest] = (address<<3) | (4*(kk//16))
    return table.reshape(32,32)


def _pack_mode(addr):
    """Use aligned words whenever the probed slot order permits it."""
    words = addr.reshape(-1,4)
    first = words[:,:1]
    if np.any(first&24) or np.any(words != first+np.arange(4,dtype=np.uint32)*8):
        return 0  # arbitrary byte/nibble permutation
    halves = addr.reshape(-1,2,16)
    if not np.any(halves[:,0]&7) and np.array_equal(halves[:,0]+4,halves[:,1]):
        return 2  # complete words, including the original nibble order
    return 1  # aligned low and high nibble streams


@lru_cache(None)
def _register_probe():
    """Read the integer right operand slot mapping with two half identities.

    Each matmul emits its source lane or slot number as an integer. This avoids
    guessing the ordering of 8-bit fragments from half-precision examples.
    """
    mx = _mlx()
    kernel = mx.fast.metal_kernel("glimmer_i8_probe", ["Seed"], ["Map"],
        header=_HEADER, source=_COORD + _MMA + _REG + _C + """
    const int part = threadgroup_position_in_grid.x;
    GL_UNROLL
    for (int i=0; i<16; ++i) {
        const int r = 16*(part&1) + fm + 8*((i/4)&1);
        const int k = fn + i%4 + 16*(i/8);
        a[i] = int8_t(r==k);
    }
    GL_UNROLL
    for (int i=0; i<BN/2; ++i) C[i] = 0;
    GL_UNROLL
    for (int i=0; i<BN; ++i) b[i] = int8_t((part<2 ? lane : i) + Seed[0]);
    op.run(a,b,C);
    GL_UNROLL
    for (int i=0; i<BN/2; ++i) {
        const int r = fm + 8*((i/4)&1);
        const int n = fn + i%4 + 16*(i/8);
        Map[(part*16+r)*BN+n] = C[i];
    }
    """)
    out, = kernel(inputs=[mx.zeros((1,),dtype=mx.int32)],
                  template=[("BN",32)], output_shapes=[(2,32,32)], output_dtypes=[mx.int32],
                  grid=(4*32,1,1),threadgroup=(32,1,1))
    return np.array(out)


@lru_cache(None)
def _pack_kernel():
    # A thread emits 16 bytes for one SIMD lane of a 32x32 tile.
    return _mlx().fast.metal_kernel("glimmer_i4_mpp_pack", ["Raw","Addr"], ["P"],
        source="""
    const uint i = thread_position_in_grid.x;
    const uint lane = i%32;
    const uint tile = i/32;
    const uint n0 = (tile/(K/32))*32;
    const uint k0 = (tile%(K/32))*16;
    const device uint8_t* p = Raw+n0*(K/2)+k0;
    Addr += lane*32;
    uint4 words = 0;
    if constexpr (MODE==0) {
        #pragma unroll
        for (int j=0; j<16; ++j) {
            uint a = Addr[j], b = Addr[j+16];
            uint lo = (p[a>>3]>>(a&7)) & 15;
            uint hi = (p[b>>3]>>(b&7)) & 15;
            words[j/4] |= (lo | (hi<<4)) << (8*(j%4));
        }
    } else {
        const auto src = reinterpret_cast<const device uint*>(p);
        #pragma unroll
        for (int j=0; j<4; ++j) {
            uint a = Addr[4*j];
            if constexpr (MODE==2) {
                words[j] = src[a>>5];
            } else {
                uint b = Addr[4*j+16];
                uint lo = (src[a>>5]>>(a&7)) & 0x0f0f0f0fu;
                uint hi = (src[b>>5]>>(b&7)) & 0x0f0f0f0fu;
                words[j] = lo | (hi<<4);
            }
        }
    }
    reinterpret_cast<device uint4*>(P)[i] = words;
    """)


def pack(packed, scale, offset, layout="reg"):
    """Pack once when weights are loaded. Scale and offset keep their FP16 bits."""
    mx = _mlx()
    n, stride = packed.shape
    k = 2*stride
    if (n%64 or k%256 or scale.shape != (n,k//256) or offset.shape != scale.shape
            or packed.dtype != mx.uint8 or scale.dtype != mx.float16
            or offset.dtype != mx.float16):
        raise ValueError("Expected uint8 [N,K/2] and two FP16 [N,K/256] tensors")
    if layout == "reg":
        tn = 32
        addr = _address_table(_register_probe(),k)
        w, = _pack_kernel()(inputs=[packed,mx.array(addr)],
            template=[("K",k),("MODE",_pack_mode(addr))],
            output_shapes=[(n,k//8)], output_dtypes=[mx.uint32],
            grid=(n*k//32,1,1), threadgroup=(128,1,1))
    elif layout == "stage":
        tn = 64
        words = mx.contiguous(packed).view(mx.uint32)
        w = mx.contiguous(words.reshape(n//tn,tn,k//32,4).transpose(0,2,1,3))
        w = w.reshape(n,k//8)
    else:
        raise ValueError("layout must be reg or stage")
    meta = mx.stack([scale,offset],axis=-1)
    meta = mx.contiguous(meta.reshape(n//tn,tn,k//256,2).transpose(0,2,1,3))
    return w,meta


_PRE = """
    const int m = Q_shape[0];
    constexpr int G = K/256;
    constexpr int E = BN/2;
    const int sg = simdgroup_index_in_threadgroup;
    const int tid = thread_index_in_threadgroup;
    const int tile = threadgroup_position_in_grid.x;
    const int n0 = tile*BN;
    const int m0 = (threadgroup_position_in_grid.y*WM + sg/WK)*16*MR;
    const int split = sg%WK;
    const auto raw = reinterpret_cast<const device uint4*>(Packed) + tile*(K/32)*BN;
    const auto so = reinterpret_cast<const device half2*>(Meta) + tile*G*BN;
    float acc[MR*E] = {};
"""

_LOAD_REG = """
        const uint4 words = raw[(g*8+step)*BN + lane];
        const uint4 lo = words & 0x0f0f0f0fu;
        const uint4 hi = (words >> 4) & 0x0f0f0f0fu;
        GL_UNROLL
        for (int j=0; j<4; ++j) {
            char4 l = as_type<char4>(lo[j]);
            char4 h = as_type<char4>(hi[j]);
            GL_UNROLL
            for (int i=0; i<4; ++i) {
                b[4*j+i] = l[i];
                b[16+4*j+i] = h[i];
            }
        }
"""

_LOAD_STAGE = """
        threadgroup int8_t* buf = ws + ((step/STEPS)&1)*BN*LD;
        GL_UNROLL
        for (int z=0; z<READS; ++z) {
            const int t = tid+z*32*WM;
            if (t>=STEPS*BN) continue;
            const uint4 words = SOURCE_WORDS;
            const uint4 lo = words & 0x0f0f0f0fu;
            const uint4 hi = (words >> 4) & 0x0f0f0f0fu;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                buf + (t%BN)*LD + (t/BN)*32);
            // A's four 8-channel lane strips put all 16 even channels
            // before all 16 odd channels in the K dimension of the MMA.
            dst[0] = lo;
            dst[1] = hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_STAGE_PENDING = """
    uint4 pending[READS];
    GL_UNROLL
    for (int z=0; z<READS; ++z) {
        const int t = tid+z*32*WM;
        if (t<STEPS*BN) pending[z] = raw[t];
    }
"""

_STAGE_PREFETCH = """
        // Begin the next tile's device reads before this tile's MMA.
        const int next_chunk = g*8+step+STEPS;
        GL_UNROLL
        for (int z=0; z<READS; ++z) {
            const int t = tid+z*32*WM;
            if (next_chunk<G*8 && t<STEPS*BN)
                pending[z] = raw[next_chunk*BN+t];
        }
"""

_ACTIVATE = """
            GL_UNROLL
            for (int r=0; r<2; ++r) {
                const int row = min(m0+16*IM+fm+8*r,m-1);
                const auto src = reinterpret_cast<const device uint2*>(
                    Q + row*K + g*256 + (step+s)*32 + 2*fn);
                const uint2 pair = *src;
                char4 lo_a = as_type<char4>(pair.x);
                char4 hi_a = as_type<char4>(pair.y);
                GL_UNROLL
                for (int j=0; j<4; ++j) {
                    a[4*r+j] = lo_a[j];
                    a[8+4*r+j] = hi_a[j];
                }
            }
            op.run(a,b,C);
"""

_DEQUANT = """
        {
            float sum[2];
            GL_UNROLL
            for (int r=0; r<2; ++r)
                sum[r] = Sums[min(m0+IM*16+fm+8*r,m-1)*G+g];
            GL_UNROLL
            for (int f=0; f<BN/16; ++f) {
                GL_UNROLL
                for (int i=0; i<4; ++i) {
                    float2 p = float2(so[g*BN+f*16+fn+i]);
                    GL_UNROLL
                    for (int r=0; r<2; ++r) {
                        const int e = 8*f+4*r+i;
                        const float t = fma(p.y,sum[r],float(C[e]));
                        acc[IM*E+e] = fma(t,p.x,acc[IM*E+e]);
                    }
                }
            }
        }
"""

_REDUCE = """
    constexpr int PITCH = E*MR;
    threadgroup float partial[(WK-1)*PITCH*32];
    if (split != 0) {
        GL_UNROLL
        for (int e=0; e<PITCH; ++e)
            partial[((split-1)*PITCH+e)*32+lane] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (split != 0) return;
    for (int i=0; i<WK-1; ++i) {
        GL_UNROLL
        for (int e=0; e<PITCH; ++e)
            acc[e] += partial[(i*PITCH+e)*32+lane];
    }
"""

_STORE = """
    GL_UNROLL
    for (int im=0; im<MR; ++im) {
        GL_UNROLL
        for (int r=0; r<2; ++r) {
            const int row = m0+im*16+fm+8*r;
            if (row<m) {
                const float xs = Scale[row];
                GL_UNROLL
                for (int f=0; f<BN/16; ++f) {
                    float4 y;
                    GL_UNROLL
                    for (int i=0; i<4; ++i)
                        y[i] = acc[im*E+8*f+4*r+i]*xs;
                    *reinterpret_cast<device float4*>(Y+row*N+n0+16*f+fn) = y;
                }
            }
        }
    }
"""


def _body(stage, reduce, mr, prefetch=False):
    # Generate each C declaration explicitly. MPP cooperative tensors are
    # opaque types, and storing them in indexable arrays can spill registers.
    def copies(text):
        return "".join(text.replace("IM",str(i)).replace("C[",f"c{i}[")
                        .replace(" C =",f" c{i} =").replace(",C);",f",c{i});")
                       for i in range(mr))
    body = _COORD + _PRE + _MMA + (_STAGE if stage else _REG) + copies(_C)
    if stage:
        body += "    constexpr int READS = (STEPS*BN+32*WM-1)/(32*WM);\n"
        if prefetch:
            body += _STAGE_PENDING
    body += "\n    for (int g=split; g<G; g+=WK) {\n"
    body += copies("        GL_UNROLL\n        for (int i=0; i<E; ++i) C[i]=0;\n")
    if prefetch and not stage:
        # Expose the eight independent register reads to the compiler.
        body += "        GL_UNROLL\n"
    body += "        for (int step=0; step<8; step+=STEPS) {\n"
    if stage:
        words = "pending[z]" if prefetch else "raw[(g*8+step)*BN+t]"
        body += _LOAD_STAGE.replace("SOURCE_WORDS",words)
        if prefetch:
            body += _STAGE_PREFETCH
    else:
        body += _LOAD_REG
    body += "        GL_UNROLL\n        for (int s=0; s<STEPS; ++s) {\n"
    if stage:
        body += "            rhs_t b(buf + 32*s,rhs_ext(),array<int,2>{1,LD});\n"
    body += copies(_ACTIVATE) + "\n        }\n        }\n"
    body += copies(_DEQUANT) + "\n    }\n"
    return body + (_REDUCE if reduce else "") + _STORE


@lru_cache(None)
def _project_kernel(stage, reduce, mr, prefetch):
    return _mlx().fast.metal_kernel(
        f"glimmer_i8_{int(stage)}_{int(reduce)}_{mr}_{int(prefetch)}",
        ["Q","Scale","Sums","Packed","Meta"], ["Y"],
        header=_HEADER, source=_body(stage,reduce,mr,prefetch))


def matmul(activation, weights, *, wk=1, wm=1, steps=1, mr=1, prefetch=False):
    """Project prequantized activations, for isolated timing or shared inputs.

    Register tiles use wk independent K ranges and mr stacked output tiles.
    Staged tiles use wm sets of 16 rows and load steps*32 K channels at a time.
    Prefetch uses explicit lookahead when staged, full unrolling in registers.
    """
    mx = _mlx()
    q,scale,sums = activation
    w,meta = weights
    m,k = q.shape
    n = w.shape[0]
    tn = meta.shape[2]
    stage = tn == 64
    if (tn not in (32,64) or w.shape != (n,k//8) or meta.shape != (n//tn,k//256,tn,2)
            or q.dtype != mx.int8 or scale.shape != (m,1) or sums.shape != (m,k//256)):
        raise ValueError("Activation and packed weights do not match")
    if stage:
        if wk != 1 or mr != 1 or wm not in (1,2,4,8) or steps not in (1,2,4):
            raise ValueError("Staged kernel expects wk=mr=1, wm=1/2/4/8, steps=1/2/4")
    elif (wm != 1 or steps != 1 or wk not in (1,2,4,8,16) or mr not in (1,2,4)
          or wk*mr*tn>512 or mr*tn>128):
        raise ValueError("Register kernel expects wm=steps=1, wk=1/2/4/8/16, mr=1/2/4, wk*mr*tile_N<=512")
    threads = 32*wk*wm
    mt = 16*wm*mr
    out, = _project_kernel(stage,wk>1,mr,prefetch)(
        inputs=[q,scale,sums,w,meta], template=[
            ("K",k), ("N",n), ("BN",tn), ("WK",wk), ("WM",wm),
            ("STEPS",steps), ("MR",mr)],
        output_shapes=[(m,n)], output_dtypes=[mx.float32],
        grid=(threads*(n//tn),(m+mt-1)//mt,1), threadgroup=(threads,1,1))
    return out


def linear(x, weights, *, swiglu=False, **config):
    return matmul(quantize(x,swiglu),weights,**config)
