"""M5 split-K attention with only a small branch mask.

On the 13 full-attention layers every tentative query sees the entire committed
prefix. The only masked columns belong to the *current* verification tree.
The kernel works on physical K/V strides, including partially full History views.
It never allocates a [32, width, history] scores tensor.

Uses Apple MLX 0.33's MIT-licensed NAXTile helper from the installed headers.
The accompanying MLX license is in the installed package's dist-info/licenses.
"""
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
import re

import mlx.core as mx


@lru_cache(None)
def _tile_header():
    """Expand MLX-local includes for Metal's runtime compiler."""
    base = Path(distribution("mlx").locate_file("mlx/include"))
    included = set()
    def read(name):
        if name in included:
            return ""
        included.add(name)
        raw = (base / name).read_text().replace("#pragma once", "")
        return re.sub(r'^#include "(mlx/backend/metal/kernels/[^"]+)"',
                      lambda m: read(m[1]), raw, flags=re.M)
    return read("mlx/backend/metal/kernels/steel/attn/nax.h") + _OPS


_OPS = """
struct BranchMaximum {
    static float apply(float x, float y) { return metal::max(x, y); }
};
struct BranchAdd {
    static float apply(float x, float y) { return x + y; }
};
struct BranchExp {
    static float apply(float x, float y) { return metal::fast::exp2(x - y); }
};
struct BranchMul {
    static float apply(float x, float y) { return x * y; }
};
"""


# One threadgroup owns one stripe of 16 query rows in one KV head and one
# balanced slice of the key sequence. WN=2 splits QK's inner dimension across
# two SIMD groups, with one FP32 score exchange before online softmax.
_FIRST = """
    using namespace mlx::steel;
    constexpr int COLS = BK / 16;
    constexpr int DF = 8 / WN;
    const int lane = thread_index_in_simdgroup;
    const int halfid = simdgroup_index_in_threadgroup;
    const int block = threadgroup_position_in_grid.x / W;
    const int row_offset = (threadgroup_position_in_grid.x % W) * 16;
    const int head = threadgroup_position_in_grid.y;
    const int base_row = head * 16 * W + row_offset;
    const int nkeys = int(K_shape[2]);
    const int history = nkeys - W;
    const int ntiles = (nkeys + BK - 1) / BK;
    const int tile_begin = ntiles * block / PARTS;
    const int tile_end = ntiles * (block + 1) / PARTS;
    const int ks = int(K_strides[2]), vs = int(V_strides[2]);
    const device half* kh = K + head * K_strides[1] + halfid * DF * 16;
    const device half* vh = V + head * V_strides[1] + halfid * DF * 16;

    using Scores = NAXTile<float, 1, COLS>;
    using Out = NAXTile<float, 1, DF>;
    using Frag = BaseNAXFrag;
    const short2 coord = Frag::get_coord();
    const short y0 = coord.y, x0 = coord.x;
    NAXTile<half, 1, DF> queries;
    queries.load(Q + base_row * 128 + halfid * DF * 16, 128);
    Out numerator;
    numerator.clear();
    // Avoid inf-inf even for a stripe with all invisible keys. The empty
    // stripe's sum and partial numerator remain zero and reduce out exactly.
    float2 peak(-1.0e20f), denominator(0.0f);
    threadgroup float exchange[WN == 2 ? Scores::kElemsPerTile * 32 : 1];

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int key0 = tile * BK;
        const int valid = nkeys - key0;
        Scores score;
        score.clear();
        STEEL_PRAGMA_UNROLL
        for (short c=0; c<COLS; c+=2) {
            STEEL_PRAGMA_UNROLL
            for (short d=0; d<DF; ++d) {
                NAXTile<half, 2, 1> keys;
                const device half* kp = kh + (key0 + 16*c) * ks + 16*d;
                if (valid >= BK) keys.load(kp, ks);
                else keys.load_rows(kp, ks, short(valid - 16*c));
                Frag::mma(score.frag_at(0,c), score.frag_at(0,c+1),
                          queries.frag_at(0,d), metal::false_type{},
                          keys.frag_at(0,0), keys.frag_at(1,0), metal::true_type{});
            }
        }
        if constexpr (WN == 2) {
            if (halfid == 1) {
                STEEL_PRAGMA_UNROLL
                for (short j=0; j<Scores::kElemsPerTile; ++j)
                    exchange[j*32+lane] = score.elems()[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (halfid == 0) {
                STEEL_PRAGMA_UNROLL
                for (short j=0; j<Scores::kElemsPerTile; ++j) {
                    score.elems()[j] += exchange[j*32+lane];
                    exchange[j*32+lane] = score.elems()[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (halfid == 1) {
                STEEL_PRAGMA_UNROLL
                for (short j=0; j<Scores::kElemsPerTile; ++j)
                    score.elems()[j] = exchange[j*32+lane];
            }
        }
        // log2(e) / sqrt(128). Only the last one or two tiles consult Tree.
        STEEL_PRAGMA_UNROLL
        for (short j=0; j<Scores::kElemsPerTile; ++j)
            score.elems()[j] *= 0.12751743082459868f;
        if (key0 + BK > history) {
            STEEL_PRAGMA_UNROLL
            for (short c=0; c<COLS; ++c) {
                STEEL_PRAGMA_UNROLL
                for (short i=0; i<2; ++i) {
                    const int branch = (row_offset + y0 + 8*i) % W;
                    STEEL_PRAGMA_UNROLL
                    for (short j=0; j<4; ++j) {
                        const int suffix = key0 + c*16 + x0 + j - history;
                        if (suffix >= W || (suffix >= 0 && !Tree[branch*W+suffix]))
                            score.frag_at(0,c)[4*i+j] = -1.0e30f;
                    }
                }
            }
        }
        float2 next_peak = peak;
        score.template row_reduce<BranchMaximum>(next_peak);
        score.template row_bin_op<BranchExp>(next_peak);
        float2 factor = metal::fast::exp2(peak - next_peak);
        peak = next_peak;
        denominator *= factor;
        score.template row_reduce<BranchAdd>(denominator);
        numerator.template row_bin_op<BranchMul>(factor);
        simdgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short d=0; d<DF; d+=2) {
            STEEL_PRAGMA_UNROLL
            for (short c=0; c<COLS; ++c) {
                NAXTile<half, 1, 2> values;
                const device half* vp = vh + (key0 + 16*c) * vs + 16*d;
                if (valid >= BK) values.load(vp, vs);
                else values.load_rows(vp, vs, short(valid - 16*c));
                Frag::mma(numerator.frag_at(0,d), numerator.frag_at(0,d+1),
                          score.frag_at(0,c), metal::false_type{},
                          values.frag_at(0,0), values.frag_at(0,1), metal::false_type{});
            }
        }
    }
    if (halfid == 0 && x0 == 0) {
        STEEL_PRAGMA_UNROLL
        for (short i=0; i<2; ++i) {
            const int entry = (base_row + y0 + 8*i)*PARTS + block;
            Peaks[entry] = peak[i];
            Sums[entry] = denominator[i];
        }
    }
    numerator.store(Partials + ((base_row*PARTS + block)*128 + halfid*DF*16), PARTS*128);
"""

_LAST = """
    const int row = threadgroup_position_in_grid.x;
    const int lane = thread_index_in_simdgroup;
    const int start = row * PARTS;
    float peak = -1.0e20f;
    for (int s=lane; s<PARTS; s+=32) peak = max(peak, Peaks[start+s]);
    peak = simd_max(peak);
    float sum = 0.0f;
    for (int s=lane; s<PARTS; s+=32)
        sum = fma(Sums[start+s], metal::fast::exp2(Peaks[start+s] - peak), sum);
    sum = simd_sum(sum);
    float4 accum(0.0f);
    const device float4* src = reinterpret_cast<const device float4*>(Partials);
    for (int s=0; s<PARTS; ++s) {
        float weight = metal::fast::exp2(Peaks[start+s] - peak);
        accum += src[(start+s)*32 + lane] * weight;
    }
    device half4* dst = reinterpret_cast<device half4*>(Y);
    dst[row*32+lane] = half4(accum / sum);
"""


@lru_cache(None)
def _kernels():
    first = mx.fast.metal_kernel(
        name="muse_branch_m5", input_names=["Q","K","V","Tree"],
        output_names=["Partials","Sums","Peaks"], source=_FIRST,
        header=_tile_header(), ensure_row_contiguous=False)
    final = mx.fast.metal_kernel(
        name="muse_branch_reduce", input_names=["Partials","Sums","Peaks"],
        output_names=["Y"], source=_LAST, ensure_row_contiguous=False)
    return first, final


def branch_attention(q, k, v, tree, *, parts=192, bk=32, wn=1):
    """Exact tree attention for FP16 [1,32,W,128], [1,2,N,128], [W,W].

    K and V must have contiguous head channels. Their sequence and head strides
    can differ, which avoids copying a partially filled KV buffer. Tree can also
    be the old full boolean mask as long as every history column is visible.
    """
    width, n = q.shape[2], k.shape[2]
    assert q.shape == (1,32,width,128) and k.shape == v.shape == (1,2,n,128)
    assert q.dtype == k.dtype == v.dtype == mx.float16
    assert 1 <= width <= 32 and n >= width and tree.shape in ((width,width),(width,n))
    assert tree.dtype == mx.bool_ and bk in (32,64,96,128) and wn in (1,2)
    assert 1 <= parts <= 2048
    parts = min(parts,(n+bk-1)//bk)
    first, final = _kernels()
    rows = 32*width
    buffers = first(
        inputs=[mx.contiguous(q),k,v,mx.contiguous(tree[:,-width:])],
        template=[("W",width),("PARTS",parts),("BK",bk),("WN",wn)],
        grid=(32*wn*parts*width,2,1), threadgroup=(32*wn,1,1),
        output_shapes=[(rows,parts,128),(rows,parts),(rows,parts)],
        output_dtypes=[mx.float32]*3)
    return final(inputs=buffers, template=[("PARTS",parts)],
                 grid=(32*rows,1,1),threadgroup=(32,1,1),
                 output_shapes=[q.shape],output_dtypes=[q.dtype])[0]
