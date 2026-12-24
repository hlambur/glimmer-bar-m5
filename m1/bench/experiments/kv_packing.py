"""M1 query microtiles with preordered 8x8 key and value fragments."""

from functools import lru_cache
from pathlib import Path
import mlx.core as mx


PACK = """
    uint lane=thread_index_in_simdgroup;
    uint r=((lane>>2)&4u)|((lane>>1)&3u), c=((lane>>1)&4u)|((lane&1u)<<1);
    uint i=thread_position_in_grid.x;
    uint d=(i/32)%16,t=(i/512)*8;
    uint h=thread_position_in_grid.y;
    uint length=Keys_shape[2];
    uint dst=h*((length+63u)/64u)*4096u+i;
    auto key=Keys+h*Keys_strides[1]+d*8+r;
    auto val=Values+h*Values_strides[1]+d*8+c;
    half2 k=half2(0),v=half2(0);
    if(t+c<length) k.x=key[(t+c)*Keys_strides[2]];
    if(t+c+1<length) k.y=key[(t+c+1)*Keys_strides[2]];
    if(t+r<length) v=*(device const half2*)(val+(t+r)*Values_strides[2]);
    reinterpret_cast<device half2*>(K)[dst]=k;
    reinterpret_cast<device half2*>(V)[dst]=v;
"""


@lru_cache(None)
def packer():
    return mx.fast.metal_kernel(
        "m1_fragment_order", ["Keys", "Values"], ["K", "V"], source=PACK, ensure_row_contiguous=False
    )


def prepare(keys, values):
    n = keys.shape[2]
    padded = (n + 63) // 64 * 64
    return packer()(
        inputs=[keys, values],
        grid=(padded * 64, 2, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 2, padded, 128)] * 2,
        output_dtypes=[mx.float16] * 2,
    )


@lru_cache(None)
def kernel():
    return mx.fast.metal_kernel(
        "m1_microtiles",
        ["Q", "Keys", "K", "V", "Tree"],
        ["Partials", "Sums", "Peaks"],
        header="#include <metal_simdgroup_matrix>\n",
        source=Path(__file__).with_name("mma_tiles.metal").read_text(),
        ensure_row_contiguous=False,
    )


def supports(mode):
    return mode.removeprefix("norm") in ("pack", "dual", "stream", "dualstream")


def partial(q, k, kv, tree, rows, bk, parts, pack, causal):
    width = q.shape[2]
    count = 32 * width
    dual = 2 if "dual" in pack else 1
    threads = rows * 4 // dual
    groups = (16 * width + rows - 1) // rows
    return kernel()(
        inputs=[mx.contiguous(q), k, *kv, tree],
        template=[
            ("PARTS", parts),
            ("BQ", rows),
            ("BK", bk),
            ("R", dual),
            ("CAUSAL", causal),
            ("DIRECT", "stream" in pack),
            ("FIXED", pack.startswith("norm")),
        ],
        grid=(threads * groups * parts, 2, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(count, parts, 128), (count, parts), (count, parts)],
        output_dtypes=[mx.float32] * 3,
    )
