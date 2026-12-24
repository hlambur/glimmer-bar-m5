"""Specialization for Glimmer's normalized 128-dimensional global heads.

No change to the KV representation, attention pattern or model parameters.
The caller must supply Q=rms_norm(q)*3.87 and K=rms_norm(k), both FP16.
"""

from functools import lru_cache
from pathlib import Path
import mlx.core as mx
from branch_metal import _header


_LAST = """
    const uint row=threadgroup_position_in_grid.x;
    const uint lane=thread_index_in_simdgroup;
    const uint base=row*PARTS;
    float total=0;
    for(uint i=lane;i<PARTS;i+=32) total+=Sums[base+i];
    total=simd_sum(total);
    const device float4* src=reinterpret_cast<device const float4*>(Partials)+base*32+lane;
    float4 y=0;
    for(uint i=0;i<PARTS;i++) y+=src[i*32];
    reinterpret_cast<device half4*>(Y)[row*32+lane]=half4(y/total);
"""


@lru_cache(None)
def ops():
    first = mx.fast.metal_kernel(
        "m1_normalized_kv",
        ["Q", "Keys", "Values", "Tree"],
        ["Partials", "Sums"],
        header=_header(),
        source=Path(__file__).with_suffix(".metal").read_text(),
        ensure_row_contiguous=False,
    )
    finish = mx.fast.metal_kernel("m1_normalized_merge", ["Partials", "Sums"], ["Y"], source=_LAST)
    return first, finish


@lru_cache(None)
def empty():
    return mx.zeros((1,), dtype=mx.bool_)


def valid(rows, bk, pad, vec):
    if not (16 <= rows <= 128 and rows % 8 == 0 and 16 <= bk <= 64 and bk % 8 == 0):
        return False
    if vec == 0:
        vec = 32 * bk // rows
    return (
        pad in (0, 2, 4, 8, 12, 16)
        and 2 * ((bk + pad) * 128 + (128 + pad) * bk) <= 32768
        and vec >= 1
        and 128 % vec == 0
        and (rows * 4 * vec) % 128 == 0
        and (bk * 32) % (rows * vec) == 0
    )


def apply(q, k, v, tree, *, parts, rows=32, bk=32, pad=8, vec=0):
    vec = vec or 32 * bk // rows
    width, n = q.shape[2], k.shape[2]
    assert q.shape == (1, 32, width, 128) and k.shape == v.shape == (1, 2, n, 128)
    assert q.dtype == k.dtype == v.dtype == mx.float16
    assert 1 <= width <= 2048 and n >= width and n <= 1048576
    assert 1 <= parts <= 2048 and valid(rows, bk, pad, vec)
    assert tree is None or (tree.dtype == mx.bool_ and tree.shape in ((width, width), (width, n)))
    nrows = 32 * width
    parts = min(parts, (n + bk - 1) // bk)
    groups = (16 * width + rows - 1) // rows
    threads = 4 * rows
    first, finish = ops()
    causal = tree is None
    mask = empty() if causal else mx.contiguous(tree[:, -width:])
    outs = first(
        inputs=[mx.contiguous(q), k, v, mask],
        template=[
            ("CAUSAL", causal),
            ("PARTS", parts),
            ("BQ", rows),
            ("BK", bk),
            ("PAD", pad),
            ("VEC", vec),
        ],
        output_shapes=[(nrows, parts, 128), (nrows, parts) if parts > 1 else (1,)],
        output_dtypes=[mx.float32 if parts > 1 else mx.float16, mx.float32],
        grid=(threads * groups * parts, 2, 1),
        threadgroup=(threads, 1, 1),
    )
    if parts == 1:
        return outs[0].reshape(q.shape)
    return finish(
        inputs=outs,
        template=[("PARTS", parts)],
        grid=(32 * nrows, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
