"""FP32 softmax for Glimmer's normalized target heads on the M1 Max.

Share each KV tile among queries from the same 16-head group. Small query
blocks need more independent segments of history to occupy the GPU. Unlike
the general-purpose branch kernel, the input gains are known and bounded.
"""

from functools import lru_cache
from pathlib import Path

import mlx.core as mx
from branch_metal import _header


_LAST = """
    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint base = row * PARTS;
    float total = 0;
    for (uint i = lane; i < PARTS; i += 32) total += Sums[base+i];
    total = simd_sum(total);
    const device float4* src =
        reinterpret_cast<device const float4*>(Partials) + base * 32 + lane;
    float4 y = 0;
    for (uint i = 0; i < PARTS; i++) y += src[i * 32];
    reinterpret_cast<device half4*>(Y)[row * 32 + lane] = half4(y / total);
"""


def schedule(past, width):
    # Six rows per query head fit three 32-row groups per KV head.
    # A 64-row group for these widths would spend a quarter of its
    # arithmetic on padding. Larger uneven blocks waste far less.
    rows = 32 if width < 16 and width % 4 else 64
    splits = 64 if past >= 65536 else 32
    while splits > 4 and splits * width >= 1024:
        splits //= 2
    if width > 1024:
        splits = 1
    return rows, splits


@lru_cache(None)
def _kernels():
    first = mx.fast.metal_kernel(
        name="glimmer_global",
        input_names=["Q", "Keys", "Values", "Tree"],
        output_names=["Partials", "Sums"],
        source=Path(__file__).with_name("global.metal").read_text(),
        header=_header(),
        ensure_row_contiguous=False,
    )
    merge = mx.fast.metal_kernel(
        name="glimmer_merge_global",
        input_names=["Partials", "Sums"],
        output_names=["Y"],
        source=_LAST,
    )
    return first, merge


@lru_cache(None)
def _empty():
    return mx.zeros((1,), dtype=mx.bool_)


def normalized_attention(q, k, v, tree, *, window=0, parts=None, rows=None, static=None):
    """Q and K must be normalized, with gains of 3.87 and 1 respectively.

    A missing tree means ordinary causal attention. A global tree supplies
    the tentative columns. For the 2048-token local window the mask also
    covers the oldest columns that can fall outside the window. Interior
    committed keys must always be visible. Only the target calls this.
    """
    width, n = q.shape[2], k.shape[2]
    assert q.shape == (1, 32, width, 128) and k.shape == v.shape == (1, 2, n, 128)
    assert q.dtype == k.dtype == v.dtype == mx.float16
    assert 1 <= width <= 2048 and width <= n <= 1048576
    assert tree is None or (tree.dtype == mx.bool_ and tree.shape in ((width, width), (width, n)))
    assert window in (0, 2048)
    if window:
        assert n <= window - 1 + width
        assert tree is None or tree.shape == (width, n)
        ideal = 64
        ns = 2 if width <= 4 else (1 if width <= 8 or width >= 128 else (2 if width >= 64 else 4))
    else:
        ideal, ns = schedule(n - width, width)
    rows = ideal if rows is None else rows
    parts = ns if parts is None else parts
    assert 1 <= parts <= 256 and rows in (32, 64)
    parts = min(parts, (n + 31) // 32)
    if static is None:
        static = width in (4, 6, 8, 32, 64, 128, 512)
    mask = _empty() if tree is None else mx.contiguous(tree if window else tree[:, -width:])
    count = 32 * width
    threads = rows * 4
    groups = (16 * width + rows - 1) // rows
    first, merge = _kernels()
    outputs = first(
        inputs=[mx.contiguous(q), k, v, mask],
        template=[
            ("CAUSAL", tree is None),
            ("WINDOW", window),
            ("STATIC_W", width if static else 0),
            ("PARTS", parts),
            ("BK", 32),
            ("BQ", rows),
        ],
        grid=(threads * groups * parts, 2, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(count, parts, 128), (count, parts) if parts != 1 else (1,)],
        output_dtypes=[mx.float32 if parts > 1 else q.dtype, mx.float32],
    )
    if parts == 1:
        return outputs[0].reshape(q.shape)
    return merge(
        inputs=outputs,
        template=[("PARTS", parts)],
        grid=(32 * count, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
