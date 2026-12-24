"""Split long verification attention across the M1 GPU using 8x8 SIMD matrices.

A workgroup holds ROWS queries sharing one K/V head and a disjoint run of
history. A small boolean mask only describes the uncommitted tree. The final
reducer from glimmer-bar-m5 combines normalized partials in float32.
"""

from functools import lru_cache
from pathlib import Path
import re
from importlib.metadata import distribution
import mlx.core as mx


@lru_cache(None)
def _header():
    """Inline the Steel tile helpers installed by the pinned MLX wheel."""
    root = Path(distribution("mlx").locate_file("mlx/include"))
    seen = set()

    def read(name):
        if name in seen:
            return ""
        seen.add(name)
        body = (root / name).read_text().replace("#pragma once", "")
        return re.sub(
            r'^#include "(mlx/backend/metal/kernels/[^"]+)"',
            lambda match: read(match[1]),
            body,
            flags=re.M,
        )

    return read("mlx/backend/metal/kernels/steel/attn/attn.h") + _OPS


_OPS = """
struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x - y;
  }
};

struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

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
        name="glimmer_m1_tree",
        input_names=["Q", "Keys", "Values", "Tree"],
        output_names=["Partials", "Sums", "Peaks"],
        source=Path(__file__).with_name("branch.metal").read_text(),
        header=_header(),
        ensure_row_contiguous=False,
    )
    final = mx.fast.metal_kernel(
        name="glimmer_m1_reduce",
        input_names=["Partials", "Sums", "Peaks"],
        output_names=["Y"],
        source=_LAST,
        ensure_row_contiguous=False,
    )
    return first, final


def branch_attention(q, k, v, tree, *, parts=32, bk=32, rows=32, wn=1):
    """Strided K/V views, with unit stride on the 128 channels, are supported."""
    width, n = q.shape[2], k.shape[2]
    assert q.shape == (1, 32, width, 128) and k.shape == v.shape == (1, 2, n, 128)
    assert q.dtype == k.dtype == v.dtype == mx.float16
    assert 1 <= width <= 32 and n >= width and tree.shape in ((width, width), (width, n))
    assert tree.dtype == mx.bool_ and bk in (16, 32) and rows in (16, 32, 48, 64)
    assert 1 <= parts <= 2048
    assert wn in (1, 2)
    parts = min(parts, (n + bk - 1) // bk)
    first, final = _kernels()
    count = 32 * width
    threads = 32 * wn * (rows // 8)
    groups = (16 * width + rows - 1) // rows
    buffers = first(
        inputs=[mx.contiguous(q), k, v, mx.contiguous(tree[:, -width:])],
        template=[("W", width), ("PARTS", parts), ("BK", bk), ("BQ", rows), ("WN", wn)],
        grid=(threads * parts * groups, 2, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(count, parts, 128), (count, parts), (count, parts)],
        output_dtypes=[mx.float32] * 3,
    )
    return final(
        inputs=buffers,
        template=[("PARTS", parts)],
        grid=(32 * count, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
