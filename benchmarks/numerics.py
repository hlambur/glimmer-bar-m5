"""Compare the 64K server's projection and attention paths with float64 references.

Use the vectors in v0.1 check.py. Report differences under both the upstream
assumptions and the arithmetic chosen for the current profile. No weights needed.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import run
from verify import require

LIMIT = 65536


def check(role):
    import mlx.core as mx
    import numpy as np

    import glimmer as g
    import metal

    require(g.CONTEXT == LIMIT, "Wrong context")
    mx.set_cache_limit(800 << 20)
    res = dict(role=role, width=g.WIDTH, projection=[], attention=[])

    def relative(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(y))

    rng = np.random.default_rng(42)
    for m, k in [
        (1, 256),
        (8, 6656),
        (8, 19968),
        (13, 19968),
        (17, 4096),
        (29, 6656),
        (120, 6656),
        (128, 19968),
    ]:
        q = rng.integers(16, size=(128, k), dtype=np.uint8)
        sc = rng.uniform(0.0001, 0.01, (128, k // 256)).astype(np.float16)
        offset = rng.uniform(-12, -4, sc.shape).astype(np.float16)
        weight = (q.astype(float) + offset.repeat(256, axis=1)) * sc.repeat(256, axis=1)
        args = (mx.array(q[:, ::2] | (q[:, 1::2] << 4)), mx.array(sc), mx.array(offset))
        packed = metal.pack(*args)
        x = rng.standard_normal((m, k), dtype=np.float32)
        x[-1, 0] = 3.2
        if m > 1:
            x[0] = 0
            x[1, :5] = [127, 0.5, 1.5, -0.5, -1.5]
        scale = (
            np.maximum(abs(x).max(1, keepdims=True) / 127, 2**-24)
            .astype(np.float16)
            .astype(np.float32)
        )
        integer = (np.rint(x / scale).clip(-127, 127) * scale).astype(float) @ weight.T
        half = x.astype(np.float16).astype(float) @ weight.T
        for draft in (False, True):
            # The reference-order profile has a separate assistant weight layout.
            p = metal.pack(*args, draft=True) if draft and role == "ordered" else packed
            got = np.asarray(metal.linear(mx.array(x), p, draft=draft)).astype(float)
            require(np.isfinite(got).all(), "Nonfinite projection")
            expect_integer = not draft or role == "tuned"
            if draft and role == "tuned":
                real = metal.linear(mx.array(x), metal.pack(*args, draft=True), draft=True)
                require(np.array_equal(got, np.asarray(real)), "Assistant packing mismatch")

            def count(y):
                return int(np.count_nonzero(~np.isclose(got, y, rtol=3e-5, atol=3e-4)))

            res["projection"].append(
                dict(
                    rows=m,
                    k=k,
                    draft=draft,
                    n=got.size,
                    reference="int8" if expect_integer else "fp16",
                    failures_original=count(half if draft else integer),
                    failures_configured=count(integer if expect_integer else half),
                    peak_original=float(abs(got - (half if draft else integer)).max()),
                    relative_l2=relative(got, integer if expect_integer else half),
                )
            )
    # Repeat the original eight-row helper on the tuned tree with identical tensors,
    # then measure the actual configured width and runtime call path separately.
    for width in sorted({8, g.WIDTH}):
        mx.random.seed(42)
        q = mx.random.normal((1, 32, width, 128), dtype=mx.float16) * 3.87
        tree = mx.eye(width, dtype=mx.bool_) | (mx.arange(width) == 0)
        for past in (96, g.WINDOW - 1, 4096, 8192 - width, 32768 - width, LIMIT - width):
            n = past + width
            k, v = mx.random.normal((2, 1, 2, n, 128), dtype=mx.float16)
            history = mx.ones((width, past), dtype=mx.bool_)
            local = past == g.WINDOW - 1
            if local:
                history = (mx.arange(width)[:, None] == 0) | (mx.arange(past) > 0)
            mask = mx.concatenate([history, tree], axis=1)
            ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
            helper = np.asarray(g.masked_attention(q, k, v, mask))
            base = np.asarray(ref)
            diff = np.abs(helper.astype(float) - base)
            item = dict(
                width=width,
                total=n,
                off_by=int((helper != base).sum()),
                n=helper.size,
                helper_sha256=hashlib.sha256(helper.tobytes()).hexdigest(),
                max_abs=float(diff.max()),
            )
            if width == g.WIDTH:
                layer = 0 if local else 3
                cache = {layer: (k[:, :, :past], v[:, :, :past])}
                branch = not local and 0 <= getattr(g, "BRANCH_AT", -1) <= past
                tail = v[:, :, past:].swapaxes(1, 2).reshape(width, 256)
                live = g.attention(
                    q, k[:, :, past:], tail, cache, layer, local, tree if branch else mask
                )
                got = np.asarray(live).reshape(width, 32, 128).swapaxes(0, 1)
                # Bound temporary memory by evaluating a single query head at once.
                errors = []
                for h in range(32):
                    group = h // 16
                    if h % 16 == 0:
                        keys = np.asarray(k[0, group]).astype(float)
                        vals = np.asarray(v[0, group]).astype(float)
                    scores = np.asarray(q[0, h]).astype(float) @ keys.T * 128**-0.5
                    scores = np.where(np.asarray(mask), scores, -np.inf)
                    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
                    exact = prob @ vals / prob.sum(axis=-1, keepdims=True)
                    errors.append(relative(got[h], exact))
                item.update(max_head_l2=max(errors), branch=branch)
            res["attention"].append(item)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("original", "tuned", "ordered"))
    parser.add_argument("--out", type=Path, help="Save full diagnostics to a new JSON file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if args.role == "original":
            script, env = run.baseline(Path(directory), "64k", 8000)
        else:
            profile = "default" if args.role == "tuned" else "reference-order"
            script, env = run.launch.command(profile, "64k", 8000)
        for key in list(os.environ):
            if key not in env:
                del os.environ[key]
        os.environ.update(env, VECLIB_MAXIMUM_THREADS="2")
        sys.path.insert(0, str(Path(script[1]).parent))
        res = check(args.role)
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(res, indent=2, allow_nan=False), file=f)
    failures = sum(r["failures_configured"] for r in res["projection"])
    worst = max(row.get("max_head_l2", 0) for row in res["attention"])
    print(f"{args.role}: {failures} projection mismatches, worst head relative L2 {worst:.4%}")
    require(failures == 0 and worst < 0.012, "Investigate the projection or attention results.")


if __name__ == "__main__":
    main()
