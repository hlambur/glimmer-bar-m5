"""Time layout and index arithmetic for M1 projections. Includes a numerical check
for every shape before timing. Operator diagnostics are separate from HTTP tests.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path
import random
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))


def shuffle_groups(words, g, group):
    return words.reshape(-1, group, g * 8, 32 * 4).swapaxes(1, 2).reshape(words.shape)


def activation_order():
    return [
        8 * ((lane // 16) * 4 + lane // 2 % 4) + lane // 8 % 2 * 4 + lane % 2 * 2 + i
        for lane in range(32)
        for i in range(2)
    ]


def source(flags):
    src = (Path(__file__).with_name("projection_reference.metal")).read_text()
    if "b" in flags:
        src = src.replace("d-=float2(64.0f*s);", "").replace(
            "float2(so0.y,so1.y),float2(s),d", "float2(so0.y,so1.y)-64.0f,float2(s),d"
        )
    if "v" in flags:
        src = src.replace(
            "float2 so0=float2(meta[g*N+n]), so1=float2(meta[g*N+n+1]);",
            "float4 both=float4(*reinterpret_cast<device const half4*>(meta+g*N+n)); float2 so0=both.xy, so1=both.zw;",
        )
        src = src.replace(
            "out[row*N+n]=v.x; out[row*N+n+1]=v.y;", "*reinterpret_cast<device float2*>(out+row*N+n)=v;"
        )
    if "x" in flags:
        a = src.index("                if(ROWS==1)")
        z = src.index("                #pragma unroll\n                for(uint t=0;t<STRIPS;t++)", a)
        src = (
            src[:a]
            + """
                #pragma unroll
                for(uint j=0;j<ROWS;j++){
                    half2 z=*reinterpret_cast<device const half2*>(x+8*j*K+off+lane*2);
                    a[j].thread_elements()[0]=z.x;
                    a[j].thread_elements()[1]=z.y;
                }
"""
            + src[z:]
        )
    if "i" in flags or "j" in flags:
        multiplier = 2 if "i" in flags else 4
        src = src.replace(
            "uint word=(((tile/4*G+g)*8+b)*32+lane)*4+tile%4;",
            f"""
            constexpr uint AG={multiplier};
            uint word=((((tile/4/AG*G+g)*8+b)*AG+tile/4%AG)*32+lane)*4;""",
        ).replace("(t>>2)*G*1024", "(t>>2)*128")
    if "c" in flags:
        # Scale the integer contribution before subtracting the zero point only
        # when this preserves exact target integers in the float accumulator.
        src = src.replace("0x54005400u|(u<<4)", "0x5c005c00u|(u<<2)").replace("64.0f", "256.0f")
    if "p" in flags:
        src = src.replace(
            "        #pragma unroll 2",
            """        float shifts[ROWS];
        #pragma unroll
        for(uint j=0;j<ROWS;j++) shifts[j]=float(sums[(r+8*j)*G+g]);
        #pragma unroll 2""",
        ).replace("float s=float(sums[(r+8*j)*G+g]);", "float s=shifts[j];")
    if "a" in flags:
        src = src.replace("#pragma unroll 2", "#pragma unroll 1")
    if "f" in flags:
        src = src.replace("#pragma unroll 2", "#pragma unroll 4")
    if "t" in flags:
        a = src.index("            uint words[STRIPS];")
        z = src.index("            #pragma unroll\n            for(uint i=0;i<4;i++){", a)
        stride = "128" if ("i" in flags or "j" in flags) else "G*1024"
        src = (
            src[:a]
            + f"""            uint4 chunks[STRIPS/4];
            #pragma unroll
            for(uint t=0;t<STRIPS/4;t++)
                chunks[t]=*reinterpret_cast<device const uint4*>(w+word+t*{stride});
"""
            + src[z:]
        )
        src = src.replace("words[t]>>", "chunks[t/4][t%4]>>")
    return (
        """
        uint tid=thread_position_in_grid.x,lane=thread_index_in_simdgroup;
        uint slice=thread_position_in_grid.z;
        uint G=K/256,base=thread_position_in_grid.y*8*ROWS;
        auto x=X+base*K; auto xs=R+base; auto sums=S+base*G;
        auto meta=reinterpret_cast<device const half2*>(so);
        auto out=Y+(base+slice*8)*N;
    """
        + src
    )


@lru_cache(None)
def kernel(flags):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        "tune_packed_" + flags,
        ["X", "w", "so", "S", "R"],
        ["Y"],
        header="#include <metal_simdgroup_matrix>\n#define LIFT 1\n",
        source=source(flags),
    )


def trial(k, n, rows, modes, reps, draft=False, layouts=False):
    import mlx.core as mx
    import metal

    mx.random.seed(733 + k + rows)
    rng = random.Random(868 + k + n + rows)
    raw = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
    scale = mx.random.uniform(0.0005, 0.003, (n, k // 256)).astype(mx.float16)
    offset = mx.random.uniform(-14, -0.25, (n, k // 256)).astype(mx.float16)
    w, so = metal.pack(raw, scale, offset)
    mx.eval(w, so)
    del raw, scale, offset
    input_x = mx.random.normal((rows, k))
    mx.eval(input_x)
    exact = metal.linear(input_x, (w, so), draft=draft)
    mx.eval(exact)
    if draft:
        q = input_x.astype(mx.float16)
        qscale = mx.ones((rows, 1))
        sums = q.astype(mx.float32).reshape(rows, -1, 256).sum(axis=-1)
    else:
        t = min(k // 256, 26)
        q, qscale, sums = metal._quantize(
            inputs=[input_x],
            template=[("G", k // 256), ("T", t), ("GLU", False), ("TILED", True)],
            output_shapes=[(rows, k), (rows, 1), (rows, k // 256)],
            output_dtypes=[mx.float16, mx.float32, mx.float32],
            grid=(rows * t * 32, 1, 1),
            threadgroup=(t * 32, 1, 1),
        )
    mx.eval(q, qscale, sums)
    weights = {"o": w}
    if any("i" in f for f in modes):
        weights["i"] = mx.contiguous(shuffle_groups(w, k // 256, 2))
    if n % 128 == 0 and any("j" in f for f in modes):
        weights["j"] = mx.contiguous(shuffle_groups(w, k // 256, 4))
    qlane = None
    if not draft and any("x" in f for f in modes):
        qlane = mx.take(q.reshape(-1, 64), mx.array(activation_order()), axis=1).reshape(q.shape)
    mx.eval(weights, qlane)
    strips = 8 if rows == 8 and not draft else 4
    splits = min(k // 256, 8 if k >= 19968 else 2) if rows == 8 and n < 65536 and not draft else 1
    tiles = next(i for i in (4, 3, 2, 1) if rows % (i * 8) == 0)
    cfgs = [("o", strips, splits, 64)]
    for f in modes:
        if ("j" in f and "j" not in weights) or (draft and any(x in f for x in "xbcp")):
            continue
        cfgs.append((f, strips, splits, 64))
        if layouts and rows == 8:
            for c in (
                (8, 1, 64),
                (8, 2, 64),
                (8, 4, 64),
                (8, 8, 64),
                (4, 2, 64),
                (8, splits, 32),
                (8, splits, 128),
            ):
                if n * 4 % c[0] == 0 and (n * 4 // c[0]) % c[2] == 0 and c[1] <= k // 256:
                    cfgs.append((f, *c))

    def project(cfg):
        f, ns, jobs, tg = cfg
        wi = weights["i" if "i" in f else "j" if "j" in f else "o"]
        x = qlane if "x" in f else q
        (y,) = kernel(f)(
            inputs=[x, wi, so, sums, qscale],
            template=[
                ("K", k),
                ("N", n),
                ("STRIPS", ns),
                ("ROWS", tiles),
                ("TILED", not draft),
                ("NS", jobs),
            ],
            output_shapes=[(jobs, rows, n)],
            output_dtypes=[mx.float32],
            grid=(n * 4 // ns, rows // (8 * tiles), jobs),
            threadgroup=(tg, 1, 1),
        )
        return y[0] if jobs == 1 else y.sum(axis=0)

    samples = {}
    err = {}
    for cfg in dict.fromkeys(cfgs):
        trial_y = project(cfg)
        error = mx.max(mx.abs(trial_y - exact)).item()
        if not error < 0.0005:
            raise ValueError((cfg, error))
        samples[cfg] = []
        err[cfg] = error
    iters = (12 if n < 65536 else 3) if rows == 8 else 1
    for _ in range(reps):
        order = list(samples)
        rng.shuffle(order)
        for cfg in order:
            batch = [project(cfg) for _ in range(iters)]
            start = time.perf_counter_ns()
            mx.eval(batch)
            samples[cfg].append(round((time.perf_counter_ns() - start) / (iters * 1e6), 6))
            del batch
    ranked = sorted(samples, key=lambda x: median(samples[x]))
    for cfg in ranked:
        print(
            json.dumps(
                dict(
                    k=k,
                    n=n,
                    m=rows,
                    draft=draft,
                    config=cfg,
                    ms=median(samples[cfg]),
                    peak_diff=err[cfg],
                    samples=samples[cfg],
                )
            ),
            flush=True,
        )
    print(
        k,
        n,
        rows,
        "reference",
        round(median(samples[cfgs[0]]), 4),
        [(cfg, round(median(samples[cfg]), 4)) for cfg in ranked[:4]],
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    import mlx.core as mx

    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="8,512")
    parser.add_argument(
        "--modes", default="o,b,v,p,x,i,j,t,bc,bv,bvp,bvt,bvtx,bvti,bvtj,bvtxi,bvtxj,vi,vt,it,jt,xta"
    )
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--shapes", default="ff,down,attention,out")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--layouts", action="store_true")
    args = parser.parse_args()
    shapes = {
        "ff": (6656, 39936),
        "down": (19968, 6656),
        "attention": (6656, 8704),
        "out": (4096, 6656),
        "kv": (6656, 2048),
        "head": (6656, 202048),
        "fc": (33280, 6656),
        "q": (6656, 4096),
    }
    mx.set_cache_limit(512 << 20)
    for rows in map(int, args.widths.split(",")):
        for name in args.shapes.split(","):
            trial(*shapes[name], rows, args.modes.split(","), args.reps, args.draft, args.layouts)
            mx.clear_cache()
