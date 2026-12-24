"""Run staged M5 prefill directly on the 32-column register decode pack.

This module extends the frozen projection_metal.py implementation. The packed
weights, row quantizer, integer MMAs and affine correction are shared. Only
the device read indices and the stores into threadgroup memory change.
"""
from functools import lru_cache

import numpy as np
import projection_metal as pm


def _destinations(probe,steps):
    """Return byte offsets, indexed by SIMD lane and B register slot."""
    layout = np.asarray(probe,dtype=np.int64)
    pm._address_table(layout,256)  # verify shape, range and bijection
    kk,nn = np.indices((32,32))
    dst = np.empty((32,32),np.int32)
    dst[layout[0],layout[1]] = nn*(steps*32+16)+kk
    return dst


def _affine_lane(base):
    """Find an exact five-bit expression for the per-lane base, if possible."""
    bits = (np.arange(32)[:,None]>>np.arange(5))&1
    delta = base[1<<np.arange(5)]-base[0]
    if not np.array_equal(base[0]+bits@delta,base):
        return None
    parts = [str(int(base[0]))]
    for bit,d in enumerate(delta):
        if d:
            parts.append(f"((lane >> {bit}) & 1) * ({int(d)})")
    return " + ".join(parts)


def _stores(probe,steps,table=False):
    """Generate the exact scatter. A regular probe needs zero lookup traffic."""
    dst = _destinations(probe,steps)
    words = dst.reshape(32,8,4)
    aligned = np.all(words[:,:,0]%4==0) and np.all(words==words[:,:,:1]+np.arange(4))
    prefix = """
            threadgroup int8_t* tile_dst = buf + ((t/32)&1)*32*LD + (t/64)*32;
    """
    if aligned:
        prefix += "        auto target = reinterpret_cast<threadgroup uint*>(tile_dst);\n"
        offsets = words[:,:,0]//4
        values = [f"{'lo' if h==0 else 'hi'}[{j}]" for h in range(2) for j in range(4)]
    else:
        prefix += "        auto target = tile_dst;\n"
        offsets = dst
        values = [f"int8_t(({'lo' if i<16 else 'hi'}[{i%16//4}] >> {8*(i%4)}) & 15u)"
                  for i in range(32)]
    base = offsets[:,0]
    delta = offsets-base[:,None]
    expr = _affine_lane(base)
    if not table and expr and np.all(delta==delta[:1]):
        header = ""
        prefix += f"        const int start = {expr};\n"
        indices = [f"start + ({int(d)})" for d in delta[0]]
        mode = "lane"
    else:
        nums = ",".join(map(str,offsets.ravel().tolist()))
        header = f"\nconstant ushort joint_dst[{offsets.size}] = {{{nums}}};\n"
        indices = [f"joint_dst[lane*{len(values)}+{j}]" for j in range(len(values))]
        mode = "table"
    writes = "".join(f"            target[{idx}] = {val};\n" for idx,val in zip(indices,values))
    return header,prefix+writes,mode+("-words" if aligned else "-bytes")


def _source(probe,steps,prefetch=True,table=False):
    """Specialize the existing staged kernel to two adjacent register tiles."""
    extra,stores,mode = _stores(probe,steps,table)
    body = pm._body(True,False,1,prefetch)
    # One packed 32-column tile is exactly K uint4 elements. Each 32-thread
    # group transfers a whole K32 x N32 tile with consecutive device reads.
    offset = "((t/32)&1)*K + (t/64)*32 + lane"
    def sub(old,new):
        nonlocal body
        if body.count(old)!=1:
            raise ValueError(f"Unexpected projection_metal.py source near {old!r}")
        body = body.replace(old,new)
    if prefetch:
        sub("raw[t]",f"raw[{offset}]")
        sub("raw[next_chunk*BN+t]",f"raw[next_chunk*32 + {offset}]")
    else:
        sub("raw[(g*8+step)*BN+t]",f"raw[(g*8+step)*32 + {offset}]")
    # The two metadata blocks also retain their original independent strides.
    sub("so[g*BN+f*16+fn+i]","so[((f/2)*G+g)*32+(f%2)*16+fn+i]")
    first = body.index("            threadgroup uint4* dst =")
    last = body.index("            dst[1] = hi;",first)+len("            dst[1] = hi;")
    body = body[:first]+stores+body[last:]
    return pm._HEADER+extra,body,mode


@lru_cache(None)
def _kernel(steps,prefetch,table):
    header,body,_ = _source(pm._register_probe(),steps,prefetch,table)
    return pm._mlx().fast.metal_kernel(
        f"glimmer_i8_joint_{steps}_{int(prefetch)}_{int(table)}",
        ["Q","Scale","Sums","Packed","Meta"],["Y"],header=header,source=body)


def matmul(activation,weights,*,wm=4,steps=2,prefetch=True,table=False):
    """Use pm.pack(...,layout='reg') for both decode and prefill."""
    mx = pm._mlx()
    q,scale,sums = activation
    packed,meta = weights
    m,k = q.shape
    n = packed.shape[0]
    if (n%64 or k%256 or m<1 or meta.shape!=(n//32,k//256,32,2)
            or packed.shape!=(n,k//8) or q.dtype!=mx.int8
            or scale.shape!=(m,1) or sums.shape!=(m,k//256)):
        raise ValueError("Expected projection_metal.quantize and register-packed weights")
    if wm not in (1,2,4,8) or steps not in (1,2,4):
        raise ValueError("Expected wm=1/2/4/8, steps=1/2/4")
    threads = 32*wm
    out, = _kernel(steps,prefetch,table)(
        inputs=[q,scale,sums,packed,meta],template=[
            ("K",k),("N",n),("BN",64),("WK",1),("WM",wm),("STEPS",steps),("MR",1)],
        output_shapes=[(m,n)],output_dtypes=[mx.float32],
        grid=(threads*(n//64),(m+16*wm-1)//(16*wm),1),threadgroup=(threads,1,1))
    return out


def linear(x,weights,*,swiglu=False,**config):
    return matmul(pm.quantize(x,swiglu),weights,**config)
