// Read the native fragment representation. Each lane owns two values per tile.
// One or two eight-row queries consume the same register before moving on.
    constexpr uint TD=16,TK=BK/8,T=4*BQ/R;
    const uint lane=thread_index_in_simdgroup;
    const uint group=simdgroup_index_in_threadgroup;
    const uint ti=thread_index_in_threadgroup;
    const uint g=threadgroup_position_in_grid.x;
    const uint h=threadgroup_position_in_grid.y;
    const uint row=((lane>>2)&4u)|((lane>>1)&3u);
    const uint col=((lane>>1)&4u)|((lane&1u)<<1);
    const uint w=Q_shape[2],n=Keys_shape[2],past=n-w;
    const uint ng=(16*w+BQ-1)/BQ;
    const uint split=g/ng,start=(g%ng)*BQ;
    const uint tiles=(n+BK-1)/BK;
    const uint lo=tiles*split/PARTS;
    uint hi=tiles*(split+1)/PARTS;
    if (CAUSAL && w%BQ==0) hi=min(hi,(past+start%w+BQ+BK-1)/BK);
    const uint stride=((n+63u)/64u)*4096u;
    device const half2* kin=reinterpret_cast<device const half2*>(K)+h*stride;
    device const half2* vin=reinterpret_cast<device const half2*>(V)+h*stride;
    threadgroup uint4 kshared[DIRECT ? 1 : BK*16];
    threadgroup uint4 vshared[DIRECT ? 1 : BK*16];
    simdgroup_half8x8 query[R][TD];
    simdgroup_float8x8 out[R][TD];
    constexpr float empty=-1.0e30f;
    constexpr float scl=0.08838834764831845f*M_LOG2E_F;
    float peak[R],denom[R];
    #pragma unroll
    for(ushort s=0;s<R;s++){
        const uint idx=start+group*R*8+s*8+row;
        const uint dst=h*16*w+idx;
        peak[s]=FIXED ? 0.f : empty;denom[s]=0;
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            half2 a=half2(0);
            if (idx<16*w) a=*reinterpret_cast<device const half2*>(Q+dst*128+d*8+col);
            query[s][d].thread_elements()[0]=a.x;
            query[s][d].thread_elements()[1]=a.y;
            out[s][d]=simdgroup_float8x8(0.f);
        }
    }
    for(uint ib=lo;ib<hi;ib++){
        uint base=ib*BK;
        if constexpr(!DIRECT){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for(uint i=ti;i<BK*16;i+=T){
                kshared[i]=reinterpret_cast<device const uint4*>(kin)[base*16+i];
                vshared[i]=reinterpret_cast<device const uint4*>(vin)[base*16+i];
            }
        }
        simdgroup_float8x8 score[R][TK];
        #pragma unroll
        for(ushort s=0;s<R;s++){
            #pragma unroll
            for(ushort t=0;t<TK;t++) score[s][t]=simdgroup_float8x8(0.f);
        }
        if constexpr(!DIRECT) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                uint ix=(t*TD+d)*32+lane;
                half2 a;
                if constexpr(DIRECT) a=kin[base*64+ix];
                else a=reinterpret_cast<threadgroup half2*>(kshared)[ix];
                simdgroup_half8x8 frag;
                frag.thread_elements()[0]=a.x;
                frag.thread_elements()[1]=a.y;
                #pragma unroll
                for(ushort s=0;s<R;s++) simdgroup_multiply_accumulate(score[s][t],query[s][d],frag,score[s][t]);
            }
        }
        #pragma unroll
        for(ushort s=0;s<R;s++){
            uint at=(start+group*R*8+s*8+row)%w;
            float2 scores[TK];
            float next=peak[s];
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                float2 a=float2(score[s][t].thread_elements()[0],score[s][t].thread_elements()[1])*scl;
                if(base+BK>past){
                    #pragma unroll
                    for(ushort i=0;i<2;i++){
                        uint ix=base+t*8+col+i;
                        if(ix>=n || (ix>=past && (CAUSAL ? ix-past>at : !Tree[at*w+ix-past]))) a[i]=empty;
                    }
                }
                if constexpr(!FIXED) next=max(next,max(a.x,a.y));
                scores[t]=a;
            }
            float adjustment=1.0f;
            if constexpr(!FIXED){
                next=max(next,simd_shuffle_xor(next,ushort(1)));
                next=max(next,simd_shuffle_xor(next,ushort(8)));
                adjustment=fast::exp2(peak[s]-next);
                peak[s]=next;
            }
            float2 sum=0;
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                float2 a=fast::exp2(scores[t]-next);
                sum+=a;
                score[s][t].thread_elements()[0]=a.x;
                score[s][t].thread_elements()[1]=a.y;
            }
            denom[s]=fma(denom[s],adjustment,sum.x+sum.y);
            if(!FIXED && simd_any(adjustment!=1.f)){
                #pragma unroll
                for(ushort d=0;d<TD;d++){
                    out[s][d].thread_elements()[0]*=adjustment;
                    out[s][d].thread_elements()[1]*=adjustment;
                }
            }
        }
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                uint ix=(t*TD+d)*32+lane;
                half2 a;
                if constexpr(DIRECT) a=vin[base*64+ix];
                else a=reinterpret_cast<threadgroup half2*>(vshared)[ix];
                simdgroup_half8x8 frag;
                frag.thread_elements()[0]=a.x;
                frag.thread_elements()[1]=a.y;
                #pragma unroll
                for(ushort s=0;s<R;s++) simdgroup_multiply_accumulate(out[s][d],score[s][t],frag,out[s][d]);
            }
        }
    }
    #pragma unroll
    for(ushort s=0;s<R;s++){
        const uint idx=start+group*R*8+s*8+row;
        const uint dst=h*16*w+idx;
        denom[s]+=simd_shuffle_xor(denom[s],ushort(1));
        denom[s]+=simd_shuffle_xor(denom[s],ushort(8));
        if(idx>=16*w) continue;
        const uint dest=dst*PARTS+split;
        float keep=peak[s]==empty ? 0.f : 1.f;
        if(!col){ Peaks[dest]=peak[s]; Sums[dest]=denom[s]*keep; }
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            uint off=dest*128+d*8+col;
            Partials[off]=out[s][d].thread_elements()[0]*keep;
            Partials[off+1]=out[s][d].thread_elements()[1]*keep;
        }
    }
