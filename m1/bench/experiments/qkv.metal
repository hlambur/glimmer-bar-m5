// Each SIMD group holds 8 output rows, depth 128, and a private online softmax.
// Stage each shared head once across the row tile. All accumulations are float.
    constexpr uint TD=16, TK=BK/8, T=4*BQ;
    const uint lane=thread_index_in_simdgroup;
    const uint group=simdgroup_index_in_threadgroup;
    const uint ti=thread_index_in_threadgroup;
    const uint g=threadgroup_position_in_grid.x;
    const uint h=threadgroup_position_in_grid.y;
    const uint row=((lane>>2)&4u)|((lane>>1)&3u);
    const uint two=((lane>>2)&2u)|(lane&1u);
    const uint col=two*2;
    const uint w=Q_shape[2], n=Keys_shape[2], past=n-w;
    const uint ng=(16*w+BQ-1)/BQ;
    const uint split=g/ng, start=(g%ng)*BQ;
    const uint index=start+group*8+row;
    const uint at=index%w;
    const uint dst=h*16*w+index;
    const uint tiles=(n+BK-1)/BK;
    const uint lo=tiles*split/PARTS;
    uint hi=tiles*(split+1)/PARTS;
    if(CAUSAL && (w%BQ == 0)) hi=min(hi,(past+start%w+BQ+BK-1)/BK);
    device const half* key=Keys+Keys_strides[1]*h;
    device const half* val=Values+Values_strides[1]*h;
    threadgroup half2 km[BK*64], vm[BK*64];
    simdgroup_half8x8 query[TD];
    simdgroup_float8x8 out[TD];
    #pragma unroll
    for (ushort d=0;d<TD;d++){
        half2 a=half2(0);
        if (index<16*w) {
            a=*reinterpret_cast<device const half2*>(Q+dst*128+d*8+col);
        }
        query[d].thread_elements()[0]=a.x;
        query[d].thread_elements()[1]=a.y;
        out[d]=simdgroup_float8x8(0.f);
    }
    constexpr float empty=-1.0e30f;
    constexpr float scl=0.08838834764831845f*M_LOG2E_F;
    float peak=empty, denom=0;
    for(uint ib=lo;ib<hi;ib++){
        uint base=ib*BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A thread handles two adjacent tokens and eight consecutive dimensions.
        #pragma unroll
        for (ushort j=0;j<(BK*8+T-1)/T;j++){
            uint i=ti+j*T;
            if(i>=BK*8) continue;
            uint pair=i/16,d=i%16;
            uint p=base+pair*2;
            half4x2 kt,vt;
            #pragma unroll
            for(ushort u=0;u<2;u++){
                uint off=(p+u)*128+d*8;
                half4 a=0,b=0,x=0,y=0;
                if(p+u<n){
                    a=*reinterpret_cast<device const half4*>(key+off);
                    b=*reinterpret_cast<device const half4*>(key+off+4);
                    x=*reinterpret_cast<device const half4*>(val+off);
                    y=*reinterpret_cast<device const half4*>(val+off+4);
                }
                kt[u*2]=a.xy; kt[u*2+1]=a.zw;
                vt[u*2]=b.xy; vt[u*2+1]=b.zw;
                uint t=(pair*2+u)%8;
                uint idx=(pair/4*TD+d)*32;
                if (LAYOUT==2){
                    uint offset=(pair*2+u)*64+d*4;
                    vm[offset+0]=x.xy;vm[offset+1]=x.zw;
                    vm[offset+2]=y.xy;vm[offset+3]=y.zw;
                } else if(LAYOUT==3){
                    uint offset=pair/4*512+((d+(t*3))%16)*32+t*4;
                    vm[offset+0]=x.xy;vm[offset+1]=x.zw;
                    vm[offset+2]=y.xy;vm[offset+3]=y.zw;
                } else {
                    uint shift=LAYOUT==1?0:2*d;
                    vm[idx+((t+shift+0)&31)]=x.xy;
                    vm[idx+((t+shift+8)&31)]=x.zw;
                    vm[idx+((t+shift+16)&31)]=y.xy;
                    vm[idx+((t+shift+24)&31)]=y.zw;
                }
            }
            #pragma unroll
            for (ushort a=0;a<8;a++){
                uint idx=(d*TK+pair/4)*32;
                uint shift=LAYOUT==1?0:2*d;
                if(LAYOUT==2) idx=0;
                uint loc=LAYOUT==2 ? pair*128+d*8+a : idx+((4*a+pair%4+shift)&31);
                uint sub=(a/2)%2;
                km[loc]=a<4 ? half2(kt[sub][a%2],kt[sub+2][a%2])
                            : half2(vt[sub][a%2],vt[sub+2][a%2]);
            }
        }
        simdgroup_float8x8 score[TK];
        #pragma unroll
        for(ushort t=0;t<TK;t++) score[t]=simdgroup_float8x8(0.f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                uint shift=LAYOUT==1 ? 0 : 2*d;
                uint loc=LAYOUT==2 ? (4*t+two)*128+d*8+row :
                         (d*TK+t)*32+((4*row+two+shift)&31);
                half2 a=km[loc];
                simdgroup_half8x8 m;
                m.thread_elements()[0]=a.x; m.thread_elements()[1]=a.y;
                simdgroup_multiply_accumulate(score[t],query[d],m,score[t]);
            }
        }
        float2 scores[TK];
        float next=peak;
        #pragma unroll
        for(ushort t=0;t<TK;t++){
            float2 a=float2(score[t].thread_elements()[0],score[t].thread_elements()[1])*scl;
            if(base+BK>past){
                #pragma unroll
                for(ushort i=0;i<2;i++){
                    uint ix=base+t*8+col+i;
                    if(ix>=n || (ix>=past && (CAUSAL ? ix-past>at : !Tree[at*w+ix-past]))) a[i]=empty;
                }
            }
            next=max(next,max(a.x,a.y));
            scores[t]=a;
        }
        next=max(next,simd_shuffle_xor(next,ushort(1)));
        next=max(next,simd_shuffle_xor(next,ushort(8)));
        float adjustment=fast::exp2(peak-next);
        peak=next;
        float2 sum=0;
        #pragma unroll
        for(ushort t=0;t<TK;t++){
            float2 a=fast::exp2(scores[t]-next);
            sum+=a;
            score[t].thread_elements()[0]=a.x;
            score[t].thread_elements()[1]=a.y;
        }
        // Every lane in a row saw the same max. Delay the shuffle of lane sums
        // until the entire partition has been consumed.
        denom=fma(denom,adjustment,sum.x+sum.y);
        if(simd_any(adjustment!=1.f)){
            #pragma unroll
            for(ushort d=0;d<TD;d++){
                out[d].thread_elements()[0]*=adjustment;
                out[d].thread_elements()[1]*=adjustment;
            }
        }
        #pragma unroll
        for(ushort d=0;d<TD;d++){
            #pragma unroll
            for(ushort t=0;t<TK;t++){
                uint shift=LAYOUT==1 ? 0 : 2*d;
                uint loc=(t*TD+d)*32+((row+8*two+shift)&31);
                if(LAYOUT==2) loc=(t*8+row)*64+d*4+two;
                if(LAYOUT==3) loc=t*512+((d+(row*3))%16)*32+row*4+two;
                half2 a=vm[loc];
                simdgroup_half8x8 m;
                m.thread_elements()[0]=a.x; m.thread_elements()[1]=a.y;
                simdgroup_multiply_accumulate(out[d],score[t],m,out[d]);
            }
        }
    }
    denom+=simd_shuffle_xor(denom,ushort(1));
    denom+=simd_shuffle_xor(denom,ushort(8));
    if(index>=16*w) return;
    const uint dest=dst*PARTS+split;
    float keep=peak==empty ? 0.f : 1.f;
    if (two==0){
        Peaks[dest]=peak;
        Sums[dest]=denom*keep;
    }
    #pragma unroll
    for(ushort d=0;d<TD;d++){
        uint off=dest*128+d*8+col;
        Partials[off]=out[d].thread_elements()[0]*keep;
        Partials[off+1]=out[d].thread_elements()[1]*keep;
    }
