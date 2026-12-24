// One SIMD group computes 8 * ROWS tokens by 8 * STRIPS channels.
    const uint tile=(tid/32)*STRIPS;
    if(tile*8>=N) return;
    const uint r=((lane>>2)&4u)|((lane>>1)&3u);
    const uint c=((lane>>1)&4u)|((lane&1u)<<1);
    float2 total[ROWS][STRIPS]={};
    for(uint g=G*slice/NS;g<G*(slice+1)/NS;g++){
        simdgroup_float8x8 acc[ROWS][STRIPS];
        #pragma unroll
        for(uint j=0;j<ROWS;j++)
            for(uint t=0;t<STRIPS;t++) acc[j][t]=simdgroup_float8x8(0.0f);
        #pragma unroll 2
        for(uint b=0;b<8;b++){
            uint word=(((tile/4*G+g)*8+b)*32+lane)*4+tile%4;
            uint words[STRIPS];
            #pragma unroll
            for(uint t=0;t<STRIPS;t++)
                words[t]=w[word+(t&3)+(t>>2)*G*1024];
            #pragma unroll
            for(uint i=0;i<4;i++){
                simdgroup_half8x8 a[ROWS];
                uint off=((g*8+b)*32+i*8)*(TILED ? 8 : 1);
                uint stride=TILED ? 8 : K;
                if(ROWS==1){
                    // A target fragment occupies one contiguous 128-byte block.
                    // The drafter supplies row-major FP16 activations.
                    half2 z=*reinterpret_cast<device const half2*>(x+off+r*stride+c);
                    a[0].thread_elements()[0]=z.x;
                    a[0].thread_elements()[1]=z.y;
                } else {
                    #pragma unroll
                    for(uint j=0;j<ROWS;j++)
                        simdgroup_load(a[j],x+8*j*K+off,stride);
                }
                #pragma unroll
                for(uint t=0;t<STRIPS;t++){
                    uint u=(words[t]>>(4*i))&0x000f000fu;
#if LIFT
                    half2 z=as_type<half2>(0x54005400u|(u<<4));
#else
                    half2 z=half2(half(u&15u),half(u>>16));
#endif
                    simdgroup_half8x8 q;
                    q.thread_elements()[0]=z.x;
                    q.thread_elements()[1]=z.y;
                    #pragma unroll
                    for(uint j=0;j<ROWS;j++)
                        simdgroup_multiply_accumulate(acc[j][t],a[j],q,acc[j][t]);
                }
            }
        }
        #pragma unroll
        for(uint t=0;t<STRIPS;t++){
            uint n=(tile+t)*8+c;
            float2 so0=float2(meta[g*N+n]), so1=float2(meta[g*N+n+1]);
            #pragma unroll
            for(uint j=0;j<ROWS;j++){
                float s=float(sums[(r+8*j)*G+g]);
                float2 d=float2(acc[j][t].thread_elements()[0],acc[j][t].thread_elements()[1]);
#if LIFT
                d-=float2(64.0f*s);
#endif
                d=fma(float2(so0.y,so1.y),float2(s),d);
                total[j][t]=fma(float2(so0.x,so1.x),d,total[j][t]);
            }
        }
    }
    #pragma unroll
    for(uint j=0;j<ROWS;j++){
        uint row=r+8*j;
        for(uint t=0;t<STRIPS;t++){
            uint n=(tile+t)*8+c;
            float2 v=total[j][t]*xs[row];
            out[row*N+n]=v.x; out[row*N+n+1]=v.y;
        }
    }
