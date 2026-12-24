// Global attention for Muse Glimmer 1.5. Based on Apple's steel_attention.h
// from MLX 0.33.0, MIT, copyright 2024-26 Apple Inc., see licenses/MLX.txt.
// Q and K are RMS-normalized without learned weights. The query gain is 3.87.
// The worst-case scaled logit has magnitude 3.87*sqrt(128) < 44 before casting.
// Even with FP16 rounding the scores fit within [-45,45]. Keep probabilities,
// weighted values, partial sums and reduction in FP32. No running max needed.
    using namespace mlx::steel;
    constexpr short D = 128;
    constexpr short LDK = BK + PAD;
    constexpr short LDV = D + PAD;
    constexpr short LOAD = BQ*4;
    constexpr short TD = D/8;
    constexpr short TK = BK/8;
    constexpr float scale = 0.08838834764831845f * M_LOG2E_F;
    constexpr short sizeK = D * LDK;
    constexpr short sizeV = BK * LDV;
    static_assert(2*(sizeK+sizeV)<=32768, "Shared storage exceeded");
    const int W = Q_shape[2], n = Keys_shape[2], past = n-W;
    const int head = threadgroup_position_in_grid.y;
    const int idx = threadgroup_position_in_grid.x;
    const int blocks = (16*W+BQ-1)/BQ;
    const int part = idx/blocks;
    const int start = (idx%blocks)*BQ;
    const int tiles = (n+BK-1)/BK;
    const int lo = tiles*part/PARTS;
    int hi = tiles*(part+1)/PARTS;
    // Clip fully masked tiles when the group stays inside one query head.
    if (CAUSAL && start%W+BQ<=W) hi = min(hi,(past+start%W+BQ+BK-1)/BK);

    const uint group=simdgroup_index_in_threadgroup;
    const uint lane=thread_index_in_simdgroup;
    using In = BaseMMAFrag<half,8,8>;
    using Acc = BaseMMAFrag<float,8,8>;
    const short2 coord=Acc::get_coord(lane);
    const short r=coord.y,c=coord.x;
    const int row=start+group*8+r;
    const int query_row=row%W;
    const int flat=head*16*W+row;

    MMATile<half,1,1,In> queries[TD];
    MMATile<half,1,TK,In> keys;
    MMATile<half,1,1,In> values;
    MMATile<float,1,TK,Acc> scores;
    MMATile<float,1,TD,Acc> out;
    out.clear();
    #pragma unroll
    for(short d=0;d<TD;d++){
        half2 a=half2(0);
        if(row<16*W) a=*reinterpret_cast<device const half2*>(Q+flat*D+8*d+c);
        queries[d].frag_at(0,0)=a;
    }

    threadgroup half ks[sizeK];
    threadgroup half vs[sizeV];
    const device half* k=Keys+head*Keys_strides[1]+lo*BK*Keys_strides[2];
    const device half* v=Values+head*Values_strides[1]+lo*BK*Values_strides[2];
    using KLoader = BlockLoaderT<half,BK,D,1,LDK,0,LOAD,VEC>;
    using VLoader = BlockLoaderT<half,BK,D,LDV,1,0,LOAD,VEC>;
    KLoader lk(k, Keys_strides[2], ks, group, lane);
    VLoader lv(v, Values_strides[2], vs, group, lane);
    float2 denom=0;
    for(int block=lo;block<hi;block++){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if((block+1)*BK>n){
            lk.load_safe(short2(D,n%BK));
            lv.load_safe(short2(D,n%BK));
        }else{
            lk.load_unsafe();
            lv.load_unsafe();
        }
        scores.clear();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(short d=0;d<TD;d++){
            keys.template load<half,1,1,LDK,1>(&ks[(8*d+r)*LDK+c]);
            tile_matmad(scores,queries[d],keys,scores);
        }
        // No history mask is materialized. Inspect the final partial tile
        // and the tentative suffix only, including any padding beyond n.
        if((block+1)*BK>past){
            #pragma unroll
            for(short t=0;t<TK;t++){
                #pragma unroll
                for(short j=0;j<2;j++){
                    int col=block*BK+8*t+c+j-past;
                    if(col>=W || (col>=0 && (CAUSAL ? col>query_row : !Tree[query_row*W+col])))
                        scores.frag_at(0,t)[j]=-1e30f;
                }
            }
        }
        float2 sub=0;
        #pragma unroll
        for(short t=0;t<TK;t++){
            float2 weights=fast::exp2(scores.frag_at(0,t)*scale);
            sub+=weights;
            scores.frag_at(0,t)=weights;
        }
        denom+=sub;
        #pragma unroll
        for(short d=0;d<TD;d++){
            #pragma unroll
            for(short t=0;t<TK;t++){
                values.template load<half,1,1,LDV,1>(&vs[(t*8+r)*LDV+8*d+c]);
                Acc::mma(out.frag_at(0,d),scores.frag_at(0,t),values.frag_at(0,0),out.frag_at(0,d));
            }
        }
        lk.next();
        lv.next();
    }

    float sum=denom.x+denom.y;
    sum+=simd_shuffle_xor(sum,ushort(1));
    sum+=simd_shuffle_xor(sum,ushort(8));
    if(row>=16*W) return;
    const int at=flat*PARTS+part;
    if constexpr(PARTS!=1) {
        if(c==0) Sums[at]=sum;
    }
    #pragma unroll
    for(short d=0;d<TD;d++){
        float2 y=out.frag_at(0,d);
        if constexpr(PARTS==1){
            *reinterpret_cast<device half2*>(Partials+at*D+d*8+c)=half2(y/sum);
        }else{
            *reinterpret_cast<device float2*>(Partials+at*D+d*8+c)=y;
        }
    }
