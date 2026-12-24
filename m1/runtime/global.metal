// Adapted from Apple's MLX 0.33.0 steel_attention.h attention_split.
// Copyright © 2024-26 Apple Inc. MIT license, see licenses/MLX.txt.
// Glimmer 1.5 normalizes its target query and key heads before the
// query gain of 3.87. By Cauchy-Schwarz the scaled dot product has
// magnitude <= 3.87*sqrt(128), or < 45 with FP16 rounding. At up to
// 2^20 keys, exp(45)*65504*2^20 fits in FP32. Keep exponentials,
// partial sums and products in FP32, with one normalization at the end.
// Local target layers additionally rotate the heads in FP32. The rotation
// preserves norms. This bound does not hold for arbitrary input or for
// the assistant's learned head gains.
  using namespace mlx::steel;
  using T = half;
  using AccumType = float;
  constexpr int WM = BQ/8, BD = 128;
  const uint simd_lane_id = thread_index_in_simdgroup;
  const uint simd_group_id = simdgroup_index_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  const int n = int(Keys_shape[2]);
  const int tiles = (n+BK-1)/BK;
  const bool align_K = (n % BK == 0);
  constexpr short kFragSize = 8;
  constexpr int BV = BD;

  static_assert(BQ == WM * kFragSize, "Each simdgroup takes one row tile");

  // Specialize common verification widths. Irregular edit suffixes
  // share a pipeline to avoid a new compiler invocation for every length.
  const int W = STATIC_W ? STATIC_W : int(Q_shape[2]);
  const int qL = W;
  const int gqa = 16;
  const int n_rows = gqa * qL;
  const int row_blocks = (n_rows + BQ - 1) / BQ;

  const int split = tid.x / row_blocks;

  const int tq = BQ * (tid.x % row_blocks);
  const int kv_head = tid.y;
  const int batch = tid.z;

  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BV + padV;
  constexpr short tgp_mem_0 = (BK + padK) * (BD);
  constexpr short tgp_mem_1 = BK * (BV + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;

  threadgroup T KV_smem[tgp_mem_s];
  threadgroup T* Ks = KV_smem;
  static_assert((tgp_mem_s + tgp_mem_1) * sizeof(T) <= 32768, "K and V must fit");
  threadgroup T Vs[tgp_mem_1];

  const int kb_start = tiles * split / PARTS;
  int kb_end = tiles * (split + 1) / PARTS;
  if (CAUSAL && tq % W + BQ <= W) {
    kb_end = min(kb_end, (n - W + tq % W + BQ + BK - 1) / BK);
  }

  const device T* K = Keys + batch * Keys_strides[0] + kv_head * Keys_strides[1] +
      int64_t(kb_start) * BK * Keys_strides[2];
  const device T* V = Values + batch * Values_strides[0] + kv_head * Values_strides[1] +
      int64_t(kb_start) * BK * Values_strides[2];

  constexpr short kThreads = WM * 32;
  constexpr short kLoadThreads =
      kThreads >= 256 ? 256 : (kThreads >= 128 ? 128 : kThreads);
  const bool loads =
      kThreads == kLoadThreads || simd_group_id * 32 < kLoadThreads;

  using KBlockLoader = BlockLoaderT<
      /* typename T = */ T,
      /* short BROWS = */ BK,
      /* short BCOLS = */ BD,
      /* short kDstStrRow = */ 1,
      /* short kDstStrCol = */ LDK_tgp,
      /* short reduction_dim = */ 0,
      /* short tgp_size = */ kLoadThreads>;

  using VBlockLoader = BlockLoaderT<
      /* typename T = */ T,
      /* short BROWS = */ BK,
      /* short BCOLS = */ BV,
      /* short kDstStrRow = */ LDV_tgp,
      /* short kDstStrCol = */ 1,
      /* short reduction_dim = */ 0,
      /* short tgp_size = */ kLoadThreads>;

  KBlockLoader loader_k(
      K, Keys_strides[2], Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(
      V, Values_strides[2], Vs, simd_group_id, simd_lane_id);

  const AccumType scale = 0.08838834764831845f * M_LOG2E_F;

  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  using MMAFrag_in_t = BaseMMAFrag<T, kFragSize, kFragSize>;

  constexpr int TK = BK / kFragSize;
  constexpr int TD = BD / kFragSize;

  MMATile<T, 1, TK, MMAFrag_in_t> Ktile;
  MMATile<AccumType, 1, TK, MMAFrag_acc_t> Stile;
  MMATile<T, 1, 1, MMAFrag_in_t> Vtile;
  MMATile<AccumType, 1, TD, MMAFrag_acc_t> Otile;
  MMATile<T, 1, 1, MMAFrag_in_t> Qtiles[TD];

  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short tm = kFragSize * simd_group_id;

  const short Ks_offset = sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + sn;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  const int row = tq + tm + sm;
  const int r = row % qL;

  const bool row_valid = row < n_rows;
  const device T* q_src = Q + batch * Q_strides[0] +
      (kv_head * gqa + row / qL) * Q_strides[1] +
      r * Q_strides[2] + sn;
  STEEL_PRAGMA_UNROLL
  for (short dd = 0; dd < TD; dd++) {
    if (row_valid) {
      MMAFrag_in_t::load(
          Qtiles[dd].frag_at(0, 0),
          q_src + dd * kFragSize,
          Q_strides[2],
          Int<1>{});
    } else {
      Qtiles[dd].frag_at(0, 0) = typename MMAFrag_in_t::frag_type(0);
    }
  }

  AccumType sum_score = 0;

  for (int kb = kb_start; kb < kb_end; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loads) {
      if (!align_K && kb == ((n/BK))) {
        loader_k.load_safe(short2(BD, (n%BK)));
      } else {
        loader_k.load_unsafe();
      }
    }
    if (loads) {
      if (!align_K && kb == ((n/BK))) {
        loader_v.load_safe(short2(BV, (n%BK)));
      } else {
        loader_v.load_unsafe();
      }
    }

    Stile.clear();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(
          &Ks[Ks_offset + dd * Ks_tile_stride]);
      tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

    using stile_t = decltype(Stile);
    constexpr auto neg_inf = Limits<AccumType>::finite_min;

    if ((kb + 1) * BK > n - W || (WINDOW && kb * BK < n - WINDOW)) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          const int branch_col = col_pos + jj - (n - W);
          bool hidden = branch_col >= W;
          if (!hidden) {
            if constexpr (CAUSAL) {
              hidden = branch_col > r || (WINDOW && branch_col <= r - WINDOW);
            } else if constexpr (WINDOW != 0) {
              hidden = !Tree[r*n + col_pos + jj];
            } else if (branch_col >= 0) {
              hidden = !Tree[r*W + branch_col];
            }
          }
          if (hidden) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

    float2 tmp = 0;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TK; j++) {
      float2 prob = fast::exp2(Stile.frag_at(0, j));
      tmp += prob;
      Stile.frag_at(0, j) = prob;
    }
    sum_score += tmp.x + tmp.y;
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        Vtile.template load<T, 1, 1, LDV_tgp, 1>(
            &Vs[Vs_offset + ik * kFragSize * LDV_tgp + id * kFragSize]);
        MMAFrag_acc_t::mma(
            Otile.frag_at(0, id),
            Stile.frag_at(0, ik),
            Vtile.frag_at(0, 0),
            Otile.frag_at(0, id));
      }
    }

    loader_k.next();
    loader_v.next();
  }

  // Only the suffix can be masked. An entirely masked partition
  // contributes zero to both sums. Every complete row sees its own key.
  sum_score += simd_shuffle_xor(sum_score, ushort(1));
  sum_score += simd_shuffle_xor(sum_score, ushort(8));
  if (!row_valid) {
    return;
  }

  const int index = ((kv_head * gqa) * qL + row) * PARTS + split;
  if constexpr (PARTS > 1) {
    if (sn == 0) Sums[index] = sum_score;
  }
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TD; id++) {
    float2 y = Otile.frag_at(0, id);
    const int offset = index * BD + id * kFragSize + sn;
    if constexpr (PARTS == 1) {
      *reinterpret_cast<device half2*>(Partials + offset) = half2(y / sum_score);
    } else {
      *reinterpret_cast<device float2*>(Partials + offset) = y;
    }
  }
