// Adapted from Apple's MLX 0.33.0 steel_attention.h attention_split.
// Copyright © 2024-26 Apple Inc. MIT license, see licenses/MLX.txt.
// Changes include an arbitrary tree on the last W columns, balanced splits,
// strided inputs, and base-2 partial maxima for the second pass.
// On M1, bring in K and V together. Separate shared tiles let the same
// SIMD group keep all 128 channels and skip unchanged softmax rescaling.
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
  static_assert(WN == 1 || WN == 2, "A row tile spans one or two simdgroups");
  static_assert(BQ == WM * kFragSize, "Each simdgroup takes one row tile");

  const int qL = W;
  const int gqa = 16;
  const int n_rows = gqa * qL;
  const int row_blocks = (n_rows + BQ - 1) / BQ;

  const int split = tid.x / row_blocks;
  constexpr int blocks = PARTS;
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
  const int kb_end = tiles * (split + 1) / PARTS;

  const device T* K = Keys + batch * Keys_strides[0] + kv_head * Keys_strides[1] +
      int64_t(kb_start) * BK * Keys_strides[2];
  const device T* V = Values + batch * Values_strides[0] + kv_head * Values_strides[1] +
      int64_t(kb_start) * BK * Values_strides[2];

  constexpr short kThreads = WM * WN * 32;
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
  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;
  constexpr int TVh = BV / (kFragSize * WN);
  constexpr int BVh = BV / WN;

  MMATile<T, 1, TK, MMAFrag_in_t> Ktile;
  MMATile<AccumType, 1, TK, MMAFrag_acc_t> Stile;
  MMATile<T, 1, 1, MMAFrag_in_t> Vtile;
  MMATile<AccumType, 1, TVh, MMAFrag_acc_t> Otile;
  MMATile<T, 1, 1, MMAFrag_in_t> Qtiles[TDh];

  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short row_group = simd_group_id / WN;
  const short d_half = simd_group_id % WN;
  const short tm = kFragSize * row_group;

  const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  const int row = tq + tm + sm;
  const int r = row % qL;

  const bool row_valid = row < n_rows;
  const device T* q_src = Q + batch * Q_strides[0] +
      (kv_head * gqa + row / qL) * Q_strides[1] +
      r * Q_strides[2] + d_half * BDh + sn;
  STEEL_PRAGMA_UNROLL
  for (short dd = 0; dd < TDh; dd++) {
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

  AccumType max_score = Limits<AccumType>::finite_min;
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
    for (short dd = 0; dd < TDh; dd++) {
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(
          &Ks[Ks_offset + dd * Ks_tile_stride]);
      tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
    }

    if constexpr (WN == 2) {
      constexpr int s_xchg_stride = decltype(Stile)::kElemsPerTile * 32;
      constexpr int s_xchg_size = WM * WN * s_xchg_stride;
      static_assert(
          s_xchg_size * sizeof(AccumType) <= tgp_mem_s * sizeof(T),
          "The score exchange must fit in KV_smem");

      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup AccumType* s_xchg =
          reinterpret_cast<threadgroup AccumType*>(KV_smem);
      threadgroup AccumType* slot =
          s_xchg + (row_group * WN + d_half) * s_xchg_stride;
      const short base = short(simd_lane_id) * decltype(Stile)::kElemsPerTile;

      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        slot[base + ii] = Stile.elems()[ii];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const threadgroup AccumType* peer =
          s_xchg + (row_group * WN + 1 - d_half) * s_xchg_stride;
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] += peer[base + ii];
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

    using stile_t = decltype(Stile);
    constexpr auto neg_inf = Limits<AccumType>::finite_min;

    if (!align_K && kb == ((n/BK))) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        short col_pos = sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          if ((col_pos + jj) >= (n%BK)) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

    if ((kb + 1) * BK > (n - W)) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          const int branch_col = col_pos + jj - (n - W);
          if (branch_col >= W || (branch_col >= 0 && !Tree[r * W + branch_col])) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

    AccumType new_max = max_score;
    Stile.template row_reduce<MaxOp>(&new_max);
    Stile.template row_bin_op<ExpSubOp>(&new_max);
    AccumType factor = fast::exp2(max_score - new_max);
    max_score = new_max;

    AccumType sum_score_tmp = 0;
    Stile.template row_reduce<SumOp>(&sum_score_tmp);
    sum_score = sum_score * factor + sum_score_tmp;

    if (simd_any(factor != 1.0f)) {
      Otile.template row_bin_op<MulOp>(&factor);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TVh; id++) {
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

  AccumType keep = (max_score == Limits<AccumType>::finite_min) ? 0 : 1;
  sum_score *= keep;
  Otile.template row_bin_op<MulOp>(&keep);

  if (!row_valid) {
    return;
  }

  const int64_t idx = (int64_t(batch) * 32 + kv_head * gqa) * qL + row;
  if (d_half == 0 && sn == 0) {
    Sums[idx * blocks + split] = sum_score;
    Peaks[idx * blocks + split] = max_score;
  }

  device float* O = Partials + (idx * blocks + split) * BD + d_half * BVh + sn;
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TVh; id++) {
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < 2; jj++) {
      O[id * kFragSize + jj] = Otile.frag_at(0, id)[jj];
    }
  }
