
// ---------------------------------------------------------------------------------------------------
// Entry points. One dispatch per round: each threadgroup of 256 threads evaluates 256 hypotheses of
// one item (gid.y), reduces to the threadgroup's best (keeping the lower hypothesis index on ties),
// and writes one JpoBlockBest entry, whose model comes from the winning thread. The host reduces the few
// blocks per item. It does not solve the winner again: rounded differently, it could miss the root.

struct JpoItem {
  uint first;      // first point of the problem
  uint n;          // points
  uint problem;    // sample counter
  uint iter0;
  uint count;      // hypotheses of this item (<= round)
  float inv_sq_thr;
  float bound;
  uint pre_k;      // early rejection (kernels.inc, "Scores")
  uint pre_min;
  uint pad;
};

struct JpoParams {
  uint seed;
  uint blocks_per_item;  // threadgroups along x per item
};

struct JpoBlockBest {
  float score;
  uint h;
  int sol;
  uint pad;
  float model[12];
};

static inline void jpo_reduce_block(uint lid, uint tid_x, float sc, int s, const thread float* model, uint out_idx, uint half_block,
                                    threadgroup float* tg_score, threadgroup uint* tg_h,
                                    threadgroup int* tg_sol, device JpoBlockBest* out) {
  tg_score[lid] = s >= 0 ? sc : JPO_BIG;
  tg_h[lid] = tid_x;
  tg_sol[lid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = half_block; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      int sb = tg_sol[lid + stride];
      if (sb >= 0) {
        float sc_a = tg_score[lid];
        float sc_b = tg_score[lid + stride];
        int sa = tg_sol[lid];
        uint ha = tg_h[lid];
        uint hb = tg_h[lid + stride];
        if (sa < 0 || sc_b < sc_a || (sc_b == sc_a && hb < ha)) {
          tg_score[lid] = sc_b;
          tg_h[lid] = hb;
          tg_sol[lid] = sb;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0u) {
    out[out_idx].score = tg_score[0];
    out[out_idx].h = tg_h[0];
    out[out_idx].sol = tg_sol[0];
    out[out_idx].pad = 0u;
  }
  if (s >= 0 && tid_x == tg_h[0]) {
    for (int i = 0; i < 12; ++i) out[out_idx].model[i] = model[i];
  }
}

kernel void jpo_round_rel(const device float* pts [[buffer(0)]], const device JpoItem* items [[buffer(1)]],
                          device JpoBlockBest* out [[buffer(2)]], constant JpoParams& prm [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]], uint2 tg_id [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float tg_score[64];
  threadgroup uint tg_h[64];
  threadgroup int tg_sol[64];
  JpoItem it = items[tg_id.y];
  int s = -1;
  float sc = JPO_BIG;
  float model[12];
  if (gid.x < it.count) {
    sc = jpo_rel_hypothesis(pts, it.first * JPO_REL_STRIDE, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                            it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s, model);
  }
  jpo_reduce_block(lid, gid.x, sc, s, model, tg_id.y * prm.blocks_per_item + tg_id.x, 32u, tg_score, tg_h, tg_sol, out);
}

kernel void jpo_round_abs(const device float* pts [[buffer(0)]], const device JpoItem* items [[buffer(1)]],
                          device JpoBlockBest* out [[buffer(2)]], constant JpoParams& prm [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]], uint2 tg_id [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float tg_score[256];
  threadgroup uint tg_h[256];
  threadgroup int tg_sol[256];
  JpoItem it = items[tg_id.y];
  int s = -1;
  float sc = JPO_BIG;
  float model[12];
  if (gid.x < it.count) {
    sc = jpo_abs_hypothesis(pts, it.first * JPO_ABS_STRIDE, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                            it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s, model);
  }
  jpo_reduce_block(lid, gid.x, sc, s, model, tg_id.y * prm.blocks_per_item + tg_id.x, 128u, tg_score, tg_h, tg_sol, out);
}
