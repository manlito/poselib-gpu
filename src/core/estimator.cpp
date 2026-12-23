#include "core/estimator.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/geometry.h"

namespace jpo {

namespace {

const double kDynTrialsMult = 3.0;  // as PoseLib
const int kLoIterations = 25;       // refinement steps of a local optimization
const int kFinalIterations = 100;

struct State {
  uint32_t first = 0, n = 0;
  double sq_thr = 1.0;  // squared threshold on the normalized image plane
  bool active = false;
  bool has_model = false;
  bool on_gpu = false;
  uint32_t iters = 0;
  uint32_t dyn_max = 0;
  double best_minimal = kNoScore;  // best score a minimal sample reached: the bound of the next rounds
  size_t minimal_inliers = 0;      // inliers of that sample's model: sets the early rejection test
  double best_score = kNoScore;
  size_t best_inliers = 0;
  Pose best;
};

uint32_t dynamic_max_iter(size_t inliers, size_t n, int sample, double log_missing, uint32_t min_it, uint32_t max_it) {
  if (inliers < static_cast<size_t>(sample) || n < static_cast<size_t>(sample)) return max_it;
  double p = 1.0;
  for (int i = 0; i < sample; ++i) p *= static_cast<double>(inliers - i) / static_cast<double>(n - i);
  if (p >= 0.9999) return min_it;
  if (p <= 0.0001) return max_it;
  const double it = std::ceil(log_missing / std::log(1.0 - p) * kDynTrialsMult);
  if (!(it < static_cast<double>(max_it))) return max_it;
  return std::max(min_it, static_cast<uint32_t>(it));
}

// The most iterations any problem of the call may draw. With min_inlier_ratio r set, a problem whose
// inlier ratio is at least r has drawn an all-inlier sample with the requested confidence after
// log(1 - confidence) / log(1 - r^s) iterations; one that is still running then is taken to be below r
// and stops with what it has. Everything that follows (the stopping rule, the work `auto` counts
// before moving a problem to the GPU, the early rejection floor) uses this cap as the budget.
uint32_t iteration_cap(const jpo_ransac_options& opt, int sample, double log_missing) {
  const uint32_t max_it = opt.max_iterations;
  if (!(opt.min_inlier_ratio > 0.0)) return max_it;
  const double p = std::pow(opt.min_inlier_ratio, sample);
  const double it = std::ceil(log_missing / std::log1p(-p));
  if (!(it < static_cast<double>(max_it))) return max_it;
  return std::max(std::min(opt.min_iterations, max_it), static_cast<uint32_t>(it));
}

// The early rejection test of a round (kernels.inc, "Scores"): a hypothesis is scored on pre_k points
// first and dropped if it has fewer than pre_min inliers there. With f the inlier ratio of the best
// minimal model so far, a hypothesis as good as that one has about Binomial(pre_k, f) inliers in the
// subset; pre_min is 3.1 standard deviations below the mean, which it passes with probability 0.999.
//
// Before any model exists, and for pairs that do not match at all, f is the smallest inlier ratio the
// iteration budget could find: below f_floor the expected number of all-inlier samples in max_it draws
// is under 0.05, so a model that sparse would not have been drawn anyway.
//
// Problems too small for the test to save work get none.
void early_rejection(uint32_t n, size_t best_inliers, double f_floor, uint32_t* pre_k, uint32_t* pre_min) {
  *pre_k = 0;
  *pre_min = 0;
  if (n < 256) return;
  const double f = std::min(0.999, std::max(static_cast<double>(best_inliers) / n, f_floor));
  uint32_t k = std::min<uint32_t>(256, std::max<uint32_t>(64, n / 8 / 16 * 16));
  double m = std::floor(k * f - 3.1 * std::sqrt(k * f * (1.0 - f)));
  if (m < 1.0 && n >= 512) {
    // Low f_floor (e.g. PnP with no model yet): a larger prefix still rejects random poses early.
    const uint32_t max_k = std::min<uint32_t>(1024, (n / 2) / 16 * 16);
    for (uint32_t try_k : {512u, 1024u}) {
      if (try_k <= k || try_k > max_k) continue;
      const double tm = std::floor(try_k * f - 3.1 * std::sqrt(try_k * f * (1.0 - f)));
      if (tm >= 1.0) {
        k = try_k;
        m = tm;
        break;
      }
    }
  }
  if (m < 1.0) return;
  *pre_k = k;
  *pre_min = static_cast<uint32_t>(m);
}

const double kNear = 5.0;  // points within this many squared thresholds take part in a refinement

// Buffers of one thread; they only grow.
struct Scratch {
  std::vector<double> near_a;
  std::vector<double> near_b;
  std::vector<uint8_t> mask_a;
  std::vector<uint8_t> mask_b;
};
template <class T>
T* room(std::vector<T>& v, size_t n) {
  if (v.size() < n) v.resize(n);
  return v.data();
}
Scratch& scratch() {
  static thread_local Scratch s;
  return s;
}

// A model from a backend, scored in double and locally optimized.
void consider_relative(State& st, const double* pts, const double* model) {
  const double* p = pts + 4 * static_cast<size_t>(st.first);
  for (int i = 0; i < 12; ++i)
    if (!std::isfinite(model[i])) return;
  Pose cand;
  for (int i = 0; i < 9; ++i) cand.R[i] = model[i];
  for (int i = 0; i < 3; ++i) cand.t[i] = model[9 + i];
  double q[4];
  rotmat_to_quat(cand.R, q);  // a float model is only nearly a rotation
  quat_to_rotmat(q, cand.R);
  ScoreOutput out;
  out.near = room(scratch().near_a, 4 * static_cast<size_t>(st.n));
  out.near_sq_thr = kNear * st.sq_thr;
  const double cs = score_relpose(cand, p, st.n, st.sq_thr, &out);
  st.minimal_inliers = out.n_inliers;
  if (cs < st.best_score) {
    st.best_score = cs;
    st.best_inliers = out.n_inliers;
    st.best = cand;
    st.has_model = true;
  }
  if (out.n_near > 5) {
    refine_relpose(&cand, out.near, out.n_near, st.sq_thr, kLoIterations);
    ScoreOutput refined;
    const double s = score_relpose(cand, p, st.n, st.sq_thr, &refined);
    if (s < st.best_score) {
      st.best_score = s;
      st.best_inliers = refined.n_inliers;
      st.best = cand;
      st.has_model = true;
    }
  }
}

void consider_absolute(State& st, const double* pts, const double* model) {
  const double* p = pts + 5 * static_cast<size_t>(st.first);
  Pose cand;
  for (int i = 0; i < 9; ++i) cand.R[i] = model[i];
  for (int i = 0; i < 3; ++i) cand.t[i] = model[9 + i];
  for (int i = 0; i < 12; ++i)
    if (!std::isfinite(model[i])) return;
  double q[4];
  rotmat_to_quat(cand.R, q);  // a float model is only nearly a rotation
  quat_to_rotmat(q, cand.R);
  ScoreOutput out;
  out.near = room(scratch().near_a, 5 * static_cast<size_t>(st.n));
  out.near_sq_thr = kNear * st.sq_thr;
  double s = score_abspose(cand, p, st.n, st.sq_thr, &out);
  st.minimal_inliers = out.n_inliers;
  if (s < st.best_score) {
    st.best_score = s;
    st.best_inliers = out.n_inliers;
    st.best = cand;
    st.has_model = true;
  }
  if (out.n_near > 3) {
    refine_abspose(&cand, out.near, out.n_near, st.sq_thr, kLoIterations);
    ScoreOutput refined;
    s = score_abspose(cand, p, st.n, st.sq_thr, &refined);
    if (s < st.best_score) {
      st.best_score = s;
      st.best_inliers = refined.n_inliers;
      st.best = cand;
      st.has_model = true;
    }
  }
}

// The loop over rounds, the same for both estimators.
void run_rounds(Kind kind, const Route& route, ThreadPool* pool, std::vector<State>& states,
                const std::vector<double>& pts, size_t n_points, const jpo_ransac_options& opt, BatchStats* stats) {
  const int sample = kind_sample_size(kind);
  const double log_missing = std::log(std::max(1.0 - opt.confidence, 1e-300));
  const uint32_t min_it = std::min(opt.min_iterations, opt.max_iterations);
  const uint32_t max_it = iteration_cap(opt, sample, log_missing);
  const double f_floor = std::pow(0.05 / std::max<double>(max_it, 1.0), 1.0 / sample);
  Backend* cpu = route.cpu;
  Backend* gpu = route.gpu;
  if (cpu) cpu->set_points(kind, pts.data(), n_points);
  bool gpu_has_points = false;
  uint32_t cpu_iterations = route.cpu_iterations;
  uint32_t gpu_min_remaining = route.gpu_min_remaining;
  uint64_t gpu_min_total = route.gpu_min_total;
  // The short CPU phase of a one-round budget costs a CPU round of its own, so it is only taken when
  // the batch could reach the GPU at all: every problem still running after it would need
  // one_round_gpu_min_total hypotheses between them.
  size_t n_start = 0;
  for (const State& st : states) n_start += st.active ? 1 : 0;
  if (cpu && gpu && route.one_round_cpu_iterations > 0 && max_it <= gpu->round_size(1, 0) &&
      max_it > route.one_round_cpu_iterations &&
      static_cast<uint64_t>(n_start) * (max_it - route.one_round_cpu_iterations) >= route.one_round_gpu_min_total) {
    cpu_iterations = route.one_round_cpu_iterations;
    gpu_min_remaining = route.one_round_gpu_min_remaining;
    gpu_min_total = route.one_round_gpu_min_total;
  } else if (cpu && gpu && cpu_iterations != 0xffffffffu) {
    // With fewer problems than threads the CPU widens a round so every thread has a chunk; ending the
    // CPU phase inside that first round would leave threads idle for the same wall time and cost an
    // easy problem a second round. So the phase lasts at least the CPU's first round.
    cpu_iterations = std::max(cpu_iterations, cpu->round_size(n_start, 0));
  }

  std::vector<RoundItem> items[2];
  std::vector<RoundResult> results[2];
  std::vector<uint32_t> index[2];
  for (;;) {
    size_t n_active = 0;
    for (const State& st : states) n_active += st.active ? 1 : 0;
    if (n_active == 0) break;
    for (int b = 0; b < 2; ++b) {
      items[b].clear();
      index[b].clear();
    }
    // Where each active problem runs this round.
    size_t count_b[2] = {0, 0};
    if (gpu && !cpu) {
      for (State& st : states) st.on_gpu = true;
    } else if (gpu) {
      uint64_t total = 0;
      for (const State& st : states) {
        if (!st.active || st.on_gpu || st.iters < cpu_iterations) continue;
        const uint32_t need = std::min(max_it, std::max(min_it, st.dyn_max) + 1);
        if (need - st.iters >= gpu_min_remaining) total += need - st.iters;
      }
      if (total >= gpu_min_total && total > 0) {
        for (State& st : states) {
          if (!st.active || st.on_gpu || st.iters < cpu_iterations) continue;
          const uint32_t need = std::min(max_it, std::max(min_it, st.dyn_max) + 1);
          if (need - st.iters >= gpu_min_remaining) st.on_gpu = true;
        }
      }
    }
    for (const State& st : states)
      if (st.active) count_b[st.on_gpu ? 1 : 0] += 1;
    for (size_t i = 0; i < states.size(); ++i) {
      State& st = states[i];
      if (!st.active) continue;
      const int b = st.on_gpu ? 1 : 0;
      const uint32_t need = std::min(max_it, std::max(min_it, st.dyn_max) + 1);
      uint32_t count = std::min((b == 0 ? cpu : gpu)->round_size(count_b[b], st.iters), need - st.iters);
      // The CPU phase ends exactly at cpu_iterations so that a problem can move to the GPU there. A
      // problem that cannot (need never grows, so it would have fewer than gpu_min_remaining left) keeps
      // its whole CPU round instead of paying for an extra one.
      if (b == 0 && gpu && st.iters < cpu_iterations &&
          static_cast<uint64_t>(need) >= static_cast<uint64_t>(cpu_iterations) + gpu_min_remaining)
        count = std::min(count, cpu_iterations - st.iters);
      RoundItem it;
      it.problem = static_cast<uint32_t>(i);
      it.first = st.first;
      it.n = st.n;
      it.iter0 = st.iters;
      it.count = count;
      it.inv_sq_thr = 1.0 / st.sq_thr;
      it.bound = st.best_minimal;
      early_rejection(st.n, st.minimal_inliers, f_floor, &it.pre_k, &it.pre_min);
      items[b].push_back(it);
      index[b].push_back(static_cast<uint32_t>(i));
    }
    for (int b = 0; b < 2; ++b) {
      if (items[b].empty()) continue;
      Backend* be = b == 0 ? cpu : gpu;
      if (b == 1 && !gpu_has_points) {
        gpu->set_points(kind, pts.data(), n_points);
        gpu_has_points = true;
      }
      results[b].resize(items[b].size());
      be->run_round(items[b].data(), items[b].size(), results[b].data());
      if (stats) {
        uint64_t h = 0;
        for (const RoundItem& it : items[b]) h += it.count;
        (b == 0 ? stats->cpu_hypotheses : stats->gpu_hypotheses) += h;
      }
      const std::vector<RoundItem>& its = items[b];
      const std::vector<RoundResult>& res = results[b];
      pool->parallel_for(its.size(), [&](size_t k) {
        State& st = states[its[k].problem];
        const RoundResult& r = res[k];
        st.iters += its[k].count;
        if (r.sol >= 0 && r.score < st.best_minimal) {
          st.best_minimal = r.score;
          if (kind == Kind::Relative)
            consider_relative(st, pts.data(), r.model);
          else
            consider_absolute(st, pts.data(), r.model);
          st.dyn_max = dynamic_max_iter(st.best_inliers, st.n, sample, log_missing, min_it, max_it);
        }
        if (st.iters >= max_it || (st.iters > min_it && st.iters > st.dyn_max)) st.active = false;
      });
    }
    if (stats) stats->rounds += 1;
  }
}

void fail_result(jpo_pose_result* r, int status) {
  for (int i = 0; i < 7; ++i) r->pose[i] = 0.0;
  r->pose[0] = 1.0;
  r->score = 0.0;
  r->median_tri_angle_deg = 0.0;
  r->n_inliers = 0;
  r->iterations = 0;
  r->status = status;
  r->reserved = 0;
}

}  // namespace

void estimate_relative(const Route& route, ThreadPool* pool, const jpo_pairs& pairs, const jpo_ransac_options& opt,
                       jpo_pose_result* results, uint8_t* inliers, BatchStats* stats) {
  const size_t B = pairs.n_pairs;
  const size_t total = B ? pairs.offsets[B] : 0;
  static thread_local std::vector<double> pts;
  pts.resize(total * 4);
  double* const pts_data = pts.data();
  std::vector<State> states(B);
  pool->parallel_for(B, [&](size_t i) {
    State& st = states[i];
    const uint32_t o0 = pairs.offsets[i], o1 = pairs.offsets[i + 1];
    const jpo_camera& ca = pairs.cameras[pairs.camera_a[i]];
    const jpo_camera& cb = pairs.cameras[pairs.camera_b[i]];
    st.first = o0;
    st.n = o1 - o0;
    const double scale = 0.5 * (1.0 / camera_focal(ca) + 1.0 / camera_focal(cb));
    st.sq_thr = (opt.max_error_px * scale) * (opt.max_error_px * scale);
    for (uint32_t k = o0; k < o1; ++k) {
      double* p = pts_data + 4 * static_cast<size_t>(k);
      camera_unproject(ca, pairs.xy_a[2 * k], pairs.xy_a[2 * k + 1], p, p + 1);
      camera_unproject(cb, pairs.xy_b[2 * k], pairs.xy_b[2 * k + 1], p + 2, p + 3);
    }
    st.active = st.n >= 5 && opt.max_iterations > 0;
    st.dyn_max = opt.max_iterations;
  });

  run_rounds(Kind::Relative, route, pool, states, pts, total, opt, stats);

  pool->parallel_for(B, [&](size_t i) {
    State& st = states[i];
    jpo_pose_result* r = &results[i];
    uint8_t* mask = inliers ? inliers + st.first : nullptr;
    if (st.n < 5) {
      if (mask) std::fill(mask, mask + st.n, static_cast<uint8_t>(0));
      return fail_result(r, JPO_TOO_FEW_POINTS);
    }
    if (!st.has_model) {
      if (mask) std::fill(mask, mask + st.n, static_cast<uint8_t>(0));
      fail_result(r, JPO_NO_MODEL);
      r->iterations = st.iters;
      return;
    }
    const double* p = pts_data + 4 * static_cast<size_t>(st.first);
    Scratch& sc = scratch();
    uint8_t* m = mask ? mask : room(sc.mask_a, st.n);
    Pose pose = st.best;
    ScoreOutput out;
    out.inliers = m;
    if (opt.refine) {
      out.near = room(sc.near_a, 4 * static_cast<size_t>(st.n));
      out.near_sq_thr = kNear * st.sq_thr;
    }
    double score = score_relpose(pose, p, st.n, st.sq_thr, &out);
    size_t n_inl = out.n_inliers;
    if (opt.refine && out.n_near > 5) {
      Pose cand = pose;
      refine_relpose(&cand, out.near, out.n_near, st.sq_thr, kFinalIterations);
      ScoreOutput refined;
      refined.inliers = room(sc.mask_b, st.n);
      const double s = score_relpose(cand, p, st.n, st.sq_thr, &refined);
      if (s <= score) {
        pose = cand;
        score = s;
        n_inl = refined.n_inliers;
        std::copy(refined.inliers, refined.inliers + st.n, m);
      }
    }
    rotmat_to_quat(pose.R, r->pose);
    for (int k = 0; k < 3; ++k) r->pose[4 + k] = pose.t[k];
    r->score = score * opt.max_error_px * opt.max_error_px;
    r->n_inliers = static_cast<uint32_t>(n_inl);
    r->iterations = st.iters;
    r->median_tri_angle_deg = median_triangulation_angle(pose, p, st.n, m);
    r->reserved = 0;
    r->status = JPO_OK;
    if (n_inl <= 5) {
      r->status = JPO_NO_MODEL;
    } else {
      // The baseline is not observable when the two rays of a typical inlier are parallel to within a
      // few thresholds: ten, since the inliers that pass the cheirality test are the ones noise spread.
      const double limit = 10.0 * std::atan(std::sqrt(st.sq_thr)) * 180.0 / 3.14159265358979323846;
      if (r->median_tri_angle_deg < limit) r->status = JPO_DEGENERATE;
    }
  });
}

void estimate_absolute(const Route& route, ThreadPool* pool, const jpo_resections& res, const jpo_ransac_options& opt,
                       jpo_pose_result* results, uint8_t* inliers, BatchStats* stats) {
  const size_t B = res.n_images;
  const size_t total = B ? res.offsets[B] : 0;
  static thread_local std::vector<double> pts;
  pts.resize(total * 5);
  double* const pts_data = pts.data();
  std::vector<State> states(B);
  // World points are centred and scaled per problem, so the float kernels see well-conditioned numbers.
  std::vector<double> centre(3 * B), scale(B);
  pool->parallel_for(B, [&](size_t i) {
    State& st = states[i];
    const uint32_t o0 = res.offsets[i], o1 = res.offsets[i + 1];
    const jpo_camera& cam = res.cameras[res.camera[i]];
    st.first = o0;
    st.n = o1 - o0;
    const double thr = opt.max_error_px / camera_focal(cam);
    st.sq_thr = thr * thr;
    double c[3] = {0.0, 0.0, 0.0};
    for (uint32_t k = o0; k < o1; ++k)
      for (int d = 0; d < 3; ++d) c[d] += res.xyz[3 * static_cast<size_t>(k) + d];
    if (st.n)
      for (int d = 0; d < 3; ++d) c[d] /= st.n;
    double spread = 0.0;
    for (uint32_t k = o0; k < o1; ++k)
      for (int d = 0; d < 3; ++d) {
        const double v = res.xyz[3 * static_cast<size_t>(k) + d] - c[d];
        spread += v * v;
      }
    spread = st.n ? std::sqrt(spread / st.n) : 0.0;
    const double s = spread > 0.0 && std::isfinite(spread) ? 1.0 / spread : 1.0;
    for (int d = 0; d < 3; ++d) centre[3 * i + d] = std::isfinite(c[d]) ? c[d] : 0.0;
    scale[i] = s;
    for (uint32_t k = o0; k < o1; ++k) {
      double* p = pts_data + 5 * static_cast<size_t>(k);
      camera_unproject(cam, res.xy[2 * k], res.xy[2 * k + 1], p, p + 1);
      for (int d = 0; d < 3; ++d) p[2 + d] = (res.xyz[3 * static_cast<size_t>(k) + d] - centre[3 * i + d]) * s;
    }
    st.active = st.n >= 3 && opt.max_iterations > 0;
    st.dyn_max = opt.max_iterations;
  });

  run_rounds(Kind::Absolute, route, pool, states, pts, total, opt, stats);

  pool->parallel_for(B, [&](size_t i) {
    State& st = states[i];
    jpo_pose_result* r = &results[i];
    uint8_t* mask = inliers ? inliers + st.first : nullptr;
    if (st.n < 3) {
      if (mask) std::fill(mask, mask + st.n, static_cast<uint8_t>(0));
      return fail_result(r, JPO_TOO_FEW_POINTS);
    }
    if (!st.has_model) {
      if (mask) std::fill(mask, mask + st.n, static_cast<uint8_t>(0));
      fail_result(r, JPO_NO_MODEL);
      r->iterations = st.iters;
      return;
    }
    // Back to the caller's world: Z ~ R X' + t' with X' = s (X - c), so t = t' / s - R c.
    Pose pose = st.best;
    const double* c = &centre[3 * i];
    for (int d = 0; d < 3; ++d)
      pose.t[d] = pose.t[d] / scale[i] - (pose.R[3 * d] * c[0] + pose.R[3 * d + 1] * c[1] + pose.R[3 * d + 2] * c[2]);
    const ImageModel cam = image_model(res.cameras[res.camera[i]]);
    const double* xy = res.xy + 2 * static_cast<size_t>(st.first);
    const double* xyz = res.xyz + 3 * static_cast<size_t>(st.first);
    const double sq_px = opt.max_error_px * opt.max_error_px;
    Scratch& sc = scratch();
    ScoreOutput out;
    out.inliers = mask;
    if (opt.refine) {
      out.near = room(sc.near_a, 2 * static_cast<size_t>(st.n));
      out.near_xyz = room(sc.near_b, 3 * static_cast<size_t>(st.n));
      out.near_sq_thr = kNear * sq_px;
    }
    double score = score_abspose_px(pose, cam, xy, xyz, st.n, sq_px, &out);
    size_t n_inl = out.n_inliers;
    if (opt.refine && n_inl > 3 && out.n_near > 3) {
      Pose cand = pose;
      refine_abspose_px(&cand, cam, out.near, out.near_xyz, out.n_near, sq_px, kFinalIterations);
      ScoreOutput refined;
      if (mask) refined.inliers = room(sc.mask_b, st.n);
      const double s = score_abspose_px(cand, cam, xy, xyz, st.n, sq_px, &refined);
      if (s <= score) {
        pose = cand;
        score = s;
        n_inl = refined.n_inliers;
        if (mask) std::copy(refined.inliers, refined.inliers + st.n, mask);
      }
    }
    rotmat_to_quat(pose.R, r->pose);
    for (int k = 0; k < 3; ++k) r->pose[4 + k] = pose.t[k];
    r->score = score * sq_px;
    r->n_inliers = static_cast<uint32_t>(n_inl);
    r->iterations = st.iters;
    r->median_tri_angle_deg = 0.0;
    r->reserved = 0;
    r->status = n_inl > 3 ? JPO_OK : JPO_NO_MODEL;
  });
}

}  // namespace jpo
