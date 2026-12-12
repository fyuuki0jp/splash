#include "metal/abi/KernelABI.h"
#include "metal/abi/PhotonHierarchy.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

namespace {

inline float photon_rms_inv(float local_sq, uint width, float eps,
                            threadgroup float *reductions, uint tid,
                            uint simd_lane, uint simd_group) {
  float s = simd_sum(local_sq);
  if (simd_lane == 0)
    reductions[simd_group] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i)
      total += reductions[i];
    reductions[0] = rsqrt(total / float(width) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}

} // namespace

// Summarizes `chunks` contiguous blocks of `chunk_tokens` BF16 rows [hidden]
// into 1 compressed latent [hidden] BF16 per chunk (Level-1 C1=128->1 or
// Level-2 C2=16->1), and optionally writes an L2-normalized BF16 semantic
// recall key [recall_dim] per chunk when write_keys != 0.
kernel void photon_chunk_summarize_bf16(
    device const bfloat *chunks_emb [[buffer(0)]],
    device const bfloat *salience_w [[buffer(1)]],
    device const bfloat *norm_w [[buffer(2)]],
    device const bfloat *down_w [[buffer(3)]],
    device const bfloat *up_w [[buffer(4)]],
    device const bfloat *recall_w [[buffer(5)]],
    device bfloat *latents_out [[buffer(6)]],
    device bfloat *keys_out [[buffer(7)]],
    constant PhotonSummarizeParams &p [[buffer(8)]],
    uint chunk_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (chunk_idx >= p.chunks || p.hidden > SPLASH_PHOTON_MAX_HIDDEN ||
      p.rank > SPLASH_PHOTON_MAX_RANK ||
      p.chunk_tokens > SPLASH_PHOTON_MAX_CHUNK_TOKENS)
    return;

  threadgroup float tg_scores[SPLASH_PHOTON_MAX_CHUNK_TOKENS];
  threadgroup float tg_u[SPLASH_PHOTON_MAX_HIDDEN];
  threadgroup float tg_n[SPLASH_PHOTON_MAX_HIDDEN];
  threadgroup float tg_z[SPLASH_PHOTON_MAX_RANK];
  threadgroup float reductions[8];

  const uint C = p.chunk_tokens;
  const uint H = p.hidden;
  const uint R = p.rank;
  const float inv_sqrt_h = rsqrt(float(H));
  device const bfloat *chunk_base = chunks_emb + ulong(chunk_idx) * C * H;

  // 1. Compute salience scores for t in [0, C): 8 simdgroups cooperate, 1 simdgroup per token t.
  for (uint t_base = 0; t_base < C; t_base += 8u) {
    const uint t = t_base + simd_group;
    if (t < C) {
      device const bfloat *row = chunk_base + ulong(t) * H;
      float dot_val = 0.0f;
      for (uint d = simd_lane; d < H; d += 32u)
        dot_val += float(row[d]) * float(salience_w[d]);
      dot_val = simd_sum(dot_val) * inv_sqrt_h;
      if (simd_lane == 0)
        tg_scores[t] = dot_val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Softmax over tg_scores[0..C-1]
  float local_max = (tid < C) ? tg_scores[tid] : -INFINITY;
  local_max = simd_max(local_max);
  if (simd_lane == 0)
    reductions[simd_group] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float m = reductions[0];
    for (uint i = 1; i < 8u; ++i)
      m = max(m, reductions[i]);
    reductions[0] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float max_score = reductions[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_exp = (tid < C) ? exp(tg_scores[tid] - max_score) : 0.0f;
  float exp_sum = simd_sum(local_exp);
  if (simd_lane == 0)
    reductions[simd_group] = exp_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total_e = 0.0f;
    for (uint i = 0; i < 8u; ++i)
      total_e += reductions[i];
    reductions[0] = 1.0f / max(total_e, 1e-20f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C)
    tg_scores[tid] = local_exp * reductions[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Pooled vector u = 0.5 * mean(X) + 0.5 * sum_t(alpha[t] * X[t]) and RMS norm
  const float mean_w = 0.5f / float(C);
  float sq_sum = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    float acc = 0.0f;
    for (uint t = 0; t < C; ++t) {
      const float w = mean_w + 0.5f * tg_scores[t];
      acc += w * float(chunk_base[ulong(t) * H + d]);
    }
    tg_u[d] = acc;
    sq_sum += acc * acc;
  }
  const float inv_rms =
      photon_rms_inv(sq_sum, H, p.eps, reductions, tid, simd_lane, simd_group);
  for (uint d = tid; d < H; d += 256u)
    tg_n[d] = tg_u[d] * inv_rms * float(norm_w[d]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Low-rank bottleneck z = silu(down_w @ n), down_w is [R, H]
  for (uint r = tid; r < R; r += 256u) {
    device const bfloat *dw = down_w + ulong(r) * H;
    float acc = 0.0f;
    for (uint d = 0; d < H; ++d)
      acc += float(dw[d]) * tg_n[d];
    tg_z[r] = splash_silu(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Residual up-projection latent = u + up_w @ z, up_w is [H, R]
  device bfloat *lat_dst = latents_out + ulong(chunk_idx) * H;
  for (uint d = tid; d < H; d += 256u) {
    device const bfloat *uw = up_w + ulong(d) * R;
    float acc = 0.0f;
    for (uint r = 0; r < R; ++r)
      acc += float(uw[r]) * tg_z[r];
    lat_dst[d] = bfloat(tg_u[d] + acc);
  }

  // 5. Optional 128-dim L2-normalized semantic recall key: key = normalize(recall_w @ n)
  if (p.write_keys != 0 && p.recall_dim <= SPLASH_PHOTON_MAX_RECALL_DIM) {
    float k_val = 0.0f;
    if (tid < p.recall_dim) {
      device const bfloat *rw = recall_w + ulong(tid) * H;
      for (uint d = 0; d < H; ++d)
        k_val += float(rw[d]) * tg_n[d];
    }
    float k_sq = (tid < p.recall_dim) ? (k_val * k_val) : 0.0f;
    float s = simd_sum(k_sq);
    if (simd_lane == 0)
      reductions[simd_group] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float tot = 0.0f;
      for (uint i = 0; i < 8u; ++i)
        tot += reductions[i];
      reductions[0] = rsqrt(max(tot, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.recall_dim)
      keys_out[ulong(chunk_idx) * p.recall_dim + tid] =
          bfloat(k_val * reductions[0]);
  }
}

// Projects Coarse `finalHyper` rows [rows, hidden] into [rows * prefix_latents, hidden]
// conditioned prefix embeddings matched to Qwen4's input embedding RMS.
kernel void photon_condition_prefix_bf16(
    device const bfloat *coarse_hyper [[buffer(0)]],
    device const bfloat *cond_norm_w [[buffer(1)]],
    device const bfloat *cond_down_w [[buffer(2)]],
    device const bfloat *cond_up_w [[buffer(3)]],
    device const bfloat *cond_out_norm_w [[buffer(4)]],
    device bfloat *prefix_out [[buffer(5)]],
    constant PhotonConditionParams &p [[buffer(6)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (row_idx >= p.rows || p.hidden > SPLASH_PHOTON_MAX_HIDDEN ||
      p.rank > SPLASH_PHOTON_MAX_RANK)
    return;

  threadgroup float tg_n[SPLASH_PHOTON_MAX_HIDDEN];
  threadgroup float tg_z[SPLASH_PHOTON_MAX_RANK];
  threadgroup float tg_raw[SPLASH_PHOTON_MAX_HIDDEN];
  threadgroup float reductions[8];

  const uint H = p.hidden;
  const uint R = p.rank;
  device const bfloat *src = coarse_hyper + ulong(row_idx) * H;

  float sq = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(src[d]);
    tg_n[d] = v;
    sq += v * v;
  }
  const float inv_in =
      photon_rms_inv(sq, H, p.eps, reductions, tid, simd_lane, simd_group);
  for (uint d = tid; d < H; d += 256u)
    tg_n[d] *= inv_in * float(cond_norm_w[d]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < R; r += 256u) {
    device const bfloat *dw = cond_down_w + ulong(r) * H;
    float acc = 0.0f;
    for (uint d = 0; d < H; ++d)
      acc += float(dw[d]) * tg_n[d];
    tg_z[r] = splash_silu(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint slot = 0; slot < p.prefix_latents; ++slot) {
    float out_sq = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
      device const bfloat *uw =
          cond_up_w + ulong(slot * H + d) * R;
      float acc = 0.0f;
      for (uint r = 0; r < R; ++r)
        acc += float(uw[r]) * tg_z[r];
      tg_raw[d] = acc;
      out_sq += acc * acc;
    }
    const float inv_out = photon_rms_inv(out_sq, H, p.eps, reductions, tid,
                                         simd_lane, simd_group);
    device bfloat *dst =
        prefix_out + ulong(row_idx * p.prefix_latents + slot) * H;
    for (uint d = tid; d < H; d += 256u)
      dst[d] = bfloat(tg_raw[d] * inv_out * float(cond_out_norm_w[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Computes cosine similarity between query_key [recall_dim] and archived
// chunk_keys [num_chunks, recall_dim] (8 chunks per 256-thread threadgroup).
kernel void photon_semantic_recall_scores(
    device const bfloat *query_key [[buffer(0)]],
    device const bfloat *chunk_keys [[buffer(1)]],
    device float *scores_out [[buffer(2)]],
    constant PhotonRecallScoreParams &p [[buffer(3)]],
    uint group_idx [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint c = group_idx * 8u + simd_group;
  if (c >= p.num_chunks)
    return;
  device const bfloat *ck = chunk_keys + ulong(c) * p.recall_dim;
  float dot_val = 0.0f;
  for (uint d = simd_lane; d < p.recall_dim; d += 32u)
    dot_val += float(query_key[d]) * float(ck[d]);
  dot_val = simd_sum(dot_val);
  if (simd_lane == 0)
    scores_out[c] = dot_val;
}

// Selects the exact Top-K highest-scoring chunks from `scores [num_chunks]`
// (break ties by lower chunk index) and optionally sorts selected indices into
// ascending chronological order.
kernel void photon_semantic_recall_select(
    device const float *scores [[buffer(0)]],
    device uint *top_indices [[buffer(1)]],
    device float *top_scores [[buffer(2)]],
    constant PhotonRecallSelectParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint K = min(p.top_k, min(p.num_chunks, uint(SPLASH_PHOTON_MAX_TOPK)));
  threadgroup float tg_val[8];
  threadgroup uint tg_idx[8];
  threadgroup uint picked_idx[SPLASH_PHOTON_MAX_TOPK];
  threadgroup float picked_val[SPLASH_PHOTON_MAX_TOPK];

  for (uint rank = 0; rank < K; ++rank) {
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    for (uint c = tid; c < p.num_chunks; c += 256u) {
      bool taken = false;
      for (uint prev = 0; prev < rank; ++prev)
        if (picked_idx[prev] == c)
          taken = true;
      if (taken)
        continue;
      const float v = scores[c];
      if (v > best_v || (v == best_v && c < best_i)) {
        best_v = v;
        best_i = c;
      }
    }
    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min(best_v == sg_max ? best_i : 0xffffffffu);
    if (simd_lane == 0) {
      tg_val[simd_group] = sg_max;
      tg_idx[simd_group] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float win_v = tg_val[0];
      uint win_i = tg_idx[0];
      for (uint g = 1; g < 8u; ++g) {
        if (tg_val[g] > win_v || (tg_val[g] == win_v && tg_idx[g] < win_i)) {
          win_v = tg_val[g];
          win_i = tg_idx[g];
        }
      }
      picked_idx[rank] = win_i;
      picked_val[rank] = win_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0) {
    if (p.sort_chronological != 0) {
      for (uint i = 1; i < K; ++i) {
        const uint key_i = picked_idx[i];
        const float key_v = picked_val[i];
        int j = int(i) - 1;
        while (j >= 0 && picked_idx[j] > key_i) {
          picked_idx[j + 1] = picked_idx[j];
          picked_val[j + 1] = picked_val[j];
          --j;
        }
        picked_idx[j + 1] = key_i;
        picked_val[j + 1] = key_v;
      }
    }
    for (uint i = 0; i < K; ++i) {
      top_indices[i] = picked_idx[i];
      top_scores[i] = picked_val[i];
    }
  }
}

// Scatters `count` continuous BF16 latent embeddings [count, hidden] into
// `dst_hidden0` at row indices `dst_rows [count]`.
kernel void photon_scatter_latent_rows_bf16(
    device const bfloat *src_latents [[buffer(0)]],
    device const uint *dst_rows [[buffer(1)]],
    device bfloat *dst_hidden0 [[buffer(2)]],
    constant PhotonScatterRowsParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint item = group.y;
  const uint d = group.x * 256u + tid;
  if (item >= p.count || d >= p.hidden)
    return;
  const uint dst_r = dst_rows[item];
  dst_hidden0[ulong(dst_r) * p.hidden + d] =
      src_latents[ulong(item) * p.hidden + d];
}
