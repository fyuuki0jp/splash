#include "metal/abi/KernelABI.h"
#include "metal/abi/DraftChain.h"

#include <metal_stdlib>

using namespace metal;

namespace {

inline bool chain_stop_token(constant uint *stop_tokens, uint token) {
  bool stop = false;
  for (uint place = 0; place < SPLASH_STOP_TOKENS; ++place)
    stop |= token == stop_tokens[place];
  return stop && token != SPLASH_NO_TOKEN;
}

inline bool chain_top_beats(float value_a, uint id_a, float value_b, uint id_b) {
  return value_a > value_b || (value_a == value_b && id_a < id_b);
}

inline void chain_simd_best_head(float value, uint id, thread float &best_value,
                                 thread uint &best_id) {
  best_value = simd_max(value);
  best_id = simd_min(value == best_value ? id : 0xffffffffu);
}

template <uint N>
inline void chain_top_pop(thread float (&values)[N], thread uint (&ids)[N]) {
  for (uint i = 0; i + 1 < N; ++i) {
    values[i] = values[i + 1];
    ids[i] = ids[i + 1];
  }
  values[N - 1] = -INFINITY;
  ids[N - 1] = 0xffffffffu;
}

inline void chain_top16_merge_shards(device const uint *partial_ids,
                                     device const float *partial_values,
                                     uint row, uint shards, uint simd_lane,
                                     thread float &value, thread uint &token) {
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  constexpr uint MostEntries = SPLASH_DRAFT_SAMPLING_MOST_SHARDS * K / 32;
  const uint entries = shards * K / 32;
  const uint origin = row * shards * K + simd_lane * entries;
  float values[MostEntries];
  uint ids[MostEntries];
  for (uint i = 0; i < MostEntries; ++i) {
    values[i] = i < entries ? partial_values[origin + i] : -INFINITY;
    ids[i] = i < entries ? partial_ids[origin + i] : 0xffffffffu;
  }
  value = -INFINITY;
  token = 0xffffffffu;
  for (uint rank = 0; rank < K; ++rank) {
    float best;
    uint best_id;
    chain_simd_best_head(values[0], ids[0], best, best_id);
    if (simd_lane == rank) {
      value = best;
      token = best_id;
    }
    if (values[0] == best && ids[0] == best_id)
      chain_top_pop<MostEntries>(values, ids);
  }
}

inline ulong chain_hash(ulong value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

inline ulong chain_tree_key(ulong parent, uint token) {
  return chain_hash(parent + 0x9e3779b97f4a7c15ul * (ulong(token) + 1));
}

inline float chain_gumbel(ulong key, uint token) {
  const ulong value = chain_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(token) + 1));
  const float uniform = (float(value >> 41) + 0.5f) * 0x1p-23f;
  return -log(-log(uniform));
}

inline float chain_draft_estimate(constant DraftChainExtendParams &params,
                                  uint lane, float q) {
  q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float z = max(params.slope[lane], 0.75f) * log(q / (1.0f - q));
  return 1.0f / (1.0f + exp(-z));
}

} // namespace

// Backs up (backup == 1) or restores (backup == 0) the 7 tentative ring slots
// [start_position .. start_position + 6] of one lane and layer so Step 2
// DFlash2 can attend to tentative context KV without mutating committed state.
kernel void draft_chain_ring_copy(
    device bfloat *keys [[buffer(0)]],
    device bfloat *values [[buffer(1)]],
    device bfloat *backup_buf [[buffer(2)]],
    constant DraftChainRingCopyParams &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint HeadDim = SPLASH_DRAFT_HEAD_DIMENSION;
  constexpr uint Window = SPLASH_DRAFT_SLIDING_WINDOW;
  const uint step = group.x; // 0..6
  const uint head = group.y; // 0..kv_heads-1
  if (step >= SPLASH_DRAFT_CHAIN_TOKENS || head >= params.kv_heads || tid >= HeadDim)
    return;
  const uint slot = (params.start_position + step) % Window;
  device bfloat *key_ptr = keys + (ulong(head) * Window + slot) * HeadDim + tid;
  device bfloat *val_ptr = values + ulong(head) * HeadDim * Window + ulong(tid) * Window + slot;
  const ulong b_base = ((ulong(step) * params.kv_heads + head) * 2ul) * HeadDim;
  if (params.backup != 0) {
    backup_buf[b_base + tid] = *key_ptr;
    backup_buf[b_base + HeadDim + tid] = *val_ptr;
  } else {
    *key_ptr = backup_buf[b_base + tid];
    *val_ptr = backup_buf[b_base + HeadDim + tid];
  }
}

// Finds each lane's highest-estimate depth-7 leaf from Step 1's DraftTree and
// packs [t_7, t_0, t_1, t_2, t_3, t_4, t_5, t_6] into DraftInputTokens so one
// addDraftEmbedding call embeds Step 2's anchor t_7 and Step 1's path tokens.
kernel void draft_chain_prepare_tokens(
    device const uint *tree_tokens [[buffer(0)]],
    device const SplashTreeRow *trees [[buffer(1)]],
    device const float2 *tree_scores [[buffer(2)]],
    device const uint *tree_sizes [[buffer(3)]],
    device uint *draft_input_tokens [[buffer(4)]],
    device uint4 *chain_state [[buffer(5)]],
    constant DraftChainPrepareParams &params [[buffer(6)]],
    uint lane [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (lane >= params.lanes || tid != 0)
    return;
  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint DepthTarget = SPLASH_DRAFT_PROPOSAL_TOKENS;
  const ulong base = ulong(lane) * Rows;
  const uint size = min(tree_sizes[lane], Rows);
  const uint anchor = tree_tokens[base];

  uint best_row = 0;
  float best_est = -1.0f;
  if ((params.active_mask & (1u << lane)) != 0 && size > DepthTarget) {
    for (uint r = 1; r < size; ++r) {
      if (trees[base + r].depth != DepthTarget)
        continue;
      const uint tok = tree_tokens[base + r];
      if (chain_stop_token(params.stop_tokens, tok))
        continue;
      const float est = tree_scores[base + r].y;
      if (est >= params.min_leaf_estimate && est > best_est) {
        best_est = est;
        best_row = r;
      }
    }
  }

  device uint *dst = draft_input_tokens + ulong(lane) * SPLASH_DRAFT_QUERY_ROWS;
  const uint mask_token = dst[1];
  if (best_row == 0) {
    dst[0] = anchor;
    for (uint i = 1; i < SPLASH_DRAFT_QUERY_ROWS; ++i)
      dst[i] = mask_token;
    chain_state[lane] = uint4(0u, anchor, mask_token, 0u);
    return;
  }

  // Ancestor bits of best_row are strictly ordered by depth (0..7) because
  // parent < row for every row in DraftTree.
  uint mask = trees[base + best_row].ancestors;
  uint path_tokens[SPLASH_DRAFT_QUERY_ROWS];
  for (uint d = 0; d < SPLASH_DRAFT_QUERY_ROWS; ++d) {
    const uint r = mask ? uint(ctz(mask)) : 0u;
    path_tokens[d] = tree_tokens[base + r];
    mask &= mask - 1u;
  }
  const uint t7 = path_tokens[DepthTarget];
  dst[0] = t7;
  for (uint d = 0; d < DepthTarget; ++d)
    dst[1 + d] = path_tokens[d];
  chain_state[lane] = uint4(best_row, t7, mask_token, 0u);
}

// Restores [t_7, mask_token x 7] into DraftInputTokens for checkpoints whose
// mask embedding comes from the target's token embedding table (maskToken).
kernel void draft_chain_restore_mask_tokens(
    device const uint4 *chain_state [[buffer(0)]],
    device uint *draft_input_tokens [[buffer(1)]],
    constant uint &lanes [[buffer(2)]],
    uint lane [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (lane >= lanes || tid >= SPLASH_DRAFT_QUERY_ROWS)
    return;
  const uint4 st = chain_state[lane];
  draft_input_tokens[ulong(lane) * SPLASH_DRAFT_QUERY_ROWS + tid] =
      (tid == 0u) ? st.y : st.z;
}

// Copies Step 2's anchor embedding embed(t_7) into row 0 of Step 2's
// DraftHidden0, and constructs the 7 bridge rows per lane for tentative KV:
// - When has_bridge == 1: concatenates [step1_hidden[r], embed(t_r)] (2 * hidden)
// - When has_bridge == 0: blends 0.5 * step1_hidden[r] + 0.5 * embed(t_r) (hidden)
kernel void draft_chain_pack_bridge(
    device const bfloat *embedded [[buffer(0)]],
    device const bfloat *step1_hidden [[buffer(1)]],
    device bfloat *step2_hidden0 [[buffer(2)]],
    device bfloat *bridge_out [[buffer(3)]],
    constant DraftChainBridgeParams &params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint lane = group.y;
  if (lane >= params.lanes)
    return;
  const uint idx = group.x * 256u + tid;
  const uint hidden = params.hidden;
  const ulong lane_q_base = ulong(lane) * SPLASH_DRAFT_QUERY_ROWS * hidden;

  const uint total_elems = SPLASH_DRAFT_CHAIN_TOKENS * hidden;
  if (idx >= total_elems)
    return;
  const uint r = idx / hidden;
  const uint d = idx % hidden;
  const bfloat h_val = step1_hidden[lane_q_base + ulong(r) * hidden + d];
  const bfloat e_val = embedded[lane_q_base + ulong(r + 1u) * hidden + d];
  if (idx < hidden) {
    step2_hidden0[lane_q_base + idx] = embedded[lane_q_base + idx];
  }
  const ulong out_row = ulong(lane) * SPLASH_DRAFT_CHAIN_TOKENS + r;
  if (params.has_bridge != 0) {
    device bfloat *dst = bridge_out + out_row * (2ul * hidden);
    dst[d] = h_val;
    dst[hidden + d] = e_val;
  } else {
    bridge_out[out_row * hidden + d] = bfloat(0.5f * float(h_val) + 0.5f * float(e_val));
  }
}

// Merges Step 2's top-16 candidates, scores Step 2's 7-token chain using the
// rank-64 bilinear codebooks, prunes lower-estimate non-ancestor non-chain
// leaves from Step 1's DraftTree, and grafts Step 2's depth 8..14 nodes.
kernel void draft_chain_extend_tree(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const bfloat *selector_hidden [[buffer(2)]],
    device const bfloat *predecessor_codebook [[buffer(3)]],
    device const bfloat *successor_codebook [[buffer(4)]],
    device const uint4 *chain_state [[buffer(5)]],
    device const uint *host_chain_tokens [[buffer(6)]],
    device uint *tokens [[buffer(7)]],
    device SplashTreeRow *tree [[buffer(8)]],
    device float2 *scores [[buffer(9)]],
    device uint *sizes [[buffer(10)]],
    device uchar *draws [[buffer(11)]],
    device float *next [[buffer(12)]],
    device float *caps [[buffer(13)]],
    constant DraftChainExtendParams &params [[buffer(14)]],
    uint lane [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (lane >= params.lanes)
    return;
  const uint4 st = chain_state[lane];
  const uint best_leaf = st.x;
  if (best_leaf == 0)
    return;

  constexpr uint Positions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  constexpr uint Rank = SPLASH_DRAFT_SELECTOR_RANK;
  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint Children = SPLASH_TREE_CHILDREN;

  threadgroup uint cand_ids[Positions][Candidates];
  threadgroup float cand_unary[Positions][Candidates];
  threadgroup uint ext_tokens[Positions];
  threadgroup float ext_probs[Positions];
  threadgroup float ext_estimates[Positions];
  threadgroup uint ext_count;

  // Simdgroups 0..6 merge Step 2's 7 proposal rows in parallel.
  if (simd_group < Positions) {
    float val;
    uint tok;
    chain_top16_merge_shards(partial_ids, partial_values,
                             lane * Positions + simd_group, params.shards,
                             simd_lane, val, tok);
    if (simd_lane < Candidates) {
      cand_ids[simd_group][simd_lane] = tok;
      cand_unary[simd_group][simd_lane] = val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Simdgroup 0 walks Step 2's chain from t_7 (st.y), scoring rank-64 edges.
  if (tid == 0)
    ext_count = 0;
  if (simd_group == 0) {
    const ulong tree_base = ulong(lane) * Rows;
    const uint max_depth = params.max_depth[lane];
    const uint max_extra = max_depth > Positions
                               ? min(Positions, max_depth - Positions)
                               : 0u;
    uint prev_tok = st.y;
    float cum_est = scores[tree_base + best_leaf].y;
    ulong cur_key = (ulong(params.noise[lane][1]) << 32) | params.noise[lane][0];
    cur_key = chain_tree_key(cur_key, prev_tok);
    uint made_ext = 0;

    for (uint p = 0; p < max_extra; ++p) {
      device const bfloat *row_h =
          selector_hidden + (ulong(lane) * SPLASH_DRAFT_QUERY_ROWS + p + 1u) * Rank;
      const uint safe_prev = min(prev_tok, params.vocabulary - 1u);
      constexpr uint Dims = Rank / 32u;
      float c_vec[Dims];
      for (uint i = 0; i < Dims; ++i) {
        const uint dim = simd_lane + i * 32u;
        c_vec[i] = float(predecessor_codebook[ulong(safe_prev) * Rank + dim]) *
                   float(row_h[dim]);
      }

      float raw_scores[Candidates];
      for (uint j = 0; j < Candidates; ++j) {
        const uint cid = cand_ids[p][j];
        const uint safe_c = min(cid, params.vocabulary - 1u);
        float prod = 0.0f;
        for (uint i = 0; i < Dims; ++i) {
          const uint dim = simd_lane + i * 32u;
          prod += c_vec[i] *
                  float(successor_codebook[ulong(safe_c) * Rank + dim]);
        }
        const float edge = simd_sum(prod);
        const float sum = cand_unary[p][j] + edge;
        raw_scores[j] = params.softcap > 0.0f && sum > -INFINITY
                            ? params.softcap * precise::tanh(sum / params.softcap)
                            : sum;
      }

      uint stop_loop = 0u;
      if (simd_lane == 0) {
        float top_s = raw_scores[0];
        for (uint j = 1; j < Candidates; ++j)
          top_s = max(top_s, raw_scores[j]);
        float weights[Candidates];
        float mass = 0.0f;
        for (uint j = 0; j < Candidates; ++j) {
          weights[j] = raw_scores[j] > -INFINITY ? exp(raw_scores[j] - top_s) : 0.0f;
          mass += weights[j];
        }
        if (!(mass > 0.0f)) {
          stop_loop = 1u;
        } else {
          const float temp = params.temperature[lane];
          uint chosen = 0;
          if (temp == 0.0f) {
            for (uint j = 1; j < Candidates; ++j)
              if (chain_top_beats(raw_scores[j], cand_ids[p][j],
                                  raw_scores[chosen], cand_ids[p][chosen]))
                chosen = j;
          } else {
            float q_top = 0.0f;
            for (uint j = 0; j < Candidates; ++j)
              q_top = max(q_top, weights[j] / mass);
            float w_t[Candidates];
            float w_sum = 0.0f;
            for (uint j = 0; j < Candidates; ++j) {
              const float qj = weights[j] / mass;
              w_t[j] = qj > 0.0f ? exp((log(qj) - log(q_top)) / temp) : 0.0f;
              w_sum += w_t[j];
            }
            float best_g = -INFINITY;
            for (uint j = 0; j < Candidates; ++j) {
              const float pj = w_sum > 0.0f ? w_t[j] / w_sum : 0.0f;
              const float gk = pj > 0.0f ? log(pj) + chain_gumbel(cur_key, cand_ids[p][j]) : -INFINITY;
              if (gk > best_g) {
                best_g = gk;
                chosen = j;
              }
            }
          }

          const uint tok = cand_ids[p][chosen];
          const bool is_stop = tok < params.vocabulary && chain_stop_token(params.stop_tokens, tok);
          if (tok >= params.vocabulary || (is_stop && temp == 0.0f)) {
            stop_loop = 1u;
          } else {
            const float q_prob = weights[chosen] / mass;
            const float step_est = chain_draft_estimate(params, lane, q_prob);
            cum_est *= step_est;
            ext_tokens[made_ext] = tok;
            ext_probs[made_ext] = q_prob;
            ext_estimates[made_ext] = cum_est;
            ++made_ext;
            prev_tok = tok;
            cur_key = chain_tree_key(cur_key, tok);
            if (is_stop)
              stop_loop = 1u;
          }
        }
      }
      // Broadcast break/continue condition uniformly while all SIMD lanes are active:
      if (simd_broadcast(stop_loop, 0) != 0u)
        break;
      prev_tok = simd_broadcast(prev_tok, 0);
    }
    if (simd_lane == 0)
      ext_count = made_ext;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0)
    return;
  if (ext_count == 0)
    return;

  // Thread 0 grafts Step 2's continuation chain onto best_leaf in DraftTree,
  // pruning lower-estimate removable leaves when size == 16.
  const ulong base = ulong(lane) * Rows;
  const uint orig_size = min(sizes[lane], Rows);
  const uint protected_ancestors = tree[base + best_leaf].ancestors;

  // Also protect any host lookup chain rows so lookupOutcome stays intact.
  uint host_chain_mask = 1u;
  device const uint *h_chain = host_chain_tokens + ulong(lane) * SPLASH_TREE_CHAIN_TOKENS;
  const uint h_len = params.chain_length[lane];
  for (uint d = 0, par = 0; d < h_len; ++d) {
    uint found = orig_size;
    for (uint r = par + 1u; r < orig_size; ++r) {
      if (tree[base + r].parent == par && tokens[base + r] == h_chain[d]) {
        found = r;
        break;
      }
    }
    if (found == orig_size)
      break;
    host_chain_mask |= (1u << found);
    par = found;
  }
  const uint protected_mask = protected_ancestors | host_chain_mask;

  uint alive_mask = (orig_size == 32u) ? 0xffffffffu : ((1u << orig_size) - 1u);
  uint alive_count = orig_size;
  uint grafted = 0;

  for (uint k = 0; k < ext_count; ++k) {
    const float cand_est = ext_estimates[k];
    if (ext_probs[k] < 0.24f && cand_est < 0.05f)
      break;
    if (alive_count < Rows) {
      ++grafted;
      ++alive_count;
      continue;
    }
    // Tree is full (16 rows): find the lowest-estimate removable side-branch leaf in Step 1's tree.
    uint children_mask = 0u;
    for (uint r = 1; r < orig_size; ++r) {
      if ((alive_mask & (1u << r)) != 0)
        children_mask |= (1u << tree[base + r].parent);
    }
    uint worst_r = orig_size;
    float worst_est = (ext_probs[k] >= 0.28f) ? INFINITY : cand_est;
    for (uint r = 1; r < orig_size; ++r) {
      if ((alive_mask & (1u << r)) == 0)
        continue;
      if ((protected_mask & (1u << r)) != 0)
        continue;
      if ((children_mask & (1u << r)) != 0)
        continue;
      const float r_est = scores[base + r].y;
      if (r_est < worst_est) {
        worst_est = r_est;
        worst_r = r;
      }
    }
    if (worst_r == orig_size)
      break;
    alive_mask &= ~(1u << worst_r);
    ++grafted;
  }

  if (grafted == 0)
    return;

  // Order compacted DraftTree so every prefix [0 .. rows[lane]-1] taken by
  // draft_verify_rows is a valid connected tree prioritizing the deep 2-step
  // chain (0..7 Step-1 best path -> 8..8+grafted-1 Step-2 chain -> surviving
  // host-chain & side-branch nodes, all preserving parent < row!).
  uint s_tok[Rows];
  ushort s_par[Rows];
  ushort s_dep[Rows];
  float2 s_sc[Rows];
  float s_cap[Rows];
  uchar s_dr[Rows][Children];
  float s_nx[Rows][Candidates];
  uint remap[Rows];
  for (uint r = 0; r < orig_size; ++r)
    remap[r] = 0xffffffffu;

  uint kept = 0;
  // 1. Place best_leaf's ancestor chain (0..7) first.
  for (uint r = 0; r < orig_size; ++r) {
    if ((protected_ancestors & (1u << r)) == 0)
      continue;
    remap[r] = kept;
    s_tok[kept] = tokens[base + r];
    s_par[kept] = r == 0 ? SPLASH_TREE_ROOT : ushort(remap[tree[base + r].parent]);
    s_dep[kept] = tree[base + r].depth;
    s_sc[kept] = scores[base + r];
    s_cap[kept] = caps[base + r];
    for (uint c = 0; c < Children; ++c)
      s_dr[kept][c] = draws[(base + r) * Children + c];
    for (uint i = 0; i < Candidates; ++i)
      s_nx[kept][i] = next[(base + r) * Candidates + i];
    ++kept;
  }

  // 2. Immediately append Step 2's grafted continuation chain onto best_leaf.
  uint chain_parent = remap[best_leaf];
  float running_est = max(s_sc[chain_parent].y, 0.08f);
  for (uint k = 0; k < grafted && kept < Rows; ++k) {
    running_est = min(running_est, max(ext_estimates[k], 0.06f * (1.0f - 0.08f * float(k))));
    s_tok[kept] = ext_tokens[k];
    s_par[kept] = ushort(chain_parent);
    s_dep[kept] = ushort(Positions + 1u + k);
    s_sc[kept] = float2(ext_probs[k], running_est);
    s_cap[kept] = 1.0f;
    for (uint c = 0; c < Children; ++c)
      s_dr[kept][c] = 0xff;
    for (uint i = 0; i < Candidates; ++i)
      s_nx[kept][i] = 0.0f;
    chain_parent = kept;
    ++kept;
  }

  // 3. Append surviving host_chain_mask nodes, then remaining surviving side-branches.
  for (uint pass = 0; pass < 2u; ++pass) {
    for (uint r = 1; r < orig_size && kept < Rows; ++r) {
      if ((alive_mask & (1u << r)) == 0 || (protected_ancestors & (1u << r)) != 0)
        continue;
      const bool on_hchain = (host_chain_mask & (1u << r)) != 0;
      if ((pass == 0u) != on_hchain)
        continue;
      remap[r] = kept;
      s_tok[kept] = tokens[base + r];
      s_par[kept] = ushort(remap[tree[base + r].parent]);
      s_dep[kept] = tree[base + r].depth;
      const float clamped_est = on_hchain ? scores[base + r].y : min(scores[base + r].y, running_est);
      s_sc[kept] = float2(scores[base + r].x, clamped_est);
      s_cap[kept] = caps[base + r];
      for (uint c = 0; c < Children; ++c)
        s_dr[kept][c] = draws[(base + r) * Children + c];
      for (uint i = 0; i < Candidates; ++i)
        s_nx[kept][i] = next[(base + r) * Candidates + i];
      ++kept;
    }
  }

  // Preserve each surviving parent's original draw list and proposal probabilities:
  // `draws` indexes candidate tokens (not tree rows), so a drawn token without a
  // verified child still participates in unbiased rejection sampling and ends the walk.
  // Recompute exact ancestors bitmasks and write compacted + extended tree back.
  uint anc[Rows];
  for (uint r = 0; r < kept; ++r) {
    anc[r] = r == 0 ? 1u : (anc[s_par[r]] | (1u << r));
    tokens[base + r] = s_tok[r];
    tree[base + r] = {anc[r], s_par[r], s_dep[r]};
    scores[base + r] = s_sc[r];
    caps[base + r] = s_cap[r];
    for (uint c = 0; c < Children; ++c)
      draws[(base + r) * Children + c] = s_dr[r][c];
    for (uint i = 0; i < Candidates; ++i)
      next[(base + r) * Candidates + i] = s_nx[r][i];
  }
  sizes[lane] = kept;
}
