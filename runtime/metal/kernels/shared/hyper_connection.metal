#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup per row that waits on each load in turn runs
// latency-bound. The two sum alike, so a row's output and weights are bit for
// bit the same whichever of them runs it. They write no table: a register-tile
// down projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; each thread holds its values of every stream.
template <uint kNormHidden>
inline void hyper_norm_loaded_row(device const float *streams, device const float *norm,
                                  device const float *inject, device bfloat *normalized,
                                  device float *weights, constant HyperConnectionParams &p, uint row, uint tid,
                                  uint lane, uint sg, threadgroup float *scratch) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device const float *x = streams + ulong(row) * width;
  float xs[kStreams][kNormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) xs[s][i] = x[s * kNormHidden + tid + i * kRowThreads];
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[s * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = s * kNormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

// Decode's rows of an injecting mix: a threadgroup of
// HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose quarter q stands for the
// loaded row's threadgroup in stream q's sum and in injection weight q's dot:
// each of its threads sums its values of stream q, then runs injection dot q
// over every stream's values in order, and writes stream q's normalized
// values.
template <uint kNormHidden>
inline void hyper_norm_quarter_row(device const float *streams, device const float *norm,
                                   device const float *inject, device bfloat *normalized,
                                   device float *weights, constant HyperConnectionParams &p, uint row,
                                   uint thread_id, uint lane, uint simdgroup, threadgroup float *scratch,
                                   threadgroup float *scales) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device const float *x = streams + ulong(row) * width;
  float mine[kNormValues];
  for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * kNormHidden + tid + i * kRowThreads];
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      out[c] = bfloat(mine[i] * scales[q] * norm[c]);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        xv[i] = x[c];
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = xv[i] * scale * ns[i];
        if (s == q) out[c] = bfloat(v);
        dot += ws[i] * v;
      }
    }
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

#define HYPER_NORM_ARGUMENTS                                                                                     \
  device const float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                            \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]]

#define HYPER_NORM_KERNELS(hidden)                                                                              \
  kernel void hyper_connection_norm_loaded_##hidden(                                                              \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden>(streams, norm, inject, normalized, weights, p, row, tid, lane, sg, scratch);    \
  }                                                                                                               \
  kernel void hyper_connection_norm_quarters_##hidden(                                                            \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup float scratch[kStreams * kSimdgroups];                                                            \
    threadgroup float scales[kStreams];                                                                           \
    hyper_norm_quarter_row<hidden>(streams, norm, inject, normalized, weights, p, row, thread_id, lane,           \
                                   simdgroup, scratch, scales);                                                   \
  }

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)

#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place.
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(device const bfloat *low [[buffer(0)]],
                                         device bfloat *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]],
                                         constant HyperConnectionParams &p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                        bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(device const bfloat *normalized [[buffer(0)]],
                                         device const bfloat *gate [[buffer(1)]],
                                         device bfloat *mixed [[buffer(2)]],
                                         device bfloat *table [[buffer(3)]],
                                         device float *sums [[buffer(4)]],
                                         constant HyperConnectionParams &p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                      values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] += b * weights[row * p.streams + s];
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}

// ---------------------------------------------------------------------------
// Looped-Qwen4 (Open-Channel v4 Pure-Recurrence Adapter) kernels
// ---------------------------------------------------------------------------

inline float loop_tg_sum(float v, uint lane, uint sg, threadgroup float *tg) {
  const float s = simd_sum(v);
  if (lane == 0u) tg[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < kSimdgroups; ++g) total += tg[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline float2 loop_tg_sum2(float2 v, uint lane, uint sg, threadgroup float2 *tg) {
  const float2 s = float2(simd_sum(v.x), simd_sum(v.y));
  if (lane == 0u) tg[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 total = float2(0.0f);
  for (uint g = 0u; g < kSimdgroups; ++g) total += tg[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// Copies fp32 streams [rows, streams, hidden] (anchor / prev / cd_ref snapshots).
kernel void qwen4_loop_copy_f32(device const float *src [[buffer(0)]],
                                device float *dst [[buffer(1)]],
                                constant Qwen4LoopParams &p [[buffer(2)]],
                                uint idx [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.streams * p.hidden;
  const ulong base = ulong(idx) * 4u;
  if (base + 4u <= total) {
    *(device float4 *)(dst + base) = *(device const float4 *)(src + base);
  } else {
    for (ulong i = base; i < total && i < base + 4u; ++i) dst[i] = src[i];
  }
}

// Stage 1 of WorkspaceEntry: per-stream RMSNorm((1+w)*x/rms) for prev (ns) and
// anchor (na), emitting cat: bf16 [rows, 2, streams, hidden] ([ns_all, na_all])
// and stats: f32 [rows, streams, 3] ([rms_s, rms_a, s_scale]).
kernel void qwen4_loop_entry_norm_concat(device const float *anchor [[buffer(0)]],
                                         device const float *prev [[buffer(1)]],
                                         device const float *norm_s [[buffer(2)]],
                                         device const float *norm_a [[buffer(3)]],
                                         device bfloat *cat [[buffer(4)]],
                                         device float *stats [[buffer(5)]],
                                         constant Qwen4LoopParams &p [[buffer(6)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.y;
  const uint r = group.z;
  if (r >= p.rows || h >= p.streams) return;
  const uint D = p.hidden;
  const uint hc = p.streams;
  const ulong ri = ulong(r) * hc + h;
  const ulong base = ri * D;
  const ulong row_cat = ulong(r) * (2u * hc * D);
  const ulong w_off = ulong(h) * D;
  const bool mul_ref_rms = (p.flags & QWEN4_LOOP_FLAG_MUL_REF_RMS) != 0u;
  threadgroup float2 tg2[kSimdgroups];
  threadgroup float tg1[kSimdgroups];

  float2 ss = float2(0.0f);
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 sv = *(device const float4 *)(prev + base + d);
    const float4 av = *(device const float4 *)(anchor + base + d);
    ss.x += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
    ss.y += av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
  }
  const float2 tot = loop_tg_sum2(ss, lane, sg, tg2);
  const float rms_s = precise::sqrt(tot.x / float(D) + p.eps);
  const float rms_a = precise::sqrt(tot.y / float(D) + p.eps);

  float ss_ns = 0.0f;
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 sv = *(device const float4 *)(prev + base + d);
    const float4 av = *(device const float4 *)(anchor + base + d);
    const float4 ws = *(device const float4 *)(norm_s + w_off + d);
    const float4 wa = *(device const float4 *)(norm_a + w_off + d);
    const float4 ns = (sv / rms_s) * (float4(1.0f) + ws);
    const float4 na = (av / rms_a) * (float4(1.0f) + wa);
    ss_ns += ns.x * ns.x + ns.y * ns.y + ns.z * ns.z + ns.w * ns.w;
    *(device bfloat4 *)(cat + row_cat + ulong(h) * D + d) = bfloat4(ns);
    *(device bfloat4 *)(cat + row_cat + ulong(hc + h) * D + d) = bfloat4(na);
  }
  float s_scale = rms_a;
  if (!mul_ref_rms) {
    const float tot_ns = loop_tg_sum(ss_ns, lane, sg, tg1);
    s_scale = rms_a / precise::sqrt(tot_ns / float(D) + p.eps);
  }
  if (tid == 0u) {
    stats[ri * 3u + 0u] = rms_s;
    stats[ri * 3u + 1u] = rms_a;
    stats[ri * 3u + 2u] = s_scale;
  }
}

// Stage 1 of CrossPassMixer: per-stream RMSNorm((1+w)*src/rms) into bf16 [rows, hc, D].
kernel void qwen4_loop_mixer_norm(device const float *src [[buffer(0)]],
                                  device const float *norm_w [[buffer(1)]],
                                  device bfloat *out [[buffer(2)]],
                                  constant Qwen4LoopParams &p [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.y;
  const uint r = group.z;
  if (r >= p.rows || h >= p.streams) return;
  const uint D = p.hidden;
  const ulong base = (ulong(r) * p.streams + h) * D;
  const ulong w_off = ulong(h) * D;
  threadgroup float tg1[kSimdgroups];

  float ss = 0.0f;
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 v = *(device const float4 *)(src + base + d);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  const float rms = precise::sqrt(loop_tg_sum(ss, lane, sg, tg1) / float(D) + p.eps);
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 v = *(device const float4 *)(src + base + d);
    const float4 w = *(device const float4 *)(norm_w + w_off + d);
    *(device bfloat4 *)(out + base + d) = bfloat4((v / rms) * (float4(1.0f) + w));
  }
}

// Low-rank down projection: mid[rows, rank] = x[rows, in_width] @ a_t[rank, in_width]^T
// (x and a_t are bf16, mid is fp32). 4 simdgroups/TG (128 threads), 4 rows tiled per TG.
kernel void qwen4_loop_down_proj(device const bfloat *x [[buffer(0)]],
                                 device const bfloat *a_t [[buffer(1)]],
                                 device float *mid [[buffer(2)]],
                                 constant Qwen4LoopParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rk = group.x * 4u + sg;
  const uint r0 = group.y * 4u;
  if (rk >= p.rank || r0 >= p.rows) return;
  const uint m_act = min(4u, p.rows - r0);
  const uint K = p.in_width;
  device const bfloat *w = a_t + ulong(rk) * K;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k = lane * 4u; k < K; k += 128u) {
    const float4 wv = float4(*(device const bfloat4 *)(w + k));
    for (uint m = 0u; m < m_act; ++m) {
      const float4 xv = float4(*(device const bfloat4 *)(x + ulong(r0 + m) * K + k));
      acc[m] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
  }
  for (uint m = 0u; m < m_act; ++m) {
    const float total = simd_sum(acc[m]);
    if (lane == 0u) mid[ulong(r0 + m) * p.rank + rk] = total;
  }
}

// Low-rank up projection: delta[rows, hc*D] = mid[rows, rank] @ b[rank, hc*D]
// (mid is fp32, b is bf16, delta is fp32). 128 threads/TG, 4 rows tiled per TG.
kernel void qwen4_loop_up_proj(device const float *mid [[buffer(0)]],
                               device const bfloat *b [[buffer(1)]],
                               device float *delta [[buffer(2)]],
                               constant Qwen4LoopParams &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  const uint N = p.streams * p.hidden;
  const uint n = group.x * 128u + tid;
  const uint r0 = group.y * 4u;
  if (r0 >= p.rows) return;
  const uint m_act = min(4u, p.rows - r0);
  threadgroup float s_mid[4][128];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k0 = 0u; k0 < p.rank; k0 += 128u) {
    const uint ck = min(128u, p.rank - k0);
    if (tid < ck) {
      for (uint m = 0u; m < m_act; ++m)
        s_mid[m][tid] = mid[ulong(r0 + m) * p.rank + k0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n < N) {
      for (uint k = 0u; k < ck; ++k) {
        const float bv = float(b[ulong(k0 + k) * N + n]);
        for (uint m = 0u; m < m_act; ++m) acc[m] += s_mid[m][k] * bv;
      }
    }
    if (k0 + 128u < p.rank) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (n < N) {
    for (uint m = 0u; m < m_act; ++m) delta[ulong(r0 + m) * N + n] = acc[m];
  }
}

// Stage 3 of WorkspaceEntry: per-stream delta RMS match + gated anchor/prev/delta combine.
kernel void qwen4_loop_entry_finish(device const float *anchor [[buffer(0)]],
                                    device const float *prev [[buffer(1)]],
                                    device const float *stats [[buffer(2)]],
                                    device const float *delta [[buffer(3)]],
                                    device const float *norm_s [[buffer(4)]],
                                    device const float *gs_tanh [[buffer(5)]],
                                    device const float *gm [[buffer(6)]],
                                    device float *out [[buffer(7)]],
                                    constant Qwen4LoopParams &p [[buffer(8)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.y;
  const uint r = group.z;
  if (r >= p.rows || h >= p.streams) return;
  const uint D = p.hidden;
  const ulong ri = ulong(r) * p.streams + h;
  const ulong base = ri * D;
  const ulong w_off = ulong(h) * D;
  const float rms_s = stats[ri * 3u + 0u];
  const float rms_a = stats[ri * 3u + 1u];
  const float s_scale = stats[ri * 3u + 2u];
  const bool delta_rms_match = (p.flags & QWEN4_LOOP_FLAG_DELTA_RMS_MATCH) != 0u;
  threadgroup float tg1[kSimdgroups];

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float ss_d = 0.0f;
    for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
      const float4 ac = *(device const float4 *)(delta + base + d);
      ss_d += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    }
    const float tot_d = loop_tg_sum(ss_d, lane, sg, tg1);
    d_scale = (tot_d > 0.0f) ? (rms_a / precise::sqrt(tot_d / float(D) + p.eps)) : 0.0f;
  }

  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 af = *(device const float4 *)(anchor + base + d);
    const float4 pf = *(device const float4 *)(prev + base + d);
    const float4 ac = *(device const float4 *)(delta + base + d);
    const float4 nw = float4(1.0f) + *(device const float4 *)(norm_s + w_off + d);
    const float4 gsv = *(device const float4 *)(gs_tanh + w_off + d);
    const float4 gmv = *(device const float4 *)(gm + w_off + d);
    float4 ov;
    for (uint j = 0u; j < 4u; ++j) {
      if (gsv[j] == 0.0f && gmv[j] == 0.0f) {
        ov[j] = af[j];
      } else {
        const float ns = (pf[j] / rms_s) * nw[j];
        const float s_hat = ns * s_scale;
        const float mixed = af[j] + gsv[j] * (s_hat - af[j]);
        ov[j] = mixed + gmv[j] * (ac[j] * d_scale);
      }
    }
    *(device float4 *)(out + base + d) = ov;
  }
}

// Stage 3 of CrossPassMixer: in-place per-stream delta RMS match + dk*x + gamma*delta_hat.
kernel void qwen4_loop_mixer_finish(device float *streams [[buffer(0)]],
                                    device const float *delta [[buffer(1)]],
                                    device const float *one_plus_dkappa [[buffer(2)]],
                                    device const float *gamma [[buffer(3)]],
                                    constant Qwen4LoopParams &p [[buffer(4)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.y;
  const uint r = group.z;
  if (r >= p.rows || h >= p.streams) return;
  const uint D = p.hidden;
  const ulong base = (ulong(r) * p.streams + h) * D;
  const ulong w_off = ulong(h) * D;
  const bool delta_rms_match = (p.flags & QWEN4_LOOP_FLAG_DELTA_RMS_MATCH) != 0u;
  threadgroup float2 tg2[kSimdgroups];

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float2 ss = float2(0.0f);
    for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
      const float4 xv = *(device const float4 *)(streams + base + d);
      const float4 ac = *(device const float4 *)(delta + base + d);
      ss.x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
      ss.y += ac.x * ac.x + ac.y * ac.y + ac.z * ac.z + ac.w * ac.w;
    }
    const float2 tot = loop_tg_sum2(ss, lane, sg, tg2);
    const float rms_x = precise::sqrt(tot.x / float(D) + p.eps);
    d_scale = (tot.y > 0.0f) ? (rms_x / precise::sqrt(tot.y / float(D) + p.eps)) : 0.0f;
  }

  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 xv = *(device const float4 *)(streams + base + d);
    const float4 ac = *(device const float4 *)(delta + base + d);
    const float4 dk = *(device const float4 *)(one_plus_dkappa + w_off + d);
    const float4 gm = *(device const float4 *)(gamma + w_off + d);
    *(device float4 *)(streams + base + d) = dk * xv + gm * (ac * d_scale);
  }
}

// Optional LoopCD-Hidden extrapolation (per-stream RMS-matched, in-place on streams).
kernel void qwen4_loop_cd_hidden(device float *streams [[buffer(0)]],
                                 device const float *ref [[buffer(1)]],
                                 constant Qwen4LoopParams &p [[buffer(2)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.y;
  const uint r = group.z;
  if (r >= p.rows || h >= p.streams || p.omega == 0.0f) return;
  const uint D = p.hidden;
  const ulong base = (ulong(r) * p.streams + h) * D;
  threadgroup float2 tg2[kSimdgroups];

  float2 ss = float2(0.0f);
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 ff = *(device const float4 *)(streams + base + d);
    const float4 rf = *(device const float4 *)(ref + base + d);
    const float4 hv = ff + p.omega * (ff - rf);
    ss.x += ff.x * ff.x + ff.y * ff.y + ff.z * ff.z + ff.w * ff.w;
    ss.y += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  }
  const float2 tot = loop_tg_sum2(ss, lane, sg, tg2);
  const float ratio = precise::sqrt(tot.x / float(D) + p.eps) / precise::sqrt(tot.y / float(D) + p.eps);
  for (uint d = tid * 4u; d < D; d += kRowThreads * 4u) {
    const float4 ff = *(device const float4 *)(streams + base + d);
    const float4 rf = *(device const float4 *)(ref + base + d);
    *(device float4 *)(streams + base + d) = (ff + p.omega * (ff - rf)) * ratio;
  }
}
