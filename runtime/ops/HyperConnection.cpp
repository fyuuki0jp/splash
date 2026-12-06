#include "ops/HyperConnection.hpp"

#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

void requireShape(HyperShape shape) {
  if (!shape.hidden || !shape.streams || shape.streams > HYPER_CONNECTION_MAXIMUM_STREAMS)
    throw std::invalid_argument("invalid hyper-connection shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

HyperConnectionParams hyperParams(HyperShape shape, uint32_t rows, bool inject = false) {
  return {rows, shape.hidden, shape.streams, shape.rank, inject ? 1u : 0u};
}

// The bytes of `rows` rows of the fp32 streams, of `rows` bf16 rows of
// `width` values, and of `rows` rows' injection weights, an fp32 per stream.
uint64_t streamBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t bfloat16Bytes(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t weightBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.streams * sizeof(float); }

} // namespace

std::string hyperNormKernel(bool quarters, uint32_t hidden) {
  return std::string(quarters ? "hyper_connection_norm_quarters_" : "hyper_connection_norm_loaded_") +
         std::to_string(hidden);
}

void HyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                              HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(embedding, bfloat16Bytes(rows, shape.hidden), "hyper-connection embedding");
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  graph.add("hyper_connection_init", {std::move(embedding), std::move(streams)}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                              metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                              HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  if (injects) {
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
    requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  }
  // A mix without injection binds its norm in the unused slots.
  std::vector<metal::MetalBuffer> bindings{std::move(streams), norm.buffer, injects ? inject : norm.buffer,
                                           std::move(normalized), injects ? weights : norm.buffer};
  // An injecting mix of decode's few rows runs a threadgroup of a quarter per
  // stream each, the rest one of kThreads (kernels/shared/hyper_connection.metal).
  const bool quarters = injects && rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS;
  graph.add(hyperNormKernel(quarters, shape.hidden), std::move(bindings),
            hyperParams(shape, rows, injects), {rows, 1, 1},
            {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : kThreads, 1, 1});
}

PreparedInput HyperConnection::addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_low", {std::move(low)}, hyperParams(shape, rows), {groups(rows * shape.rank), 1, 1},
              {kThreads, 1, 1});
    return {};
  }
  requireTableScratch(scratch, layout, shape.rank, rows);
  graph.add(std::string("hyper_connection_low") + tableSuffix(layout), {low, scratch.input, scratch.sums},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
  return {std::move(low), layout};
}

PreparedInput HyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized,
                                      metal::MetalBuffer gate, metal::MetalBuffer mixed, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(gate, bfloat16Bytes(rows, shape.width()), "hyper-connection gate");
  requireBytes(mixed, bfloat16Bytes(rows, shape.hidden), "hyper-connection mix");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_mix", {std::move(normalized), std::move(gate), std::move(mixed)},
              hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
    return {};
  }
  // Each threadgroup writes whole spans of its 256 values.
  if (shape.hidden % kThreads) throw std::invalid_argument("a mix table takes whole threadgroups of values");
  requireTableScratch(scratch, layout, shape.hidden, rows);
  graph.add(std::string("hyper_connection_mix") + tableSuffix(layout),
            {std::move(normalized), std::move(gate), mixed, scratch.input, scratch.sums}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
  return {std::move(mixed), layout};
}

void HyperConnection::addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer weights, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  graph.add("hyper_connection_combine", {std::move(streams), std::move(branch), std::move(weights)},
            hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                    metal::MetalBuffer destination, RowRegion to, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows || uint64_t{to.column} + shape.hidden > to.stride) throw std::invalid_argument("invalid stream mean");
  requireBytes(streams, streamBytes(shape, rows), "stream mean input");
  requireBytes(destination, (uint64_t{to.row} + rows) * to.stride * sizeof(uint16_t), "stream mean output");
  const HyperStreamMeanParams mean{rows, shape.hidden, shape.streams, to.row, to.stride, to.column};
  graph.add("hyper_connection_stream_mean", {std::move(streams), std::move(destination)}, mean,
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopCopy(metal::CommandGraph &graph, metal::MetalBuffer src, metal::MetalBuffer dst,
                                  HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(src, streamBytes(shape, rows), "loop copy src");
  requireBytes(dst, streamBytes(shape, rows), "loop copy dst");
  const uint64_t total = uint64_t{rows} * shape.width();
  const uint32_t vecs = static_cast<uint32_t>((total + 3) / 4);
  const Qwen4LoopParams params{rows, shape.hidden, shape.streams, shape.width(), 0, 0, 1e-6f, 0.0f};
  graph.add("qwen4_loop_copy_f32", {std::move(src), std::move(dst)}, params, {groups(vecs), 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopWorkspaceEntry(metal::CommandGraph &graph, metal::MetalBuffer anchor,
                                            metal::MetalBuffer prev, metal::MetalBuffer streamsOut,
                                            const LoopEntryWeights &weights, const LoopScratch &scratch,
                                            HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!weights.rank || (shape.hidden & 3u) != 0u)
    throw std::invalid_argument("invalid Qwen4 loop workspace entry shape");
  const uint32_t width = shape.width();
  const uint32_t inWidth = 2u * width;
  requireBytes(anchor, streamBytes(shape, rows), "loop entry anchor");
  requireBytes(prev, streamBytes(shape, rows), "loop entry prev");
  requireBytes(streamsOut, streamBytes(shape, rows), "loop entry output");
  requireBytes(weights.normS, uint64_t{width} * sizeof(float), "loop entry normS");
  requireBytes(weights.normA, uint64_t{width} * sizeof(float), "loop entry normA");
  requireBytes(weights.aT, uint64_t{weights.rank} * inWidth * sizeof(uint16_t), "loop entry aT");
  requireBytes(weights.b, uint64_t{weights.rank} * width * sizeof(uint16_t), "loop entry b");
  requireBytes(weights.gsTanh, uint64_t{width} * sizeof(float), "loop entry gsTanh");
  requireBytes(weights.gm, uint64_t{width} * sizeof(float), "loop entry gm");
  requireBytes(scratch.cat, bfloat16Bytes(rows, inWidth), "loop entry cat");
  requireBytes(scratch.mid, uint64_t{rows} * weights.rank * sizeof(float), "loop entry mid");
  requireBytes(scratch.delta, streamBytes(shape, rows), "loop entry delta");
  requireBytes(scratch.stats, uint64_t{rows} * shape.streams * 3u * sizeof(float), "loop entry stats");

  const Qwen4LoopParams params{rows, shape.hidden, shape.streams, inWidth, weights.rank, weights.flags, 1e-6f, 0.0f};
  graph.add("qwen4_loop_entry_norm_concat",
            {anchor, prev, weights.normS, weights.normA, scratch.cat, scratch.stats}, params,
            {1, shape.streams, rows}, {kThreads, 1, 1});
  graph.add("qwen4_loop_down_proj", {scratch.cat, weights.aT, scratch.mid}, params,
            {(weights.rank + 3u) / 4u, (rows + 3u) / 4u, 1}, {128, 1, 1});
  graph.add("qwen4_loop_up_proj", {scratch.mid, weights.b, scratch.delta}, params,
            {(width + 127u) / 128u, (rows + 3u) / 4u, 1}, {128, 1, 1});
  graph.add("qwen4_loop_entry_finish",
            {std::move(anchor), std::move(prev), scratch.stats, scratch.delta, weights.normS, weights.gsTanh,
             weights.gm, std::move(streamsOut)},
            params, {1, shape.streams, rows}, {kThreads, 1, 1});
}

void HyperConnection::addLoopCrossPassMixer(metal::CommandGraph &graph, metal::MetalBuffer streamsInOut,
                                            metal::MetalBuffer src, const LoopMixerWeights &weights,
                                            const LoopScratch &scratch, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!weights.rank || (shape.hidden & 3u) != 0u)
    throw std::invalid_argument("invalid Qwen4 loop cross-pass mixer shape");
  const uint32_t width = shape.width();
  requireBytes(streamsInOut, streamBytes(shape, rows), "loop mixer streams");
  requireBytes(src, streamBytes(shape, rows), "loop mixer src");
  requireBytes(weights.norm, uint64_t{width} * sizeof(float), "loop mixer norm");
  requireBytes(weights.aT, uint64_t{weights.rank} * width * sizeof(uint16_t), "loop mixer aT");
  requireBytes(weights.b, uint64_t{weights.rank} * width * sizeof(uint16_t), "loop mixer b");
  requireBytes(weights.onePlusDkappa, uint64_t{width} * sizeof(float), "loop mixer onePlusDkappa");
  requireBytes(weights.gamma, uint64_t{width} * sizeof(float), "loop mixer gamma");
  requireBytes(scratch.cat, bfloat16Bytes(rows, width), "loop mixer norm scratch");
  requireBytes(scratch.mid, uint64_t{rows} * weights.rank * sizeof(float), "loop mixer mid");
  requireBytes(scratch.delta, streamBytes(shape, rows), "loop mixer delta");

  const Qwen4LoopParams params{rows, shape.hidden, shape.streams, width, weights.rank, weights.flags, 1e-6f, 0.0f};
  graph.add("qwen4_loop_mixer_norm", {std::move(src), weights.norm, scratch.cat}, params,
            {1, shape.streams, rows}, {kThreads, 1, 1});
  graph.add("qwen4_loop_down_proj", {scratch.cat, weights.aT, scratch.mid}, params,
            {(weights.rank + 3u) / 4u, (rows + 3u) / 4u, 1}, {128, 1, 1});
  graph.add("qwen4_loop_up_proj", {scratch.mid, weights.b, scratch.delta}, params,
            {(width + 127u) / 128u, (rows + 3u) / 4u, 1}, {128, 1, 1});
  graph.add("qwen4_loop_mixer_finish",
            {std::move(streamsInOut), scratch.delta, weights.onePlusDkappa, weights.gamma}, params,
            {1, shape.streams, rows}, {kThreads, 1, 1});
}

void HyperConnection::addLoopCdHidden(metal::CommandGraph &graph, metal::MetalBuffer streamsInOut,
                                      metal::MetalBuffer ref, float omega, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (omega == 0.0f) return;
  requireBytes(streamsInOut, streamBytes(shape, rows), "loop cd streams");
  requireBytes(ref, streamBytes(shape, rows), "loop cd ref");
  const Qwen4LoopParams params{rows, shape.hidden, shape.streams, shape.width(), 0, 0, 1e-6f, omega};
  graph.add("qwen4_loop_cd_hidden", {std::move(streamsInOut), std::move(ref)}, params,
            {1, shape.streams, rows}, {kThreads, 1, 1});
}

} // namespace splash::ops
