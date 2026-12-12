#include "ops/PhotonHierarchy.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = 256;

} // namespace

void PhotonHierarchy::addSummarize(metal::CommandGraph &graph, metal::MetalBuffer chunksEmb,
                                   const PhotonEncoderWeights &weights, metal::MetalBuffer latentsOut,
                                   metal::MetalBuffer keysOut, uint32_t chunks, uint32_t chunkTokens, uint32_t hidden,
                                   uint32_t rank, uint32_t recallDim, bool writeKeys, float eps) {
  if (!chunks || !chunkTokens || chunkTokens > SPLASH_PHOTON_MAX_CHUNK_TOKENS || !hidden ||
      hidden > SPLASH_PHOTON_MAX_HIDDEN || !rank || rank > SPLASH_PHOTON_MAX_RANK)
    throw std::invalid_argument("invalid PHOTON summarize geometry");
  if (writeKeys && (!recallDim || recallDim > SPLASH_PHOTON_MAX_RECALL_DIM))
    throw std::invalid_argument("invalid PHOTON recall key dimension");

  requireBytes(chunksEmb, uint64_t{chunks} * chunkTokens * hidden * sizeof(uint16_t), "PHOTON chunk embeddings");
  requireBytes(weights.salience, uint64_t{hidden} * sizeof(uint16_t), "PHOTON salience");
  requireBytes(weights.norm, uint64_t{hidden} * sizeof(uint16_t), "PHOTON norm");
  requireBytes(weights.down, uint64_t{rank} * hidden * sizeof(uint16_t), "PHOTON down");
  requireBytes(weights.up, uint64_t{hidden} * rank * sizeof(uint16_t), "PHOTON up");
  requireBytes(latentsOut, uint64_t{chunks} * hidden * sizeof(uint16_t), "PHOTON latents");

  metal::MetalBuffer recallW = weights.recallProj ? weights.recallProj : weights.norm;
  metal::MetalBuffer keysBuf = writeKeys ? std::move(keysOut) : latentsOut;
  if (writeKeys) {
    requireBytes(recallW, uint64_t{recallDim} * hidden * sizeof(uint16_t), "PHOTON recall projection");
    requireBytes(keysBuf, uint64_t{chunks} * recallDim * sizeof(uint16_t), "PHOTON recall keys");
  }

  const PhotonSummarizeParams params{chunks, chunkTokens, hidden, rank, recallDim, writeKeys ? 1U : 0U, eps, 0U};
  graph.add("photon_chunk_summarize_bf16",
            {std::move(chunksEmb), weights.salience, weights.norm, weights.down, weights.up, std::move(recallW),
             std::move(latentsOut), std::move(keysBuf)},
            params, {chunks, 1, 1}, {kThreads, 1, 1});
}

void PhotonHierarchy::addConditionPrefix(metal::CommandGraph &graph, metal::MetalBuffer coarseHyper,
                                         const PhotonConditionerWeights &weights, metal::MetalBuffer prefixOut,
                                         uint32_t rows, uint32_t prefixLatents, uint32_t hidden, uint32_t rank,
                                         float eps) {
  if (!rows || !prefixLatents || !hidden || hidden > SPLASH_PHOTON_MAX_HIDDEN || !rank ||
      rank > SPLASH_PHOTON_MAX_RANK)
    throw std::invalid_argument("invalid PHOTON condition prefix geometry");

  requireBytes(coarseHyper, uint64_t{rows} * hidden * sizeof(uint16_t), "PHOTON coarse hyper");
  requireBytes(weights.norm, uint64_t{hidden} * sizeof(uint16_t), "PHOTON cond norm");
  requireBytes(weights.down, uint64_t{rank} * hidden * sizeof(uint16_t), "PHOTON cond down");
  requireBytes(weights.up, uint64_t{prefixLatents} * hidden * rank * sizeof(uint16_t), "PHOTON cond up");
  requireBytes(weights.outNorm, uint64_t{hidden} * sizeof(uint16_t), "PHOTON cond out norm");
  requireBytes(prefixOut, uint64_t{rows} * prefixLatents * hidden * sizeof(uint16_t), "PHOTON prefix out");

  const PhotonConditionParams params{rows, prefixLatents, hidden, rank, eps, 0U};
  graph.add("photon_condition_prefix_bf16",
            {std::move(coarseHyper), weights.norm, weights.down, weights.up, weights.outNorm, std::move(prefixOut)},
            params, {rows, 1, 1}, {kThreads, 1, 1});
}

void PhotonHierarchy::addSemanticRecall(metal::CommandGraph &graph, metal::MetalBuffer queryKey,
                                        metal::MetalBuffer chunkKeys, metal::MetalBuffer scoresScratch,
                                        metal::MetalBuffer topIndicesOut, metal::MetalBuffer topScoresOut,
                                        uint32_t numChunks, uint32_t recallDim, uint32_t topK,
                                        bool sortChronological) {
  if (!numChunks || !recallDim || recallDim > SPLASH_PHOTON_MAX_RECALL_DIM || !topK ||
      topK > SPLASH_PHOTON_MAX_TOPK)
    throw std::invalid_argument("invalid PHOTON semantic recall geometry");
  const uint32_t effectiveK = std::min(topK, numChunks);
  requireBytes(queryKey, uint64_t{recallDim} * sizeof(uint16_t), "PHOTON query key");
  requireBytes(chunkKeys, uint64_t{numChunks} * recallDim * sizeof(uint16_t), "PHOTON chunk keys");
  requireBytes(scoresScratch, uint64_t{numChunks} * sizeof(float), "PHOTON recall scores");
  requireBytes(topIndicesOut, uint64_t{effectiveK} * sizeof(uint32_t), "PHOTON recall indices");
  requireBytes(topScoresOut, uint64_t{effectiveK} * sizeof(float), "PHOTON recall top scores");

  const PhotonRecallScoreParams scoreParams{numChunks, recallDim};
  const uint32_t scoreGroups = (numChunks + 7U) / 8U;
  graph.add("photon_semantic_recall_scores", {std::move(queryKey), std::move(chunkKeys), scoresScratch}, scoreParams,
            {scoreGroups, 1, 1}, {kThreads, 1, 1});

  const PhotonRecallSelectParams selParams{numChunks, effectiveK, sortChronological ? 1U : 0U, 0U};
  graph.add("photon_semantic_recall_select",
            {std::move(scoresScratch), std::move(topIndicesOut), std::move(topScoresOut)}, selParams, {1, 1, 1},
            {kThreads, 1, 1});
}

void PhotonHierarchy::addScatterLatentRows(metal::CommandGraph &graph, metal::MetalBuffer srcLatents,
                                           metal::MetalBuffer dstRows, metal::MetalBuffer dstHidden0, uint32_t count,
                                           uint32_t hidden) {
  if (!count || !hidden)
    throw std::invalid_argument("invalid PHOTON scatter rows geometry");
  requireBytes(srcLatents, uint64_t{count} * hidden * sizeof(uint16_t), "PHOTON scatter src");
  requireBytes(dstRows, uint64_t{count} * sizeof(uint32_t), "PHOTON scatter dst rows");
  requireBytes(dstHidden0, uint64_t{hidden} * sizeof(uint16_t), "PHOTON scatter dst hidden");

  const PhotonScatterRowsParams params{count, hidden};
  const uint32_t groupsX = (hidden + kThreads - 1U) / kThreads;
  graph.add("photon_scatter_latent_rows_bf16", {std::move(srcLatents), std::move(dstRows), std::move(dstHidden0)},
            params, {groupsX, count, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
