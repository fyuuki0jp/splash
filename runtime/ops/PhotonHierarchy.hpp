#pragma once

// Splash-native 2-level PHOTON hierarchical context summarization, Coarse-to-Fine
// prefix conditioning, and GPU cosine semantic recall (kernels/shared/photon_hierarchy.metal).

#include "metal/CommandGraph.hpp"
#include "metal/abi/PhotonHierarchy.h"

#include <cstdint>

namespace splash::ops {

struct PhotonEncoderWeights final {
  metal::MetalBuffer salience;   // BF16 [hidden]
  metal::MetalBuffer norm;       // BF16 [hidden]
  metal::MetalBuffer down;       // BF16 [rank, hidden]
  metal::MetalBuffer up;         // BF16 [hidden, rank]
  metal::MetalBuffer recallProj; // BF16 [recallDim, hidden] (optional for L2)
};

struct PhotonConditionerWeights final {
  metal::MetalBuffer norm;    // BF16 [hidden]
  metal::MetalBuffer down;    // BF16 [rank, hidden]
  metal::MetalBuffer up;      // BF16 [prefixLatents * hidden, rank]
  metal::MetalBuffer outNorm; // BF16 [hidden]
};

struct PhotonHierarchy final {
  static void addSummarize(metal::CommandGraph &graph, metal::MetalBuffer chunksEmb,
                           const PhotonEncoderWeights &weights, metal::MetalBuffer latentsOut,
                           metal::MetalBuffer keysOut, uint32_t chunks, uint32_t chunkTokens, uint32_t hidden,
                           uint32_t rank, uint32_t recallDim, bool writeKeys, float eps = 1e-6F);

  static void addConditionPrefix(metal::CommandGraph &graph, metal::MetalBuffer coarseHyper,
                                 const PhotonConditionerWeights &weights, metal::MetalBuffer prefixOut, uint32_t rows,
                                 uint32_t prefixLatents, uint32_t hidden, uint32_t rank, float eps = 1e-6F);

  static void addSemanticRecall(metal::CommandGraph &graph, metal::MetalBuffer queryKey, metal::MetalBuffer chunkKeys,
                                metal::MetalBuffer scoresScratch, metal::MetalBuffer topIndicesOut,
                                metal::MetalBuffer topScoresOut, uint32_t numChunks, uint32_t recallDim, uint32_t topK,
                                bool sortChronological = true);

  static void addScatterLatentRows(metal::CommandGraph &graph, metal::MetalBuffer srcLatents,
                                   metal::MetalBuffer dstRows, metal::MetalBuffer dstHidden0, uint32_t count,
                                   uint32_t hidden);
};

} // namespace splash::ops
