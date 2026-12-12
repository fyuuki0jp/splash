#pragma once

// Splash-native 2-level PHOTON hierarchical context compressor & semantic recall
// manager. Compresses arbitrarily long logical prompts (> exactThresholdTokens,
// e.g. 200K–4M+ logical tokens) on GPU into a bounded physical resident sequence:
//   [Verbatim System/Tool Prefix | Continuous L1/L2 Latents + Top-M GPU Semantic
//    Recalled Verbatim 128-Token Spans | Verbatim Rolling Tail & Active Query]
// while leaving prompts <= exactThresholdTokens 100% untouched.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

enum class PhotonMode : uint8_t { Off, Lossless, Adaptive };

struct PhotonContextConfig final {
  PhotonMode mode = PhotonMode::Lossless;
  uint32_t exactThresholdTokens = 12288;
  uint32_t maxPhysicalTokens = 12288;
  uint32_t prefixKeepTokens = 1536;
  uint32_t tailKeepTokens = 4096;
  uint32_t recallTopChunks = 16;
  float adaptiveConfidence = 0.965F;
  float adaptiveMargin = 0.55F;
  uint32_t adaptiveMaxHorizon = 24;
};

struct PhotonCompressedPrompt final {
  uint64_t logicalTokenCount = 0;
  std::vector<uint32_t> physicalTokens;
  std::vector<uint32_t> latentPositions;      // Sorted physical indices holding continuous BF16 latents
  std::vector<uint16_t> latentEmbeddingsBf16; // [latentPositions.size() * hiddenSize]
  std::vector<uint32_t> recalledChunkIndices; // Middle chunk indices recalled verbatim
  uint32_t l1LatentCount = 0;
  uint32_t l2SuperLatentCount = 0;
  double compressionMilliseconds = 0.0;
};

struct PhotonChunkInjection final {
  metal::MetalBuffer srcLatents;
  metal::MetalBuffer dstRows;
  metal::MetalBuffer latentRowMask;
  uint32_t injectedCount = 0;
};

class PhotonContextManager final {
public:
  [[nodiscard]] static PhotonContextConfig configFromEnv();

  [[nodiscard]] static std::optional<PhotonCompressedPrompt>
  compressPrompt(metal::MetalBackend &backend, const QwenTarget &target, std::span<const uint32_t> logicalTokens,
                 const PhotonContextConfig &config);

  // Scatters any continuous PHOTON latent rows falling inside each sequence of a
  // prefill chunk directly into `dstHidden0` after `target.addEmbedding`, and
  // returns a bitmask buffer (`latentRowMask`) over `[0, totalChunkRows)` for
  // Neutral PLE masking in Layer 1 (`ngram_embedding_gate_masked`).
  struct SequenceSpan final {
    uint64_t physicalBegin = 0;
    uint32_t count = 0;
    uint32_t chunkRowBegin = 0;
  };

  [[nodiscard]] static PhotonChunkInjection
  injectPrefillChunk(metal::MetalBackend &backend, metal::CommandGraph &graph, const PhotonCompressedPrompt &compressed,
                     std::span<const SequenceSpan> spans, const metal::MetalBuffer &dstHidden0, uint32_t totalChunkRows,
                     uint32_t hiddenSize);
};

} // namespace splash::model
