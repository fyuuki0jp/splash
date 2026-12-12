#include "model/PhotonContextManager.hpp"

#include "AwakeClock.hpp"
#include "ops/PhotonHierarchy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace splash::model {
namespace {

uint32_t envUint(const char *name, uint32_t fallback, uint32_t minVal, uint32_t maxVal) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  const unsigned long v = std::strtoul(raw, &end, 10);
  if (!end || *end != '\0' || v < minVal || v > maxVal)
    throw std::invalid_argument(std::string(name) + " is out of range");
  return static_cast<uint32_t>(v);
}

float envFloat(const char *name, float fallback, float minVal, float maxVal) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  const float v = std::strtof(raw, &end);
  if (!end || *end != '\0' || !std::isfinite(v) || v < minVal || v > maxVal)
    throw std::invalid_argument(std::string(name) + " is out of range");
  return v;
}

} // namespace

PhotonContextConfig PhotonContextManager::configFromEnv() {
  PhotonContextConfig cfg;
  if (const char *raw = std::getenv("SPLASH_PHOTON_MODE"); raw && *raw) {
    const std::string_view v(raw);
    if (v == "0" || v == "off" || v == "false") cfg.mode = PhotonMode::Off;
    else if (v == "lossless" || v == "1" || v == "on" || v == "auto") cfg.mode = PhotonMode::Lossless;
    else if (v == "adaptive" || v == "turbo" || v == "recgen") cfg.mode = PhotonMode::Adaptive;
    else throw std::invalid_argument("SPLASH_PHOTON_MODE must be lossless, adaptive, or off");
  }
  cfg.exactThresholdTokens = envUint("SPLASH_PHOTON_THRESHOLD", 12288, 512, 1048576);
  cfg.maxPhysicalTokens = envUint("SPLASH_PHOTON_PHYSICAL_BUDGET", 12288, 1024, 262144);
  cfg.prefixKeepTokens = envUint("SPLASH_PHOTON_PREFIX_TOKENS", 1536, 64, 65536);
  cfg.tailKeepTokens = envUint("SPLASH_PHOTON_TAIL_TOKENS", 4096, 256, 65536);
  cfg.recallTopChunks = envUint("SPLASH_PHOTON_RECALL_CHUNKS", 16, 1, 64);
  cfg.adaptiveConfidence = envFloat("SPLASH_PHOTON_CONFIDENCE", 0.965F, 0.50F, 1.0F);
  cfg.adaptiveMargin = envFloat("SPLASH_PHOTON_MARGIN", 0.55F, 0.0F, 1.0F);
  cfg.adaptiveMaxHorizon = envUint("SPLASH_PHOTON_HORIZON", 24, 7, 128);
  return cfg;
}

std::optional<PhotonCompressedPrompt>
PhotonContextManager::compressPrompt(metal::MetalBackend &backend, const QwenTarget &target,
                                     std::span<const uint32_t> logicalTokens, const PhotonContextConfig &config) {
  const Qwen4PhotonWeights *photon = target.photonWeights();
  if (config.mode == PhotonMode::Off || !photon || logicalTokens.size() <= config.exactThresholdTokens ||
      logicalTokens.size() <= uint64_t{config.prefixKeepTokens} + config.tailKeepTokens + photon->l1ChunkTokens)
    return std::nullopt;

  const auto started = AwakeClock::now();
  const uint32_t H = photon->hiddenSize;
  const uint32_t R = photon->rank;
  const uint32_t K = photon->recallDim;
  const uint32_t C1 = photon->l1ChunkTokens;
  const uint32_t C2 = photon->l2ChunkLatents;

  const uint64_t total = logicalTokens.size();
  const uint32_t maxMiddleChunks = static_cast<uint32_t>(total / C1);
  const uint32_t minLatentRows = (C2 > 1) ? ((maxMiddleChunks + C2 - 1U) / C2) : maxMiddleChunks;
  if (config.maxPhysicalTokens <= uint64_t{minLatentRows} + 64U) return std::nullopt;

  const uint64_t verbatimCap = config.maxPhysicalTokens - minLatentRows;
  const uint64_t prefixLen = std::min<uint64_t>({config.prefixKeepTokens, total / 4, verbatimCap / 4});
  const uint64_t tailKeepCap = std::min<uint64_t>(config.tailKeepTokens, verbatimCap - prefixLen);
  const uint64_t rawMiddleAvail = total - prefixLen - std::min<uint64_t>(tailKeepCap, total - prefixLen);
  const uint32_t middleChunks = static_cast<uint32_t>(rawMiddleAvail / C1);
  if (!middleChunks) return std::nullopt;

  const uint64_t middleTokens = uint64_t{middleChunks} * C1;
  const uint64_t tailBegin = prefixLen + middleTokens;
  const uint64_t tailLen = total - tailBegin;
  const uint32_t actualMinLatents = (C2 > 1) ? ((middleChunks + C2 - 1U) / C2) : middleChunks;
  if (prefixLen + tailLen + actualMinLatents > config.maxPhysicalTokens) return std::nullopt;

  // Allocate temporary GPU workspace for batched Level-1 summarization (up to 512 chunks = 65,536 tokens/batch)
  // and ensure capacity covers the 48-token recall query span even for small L1 chunk sizes.
  constexpr uint32_t kBatchChunks = 512;
  const uint32_t batchChunks = std::min(middleChunks, kBatchChunks);
  const uint32_t batchTokens = batchChunks * C1;
  const uint32_t scratchTokens = std::max<uint32_t>(batchTokens, 48U);

  metal::MetalBuffer tokScratch =
      backend.allocateBuffer(uint64_t{scratchTokens} * sizeof(uint32_t), metal::BufferStorage::Shared, "photon-tok");
  metal::MetalBuffer embScratch = backend.allocateBuffer(uint64_t{scratchTokens} * H * sizeof(uint16_t),
                                                         metal::BufferStorage::Shared, "photon-emb");
  metal::MetalBuffer l1Latents =
      backend.allocateBuffer(uint64_t{middleChunks} * H * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-l1");
  metal::MetalBuffer l1Keys =
      backend.allocateBuffer(uint64_t{middleChunks} * K * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-key");

  for (uint32_t firstChunk = 0; firstChunk < middleChunks; firstChunk += batchChunks) {
    const uint32_t curChunks = std::min(batchChunks, middleChunks - firstChunk);
    const uint32_t curTokens = curChunks * C1;
    std::memcpy(tokScratch.contents(), logicalTokens.data() + prefixLen + uint64_t{firstChunk} * C1,
                uint64_t{curTokens} * sizeof(uint32_t));
    metal::CommandGraph graph;
    target.addEmbedding(graph, backend.view(tokScratch, 0, uint64_t{curTokens} * sizeof(uint32_t)),
                        backend.view(embScratch, 0, uint64_t{curTokens} * H * sizeof(uint16_t)), curTokens);
    ops::PhotonHierarchy::addSummarize(
        graph, backend.view(embScratch, 0, uint64_t{curTokens} * H * sizeof(uint16_t)), photon->l1,
        backend.view(l1Latents, uint64_t{firstChunk} * H * sizeof(uint16_t), uint64_t{curChunks} * H * sizeof(uint16_t)),
        backend.view(l1Keys, uint64_t{firstChunk} * K * sizeof(uint16_t), uint64_t{curChunks} * K * sizeof(uint16_t)),
        curChunks, C1, H, R, K, /*writeKeys=*/true);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }

  // Build active user query span from the end of the user turn (stepping back past trailing ChatML assistant/think tags)
  uint64_t queryEnd = total;
  const uint64_t scanFloor = total > 24 ? total - 24 : tailBegin;
  for (uint64_t p = total; p > scanFloor; --p) {
    // Qwen ChatML <|im_end|> is 248046 (special tokens >= 248044): stop right before the closing user <|im_end|>.
    if (logicalTokens[p - 1] == 248046U) {
      queryEnd = p - 1;
      break;
    }
  }
  if (queryEnd == total && queryEnd > 8) queryEnd -= 4;
  if (queryEnd <= tailBegin) queryEnd = total;
  const uint32_t querySpanTokens = static_cast<uint32_t>(std::min<uint64_t>(48U, queryEnd - tailBegin));
  const uint64_t queryBegin = queryEnd - querySpanTokens;

  const uint32_t maxRecallByBudget =
      config.maxPhysicalTokens > prefixLen + tailLen + actualMinLatents
          ? static_cast<uint32_t>((config.maxPhysicalTokens - prefixLen - tailLen - actualMinLatents) / C1)
          : 0U;
  const uint32_t topK = std::min({config.recallTopChunks, middleChunks, maxRecallByBudget,
                                  uint32_t{SPLASH_PHOTON_MAX_TOPK}});

  std::vector<bool> recalled(middleChunks, false);
  std::vector<uint32_t> recalledIndices;
  if (topK > 0 && querySpanTokens > 0) {
    metal::MetalBuffer queryLatent =
        backend.allocateBuffer(uint64_t{H} * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-qlat");
    metal::MetalBuffer queryKey =
        backend.allocateBuffer(uint64_t{K} * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-qkey");
    metal::MetalBuffer scoresBuf =
        backend.allocateBuffer(uint64_t{middleChunks} * sizeof(float), metal::BufferStorage::Shared, "photon-scores");
    metal::MetalBuffer topIndicesBuf =
        backend.allocateBuffer(uint64_t{topK} * sizeof(uint32_t), metal::BufferStorage::Shared, "photon-topidx");
    metal::MetalBuffer topScoresBuf =
        backend.allocateBuffer(uint64_t{topK} * sizeof(float), metal::BufferStorage::Shared, "photon-topscr");

    std::memcpy(tokScratch.contents(), logicalTokens.data() + queryBegin, uint64_t{querySpanTokens} * sizeof(uint32_t));
    {
      metal::CommandGraph graph;
      target.addEmbedding(graph, backend.view(tokScratch, 0, uint64_t{querySpanTokens} * sizeof(uint32_t)),
                          backend.view(embScratch, 0, uint64_t{querySpanTokens} * H * sizeof(uint16_t)), querySpanTokens);
      ops::PhotonHierarchy::addSummarize(graph,
                                         backend.view(embScratch, 0, uint64_t{querySpanTokens} * H * sizeof(uint16_t)),
                                         photon->l1, queryLatent, queryKey, 1, querySpanTokens, H, R, K,
                                         /*writeKeys=*/true);
      ops::PhotonHierarchy::addSemanticRecall(graph, queryKey, l1Keys, scoresBuf, topIndicesBuf, topScoresBuf,
                                              middleChunks, K, topK, /*sortChronological=*/true);
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    }

    recalledIndices.reserve(topK);
    const auto *picked = static_cast<const uint32_t *>(topIndicesBuf.contents());
    for (uint32_t i = 0; i < topK; ++i) {
      if (picked[i] < middleChunks && !recalled[picked[i]]) {
        recalled[picked[i]] = true;
        recalledIndices.push_back(picked[i]);
      }
    }
  }

  const uint64_t fixedVerbatim = prefixLen + tailLen + uint64_t{static_cast<uint32_t>(recalledIndices.size())} * C1;
  const uint32_t nonRecalledChunks = middleChunks - static_cast<uint32_t>(recalledIndices.size());
  const uint32_t latentBudget =
      config.maxPhysicalTokens > fixedVerbatim ? static_cast<uint32_t>(config.maxPhysicalTokens - fixedVerbatim) : 0U;
  const bool useLevel2 = (nonRecalledChunks > latentBudget) && (C2 > 1);

  const auto *l1Ptr = static_cast<const uint16_t *>(l1Latents.contents());

  // Collect any Level-2 groups of C2 contiguous non-recalled L1 latents to summarize on GPU in one batch
  struct L2Span {
    uint32_t startChunk = 0;
  };
  std::vector<L2Span> l2Spans;
  if (useLevel2) {
    uint32_t c = 0;
    while (c < middleChunks) {
      if (recalled[c]) {
        ++c;
        continue;
      }
      uint32_t runEnd = c;
      while (runEnd < middleChunks && !recalled[runEnd]) ++runEnd;
      for (uint32_t g = c; g + C2 <= runEnd; g += C2) l2Spans.push_back({g});
      c = runEnd;
    }
  }

  std::vector<uint16_t> l2Host;
  if (!l2Spans.empty()) {
    const auto nGroups = static_cast<uint32_t>(l2Spans.size());
    metal::MetalBuffer l2In =
        backend.allocateBuffer(uint64_t{nGroups} * C2 * H * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-l2in");
    metal::MetalBuffer l2Out =
        backend.allocateBuffer(uint64_t{nGroups} * H * sizeof(uint16_t), metal::BufferStorage::Shared, "photon-l2out");
    auto *dstIn = static_cast<uint16_t *>(l2In.contents());
    for (uint32_t g = 0; g < nGroups; ++g) {
      std::memcpy(dstIn + uint64_t{g} * C2 * H, l1Ptr + uint64_t{l2Spans[g].startChunk} * H,
                  uint64_t{C2} * H * sizeof(uint16_t));
    }
    metal::CommandGraph graph;
    ops::PhotonHierarchy::addSummarize(graph, l2In, photon->l2, l2Out, {}, nGroups, C2, H, R, 0,
                                       /*writeKeys=*/false);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    l2Host.resize(uint64_t{nGroups} * H);
    std::memcpy(l2Host.data(), l2Out.contents(), l2Host.size() * sizeof(uint16_t));
  }

  // Assemble the compact physical prompt sequence in strict chronological order
  PhotonCompressedPrompt out;
  out.logicalTokenCount = total;
  out.recalledChunkIndices = std::move(recalledIndices);
  out.physicalTokens.reserve(std::min<uint64_t>(total, config.maxPhysicalTokens + C1));
  out.physicalTokens.insert(out.physicalTokens.end(), logicalTokens.begin(), logicalTokens.begin() + prefixLen);

  size_t l2Cursor = 0;
  uint32_t c = 0;
  while (c < middleChunks) {
    if (recalled[c]) {
      const auto spanBegin = logicalTokens.begin() + prefixLen + uint64_t{c} * C1;
      out.physicalTokens.insert(out.physicalTokens.end(), spanBegin, spanBegin + C1);
      ++c;
      continue;
    }
    if (useLevel2 && l2Cursor < l2Spans.size() && l2Spans[l2Cursor].startChunk == c) {
      out.latentPositions.push_back(static_cast<uint32_t>(out.physicalTokens.size()));
      out.physicalTokens.push_back(photon->pleEosToken);
      const uint16_t *vec = l2Host.data() + uint64_t{l2Cursor} * H;
      out.latentEmbeddingsBf16.insert(out.latentEmbeddingsBf16.end(), vec, vec + H);
      ++out.l2SuperLatentCount;
      ++l2Cursor;
      c += C2;
      continue;
    }
    out.latentPositions.push_back(static_cast<uint32_t>(out.physicalTokens.size()));
    out.physicalTokens.push_back(photon->pleEosToken);
    const uint16_t *vec = l1Ptr + uint64_t{c} * H;
    out.latentEmbeddingsBf16.insert(out.latentEmbeddingsBf16.end(), vec, vec + H);
    ++out.l1LatentCount;
    ++c;
  }

  out.physicalTokens.insert(out.physicalTokens.end(), logicalTokens.begin() + tailBegin, logicalTokens.end());
  if (out.physicalTokens.size() > config.maxPhysicalTokens) return std::nullopt;
  out.compressionMilliseconds = std::chrono::duration<double, std::milli>(AwakeClock::now() - started).count();
  return out;
}

PhotonChunkInjection
PhotonContextManager::injectPrefillChunk(metal::MetalBackend &backend, metal::CommandGraph &graph,
                                         const PhotonCompressedPrompt &compressed, std::span<const SequenceSpan> spans,
                                         const metal::MetalBuffer &dstHidden0, uint32_t totalChunkRows,
                                         uint32_t hiddenSize) {
  PhotonChunkInjection result;
  if (compressed.latentPositions.empty() || spans.empty() || !totalChunkRows) return result;

  std::vector<uint32_t> dstRowVec;
  std::vector<uint32_t> latentIdxVec;
  for (const SequenceSpan &sp : spans) {
    if (!sp.count) continue;
    const auto beginIt = std::ranges::lower_bound(compressed.latentPositions, static_cast<uint32_t>(sp.physicalBegin));
    const auto endIt =
        std::ranges::lower_bound(compressed.latentPositions, static_cast<uint32_t>(sp.physicalBegin + sp.count));
    for (auto it = beginIt; it != endIt; ++it) {
      const auto latIdx = static_cast<uint32_t>(it - compressed.latentPositions.begin());
      const uint32_t rowInChunk = sp.chunkRowBegin + (*it - static_cast<uint32_t>(sp.physicalBegin));
      if (rowInChunk < totalChunkRows) {
        dstRowVec.push_back(rowInChunk);
        latentIdxVec.push_back(latIdx);
      }
    }
  }
  if (dstRowVec.empty()) return result;

  const auto count = static_cast<uint32_t>(dstRowVec.size());
  const uint32_t maskWords = (totalChunkRows + 31U) / 32U;

  result.srcLatents = backend.allocateBuffer(uint64_t{count} * hiddenSize * sizeof(uint16_t),
                                             metal::BufferStorage::Shared, "photon-chunk-latents");
  result.dstRows =
      backend.allocateBuffer(uint64_t{count} * sizeof(uint32_t), metal::BufferStorage::Shared, "photon-chunk-rows");
  result.latentRowMask =
      backend.allocateBuffer(uint64_t{maskWords} * sizeof(uint32_t), metal::BufferStorage::Shared, "photon-chunk-mask");
  result.injectedCount = count;

  auto *srcPtr = static_cast<uint16_t *>(result.srcLatents.contents());
  for (uint32_t i = 0; i < count; ++i) {
    std::memcpy(srcPtr + uint64_t{i} * hiddenSize,
                compressed.latentEmbeddingsBf16.data() + uint64_t{latentIdxVec[i]} * hiddenSize,
                uint64_t{hiddenSize} * sizeof(uint16_t));
  }
  std::memcpy(result.dstRows.contents(), dstRowVec.data(), uint64_t{count} * sizeof(uint32_t));

  auto *maskPtr = static_cast<uint32_t *>(result.latentRowMask.contents());
  std::memset(maskPtr, 0, uint64_t{maskWords} * sizeof(uint32_t));
  for (const uint32_t r : dstRowVec) maskPtr[r >> 5U] |= (1U << (r & 31U));

  ops::PhotonHierarchy::addScatterLatentRows(graph, result.srcLatents, result.dstRows, dstHidden0, count, hiddenSize);
  return result;
}

} // namespace splash::model
