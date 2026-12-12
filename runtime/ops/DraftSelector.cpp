#include "ops/DraftSelector.hpp"

#include "metal/abi/DraftChain.h"
#include "metal/abi/Sampling.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
// Each position's group scores its 16 x 16 edge table eight edges per
// simdgroup task; eight simdgroups balance the seven-group B1 dispatch
// against the 28 groups of B4 (wider groups speed up B1 and slow down B4).
constexpr uint32_t kEdgeThreads = 256;

} // namespace

DraftSelector::DraftSelector(uint32_t vocabulary, StopTokens stopTokens)
    : vocabulary_(vocabulary), stopTokens_(stopTokens) {
  if (!vocabulary)
    throw std::invalid_argument("invalid draft selector vocabulary");
}

DraftSelectorWorkspace DraftSelector::workspace(uint32_t positions) {
  if (!positions)
    throw std::invalid_argument("invalid draft selector workspace position count");
  const uint64_t candidates = uint64_t{positions} * SPLASH_DRAFT_CANDIDATES;
  // Room for the most shards' partial values, then each position's 16 x 16
  // edge table.
  return {candidates * kMostShards * sizeof(uint32_t),
          candidates * (kMostShards + SPLASH_DRAFT_CANDIDATES) * sizeof(float),
          candidates * sizeof(uint32_t), candidates * sizeof(float)};
}

uint32_t DraftSelector::shards(uint32_t lanes, uint32_t cores, uint32_t threadgroupsPerFourCores) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (!cores)
    throw std::invalid_argument("a draft selector's shards are of a GPU's cores");
  if (threadgroupsPerFourCores == kNever)
    return kMostShards;
  // The rows' share x = resident / rows; the power of two p nearest it in
  // ratio, p / sqrt(2) <= x < p sqrt(2), doubles while x^2 >= 2 p^2.
  const uint64_t resident = uint64_t{threadgroupsPerFourCores} * cores;
  const uint64_t rows = uint64_t{4} * kPositions * lanes;
  uint32_t shards = 2;
  while (shards < kMostShards && resident * resident >= 2 * uint64_t{shards} * shards * rows * rows)
    shards *= 2;
  return shards;
}

void DraftSelector::add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                        const DraftCodebooks &codebooks, DraftVocabulary vocabulary, uint32_t stride,
                        std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap) const {
  if (lanes.empty() || lanes.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (!(softcap >= 0.0F && std::isfinite(softcap)))
    throw std::invalid_argument("invalid draft selector softcap");
  if (vocabulary.leading > vocabulary.trailing || vocabulary.trailing > vocabulary_ || !vocabulary.columns(vocabulary_))
    throw std::invalid_argument("a draft's tokens lie in its vocabulary");
  const uint32_t count = static_cast<uint32_t>(lanes.size());
  const uint32_t columns = vocabulary.columns(vocabulary_);
  if (stride < columns)
    throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
  SelectorBatchParams params{};
  params.lanes = count;
  params.vocabulary = vocabulary_;
  params.columns = columns;
  params.stride = stride;
  params.leading = vocabulary.leading;
  params.trailing = vocabulary.trailing;
  params.shards = shards;
  DraftTreeParams tree{};
  tree.lanes = count;
  tree.softcap = softcap;
  std::ranges::copy(stopTokens_.ids, tree.stop_tokens);
  for (uint32_t lane = 0; lane < count; ++lane) {
    const DraftTreeLane &l = lanes[lane];
    // A tree's rows hold its anchor and every row's path below it, a verify
    // block's rows.
    if (l.depth >= SPLASH_TARGET_VERIFY_ROWS || l.chain > SPLASH_TREE_CHAIN_TOKENS ||
        l.children > SPLASH_TREE_CHILDREN)
      throw std::invalid_argument("invalid draft tree lane");
    if (!std::isfinite(l.calibration.slope) ||
        !std::ranges::all_of(l.calibration.intercepts, [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("invalid draft tree calibration");
    if (!(l.temperature >= 0.0F && std::isfinite(l.temperature)))
      throw std::invalid_argument("invalid draft tree temperature");
    params.anchor[lane] = tree.anchor[lane] = l.anchor;
    tree.depth[lane] = l.depth;
    tree.chain[lane] = l.chain;
    tree.children[lane] = l.children;
    tree.slope[lane] = l.calibration.slope;
    std::ranges::copy(l.calibration.intercepts, tree.intercept[lane]);
    tree.temperature[lane] = l.temperature;
    tree.noise[lane][0] = static_cast<uint32_t>(l.noise);
    tree.noise[lane][1] = static_cast<uint32_t>(l.noise >> 32);
  }
  // A lane's proposal positions take rows 1-7 of its eight query rows of the
  // logits and the selector hidden rows; its tree takes a verify block's rows.
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(count * kPositions);
  const uint64_t queryRows = uint64_t{count} * SPLASH_DRAFT_QUERY_ROWS;
  const uint64_t codebook = uint64_t{vocabulary_} * SPLASH_DRAFT_SELECTOR_RANK * 2;
  const uint64_t treeRows = uint64_t{count} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.logits, queryRows * stride * sizeof(float), "draft logits");
  requireBytes(buffers.partialIds, workspace.partialIdsBytes, "draft selector partial id");
  requireBytes(buffers.partialValues, workspace.partialValuesBytes, "draft selector partial value");
  requireBytes(buffers.candidates, workspace.candidatesBytes, "draft candidate");
  requireBytes(buffers.unary, workspace.unaryBytes, "draft candidate score");
  requireBytes(buffers.selectorHidden, queryRows * SPLASH_DRAFT_SELECTOR_RANK * 2, "draft selector hidden");
  requireBytes(codebooks.predecessor, codebook, "draft predecessor codebook");
  requireBytes(codebooks.successor, codebook, "draft successor codebook");
  requireBytes(buffers.chainTokens, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * sizeof(uint32_t),
               "draft tree chain token");
  requireBytes(buffers.chainRates,
               uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * sizeof(float),
               "draft tree chain rate");
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{count} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.treeDraws, treeRows * SPLASH_TREE_CHILDREN, "draft tree draw");
  requireBytes(buffers.treeNext, treeRows * SPLASH_DRAFT_CANDIDATES * sizeof(float), "draft tree next");
  requireBytes(buffers.treeCaps, treeRows * sizeof(float), "draft tree cap");
  graph.add("draft_select_top16_sharded",
            {buffers.logits, buffers.partialIds, buffers.partialValues},
            params, {uint64_t{count} * kPositions * shards, 1, 1});
  graph.add("draft_select_edges",
            {buffers.partialIds, buffers.partialValues, buffers.candidates,
             buffers.unary, buffers.selectorHidden, codebooks.predecessor,
             codebooks.successor},
            params, {uint64_t{count} * kPositions, 1, 1},
            {kEdgeThreads, 1, 1});
  // A group's threads take the lattice's rows, one a position and
  // predecessor, before its first thread grows the tree.
  graph.add("draft_select_tree",
            {buffers.candidates, buffers.unary, buffers.partialValues, buffers.chainTokens, buffers.chainRates,
             buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeDraws,
             buffers.treeNext, buffers.treeCaps},
            tree, {count, 1, 1}, {kPositions * SPLASH_DRAFT_CANDIDATES, 1, 1});
}

void DraftSelector::addTop16(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                             const metal::MetalBuffer &partialIds, const metal::MetalBuffer &partialValues,
                             DraftVocabulary vocabulary, uint32_t stride, uint32_t lanes, uint32_t shards) const {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft selector batch");
  if (shards < 2 || shards > kMostShards || (shards & (shards - 1)))
    throw std::invalid_argument("a draft selector's rows take a power of two of shards, 2 to its most");
  if (vocabulary.leading > vocabulary.trailing || vocabulary.trailing > vocabulary_ || !vocabulary.columns(vocabulary_))
    throw std::invalid_argument("a draft's tokens lie in its vocabulary");
  const uint32_t columns = vocabulary.columns(vocabulary_);
  if (stride < columns)
    throw std::invalid_argument("a draft's logits rows hold its tokens' columns");
  const DraftSelectorWorkspace workspace = DraftSelector::workspace(lanes * kPositions);
  const uint64_t queryRows = uint64_t{lanes} * SPLASH_DRAFT_QUERY_ROWS;
  requireBytes(logits, queryRows * stride * sizeof(float), "draft logits");
  requireBytes(partialIds, workspace.partialIdsBytes, "draft selector partial id");
  requireBytes(partialValues, workspace.partialValuesBytes, "draft selector partial value");
  SelectorBatchParams params{};
  params.lanes = lanes;
  params.vocabulary = vocabulary_;
  params.columns = columns;
  params.stride = stride;
  params.leading = vocabulary.leading;
  params.trailing = vocabulary.trailing;
  params.shards = shards;
  graph.add("draft_select_top16_sharded", {logits, partialIds, partialValues}, params,
            {uint64_t{lanes} * kPositions * shards, 1, 1});
}

void DraftSelector::addChainPrepare(metal::CommandGraph &graph, const DraftSelectorBuffers &selection,
                                    const metal::MetalBuffer &draftInputTokens, const metal::MetalBuffer &chainState,
                                    uint32_t lanes, uint32_t activeMask, float minLeafEstimate) const {
  DraftChainPrepareParams prep{};
  prep.lanes = lanes;
  prep.active_mask = activeMask;
  prep.min_leaf_estimate = minLeafEstimate;
  std::ranges::copy(stopTokens_.ids, prep.stop_tokens);
  graph.add("draft_chain_prepare_tokens",
            {selection.treeTokens, selection.trees, selection.treeScores, selection.treeSizes, draftInputTokens,
             chainState},
            prep, {lanes, 1, 1}, {32, 1, 1});
}

void DraftSelector::addChainBridge(metal::CommandGraph &graph, const metal::MetalBuffer &embedded,
                                   const metal::MetalBuffer &step1Hidden, const metal::MetalBuffer &step2Hidden0,
                                   const metal::MetalBuffer &bridgeOut, uint32_t lanes, uint32_t hidden,
                                   bool hasBridge) {
  const DraftChainBridgeParams bridgeParams{lanes, hidden, hasBridge ? 1U : 0U};
  const uint32_t bridgeGroups = (SPLASH_DRAFT_CHAIN_TOKENS * hidden + 255U) / 256U;
  graph.add("draft_chain_pack_bridge", {embedded, step1Hidden, step2Hidden0, bridgeOut}, bridgeParams,
            {bridgeGroups, lanes, 1}, {256, 1, 1});
}

void DraftSelector::addChainRestoreMaskTokens(metal::CommandGraph &graph, const metal::MetalBuffer &chainState,
                                              const metal::MetalBuffer &draftInputTokens, uint32_t lanes) {
  graph.add("draft_chain_restore_mask_tokens", {chainState, draftInputTokens}, lanes, {lanes, 1, 1}, {32, 1, 1});
}

void DraftSelector::addChainRingCopy(metal::CommandGraph &graph, const metal::MetalBuffer &keys,
                                     const metal::MetalBuffer &values, const metal::MetalBuffer &backupSlice,
                                     uint32_t kvHeads, uint32_t headDimension, uint32_t startPosition, bool backup) {
  const DraftChainRingCopyParams copyParams{kvHeads, startPosition, backup ? 1U : 0U};
  graph.add("draft_chain_ring_copy", {keys, values, backupSlice}, copyParams,
            {SPLASH_DRAFT_CHAIN_TOKENS, kvHeads, 1}, {headDimension, 1, 1});
}

void DraftSelector::addChainExtend(metal::CommandGraph &graph, const DraftSelectorBuffers &selection,
                                   const DraftCodebooks &codebooks, const metal::MetalBuffer &chainState,
                                   std::span<const DraftTreeLane> lanes, uint32_t shards, float softcap) const {
  const auto count = static_cast<uint32_t>(lanes.size());
  DraftChainExtendParams ext{};
  ext.lanes = count;
  ext.vocabulary = vocabulary_;
  ext.shards = shards;
  ext.softcap = softcap;
  std::ranges::copy(stopTokens_.ids, ext.stop_tokens);
  for (uint32_t lane = 0; lane < count; ++lane) {
    const DraftTreeLane &l = lanes[lane];
    ext.max_depth[lane] = l.depth;
    ext.chain_length[lane] = l.chain;
    ext.slope[lane] = l.calibration.slope;
    std::ranges::copy(l.calibration.intercepts, ext.intercept[lane]);
    ext.temperature[lane] = l.temperature;
    ext.noise[lane][0] = static_cast<uint32_t>(l.noise);
    ext.noise[lane][1] = static_cast<uint32_t>(l.noise >> 32);
  }
  graph.add("draft_chain_extend_tree",
            {selection.partialIds, selection.partialValues, selection.selectorHidden, codebooks.predecessor,
             codebooks.successor, chainState, selection.chainTokens, selection.treeTokens, selection.trees,
             selection.treeScores, selection.treeSizes, selection.treeDraws, selection.treeNext, selection.treeCaps},
            ext, {count, 1, 1}, {256, 1, 1});
}

void DraftSelector::addVerifyRows(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
                                  const StepRows &step, float floor) {
  requireStepRows(step);
  if (!(floor >= 0.0F && std::isfinite(floor)))
    throw std::invalid_argument("invalid verify rows floor");
  const VerifyRowsParams params{.lanes = step.lanes, .rows = step.rows, .lane_cap = step.laneCap, .floor = floor};
  // It reads each lane's tree and writes the step's rows.
  const uint64_t treeRows = uint64_t{step.lanes} * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.treeTokens, treeRows * sizeof(uint32_t), "draft tree token");
  requireBytes(buffers.trees, treeRows * sizeof(TreeRow), "draft tree row");
  requireBytes(buffers.treeScores, treeRows * 2 * sizeof(float), "draft tree score");
  requireBytes(buffers.treeSizes, uint64_t{step.lanes} * sizeof(uint32_t), "draft tree size");
  requireBytes(buffers.inputTokens, uint64_t{step.rows} * sizeof(uint32_t), "verify input token");
  requireBytes(buffers.treeRows, uint64_t{step.rows} * sizeof(TreeRow), "verify tree row");
  requireBytes(buffers.laneRows, uint64_t{step.lanes} * sizeof(LaneRows), "verify lane rows");
  requireBytes(buffers.verifySources, uint64_t{step.rows} * sizeof(uint32_t), "verify source");
  graph.add("draft_verify_rows",
            {buffers.treeTokens, buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.inputTokens,
             buffers.treeRows, buffers.laneRows, buffers.verifySources},
            params, {1, 1, 1}, {SPLASH_VERIFY_ROWS_THREADS, 1, 1});
}

} // namespace splash::ops
