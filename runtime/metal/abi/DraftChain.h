#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels for
// zero-sync 2-step chained DFlash2 speculative drafting.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Sampling.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SPLASH_DRAFT_CHAIN_TOKENS SPLASH_DRAFT_PROPOSAL_TOKENS

struct DraftChainPrepareParams {
  uint32_t lanes;
  uint32_t active_mask;
  float min_leaf_estimate;
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
};

static_assert(sizeof(DraftChainPrepareParams) == 12 + 4 * SPLASH_STOP_TOKENS,
              "DraftChainPrepareParams size matches on host and Metal");

struct DraftChainBridgeParams {
  uint32_t lanes;
  uint32_t hidden;
  uint32_t has_bridge;
};

static_assert(sizeof(DraftChainBridgeParams) == 12,
              "DraftChainBridgeParams size matches on host and Metal");

struct DraftChainRingCopyParams {
  uint32_t kv_heads;
  uint32_t start_position;
  uint32_t backup;
};

static_assert(sizeof(DraftChainRingCopyParams) == 12,
              "DraftChainRingCopyParams size matches on host and Metal");

struct DraftChainExtendParams {
  uint32_t lanes;
  uint32_t vocabulary;
  uint32_t shards;
  float softcap;
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
  uint32_t max_depth[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t chain_length[SPLASH_MAXIMUM_BATCH_WIDTH];
  float slope[SPLASH_MAXIMUM_BATCH_WIDTH];
  float intercept[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_DRAFT_PROPOSAL_TOKENS];
  float temperature[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t noise[SPLASH_MAXIMUM_BATCH_WIDTH][2];
};

static_assert(sizeof(DraftChainExtendParams) ==
                  16 + 4 * SPLASH_STOP_TOKENS +
                  (24 + 4 * SPLASH_DRAFT_PROPOSAL_TOKENS) * SPLASH_MAXIMUM_BATCH_WIDTH,
              "DraftChainExtendParams size matches on host and Metal");
