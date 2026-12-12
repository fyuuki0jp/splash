#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels for the
// Splash-native 2-level PHOTON hierarchical context compressor & semantic recall.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SPLASH_PHOTON_MAX_HIDDEN 2560u
#define SPLASH_PHOTON_MAX_RANK 512u
#define SPLASH_PHOTON_MAX_CHUNK_TOKENS 256u
#define SPLASH_PHOTON_MAX_RECALL_DIM 128u
#define SPLASH_PHOTON_MAX_TOPK 64u

struct PhotonSummarizeParams {
  uint32_t chunks;
  uint32_t chunk_tokens;
  uint32_t hidden;
  uint32_t rank;
  uint32_t recall_dim;
  uint32_t write_keys;
  float eps;
  uint32_t pad;
};

static_assert(sizeof(PhotonSummarizeParams) == 32,
              "PhotonSummarizeParams must be 32 bytes on host and Metal");

struct PhotonConditionParams {
  uint32_t rows;
  uint32_t prefix_latents;
  uint32_t hidden;
  uint32_t rank;
  float eps;
  uint32_t pad;
};

static_assert(sizeof(PhotonConditionParams) == 24,
              "PhotonConditionParams must be 24 bytes on host and Metal");

struct PhotonRecallScoreParams {
  uint32_t num_chunks;
  uint32_t recall_dim;
};

static_assert(sizeof(PhotonRecallScoreParams) == 8,
              "PhotonRecallScoreParams must be 8 bytes on host and Metal");

struct PhotonRecallSelectParams {
  uint32_t num_chunks;
  uint32_t top_k;
  uint32_t sort_chronological;
  uint32_t pad;
};

static_assert(sizeof(PhotonRecallSelectParams) == 16,
              "PhotonRecallSelectParams must be 16 bytes on host and Metal");

struct PhotonScatterRowsParams {
  uint32_t count;
  uint32_t hidden;
};

static_assert(sizeof(PhotonScatterRowsParams) == 8,
              "PhotonScatterRowsParams must be 8 bytes on host and Metal");
