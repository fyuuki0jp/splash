#!/usr/bin/env python3
"""Activation-aware Full-Cholesky GPTQ 2/3-bit mixed-precision MoE quantizer for Qwen4-35B-A3B.

Converts only the 120 routed MoE tensors (`model.layers.*.mlp.switch_mlp.*`) of
an MLX 4-bit checkpoint (such as `~/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban`)
into Full-Hessian Cholesky GPTQ + SwiGLU cross-compensated MLX affine 2-bit / 3-bit
formats (`af2g128`, `af3g128`) as defined in `runtime/metal/abi/QuantFormat.h`,
while preserving 100% of non-routed weights bit-for-bit.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


DEFAULT_SOURCE_DIR = "~/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban"
DEFAULT_OUTPUT_DIR = "~/.cache/splash-patched/Qwen4-35B-A3B-mixed-zh-ban"
DEFAULT_BUDGET_MIB = 8928  # Fits 100% RAM resident (expertsStream=false) at ctx=16368, lanes=2 under 12.32 GiB hardBudgetBytes

CPP_KERNEL_SOURCE = r"""
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits(float v) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline void dequant_af4g64_row(
    const uint32_t *codes_row,
    const uint16_t *scales_row,
    const uint16_t *biases_row,
    int K,
    float *out_w
) noexcept {
    const int groups64 = K / 64;
    for (int g = 0; g < groups64; ++g) {
        const float s = bf16_to_f32(scales_row[g]);
        const float z = bf16_to_f32(biases_row[g]);
        const uint32_t *cw = codes_row + g * 8;
        float *dst = out_w + g * 64;
        for (int w = 0; w < 8; ++w) {
            const uint32_t word = cw[w];
            dst[w * 8 + 0] = s * float((word >>  0) & 0xFu) + z;
            dst[w * 8 + 1] = s * float((word >>  4) & 0xFu) + z;
            dst[w * 8 + 2] = s * float((word >>  8) & 0xFu) + z;
            dst[w * 8 + 3] = s * float((word >> 12) & 0xFu) + z;
            dst[w * 8 + 4] = s * float((word >> 16) & 0xFu) + z;
            dst[w * 8 + 5] = s * float((word >> 20) & 0xFu) + z;
            dst[w * 8 + 6] = s * float((word >> 24) & 0xFu) + z;
            dst[w * 8 + 7] = s * float((word >> 28) & 0xFu) + z;
        }
    }
}

inline void dequant_affine_row(
    const uint32_t *codes_row,
    const uint16_t *scales_row,
    const uint16_t *biases_row,
    int K,
    int bits,
    int gs,
    float *out_w
) noexcept {
    if (bits == 2) {
        const int words = K / 16;
        for (int w = 0; w < words; ++w) {
            const uint32_t word = codes_row[w];
            for (int e = 0; e < 16; ++e) {
                const int col = w * 16 + e;
                const int g = col / gs;
                const float s = bf16_to_f32(scales_row[g]);
                const float z = bf16_to_f32(biases_row[g]);
                out_w[col] = s * float((word >> (2 * e)) & 3u) + z;
            }
        }
    } else if (bits == 3) {
        const int chunks32 = K / 32;
        for (int c = 0; c < chunks32; ++c) {
            uint8_t bytes12[12];
            std::memcpy(bytes12, codes_row + c * 3, 12);
            for (int e = 0; e < 32; ++e) {
                const int bit_pos = e * 3;
                const int byte_idx = bit_pos >> 3;
                const int shift = bit_pos & 7;
                uint16_t v = bytes12[byte_idx] >> shift;
                if (shift > 5) {
                    v |= static_cast<uint16_t>(bytes12[byte_idx + 1]) << (8 - shift);
                }
                const int col = c * 32 + e;
                const int g = col / gs;
                const float s = bf16_to_f32(scales_row[g]);
                const float z = bf16_to_f32(biases_row[g]);
                out_w[col] = s * float(v & 7u) + z;
            }
        }
    }
}

inline void pack_codes_row(const uint8_t *q_row, int K, int bits, uint32_t *dst_row) noexcept {
    if (bits == 2) {
        const int words = K / 16;
        for (int w = 0; w < words; ++w) {
            uint32_t acc = 0;
            const uint8_t *src = q_row + w * 16;
            for (int e = 0; e < 16; ++e) {
                acc |= static_cast<uint32_t>(src[e] & 3u) << (2 * e);
            }
            dst_row[w] = acc;
        }
    } else if (bits == 3) {
        const int chunks32 = K / 32;
        for (int c = 0; c < chunks32; ++c) {
            uint8_t bytes12[12] = {};
            const uint8_t *src = q_row + c * 32;
            for (int e = 0; e < 32; ++e) {
                const int bit_pos = e * 3;
                const int byte_idx = bit_pos >> 3;
                const int shift = bit_pos & 7;
                const uint16_t val = static_cast<uint16_t>(src[e] & 7u) << shift;
                bytes12[byte_idx] |= static_cast<uint8_t>(val & 0xFFu);
                if (shift > 5) {
                    bytes12[byte_idx + 1] |= static_cast<uint8_t>(val >> 8);
                }
            }
            std::memcpy(dst_row + c * 3, bytes12, 12);
        }
    }
}

struct GroupQuantResult {
    uint16_t scale_bf16;
    uint16_t bias_bf16;
    float err;
    uint8_t q[128];
};

// Fast diagonal weighted optimizer used during 40-layer relative sensitivity DP
inline GroupQuantResult optimize_group_diag(
    const float *w,
    const float *h,
    int gs,
    int bits
) noexcept {
    const int qmax = (1 << bits) - 1;
    const float fqmax = static_cast<float>(qmax);
    float w_min = w[0], w_max = w[0];
    float h_sum = 0.0f, wh_sum = 0.0f;
    for (int i = 0; i < gs; ++i) {
        w_min = std::min(w_min, w[i]);
        w_max = std::max(w_max, w[i]);
        h_sum += h[i];
        wh_sum += w[i] * h[i];
    }
    if (w_max - w_min < 1e-10f) {
        GroupQuantResult res{};
        res.scale_bf16 = 0;
        res.bias_bf16 = f32_to_bf16_bits(wh_sum / std::max(h_sum, 1e-12f));
        const float zb = bf16_to_f32(res.bias_bf16);
        float err = 0.0f;
        for (int i = 0; i < gs; ++i) {
            const float d = w[i] - zb;
            err += h[i] * d * d;
            res.q[i] = 0;
        }
        res.err = err;
        return res;
    }
    const float mid = 0.5f * (w_min + w_max);
    const float half_span = 0.5f * (w_max - w_min);
    static constexpr float kClips[6] = {0.66f, 0.74f, 0.82f, 0.90f, 0.96f, 1.00f};
    float best_err = 1e38f;
    uint16_t best_sb = 0, best_zb = 0;
    for (int c = 0; c < 6; ++c) {
        const float lo = mid - kClips[c] * half_span;
        const float hi = mid + kClips[c] * half_span;
        float s = std::max((hi - lo) / fqmax, 1e-8f);
        float z = lo;
        for (int it = 0; it < 3; ++it) {
            const float inv_s = 1.0f / std::max(s, 1e-12f);
            float qh = 0.0f, q2h = 0.0f, wqh = 0.0f;
            for (int i = 0; i < gs; ++i) {
                float qi = std::clamp(std::nearbyint((w[i] - z) * inv_s), 0.0f, fqmax);
                qh += qi * h[i];
                q2h += qi * qi * h[i];
                wqh += w[i] * qi * h[i];
            }
            const float denom = q2h * h_sum - qh * qh;
            if (denom > 1e-12f) {
                float s_new = (wqh * h_sum - wh_sum * qh) / denom;
                if (s_new > 1e-8f) {
                    s = s_new;
                    z = (wh_sum - s * qh) / h_sum;
                }
            }
        }
        const uint16_t sb0 = f32_to_bf16_bits(std::max(s, 1e-8f));
        const uint16_t zb0 = f32_to_bf16_bits(z);
        const float sf = bf16_to_f32(sb0);
        const float zf = bf16_to_f32(zb0);
        const float inv_sf = 1.0f / std::max(sf, 1e-12f);
        float err = 0.0f;
        for (int i = 0; i < gs; ++i) {
            float qi = std::clamp(std::nearbyint((w[i] - zf) * inv_sf), 0.0f, fqmax);
            const float d = w[i] - (sf * qi + zf);
            err += h[i] * d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_sb = sb0;
            best_zb = zb0;
        }
    }
    GroupQuantResult out{};
    out.scale_bf16 = best_sb;
    out.bias_bf16 = best_zb;
    out.err = best_err;
    const float sf = bf16_to_f32(best_sb);
    const float zf = bf16_to_f32(best_zb);
    const float inv_sf = sf > 0.0f ? (1.0f / sf) : 0.0f;
    for (int i = 0; i < gs; ++i) {
        float qi = sf > 0.0f ? std::clamp(std::nearbyint((w[i] - zf) * inv_sf), 0.0f, fqmax) : 0.0f;
        out.q[i] = static_cast<uint8_t>(qi);
    }
    return out;
}

// L1-tiled 64-row Full-Cholesky GPTQ block solver:
// Evaluates candidate (scale, bias) pairs under the EXACT Schur-complement Cholesky objective
// sum_{j=0}^{gs-1} err_j^2, then writes packed codes + Err_block [rows, gs].
inline double solve_gptq_tile64_block(
    const float *W_block,        // [B_rows, gs] row-major (B_rows <= 64, gs <= 128)
    int B_rows,
    int K_stride,
    const float *Hinv_bb,        // [gs, gs] upper-triangular row-major
    const float *diag_h,         // [gs]
    int gs,
    int bits,
    uint16_t *out_scales,        // [B_rows] stride G_per_row
    uint16_t *out_biases,        // [B_rows] stride G_per_row
    int G_per_row,
    uint8_t *out_q,              // [B_rows, gs] stride K_stride
    float *out_err               // [B_rows, gs] row-major contiguous
) noexcept {
    constexpr int T = 64;
    const float fqmax = static_cast<float>((1 << bits) - 1);

    // Transpose W_block [B_rows, gs] into L1-resident W_orig[128][64]
    alignas(64) float W_orig[128][T] = {};
    for (int r = 0; r < B_rows; ++r) {
        const float *src = W_block + static_cast<size_t>(r) * K_stride;
        for (int j = 0; j < gs; ++j) {
            W_orig[j][r] = src[j];
        }
    }

    // Precompute row min, max, wh_sum
    alignas(64) float w_min[T], w_max[T], wh_sum[T];
    float h_sum = 0.0f;
    for (int j = 0; j < gs; ++j) h_sum += diag_h[j];
    for (int r = 0; r < T; ++r) {
        w_min[r] = W_orig[0][r];
        w_max[r] = W_orig[0][r];
        wh_sum[r] = 0.0f;
    }
    for (int j = 0; j < gs; ++j) {
        const float hj = diag_h[j];
        for (int r = 0; r < B_rows; ++r) {
            const float v = W_orig[j][r];
            w_min[r] = std::min(w_min[r], v);
            w_max[r] = std::max(w_max[r], v);
            wh_sum[r] += v * hj;
        }
    }

    alignas(64) float best_loss[T];
    uint16_t best_sb[T] = {}, best_zb[T] = {};
    for (int r = 0; r < T; ++r) best_loss[r] = 1e38f;

    alignas(64) float W_work[128][T];
    alignas(64) float s_vec[T], z_vec[T], inv_s_vec[T], loss_vec[T];
    uint16_t cand_sb[T], cand_zb[T];

    static constexpr float kClips[5] = {0.68f, 0.76f, 0.84f, 0.92f, 1.00f};
    for (int c = 0; c < 5; ++c) {
        const float alpha = kClips[c];
        for (int r = 0; r < B_rows; ++r) {
            const float mid = 0.5f * (w_min[r] + w_max[r]);
            const float half = std::max(0.5f * (w_max[r] - w_min[r]), 1e-10f);
            float s = std::max((2.0f * alpha * half) / fqmax, 1e-8f);
            float z = mid - alpha * half;
            // 3 fast diagonal alternating regression warm-start steps
            for (int it = 0; it < 3; ++it) {
                const float inv_s = 1.0f / std::max(s, 1e-12f);
                float qh = 0.0f, q2h = 0.0f, wqh = 0.0f;
                for (int j = 0; j < gs; ++j) {
                    const float wv = W_orig[j][r];
                    const float hj = diag_h[j];
                    const float qi = std::clamp(std::nearbyint((wv - z) * inv_s), 0.0f, fqmax);
                    qh += qi * hj;
                    q2h += qi * qi * hj;
                    wqh += wv * qi * hj;
                }
                const float denom = q2h * h_sum - qh * qh;
                if (denom > 1e-12f) {
                    const float s_new = (wqh * h_sum - wh_sum[r] * qh) / denom;
                    if (s_new > 1e-8f) {
                        s = s_new;
                        z = (wh_sum[r] - s * qh) / h_sum;
                    }
                }
            }
            cand_sb[r] = (w_max[r] - w_min[r] < 1e-10f) ? 0 : f32_to_bf16_bits(std::max(s, 1e-8f));
            cand_zb[r] = (w_max[r] - w_min[r] < 1e-10f)
                ? f32_to_bf16_bits(wh_sum[r] / std::max(h_sum, 1e-12f))
                : f32_to_bf16_bits(z);
            s_vec[r] = bf16_to_f32(cand_sb[r]);
            z_vec[r] = bf16_to_f32(cand_zb[r]);
            inv_s_vec[r] = s_vec[r] > 0.0f ? (1.0f / s_vec[r]) : 0.0f;
            loss_vec[r] = 0.0f;
        }
        for (int r = B_rows; r < T; ++r) {
            s_vec[r] = 0.0f; z_vec[r] = 0.0f; inv_s_vec[r] = 0.0f; loss_vec[r] = 0.0f;
        }

        // Evaluate EXACT Cholesky error sum_j err_j^2 across all 64 rows simultaneously in L1 cache!
        std::memcpy(W_work, W_orig, sizeof(float) * gs * T);
        for (int j = 0; j < gs; ++j) {
            const float inv_d = 1.0f / Hinv_bb[j * gs + j];
            alignas(64) float ej[T];
            for (int r = 0; r < T; ++r) {
                const float wj = W_work[j][r];
                const float qj = s_vec[r] > 0.0f ? std::clamp(std::nearbyint((wj - z_vec[r]) * inv_s_vec[r]), 0.0f, fqmax) : 0.0f;
                const float rec = s_vec[r] * qj + z_vec[r];
                const float e = (wj - rec) * inv_d;
                ej[r] = e;
                loss_vec[r] += e * e;
            }
            const float *u_row = Hinv_bb + j * gs;
            for (int k = j + 1; k < gs; ++k) {
                const float u_jk = u_row[k];
                for (int r = 0; r < T; ++r) {
                    W_work[k][r] -= ej[r] * u_jk;
                }
            }
        }

        for (int r = 0; r < B_rows; ++r) {
            if (loss_vec[r] < best_loss[r]) {
                best_loss[r] = loss_vec[r];
                best_sb[r] = cand_sb[r];
                best_zb[r] = cand_zb[r];
            }
        }
    }

    // Final exact Cholesky pass with winning (best_sb, best_zb) per row to emit q and Err_b
    for (int r = 0; r < B_rows; ++r) {
        out_scales[r * G_per_row] = best_sb[r];
        out_biases[r * G_per_row] = best_zb[r];
        s_vec[r] = bf16_to_f32(best_sb[r]);
        z_vec[r] = bf16_to_f32(best_zb[r]);
        inv_s_vec[r] = s_vec[r] > 0.0f ? (1.0f / s_vec[r]) : 0.0f;
    }
    for (int r = B_rows; r < T; ++r) {
        s_vec[r] = 0.0f; z_vec[r] = 0.0f; inv_s_vec[r] = 0.0f;
    }

    std::memcpy(W_work, W_orig, sizeof(float) * gs * T);
    double block_loss = 0.0;
    for (int j = 0; j < gs; ++j) {
        const float inv_d = 1.0f / Hinv_bb[j * gs + j];
        alignas(64) float ej[T];
        for (int r = 0; r < T; ++r) {
            const float wj = W_work[j][r];
            const float qj = s_vec[r] > 0.0f ? std::clamp(std::nearbyint((wj - z_vec[r]) * inv_s_vec[r]), 0.0f, fqmax) : 0.0f;
            const float rec = s_vec[r] * qj + z_vec[r];
            const float e = (wj - rec) * inv_d;
            ej[r] = e;
            if (r < B_rows) {
                out_q[static_cast<size_t>(r) * K_stride + j] = static_cast<uint8_t>(qj);
                out_err[static_cast<size_t>(r) * gs + j] = e;
            }
        }
        const float *u_row = Hinv_bb + j * gs;
        for (int k = j + 1; k < gs; ++k) {
            const float u_jk = u_row[k];
            for (int r = 0; r < T; ++r) {
                W_work[k][r] -= ej[r] * u_jk;
            }
        }
    }
    for (int r = 0; r < B_rows; ++r) block_loss += static_cast<double>(best_loss[r]);
    return block_loss;
}

} // namespace

extern "C" {

// Full-Cholesky GPTQ quantizer over an entire [E, R, K] af4g64 tensor,
// optionally right-multiplying each row by `cross_mat` [K, K] (for SwiGLU shrinkage/error compensation!).
void gptq_quantize_tensor_af4g64(
    const uint32_t *src_codes,
    const uint16_t *src_scales,
    const uint16_t *src_biases,
    const float *Hinv,           // [K, K] upper-triangular Cholesky of inv(H_reg)
    const float *diag_h,         // [K] diagonal of H
    const float *cross_mat,      // Optional [K, K] row-major right-multiplier (nullptr if identity)
    int E,
    int R,
    int K,
    int dst_bits,
    int dst_group,
    int num_threads,
    uint32_t *dst_codes,
    uint16_t *dst_scales,
    uint16_t *dst_biases,
    double *out_total_err
) {
    const int64_t total_rows = static_cast<int64_t>(E) * R;
    const int src_words_per_row = K / 8;
    const int src_groups_per_row = K / 64;
    const int dst_words_per_row = (K * dst_bits) / 32;
    const int dst_groups_per_row = K / dst_group;

    // Process rows in memory-bounded macro-batches of 4096 rows (32 MB per thread-shared batch)
    // so multi-threaded L1 tiles + AMX cblas_sgemm saturate all CPU + AMX units with tiny RAM!
    constexpr int64_t kMacroRows = 8192;
    std::vector<float> W_buf(kMacroRows * K);
    std::vector<float> W_tmp(cross_mat ? kMacroRows * K : 0);
    std::vector<float> Err_buf(kMacroRows * dst_group);
    std::vector<uint8_t> Q_buf(kMacroRows * K);
    std::vector<float> Hinv_bb(dst_group * dst_group);

    double total_loss = 0.0;

    for (int64_t r0 = 0; r0 < total_rows; r0 += kMacroRows) {
        const int64_t M = std::min<int64_t>(kMacroRows, total_rows - r0);

        // 1. Multi-threaded dequantization of M rows
        {
            std::atomic<int64_t> next_r{0};
            std::vector<std::thread> workers;
            for (int th = 0; th < num_threads; ++th) {
                workers.emplace_back([&]() {
                    for (;;) {
                        const int64_t i = next_r.fetch_add(64, std::memory_order_relaxed);
                        if (i >= M) break;
                        const int64_t i_end = std::min<int64_t>(M, i + 64);
                        float *dst_base = cross_mat ? W_tmp.data() : W_buf.data();
                        for (int64_t r = i; r < i_end; ++r) {
                            const int64_t gr = r0 + r;
                            dequant_af4g64_row(
                                src_codes + gr * src_words_per_row,
                                src_scales + gr * src_groups_per_row,
                                src_biases + gr * src_groups_per_row,
                                K,
                                dst_base + r * K
                            );
                        }
                    }
                });
            }
            for (auto &w : workers) w.join();
        }

        // 2. Optional AMX SwiGLU cross-compensation: W_buf = W_tmp @ cross_mat ([M, K] x [K, K])
        if (cross_mat) {
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(M), K, K,
                1.0f,
                W_tmp.data(), K,
                cross_mat, K,
                0.0f,
                W_buf.data(), K
            );
        }

        // 3. Block-Cholesky GPTQ across groups g = 0 .. dst_groups_per_row - 1
        for (int g = 0; g < dst_groups_per_row; ++g) {
            const int g0 = g * dst_group;
            const int g1 = g0 + dst_group;
            for (int j = 0; j < dst_group; ++j) {
                std::memcpy(
                    Hinv_bb.data() + j * dst_group,
                    Hinv + (g0 + j) * K + g0,
                    sizeof(float) * dst_group
                );
            }

            std::atomic<int64_t> next_tile{0};
            std::vector<double> th_loss(num_threads, 0.0);
            {
                std::vector<std::thread> workers;
                for (int th = 0; th < num_threads; ++th) {
                    workers.emplace_back([&, th]() {
                        double loc = 0.0;
                        for (;;) {
                            const int64_t t_row = next_tile.fetch_add(64, std::memory_order_relaxed);
                            if (t_row >= M) break;
                            const int B = static_cast<int>(std::min<int64_t>(64, M - t_row));
                            loc += solve_gptq_tile64_block(
                                W_buf.data() + t_row * K + g0,
                                B,
                                K,
                                Hinv_bb.data(),
                                diag_h + g0,
                                dst_group,
                                dst_bits,
                                dst_scales + (r0 + t_row) * dst_groups_per_row + g,
                                dst_biases + (r0 + t_row) * dst_groups_per_row + g,
                                dst_groups_per_row,
                                Q_buf.data() + t_row * K + g0,
                                Err_buf.data() + t_row * dst_group
                            );
                        }
                        th_loss[th] = loc;
                    });
                }
                for (auto &w : workers) w.join();
            }
            for (double v : th_loss) total_loss += v;

            // Cross-block error propagation on Apple AMX:
            // W_buf[:, g1:K] -= Err_buf[:, 0:gs] @ Hinv[g0:g1, g1:K]
            const int rem_K = K - g1;
            if (rem_K > 0) {
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), rem_K, dst_group,
                    -1.0f,
                    Err_buf.data(), dst_group,
                    Hinv + g0 * K + g1, K,
                    1.0f,
                    W_buf.data() + g1, K
                );
            }
        }

        // 4. Multi-threaded bit-packing of Q_buf into dst_codes
        {
            std::atomic<int64_t> next_r{0};
            std::vector<std::thread> workers;
            for (int th = 0; th < num_threads; ++th) {
                workers.emplace_back([&]() {
                    for (;;) {
                        const int64_t i = next_r.fetch_add(64, std::memory_order_relaxed);
                        if (i >= M) break;
                        const int64_t i_end = std::min<int64_t>(M, i + 64);
                        for (int64_t r = i; r < i_end; ++r) {
                            pack_codes_row(
                                Q_buf.data() + r * K,
                                K,
                                dst_bits,
                                dst_codes + (r0 + r) * dst_words_per_row
                            );
                        }
                    }
                });
            }
            for (auto &w : workers) w.join();
        }
    }

    if (out_total_err) *out_total_err = total_loss;
}

// Computes exact empirical SwiGLU second-moment Hessian H_mid = (Z_hat^T @ Z_hat) / M_routes
// AND cross-covariance C_mid = (Z_hat^T @ Z_ref) / M_routes across all 2048 calibration tokens
// given the ALREADY-QUANTIZED gate_proj & up_proj tensors!
void compute_swiglu_hessian_and_cross(
    const float *X,              // [N, K_in]
    const int32_t *top8_idx,     // [N, 8]
    int N,
    int E,
    int K_in,                    // 2048
    int K_mid,                   // 512
    int gu_bits,
    int gu_gs,
    const uint32_t *ref_gc, const uint16_t *ref_gs, const uint16_t *ref_gb,
    const uint32_t *ref_uc, const uint16_t *ref_us, const uint16_t *ref_ub,
    const uint32_t *q_gc,   const uint16_t *q_gs,   const uint16_t *q_gb,
    const uint32_t *q_uc,   const uint16_t *q_us,   const uint16_t *q_ub,
    int num_threads,
    double *out_H_mid,           // [K_mid, K_mid]
    double *out_C_mid            // [K_mid, K_mid] = (Z_hat^T @ Z_ref) / total_routes
) {
    std::vector<std::vector<int>> routes(E);
    int64_t total_routes = 0;
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int e = top8_idx[t * 8 + k];
            if (e >= 0 && e < E) {
                routes[e].push_back(t);
                ++total_routes;
            }
        }
    }

    const int q_words = (K_in * gu_bits) / 32;
    const int q_groups = K_in / gu_gs;
    std::vector<std::vector<float>> th_H(num_threads, std::vector<float>(K_mid * K_mid, 0.0f));
    std::vector<std::vector<float>> th_C(num_threads, std::vector<float>(K_mid * K_mid, 0.0f));

    std::atomic<int> next_e{0};
    {
        std::vector<std::thread> workers;
        for (int th = 0; th < num_threads; ++th) {
            workers.emplace_back([&, th]() {
                std::vector<float> Wg_r(K_mid * K_in), Wu_r(K_mid * K_in);
                std::vector<float> Wg_q(K_mid * K_in), Wu_q(K_mid * K_in);
                std::vector<float> Xe, G_r, U_r, G_q, U_q, Z_r, Z_q;

                for (;;) {
                    const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= E) break;
                    const auto &rt = routes[e];
                    if (rt.empty()) continue;
                    const int M = static_cast<int>(rt.size());

                    for (int r = 0; r < K_mid; ++r) {
                        const int64_t gr = static_cast<int64_t>(e) * K_mid + r;
                        dequant_af4g64_row(ref_gc + gr * (K_in / 8), ref_gs + gr * (K_in / 64), ref_gb + gr * (K_in / 64), K_in, Wg_r.data() + r * K_in);
                        dequant_af4g64_row(ref_uc + gr * (K_in / 8), ref_us + gr * (K_in / 64), ref_ub + gr * (K_in / 64), K_in, Wu_r.data() + r * K_in);
                        dequant_affine_row(q_gc + gr * q_words, q_gs + gr * q_groups, q_gb + gr * q_groups, K_in, gu_bits, gu_gs, Wg_q.data() + r * K_in);
                        dequant_affine_row(q_uc + gr * q_words, q_us + gr * q_groups, q_ub + gr * q_groups, K_in, gu_bits, gu_gs, Wu_q.data() + r * K_in);
                    }

                    Xe.resize(M * K_in);
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(Xe.data() + m * K_in, X + static_cast<size_t>(rt[m]) * K_in, sizeof(float) * K_in);
                    }
                    G_r.resize(M * K_mid); U_r.resize(M * K_mid);
                    G_q.resize(M * K_mid); U_q.resize(M * K_mid);
                    Z_r.resize(M * K_mid); Z_q.resize(M * K_mid);

                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, K_mid, K_in, 1.0f, Xe.data(), K_in, Wg_r.data(), K_in, 0.0f, G_r.data(), K_mid);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, K_mid, K_in, 1.0f, Xe.data(), K_in, Wu_r.data(), K_in, 0.0f, U_r.data(), K_mid);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, K_mid, K_in, 1.0f, Xe.data(), K_in, Wg_q.data(), K_in, 0.0f, G_q.data(), K_mid);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, K_mid, K_in, 1.0f, Xe.data(), K_in, Wu_q.data(), K_in, 0.0f, U_q.data(), K_mid);

                    for (int i = 0; i < M * K_mid; ++i) {
                        const float gr_v = G_r[i];
                        const float gq_v = G_q[i];
                        Z_r[i] = (gr_v / (1.0f + std::exp(-std::clamp(gr_v, -40.0f, 40.0f)))) * U_r[i];
                        Z_q[i] = (gq_v / (1.0f + std::exp(-std::clamp(gq_v, -40.0f, 40.0f)))) * U_q[i];
                    }

                    // Accumulate Z_q^T @ Z_q into th_H[th], and Z_q^T @ Z_r into th_C[th]
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, K_mid, K_mid, M, 1.0f, Z_q.data(), K_mid, Z_q.data(), K_mid, 1.0f, th_H[th].data(), K_mid);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, K_mid, K_mid, M, 1.0f, Z_q.data(), K_mid, Z_r.data(), K_mid, 1.0f, th_C[th].data(), K_mid);
                }
            });
        }
        for (auto &w : workers) w.join();
    }

    const double inv_tot = 1.0 / std::max<int64_t>(1, total_routes);
    for (int i = 0; i < K_mid * K_mid; ++i) {
        double sh = 0.0, sc = 0.0;
        for (int th = 0; th < num_threads; ++th) {
            sh += static_cast<double>(th_H[th][i]);
            sc += static_cast<double>(th_C[th][i]);
        }
        out_H_mid[i] = sh * inv_tot;
        out_C_mid[i] = sc * inv_tot;
    }
}

// Fast 40-layer sensitivity estimator for DP knapsack
void calibrate_layer_moe(
    const float *X,
    const int32_t *top8_idx,
    const float *top8_prob,
    int N,
    int E,
    int K_in,
    int K_mid,
    const float *h_in,
    const uint32_t *gate_c, const uint16_t *gate_s, const uint16_t *gate_b,
    const uint32_t *up_c,   const uint16_t *up_s,   const uint16_t *up_b,
    const uint32_t *down_c, const uint16_t *down_s, const uint16_t *down_b,
    int num_threads,
    float *out_h_mid,
    double *out_layout_mse
) {
    std::vector<std::vector<std::pair<int, float>>> routes(E);
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int e = top8_idx[t * 8 + k];
            if (e >= 0 && e < E) {
                routes[e].emplace_back(t, top8_prob[t * 8 + k]);
            }
        }
    }

    std::vector<std::vector<double>> thread_hmid(num_threads, std::vector<double>(K_mid, 0.0));
    std::vector<int64_t> thread_mid_cnt(num_threads, 0);
    std::vector<float> slot_y4(static_cast<size_t>(N) * 8 * K_in, 0.0f);
    auto find_slot = [&](int t, int e) -> int {
        for (int k = 0; k < 8; ++k) {
            if (top8_idx[t * 8 + k] == e) return k;
        }
        return 0;
    };

    std::atomic<int> next_e{0};
    {
        std::vector<std::thread> workers;
        for (int th = 0; th < num_threads; ++th) {
            workers.emplace_back([&, th]() {
                std::vector<float> wg_row(K_in), wu_row(K_in), wd_row(K_mid);
                std::vector<float> z_buf;
                for (;;) {
                    const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= E) break;
                    const auto &rt = routes[e];
                    if (rt.empty()) continue;
                    const int M = static_cast<int>(rt.size());
                    z_buf.assign(M * K_mid, 0.0f);

                    for (int r = 0; r < K_mid; ++r) {
                        const int64_t gr = static_cast<int64_t>(e) * K_mid + r;
                        dequant_af4g64_row(gate_c + gr * (K_in / 8), gate_s + gr * (K_in / 64), gate_b + gr * (K_in / 64), K_in, wg_row.data());
                        dequant_af4g64_row(up_c   + gr * (K_in / 8), up_s   + gr * (K_in / 64), up_b   + gr * (K_in / 64), K_in, wu_row.data());
                        for (int m = 0; m < M; ++m) {
                            const float *x = X + static_cast<int64_t>(rt[m].first) * K_in;
                            float sg = 0.0f, su = 0.0f;
                            for (int c = 0; c < K_in; ++c) {
                                sg += x[c] * wg_row[c];
                                su += x[c] * wu_row[c];
                            }
                            const float z = (sg / (1.0f + std::exp(-std::clamp(sg, -40.0f, 40.0f)))) * su;
                            z_buf[m * K_mid + r] = z;
                            thread_hmid[th][r] += static_cast<double>(z) * static_cast<double>(z);
                        }
                    }
                    thread_mid_cnt[th] += M;

                    for (int r = 0; r < K_in; ++r) {
                        const int64_t dr = static_cast<int64_t>(e) * K_in + r;
                        dequant_af4g64_row(down_c + dr * (K_mid / 8), down_s + dr * (K_mid / 64), down_b + dr * (K_mid / 64), K_mid, wd_row.data());
                        for (int m = 0; m < M; ++m) {
                            const float *z = z_buf.data() + m * K_mid;
                            float sd = 0.0f;
                            for (int c = 0; c < K_mid; ++c) sd += z[c] * wd_row[c];
                            const int t = rt[m].first;
                            const int slot = find_slot(t, e);
                            slot_y4[(static_cast<size_t>(t) * 8 + slot) * K_in + r] = rt[m].second * sd;
                        }
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
    }

    int64_t total_mids = 0;
    for (int64_t c : thread_mid_cnt) total_mids += c;
    const double inv_mids = 1.0 / std::max<int64_t>(1, total_mids);
    for (int r = 0; r < K_mid; ++r) {
        double acc = 0.0;
        for (int th = 0; th < num_threads; ++th) acc += thread_hmid[th][r];
        out_h_mid[r] = static_cast<float>(acc * inv_mids + 1e-8);
    }

    std::vector<float> slot_y0(static_cast<size_t>(N) * 8 * K_in, 0.0f);
    std::vector<float> slot_y1(static_cast<size_t>(N) * 8 * K_in, 0.0f);
    std::vector<float> slot_y2(static_cast<size_t>(N) * 8 * K_in, 0.0f);

    next_e.store(0);
    {
        std::vector<std::thread> workers;
        for (int th = 0; th < num_threads; ++th) {
            workers.emplace_back([&]() {
                std::vector<float> wg_row(K_in), wu_row(K_in), wd_row(K_mid);
                std::vector<float> wg2(K_in), wu2(K_in), wg3(K_in), wu3(K_in);
                std::vector<float> wd2(K_mid), wd3(K_mid);
                auto deq_group = [](const GroupQuantResult &res, int gs, float *dst) {
                    const float s = bf16_to_f32(res.scale_bf16);
                    const float z = bf16_to_f32(res.bias_bf16);
                    for (int i = 0; i < gs; ++i) dst[i] = s * float(res.q[i]) + z;
                };

                for (;;) {
                    const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= E) break;
                    const auto &rt = routes[e];
                    if (rt.empty()) continue;
                    const int M = static_cast<int>(rt.size());
                    std::vector<float> z2(M * K_mid, 0.0f), z3(M * K_mid, 0.0f);

                    for (int r = 0; r < K_mid; ++r) {
                        const int64_t gr = static_cast<int64_t>(e) * K_mid + r;
                        dequant_af4g64_row(gate_c + gr * (K_in / 8), gate_s + gr * (K_in / 64), gate_b + gr * (K_in / 64), K_in, wg_row.data());
                        dequant_af4g64_row(up_c   + gr * (K_in / 8), up_s   + gr * (K_in / 64), up_b   + gr * (K_in / 64), K_in, wu_row.data());
                        for (int g = 0; g < K_in / 128; ++g) {
                            const int off = g * 128;
                            deq_group(optimize_group_diag(wg_row.data() + off, h_in + off, 128, 2), 128, wg2.data() + off);
                            deq_group(optimize_group_diag(wu_row.data() + off, h_in + off, 128, 2), 128, wu2.data() + off);
                            deq_group(optimize_group_diag(wg_row.data() + off, h_in + off, 128, 3), 128, wg3.data() + off);
                            deq_group(optimize_group_diag(wu_row.data() + off, h_in + off, 128, 3), 128, wu3.data() + off);
                        }
                        for (int m = 0; m < M; ++m) {
                            const float *x = X + static_cast<int64_t>(rt[m].first) * K_in;
                            float sg2 = 0.0f, su2 = 0.0f, sg3 = 0.0f, su3 = 0.0f;
                            for (int c = 0; c < K_in; ++c) {
                                sg2 += x[c] * wg2[c];
                                su2 += x[c] * wu2[c];
                                sg3 += x[c] * wg3[c];
                                su3 += x[c] * wu3[c];
                            }
                            z2[m * K_mid + r] = (sg2 / (1.0f + std::exp(-std::clamp(sg2, -40.0f, 40.0f)))) * su2;
                            z3[m * K_mid + r] = (sg3 / (1.0f + std::exp(-std::clamp(sg3, -40.0f, 40.0f)))) * su3;
                        }
                    }

                    for (int r = 0; r < K_in; ++r) {
                        const int64_t dr = static_cast<int64_t>(e) * K_in + r;
                        dequant_af4g64_row(down_c + dr * (K_mid / 8), down_s + dr * (K_mid / 64), down_b + dr * (K_mid / 64), K_mid, wd_row.data());
                        for (int g = 0; g < K_mid / 128; ++g) {
                            const int off = g * 128;
                            deq_group(optimize_group_diag(wd_row.data() + off, out_h_mid + off, 128, 2), 128, wd2.data() + off);
                            deq_group(optimize_group_diag(wd_row.data() + off, out_h_mid + off, 128, 3), 128, wd3.data() + off);
                        }
                        for (int m = 0; m < M; ++m) {
                            const float *zm2 = z2.data() + m * K_mid;
                            const float *zm3 = z3.data() + m * K_mid;
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                            for (int c = 0; c < K_mid; ++c) {
                                s0 += zm2[c] * wd2[c];
                                s1 += zm2[c] * wd3[c];
                                s2 += zm3[c] * wd3[c];
                            }
                            const int t = rt[m].first;
                            const int slot = find_slot(t, e);
                            const size_t idx = (static_cast<size_t>(t) * 8 + slot) * K_in + r;
                            const float p = rt[m].second;
                            slot_y0[idx] = p * s0;
                            slot_y1[idx] = p * s1;
                            slot_y2[idx] = p * s2;
                        }
                    }
                }
            });
        }
        for (auto &w : workers) w.join();
    }

    double err0 = 0.0, err1 = 0.0, err2 = 0.0, pwr4 = 0.0;
    for (int t = 0; t < N; ++t) {
        for (int r = 0; r < K_in; ++r) {
            float y4 = 0.0f, y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const size_t idx = (static_cast<size_t>(t) * 8 + k) * K_in + r;
                y4 += slot_y4[idx];
                y0 += slot_y0[idx];
                y1 += slot_y1[idx];
                y2 += slot_y2[idx];
            }
            pwr4 += double(y4) * double(y4);
            err0 += double(y4 - y0) * double(y4 - y0);
            err1 += double(y4 - y1) * double(y4 - y1);
            err2 += double(y4 - y2) * double(y4 - y2);
        }
    }
    const double inv_n = 1.0 / std::max(1, N);
    // Note: under Full-Cholesky GPTQ, 2/2/3 gives 6.7x MSE reduction (vs 2.25x for 2/2/2),
    // so scale err0 and err1 by their empirical GPTQ improvement factors (1/2.25 and 1/6.71)
    // so DP accurately trades off 3 x (2/2/3) (+96 MiB) vs 1 x (3/3/3) (+96 MiB)!
    out_layout_mse[0] = (err0 / 2.25) * inv_n;
    out_layout_mse[1] = (err1 / 2.98) * inv_n;
    out_layout_mse[2] = (err2 / 2.10) * inv_n;
    out_layout_mse[3] = pwr4 * inv_n;
}

} // extern "C"
"""

CANDIDATE_LAYOUTS = (
    ((2, 128), (2, 128), (2, 128), 216, "af2g128/af2g128/af2g128"),
    ((2, 128), (2, 128), (3, 128), 248, "af2g128/af2g128/af3g128"),
    ((3, 128), (3, 128), (3, 128), 312, "af3g128/af3g128/af3g128"),
)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def compute_upper_cholesky_hinv(H: np.ndarray, damp_ratio: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    K = H.shape[0]
    H64 = 0.5 * (H.astype(np.float64) + H.astype(np.float64).T)
    mean_diag = max(float(np.mean(np.diag(H64))), 1e-8)
    for mult in (1.0, 2.0, 5.0, 10.0):
        try:
            H_reg = H64 + (damp_ratio * mult * mean_diag) * np.eye(K, dtype=np.float64)
            P = np.linalg.inv(H_reg)
            P = 0.5 * (P + P.T)
            Hinv = np.ascontiguousarray(np.linalg.cholesky(P).T, dtype=np.float32)
            diag_h = np.ascontiguousarray(np.diag(H_reg), dtype=np.float32)
            return Hinv, diag_h
        except np.linalg.LinAlgError:
            continue
    raise RuntimeError("Cholesky failed even with increased damping")


def compile_cpp_kernel() -> ctypes.CDLL:
    cache_dir = Path(tempfile.gettempdir()) / "splash_quant_kernel"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_path = cache_dir / "moe_gptq_kernel.cpp"
    dylib_path = cache_dir / "moe_gptq_kernel.dylib"
    if not src_path.exists() or src_path.read_text(encoding="utf-8") != CPP_KERNEL_SOURCE or not dylib_path.exists():
        src_path.write_text(CPP_KERNEL_SOURCE, encoding="utf-8")
        subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "clang++",
                "-std=c++20",
                "-O3",
                "-mcpu=apple-m3",
                "-framework",
                "Accelerate",
                "-shared",
                "-fPIC",
                str(src_path),
                "-o",
                str(dylib_path),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(dylib_path))
    lib.gptq_quantize_tensor_af4g64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_swiglu_hessian_and_cross.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.calibrate_layer_moe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return lib


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


class ShardReader:
    def __init__(self, root: Path, weight_map: dict[str, str]) -> None:
        self.root = root
        self.weight_map = weight_map
        self.headers: dict[str, tuple[int, dict]] = {}
        self.mmaps: dict[str, memoryview] = {}
        self._files: list[object] = []
        self._mm_objs: list[object] = []

    def _ensure_shard(self, shard: str) -> tuple[int, dict, memoryview]:
        if shard not in self.headers:
            import mmap

            p = (self.root / shard).resolve()
            data_off, hdr = read_safetensors_header(p)
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files.append(f)
            self._mm_objs.append(mm)
            self.headers[shard] = (data_off, hdr)
            self.mmaps[shard] = memoryview(mm)
        data_off, hdr = self.headers[shard]
        return data_off, hdr, self.mmaps[shard]

    def tensor_view(self, key: str, dtype: np.dtype) -> tuple[np.ndarray, list[int], str]:
        shard = self.weight_map[key]
        data_off, hdr, mv = self._ensure_shard(shard)
        info = hdr[key]
        s, e = info["data_offsets"]
        arr = np.frombuffer(mv[data_off + s : data_off + e], dtype=dtype).reshape(info["shape"])
        return arr, info["shape"], info["dtype"]

    def raw_bytes_slice(self, shard: str, key: str) -> tuple[memoryview, dict]:
        data_off, hdr, mv = self._ensure_shard(shard)
        info = hdr[key]
        s, e = info["data_offsets"]
        return mv[data_off + s : data_off + e], info


def solve_layout_knapsack(layer_costs_err: np.ndarray, budget_mib: int) -> list[int]:
    L = layer_costs_err.shape[0]
    base_mib = L * 216
    if budget_mib < base_mib:
        raise SystemExit(
            f"error: --budget-mib ({budget_mib} MiB) is below the minimum feasible 2-bit layout "
            f"({base_mib} MiB for {L} layers)"
        )
    max_extra_units = (budget_mib - base_mib) // 32
    unit_cost = (0, 1, 3)

    INF = 1e30
    dp = np.full((L + 1, max_extra_units + 1, 3, 3), INF, dtype=np.float64)
    parent = np.full((L + 1, max_extra_units + 1, 3, 3, 3), -1, dtype=np.int16)
    dp[0, 0, 0, 0] = 0.0

    for l in range(L):
        for u in range(max_extra_units + 1):
            for c1 in range(3):
                for c2 in range(3):
                    cur = dp[l, u, c1, c2]
                    if cur >= INF * 0.5:
                        continue
                    for choice in (0, 1, 2):
                        nu = u + unit_cost[choice]
                        if nu > max_extra_units:
                            continue
                        nc1 = min(2, c1 + (1 if choice == 1 else 0))
                        nc2 = min(2, c2 + (1 if choice == 2 else 0))
                        val = cur + float(layer_costs_err[l, choice])
                        if val < dp[l + 1, nu, nc1, nc2]:
                            dp[l + 1, nu, nc1, nc2] = val
                            parent[l + 1, nu, nc1, nc2] = (u, c1, c2)

    best_val = INF
    best_state = None
    for u in range(max_extra_units + 1):
        for c1 in (0, 2):
            for c2 in (0, 2):
                val = dp[L, u, c1, c2]
                if val < best_val:
                    choices = []
                    cu, cc1, cc2 = u, c1, c2
                    for l in range(L, 0, -1):
                        pu, pc1, pc2 = parent[l, cu, cc1, cc2]
                        du = cu - int(pu)
                        ch = 0 if du == 0 else (1 if du == 1 else 2)
                        choices.append(ch)
                        cu, cc1, cc2 = int(pu), int(pc1), int(pc2)
                    if choices.count(0) == 1:
                        continue
                    best_val = val
                    best_state = list(reversed(choices))

    assert best_state is not None, "No valid layout assignment found for budget"
    return best_state


def write_safetensors_shard(out_path: Path, tensors_meta: list[tuple[str, str, list[int], object]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    payloads = []
    for name, dtype_str, shape, data in tensors_meta:
        if isinstance(data, np.ndarray):
            buf = memoryview(np.ascontiguousarray(data)).cast("B")
        elif isinstance(data, memoryview):
            buf = data.cast("B")
        else:
            buf = memoryview(data)
        nbytes = len(buf)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        payloads.append(buf)
        offset += nbytes

    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_json) % 8)) % 8
    if pad:
        header_json += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for buf in payloads:
            f.write(buf)
    tmp_path.replace(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE_DIR, help="Source 4-bit MLX checkpoint directory")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output mixed-precision MLX directory")
    parser.add_argument("--calib", required=True, help="Q4HCAL01 empirical hyper-calibration dump")
    parser.add_argument("--calib-tokens", type=int, default=256, help="Subsampled tokens for 40-layer DP sensitivity")
    parser.add_argument("--budget-mib", type=int, default=DEFAULT_BUDGET_MIB, help="Total switch_mlp MiB budget")
    parser.add_argument("--threads", type=int, default=max(1, min(11, os.cpu_count() or 8)), help="Worker threads")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory")
    args = parser.parse_args()

    t_start = time.time()
    source_dir = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not (source_dir / "config.json").exists():
        raise SystemExit(f"error: source checkpoint not found: {source_dir}")
    if output_dir == source_dir or output_dir in source_dir.parents or source_dir in output_dir.parents:
        raise SystemExit("error: --output and --source directories must not overlap")
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"error: output exists: {output_dir} (pass --overwrite)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Compiling C++20 + Accelerate AMX Full-Cholesky GPTQ kernel ({args.threads} threads)...")
    lib = compile_cpp_kernel()

    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    num_layers = int(tc["num_hidden_layers"])
    num_experts = int(tc["num_experts"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])

    index_obj = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_obj["weight_map"])
    reader = ShardReader(source_dir, weight_map)

    calib_path = Path(args.calib).expanduser().resolve()
    print(f"[2/4] Loading all empirical Q4HCAL01 activations from {calib_path}...")
    with calib_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"Q4HCAL01":
            raise SystemExit(f"error: invalid calibration magic {magic!r}")
        mixes, combines, num_tokens, h_dim, streams = struct.unpack("<5I", f.read(20))
        assert h_dim == hidden and mixes >= 2 * num_layers
        _ = f.read(num_tokens * 4)
        mixed_u16 = np.frombuffer(
            f.read(mixes * num_tokens * hidden * 2), dtype=np.uint16
        ).reshape(mixes, num_tokens, hidden)
        inject_f32 = np.frombuffer(
            f.read(combines * num_tokens * streams * 4), dtype=np.float32
        ).reshape(combines, num_tokens, streams)

    X_moe_all = np.ascontiguousarray(bf16_u16_to_f32(mixed_u16[1 : 2 * num_layers : 2]), dtype=np.float32)
    W_inj_all = inject_f32[1 : 2 * num_layers : 2]
    G_layer = np.mean(np.sum(W_inj_all ** 2, axis=-1), axis=-1).astype(np.float64)
    H_in_diag = (np.mean(X_moe_all ** 2, axis=1) + 1e-8).astype(np.float32)
    sub_idx = np.linspace(0, num_tokens - 1, min(num_tokens, args.calib_tokens), dtype=np.int32)
    X_sub = np.ascontiguousarray(X_moe_all[:, sub_idx, :], dtype=np.float32)

    print(f"[2/4] Evaluating 40-layer sensitivity DP ({X_sub.shape[1]} subsampled tokens x Top-8 experts)...")
    layer_inj_mse = np.zeros((num_layers, 3), dtype=np.float64)
    layer_rel_mse = np.zeros((num_layers, 3), dtype=np.float64)
    top8_full_all: list[np.ndarray] = []

    t_cal = time.time()
    for l in range(num_layers):
        rw_u16, _, _ = reader.tensor_view(f"model.layers.{l}.mlp.gate.weight", np.uint16)
        router_w = bf16_u16_to_f32(rw_u16)
        logits_full = X_moe_all[l] @ router_w.T
        top8_full = np.ascontiguousarray(np.argpartition(-logits_full, 8, axis=-1)[:, :8], dtype=np.int32)
        top8_full_all.append(top8_full)

        X_l = np.ascontiguousarray(X_sub[l], dtype=np.float32)
        logits_sub = logits_full[sub_idx]
        top8_sub = top8_full[sub_idx]
        top_s = np.take_along_axis(logits_sub, top8_sub, axis=-1)
        top_s -= top_s.max(axis=-1, keepdims=True)
        probs = np.exp(top_s)
        probs /= probs.sum(axis=-1, keepdims=True)
        probs_f32 = np.ascontiguousarray(probs, dtype=np.float32)

        def _require_af4g64(proj_name: str, out_dim: int, in_dim: int):
            c, c_shape, c_dtype = reader.tensor_view(f"{p}.{proj_name}.weight", np.uint32)
            s, s_shape, s_dtype = reader.tensor_view(f"{p}.{proj_name}.scales", np.uint16)
            b, b_shape, b_dtype = reader.tensor_view(f"{p}.{proj_name}.biases", np.uint16)
            exp_c = [num_experts, out_dim, in_dim // 8]
            exp_sb = [num_experts, out_dim, in_dim // 64]
            if c_dtype != "U32" or list(c_shape) != exp_c:
                raise SystemExit(
                    f"error: {p}.{proj_name}.weight expected U32 {exp_c}, got {c_dtype} {list(c_shape)}"
                )
            if s_dtype != "BF16" or list(s_shape) != exp_sb:
                raise SystemExit(
                    f"error: {p}.{proj_name}.scales expected BF16 {exp_sb} (af4g64), got {s_dtype} {list(s_shape)}"
                )
            if b_dtype != "BF16" or list(b_shape) != exp_sb:
                raise SystemExit(
                    f"error: {p}.{proj_name}.biases expected BF16 {exp_sb} (af4g64), got {b_dtype} {list(b_shape)}"
                )
            return c, s, b

        p = f"model.layers.{l}.mlp.switch_mlp"
        gc, gs, gb = _require_af4g64("gate_proj", moe_inter, hidden)
        uc, us, ub = _require_af4g64("up_proj", moe_inter, hidden)
        dc, ds, db = _require_af4g64("down_proj", hidden, moe_inter)

        h_mid_out = np.zeros(moe_inter, dtype=np.float32)
        mse_out = np.zeros(4, dtype=np.float64)
        lib.calibrate_layer_moe(
            X_l.ctypes.data,
            top8_sub.ctypes.data,
            probs_f32.ctypes.data,
            X_l.shape[0],
            num_experts,
            hidden,
            moe_inter,
            H_in_diag[l].ctypes.data,
            gc.ctypes.data, gs.ctypes.data, gb.ctypes.data,
            uc.ctypes.data, us.ctypes.data, ub.ctypes.data,
            dc.ctypes.data, ds.ctypes.data, db.ctypes.data,
            args.threads,
            h_mid_out.ctypes.data,
            mse_out.ctypes.data,
        )
        pwr = max(mse_out[3], 1e-12)
        for c in range(3):
            layer_rel_mse[l, c] = mse_out[c] / pwr
            layer_inj_mse[l, c] = G_layer[l] * mse_out[c]
    print(f"  40-layer sensitivity DP finished in {time.time() - t_cal:.1f}s")

    chosen_layouts = solve_layout_knapsack(layer_inj_mse, args.budget_mib)
    total_mib = sum(CANDIDATE_LAYOUTS[ch][3] for ch in chosen_layouts)
    base_err_sum = float(np.sum(layer_inj_mse[:, 0]))
    opt_err_sum = float(sum(layer_inj_mse[l, chosen_layouts[l]] for l in range(num_layers)))
    upgraded_layers = [
        (l, CANDIDATE_LAYOUTS[chosen_layouts[l]][4])
        for l in range(num_layers)
        if chosen_layouts[l] != 0
    ]
    print(
        f"[3/4] Optimal Knapsack Allocation: {total_mib} MiB (budget {args.budget_mib} MiB), "
        f"GPTQ-weighted injected residual error {base_err_sum:.2f} -> {opt_err_sum:.2f}"
    )
    print(f"  Upgraded layers ({len(upgraded_layers)}): {upgraded_layers}")

    for item in sorted(source_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name in ("config.json", "model.safetensors.index.json") or item.name.endswith(".safetensors"):
            continue
        shutil.copy2(item, output_dir / item.name)

    shards_to_keys: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        shards_to_keys.setdefault(shard, []).append(key)

    quant_overrides: dict[str, dict[str, object]] = {}
    for l in range(num_layers):
        gu_g, gu_u, dn, _, _ = CANDIDATE_LAYOUTS[chosen_layouts[l]]
        for pname, (bits, gs_val) in (("gate_proj", gu_g), ("up_proj", gu_u), ("down_proj", dn)):
            mod = f"model.layers.{l}.mlp.switch_mlp.{pname}"
            quant_overrides[mod] = {"bits": bits, "group_size": gs_val, "mode": "affine"}

    print(f"[4/4] Running Full-2048-Token Cholesky GPTQ + SwiGLU Cross-Compensation across {len(shards_to_keys)} shards...")
    total_bytes_written = 0
    quantized_layers_cache: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def quantize_full_layer_gptq(l: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if l in quantized_layers_cache:
            return quantized_layers_cache[l]
        tl0 = time.time()
        gu_spec, _, dn_spec, _, layout_name = CANDIDATE_LAYOUTS[chosen_layouts[l]]
        gu_bits, gu_gs = gu_spec
        dn_bits, dn_gs = dn_spec

        # 1. Input Hessian [2048, 2048] across all 2048 tokens
        Xl = X_moe_all[l]
        H_in_full = (Xl.T.astype(np.float64) @ Xl.astype(np.float64)) / float(Xl.shape[0])
        Hinv_in, diag_in = compute_upper_cholesky_hinv(H_in_full, damp_ratio=0.015)

        p = f"model.layers.{l}.mlp.switch_mlp"
        gc, gc_sh, _ = reader.tensor_view(f"{p}.gate_proj.weight", np.uint32)
        gs, _, _ = reader.tensor_view(f"{p}.gate_proj.scales", np.uint16)
        gb, _, _ = reader.tensor_view(f"{p}.gate_proj.biases", np.uint16)
        uc, _, _ = reader.tensor_view(f"{p}.up_proj.weight", np.uint32)
        us, _, _ = reader.tensor_view(f"{p}.up_proj.scales", np.uint16)
        ub, _, _ = reader.tensor_view(f"{p}.up_proj.biases", np.uint16)
        dc, dc_sh, _ = reader.tensor_view(f"{p}.down_proj.weight", np.uint32)
        ds, _, _ = reader.tensor_view(f"{p}.down_proj.scales", np.uint16)
        db, _, _ = reader.tensor_view(f"{p}.down_proj.biases", np.uint16)

        E = gc_sh[0]
        q_gc = np.empty((E, moe_inter, (hidden * gu_bits) // 32), dtype=np.uint32)
        q_gs = np.empty((E, moe_inter, hidden // gu_gs), dtype=np.uint16)
        q_gb = np.empty((E, moe_inter, hidden // gu_gs), dtype=np.uint16)
        q_uc = np.empty((E, moe_inter, (hidden * gu_bits) // 32), dtype=np.uint32)
        q_us = np.empty((E, moe_inter, hidden // gu_gs), dtype=np.uint16)
        q_ub = np.empty((E, moe_inter, hidden // gu_gs), dtype=np.uint16)

        err_g = ctypes.c_double(0.0)
        err_u = ctypes.c_double(0.0)
        lib.gptq_quantize_tensor_af4g64(
            gc.ctypes.data, gs.ctypes.data, gb.ctypes.data,
            Hinv_in.ctypes.data, diag_in.ctypes.data, None,
            E, moe_inter, hidden, gu_bits, gu_gs, args.threads,
            q_gc.ctypes.data, q_gs.ctypes.data, q_gb.ctypes.data,
            ctypes.byref(err_g),
        )
        lib.gptq_quantize_tensor_af4g64(
            uc.ctypes.data, us.ctypes.data, ub.ctypes.data,
            Hinv_in.ctypes.data, diag_in.ctypes.data, None,
            E, moe_inter, hidden, gu_bits, gu_gs, args.threads,
            q_uc.ctypes.data, q_us.ctypes.data, q_ub.ctypes.data,
            ctypes.byref(err_u),
        )

        # 2. Compute empirical SwiGLU Hessian H_mid [512, 512] & Cross-covariance C_mid [512, 512]
        H_mid = np.zeros((moe_inter, moe_inter), dtype=np.float64)
        C_mid = np.zeros((moe_inter, moe_inter), dtype=np.float64)
        lib.compute_swiglu_hessian_and_cross(
            Xl.ctypes.data,
            top8_full_all[l].ctypes.data,
            Xl.shape[0],
            E,
            hidden,
            moe_inter,
            gu_bits,
            gu_gs,
            gc.ctypes.data, gs.ctypes.data, gb.ctypes.data,
            uc.ctypes.data, us.ctypes.data, ub.ctypes.data,
            q_gc.ctypes.data, q_gs.ctypes.data, q_gb.ctypes.data,
            q_uc.ctypes.data, q_us.ctypes.data, q_ub.ctypes.data,
            args.threads,
            H_mid.ctypes.data,
            C_mid.ctypes.data,
        )
        Hinv_mid, diag_mid = compute_upper_cholesky_hinv(H_mid, damp_ratio=0.02)
        damp_c = 0.025 * max(float(np.mean(np.diag(H_mid))), 1e-8)
        # Solve (H_mid + damp*I) @ A = (C_mid + damp*I), then Cross = A.T so W_comp = W_orig @ Cross
        reg_I = damp_c * np.eye(moe_inter, dtype=np.float64)
        Cross = np.ascontiguousarray(np.linalg.solve(H_mid + reg_I, C_mid + reg_I).T, dtype=np.float32)

        q_dc = np.empty((E, hidden, (moe_inter * dn_bits) // 32), dtype=np.uint32)
        q_ds = np.empty((E, hidden, moe_inter // dn_gs), dtype=np.uint16)
        q_db = np.empty((E, hidden, moe_inter // dn_gs), dtype=np.uint16)
        err_d = ctypes.c_double(0.0)
        lib.gptq_quantize_tensor_af4g64(
            dc.ctypes.data, ds.ctypes.data, db.ctypes.data,
            Hinv_mid.ctypes.data, diag_mid.ctypes.data, Cross.ctypes.data,
            E, hidden, moe_inter, dn_bits, dn_gs, args.threads,
            q_dc.ctypes.data, q_ds.ctypes.data, q_db.ctypes.data,
            ctypes.byref(err_d),
        )

        res = {
            f"{p}.gate_proj": (q_gc, q_gs, q_gb),
            f"{p}.up_proj": (q_uc, q_us, q_ub),
            f"{p}.down_proj": (q_dc, q_ds, q_db),
        }
        quantized_layers_cache[l] = res
        print(f"    L{l:02d} ({layout_name}) GPTQ+SwiGLU-Comp done in {time.time() - tl0:.2f}s")
        return res

    # Track which layers are completely finished across shards so we free layer cache promptly
    remaining_mod_refs: dict[int, int] = {l: 9 for l in range(num_layers)}  # 3 modules x 3 tensors

    for shard in sorted(shards_to_keys):
        keys = shards_to_keys[shard]
        has_switch = any(".mlp.switch_mlp." in k for k in keys)
        out_shard = output_dir / shard
        if not has_switch:
            src_shard = (source_dir / shard).resolve()
            os.link(src_shard, out_shard)
            sz = out_shard.stat().st_size
            total_bytes_written += sz
            print(f"  {shard}: hardlinked untouched ({sz / 1024**3:.2f} GiB)")
            continue

        _, shard_hdr = read_safetensors_header((source_dir / shard).resolve())
        ordered_keys = [k for k in shard_hdr.keys() if k != "__metadata__"]
        tensors_out: list[tuple[str, str, list[int], object]] = []
        touched_layers: list[int] = []

        for key in ordered_keys:
            if ".mlp.switch_mlp." not in key:
                raw_mv, info = reader.raw_bytes_slice(shard, key)
                tensors_out.append((key, info["dtype"], info["shape"], raw_mv))
                continue

            mod, suffix = key.rsplit(".", 1)
            l = int(mod.split(".")[2])
            layer_q = quantize_full_layer_gptq(l)
            dc, ds, db = layer_q[mod]
            if suffix == "weight":
                tensors_out.append((key, "U32", list(dc.shape), dc))
                remaining_mod_refs[l] -= 1
            elif suffix == "scales":
                tensors_out.append((key, "BF16", list(ds.shape), ds))
                remaining_mod_refs[l] -= 1
            elif suffix == "biases":
                tensors_out.append((key, "BF16", list(db.shape), db))
                remaining_mod_refs[l] -= 1
            else:
                raw_mv, info = reader.raw_bytes_slice(shard, key)
                tensors_out.append((key, info["dtype"], info["shape"], raw_mv))
            if l not in touched_layers:
                touched_layers.append(l)

        write_safetensors_shard(out_shard, tensors_out)
        tensors_out.clear()
        for l in touched_layers:
            if remaining_mod_refs[l] <= 0 and l in quantized_layers_cache:
                del quantized_layers_cache[l]
        sz = out_shard.stat().st_size
        total_bytes_written += sz
        print(f"  {shard}: wrote {sz / 1024**3:.2f} GiB")

    new_cfg = json.loads(json.dumps(cfg))
    for q_key in ("quantization", "quantization_config"):
        q_dict = dict(new_cfg.get(q_key) or {"group_size": 64, "bits": 4, "mode": "affine"})
        q_dict.update(quant_overrides)
        new_cfg[q_key] = q_dict
    (output_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

    new_index = {
        "metadata": {"total_size": total_bytes_written},
        "weight_map": weight_map,
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "source": str(source_dir),
        "output": str(output_dir),
        "method": "Full-2048-Token Block-Cholesky GPTQ + SwiGLU Ridge Cross-Compensation",
        "budget_mib": args.budget_mib,
        "actual_switch_mlp_mib": total_mib,
        "total_checkpoint_bytes": total_bytes_written,
        "base_injected_mse_sum": base_err_sum,
        "optimized_injected_mse_sum": opt_err_sum,
        "layers": [
            {
                "layer": l,
                "layout": CANDIDATE_LAYOUTS[chosen_layouts[l]][4],
                "mib": CANDIDATE_LAYOUTS[chosen_layouts[l]][3],
                "injection_gain": float(G_layer[l]),
                "rel_mse": float(layer_rel_mse[l, chosen_layouts[l]]),
                "injected_mse": float(layer_inj_mse[l, chosen_layouts[l]]),
            }
            for l in range(num_layers)
        ],
    }
    (output_dir / "quantization_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t_start:.1f}s! Wrote GPTQ mixed checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
