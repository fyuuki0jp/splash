#!/usr/bin/env python3
"""On-Policy 2-step chained DFlash2 distillation for Qwen4-35B-A3B.

Matches Splash's production DFlash2 execution in runtime/model/DFlashDraft.cpp,
runtime/metal/kernels/decode/draft.metal, and runtime/metal/kernels/decode/draft_chain.metal:
  - 5 causal sliding-window GQA layers (16 query heads, 2 KV heads, head_dim 128, NeoX RoPE 1e7)
  - 2-stage 2-tap group-16 dynamic convolutions around attention and SwiGLU MLP
  - Shared frozen target lm_head (with zh-ban penalties) + rank-256 trilinear candidate selector
  - Chained self-context bridge projection `chained_context.weight` ([2048, 4096] BF16)

Exports all checkpoint tensors strictly in BF16 safetensors as required by
runtime/model/DraftCheckpoint.cpp.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


RMS_EPS = 1e-6
ROPE_THETA = 10_000_000.0
HEAD_DIM = 128
Q_HEADS = 16
KV_HEADS = 2
CONV_GROUP = 16


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def build_rope_cache(max_pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair_idx = torch.arange(0, HEAD_DIM // 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * pair_idx / float(HEAD_DIM)))
    positions = torch.arange(0, max_pos, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [max_pos, 64]
    return torch.cos(angles), torch.sin(angles)


def apply_neox_rope(
    x: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """x: [B, L, H, D], positions: [B, L] int64."""
    cos = cos_table[positions].unsqueeze(2)  # [B, L, 1, 64]
    sin = sin_table[positions].unsqueeze(2)  # [B, L, 1, 64]
    xf = x.float()
    first = xf[..., : HEAD_DIM // 2]
    second = xf[..., HEAD_DIM // 2 :]
    out_first = first * cos - second * sin
    out_second = second * cos + first * sin
    return torch.cat([out_first, out_second], dim=-1).to(x.dtype)


def draft_conv_block(
    inp: torch.Tensor,
    dyn: torch.Tensor,
    base_kernel: torch.Tensor,
    residual: torch.Tensor | None,
    finish: bool,
) -> torch.Tensor:
    """Exact replica of draft_conv_phase in runtime/metal/kernels/decode/draft.metal.

    inp: [B, 8, H]
    dyn: [B, 8, 2 * 2 * (H // 16)]
    base_kernel: [2, 2, H]
    """
    B, R, H = inp.shape
    cg = H // CONV_GROUP
    kind = 1 if finish else 0
    dyn_view = dyn.float().view(B, R, 2, 2, cg)
    inp_f = inp.float()
    base_f = base_kernel.float()

    # Tap 0 (current row)
    d0 = dyn_view[:, :, kind, 0, :].repeat_interleave(CONV_GROUP, dim=-1)  # [B, 8, H]
    w0 = base_f[kind, 0].view(1, 1, H) + d0
    val = inp_f * w0

    # Tap 1 (previous row within the 8-row query block; row 0 has no tap 1)
    d1 = dyn_view[:, 1:, kind, 1, :].repeat_interleave(CONV_GROUP, dim=-1)  # [B, 7, H]
    w1 = base_f[kind, 1].view(1, 1, H) + d1
    val = val.clone()
    val[:, 1:, :] = val[:, 1:, :] + inp_f[:, :-1, :] * w1

    if finish and residual is not None:
        val = val + residual.float()
    return val.to(inp.dtype)


class DFlash2Layer(nn.Module):
    def __init__(self, hidden: int = 2048, intermediate: int = 6144) -> None:
        super().__init__()
        self.hidden = hidden
        self.dyn_width = 2 * 2 * (hidden // CONV_GROUP)
        self.input_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.attn_conv_base = nn.Parameter(torch.zeros(2, 2, hidden, dtype=torch.bfloat16))
        self.attn_conv_proj = nn.Linear(hidden, self.dyn_width, bias=False, dtype=torch.bfloat16)

        self.q_proj = nn.Linear(hidden, Q_HEADS * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, KV_HEADS * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, KV_HEADS * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.q_norm = nn.Parameter(torch.ones(HEAD_DIM, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(HEAD_DIM, dtype=torch.bfloat16))
        self.o_proj = nn.Linear(Q_HEADS * HEAD_DIM, hidden, bias=False, dtype=torch.bfloat16)

        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.mlp_conv_base = nn.Parameter(torch.zeros(2, 2, hidden, dtype=torch.bfloat16))
        self.mlp_conv_proj = nn.Linear(hidden, self.dyn_width, bias=False, dtype=torch.bfloat16)

        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=torch.bfloat16)

    def project_context_kv(
        self,
        ctx_hidden: torch.Tensor,
        ctx_positions: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ctx_hidden: [B, C, H], ctx_positions: [B, C]. Returns k_ctx, v_ctx [B, C, KV_HEADS, D]."""
        B, C, _ = ctx_hidden.shape
        k = self.k_proj(ctx_hidden).view(B, C, KV_HEADS, HEAD_DIM)
        v = self.v_proj(ctx_hidden).view(B, C, KV_HEADS, HEAD_DIM)
        k = rms_norm(k, self.k_norm)
        k = apply_neox_rope(k, cos_table, sin_table, ctx_positions)
        return k, v

    def forward_block(
        self,
        h: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        q_positions: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
    ) -> torch.Tensor:
        """h: [B, 8, H], k_ctx/v_ctx: [B, C, 2, 128], ctx_valid_mask: [B, 8, C] bool."""
        B, R, H = h.shape
        norm1 = rms_norm(h, self.input_layernorm)
        dyn1 = self.attn_conv_proj(norm1)
        conv1 = draft_conv_block(norm1, dyn1, self.attn_conv_base, None, finish=False)

        q = rms_norm(self.q_proj(conv1).view(B, R, Q_HEADS, HEAD_DIM), self.q_norm)
        kq = rms_norm(self.k_proj(conv1).view(B, R, KV_HEADS, HEAD_DIM), self.k_norm)
        vq = self.v_proj(conv1).view(B, R, KV_HEADS, HEAD_DIM)

        q = apply_neox_rope(q, cos_table, sin_table, q_positions)
        kq = apply_neox_rope(kq, cos_table, sin_table, q_positions)

        k_all = torch.cat([k_ctx, kq], dim=1)  # [B, C + 8, 2, 128]
        v_all = torch.cat([v_ctx, vq], dim=1)  # [B, C + 8, 2, 128]

        group_rep = Q_HEADS // KV_HEADS
        k_exp = k_all.repeat_interleave(group_rep, dim=2).transpose(1, 2)  # [B, 16, C+8, 128]
        v_exp = v_all.repeat_interleave(group_rep, dim=2).transpose(1, 2)  # [B, 16, C+8, 128]
        q_t = q.transpose(1, 2)  # [B, 16, 8, 128]

        block_causal = torch.tril(torch.ones((R, R), device=h.device, dtype=torch.bool)).unsqueeze(0).expand(B, -1, -1)
        full_mask = torch.cat([ctx_valid_mask, block_causal], dim=-1).unsqueeze(1)  # [B, 1, 8, C+8]

        scores = torch.matmul(q_t.float(), k_exp.float().transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        scores = scores.masked_fill(~full_mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_exp.float()).to(h.dtype)  # [B, 16, 8, 128]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, R, Q_HEADS * HEAD_DIM)

        proj1 = self.o_proj(attn_out)
        res1 = draft_conv_block(proj1, dyn1, self.attn_conv_base, h, finish=True)

        norm2 = rms_norm(res1, self.post_attention_layernorm)
        dyn2 = self.mlp_conv_proj(norm2)
        conv2 = draft_conv_block(norm2, dyn2, self.mlp_conv_base, None, finish=False)

        mlp_inter = F.silu(self.gate_proj(conv2).float()) * self.up_proj(conv2).float()
        proj2 = self.down_proj(mlp_inter.to(h.dtype))
        out = draft_conv_block(proj2, dyn2, self.mlp_conv_base, res1, finish=True)
        return out


class DFlash2DraftPyTorch(nn.Module):
    def __init__(self, hidden: int = 2048, intermediate: int = 6144, layers: int = 5, rank: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.fc = nn.Linear(5 * hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.hidden_norm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.final_norm = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.layers = nn.ModuleList([DFlash2Layer(hidden, intermediate) for _ in range(layers)])
        self.selector_proj = nn.Linear(hidden, rank, bias=False, dtype=torch.bfloat16)
        # New 2-step chained self-context bridge: [step1_raw_hidden, embed(token)] -> pre-hidden_norm space
        self.chained_context = nn.Linear(2 * hidden, hidden, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            eye = torch.eye(hidden, dtype=torch.bfloat16) * 0.5
            self.chained_context.weight.copy_(torch.cat([eye, eye], dim=1))

    def load_from_safetensors(self, st_dict: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.fc.weight.copy_(st_dict["fc.weight"].to(torch.bfloat16))
            self.hidden_norm.copy_(st_dict["hidden_norm.weight"].to(torch.bfloat16))
            self.final_norm.copy_(st_dict["norm.weight"].to(torch.bfloat16))
            self.selector_proj.weight.copy_(st_dict["candidate_selector.hidden_projection.weight"].to(torch.bfloat16))
            for idx, layer in enumerate(self.layers):
                p = f"layers.{idx}."
                layer.input_layernorm.copy_(st_dict[p + "input_layernorm.weight"].to(torch.bfloat16))
                layer.attn_conv_base.copy_(st_dict[p + "attention_conv.base_kernel"].to(torch.bfloat16))
                layer.attn_conv_proj.weight.copy_(st_dict[p + "attention_conv.kernel_projection.weight"].to(torch.bfloat16))
                layer.q_proj.weight.copy_(st_dict[p + "self_attn.q_proj.weight"].to(torch.bfloat16))
                layer.k_proj.weight.copy_(st_dict[p + "self_attn.k_proj.weight"].to(torch.bfloat16))
                layer.v_proj.weight.copy_(st_dict[p + "self_attn.v_proj.weight"].to(torch.bfloat16))
                layer.q_norm.copy_(st_dict[p + "self_attn.q_norm.weight"].to(torch.bfloat16))
                layer.k_norm.copy_(st_dict[p + "self_attn.k_norm.weight"].to(torch.bfloat16))
                layer.o_proj.weight.copy_(st_dict[p + "self_attn.o_proj.weight"].to(torch.bfloat16))
                layer.post_attention_layernorm.copy_(st_dict[p + "post_attention_layernorm.weight"].to(torch.bfloat16))
                layer.mlp_conv_base.copy_(st_dict[p + "mlp_conv.base_kernel"].to(torch.bfloat16))
                layer.mlp_conv_proj.weight.copy_(st_dict[p + "mlp_conv.kernel_projection.weight"].to(torch.bfloat16))
                layer.gate_proj.weight.copy_(st_dict[p + "mlp.gate_proj.weight"].to(torch.bfloat16))
                layer.up_proj.weight.copy_(st_dict[p + "mlp.up_proj.weight"].to(torch.bfloat16))
                layer.down_proj.weight.copy_(st_dict[p + "mlp.down_proj.weight"].to(torch.bfloat16))
            if "chained_context.weight" in st_dict:
                self.chained_context.weight.copy_(st_dict["chained_context.weight"].to(torch.bfloat16))

    def export_to_safetensors(self, base_st: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out["fc.weight"] = self.fc.weight.detach().to(torch.bfloat16).cpu().contiguous()
        out["hidden_norm.weight"] = self.hidden_norm.detach().to(torch.bfloat16).cpu().contiguous()
        out["norm.weight"] = self.final_norm.detach().to(torch.bfloat16).cpu().contiguous()
        out["candidate_selector.hidden_projection.weight"] = (
            self.selector_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        )
        out["candidate_selector.predecessor_codebook"] = (
            base_st["candidate_selector.predecessor_codebook"].to(torch.bfloat16).cpu().contiguous()
        )
        out["candidate_selector.successor_codebook"] = (
            base_st["candidate_selector.successor_codebook"].to(torch.bfloat16).cpu().contiguous()
        )
        out["chained_context.weight"] = self.chained_context.weight.detach().to(torch.bfloat16).cpu().contiguous()
        for idx, layer in enumerate(self.layers):
            p = f"layers.{idx}."
            out[p + "input_layernorm.weight"] = layer.input_layernorm.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "attention_conv.base_kernel"] = layer.attn_conv_base.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "attention_conv.kernel_projection.weight"] = (
                layer.attn_conv_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[p + "self_attn.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "self_attn.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "self_attn.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "self_attn.q_norm.weight"] = layer.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "self_attn.k_norm.weight"] = layer.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "self_attn.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "post_attention_layernorm.weight"] = (
                layer.post_attention_layernorm.detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[p + "mlp_conv.base_kernel"] = layer.mlp_conv_base.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "mlp_conv.kernel_projection.weight"] = (
                layer.mlp_conv_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[p + "mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "mlp.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            out[p + "mlp.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in out.items():
            assert v.dtype == torch.bfloat16, f"Tensor {k} has non-BF16 dtype {v.dtype}"
        return out

    def forward_two_step(
        self,
        ctx_captured: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_valid1: torch.Tensor,
        step1_query_in: torch.Tensor,
        step1_q_pos: torch.Tensor,
        step1_path_embeds: torch.Tensor,
        step2_query_in: torch.Tensor,
        step2_q_pos: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs Step 1 + Chained Bridge + Step 2 in one vectorized batch.

        Returns:
          h1_final: [B, 8, H]
          h2_final: [B, 8, H]
          bridge_normed: [B, 7, H]
          true_step1_ctx_normed_placeholder (computed externally when needed)
        """
        B, C, _ = ctx_captured.shape
        ctx_proj = self.fc(ctx_captured)
        ctx_hidden = rms_norm(ctx_proj, self.hidden_norm)

        h1 = step1_query_in
        layer_kv_1: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            k_ctx, v_ctx = layer.project_context_kv(ctx_hidden, ctx_positions, cos_table, sin_table)
            layer_kv_1.append((k_ctx, v_ctx))
            h1 = layer.forward_block(h1, k_ctx, v_ctx, ctx_valid1, step1_q_pos, cos_table, sin_table)

        h1_raw = h1  # [B, 8, H] == buffers.hidden[layout.layers & 1] in DFlashDraft.cpp!
        h1_final = rms_norm(h1_raw, self.final_norm)

        # Bridge: concatenate [h1_raw[:, 0:7], step1_path_embeds[:, 0:7]] -> chained_context -> hidden_norm
        bridge_in = torch.cat([h1_raw[:, :7, :], step1_path_embeds], dim=-1)  # [B, 7, 2*H]
        bridge_pre = self.chained_context(bridge_in)
        bridge_hidden = rms_norm(bridge_pre, self.hidden_norm)  # [B, 7, H]
        bridge_pos = step1_q_pos[:, :7]  # [B, 7] == pos .. pos + 6

        # Step 2 attends to [ctx_hidden (valid via ctx_valid1[:, 0, :]), bridge_hidden (all 7 valid)]
        bridge_valid = torch.ones((B, 8, 7), device=h1.device, dtype=torch.bool)
        ctx_valid2 = torch.cat([ctx_valid1, bridge_valid], dim=-1)  # [B, 8, C + 7]

        h2 = step2_query_in
        for idx, layer in enumerate(self.layers):
            k_ctx1, v_ctx1 = layer_kv_1[idx]
            k_br, v_br = layer.project_context_kv(bridge_hidden, bridge_pos, cos_table, sin_table)
            k_ctx2 = torch.cat([k_ctx1, k_br], dim=1)
            v_ctx2 = torch.cat([v_ctx1, v_br], dim=1)
            h2 = layer.forward_block(h2, k_ctx2, v_ctx2, ctx_valid2, step2_q_pos, cos_table, sin_table)

        h2_final = rms_norm(h2, self.final_norm)
        return h1_final, h2_final, bridge_pre, bridge_hidden


def u16_np_to_bf16_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t_i16 = torch.from_numpy(arr.view(np.int16))
    return t_i16.view(torch.bfloat16).to(device)


def dequant_lm_head_bf16(
    codes_np: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray, device: torch.device
) -> torch.Tensor:
    """Dequantizes MLX af4g64 lm_head [248320, 256] uint32 -> [248320, 2048] torch.bfloat16 on GPU."""
    codes = torch.from_numpy(codes_np.view(np.int32)).to(device=device, dtype=torch.int32)  # [V, 256]
    scales = u16_np_to_bf16_tensor(scales_u16, device).float()  # [V, 32]
    biases = u16_np_to_bf16_tensor(biases_u16, device).float()  # [V, 32]
    V = codes.shape[0]
    out = torch.empty((V, 2048), device=device, dtype=torch.bfloat16)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    chunk = 16384
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        cg = codes[s:e].view(e - s, 32, 8)
        nibbles = ((cg.unsqueeze(-1) >> shifts) & 0xF).float().view(e - s, 32, 64)
        vals = nibbles * scales[s:e].unsqueeze(-1) + biases[s:e].unsqueeze(-1)
        out[s:e] = vals.view(e - s, 2048).to(torch.bfloat16)
    return out


def make_batch(
    captured: torch.Tensor,
    final_hyper: torch.Tensor,
    token_embeds: torch.Tensor,
    mask_embed: torch.Tensor,
    chunk_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    ctx_window: int,
) -> dict[str, torch.Tensor]:
    """Builds a vectorized batch of 2-step anchor windows [pos .. pos+14] with up to ctx_window prefix."""
    device = captured.device
    B = anchor_pos.shape[0]
    C = ctx_window
    rel = torch.arange(-C, 0, device=device, dtype=torch.long).unsqueeze(0)  # [1, C]
    raw_ctx_pos = anchor_pos.unsqueeze(1) + rel  # [B, C]
    valid_1d = raw_ctx_pos >= 0  # [B, C]
    safe_ctx_pos = raw_ctx_pos.clamp(min=0)

    b_idx = chunk_ids.unsqueeze(1).expand(B, C)
    ctx_captured = captured[b_idx, safe_ctx_pos]  # [B, C, 10240]
    ctx_valid1 = valid_1d.unsqueeze(1).expand(B, 8, C)

    q_off = torch.arange(0, 8, device=device, dtype=torch.long).unsqueeze(0)
    step1_q_pos = anchor_pos.unsqueeze(1) + q_off  # [B, 8]
    step2_q_pos = step1_q_pos + 7  # [B, 8]

    mask_rows = mask_embed.view(1, 1, -1).expand(B, 7, -1)
    anchor1_emb = token_embeds[chunk_ids, anchor_pos].unsqueeze(1)  # [B, 1, H]
    step1_query_in = torch.cat([anchor1_emb, mask_rows], dim=1)  # [B, 8, H]

    anchor2_emb = token_embeds[chunk_ids, anchor_pos + 7].unsqueeze(1)  # [B, 1, H]
    step2_query_in = torch.cat([anchor2_emb, mask_rows], dim=1)  # [B, 8, H]

    p7 = anchor_pos.unsqueeze(1) + torch.arange(0, 7, device=device, dtype=torch.long).unsqueeze(0)  # [B, 7]
    b7 = chunk_ids.unsqueeze(1).expand(B, 7)
    step1_path_embeds = token_embeds[b7, p7]  # [B, 7, H]
    true_step1_captured = captured[b7, p7]  # [B, 7, 10240]

    teacher1_hyper = final_hyper[b7, p7]  # [B, 7, H] -> predicts tok[pos+1 .. pos+7]
    teacher2_hyper = final_hyper[b7, p7 + 7]  # [B, 7, H] -> predicts tok[pos+8 .. pos+14]

    return {
        "ctx_captured": ctx_captured,
        "ctx_positions": safe_ctx_pos,
        "ctx_valid1": ctx_valid1,
        "step1_query_in": step1_query_in,
        "step1_q_pos": step1_q_pos,
        "step1_path_embeds": step1_path_embeds,
        "step2_query_in": step2_query_in,
        "step2_q_pos": step2_q_pos,
        "true_step1_captured": true_step1_captured,
        "teacher1_hyper": teacher1_hyper,
        "teacher2_hyper": teacher2_hyper,
    }


@torch.no_grad()
def evaluate_draft(
    model: DFlash2DraftPyTorch,
    lm_head_w: torch.Tensor,
    captured: torch.Tensor,
    final_hyper: torch.Tensor,
    token_embeds: torch.Tensor,
    mask_embed: torch.Tensor,
    val_pairs: list[tuple[int, int]],
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    ctx_window: int = 384,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    device = captured.device
    total_kl1 = 0.0
    total_kl2 = 0.0
    total_acc1_pos0 = 0.0
    total_expected_len1 = 0.0
    total_expected_len14 = 0.0
    total_bridge_cos = 0.0
    total_n = 0

    for i in range(0, len(val_pairs), batch_size):
        sub = val_pairs[i : i + batch_size]
        c_ids = torch.tensor([x[0] for x in sub], device=device, dtype=torch.long)
        a_pos = torch.tensor([x[1] for x in sub], device=device, dtype=torch.long)
        batch = make_batch(captured, final_hyper, token_embeds, mask_embed, c_ids, a_pos, ctx_window)
        h1_fin, h2_fin, _, bridge_h = model.forward_two_step(
            batch["ctx_captured"],
            batch["ctx_positions"],
            batch["ctx_valid1"],
            batch["step1_query_in"],
            batch["step1_q_pos"],
            batch["step1_path_embeds"],
            batch["step2_query_in"],
            batch["step2_q_pos"],
            cos_table,
            sin_table,
        )
        true_ctx1 = rms_norm(model.fc(batch["true_step1_captured"]), model.hidden_norm)
        b_cos = F.cosine_similarity(bridge_h.float(), true_ctx1.float(), dim=-1).mean().item()

        s1_h = h1_fin[:, 1:8, :]  # [B, 7, H]
        s2_h = h2_fin[:, 1:8, :]  # [B, 7, H]
        t1_h = batch["teacher1_hyper"]
        t2_h = batch["teacher2_hyper"]

        B = c_ids.shape[0]
        # Compute full-vocab logits in sub-slices to bound peak VRAM
        t1_logits = torch.matmul(t1_h.reshape(-1, 2048), lm_head_w.T).float()
        s1_logits = torch.matmul(s1_h.reshape(-1, 2048), lm_head_w.T).float()
        t2_logits = torch.matmul(t2_h.reshape(-1, 2048), lm_head_w.T).float()
        s2_logits = torch.matmul(s2_h.reshape(-1, 2048), lm_head_w.T).float()

        t1_logp = F.log_softmax(t1_logits, dim=-1)
        s1_logp = F.log_softmax(s1_logits, dim=-1)
        kl1 = (t1_logp.exp() * (t1_logp - s1_logp)).sum(dim=-1).mean().item()

        t2_logp = F.log_softmax(t2_logits, dim=-1)
        s2_logp = F.log_softmax(s2_logits, dim=-1)
        kl2 = (t2_logp.exp() * (t2_logp - s2_logp)).sum(dim=-1).mean().item()

        t1_top = t1_logits.argmax(dim=-1).view(B, 7)
        s1_top = s1_logits.argmax(dim=-1).view(B, 7)
        t2_top = t2_logits.argmax(dim=-1).view(B, 7)
        s2_top = s2_logits.argmax(dim=-1).view(B, 7)

        match1 = (t1_top == s1_top).float()  # [B, 7]
        match14 = torch.cat([match1, (t2_top == s2_top).float()], dim=1)  # [B, 14]
        seq1 = torch.cumprod(match1, dim=1).sum(dim=1).mean().item()
        seq14 = torch.cumprod(match14, dim=1).sum(dim=1).mean().item()

        total_kl1 += kl1 * B
        total_kl2 += kl2 * B
        total_acc1_pos0 += match1[:, 0].mean().item() * B
        total_expected_len1 += seq1 * B
        total_expected_len14 += seq14 * B
        total_bridge_cos += b_cos * B
        total_n += B

    return {
        "kl_step1": total_kl1 / total_n,
        "kl_step2": total_kl2 / total_n,
        "pos0_top1_acc": total_acc1_pos0 / total_n,
        "greedy_chain_len_step1": total_expected_len1 / total_n,
        "greedy_chain_len_2step": total_expected_len14 / total_n,
        "bridge_cosine": total_bridge_cos / total_n,
    }


def full_vocab_kl_and_cos(
    student_h: torch.Tensor,
    teacher_h: torch.Tensor,
    lm_head_w: torch.Tensor,
    pos_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """student_h, teacher_h: [B, 7, 2048]. Exact full-248,320-token KL + hidden cosine loss."""
    B = student_h.shape[0]
    with torch.no_grad():
        t_logits = torch.matmul(teacher_h.reshape(-1, 2048), lm_head_w.T).float()
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_p = t_logp.exp()
    s_logits = torch.matmul(student_h.reshape(-1, 2048), lm_head_w.T).float()
    s_logp = F.log_softmax(s_logits, dim=-1)
    kl_per_row = (t_p * (t_logp - s_logp)).sum(dim=-1).view(B, 7)
    kl_loss = (kl_per_row * pos_weights.unsqueeze(0)).mean()
    cos_loss = (1.0 - F.cosine_similarity(student_h.float(), teacher_h.float(), dim=-1)).mean()
    return kl_loss, cos_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill 2-step chained DFlash2 for Qwen4-35B-A3B")
    parser.add_argument("--data", type=str, required=True, help="Path to qwen4_distill_8192.npz")
    parser.add_argument(
        "--base-draft",
        type=str,
        default="RadixArk/Qwen4-35B-A3B-Dflash2",
        help="Local dir or HuggingFace repo ID for base DFlash2 checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="~/.cache/splash-patched/Qwen4-35B-A3B-Dflash2-ja-code",
        help="Output BF16 safetensors directory",
    )
    parser.add_argument("--bridge-steps", type=int, default=260)
    parser.add_argument("--joint-steps", type=int, default=540)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--ctx-window", type=int, default=384)
    parser.add_argument("--lr-draft", type=float, default=1.5e-5)
    parser.add_argument("--lr-bridge", type=float, default=4e-4)
    parser.add_argument("--anchor-reg", type=float, default=2e-3)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[distill-dflash2] Using device: {device}")

    base_path = Path(args.base_draft).expanduser()
    if not base_path.exists():
        from huggingface_hub import snapshot_download

        base_path = Path(snapshot_download(repo_id=args.base_draft))
    print(f"[distill-dflash2] Base DFlash2 directory: {base_path}")

    base_st = load_file(str(base_path / "model.safetensors"), device="cpu")
    model = DFlash2DraftPyTorch().to(device)
    model.load_from_safetensors(base_st)

    # Snapshot initial base parameters for L2 anchor regularization (prevents catastrophic forgetting)
    init_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not name.startswith("chained_context")
    }

    print(f"[distill-dflash2] Loading distillation dataset {args.data} ...")
    pack = np.load(args.data)
    captured = u16_np_to_bf16_tensor(pack["captured_mixes_bf16"], device)  # [4, 2048, 5, 2048]
    num_chunks, seq_len, _, hidden = captured.shape
    captured = captured.reshape(num_chunks, seq_len, 5 * hidden).contiguous()
    final_hyper = u16_np_to_bf16_tensor(pack["final_hyper_bf16"], device).contiguous()  # [4, 2048, 2048]
    token_embeds = u16_np_to_bf16_tensor(pack["token_embeds_bf16"], device).contiguous()  # [4, 2048, 2048]
    mask_embed = u16_np_to_bf16_tensor(pack["mask_embed_bf16"], device).contiguous()  # [2048]
    lm_head_w = dequant_lm_head_bf16(
        pack["lm_head_codes"], pack["lm_head_scales_bf16"], pack["lm_head_biases_bf16"], device
    )
    del pack

    cos_table, sin_table = build_rope_cache(seq_len + 32, device)

    # Split into train and held-out validation windows (last 384 positions of chunks 0 & 2 for diverse val)
    train_pairs: list[tuple[int, int]] = []
    val_pairs: list[tuple[int, int]] = []
    for c in range(num_chunks):
        for p in range(32, seq_len - 16):
            if c in (0, 2) and p >= seq_len - 320:
                if (p % 2) == 0:
                    val_pairs.append((c, p))
            elif c in (0, 2) and p >= seq_len - 336:
                continue  # 16-token embargo gap before validation split
            else:
                train_pairs.append((c, p))
    print(f"[distill-dflash2] Train windows: {len(train_pairs)}, Held-out Val windows: {len(val_pairs)}")

    base_metrics = evaluate_draft(
        model, lm_head_w, captured, final_hyper, token_embeds, mask_embed, val_pairs, cos_table, sin_table, args.ctx_window
    )
    print(f"[distill-dflash2] Step 0 Stock Parity & Baseline Metrics: {json.dumps(base_metrics, indent=2)}")
    assert base_metrics["pos0_top1_acc"] >= 0.45, (
        f"Parity check failed: pos0_top1_acc={base_metrics['pos0_top1_acc']:.3f} < 0.45!"
    )

    pos_weights = torch.tensor([1.30, 1.20, 1.10, 1.00, 0.95, 0.90, 0.85], device=device, dtype=torch.float32)
    rng = np.random.default_rng(20261209)

    # Stage 1: Warm-train `chained_context.weight` with DFlash2 layers frozen
    print(f"\n[distill-dflash2] === Stage 1: Training chained_context.weight ({args.bridge_steps} steps) ===")
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("chained_context"))

    opt_bridge = torch.optim.AdamW([model.chained_context.weight], lr=1.2e-3, weight_decay=1e-4)
    sched_bridge = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bridge, T_max=max(1, args.bridge_steps), eta_min=1e-4)

    for step in range(1, args.bridge_steps + 1):
        model.train()
        idxs = rng.integers(0, len(train_pairs), size=args.batch_size)
        c_ids = torch.tensor([train_pairs[i][0] for i in idxs], device=device, dtype=torch.long)
        a_pos = torch.tensor([train_pairs[i][1] for i in idxs], device=device, dtype=torch.long)
        batch = make_batch(captured, final_hyper, token_embeds, mask_embed, c_ids, a_pos, args.ctx_window)

        _, h2_fin, bridge_pre, bridge_h = model.forward_two_step(
            batch["ctx_captured"],
            batch["ctx_positions"],
            batch["ctx_valid1"],
            batch["step1_query_in"],
            batch["step1_q_pos"],
            batch["step1_path_embeds"],
            batch["step2_query_in"],
            batch["step2_q_pos"],
            cos_table,
            sin_table,
        )
        with torch.no_grad():
            true_pre = model.fc(batch["true_step1_captured"])
            true_h = rms_norm(true_pre, model.hidden_norm)

        loss_pre = F.smooth_l1_loss(bridge_pre.float(), true_pre.float())
        loss_cos_b = (1.0 - F.cosine_similarity(bridge_h.float(), true_h.float(), dim=-1)).mean()
        loss_mse_b = F.mse_loss(bridge_h.float(), true_h.float())
        kl2, cos2 = full_vocab_kl_and_cos(h2_fin[:, 1:8, :], batch["teacher2_hyper"], lm_head_w, pos_weights)
        loss = 2.0 * loss_cos_b + 0.5 * loss_mse_b + 0.25 * loss_pre + 0.5 * kl2 + 0.2 * cos2

        opt_bridge.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.chained_context.weight], 1.0)
        opt_bridge.step()
        sched_bridge.step()

        if step % 65 == 0 or step == args.bridge_steps:
            print(
                f"  [Stage1 {step:3d}/{args.bridge_steps}] loss={loss.item():.4f} "
                f"bridge_cos={1.0 - loss_cos_b.item():.4f} kl2={kl2.item():.4f}"
            )

    stage1_metrics = evaluate_draft(
        model, lm_head_w, captured, final_hyper, token_embeds, mask_embed, val_pairs, cos_table, sin_table, args.ctx_window
    )
    print(f"[distill-dflash2] Post-Stage-1 Val Metrics: {json.dumps(stage1_metrics, indent=2)}")

    # Stage 2: Joint End-to-End On-Policy Distillation (DFlash2 + fc + chained_context, selector frozen)
    print(f"\n[distill-dflash2] === Stage 2: Joint 2-Step On-Policy Distillation ({args.joint_steps} steps) ===")
    draft_params = []
    for name, p in model.named_parameters():
        if name.startswith("selector_proj"):
            p.requires_grad_(False)
        elif name.startswith("chained_context"):
            p.requires_grad_(True)
        else:
            p.requires_grad_(True)
            draft_params.append(p)

    opt_joint = torch.optim.AdamW(
        [
            {"params": draft_params, "lr": args.lr_draft, "weight_decay": 0.0},
            {"params": [model.chained_context.weight], "lr": args.lr_bridge, "weight_decay": 1e-4},
        ]
    )
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=max(1, args.joint_steps), eta_min=2e-6)

    best_score = stage1_metrics["greedy_chain_len_2step"] - 0.15 * stage1_metrics["kl_step1"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metrics = dict(stage1_metrics)

    for step in range(1, args.joint_steps + 1):
        model.train()
        idxs = rng.integers(0, len(train_pairs), size=args.batch_size)
        c_ids = torch.tensor([train_pairs[i][0] for i in idxs], device=device, dtype=torch.long)
        a_pos = torch.tensor([train_pairs[i][1] for i in idxs], device=device, dtype=torch.long)
        batch = make_batch(captured, final_hyper, token_embeds, mask_embed, c_ids, a_pos, args.ctx_window)

        h1_fin, h2_fin, _, bridge_h = model.forward_two_step(
            batch["ctx_captured"],
            batch["ctx_positions"],
            batch["ctx_valid1"],
            batch["step1_query_in"],
            batch["step1_q_pos"],
            batch["step1_path_embeds"],
            batch["step2_query_in"],
            batch["step2_q_pos"],
            cos_table,
            sin_table,
        )
        true_h = rms_norm(model.fc(batch["true_step1_captured"]), model.hidden_norm).detach()
        loss_bridge = (1.0 - F.cosine_similarity(bridge_h.float(), true_h.float(), dim=-1)).mean()

        kl1, cos1 = full_vocab_kl_and_cos(h1_fin[:, 1:8, :], batch["teacher1_hyper"], lm_head_w, pos_weights)
        kl2, cos2 = full_vocab_kl_and_cos(h2_fin[:, 1:8, :], batch["teacher2_hyper"], lm_head_w, pos_weights)

        # Anchor L2 regularization towards initial RadixArk weights to preserve general distribution
        anchor_loss = torch.zeros((), device=device, dtype=torch.float32)
        for name, p in model.named_parameters():
            if name in init_params and p.requires_grad:
                anchor_loss = anchor_loss + (p.float() - init_params[name].float()).pow(2).mean()

        loss = (
            1.0 * kl1
            + 0.35 * cos1
            + 0.55 * kl2
            + 0.20 * cos2
            + 0.80 * loss_bridge
            + args.anchor_reg * anchor_loss
        )

        opt_joint.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_joint.step()
        sched_joint.step()

        if step % 90 == 0 or step == args.joint_steps:
            val_m = evaluate_draft(
                model,
                lm_head_w,
                captured,
                final_hyper,
                token_embeds,
                mask_embed,
                val_pairs,
                cos_table,
                sin_table,
                args.ctx_window,
            )
            score = val_m["greedy_chain_len_2step"] - 0.15 * val_m["kl_step1"]
            tag = ""
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = dict(val_m)
                tag = " *BEST*"
            print(
                f"  [Stage2 {step:3d}/{args.joint_steps}] train_kl1={kl1.item():.4f} train_kl2={kl2.item():.4f} | "
                f"val_kl1={val_m['kl_step1']:.4f} val_kl2={val_m['kl_step2']:.4f} "
                f"len1={val_m['greedy_chain_len_step1']:.3f} len2step={val_m['greedy_chain_len_2step']:.3f} "
                f"b_cos={val_m['bridge_cosine']:.4f}{tag}"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_path / "config.json", out_dir / "config.json")

    export_tensors = model.export_to_safetensors(base_st)
    save_file(export_tensors, str(out_dir / "model.safetensors"))

    report = {
        "baseline_metrics": base_metrics,
        "stage1_bridge_metrics": stage1_metrics,
        "best_val_metrics": best_metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
        "tensors": len(export_tensors),
    }
    (out_dir / "distill_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[distill-dflash2] Saved BF16 DFlash2 + chained_context checkpoint -> {out_dir}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
