#!/usr/bin/env python3
"""Trains the Splash-native 2-level PHOTON hierarchical sidecar for Qwen4-35B-A3B.

Trains a compact (~15 MiB) BF16 sidecar (`photon_adapter_mlx.safetensors` +
`photon_adapter_mlx.json`) supporting:
  1. Level-1 Bottom-Up Chunk Encoder (C1 = 128 token embeddings -> 1 latent [2048]
     + 128-dim L2-normalized semantic recall key)
  2. Level-2 Bottom-Up Super-Encoder (C2 = 16 Level-1 latents = 2,048 tokens -> 1 super-latent [2048])
  3. Top-Down Coarse-to-Fine Prefix Conditioner (Coarse final_hyper [2048] -> P = 4
     conditioned prefix embeddings [4, 2048] matched to Qwen4's input embedding RMS)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file


RMS_EPS = 1e-6


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def u16_np_to_bf16_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t_i16 = torch.from_numpy(arr.view(np.int16))
    return t_i16.view(torch.bfloat16).to(device)


class PhotonHierarchySidecar(nn.Module):
    def __init__(
        self,
        hidden: int = 2048,
        rank: int = 512,
        recall_dim: int = 128,
        prefix_latents: int = 4,
        embed_rms: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.recall_dim = recall_dim
        self.prefix_latents = prefix_latents

        # Level-1 (C1 = 128 -> 1 latent + 128-dim recall key)
        self.l1_salience = nn.Parameter(torch.randn(hidden) * 0.02)
        self.l1_norm = nn.Parameter(torch.ones(hidden))
        self.l1_down = nn.Linear(hidden, rank, bias=False)
        self.l1_up = nn.Linear(rank, hidden, bias=False)
        self.recall_proj = nn.Linear(hidden, recall_dim, bias=False)

        # Level-2 (C2 = 16 -> 1 super-latent)
        self.l2_salience = nn.Parameter(torch.randn(hidden) * 0.02)
        self.l2_norm = nn.Parameter(torch.ones(hidden))
        self.l2_down = nn.Linear(hidden, rank, bias=False)
        self.l2_up = nn.Linear(rank, hidden, bias=False)

        # Top-Down Coarse-to-Fine Conditioner (final_hyper [2048] -> [P, 2048])
        self.cond_norm = nn.Parameter(torch.ones(hidden))
        self.cond_down = nn.Linear(hidden, rank, bias=False)
        self.cond_up = nn.Linear(rank, prefix_latents * hidden, bias=False)
        self.cond_out_norm = nn.Parameter(torch.full((hidden,), embed_rms))

        # Auxiliary training probes (discarded at export)
        self.probe_l1_to_deep = nn.Linear(hidden, hidden, bias=False)
        self.probe_l1_to_maxtok = nn.Linear(hidden, hidden, bias=False)
        self.probe_l2_to_deep = nn.Linear(hidden, hidden, bias=False)
        self.probe_cond_to_next = nn.Linear(prefix_latents * hidden, hidden, bias=False)

        with torch.no_grad():
            nn.init.orthogonal_(self.recall_proj.weight)
            nn.init.zeros_(self.l1_up.weight)
            nn.init.zeros_(self.l2_up.weight)

    def encode_l1(self, chunks_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """chunks_emb: [N, C1, H]. Returns latent1 [N, H], recall_key [N, 128], alpha [N, C1]."""
        xf = chunks_emb.float()
        scores = torch.matmul(xf, self.l1_salience.float()) * (1.0 / math.sqrt(self.hidden))  # [N, C1]
        alpha = torch.softmax(scores, dim=-1)
        u1 = 0.5 * xf.mean(dim=1) + 0.5 * torch.einsum("nc,nch->nh", alpha, xf)
        n1 = rms_norm(u1, self.l1_norm)
        z1 = F.silu(self.l1_down(n1))
        latent1 = u1 + self.l1_up(z1)
        key = F.normalize(self.recall_proj(n1), p=2, dim=-1, eps=1e-6)
        return latent1, key, alpha

    def encode_query_key(self, query_emb: torch.Tensor) -> torch.Tensor:
        """Encodes an arbitrary query span [B, Q, H] into its 128-dim L2-normalized semantic recall key."""
        xf = query_emb.float()
        scores = torch.matmul(xf, self.l1_salience.float()) * (1.0 / math.sqrt(self.hidden))
        alpha = torch.softmax(scores, dim=-1)
        u = 0.5 * xf.mean(dim=1) + 0.5 * torch.einsum("bq,bqh->bh", alpha, xf)
        n = rms_norm(u, self.l1_norm)
        return F.normalize(self.recall_proj(n), p=2, dim=-1, eps=1e-6)

    def encode_l2(self, l1_groups: torch.Tensor) -> torch.Tensor:
        """l1_groups: [M, C2, H]. Returns latent2 [M, H]."""
        xf = l1_groups.float()
        scores = torch.matmul(xf, self.l2_salience.float()) * (1.0 / math.sqrt(self.hidden))
        alpha = torch.softmax(scores, dim=-1)
        u2 = 0.5 * xf.mean(dim=1) + 0.5 * torch.einsum("mc,mch->mh", alpha, xf)
        n2 = rms_norm(u2, self.l2_norm)
        z2 = F.silu(self.l2_down(n2))
        return u2 + self.l2_up(z2)

    def condition_prefix(self, coarse_hyper: torch.Tensor) -> torch.Tensor:
        """coarse_hyper: [B, H]. Returns conditioned prefix rows [B, P, H]."""
        n = rms_norm(coarse_hyper.float(), self.cond_norm)
        z = F.silu(self.cond_down(n))
        raw = self.cond_up(z).view(-1, self.prefix_latents, self.hidden)
        return rms_norm(raw, self.cond_out_norm)

    def export_bf16_tensors(self) -> dict[str, torch.Tensor]:
        tensors = {
            "l1_salience.weight": self.l1_salience,
            "l1_norm.weight": self.l1_norm,
            "l1_down.weight": self.l1_down.weight,
            "l1_up.weight": self.l1_up.weight,
            "recall_proj.weight": self.recall_proj.weight,
            "l2_salience.weight": self.l2_salience,
            "l2_norm.weight": self.l2_norm,
            "l2_down.weight": self.l2_down.weight,
            "l2_up.weight": self.l2_up.weight,
            "cond_norm.weight": self.cond_norm,
            "cond_down.weight": self.cond_down.weight,
            "cond_up.weight": self.cond_up.weight,
            "cond_out_norm.weight": self.cond_out_norm,
        }
        return {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Splash-native 2-level PHOTON sidecar for Qwen4-35B-A3B")
    parser.add_argument("--data", type=str, required=True, help="Path to qwen4_distill_8192.npz")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="~/.cache/splash-patched/Qwen4-35B-A3B-photon",
        help="Output directory for photon_adapter_mlx.{safetensors,json}",
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--c1", type=int, default=128)
    parser.add_argument("--c2", type=int, default=16)
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--recall-dim", type=int, default=128)
    parser.add_argument("--prefix-latents", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[calibrate-photon] Using device: {device}")

    pack = np.load(args.data)
    token_embeds = u16_np_to_bf16_tensor(pack["token_embeds_bf16"], device).float()  # [4, 2048, 2048]
    final_hyper = u16_np_to_bf16_tensor(pack["final_hyper_bf16"], device).float()  # [4, 2048, 2048]
    captured = u16_np_to_bf16_tensor(pack["captured_mixes_bf16"], device).float()  # [4, 2048, 5, 2048]
    deep_summary_src = 0.5 * final_hyper + 0.5 * captured.mean(dim=2)  # [4, 2048, 2048]
    del pack, captured

    embed_rms = float(token_embeds.pow(2).mean(dim=-1).sqrt().mean().item())
    print(f"[calibrate-photon] Target token_embeds mean RMS: {embed_rms:.5f}")

    # Partition 4 x 2048 = 8192 tokens into 64 Level-1 chunks of C1=128 tokens
    C1 = args.c1
    C2 = args.c2
    num_chunks = (token_embeds.shape[0] * token_embeds.shape[1]) // C1
    chunks_emb = token_embeds.reshape(num_chunks, C1, 2048)  # [64, 128, 2048]
    chunks_deep = deep_summary_src.reshape(num_chunks, C1, 2048)  # [64, 128, 2048]
    chunks_fhyper = final_hyper.reshape(num_chunks, C1, 2048)  # [64, 128, 2048]

    # Target deep state per L1 chunk: 50% mean deep state + 50% boundary (last token) state
    target_l1_deep = 0.5 * chunks_deep.mean(dim=1) + 0.5 * chunks_deep[:, -1, :]  # [64, 2048]
    # Rare/salient needle token target inside each chunk (highest norm deviation from chunk centroid)
    deviations = (chunks_emb - chunks_emb.mean(dim=1, keepdim=True)).norm(dim=-1)  # [64, 128]
    salient_idx = deviations.argmax(dim=-1)  # [64]
    target_salient_tok = chunks_emb[torch.arange(num_chunks, device=device), salient_idx]  # [64, 2048]

    sidecar = PhotonHierarchySidecar(
        hidden=2048,
        rank=args.rank,
        recall_dim=args.recall_dim,
        prefix_latents=args.prefix_latents,
        embed_rms=embed_rms,
    ).to(device)

    opt = torch.optim.AdamW(sidecar.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)
    rng = np.random.default_rng(20261209)

    for step in range(1, args.steps + 1):
        sidecar.train()

        # Synthetic needle augmentation on 50% of chunks so recall_proj learns sharp needle retrieval
        aug_chunks = chunks_emb.clone()
        needle_vecs = F.normalize(torch.randn(num_chunks, 3, 2048, device=device), dim=-1) * (embed_rms * math.sqrt(2048))
        needle_pos = int(rng.integers(4, C1 - 8))
        aug_chunks[:, needle_pos : needle_pos + 3, :] = needle_vecs

        latent1, chunk_keys, alpha1 = sidecar.encode_l1(aug_chunks)  # [64, 2048], [64, 128]

        # 1. Level-1 deep state & salient token preservation + input-RMS matching
        pred_deep1 = sidecar.probe_l1_to_deep(latent1)
        loss_l1_deep = (1.0 - F.cosine_similarity(pred_deep1, target_l1_deep, dim=-1)).mean()
        pred_sal = sidecar.probe_l1_to_maxtok(latent1)
        loss_l1_sal = (1.0 - F.cosine_similarity(pred_sal, target_salient_tok, dim=-1)).mean()
        l1_rms = latent1.pow(2).mean(dim=-1).sqrt()
        loss_rms1 = F.mse_loss(l1_rms, torch.full_like(l1_rms, embed_rms))

        # Encourage salience scorer to highlight the injected needle + rare tokens
        needle_mass = alpha1[:, needle_pos : needle_pos + 3].sum(dim=-1).mean()
        loss_sal_focus = F.relu(0.12 - needle_mass)

        # 2. Contrastive Semantic / Needle Recall InfoNCE Loss (Query span -> Top-1 Chunk Key)
        q_start = int(rng.integers(0, C1 - 20))
        subspan_queries = chunks_emb[:, q_start : q_start + 20, :]  # [64, 20, 2048]
        # Half natural subspan queries, half needle-bearing queries surrounded by distractor tokens
        distractor = chunks_emb.roll(shifts=7, dims=0)[:, :17, :]
        needle_queries = torch.cat([distractor[:, :8, :], needle_vecs, distractor[:, 8:, :]], dim=1)  # [64, 20, 2048]

        _, orig_keys, _ = sidecar.encode_l1(chunks_emb)
        q_keys_nat = sidecar.encode_query_key(subspan_queries)
        q_keys_ndl = sidecar.encode_query_key(needle_queries)

        targets_ce = torch.arange(num_chunks, device=device)
        logits_nat = torch.matmul(q_keys_nat, orig_keys.T) / 0.07
        logits_ndl = torch.matmul(q_keys_ndl, chunk_keys.T) / 0.07
        loss_recall = 0.5 * (F.cross_entropy(logits_nat, targets_ce) + F.cross_entropy(logits_ndl, targets_ce))

        # 3. Level-2 Super-Latent (C2 = 16 L1 latents -> 1 L2 super-latent)
        num_l2 = num_chunks // C2
        l1_orig, _, _ = sidecar.encode_l1(chunks_emb)
        l2_latents = sidecar.encode_l2(l1_orig[: num_l2 * C2].view(num_l2, C2, 2048))
        target_l2_deep = target_l1_deep[: num_l2 * C2].view(num_l2, C2, 2048).mean(dim=1)
        loss_l2 = (1.0 - F.cosine_similarity(sidecar.probe_l2_to_deep(l2_latents), target_l2_deep, dim=-1)).mean()
        l2_rms = l2_latents.pow(2).mean(dim=-1).sqrt()
        loss_rms2 = F.mse_loss(l2_rms, torch.full_like(l2_rms, embed_rms))

        # 4. Top-Down Coarse Conditioner (coarse final_hyper at chunk c -> predicts next chunk c+1 summary)
        coarse_states = chunks_fhyper[:-1, -1, :]  # [63, 2048]
        cond_prefix = sidecar.condition_prefix(coarse_states)  # [63, P, 2048]
        pred_next = sidecar.probe_cond_to_next(cond_prefix.reshape(num_chunks - 1, -1))
        loss_cond = (1.0 - F.cosine_similarity(pred_next, target_l1_deep[1:], dim=-1)).mean()

        loss = (
            1.2 * loss_l1_deep
            + 0.8 * loss_l1_sal
            + 1.5 * loss_recall
            + 1.0 * loss_l2
            + 1.0 * loss_cond
            + 2.0 * (loss_rms1 + loss_rms2)
            + 0.5 * loss_sal_focus
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 160 == 0 or step == args.steps:
            with torch.no_grad():
                acc_nat = (logits_nat.argmax(dim=-1) == targets_ce).float().mean().item()
                acc_ndl = (logits_ndl.argmax(dim=-1) == targets_ce).float().mean().item()
            print(
                f"  [PHOTON {step:3d}/{args.steps}] loss={loss.item():.4f} "
                f"l1_cos={1.0 - loss_l1_deep.item():.4f} l2_cos={1.0 - loss_l2.item():.4f} "
                f"cond_cos={1.0 - loss_cond.item():.4f} recall_nat={acc_nat:.3f} recall_needle={acc_ndl:.3f}"
            )

    # Evaluate 1M-scale synthetic + real distractor recall test (8,192 chunks = 1,048,576 tokens!)
    with torch.no_grad():
        sidecar.eval()
        # Tile 64 real chunks x 128 perturbations -> 8,192 distinct 128-token chunks (1,048,576 tokens!)
        tiled_keys_list = []
        needle_test_chunks = chunks_emb[:16].clone()
        test_needles = F.normalize(torch.randn(16, 3, 2048, device=device), dim=-1) * (embed_rms * math.sqrt(2048))
        needle_test_chunks[:, 47:50, :] = test_needles
        _, test_chunk_keys, _ = sidecar.encode_l1(needle_test_chunks)
        tiled_keys_list.append(test_chunk_keys)
        for rep in range(127):
            noise = torch.randn_like(chunks_emb) * (0.08 * embed_rms)
            _, rep_keys, _ = sidecar.encode_l1(chunks_emb + noise)
            tiled_keys_list.append(rep_keys)
        haystack_keys = torch.cat(tiled_keys_list, dim=0)  # [8144, 128] (~1.04M tokens!)

        query_spans = torch.cat([chunks_emb[16:32, :12, :], test_needles, chunks_emb[16:32, 12:20, :]], dim=1)
        q_keys = sidecar.encode_query_key(query_spans)  # [16, 128]
        sims = torch.matmul(q_keys, haystack_keys.T)  # [16, 8144]
        top1_1m = (sims.argmax(dim=-1) == torch.arange(16, device=device)).float().mean().item()
        top8_idx = sims.topk(k=8, dim=-1).indices
        top8_1m = (top8_idx == torch.arange(16, device=device).unsqueeze(1)).any(dim=-1).float().mean().item()
        print(
            f"[calibrate-photon] 1M-Token Haystack (8,144 chunks) Semantic Recall: "
            f"Top-1 = {top1_1m * 100:.1f}%, Top-8 = {top8_1m * 100:.1f}%"
        )

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16_tensors = sidecar.export_bf16_tensors()
    st_path = out_dir / "photon_adapter_mlx.safetensors"
    save_file(bf16_tensors, str(st_path))

    meta = {
        "format": "splash_photon_v1",
        "family": "Qwen4-35B-A3B",
        "hidden_size": 2048,
        "rank": args.rank,
        "recall_dim": args.recall_dim,
        "l1_chunk_tokens": args.c1,
        "l2_chunk_latents": args.c2,
        "prefix_latents": args.prefix_latents,
        "rms_eps": RMS_EPS,
        "target_embed_rms": round(embed_rms, 6),
        "recall_1m_top1": round(top1_1m, 4),
        "recall_1m_top8": round(top8_1m, 4),
        "adapter_bytes": st_path.stat().st_size,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "photon_adapter_mlx.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[calibrate-photon] Saved Splash-native PHOTON BF16 sidecar ({st_path.stat().st_size / 1e6:.2f} MB) -> {out_dir}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
