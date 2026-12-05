#!/usr/bin/env python3
"""Build a 16 KiB-aligned prepacked contiguous MoE expert file (SPACK001)
for MLX 4-bit affine (af4g64) models such as mlx-community/Qwen4-35B-A3B-4bit.

Each expert (block, expert) is pre-repacked into Splash's exact MDGG0001 GPU
slot plane layout:
  [gate.plane0 | gate.meta | up.plane0 | up.meta | down.plane0 | down.meta]
For Qwen4-35B-A3B-4bit (af4g64, hidden=2048, moe_intermediate=512):
  - Every projection's plane0 is 512 KiB (32 x 16 KiB pages)
  - Every projection's meta   is  64 KiB ( 4 x 16 KiB pages)
  - Total per expert          is 1,728 KiB (1,769,472 B = 108 x 16 KiB pages)

This turns 9 random pread() calls + GPU repack per missed expert into 1 single
16 KiB-aligned direct-to-slot preadv() DMA at ~5.4 GB/s with 0 ms GPU repack.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


DEFAULT_SOURCE_GLOB = "~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*"
DEFAULT_OUTPUT_PATH = "~/.cache/splash-patched/Qwen4-35B-A3B-4bit-experts.spack"

MAGIC = b"SPACK001"
VERSION = 1
HEADER_BYTES = 16384  # 16 KiB macOS host page
GGUF_FMT_AF4G64 = 26
QUANT_TILE_ROWS = 64

FNV1A_OFFSET = 14695981039346656037
FNV1A_PRIME = 1099511628211
FNV1A_MASK = (1 << 64) - 1


def fnv1a_update(h: int, data: bytes) -> int:
    for b in data:
        h ^= b
        h = (h * FNV1A_PRIME) & FNV1A_MASK
    return h


def align_up(value: int, alignment: int = HEADER_BYTES) -> int:
    return (value + alignment - 1) // alignment * alignment


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def repack_af4g64_projection(
    codes_u32: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bit-exact MDGG0001 repack for a batch of experts of one projection.

    Inputs:
      codes_u32:  [E, N, K//8] uint32
      scales_u16: [E, N, K//64] uint16 (BF16)
      biases_u16: [E, N, K//64] uint16 (BF16)
    Returns:
      plane0: [E, N//64, K//32, 64, 4] uint32 (contiguous)
      meta:   [E, N//64, K//64, 64]    uint32 (contiguous)
    """
    E, N, k_words = codes_u32.shape
    K = k_words * 8
    G = K // 32
    blocks = G // 2
    if N % QUANT_TILE_ROWS != 0 or K % 64 != 0:
        raise ValueError(f"Unsupported af4g64 shape [{N}, {K}]")

    h = codes_u32.view(np.uint16).reshape(E, N, G, 8).astype(np.uint32)
    h_lo = h[:, :, :, 0:4]
    h_hi = h[:, :, :, 4:8]

    def pair_pack(x: np.ndarray) -> np.ndarray:
        return (x & 0xF) | ((x & 0xF00) >> 4) | ((x & 0xF0) << 12) | ((x & 0xF000) << 8)

    words = (pair_pack(h_lo) | (pair_pack(h_hi) << 8)).astype(np.uint32)
    plane0 = np.ascontiguousarray(
        words.reshape(E, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, G, 4).transpose(0, 1, 3, 2, 4)
    )
    m = scales_u16.astype(np.uint32) | (biases_u16.astype(np.uint32) << 16)
    meta = np.ascontiguousarray(
        m.reshape(E, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, blocks).transpose(0, 1, 3, 2)
    )
    return plane0, meta


def ref_repack_single_af4g64(
    codes_u32: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray
) -> tuple[bytes, bytes]:
    """Literal reference matching runtime/metal/kernels/shared/gguf_repack.metal."""
    N, k_words = codes_u32.shape
    K = k_words * 8
    G = K // 32
    blocks = G // 2
    codes_b = codes_u32.view(np.uint8).reshape(N, K // 2)
    out0 = np.zeros((N // 64, G, 64, 4), dtype=np.uint32)
    meta = np.zeros((N // 64, blocks, 64), dtype=np.uint32)
    for n in range(N):
        tn, rn = n // 64, n % 64
        for g in range(G):
            b, j = g // 2, g % 2
            blk = codes_b[n, b * 32 : (b + 1) * 32]
            lo = [0] * 32
            for e in range(32):
                at = (32 * j + e) * 4
                code = (int(blk[at // 8]) >> (at % 8)) & 0xF
                slot = 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)
                lo[slot] = code
            for c in range(4):
                w = 0
                for i in range(8):
                    w |= lo[8 * c + i] << ((i & 1) * 16 + 4 * (i >> 1))
                out0[tn, g, rn, c] = w
            if j == 0:
                meta[tn, b, rn] = int(scales_u16[n, b]) | (int(biases_u16[n, b]) << 16)
    return out0.tobytes(), meta.tobytes()


def resolve_source_dir(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise SystemExit(f"error: source directory does not exist: {p}")
        return p
    matches = sorted(glob.glob(os.path.expanduser(DEFAULT_SOURCE_GLOB)))
    if not matches:
        raise SystemExit(f"error: no Qwen4 snapshot found matching {DEFAULT_SOURCE_GLOB}")
    return Path(matches[-1]).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None, help="Source MLX model snapshot directory")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output .spack file path")
    parser.add_argument("--workers", type=int, default=4, help="Parallel layer repack threads (default: 4)")
    parser.add_argument("--verify-sample", action="store_true", default=True, help="Verify block 0 expert 0 against bit-by-bit reference")
    args = parser.parse_args()

    source_dir = resolve_source_dir(args.source)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    quant = cfg.get("quantization") or tc.get("quantization") or {}
    if quant.get("bits") != 4 or quant.get("group_size") != 64 or quant.get("mode", "affine") != "affine":
        raise SystemExit(f"error: unsupported quantization (expected affine 4-bit g64): {quant}")

    num_layers = int(tc["num_hidden_layers"])
    num_experts = int(tc["num_experts"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])

    idx = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    proj_names = ("gate_proj", "up_proj", "down_proj")
    rows = (moe_inter, moe_inter, hidden)
    cols = (hidden, hidden, moe_inter)

    # Cache safetensors headers by shard filename
    shard_headers: dict[str, tuple[Path, int, dict]] = {}

    def get_tensor_loc(key: str) -> tuple[Path, int, int, list[int], str]:
        shard_name = idx[key]
        if shard_name not in shard_headers:
            sp = (source_dir / shard_name).resolve()
            off, hdr = read_safetensors_header(sp)
            shard_headers[shard_name] = (sp, off, hdr)
        sp, off, hdr = shard_headers[shard_name]
        info = hdr[key]
        s, e = info["data_offsets"]
        return sp, off + s, e - s, info["shape"], info["dtype"]

    # Plane sizes & offsets within one expert record
    planes = [[0, 0, 0] for _ in range(3)]
    plane_offsets = [[0, 0, 0] for _ in range(3)]
    cursor = 0
    for z in range(3):
        p0 = rows[z] * (cols[z] // 2)
        p1 = 0
        meta = rows[z] * (cols[z] // 64) * 4
        planes[z] = [p0, p1, meta]
        plane_offsets[z][0] = cursor
        cursor += p0
        plane_offsets[z][1] = 0
        plane_offsets[z][2] = cursor
        cursor += meta

    record_stride = align_up(cursor, HEADER_BYTES)
    total_records = num_layers * num_experts
    total_file_bytes = HEADER_BYTES + total_records * record_stride

    print(f"Source:        {source_dir}")
    print(f"Output:        {output_path}")
    print(f"Geometry:      {num_layers} blocks x {num_experts} experts, hidden={hidden}, inter={moe_inter}, af4g64")
    print(f"Record layout: payload={cursor} B, stride={record_stride} B ({record_stride // 1024} KiB = {record_stride // HEADER_BYTES} pages)")
    print(f"Total size:    {total_file_bytes / (1024**3):.2f} GiB ({total_file_bytes / 1e9:.2f} GB)")

    # Compute sampleFnv64 identically to ExpertStore.cpp:
    # For block in (0, num_layers - 1), z in (0, 1, 2), suffix in (weight, scales, biases):
    # hash first min(4096, expert0_plane_bytes) bytes of expert 0.
    sample_h = FNV1A_OFFSET
    for block in (0, num_layers - 1):
        for z, pname in enumerate(proj_names):
            for suffix in ("weight", "scales", "biases"):
                key = f"model.layers.{block}.mlp.switch_mlp.{pname}.{suffix}"
                sp, abs_off, nbytes, shape, _ = get_tensor_loc(key)
                expert_bytes = nbytes // num_experts
                take = min(4096, expert_bytes)
                with sp.open("rb") as f:
                    f.seek(abs_off)
                    sample_h = fnv1a_update(sample_h, f.read(take))
    print(f"Sample FNV-64: 0x{sample_h:016x}")

    # Pack 16 KiB header
    # struct ExpertPackHeader:
    #   char magic[8]
    #   uint32 version, blocks, expertsPerBlock, reserved
    #   uint64 dataOffset, recordStride, fileBytes
    #   uint32 formats[3], reservedFmt
    #   uint64 rows[3], columns[3]
    #   uint64 planes[3][3], planeOffsets[3][3]
    #   uint64 sampleFnv64
    hdr_struct = struct.pack(
        "<8sIIIIQQQIIII3Q3Q9Q9QQ",
        MAGIC,
        VERSION,
        num_layers,
        num_experts,
        0,
        HEADER_BYTES,
        record_stride,
        total_file_bytes,
        GGUF_FMT_AF4G64,
        GGUF_FMT_AF4G64,
        GGUF_FMT_AF4G64,
        0,
        *rows,
        *cols,
        *[planes[z][p] for z in range(3) for p in range(3)],
        *[plane_offsets[z][p] for z in range(3) for p in range(3)],
        sample_h,
    )
    assert len(hdr_struct) <= HEADER_BYTES
    header_page = hdr_struct + b"\x00" * (HEADER_BYTES - len(hdr_struct))

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.perf_counter()

    def build_layer(block: int) -> tuple[int, bytearray]:
        # Load all 3 projections of all 256 experts for this block
        out_block = bytearray(num_experts * record_stride)
        mv = memoryview(out_block)
        for z, pname in enumerate(proj_names):
            def load_arr(suffix: str, dtype: np.dtype) -> np.ndarray:
                key = f"model.layers.{block}.mlp.switch_mlp.{pname}.{suffix}"
                sp, abs_off, nbytes, shape, _ = get_tensor_loc(key)
                with sp.open("rb") as f:
                    f.seek(abs_off)
                    raw = f.read(nbytes)
                return np.frombuffer(raw, dtype=dtype).reshape(shape)

            w = load_arr("weight", np.dtype("<u4"))
            s = load_arr("scales", np.dtype("<u2"))
            b = load_arr("biases", np.dtype("<u2"))
            p0, meta = repack_af4g64_projection(w, s, b)

            if args.verify_sample and block == 0 and z == 0:
                ref_p0, ref_meta = ref_repack_single_af4g64(w[0], s[0], b[0])
                if p0[0].tobytes() != ref_p0 or meta[0].tobytes() != ref_meta:
                    raise RuntimeError("Bitwise self-check FAILED on block 0 gate_proj expert 0!")

            p0_bytes = p0.view(np.uint8).reshape(num_experts, planes[z][0])
            meta_bytes = meta.view(np.uint8).reshape(num_experts, planes[z][2])
            off0 = plane_offsets[z][0]
            off2 = plane_offsets[z][2]
            sz0 = planes[z][0]
            sz2 = planes[z][2]
            for e in range(num_experts):
                rec = e * record_stride
                mv[rec + off0 : rec + off0 + sz0] = p0_bytes[e]
                mv[rec + off2 : rec + off2 + sz2] = meta_bytes[e]
        return block, out_block

    with tmp_path.open("wb") as out_f:
        out_f.write(header_page)
        # Process in small batches of workers to bound peak RAM (~4 blocks x 440 MiB = ~1.8 GiB)
        batch_size = max(1, min(args.workers, 4))
        with ThreadPoolExecutor(max_workers=batch_size) as ex:
            for start in range(0, num_layers, batch_size):
                end = min(num_layers, start + batch_size)
                results = list(ex.map(build_layer, range(start, end)))
                for block, buf in results:
                    out_f.write(buf)
                elapsed = time.perf_counter() - t0
                written_gb = (HEADER_BYTES + end * num_experts * record_stride) / 1e9
                print(
                    f"  packed layers 0..{end - 1:2d}/{num_layers} "
                    f"({written_gb:5.2f} / {total_file_bytes / 1e9:.2f} GB, {written_gb / elapsed:.2f} GB/s)",
                    flush=True,
                )

    actual_size = tmp_path.stat().st_size
    if actual_size != total_file_bytes:
        tmp_path.unlink()
        raise RuntimeError(f"Output size mismatch: got {actual_size}, expected {total_file_bytes}")

    os.replace(tmp_path, output_path)
    dt = time.perf_counter() - t0
    print(f"Done in {dt:.1f}s: {output_path} ({actual_size / 1e9:.2f} GB, bit-exact reference check PASS)")


if __name__ == "__main__":
    main()
