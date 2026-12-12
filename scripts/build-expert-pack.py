#!/usr/bin/env python3
"""Build a 16 KiB-aligned prepacked contiguous MoE expert file (SPACK001 / SPACK002)
for MLX affine models (af2g64, af2g128, af3g64, af3g128, af4g64, af4g128).

- Uniform 4-bit `af4g64` models emit `SPACK001` (v1) for 100% backward compatibility.
- Mixed-precision or 2/3-bit models (such as `Qwen4-35B-A3B-mixed-zh-ban`) emit
  `SPACK002` (v2), storing per-block offsets, strides, formats, and plane layouts
  so `ExpertStore` performs 16 KiB-aligned direct-to-slot `preadv()` DMA with
  0 ms GPU repack across mixed 2-bit and 3-bit layers.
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

MAGIC_V1 = b"SPACK001"
MAGIC_V2 = b"SPACK002"
HEADER_BYTES = 16384  # 16 KiB macOS host page
QUANT_TILE_ROWS = 64

# Format IDs matching runtime/metal/abi/QuantFormat.h
AFFINE_FORMAT_IDS: dict[tuple[int, int], int] = {
    (2, 32): 19,
    (2, 64): 20,
    (2, 128): 21,
    (3, 32): 22,
    (3, 64): 23,
    (3, 128): 24,
    (4, 32): 25,
    (4, 64): 26,
    (4, 128): 27,
}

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


def repack_affine_projection(
    codes_u32: np.ndarray,
    scales_u16: np.ndarray,
    biases_u16: np.ndarray,
    bits: int,
    group_size: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Vectorized bit-exact MDGG0001 repack for a batch of experts of one projection."""
    E, N, k_words = codes_u32.shape
    K = (k_words * 32) // bits
    G = K // 32
    blocks = K // group_size
    if N % QUANT_TILE_ROWS != 0 or K % group_size != 0:
        raise ValueError(f"Unsupported af{bits}g{group_size} shape [{N}, {K}]")

    if bits == 4:
        h = codes_u32.view(np.uint16).reshape(E, N, G, 8).astype(np.uint32)
        h_lo = h[:, :, :, 0:4]
        h_hi = h[:, :, :, 4:8]

        def pair_pack(x: np.ndarray) -> np.ndarray:
            return (x & 0xF) | ((x & 0xF00) >> 4) | ((x & 0xF0) << 12) | ((x & 0xF000) << 8)

        words = (pair_pack(h_lo) | (pair_pack(h_hi) << 8)).astype(np.uint32)
        plane0 = np.ascontiguousarray(
            words.reshape(E, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, G, 4).transpose(0, 1, 3, 2, 4)
        )
        plane1 = None
    elif bits == 2:
        # 32 2-bit codes = 8 bytes = [h=2, c=4] bytes; quant_slot transposes (h, c) -> (c, h)
        b_view = codes_u32.view(np.uint8).reshape(E, N, G, 2, 4)
        b_swapped = np.ascontiguousarray(b_view.transpose(0, 1, 2, 4, 3)).reshape(E, N, G, 8)
        words = b_swapped.view(np.uint32).reshape(E, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, G, 2)
        plane0 = np.ascontiguousarray(words.transpose(0, 1, 3, 2, 4))
        plane1 = None
    elif bits == 3:
        # 32 3-bit codes = 3 uint32 words (96 bits) per 32-wide group.
        # Process in bounded expert slices to keep temporary RAM small on 18 GB hosts.
        plane0 = np.empty((E, N // QUANT_TILE_ROWS, G, QUANT_TILE_ROWS, 2), dtype=np.uint32)
        plane1 = np.empty((E, N // QUANT_TILE_ROWS, G, QUANT_TILE_ROWS, 1), dtype=np.uint32)
        shifts2 = (np.arange(16, dtype=np.uint32) * 2)[None, None, None, None, :]
        shifts1 = np.arange(32, dtype=np.uint32)[None, None, None, :]
        batch_e = 16
        for e0 in range(0, E, batch_e):
            e1 = min(E, e0 + batch_e)
            be = e1 - e0
            w3 = codes_u32[e0:e1].reshape(be, N, G, 3).astype(np.uint64)
            w0, w1, w2 = w3[..., 0], w3[..., 1], w3[..., 2]
            codes32 = np.empty((be, N, G, 32), dtype=np.uint32)
            for e in range(10):
                codes32[..., e] = ((w0 >> (3 * e)) & 7).astype(np.uint32)
            codes32[..., 10] = (((w0 >> 30) | (w1 << 2)) & 7).astype(np.uint32)
            for idx, sh in enumerate(range(1, 31, 3), start=11):
                codes32[..., idx] = ((w1 >> sh) & 7).astype(np.uint32)
            codes32[..., 21] = (((w1 >> 31) | (w2 << 1)) & 7).astype(np.uint32)
            for idx, sh in enumerate(range(2, 32, 3), start=22):
                codes32[..., idx] = ((w2 >> sh) & 7).astype(np.uint32)

            # Permute by quant_slot: [2, 4, 4] -> transpose(h, c) -> [4, 2, 4] -> [32]
            slots = codes32.reshape(be, N, G, 2, 4, 4).transpose(0, 1, 2, 4, 3, 5).reshape(be, N, G, 32)
            lo = slots & 3
            hi = (slots >> 2) & 1

            w_lo = np.sum(lo.reshape(be, N, G, 2, 16) << shifts2, axis=-1, dtype=np.uint32)
            plane0[e0:e1] = w_lo.reshape(be, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, G, 2).transpose(0, 1, 3, 2, 4)
            w_hi = np.sum(hi << shifts1, axis=-1, dtype=np.uint32)[..., None]
            plane1[e0:e1] = w_hi.reshape(be, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, G, 1).transpose(0, 1, 3, 2, 4)
    else:
        raise ValueError(f"Unsupported affine bit width: {bits}")

    m = scales_u16.astype(np.uint32) | (biases_u16.astype(np.uint32) << 16)
    meta = np.ascontiguousarray(
        m.reshape(E, N // QUANT_TILE_ROWS, QUANT_TILE_ROWS, blocks).transpose(0, 1, 3, 2)
    )
    return plane0, plane1, meta


def ref_repack_single_affine(
    codes_u32: np.ndarray,
    scales_u16: np.ndarray,
    biases_u16: np.ndarray,
    bits: int,
    group_size: int,
) -> tuple[bytes, bytes | None, bytes]:
    """Literal reference matching runtime/metal/kernels/shared/gguf_repack.metal."""
    N, k_words = codes_u32.shape
    K = (k_words * 32) // bits
    G = K // 32
    blocks = K // group_size
    meta_groups = group_size // 32
    block_code_bytes = (group_size * bits) // 8
    codes_b = codes_u32.view(np.uint8).reshape(N, blocks * block_code_bytes)

    low_bits = 2 if bits <= 3 else 4
    p0_words = low_bits
    out0 = np.zeros((N // 64, G, 64, p0_words), dtype=np.uint32)
    out1 = np.zeros((N // 64, G, 64, bits - low_bits), dtype=np.uint32) if bits != low_bits else None
    meta = np.zeros((N // 64, blocks, 64), dtype=np.uint32)

    for n in range(N):
        tn, rn = n // 64, n % 64
        for g in range(G):
            b, j = g // meta_groups, g % meta_groups
            blk = codes_b[n, b * block_code_bytes : (b + 1) * block_code_bytes]
            lo = [0] * 32
            hi = [0] * 32
            for e in range(32):
                at = (32 * j + e) * bits
                sh = at % 8
                word = int(blk[at // 8]) | ((int(blk[at // 8 + 1]) << 8) if (sh + bits > 8) else 0)
                code = (word >> sh) & ((1 << bits) - 1)
                slot = 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)
                lo[slot] = code & ((1 << low_bits) - 1)
                hi[slot] = code >> low_bits
            if low_bits == 4:
                for c in range(4):
                    w = 0
                    for i in range(8):
                        w |= lo[8 * c + i] << ((i & 1) * 16 + 4 * (i >> 1))
                    out0[tn, g, rn, c] = w
            else:
                per = 32 // low_bits
                for w_i in range(low_bits):
                    w = 0
                    for i in range(per):
                        w |= lo[w_i * per + i] << (low_bits * i)
                    out0[tn, g, rn, w_i] = w
            if out1 is not None:
                hb = bits - low_bits
                per = 32 // hb
                for w_i in range(hb):
                    w = 0
                    for i in range(per):
                        w |= hi[w_i * per + i] << (hb * i)
                    out1[tn, g, rn, w_i] = w
            if j == 0:
                meta[tn, b, rn] = int(scales_u16[n, b]) | (int(biases_u16[n, b]) << 16)
    return out0.tobytes(), (out1.tobytes() if out1 is not None else None), meta.tobytes()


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
    parser.add_argument("--verify-sample", action="store_true", default=True, help="Verify against bit-by-bit reference")
    args = parser.parse_args()

    source_dir = resolve_source_dir(args.source)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    num_layers = int(tc["num_hidden_layers"])
    num_experts = int(tc["num_experts"])
    hidden = int(tc["hidden_size"])
    moe_inter = int(tc["moe_intermediate_size"])

    idx = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    proj_names = ("gate_proj", "up_proj", "down_proj")
    rows = (moe_inter, moe_inter, hidden)
    cols = (hidden, hidden, moe_inter)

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

    # Infer exact (bits, group_size, format_id) for every block & projection from tensor shapes
    block_specs = []
    block_cursor = HEADER_BYTES
    max_record_stride = 0
    all_v1_af4g64 = True

    for block in range(num_layers):
        b_formats = []
        b_bg = []
        b_planes = [[0, 0, 0] for _ in range(3)]
        b_offsets = [[0, 0, 0] for _ in range(3)]
        rec_cursor = 0
        for z, pname in enumerate(proj_names):
            mod = f"model.layers.{block}.mlp.switch_mlp.{pname}"
            _, _, _, w_shape, w_dt = get_tensor_loc(f"{mod}.weight")
            _, _, _, s_shape, s_dt = get_tensor_loc(f"{mod}.scales")
            assert w_dt == "U32" and s_dt == "BF16"
            bits = (w_shape[-1] * 32) // cols[z]
            gs = cols[z] // s_shape[-1]
            if (bits, gs) not in AFFINE_FORMAT_IDS:
                raise SystemExit(f"error: unsupported affine format ({bits}, {gs}) on {mod}")
            fmt_id = AFFINE_FORMAT_IDS[(bits, gs)]
            if (bits, gs) != (4, 64):
                all_v1_af4g64 = False
            b_formats.append(fmt_id)
            b_bg.append((bits, gs))

            G = cols[z] // 32
            low_bits = 2 if bits <= 3 else 4
            p0 = rows[z] * G * (low_bits * 4)
            p1 = rows[z] * G * ((bits - low_bits) * 4) if bits != low_bits else 0
            meta = rows[z] * (cols[z] // gs) * 4
            b_planes[z] = [p0, p1, meta]
            for p_idx, p_sz in enumerate(b_planes[z]):
                if p_sz > 0:
                    b_offsets[z][p_idx] = rec_cursor
                    rec_cursor += p_sz
                else:
                    b_offsets[z][p_idx] = 0

        rec_stride = align_up(rec_cursor, HEADER_BYTES)
        max_record_stride = max(max_record_stride, rec_stride)
        block_specs.append({
            "block": block,
            "block_offset": block_cursor,
            "record_stride": rec_stride,
            "formats": b_formats,
            "bg": b_bg,
            "planes": b_planes,
            "plane_offsets": b_offsets,
        })
        block_cursor += num_experts * rec_stride

    total_file_bytes = block_cursor
    pack_version = 1 if all_v1_af4g64 else 2

    # Compute sampleFnv64 identically to ExpertStore.cpp
    sample_h = FNV1A_OFFSET
    for block in (0, num_layers - 1):
        for z, pname in enumerate(proj_names):
            for suffix in ("weight", "scales", "biases"):
                key = f"model.layers.{block}.mlp.switch_mlp.{pname}.{suffix}"
                sp, abs_off, nbytes, _, _ = get_tensor_loc(key)
                expert_bytes = nbytes // num_experts
                take = min(4096, expert_bytes)
                with sp.open("rb") as f:
                    f.seek(abs_off)
                    sample_h = fnv1a_update(sample_h, f.read(take))

    print(f"Source:        {source_dir}")
    print(f"Output:        {output_path} ({'SPACK001' if pack_version == 1 else 'SPACK002'})")
    print(f"Geometry:      {num_layers} blocks x {num_experts} experts, hidden={hidden}, inter={moe_inter}")
    print(f"Max stride:    {max_record_stride // 1024} KiB/expert")
    print(f"Total size:    {total_file_bytes / (1024**3):.2f} GiB ({total_file_bytes / 1e9:.2f} GB)")
    print(f"Sample FNV-64: 0x{sample_h:016x}")

    if pack_version == 1:
        b0 = block_specs[0]
        hdr_struct = struct.pack(
            "<8sIIIIQQQIIII3Q3Q9Q9QQ",
            MAGIC_V1,
            1,
            num_layers,
            num_experts,
            0,
            HEADER_BYTES,
            b0["record_stride"],
            total_file_bytes,
            *b0["formats"],
            0,
            *rows,
            *cols,
            *[b0["planes"][z][p] for z in range(3) for p in range(3)],
            *[b0["plane_offsets"][z][p] for z in range(3) for p in range(3)],
            sample_h,
        )
    else:
        parts = [
            struct.pack(
                "<8sIIIIQQQQ",
                MAGIC_V2,
                2,
                num_layers,
                num_experts,
                0,
                HEADER_BYTES,
                max_record_stride,
                total_file_bytes,
                sample_h,
            )
        ]
        for bs in block_specs:
            parts.append(
                struct.pack(
                    "<QQIIII3Q3Q9Q9Q",
                    bs["block_offset"],
                    bs["record_stride"],
                    *bs["formats"],
                    0,
                    *rows,
                    *cols,
                    *[bs["planes"][z][p] for z in range(3) for p in range(3)],
                    *[bs["plane_offsets"][z][p] for z in range(3) for p in range(3)],
                )
            )
        hdr_struct = b"".join(parts)

    assert len(hdr_struct) <= HEADER_BYTES, f"header too large: {len(hdr_struct)}"
    header_page = hdr_struct + b"\x00" * (HEADER_BYTES - len(hdr_struct))

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    verified_formats: set[tuple[int, int]] = set()
    t0 = time.perf_counter()

    def build_layer(block: int) -> tuple[int, bytearray]:
        bs = block_specs[block]
        rec_stride = bs["record_stride"]
        out_block = bytearray(num_experts * rec_stride)
        mv = memoryview(out_block)
        for z, pname in enumerate(proj_names):
            bits, gs = bs["bg"][z]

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
            p0, p1, meta = repack_affine_projection(w, s, b, bits, gs)

            if args.verify_sample and (bits, gs) not in verified_formats:
                verified_formats.add((bits, gs))
                ref_p0, ref_p1, ref_meta = ref_repack_single_affine(w[0], s[0], b[0], bits, gs)
                if p0[0].tobytes() != ref_p0 or meta[0].tobytes() != ref_meta or (
                    p1 is not None and p1[0].tobytes() != ref_p1
                ):
                    raise RuntimeError(f"Bitwise self-check FAILED on af{bits}g{gs} (block {block} {pname})!")

            planes_z = bs["planes"][z]
            offs_z = bs["plane_offsets"][z]
            p0_bytes = p0.view(np.uint8).reshape(num_experts, planes_z[0])
            p1_bytes = p1.view(np.uint8).reshape(num_experts, planes_z[1]) if p1 is not None else None
            meta_bytes = meta.view(np.uint8).reshape(num_experts, planes_z[2])

            off0, sz0 = offs_z[0], planes_z[0]
            off1, sz1 = offs_z[1], planes_z[1]
            off2, sz2 = offs_z[2], planes_z[2]
            for e in range(num_experts):
                rec = e * rec_stride
                mv[rec + off0 : rec + off0 + sz0] = p0_bytes[e]
                if p1_bytes is not None:
                    mv[rec + off1 : rec + off1 + sz1] = p1_bytes[e]
                mv[rec + off2 : rec + off2 + sz2] = meta_bytes[e]
        return block, out_block

    with tmp_path.open("wb") as out_f:
        out_f.write(header_page)
        written_bytes = HEADER_BYTES
        batch_size = max(1, min(args.workers, 4))
        with ThreadPoolExecutor(max_workers=batch_size) as ex:
            for start in range(0, num_layers, batch_size):
                end = min(num_layers, start + batch_size)
                results = list(ex.map(build_layer, range(start, end)))
                for _, buf in results:
                    out_f.write(buf)
                    written_bytes += len(buf)
                elapsed = time.perf_counter() - t0
                written_gb = written_bytes / 1e9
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
