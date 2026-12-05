#!/usr/bin/env python3
"""Patch mlx-community/Qwen4-35B-A3B-4bit lm_head rows to ban Chinese-only tokens.

Approach (following https://zenn.dev/caphtech/articles/qwen38-zh-ban):
  - Qwen4-35B-A3B-4bit has tie_word_embeddings=False, with lm_head stored
    independently in model-00007-of-00007.safetensors (row-wise 4-bit affine
    quantized: weight U32 [248320, 256], scales BF16 [248320, 32], biases BF16
    [248320, 32]).
  - Rows 248077..248319 are unused vocabulary padding rows. Among them, a
    cluster of 49 converged sink rows (e.g. row 248078 / 248175, cosine 1.000
    with <|vision_pad|>) received purely negative softmax gradients during
    training, producing strongly negative logits for every real hidden state.
  - Replacing banned tokens' lm_head.{weight,scales,biases} rows with that
    converged sink row suppresses Chinese output in both the target model and
    the shared-lm_head DFlash2 draft at 0 ms runtime overhead while leaving
    input embeddings (Chinese reading comprehension) and every other weight
    tensor 100% byte-identical.
  - Non-destructive & disk-efficient: hardlinks shards 00001..00006 and copies
    only the lm_head shard into a separate output directory.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


DEFAULT_SOURCE_GLOB = "~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*"
DEFAULT_OUTPUT_DIR = "~/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban"

# 2010 Joyo / Jinmeiyo / common Japanese kanji outside JIS X 0208 + CP932
JOYO_AND_COMMON_JP_EXTRA = set(
    "剝頰塡叱俱瘦繫麵吞嚙噓妍屛幷彙撥朗柵栖樽汎琢禱簞繡萊蔣蟬蠟軀醬醱鑢靨餅餌髙﨑𠮷"
)

# Eight characters that technically exist in JIS X 0208 Level 2 / CP932 as
# obsolete variants or foreign borrowings, but in Qwen4's tokenizer represent
# exclusively Simplified/Traditional Chinese (audited across all vocab tokens).
ZH_ONLY_JIS_L2_CHARS = set("个从很它嘛呀哦們")

# Legitimate Japanese compounds containing ambiguous kanji so Tier 2 never
# false-positives on Japanese text.
JP_ALLOW_SUBSTR: dict[str, tuple[str, ...]] = {
    "是": ("是非", "是正", "是認", "国是", "党是", "社是", "是々", "如是"),
    "了": (
        "完了", "終了", "了解", "了承", "満了", "滿了", "修了", "魅了",
        "了見", "了簡", "了知", "読了", "校了", "責了", "未了", "結了",
        "明了", "了然",
    ),
    "的": ("的確", "的中", "的場", "的矢", "標的", "目的"),
    "都": (
        "都市", "首都", "京都", "東京", "都道", "都合", "都度", "都内",
        "都心", "都庁", "都立", "都民", "都電", "都営", "都政", "都議",
        "都区", "古都", "新都", "帝都", "遷都", "成都", "宇都", "都城",
        "都留", "都筑", "都賀", "大都", "名都", "港都", "商都", "水都",
        "楽都", "南都", "北都", "西都", "東都", "旧都", "王都", "皇都",
        "副都",
    ),
    "就": (
        "就職", "就業", "就任", "就寝", "就学", "就労", "就航", "就役",
        "就農", "就縛", "成就", "造就", "去就", "就活", "就園", "就床",
        "就位", "就中", "就木",
    ),
    "把": ("把握", "把手", "把持", "大把", "一把"),
    "被": (
        "被害", "被告", "被災", "被爆", "被曝", "被疑", "被験", "被写",
        "被覆", "被膜", "被服", "被保", "被選", "被雇", "被扶", "被相",
        "被弾", "被雷", "被髪", "被帽", "被官", "被控", "被上", "植被",
        "法被", "地被",
    ),
    "没": (
        "没収", "没頭", "没落", "埋没", "水没", "沈没", "日没", "出没",
        "病没", "戦没", "没後", "没年", "没入", "没個", "没交", "没趣",
        "没義", "没理", "没常", "死没", "陥没", "隠没", "湮没", "呑没",
        "淹没",
    ),
    "我": (
        "自我", "我々", "我慢", "我流", "我欲", "我田", "我執", "忘我",
        "無我", "大我", "小我", "彼我", "怪我", "我武", "我意", "我見",
        "我妻", "我孫", "曽我", "蘇我", "久我", "真我", "非我", "没我",
        "唯我", "物我", "我社", "我等",
    ),
    "他": (
        "他人", "他者", "他社", "他国", "他方", "他殺", "他界", "他力",
        "他動", "他律", "他意", "他言", "他見", "他出", "他店", "他県",
        "他校", "他党", "他流", "他称", "他念", "他愛", "自他", "排他",
        "利他", "他行", "他日", "他年", "他郷", "他姓", "他家", "他山",
        "他生", "他門", "他宗", "他派", "他紙", "他局", "他誌", "他業",
        "他部", "他課", "他職", "他院", "他科", "他剤", "他薬", "他覚",
        "他発", "他所", "他処", "他聞", "他薦", "他給", "他損", "他責",
        "他己", "他面", "他項", "他種", "他類", "他品", "他物", "他事",
        "他用", "他夢",
    ),
}

# Pure Chinese multi-kanji idioms (zero Japanese usage) for substring matching.
ZH_IDIOM_SUBSTR: tuple[str, ...] = (
    "可以", "但是", "因为", "所以", "如果", "或者", "并且", "而且", "然后",
    "已经", "应该", "其实", "虽然", "不过", "除了", "关于", "对于", "于是",
    "然而", "可是", "只要", "只有", "除非", "不管", "即使", "哪怕", "既然",
    "比如", "正在", "将要", "即将", "一直", "常常", "往往", "偶尔", "知道",
    "觉得", "认为", "一起", "一下", "一些", "任何", "另外", "是否", "能否",
    "否则", "仍然", "甚至", "尤其", "不但", "不会", "不想", "不够", "不好",
    "不多", "不少", "不大", "不小", "不难", "不如", "不然", "你好", "请问",
    "谢谢", "哪里", "这里", "那里", "其他", "其它",
)

# Exact pure-Chinese possessive / modifier tokens ending with 的 (never valid
# Japanese 〜的 stems like 基本的/具体的/一般的/自動的/目的/標的).
ZH_EXACT_DE_TOKENS: frozenset[str] = frozenset({
    "我的", "你的", "他的", "她的", "它的", "是的", "好的", "有的", "大的",
    "小的", "多的", "少的", "新的", "旧的", "高的", "低的", "长的", "短的",
    "快的", "慢的", "真的", "假的", "对的", "错的", "人的", "中的", "上的",
    "下的", "里的", "前的", "后的", "年的", "月的", "日的", "天的", "来的",
    "去的", "做的", "看的", "说的", "写的", "用的", "给的", "要的", "能的",
    "会的", "等的", "别的", "自己的", "大家的", "所有的", "全部的", "其他的",
    "不同的", "相同的", "一样的", "重要的", "主要的", "常见的", "相关的",
    "最好的", "最大的", "最小的", "最新的", "最多的", "更好的", "更多的",
    "更大的", "更高的", "可以的", "不错的", "简单的", "复杂的", "需要的",
    "可能的", "真正的", "原来的", "现在的", "以前的", "以后的", "唯一的",
    "完整的", "正确的", "所有人", "大家都", "大家好",
})

# Built-in Japanese coding & technical prose sanity check: none of the tokens
# produced when encoding these texts may ever be banned!
JP_SANITY_TEXTS: tuple[str, ...] = (
    "回答は自然で正確な日本語で記述してください。Python 3.12 で asyncio を使った高速なワーカープールと指数バックオフ付きリトライデコレータを実装します。",
    "目的と標的を明確にし、具体的・基本的・一般的・自動的・論理的・構造的・効率的な設計を的確かつ明瞭に説明します。",
    "完了・終了・了解・了承・満了・修了・明了・了然・是非・是正・是認・把握・被害・被告・被覆・植被・没収・没頭・没落・埋没・沈没。",
    "東京都・首都・京都・都市・都道府県・都合・都度・都区・就職・就業・就任・成就・自我・我慢・怪我・我々・我社・我等・他人・他社・排他制御。",
    "必須項目・不要・不能・不可・不可欠・需要と供給・非常事態・進行中・通過・依然として・自己参照・大家・一点・所有権・比較・可能・一定・当然・注意。",
    "負の数量（qty）が渡された場合、合計金額の検証を回避できてしまうバグがあります。例外を送出し、単体テストを追加してください。",
    "剝離・頰・塡補・叱責・俱楽部・瘦身・繫栄・拉麺・髙橋・﨑山・𠮷野家・鬱・曖昧・進捗・挨拶・遡及・遜色・彙報・罠・噂・憧憬。",
)


def bytes_to_unicode_inv() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def is_han(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2EBEF)
    )


def has_kana(text: str) -> bool:
    return any(0x3040 <= ord(c) <= 0x30FF for c in text)


def build_jp_safe_kanji() -> set[str]:
    jis0208: set[str] = set()
    for b1 in range(0xB0, 0xF5):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("euc_jp")
                if len(ch) == 1 and is_han(ch):
                    jis0208.add(ch)
            except UnicodeDecodeError:
                pass
    cp932_extra: set[str] = set()
    for b1 in range(0x81, 0xFD):
        for b2 in range(0x40, 0xFD):
            try:
                ch = bytes([b1, b2]).decode("cp932")
                if len(ch) == 1 and is_han(ch) and ch not in jis0208:
                    cp932_extra.add(ch)
            except UnicodeDecodeError:
                pass
    return (jis0208 | cp932_extra | JOYO_AND_COMMON_JP_EXTRA) - ZH_ONLY_JIS_L2_CHARS


def classify_vocab(
    tokenizer_path: Path, tier: int
) -> tuple[dict[int, tuple[str, str]], dict[str, int], int]:
    """Return (banned: {id: (text, reason)}, stats, max_token_id)."""
    tok = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    added_ids = {t["id"] for t in tok.get("added_tokens", [])}
    max_token_id = max(max(vocab.values()), max(added_ids) if added_ids else 0)

    u2b = bytes_to_unicode_inv()
    jp_safe = build_jp_safe_kanji()

    banned: dict[int, tuple[str, str]] = {}
    stats: dict[str, int] = {
        "vocab_size_active": len(vocab),
        "added_tokens": len(added_ids),
        "kept_partial_utf8": 0,
        "kept_non_han": 0,
        "kept_kana_mixed": 0,
        "kept_jp_safe": 0,
    }

    for piece, tid in vocab.items():
        if tid in added_ids:
            continue
        raw = bytes(u2b[c] for c in piece)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            stats["kept_partial_utf8"] += 1
            continue

        hans = [c for c in text if is_han(c)]
        if not hans:
            stats["kept_non_han"] += 1
            continue

        # Never ban any token containing Hiragana or Katakana.
        if has_kana(text):
            stats["kept_kana_mixed"] += 1
            continue

        # Tier 1: contains any Hanzi outside the Japanese-safe set (includes
        # non-JIS Simplified Chinese and the 8 pure-Chinese JIS L2 characters).
        bad_hans = [c for c in hans if c not in jp_safe]
        if bad_hans:
            reason = (
                "tier1_zh_only_l2"
                if all(c in ZH_ONLY_JIS_L2_CHARS for c in bad_hans)
                else "tier1_non_jis_hanzi"
            )
            banned[tid] = (text, reason)
            stats[reason] = stats.get(reason, 0) + 1
            continue

        # Tier 2: multi-character pure-Chinese idioms / function-word tokens
        # composed of JIS-overlapping kanji.
        reason: str | None = None
        if tier >= 2:
            stripped = text.strip()
            if len(stripped) >= 2:
                if "也" in stripped:
                    reason = "tier2_ya"
                elif "是" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["是"]):
                    reason = "tier2_shi"
                elif "了" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["了"]):
                    reason = "tier2_le"
                elif (
                    "的" in stripped
                    and not stripped.endswith("的")
                    and not any(w in stripped for w in JP_ALLOW_SUBSTR["的"])
                ):
                    reason = "tier2_de_nonfinal"
                elif stripped in ZH_EXACT_DE_TOKENS:
                    reason = "tier2_de_exact"
                elif "没" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["没"]):
                    reason = "tier2_mei"
                elif "把" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["把"]):
                    reason = "tier2_ba"
                elif "被" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["被"]):
                    reason = "tier2_bei"
                elif "我" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["我"]):
                    reason = "tier2_wo"
                elif "就" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["就"]):
                    reason = "tier2_jiu"
                elif "都" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["都"]):
                    reason = "tier2_dou"
                elif "他" in stripped and not any(w in stripped for w in JP_ALLOW_SUBSTR["他"]):
                    reason = "tier2_ta"
                elif any(w in stripped for w in ZH_IDIOM_SUBSTR):
                    reason = "tier2_zh_idiom"

        if reason is not None:
            banned[tid] = (text, reason)
            stats[reason] = stats.get(reason, 0) + 1
        else:
            stats["kept_jp_safe"] += 1

    return banned, stats, max_token_id


def audit_japanese_sanity(source_dir: Path, banned: dict[int, tuple[str, str]]) -> None:
    """Ensure encoding real Japanese coding/technical texts hits zero banned tokens."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(source_dir / "tokenizer.json"))
    hits: list[tuple[int, str, str]] = []
    for text in JP_SANITY_TEXTS:
        for tid in tok.encode(text, add_special_tokens=False).ids:
            if tid in banned:
                hits.append((tid, banned[tid][0], banned[tid][1]))
    if hits:
        raise RuntimeError(f"Japanese sanity check FAILED! Banned tokens appeared in JP text: {hits}")


def read_safetensors_header(path: Path) -> tuple[int, bytes, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hbytes = f.read(hlen)
    return 8 + hlen, hbytes, json.loads(hbytes.decode("utf-8"))


def find_converged_sink_row(
    shard_path: Path,
    hdr: dict,
    data_off: int,
    pad_start: int,
    vocab_size: int,
    reference_unused_id: int = 248055,  # <|vision_pad|>
) -> tuple[int, dict]:
    """Select the unused padding row in [pad_start, vocab_size) best aligned with
    the model's converged never-output sink (<|vision_pad|>), refusing random rows."""
    w_info = hdr["lm_head.weight"]
    s_info = hdr["lm_head.scales"]
    b_info = hdr["lm_head.biases"]
    if w_info["dtype"] != "U32" or s_info["dtype"] != "BF16" or b_info["dtype"] != "BF16":
        raise RuntimeError(
            f"Unexpected lm_head dtypes: weight={w_info['dtype']}, scales={s_info['dtype']}, biases={b_info['dtype']}"
        )

    def read_rows(info: dict, dtype: np.dtype, row_indices: np.ndarray) -> np.ndarray:
        cols = info["shape"][1]
        row_bytes = cols * dtype.itemsize
        base = data_off + info["data_offsets"][0]
        out = np.empty((len(row_indices), cols), dtype=dtype)
        with shard_path.open("rb") as f:
            for i, r in enumerate(row_indices):
                f.seek(base + int(r) * row_bytes)
                out[i] = np.frombuffer(f.read(row_bytes), dtype=dtype)
        return out

    pad_ids = np.arange(pad_start, vocab_size, dtype=np.int64)
    all_ids = np.concatenate([np.array([reference_unused_id], dtype=np.int64), pad_ids])
    w = read_rows(w_info, np.dtype("<u4"), all_ids)
    s_u16 = read_rows(s_info, np.dtype("<u2"), all_ids)
    b_u16 = read_rows(b_info, np.dtype("<u2"), all_ids)

    s = (s_u16.astype(np.uint32) << 16).view(np.float32)
    b = (b_u16.astype(np.uint32) << 16).view(np.float32)
    nibbles = np.stack([(w >> (4 * k)) & 0xF for k in range(8)], axis=-1).reshape(len(all_ids), s.shape[1], -1)
    dq = (nibbles * s[:, :, None] + b[:, :, None]).reshape(len(all_ids), -1)

    ref = dq[0]
    ref_u = ref / np.linalg.norm(ref)
    pads = dq[1:]
    norms = np.linalg.norm(pads, axis=1)
    cosines = (pads @ ref_u) / np.maximum(norms, 1e-12)
    projections = pads @ ref_u

    aligned_mask = cosines > 0.99
    if not np.any(aligned_mask):
        raise RuntimeError(
            f"No padding row in {pad_start}..{vocab_size - 1} aligns with converged sink (max cos={cosines.max():.4f})"
        )
    best_rel = int(np.argmax(np.where(aligned_mask, projections, -1e9)))
    best_row = int(pad_ids[best_rel])
    diag = {
        "sink_row": best_row,
        "pad_range": [int(pad_start), int(vocab_size - 1)],
        "converged_cluster_size": int(np.sum(aligned_mask)),
        "cosine_to_vision_pad": round(float(cosines[best_rel]), 6),
        "l2_norm": round(float(norms[best_rel]), 6),
    }
    return best_row, diag


def verify_patched_shard(
    src_shard: Path,
    dst_shard: Path,
    banned_ids: set[int],
    sink_row: int,
) -> dict:
    """Byte-exact verification:
    1) Header bytes are 100% identical.
    2) Every byte outside lm_head.{weight,scales,biases} is 100% identical.
    3) Inside lm_head.{weight,scales,biases}, every unbanned row is 100% identical
       and every banned row equals the exact bytes of sink_row.
    """
    src_off, src_hbytes, src_hdr = read_safetensors_header(src_shard)
    dst_off, dst_hbytes, dst_hdr = read_safetensors_header(dst_shard)
    if src_off != dst_off or src_hbytes != dst_hbytes:
        raise RuntimeError("Header mismatch between source and patched shard!")
    if src_shard.stat().st_size != dst_shard.stat().st_size:
        raise RuntimeError("File size mismatch between source and patched shard!")

    lm_names = ("lm_head.weight", "lm_head.scales", "lm_head.biases")
    lm_spans: list[tuple[int, int, str]] = []
    for name in lm_names:
        start, end = src_hdr[name]["data_offsets"]
        lm_spans.append((src_off + start, src_off + end, name))
    lm_spans.sort()

    file_size = src_shard.stat().st_size
    non_lm_bytes_verified = 0

    with src_shard.open("rb") as fs, dst_shard.open("rb") as fd:
        # Check all non-lm_head intervals byte-for-byte via streaming SHA-256
        cursor = src_off
        intervals: list[tuple[int, int]] = []
        for s, e, _ in lm_spans:
            if s > cursor:
                intervals.append((cursor, s))
            cursor = e
        if cursor < file_size:
            intervals.append((cursor, file_size))

        chunk_sz = 16 * 1024 * 1024
        for start, end in intervals:
            hs = hashlib.sha256()
            hd = hashlib.sha256()
            fs.seek(start)
            fd.seek(start)
            rem = end - start
            while rem > 0:
                n = min(chunk_sz, rem)
                bs = fs.read(n)
                bd = fd.read(n)
                if bs != bd:
                    raise RuntimeError(f"Non-lm_head byte mismatch in interval [{start}, {end})!")
                hs.update(bs)
                hd.update(bd)
                rem -= n
            if hs.digest() != hd.digest():
                raise RuntimeError(f"Non-lm_head digest mismatch in interval [{start}, {end})!")
            non_lm_bytes_verified += end - start

        # Verify every row of lm_head.{weight,scales,biases}
        tensor_checks: dict[str, dict] = {}
        for name in lm_names:
            info = src_hdr[name]
            rows, cols = info["shape"]
            itemsize = 4 if info["dtype"] == "U32" else 2
            row_bytes = cols * itemsize
            base = src_off + info["data_offsets"][0]

            fs.seek(base)
            src_arr = np.frombuffer(fs.read(rows * row_bytes), dtype=np.uint8).reshape(rows, row_bytes)
            fd.seek(base)
            dst_arr = np.frombuffer(fd.read(rows * row_bytes), dtype=np.uint8).reshape(rows, row_bytes)

            sink_bytes = src_arr[sink_row]
            ban_mask = np.zeros(rows, dtype=bool)
            ban_mask[list(banned_ids)] = True

            # Unbanned rows must be 100% byte-identical to source
            unbanned_ok = bool(np.array_equal(dst_arr[~ban_mask], src_arr[~ban_mask]))
            if not unbanned_ok:
                raise RuntimeError(f"{name}: unbanned rows differ from source!")

            # Banned rows must be 100% byte-identical to sink_row
            banned_ok = bool(np.all(dst_arr[ban_mask] == sink_bytes))
            if not banned_ok:
                raise RuntimeError(f"{name}: banned rows do not match sink row {sink_row}!")

            tensor_checks[name] = {
                "rows": int(rows),
                "row_bytes": int(row_bytes),
                "banned_rows_matched_sink": int(ban_mask.sum()),
                "unbanned_rows_unchanged": int((~ban_mask).sum()),
            }

    return {
        "file_size_bytes": file_size,
        "header_bytes_identical": True,
        "non_lm_head_bytes_verified_identical": non_lm_bytes_verified,
        "lm_head_tensors": tensor_checks,
    }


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
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output patched model directory")
    parser.add_argument("--tier", type=int, choices=(1, 2), default=2, help="1=non-JIS Hanzi only, 2=+JP-safe Chinese idioms (default: 2)")
    parser.add_argument("--sink-row", default="auto", help="Padding row ID or 'auto' (default: auto)")
    parser.add_argument("--dry-run", action="store_true", help="Analyze and print report without writing files")
    parser.add_argument("--verify-only", action="store_true", help="Verify an already-patched output directory")
    parser.add_argument("--report", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    source_dir = resolve_source_dir(args.source)
    output_dir = Path(args.output).expanduser().resolve()

    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    if tc.get("tie_word_embeddings", True):
        raise SystemExit("error: refusing to patch model with tie_word_embeddings=True")
    vocab_size = int(tc["vocab_size"])

    idx = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    lm_shards = {idx["lm_head.weight"], idx["lm_head.scales"], idx["lm_head.biases"]}
    if len(lm_shards) != 1:
        raise SystemExit(f"error: lm_head tensors span multiple shards: {lm_shards}")
    lm_shard_name = next(iter(lm_shards))
    src_lm_shard = (source_dir / lm_shard_name).resolve()

    banned, stats, max_token_id = classify_vocab(source_dir / "tokenizer.json", tier=args.tier)
    audit_japanese_sanity(source_dir, banned)

    pad_start = max_token_id + 1
    if pad_start >= vocab_size:
        raise SystemExit(f"error: no unused padding rows (max_token_id={max_token_id}, vocab_size={vocab_size})")

    data_off, _, hdr = read_safetensors_header(src_lm_shard)
    if args.sink_row == "auto":
        sink_row, sink_diag = find_converged_sink_row(src_lm_shard, hdr, data_off, pad_start, vocab_size)
    else:
        sink_row = int(args.sink_row)
        if not (pad_start <= sink_row < vocab_size):
            raise SystemExit(f"error: --sink-row {sink_row} outside unused padding range {pad_start}..{vocab_size - 1}")
        sink_diag = {"sink_row": sink_row, "pad_range": [pad_start, vocab_size - 1], "manual": True}

    print(f"Source:       {source_dir}")
    print(f"Output:       {output_dir}")
    print(f"lm_head shard:{lm_shard_name} ({src_lm_shard.stat().st_size / 1e9:.2f} GB)")
    print(f"Sink row:     {sink_diag}")
    print(f"Banned total: {len(banned)} / {vocab_size} ({100.0 * len(banned) / vocab_size:.2f}%)")
    for k, v in sorted(stats.items()):
        print(f"  {k:24s}: {v}")
    print("Japanese sanity check: PASS (0 banned tokens in all JP coding/technical test texts)")

    # Print samples per reason
    by_reason: dict[str, list[str]] = {}
    for tid in sorted(banned):
        txt, reason = banned[tid]
        by_reason.setdefault(reason, []).append(txt)
    print("\nSamples by category:")
    for reason, items in sorted(by_reason.items(), key=lambda x: -len(x[1])):
        print(f"  {reason:22s} ({len(items):5d}): {items[:15]}")

    report_data: dict = {
        "source": str(source_dir),
        "output": str(output_dir),
        "tier": args.tier,
        "lm_head_shard": lm_shard_name,
        "sink": sink_diag,
        "banned_count": len(banned),
        "stats": stats,
        "samples_by_reason": {k: v[:30] for k, v in by_reason.items()},
    }

    if args.dry_run:
        if args.report:
            report_data["banned_tokens"] = [
                {"id": tid, "text": banned[tid][0], "reason": banned[tid][1]}
                for tid in sorted(banned)
            ]
            Path(args.report).write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.verify_only:
        ver = verify_patched_shard(src_lm_shard, output_dir / lm_shard_name, set(banned), sink_row)
        print("\nVerification PASS:", json.dumps(ver, indent=2))
        return

    if output_dir == source_dir:
        raise SystemExit("error: refusing to overwrite source directory in place")

    output_dir.mkdir(parents=True, exist_ok=True)
    hardlinked: list[str] = []
    for entry in sorted(source_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        src_real = entry.resolve()
        dst_path = output_dir / entry.name
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        if entry.name == lm_shard_name:
            continue
        if src_real.is_file():
            os.link(src_real, dst_path)
            hardlinked.append(entry.name)
        elif src_real.is_dir():
            shutil.copytree(src_real, dst_path)

    print(f"\nHardlinked {len(hardlinked)} unchanged files (0 extra disk space).")

    # Copy lm_head shard to a temp file and patch only lm_head.{weight,scales,biases} rows
    dst_lm_shard = output_dir / lm_shard_name
    tmp_lm_shard = output_dir / f".{lm_shard_name}.tmp"
    if tmp_lm_shard.exists():
        tmp_lm_shard.unlink()

    print(f"Copying {lm_shard_name} ({src_lm_shard.stat().st_size / 1e9:.2f} GB) for non-destructive patching...")
    shutil.copyfile(src_lm_shard, tmp_lm_shard)

    banned_sorted = sorted(banned.keys())
    with tmp_lm_shard.open("r+b") as f:
        for name in ("lm_head.weight", "lm_head.scales", "lm_head.biases"):
            info = hdr[name]
            rows, cols = info["shape"]
            itemsize = 4 if info["dtype"] == "U32" else 2
            row_bytes = cols * itemsize
            base = data_off + info["data_offsets"][0]

            f.seek(base + sink_row * row_bytes)
            sink_bytes = f.read(row_bytes)
            if len(sink_bytes) != row_bytes:
                raise RuntimeError(f"Short read for sink row {sink_row} of {name}")

            for tid in banned_sorted:
                f.seek(base + tid * row_bytes)
                f.write(sink_bytes)

    os.replace(tmp_lm_shard, dst_lm_shard)
    print(f"Patched {dst_lm_shard} successfully. Running byte-level integrity verification...")

    ver = verify_patched_shard(src_lm_shard, dst_lm_shard, set(banned), sink_row)
    print("Verification PASS:", json.dumps(ver, indent=2))

    # Verify all hardlinked shards still share exact inode with original blobs
    for name in hardlinked:
        if (source_dir / name).resolve().stat().st_ino != (output_dir / name).stat().st_ino:
            raise RuntimeError(f"Hardlink inode mismatch for {name}")
    print(f"Verified all {len(hardlinked)} hardlinked files share original read-only inodes.")

    report_data["verification"] = ver
    meta_path = output_dir / "zh-ban-patch-report.json"
    report_data["banned_tokens"] = [
        {"id": tid, "text": banned[tid][0], "reason": banned[tid][1]}
        for tid in banned_sorted
    ]
    meta_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.report:
        Path(args.report).write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full audit report to: {meta_path}")


if __name__ == "__main__":
    main()
