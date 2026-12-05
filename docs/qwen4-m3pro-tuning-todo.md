# Qwen4-35B-A3B-4bit (M3 Pro / 10 GB 枠 / 200K) チューニング作業メモ & 今後の TODO

## 1. 現状の到達点（2026-12-04 実測）

- **対象マシン**: MacBook Pro (Apple M3 Pro / 14-core GPU / 18 GiB RAM / NVMe ランダム読込上限 ~4.17 GB/s)
- **対象モデル**: `mlx-community/Qwen4-35B-A3B-4bit` (`--language-only`) + `RadixArk/Qwen4-35B-A3B-Dflash2`
- **起動スクリプト**: `scripts/serve-qwen4-18gb.sh`
- **日本語プリセット**: `presets/qwen4-ja-coding-system.txt`
- **ExpertStore 容量**: `3,435 / 10,240` スロット (**33.5%**, 5,920 MiB) — 最適化前 (~10%) から約 3.3 倍に拡大
- **コンテキスト運用**: 最大 200K (`204,800` トークン)。約 73K トークンまで RAM 常駐、74K〜204K は SSD スピル KV + Hot Block Cache (`487 MiB`)

### 実測ベンチマーク（`--max-memory 10G --resident-kv-context 4K --ple-memory 32M --prefill-chunks 1`）

| シナリオ | Decode 速度 | Prefill / TTFT | Expert ヒット率 | DFlash2 採択率 | `phys_footprint` |
|---|---:|---|---:|---:|---:|
| 日本語コーディング（ウォーム・キャッシュ済） | **35.31 tok/s** | TTFT 0.39 s | 87.7% | 80.8% (3.20 tok/cycle) | 9.48 GB |
| 日本語コーディング（初回） | **30.15 tok/s** | TTFT 2.04 s | 88.2% | 61.9% (2.62 tok/cycle) | 9.48 GB |
| 28K コンテキスト（未キャッシュ Prefill 直後） | **28.19 tok/s** | 356.0 tok/s | 87.1% | 75.3% (2.72 rows/cycle) | 9.75 GB |
| 89K コンテキスト（実スピル KV 発動・針探索） | **20.38 tok/s** | 346.6 tok/s | 87.9% | 63.4% (1.82 tok/cycle) | 10.16 GB (9.46 GiB) |

> 備考: 89K〜200K スピル時も含めて厳密に 10.0 GB (10進) 以下に抑える場合は `MAX_MEMORY=9.5G` を指定する。

### 今回適用済みの最適化

1. **QSA スクラッチの `--max-context` 追従**: 1M ネイティブ窓固定から 200K 上限サイズへ縮小（~270–310 MiB 削減）
2. **`--prefill-chunks` (1..4) と `--resident-kv-context` の追加**: プリフィル・スクラッチと常駐 KV 予約枠を縮小し ExpertStore へ再配分（~660+ MiB 削減）
3. **1 レーン向け `ExpertStore` ステージング縮小**: 256 枠 → 68 枠（~344 MiB 削減）
4. **MLX 9 ピース需要読込の LPT 優先化**: `512 KiB` コード読込を `32 KiB` scales/biases より先に投入し末尾遅延を削減
5. **プリフィル直後の `CostLine` 汚染防止**: 32 トークン以上のプリフィル直後の 2 サイクルを `CostLine` 更新から除外し、28K プリフィル後の検証行数低下（2.25 行固定）を解消
6. **サーバー側 `--system-prompt` / `--system-prompt-file` 追加**: プレフィックスキャッシュを 100% 維持したまま自然な日本語出力ルールを適用
7. **出力層 (`lm_head`) 行置換による中国語トークン出力抑制**: `scripts/patch-qwen4-zh-ban.py`
   - `tie_word_embeddings: False` を活かし、`model-00001..00006.safetensors` はハードリンク共有（追加消費 0 GB）、`model-00007-of-00007.safetensors`（1.07 GB）のみコピーして `lm_head.{weight,scales,biases}` の **28,075 / 248,320 行（11.31%）**（JIS 外簡体字 24,591 + 中国語専用 JIS L2 漢字 491 + 日本語誤爆ゼロの中国語熟語・機能語 2,993）を収束シンク行 `248175`（`<|vision_pad|>` とコサイン類似度 `0.999971`）で置換。
   - ターゲット本体と `DFlashDraft` が `lm_head` を共有するため 0 ms オーバーヘッドで両方に効き、入力埋め込み（中国語読解）および他テンソル（782 MB）は 1 バイトも変更なし。
   - 実測結果: 日本語コーディング（ウォーム）**36.75 tok/s**、医療/DB 専門解説（`temp=0.7`）**32.97 tok/s**、簡体字障害報告の読解→日本語回答（`temp=0.6`）**29.29 tok/s**、28K 長文 **25.15 tok/s**（Prefill 373.6 tok/s）。敵対的簡体字プロンプトを含め **非 JIS 簡体字混入 0.000% / UTF-8 文字化け 0 件** を確認。
   - `scripts/serve-qwen4-18gb.sh` はパッチ済みディレクトリが存在すれば自動利用（`USE_ZH_BAN=0` で元の HF キャッシュに切替可）。

---

## 2. 今後の TODO（優先度順）

### [ ] TODO 1: DFlash2 ドラフトモデル (`Qwen4-35B-A3B-Dflash2`) の日本語コーディング向けファインチューニング / 追加蒸留（最優先）

- **狙いと根拠**:
  - 今回の実測で、Python コード中心の出力では DFlash2 が **3.2〜4.2 tok/cycle（30〜35 tok/s）** 採択されるのに対し、純粋な日本語の解説・バグ分析文では全行検証時 **25.8%（2.0〜2.3 tok/cycle → 20〜28 tok/s）** まで採択率が低下している。
  - 10 GB メモリ枠での SSD 読込は既に NVMe 理論帯域の約 85% に達しているため、**1 サイクルあたりの採択トークン数を日本語文で 2.0 → 3.5+ に伸ばすこと**が、メモリ増加ゼロで実効スループット（35〜45 tok/s 帯）を押し上げる最も費用対効果の高い手段。
- **対象ドラフトの構造**:
  - `RadixArk/Qwen4-35B-A3B-Dflash2`（5 層、16Q / 2KV ヘッド、block_size 8、重み約 0.79 GB）
  - ターゲット側の層 `[19, 23, 27, 31, 35]` の hidden state を入力として次の 7 トークンを並列予測。
- **進め方**:
  1. **自己蒸留データの作成**:
     - `presets/qwen4-ja-coding-system.txt` を適用したターゲットモデル (`Qwen4-35B-A3B-4bit` または LoRA マージ済みモデル) から、日本語コーディング質問・コードレビュー・設計説明・バグ修正・ツール呼び出し応答のサンプル（数千〜数万件）を生成。
     - 必ずターゲットモデル自身の出力分布（on-policy / ターゲット生成テキスト）を教師にすることで、ドラフトとターゲットの分布一致率を最大化する。
  2. **DFlash2 学習パイプラインの準備・実行**:
     - 5 層・約 0.79 GB のみ更新（ターゲット本体は凍結）するため計算コストが軽い。
     - 既存の `RadixArk/Qwen4-35B-A3B-Dflash2` の重みから継続学習（英語・コードの既存性能を維持するため、英語コードデータも 30〜50% 混ぜる）。
  3. **Splash での実機評価**:
     - `DRAFT_MODEL=/path/to/qwen4-ja-dflash2 bash scripts/serve-qwen4-18gb.sh` で起動。
     - 特に **28K / 89K 日本語バグ解析** と **日本語コーディング解説** の `tokens_per_cycle`、`draft_acceptance_rate`、`decode_tokens_per_second` をベースラインと比較検証。

### [ ] TODO 2: 日本語 LoRA の構築・マージ（必要に応じて）と DFlash2 との整合手順

- **前提**:
  - Splash にはランタイム LoRA ローダがないため、LoRA を使う場合は `mlx_lm.fuse` 等でベース重みへマージして `MODEL_DIR=/path/to/merged-lora-mlx` で読み込む。
- **作業順序（重要）**:
  - 先にターゲット本体への LoRA 学習＆マージを確定し、**マージ後のターゲット出力を使って TODO 1 の DFlash2 ドラフトを微調整する**（順序が逆だと LoRA によるロジット変化で DFlash2 採択率が落ちる）。
  - LoRA 自体は低ランク（例: `r=8..16`）かつ KL 正則化や少数ステップで日本語の言い回し・指示追従のみ整え、コーディング能力とベース分布を壊さないこと。

### [ ] TODO 3: `presets/qwen4-ja-coding-system.txt` の実運用ブラッシュアップ

- 実際のコーディングエージェント（ツール呼び出し、diff 出力、長いマルチターン会話）で使いながら、以下を確認・微調整する：
  - ツール呼び出し JSON やコードブロックの構文崩れが起きないか
  - 日本語文中の不要な英単語混入や簡体字混入が再発しないか
  - `<think>` の長さが実務上ちょうどよいか（長考を抑えたい場合は `--thinking-token-budget` や `--default-reasoning-effort low` の併用を検討）

### [ ] TODO 4: 長文・高スループット運用の追加検証

- 200K 近辺（150K〜190K トークン）でのスピル KV 動作と TTFT / Decode 速度・`phys_footprint` の実測確認。
- 必要であれば `PREFILL_CHUNKS=2` と `1` の実務上の体感比較（初回プリフィル速度 vs デコード速度）。
- 4-bit MLX の 30〜35 tok/s をさらに大きく超えたい場合（45〜60+ tok/s 目標）の別案として、GGUF 2–3 bit 級（`IQ2_XXS` / `IQ3_XXS` 等で ExpertStore ヒット率 95%+ を狙う構成）の精度・速度トレードオフ検証。
