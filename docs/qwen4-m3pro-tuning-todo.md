# Qwen4-35B-A3B-4bit (M3 Pro / 10 GB 枠 / 200K) チューニング作業メモ & 今後の TODO

## 1. 現状の到達点（2026-12-05 実測）

- **対象マシン**: MacBook Pro (Apple M3 Pro / 14-core GPU / 18 GiB RAM / NVMe 連続読込 ~5.46 GB/s)
- **対象モデル**: `mlx-community/Qwen4-35B-A3B-4bit` (`--language-only` + `zh-ban` 出力層パッチ + `SPACK001` プリパック済エキスパート) + `RadixArk/Qwen4-35B-A3B-Dflash2`
- **起動スクリプト**: `scripts/serve-qwen4-18gb.sh`
- **日本語プリセット**: `presets/qwen4-ja-coding-system.txt`
- **ExpertStore 容量**: `3,485 / 10,240` スロット (**34.0%**, 5,880 MiB / 1 チャンク, ステージング 40.5 MiB) — 最適化前 (~10%) から約 3.4 倍に拡大
- **コンテキスト運用**: 最大 200K (`204,800` トークン)。約 73K トークンまで RAM 常駐、74K〜204K は SSD スピル KV + Hot Block Cache (`487 MiB`)

### 実測ベンチマーク（`--max-memory 10G --resident-kv-context 4K --ple-memory 32M --prefill-chunks 1`、`SPACK001` プリパック有効 vs 無効）

| シナリオ | Decode（非プリパック） | Decode（`SPACK001` 有効） | 倍率 | Prefill / TTFT（有効） | `phys_footprint` |
|---|---:|---:|---:|---|---:|
| 日本語コーディング（初回） | 29.70 tok/s | **44.15 tok/s** | **1.49x** | TTFT 1.30 s | 9.32 GB |
| 日本語コーディング（ウォーム） | 30.77 tok/s | **48.17 tok/s** | **1.57x** | TTFT 0.30 s | 9.32 GB |
| 28K コンテキスト（未キャッシュ Prefill 直後） | 24.68 tok/s | **32.76 tok/s** | **1.33x** | **424.8 tok/s** (TTFT 65.5 s) | 9.72 GB |
| 28K 直後の再コーディング（キャッシュ掃出し後） | 31.38 tok/s | **40.60 tok/s** | **1.29x** | TTFT 0.33 s | 9.72 GB |

> 備考: 89K〜200K スピル時も含めて厳密に 10.0 GB (10進) 以下に抑える場合は `MAX_MEMORY=9.5G` を指定する。
> 非プリパック構成時の 89K スピル実測は 20.38 tok/s（Prefill 346.6 tok/s、`phys_footprint` 10.16 GB / 9.46 GiB）。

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
8. **MoE エキスパートのプリパック連続ファイル (`SPACK001`) + 直接スロット `preadv` ロード**: `scripts/build-expert-pack.py` + `runtime/model/ExpertStore.cpp`
   - 1 エキスパートあたり 9 回のランダム `pread`（512 KiB × 3 + 32 KiB × 6）＋ GPU `moe_expert_load` リパックカーネルを廃止し、Splash の MDGG0001 GPU プレーン配置へ事前変換した 16 KiB ページ整列の連続ファイル（1 エキスパート = 1,728 KiB = 108 ページ、全 10,240 エキスパート = 16.88 GiB）を生成。
   - 需要読込は `F_NOCACHE` + 6-iov `preadv()` でステージングを経由せず GPU スロットアリーナへ直接 DMA 転送（0 コピー・0 ms GPU リパック・全プリフィル 1 ラウンド完結）。
   - ステージングを 130.4 MB → 42.5 MB（24 先読み枠）へ縮小し、浮いた ~88 MB を ExpertStore へ還元（`3,435 → 3,485` スロット、+50 枠）。
   - 先読みも 4 ピース（512 KiB 連続）に統合されたことで decode 時の先読みヒット率が `10.8% → 19.5%` へ向上、ホストステップ `work_ms` 平均が `1.30 ms → 0.89 ms/load` へ短縮。
   - 生成コマンド: `.venv/bin/python scripts/build-expert-pack.py`（約 51 秒、出力 `~/.cache/splash-patched/Qwen4-35B-A3B-4bit-experts.spack`、先頭エキスパートのビット完全一致検証および `sampleFnv64` 照合付き）。
   - `scripts/serve-qwen4-18gb.sh` はパックファイルが存在すれば自動で `SPLASH_EXPERT_PACK` を設定（`USE_EXPERT_PACK=0` または `SPLASH_EXPERT_PACK=0` で無効化可）。
9. **Unharnessed × Docker 6 タスク評価 & サンプリング最適化**: `eval/unharnessed/` + `scripts/serve-qwen4-18gb.sh` + `presets/qwen4-ja-coding-system.txt`
   - 隔離 Docker (`linux/arm64`, Colima 2 GiB) 上の Unharnessed (`ipython` 1 ツール REPL) で 6 タスク実践コーディング評価スイートを構築・実測（実エージェント稼働時 **30.1〜33.5 tok/s**、75K コンテキスト実 KV スピル時 **36.2 tok/s**、簡体字混入 **0/596**、`phys_footprint` **9.3〜9.6 GB**）。
   - 6 プリセット比較の結果、思考予算による強制切断 (`--thinking-token-budget`) を使わず、`--default-reasoning-effort high` + `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.0` を既定化（`frequency_penalty` は DFlash2 ドラフトとの分布乖離で `tok/cycle` が半減するため非推奨）。また `presets/qwen4-ja-coding-system.txt` に `<think>` 内へのコード全文下書き抑止ルールを追記。
10. **`Looped-Qwen4-35B-A3B` (`v4` Pure-Recurrence Adapter) の Splash ネイティブ実装**: `runtime/metal/kernels/shared/hyper_connection.metal`, `runtime/ops/HyperConnection.{hpp,cpp}`, `runtime/model/{Qwen4Exp,Qwen4Steps,Qwen4ExpTarget,ModelDescriptor,ModelSizing}`, `scripts/serve-qwen4-18gb.sh`
    - `sliderforthewin/Looped-Qwen4-35B-A3B`（Open-Channel `v4`・24 MB・LoRA ゼロ・ベース重み 100% 非変更）を `runtime/engine` の行数増ゼロ (`35249 / 35249`) で実装。コア `L12..27` を `T=2`（56 層: 42 GDN + 14 QSA）または `T=3`（72 層: 54 GDN + 18 QSA）反復し、`FourStreamWorkspaceEntry`（`rms_match` + `delta_rms_match`）・`GroupedCrossPassMixer` (`[15, 19, 23, 27]`)・任意の `LoopCD-Hidden` を専用 Metal カーネルで実行。DFlash2 `target_layer_ids` を最終パス適用層へ自動リマップし、永続 KV キャッシュも `T=1/T=2/T=3` ごとに自動分離。
    - **Metal 数値検証**: `qwen4-kernels` に CPU 倍精度リファレンス比較テストを追加（copy: 0, cross-pass mixer: `max diff 0.000000`, LoopCD-Hidden: `1e-6`, workspace entry: `1.8e-5〜1.08e-4`）。`qwen4-kernels`, `expert-store`, `engine-memory-plan`, `check_architecture.py` 全件 PASS。
    - **M3 Pro 18 GB (`--max-memory 10G`, `SPACK001`, 200K context) 実機比較（同一 5 問・決定論 `effort=none, temp=0.0, pp=0.0`）**:
      - **`T=1` (40 層・既定)**: `3,485` スロット (34%), `phys_footprint` **8.90 GB**, 純デコード **40.6 tok/s** (最大 **43.7**), DFlash2 **3.86 tok/cyc**
      - **`T=2` (56 層・`LOOP_ADAPTER=t2`, 1.40× 深度)**: `3,110` スロット (30%), `phys_footprint` **8.61 GB**, 純デコード **32.4 tok/s** (最大 **35.3**), DFlash2 **3.98 tok/cyc**（1.4× の層数で速度低下は -20% のみ・30 tok/s 超を維持、非再帰 25K-node Tarjan SCC をゼロ CoT 一発 PASS）
      - **`T=3` (72 層・`LOOP_ADAPTER=t3`, 1.80× 深度)**: `2,898` スロット (28%), `phys_footprint` **8.37 GB**, 純デコード **25.6 tok/s** (最大 **28.4**), DFlash2 **3.80 tok/cyc**（同じく非再帰 25K-node Tarjan SCC をゼロ CoT 一発 PASS）
    - 起動例: `LOOP_ADAPTER=t2 bash scripts/serve-qwen4-18gb.sh` / `LOOP_ADAPTER=t3 bash scripts/serve-qwen4-18gb.sh`（既定は `off` で最大速度優先、`SPLASH_LOOP_ADAPTER=/path/to/dir`, `LOOP_DEPTH=`, `LOOP_CD_OMEGA=` も対応）。
11. **フェーズ分離サンプリング（`<think>` vs `</think>` 後）のネイティブ実装と最適化**: `runtime/model/Runtime.cpp` + `scripts/serve-qwen4-18gb.sh` + `eval/unharnessed/{entrypoint.sh,run_eval.py}`
    - `runtime/engine` の行数増ゼロ（`35249 / 35249`）で `SPLASH_POST_THINK_SAMPLING`（ランチャー env: `POST_THINK_SAMPLING`）を実装。プロンプト末尾の未閉じ `<think>` (`248068`) を検出し、`</think>` (`248069`) のコミットと同時に DFlash2 ドラフト提案・ターゲット検証・ペナルティ適用を一括切替（出力側でペナルティ OFF 時は GPU ペナルティカーネル自体をスキップ、`temperature=0.0` は厳密に greedy 維持）。
    - Unharnessed 評価ハーネスの既定を `max_tokens=65536` / `thinking=high` へ引き上げ（`len_stop=0` 解消）したうえで、ベースライン含む全 8 構成（P1〜P7）を M3 Pro 10 GB 枠で比較検証：
      - **既定採用（P6: Think `T=0.75, pp=1.0, rp=1.0` → Output `T=0.4, pp=0.0, rp=1.0`）**: 全 6 タスクで隠しチェック **33/34（97.1%、全 6 問のコードテスト 100% 通過）**、`t3_spec_impl_dag` を過去最速 **294.7 秒** で STRICT PASS (10/10)、完了タスク平均 **35.3 tok/s**（`2.93 tok/cyc`、コード生成ターン最大 `4.5 tok/cyc`）、日本語監査 **`zh_leak=0/877, kr=0`**、`phys_footprint` ≤9.76 GB。
      - **高速反復コーディング別案（P5: Think `T=0.6, pp=0.0, rp=1.05` → Output `T=0.3, pp=0.0, rp=1.0`）**: Thinking 限定 `repetition_penalty=1.05` により **4/6 STRICT PASS**（`t1` 97s, `t5` 147s, `t2` 648s, `t6` 659s）、隠しチェック **32/34（94.1%）**、ピーク **39.1 tok/s（`6.2 tok/cyc`）**、`zh_leak=0/1,029, kr=0`（ただし `rp` はプロンプト側にも作用するため `T>=0.75` との併用や反復プロンプトでは長考に注意）。
      - X 投稿再現（`P1: T=0.9, pp=0 → T=0.6, pp=0`）はマルチターンコーディング＋DFlash2 下では `T=0.9` が受理率低下（`2.09〜2.34 tok/cyc`）と長考膨張を招いたが、温度をコーディング最適域（`0.6〜0.75 → 0.3〜0.4`）へ調整＋出力ペナルティ完全 OFF にすることで精度・速度・日本語品質のすべてが単相ベースラインを上回った。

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
