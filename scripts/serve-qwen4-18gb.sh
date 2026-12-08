#!/usr/bin/env bash
set -euo pipefail

# Tuned Splash launcher for Apple M3 Pro (18 GB unified memory, <=10 GB budget)
# serving mlx-community/Qwen4-35B-A3B-4bit for 200K-context coding workloads.
#
# Key memory & throughput optimizations applied:
#   - --max-memory 10G              : Caps Splash Metal + PLE memory at 10 GiB (leaves ~8 GiB for macOS/IDE)
#   - --language-only               : Drops ~850 MiB vision tower
#   - --weights auto                : Quantizes any 16-bit projections to Q8_0 (half RAM & bandwidth)
#   - --max-context 200K            : Caps QSA scratch to 200K (~270-310 MiB saved)
#   - --max-concurrent-requests 1   : Scales ExpertStore staging to 1 lane (~344 MiB saved)
#   - --prefill-chunks 1            : Shrinks prefill group + spill floor (~580 MiB saved)
#   - --resident-kv-context 4K      : Avoids 2-extent rounding (+86 MiB freed for experts; still keeps ~72K resident via spill pool)
#   - --state-format bf16           : Halves GDN recurrent state bandwidth & memory
#   - --ple-memory 32M              : Compact PLE n-gram cache (~305K rows, +64 MiB freed for experts)
#   - --persistent-cache            : Preserves 200K session & system-prompt KV across restarts
#   - --idle-release off            : Keeps warm ARC expert cache resident while coding
#
# Environment overrides:
#   MODEL=mlx-community/Qwen4-35B-A3B-4bit   Model ID (or local alias with MODEL_DIR)
#   MODEL_DIR=/path/to/local-mlx             Optional local MLX dir (e.g. zh-ban patched or merged-LoRA)
#   USE_ZH_BAN=auto                          Auto-use ~/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban if present (0 to disable)
#   USE_EXPERT_PACK=auto                     Auto-use ~/.cache/splash-patched/Qwen4-35B-A3B-4bit-experts.spack if present (0 to disable)
#   SPLASH_EXPERT_PACK=/path/to/experts.spack Explicit prepacked SPACK001 file (0/off to disable)
#   LOOP_ADAPTER=off                         Optional Looped-Qwen4-35B-A3B v4 adapter: off | t2 (56L) | t3 (72L) | /path/to/dir
#   LOOP_DEPTH=                              Optional pass depth override (1..num_passes, forwarded to SPLASH_LOOP_DEPTH)
#   LOOP_CD_OMEGA=                           Optional LoopCD-Hidden omega in [0, 1] (forwarded to SPLASH_LOOP_CD_OMEGA)
#   DRAFT_MODEL=/path/to/custom-dflash2      Optional custom/fine-tuned DFlash2 draft
#   MAX_MEMORY=10G                           Metal+PLE budget (use 9.5G for strict <=10.0 GB decimal RSS)
#   MAX_CONTEXT=200K                         Context window (default: 200K)
#   PREFILL_CHUNKS=1                         1 (max decode speed) or 2 (faster cold long prefill)
#   RESIDENT_KV=4K                           Resident KV allowance ahead of experts (default: 4K -> ~72K resident via spill pool)
#   PLE_MEMORY=32M                           PLE row cache size (default: 32M = ~305K rows)
#   PORT=8000                                HTTP port
#   DEFAULT_REASONING_EFFORT=high            Default reasoning_effort (off/low/high/xhigh)
#   SAMPLING_TEMP=0.75                       Default temperature (thinking phase when POST_THINK_SAMPLING is active)
#   SAMPLING_TOP_P=0.95                      Default top_p
#   SAMPLING_TOP_K=20                        Default top_k
#   SAMPLING_MIN_P=0.0                       Default min_p
#   SAMPLING_PP=1.0                          Default presence_penalty (thinking phase only; cleared after </think>)
#   SAMPLING_RP=1.0                          Default repetition_penalty (try SAMPLING_TEMP=0.6 SAMPLING_PP=0.0 SAMPLING_RP=1.05 POST_THINK_SAMPLING="temperature=0.3,presence_penalty=0.0,repetition_penalty=1.0" for fast-coding RP preset)
#   POST_THINK_SAMPLING=temperature=0.4,presence_penalty=0.0,repetition_penalty=1.0
#                                            Post-</think> sampling overrides (forwarded to SPLASH_POST_THINK_SAMPLING; set "off" to disable)
#   SYSTEM_PROMPT_FILE=...                   Override Japanese system prompt file
#   NO_JA_PROMPT=1                           Disable default Japanese system prompt

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL="${MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
MAX_MEMORY="${MAX_MEMORY:-10G}"
MAX_CONTEXT="${MAX_CONTEXT:-200K}"
PREFILL_CHUNKS="${PREFILL_CHUNKS:-1}"
RESIDENT_KV="${RESIDENT_KV:-4K}"
PLE_MEMORY="${PLE_MEMORY:-32M}"
PORT="${PORT:-8000}"
DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-high}"
SAMPLING_TEMP="${SAMPLING_TEMP:-0.75}"
SAMPLING_TOP_P="${SAMPLING_TOP_P:-0.95}"
SAMPLING_TOP_K="${SAMPLING_TOP_K:-20}"
SAMPLING_MIN_P="${SAMPLING_MIN_P:-0.0}"
SAMPLING_PP="${SAMPLING_PP:-1.0}"
SAMPLING_RP="${SAMPLING_RP:-1.0}"
POST_THINK_SAMPLING="${POST_THINK_SAMPLING:-temperature=0.4,presence_penalty=0.0,repetition_penalty=1.0}"
SYSTEM_PROMPT_FILE="${SYSTEM_PROMPT_FILE:-${REPO_ROOT}/presets/qwen4-ja-coding-system.txt}"
USE_ZH_BAN="${USE_ZH_BAN:-auto}"
DEFAULT_ZH_BAN_DIR="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban"
USE_EXPERT_PACK="${USE_EXPERT_PACK:-auto}"
DEFAULT_EXPERT_PACK="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-4bit-experts.spack"

if [[ -z "${MODEL_DIR:-}" && "${USE_ZH_BAN}" != "0" && -f "${DEFAULT_ZH_BAN_DIR}/config.json" ]]; then
  MODEL_DIR="${DEFAULT_ZH_BAN_DIR}"
  echo "Using zh-ban patched model: ${MODEL_DIR} (set USE_ZH_BAN=0 for unpatched HF cache)" >&2
fi

if [[ -z "${SPLASH_EXPERT_PACK+x}" ]]; then
  if [[ "${USE_EXPERT_PACK}" == "0" ]]; then
    export SPLASH_EXPERT_PACK=0
  elif [[ -f "${DEFAULT_EXPERT_PACK}" ]]; then
    export SPLASH_EXPERT_PACK="${DEFAULT_EXPERT_PACK}"
    echo "Using prepacked MoE experts: ${SPLASH_EXPERT_PACK} (set USE_EXPERT_PACK=0 to disable)" >&2
  fi
fi

LOOP_ADAPTER="${LOOP_ADAPTER:-off}"
DEFAULT_LOOP_ROOT="${HOME}/.cache/splash-patched/Looped-Qwen4-35B-A3B"
if [[ -z "${SPLASH_LOOP_ADAPTER+x}" && "${LOOP_ADAPTER}" != "off" && "${LOOP_ADAPTER}" != "0" ]]; then
  case "${LOOP_ADAPTER}" in
    t2|T2) export SPLASH_LOOP_ADAPTER="${DEFAULT_LOOP_ROOT}/mlx/default_t2" ;;
    t3|T3) export SPLASH_LOOP_ADAPTER="${DEFAULT_LOOP_ROOT}/mlx/default_t3" ;;
    *) export SPLASH_LOOP_ADAPTER="${LOOP_ADAPTER}" ;;
  esac
  echo "Using Looped-Qwen4 adapter: ${SPLASH_LOOP_ADAPTER}" >&2
fi
if [[ -n "${LOOP_DEPTH:-}" && -z "${SPLASH_LOOP_DEPTH+x}" ]]; then
  export SPLASH_LOOP_DEPTH="${LOOP_DEPTH}"
fi
if [[ -n "${LOOP_CD_OMEGA:-}" && -z "${SPLASH_LOOP_CD_OMEGA+x}" ]]; then
  export SPLASH_LOOP_CD_OMEGA="${LOOP_CD_OMEGA}"
fi
if [[ -n "${POST_THINK_SAMPLING:-}" && -z "${SPLASH_POST_THINK_SAMPLING+x}" ]]; then
  export SPLASH_POST_THINK_SAMPLING="${POST_THINK_SAMPLING}"
fi

ARGS=(
  serve
  --model "${MODEL}"
  --port "${PORT}"
  --language-only
  --weights auto
  --max-memory "${MAX_MEMORY}"
  --max-context "${MAX_CONTEXT}"
  --max-concurrent-requests 1
  --prefill-chunks "${PREFILL_CHUNKS}"
  --resident-kv-context "${RESIDENT_KV}"
  --ple-memory "${PLE_MEMORY}"
  --kv-format int8
  --state-format bf16
  --cached-states int8
  --persistent-cache
  --idle-release off
  --verify-rows auto
  --sampling-default "temperature=${SAMPLING_TEMP}"
  --sampling-default "top_p=${SAMPLING_TOP_P}"
  --sampling-default "top_k=${SAMPLING_TOP_K}"
  --sampling-default "min_p=${SAMPLING_MIN_P}"
  --sampling-default "presence_penalty=${SAMPLING_PP}"
  --sampling-default "repetition_penalty=${SAMPLING_RP}"
)

if [[ -n "${REASONING_EFFORT:-}" ]]; then
  ARGS+=(--reasoning-effort "${REASONING_EFFORT}")
else
  ARGS+=(--default-reasoning-effort "${DEFAULT_REASONING_EFFORT}")
fi

if [[ -n "${MODEL_DIR:-}" ]]; then
  ARGS+=(--model-dir "${MODEL_DIR}")
fi

if [[ -n "${DRAFT_MODEL:-}" ]]; then
  ARGS+=(--draft-model "${DRAFT_MODEL}")
fi

if [[ "${NO_JA_PROMPT:-0}" != "1" && -f "${SYSTEM_PROMPT_FILE}" ]]; then
  ARGS+=(--system-prompt-file "${SYSTEM_PROMPT_FILE}")
fi

exec "${REPO_ROOT}/splash" "${ARGS[@]}" "$@"
