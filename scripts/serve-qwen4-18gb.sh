#!/usr/bin/env bash
set -euo pipefail

# Tuned Splash launcher for Apple M3 Pro (18 GB unified memory) serving Qwen4-35B-A3B
# with GPTQ 2/3-bit resident MoE, 2-step chained distilled DFlash2, and Splash-native
# 2-level PHOTON hierarchical context + Top-Down Coarse-Synced RecGen adaptive mode.
#
# Memory Profiles (MEMORY_PROFILE=12g|10g|legacy4bit):
#   - 12g (default)  : <= 12 GiB phys_footprint (leaves >= 6 GiB free for IDE/coding).
#                      100% RAM-resident GPTQ 2/3-bit MoE (zero SSD expert I/O, 1 cmd/cycle),
#                      zero SSD KV spill (--max-cache-disk 0), lanes=2, PLE cache 128M.
#   - 10g            : <= 10 GiB phys_footprint (leaves >= 8 GiB free for IDE/coding).
#                      Streams GPTQ 2/3-bit MoE from prepacked SPACK002 file, lanes=2, PLE 32M.
#   - legacy4bit     : Original 4-bit MLX checkpoint + SPACK001 streaming fallback.
#
# PHOTON & Speculative Modes:
#   - PHOTON_MODE=lossless   : 100% target-distribution-exact 2-step chained DFlash2 + PHOTON context.
#   - PHOTON_MODE=adaptive   : Confidence-gated Coarse-Fine RecGen logit-gap consensus (400+ tok/s at lanes=2).
#   - PHOTON_MODE=off        : Disables PHOTON adaptive acceptance & context compression.
#   - PHOTON_LOGIT_GAP=1.60  : Max target logit gap (nats) for adaptive Coarse-Fine consensus.
#   - CHAINED_DRAFT=auto     : 2-step chained DFlash2 (auto|on|off).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MEMORY_PROFILE="${MEMORY_PROFILE:-12g}"
PHOTON_MODE="${PHOTON_MODE:-lossless}"
PHOTON_LOGIT_GAP="${PHOTON_LOGIT_GAP:-0.75}"
CHAINED_DRAFT="${CHAINED_DRAFT:-auto}"
MODEL="${MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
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
USE_EXPERT_PACK="${USE_EXPERT_PACK:-auto}"
USE_DISTILLED_DRAFT="${USE_DISTILLED_DRAFT:-auto}"
PHOTON_ADAPTER="${PHOTON_ADAPTER:-auto}"

MIXED_ZH_BAN_DIR="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-mixed-zh-ban"
MIXED_SPACK="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-mixed-experts.spack"
LEGACY_ZH_BAN_DIR="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-4bit-zh-ban"
LEGACY_SPACK="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-4bit-experts.spack"
DISTILLED_DRAFT_DIR="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-Dflash2-ja-code"
DEFAULT_PHOTON_DIR="${HOME}/.cache/splash-patched/Qwen4-35B-A3B-photon"

case "${MEMORY_PROFILE}" in
  12g|12G)
    WEIGHTS_MODE="${WEIGHTS_MODE:-auto}"
    USE_EXPERT_PACK_DEFAULT="auto"
    MAX_MEMORY="${MAX_MEMORY:-12.0G}"
    MAX_CONTEXT="${MAX_CONTEXT:-16000}"
    RESIDENT_KV="${RESIDENT_KV:-16000}"
    MAX_CACHE_DISK="${MAX_CACHE_DISK:-0}"
    CONCURRENT_REQUESTS="${CONCURRENT_REQUESTS:-2}"
    PREFILL_CHUNKS="${PREFILL_CHUNKS:-1}"
    PLE_MEMORY="${PLE_MEMORY:-64M}"
    PREFERRED_MODEL_DIR="${MIXED_ZH_BAN_DIR}"
    PREFERRED_SPACK="${MIXED_SPACK}"
    ;;
  10g|10G)
    WEIGHTS_MODE="${WEIGHTS_MODE:-auto}"
    USE_EXPERT_PACK_DEFAULT="auto"
    MAX_MEMORY="${MAX_MEMORY:-10G}"
    MAX_CONTEXT="${MAX_CONTEXT:-16000}"
    RESIDENT_KV="${RESIDENT_KV:-16000}"
    MAX_CACHE_DISK="${MAX_CACHE_DISK:-0}"
    CONCURRENT_REQUESTS="${CONCURRENT_REQUESTS:-2}"
    PREFILL_CHUNKS="${PREFILL_CHUNKS:-1}"
    PLE_MEMORY="${PLE_MEMORY:-32M}"
    PREFERRED_MODEL_DIR="${MIXED_ZH_BAN_DIR}"
    PREFERRED_SPACK="${MIXED_SPACK}"
    ;;
  legacy4bit|4bit)
    WEIGHTS_MODE="${WEIGHTS_MODE:-auto}"
    USE_EXPERT_PACK_DEFAULT="auto"
    MAX_MEMORY="${MAX_MEMORY:-10G}"
    MAX_CONTEXT="${MAX_CONTEXT:-200K}"
    RESIDENT_KV="${RESIDENT_KV:-4K}"
    MAX_CACHE_DISK="${MAX_CACHE_DISK:-}"
    CONCURRENT_REQUESTS="${CONCURRENT_REQUESTS:-1}"
    PREFILL_CHUNKS="${PREFILL_CHUNKS:-1}"
    PLE_MEMORY="${PLE_MEMORY:-32M}"
    PREFERRED_MODEL_DIR="${LEGACY_ZH_BAN_DIR}"
    PREFERRED_SPACK="${LEGACY_SPACK}"
    ;;
  *)
    echo "error: MEMORY_PROFILE must be 12g, 10g, or legacy4bit (got ${MEMORY_PROFILE})" >&2
    exit 1
    ;;
esac

if [[ -z "${MODEL_DIR:-}" && "${USE_ZH_BAN}" != "0" ]]; then
  if [[ -f "${PREFERRED_MODEL_DIR}/config.json" ]]; then
    MODEL_DIR="${PREFERRED_MODEL_DIR}"
    echo "Using model checkpoint (${MEMORY_PROFILE}): ${MODEL_DIR}" >&2
  elif [[ -f "${LEGACY_ZH_BAN_DIR}/config.json" ]]; then
    MODEL_DIR="${LEGACY_ZH_BAN_DIR}"
    echo "Using fallback 4-bit zh-ban model: ${MODEL_DIR}" >&2
  fi
fi

if [[ -z "${DRAFT_MODEL:-}" && "${USE_DISTILLED_DRAFT}" != "0" && "${MEMORY_PROFILE}" != "legacy4bit" ]]; then
  if [[ -f "${DISTILLED_DRAFT_DIR}/model.safetensors" ]]; then
    DRAFT_MODEL="${DISTILLED_DRAFT_DIR}"
    echo "Using distilled 2-step chained DFlash2 draft: ${DRAFT_MODEL}" >&2
  fi
fi

EFFECTIVE_EXPERT_PACK="${USE_EXPERT_PACK}"
if [[ "${EFFECTIVE_EXPERT_PACK}" == "auto" && "${USE_EXPERT_PACK_DEFAULT}" == "0" ]]; then
  EFFECTIVE_EXPERT_PACK="0"
fi
if [[ -z "${SPLASH_EXPERT_PACK+x}" ]]; then
  if [[ "${EFFECTIVE_EXPERT_PACK}" == "0" ]]; then
    export SPLASH_EXPERT_PACK=0
  elif [[ -f "${PREFERRED_SPACK}" ]]; then
    export SPLASH_EXPERT_PACK="${PREFERRED_SPACK}"
    echo "Using prepacked MoE experts: ${SPLASH_EXPERT_PACK}" >&2
  elif [[ -f "${LEGACY_SPACK}" ]]; then
    export SPLASH_EXPERT_PACK="${LEGACY_SPACK}"
    echo "Using legacy prepacked MoE experts: ${SPLASH_EXPERT_PACK}" >&2
  fi
fi

if [[ -z "${SPLASH_PHOTON_ADAPTER+x}" && "${PHOTON_ADAPTER}" != "off" && "${PHOTON_ADAPTER}" != "0" && "${PHOTON_MODE}" != "off" ]]; then
  if [[ "${PHOTON_ADAPTER}" == "auto" ]]; then
    if [[ -f "${DEFAULT_PHOTON_DIR}/photon_adapter_mlx.safetensors" ]]; then
      export SPLASH_PHOTON_ADAPTER="${DEFAULT_PHOTON_DIR}"
      echo "Using Splash-native PHOTON sidecar: ${SPLASH_PHOTON_ADAPTER}" >&2
    fi
  else
    export SPLASH_PHOTON_ADAPTER="${PHOTON_ADAPTER}"
    echo "Using Splash-native PHOTON sidecar: ${SPLASH_PHOTON_ADAPTER}" >&2
  fi
fi

export SPLASH_PHOTON_MODE="${SPLASH_PHOTON_MODE:-${PHOTON_MODE}}"
export SPLASH_PHOTON_LOGIT_GAP="${SPLASH_PHOTON_LOGIT_GAP:-${PHOTON_LOGIT_GAP}}"
export SPLASH_CHAINED_DRAFT="${SPLASH_CHAINED_DRAFT:-${CHAINED_DRAFT}}"
if [[ -n "${PHOTON_DECODE_EXPERTS:-}" && -z "${SPLASH_PHOTON_DECODE_EXPERTS+x}" ]]; then
  export SPLASH_PHOTON_DECODE_EXPERTS="${PHOTON_DECODE_EXPERTS}"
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
  --weights "${WEIGHTS_MODE}"
  --max-memory "${MAX_MEMORY}"
  --max-context "${MAX_CONTEXT}"
  --max-concurrent-requests "${CONCURRENT_REQUESTS}"
  --prefill-chunks "${PREFILL_CHUNKS}"
  --resident-kv-context "${RESIDENT_KV}"
  --ple-memory "${PLE_MEMORY}"
  --kv-format int8
  --state-format bf16
  --cached-states int8
  --idle-release off
  --verify-rows auto
  --sampling-default "temperature=${SAMPLING_TEMP}"
  --sampling-default "top_p=${SAMPLING_TOP_P}"
  --sampling-default "top_k=${SAMPLING_TOP_K}"
  --sampling-default "min_p=${SAMPLING_MIN_P}"
  --sampling-default "presence_penalty=${SAMPLING_PP}"
  --sampling-default "repetition_penalty=${SAMPLING_RP}"
)

if [[ "${MAX_CACHE_DISK:-}" != "0" ]]; then
  ARGS+=(--persistent-cache)
fi

if [[ -n "${MAX_CACHE_DISK:-}" ]]; then
  ARGS+=(--max-cache-disk "${MAX_CACHE_DISK}")
fi

if [[ -n "${REASONING_EFFORT:-}" ]]; then
  ARGS+=(--reasoning-effort "${REASONING_EFFORT}")
else
  ARGS+=(--default-reasoning-effort "${DEFAULT_REASONING_EFFORT}")
fi

if [[ -n "${EXPERT_MEMORY:-}" ]]; then
  ARGS+=(--expert-memory "${EXPERT_MEMORY}")
fi

if [[ -n "${THINKING_TOKEN_BUDGET:-}" ]]; then
  ARGS+=(--thinking-token-budget "${THINKING_TOKEN_BUDGET}")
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
