#!/usr/bin/env bash
# Resumable, read-only-safe DeepSeek-V4.1-Flash-1214 Path 1 Fetch & AREX Pack Pipeline
#
# Modes:
#   --mode lossless     (default) 284.62 GiB 100% lossless native MXFP4 experts + BF16 dense -> AREX-MXFP4_LOSSLESS
#   --mode lossless-q8            277.48 GiB 100% lossless native MXFP4 experts + Q8_0 imatrix dense -> AREX-MXFP4_Q8_DENSE
#   --mode hybrid                 ~235 GiB single-pass IQ3_S L02..39 gate/up + lossless MXFP4 down + Q8_0 dense -> AREX-PATH1_HYBRID
#   --mode fast                   ~202 GiB single-pass IQ3_XXS gate/up + IQ3_S down + Q8_0 dense -> AREX-PATH1_FAST
#   --dry-run                  verify URLs, disk space, and print commands without downloading/writing
#   --clean-raw                delete staging UD-Q8_K_XL-raw shards ONLY after successful AREX pack verification
#
# Invariants:
# - Strictly read-only on all existing model files (AREX-IQ2_TIERED, engram-MXFP8, dspark-IQ2_S).
# - Skips shard 00008-of-00009 (188.83 GiB Engram), reusing existing engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file.
# - Compacts dspark-Q8_0 (7.43 GiB) -> dspark-IQ2_XXS (~3.45 GiB) in a single pass (never double-quantizes dspark-IQ2_S).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_BASE="${AIRIG_DSV41_DIR:-${HOME}/models/deepseek-v4.1-flash-1214}"
HF_REPO="unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
MODE="lossless"
DRY_RUN=0
CLEAN_RAW=0
AREX_RANKS="${REPO_ROOT}/config/expert_rank_deepseek41_coding.bin"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-lossless}"
            shift 2
            ;;
        --base-dir)
            MODEL_BASE="$2"
            shift 2
            ;;
        --arex)
            AREX_RANKS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --clean-raw)
            CLEAN_RAW=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--mode lossless|lossless-q8|hybrid|fast] [--base-dir <dir>] [--arex <ranks.bin>] [--dry-run] [--clean-raw]" >&2
            exit 1
            ;;
    esac
done

case "${MODE}" in
    lossless)
        PROFILE_FLAG="--arex-lossless"
        OUT_SUBDIR="AREX-MXFP4_LOSSLESS"
        NEED_GIB=590
        ;;
    lossless-q8)
        PROFILE_FLAG="--arex-lossless-q8"
        OUT_SUBDIR="AREX-MXFP4_Q8_DENSE"
        NEED_GIB=582
        ;;
    hybrid)
        PROFILE_FLAG="--path1-hybrid"
        OUT_SUBDIR="AREX-PATH1_HYBRID"
        NEED_GIB=550
        ;;
    fast)
        PROFILE_FLAG="--path1-fast"
        OUT_SUBDIR="AREX-PATH1_FAST"
        NEED_GIB=515
        ;;
    *)
        echo "Unsupported --mode '${MODE}' (choose lossless, lossless-q8, hybrid, or fast)" >&2
        exit 1
        ;;
esac

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${ROCM_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export HF_XET_HIGH_PERFORMANCE=1

RAW_DIR="${MODEL_BASE}/UD-Q8_K_XL-raw"
OUT_DIR="${MODEL_BASE}/${OUT_SUBDIR}"
ENGRAM_FILE="${MODEL_BASE}/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
IMATRIX_FILE="${RAW_DIR}/imatrix_unsloth.gguf_file"
DSPARK_Q8_FILE="${RAW_DIR}/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
DSPARK_OUT_FILE="${MODEL_BASE}/dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf"

echo "=== DeepSeek-V4.1 Path 1 Pipeline (${MODE} -> ${OUT_DIR}) ==="
echo "  Repo root   : ${REPO_ROOT}"
echo "  Model base  : ${MODEL_BASE}"
echo "  AREX table  : ${AREX_RANKS}"
echo "  Engram reuse: ${ENGRAM_FILE}"

if [[ ! -f "${AREX_RANKS}" ]]; then
    echo "ERROR: missing AREX rank table at ${AREX_RANKS}" >&2
    exit 1
fi
if [[ ! -f "${ENGRAM_FILE}" ]]; then
    echo "WARNING: ${ENGRAM_FILE} not found; remember to pass --engram-path when serving." >&2
fi
if [[ -e "${OUT_DIR}" && -n "$(ls -A "${OUT_DIR}" 2>/dev/null || true)" ]]; then
    echo "ERROR: output directory ${OUT_DIR} already exists and is non-empty (read-only safety guard)." >&2
    exit 1
fi

mkdir -p "${MODEL_BASE}" "${RAW_DIR}"
AVAIL_KB="$(df -Pk "${MODEL_BASE}" | awk 'NR==2 {print $4}')"
RAW_USED_KB="$(du -sk "${RAW_DIR}" 2>/dev/null | awk '{print $1}' || echo 0)"
EFF_AVAIL_GIB="$(( (AVAIL_KB + RAW_USED_KB) / 1024 / 1024 ))"
echo "  Free disk   : $(( AVAIL_KB / 1024 / 1024 )) GiB (+ $(( RAW_USED_KB / 1024 / 1024 )) GiB already staged = ${EFF_AVAIL_GIB} GiB effective; need >= ${NEED_GIB} GiB)"
if (( EFF_AVAIL_GIB < NEED_GIB && DRY_RUN == 0 )); then
    echo "ERROR: insufficient free space (${EFF_AVAIL_GIB} GiB < ${NEED_GIB} GiB) on ${MODEL_BASE}" >&2
    exit 1
fi

QUANT_BIN="${REPO_ROOT}/target/release/airig-dsv41-quant"
if [[ ! -x "${QUANT_BIN}" ]]; then
    echo "[1/4] Building release airig-dsv41-quant..."
    if (( DRY_RUN == 0 )); then
        (cd "${REPO_ROOT}" && cargo build --release -p airig-gguf --bin airig-dsv41-quant)
    fi
fi

hf_fetch_rel_paths() {
    if (( $# == 0 )); then
        return 0
    fi
    echo "  [hf-xet] downloading $# file(s): $*"
    if (( DRY_RUN == 1 )); then
        return 0
    fi
    if command -v hf >/dev/null 2>&1; then
        hf download "${HF_REPO}" "$@" --local-dir "${RAW_DIR}"
    elif command -v uvx >/dev/null 2>&1; then
        uvx --from "huggingface_hub[hf_xet]" hf download "${HF_REPO}" "$@" --local-dir "${RAW_DIR}"
    else
        for rel_path in "$@"; do
            local dst_path="${RAW_DIR}/${rel_path}"
            local url="https://huggingface.co/${HF_REPO}/resolve/main/${rel_path}"
            mkdir -p "$(dirname "${dst_path}")"
            curl -fL -C - --retry 5 --retry-delay 5 -o "${dst_path}.part" "${url}"
            mv "${dst_path}.part" "${dst_path}"
        done
    fi
}

echo "[2/4] Fetching imatrix (0.73 GiB) + DSpark Q8_0 (7.43 GiB) and compacting DSpark -> IQ2_XXS..."
STEP2_NEED=()
[[ -s "${IMATRIX_FILE}" ]] || STEP2_NEED+=("imatrix_unsloth.gguf_file")
if [[ ! -s "${DSPARK_OUT_FILE}" && ! -s "${DSPARK_Q8_FILE}" ]]; then
    STEP2_NEED+=("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
fi
hf_fetch_rel_paths "${STEP2_NEED[@]}"

if [[ -s "${DSPARK_OUT_FILE}" ]]; then
    echo "  [cached] ${DSPARK_OUT_FILE} already exists; skipping DSpark compaction"
elif (( DRY_RUN == 1 )); then
    echo "  [dry-run] ${QUANT_BIN} --dspark-compact ${DSPARK_Q8_FILE} --imatrix ${IMATRIX_FILE} --dspark-quant iq2_xxs --out-file ${DSPARK_OUT_FILE}"
else
    "${QUANT_BIN}" \
        --dspark-compact "${DSPARK_Q8_FILE}" \
        --imatrix "${IMATRIX_FILE}" \
        --dspark-quant iq2_xxs \
        --out-file "${DSPARK_OUT_FILE}"
    if (( CLEAN_RAW == 1 )) && [[ -s "${DSPARK_OUT_FILE}" ]]; then
        rm -f "${DSPARK_Q8_FILE}"
    fi
fi

echo "[3/4] Fetching UD-Q8_K_XL trunk shards 1..7+9 (284.66 GiB; skipping 188.83 GiB shard 8 Engram)..."
SHARD_INDICES=(00001 00002 00003 00004 00005 00006 00007 00009)
SHARD_LIST=()
MISSING_SHARDS=()
for idx in "${SHARD_INDICES[@]}"; do
    rel="UD-Q8_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-${idx}-of-00009.gguf"
    dst="${RAW_DIR}/${rel}"
    SHARD_LIST+=("${dst}")
    if [[ -s "${dst}" ]]; then
        echo "  [cached] ${dst}"
    else
        MISSING_SHARDS+=("${rel}")
    fi
done
hf_fetch_rel_paths "${MISSING_SHARDS[@]}"

JOINED_SHARDS="$(IFS=:; echo "${SHARD_LIST[*]}")"
echo "[4/4] Packing AREX-permuted DeepSeek-V4.1 (${PROFILE_FLAG}) -> ${OUT_DIR}..."
if (( DRY_RUN == 1 )); then
    echo "  [dry-run] ${QUANT_BIN} --shards \"${JOINED_SHARDS}\" --imatrix \"${IMATRIX_FILE}\" --sort-experts-by-arex \"${AREX_RANKS}\" ${PROFILE_FLAG} --exclude-engram --out-dir \"${OUT_DIR}\""
    exit 0
fi

mkdir -p "${OUT_DIR}"
"${QUANT_BIN}" \
    --shards "${JOINED_SHARDS}" \
    --imatrix "${IMATRIX_FILE}" \
    --sort-experts-by-arex "${AREX_RANKS}" \
    ${PROFILE_FLAG} \
    --exclude-engram \
    --out-dir "${OUT_DIR}"

if [[ ! -s "${OUT_DIR}/expert_rank.bin" ]]; then
    echo "ERROR: ${OUT_DIR}/expert_rank.bin missing after pack; keeping raw staging directory." >&2
    exit 1
fi

if (( CLEAN_RAW == 1 )); then
    echo "[cleanup] Removing raw staging shards under ${RAW_DIR}/UD-Q8_K_XL and .cache (preserving imatrix)..."
    rm -rf "${RAW_DIR}/UD-Q8_K_XL" "${RAW_DIR}/.cache" "${DSPARK_Q8_FILE}"
fi

echo "=== Completed Path 1 Pack: ${OUT_DIR} ==="
echo "Verify fidelity & speed with:"
echo "  AIRIG_DSV41_DIR=\"${MODEL_BASE}\" cargo test --release -p airig-models --test deepseek41_fidelity -- --ignored --nocapture"
