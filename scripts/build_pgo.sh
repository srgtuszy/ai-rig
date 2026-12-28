#!/usr/bin/env bash
set -euo pipefail

# AI-Rig 3-Stage Zen 4 + Fat-LTO + LLVM Profile-Guided Optimization (PGO) Builder
# Usage:
#   ./scripts/build_pgo.sh              # Offline + live :8091 5-phase benchmark PGO build
#   ./scripts/build_pgo.sh --offline    # CPU/tokenizer/GGUF/grammar/router unit-workload PGO build (no GPU required)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:---live}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"

SYSROOT="$(rustc --print sysroot)"
LLVM_PROFDATA="$(find "$SYSROOT" -name llvm-profdata -type f 2>/dev/null | head -n 1 || true)"
if [[ -z "$LLVM_PROFDATA" ]]; then
    LLVM_PROFDATA="$(command -v llvm-profdata || true)"
fi
if [[ -z "$LLVM_PROFDATA" ]]; then
    echo "ERROR: llvm-profdata not found. Run: rustup component add llvm-tools" >&2
    exit 1
fi

PGO_DIR="$REPO_ROOT/target/pgo-profiles"
rm -rf "$PGO_DIR"
mkdir -p "$PGO_DIR"

echo "[1/4] Building PGO-instrumented airig release binary (znver4 + Fat LTO + profile-generate)..."
RUSTFLAGS="-C target-cpu=znver4 -C profile-generate=$PGO_DIR" \
    cargo build --release --bin airig

echo "[2/4] Running deterministic offline PGO training workloads (Code-Intel, HSACO, tools)..."
LLVM_PROFILE_FILE="$PGO_DIR/airig-offline-%p-%m.profraw" \
    "$REPO_ROOT/target/release/airig" code-intel symbols "DeepSeekV41Engine" >/dev/null
LLVM_PROFILE_FILE="$PGO_DIR/airig-offline-%p-%m.profraw" \
    "$REPO_ROOT/target/release/airig" inspect-hsaco --filter moe_gate_up_bkt_mb >/dev/null
LLVM_PROFILE_FILE="$PGO_DIR/airig-offline-%p-%m.profraw" \
    "$REPO_ROOT/target/release/airig" serve --tool-list >/dev/null

evict_target_pagecache() {
    python3 -c '
import os
for r, _, files in os.walk("target"):
    for fn in files:
        try:
            fd = os.open(os.path.join(r, fn), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
' 2>/dev/null || true
}

if [[ "$MODE" != "--offline" ]]; then
    echo "[2b/4] Running live 5-phase GPU/CPU/NVMe inference PGO training workload..."
    WAS_ACTIVE=0
    if systemctl --user is-active --quiet ai-rig-serve.service 2>/dev/null; then
        WAS_ACTIVE=1
        systemctl --user stop ai-rig-serve.service
        for _ in $(seq 1 25); do
            VRAM="$(amd-smi metric -g 0 -m 2>/dev/null | awk '/USED_VRAM:/ {print $2; exit}')"
            if [[ "${VRAM:-99999}" -lt 250 ]]; then
                break
            fi
            sleep 1
        done
    fi

    PGO_LISTEN="${AIRIG_PGO_LISTEN:-127.0.0.1:18091}"
    evict_target_pagecache

    AIRIG_PGO_FLUSH_ON_TERM=1 \
    AIRIG_DSV41_PSR="${AIRIG_DSV41_PSR:-balanced}" \
    LLVM_PROFILE_FILE="$PGO_DIR/airig-live-%p-%m.profraw" \
        "$REPO_ROOT/target/release/airig" serve --config "$REPO_ROOT/config/nodes.toml" --listen "$PGO_LISTEN" --no-auth \
        >"$PGO_DIR/pgo_serve.log" 2>&1 &
    SRV_PID=$!

    cleanup_pgo_srv() {
        if kill -0 "$SRV_PID" 2>/dev/null; then
            kill -TERM "$SRV_PID" 2>/dev/null || true
            wait "$SRV_PID" 2>/dev/null || true
        fi
    }
    trap cleanup_pgo_srv EXIT

    READY=0
    for _ in $(seq 1 120); do
        if curl -sf "http://$PGO_LISTEN/health" >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 1
    done
    if [[ "$READY" -ne 1 ]]; then
        echo "ERROR: PGO training server failed to become healthy on $PGO_LISTEN" >&2
        tail -n 40 "$PGO_DIR/pgo_serve.log" >&2 || true
        exit 1
    fi

    LLVM_PROFILE_FILE="$PGO_DIR/airig-ctl-%p-%m.profraw" \
        "$REPO_ROOT/target/release/airig" ctl --addr "$PGO_LISTEN" status >/dev/null

    MODEL_ID="$(curl -sf "http://$PGO_LISTEN/v1/models" | python3 -c 'import json,sys; d=json.load(sys.stdin).get("data",[]); print(d[0]["id"] if d else "default")')"
    # Exercise prefill + solo MTP decode + SchemaDfa grammar + CoW fork + 2-agent fused batch + release
    curl -sf "http://$PGO_LISTEN/v1/chat/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$MODEL_ID\",\"session_id\":\"pgo-root\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a systems programming assistant specializing in Rust, AVX-512, and RDNA4 HIP kernels.\"},{\"role\":\"user\",\"content\":\"Write a concise Rust prefix_sum(&[i64]) -> Vec<i64> function and explain its loop invariants.\"}],\"max_tokens\":64,\"temperature\":0.0}" >/dev/null
    curl -sf "http://$PGO_LISTEN/v1/chat/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON status ok and lanes 32.\"}],\"max_tokens\":32,\"temperature\":0.0,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"st\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"status\":{\"type\":\"string\"},\"lanes\":{\"type\":\"integer\"}},\"required\":[\"status\",\"lanes\"],\"additionalProperties\":false}}}}" >/dev/null
    if curl -sf "http://$PGO_LISTEN/v1/swarm/fork" -H "Content-Type: application/json" \
        -d '{"parent_session_id":"pgo-root","child_session_ids":["pgo-c1","pgo-c2"]}' >/dev/null 2>&1; then
        curl -sf "http://$PGO_LISTEN/v1/chat/completions" -H "Content-Type: application/json" \
            -d "{\"model\":\"$MODEL_ID\",\"session_id\":\"pgo-c1\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a unit test for empty slice.\"}],\"max_tokens\":24,\"temperature\":0.0}" >/dev/null &
        C1_PID=$!
        curl -sf "http://$PGO_LISTEN/v1/chat/completions" -H "Content-Type: application/json" \
            -d "{\"model\":\"$MODEL_ID\",\"session_id\":\"pgo-c2\",\"messages\":[{\"role\":\"user\",\"content\":\"State the time complexity.\"}],\"max_tokens\":24,\"temperature\":0.0}" >/dev/null &
        C2_PID=$!
        wait "$C1_PID" "$C2_PID" || true
    fi
    curl -sf "http://$PGO_LISTEN/v1/swarm/release" -H "Content-Type: application/json" \
        -d '{"all":true}' >/dev/null || true

    kill -TERM "$SRV_PID"
    wait "$SRV_PID" || true
    trap - EXIT
    rm -f "$PGO_DIR/pgo_serve.log"
fi

echo "[3/4] Merging LLVM PGO execution profiles with $LLVM_PROFDATA..."
rm -f "$PGO_DIR/pgo_serve.log"
"$LLVM_PROFDATA" merge -o "$PGO_DIR/merged.profdata" "$PGO_DIR"/airig-*.profraw
ls -lh "$PGO_DIR/merged.profdata"

echo "[4/4] Building final PGO-optimized release workspace (znver4 + Fat LTO + profile-use)..."
RUSTFLAGS="-C target-cpu=znver4 -C profile-use=$PGO_DIR/merged.profdata -C llvm-args=-pgo-warn-missing-function=false" \
    cargo build --release --workspace
ln -sf airig "$REPO_ROOT/target/release/airig-serve"
ln -sf airig "$REPO_ROOT/target/release/airig-ctl"

if [[ "${WAS_ACTIVE:-0}" -eq 1 ]]; then
    evict_target_pagecache
    for _ in $(seq 1 20); do
        VRAM="$(amd-smi metric -g 0 -m 2>/dev/null | awk '/USED_VRAM:/ {print $2; exit}')"
        if [[ "${VRAM:-99999}" -lt 250 ]]; then
            break
        fi
        sleep 1
    done
    systemctl --user start ai-rig-serve.service
fi

echo "PGO release build complete: $REPO_ROOT/target/release/airig"
