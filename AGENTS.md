# AGENTS.md — AI-Rig Engineering & Agent Guide

This file defines repository-specific architecture invariants, build/test commands, hardware guardrails, and performance gates for AI coding agents working in this repository.

---

## 1. Core Project Rules

- **Zero External Inference Runtimes**: AI-Rig is a 100% bespoke Pure-Rust + raw `gfx1201` HIP (`libamdhip64`) + Zen 4 AVX-512 engine. Do **not** wrap, invoke, or depend on `llama.cpp`, vLLM, PyTorch, or external C++ inference wrappers in engine crates.
- **Read-Only Model Weights**: GGUF shards under `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/{models,mtp}` (or `AIRIG_MODEL_SHARDS` / `AIRIG_MTP_PATH`) are strictly **read-only**. Never modify, truncate, or delete model files.
- **Zero Compiler Warnings**: Every `cargo build --release` and `cargo test --release` across all workspace members must compile with **0 warnings**.
- **GPU & Process Cleanliness**:
  - Always use `amd-smi` (never `rocm-smi`) to inspect GPU memory and clocks.
  - Never use `pkill -f` on a substring that matches your own shell command line. Terminate live `airig-serve` instances with `pkill -KILL -x airig-serve`.
  - After live tests or benchmarks, always remove temporary logs (e.g., `/tmp/airig_serve_live.log`) and verify `amd-smi metric -g 0 -m` shows `USED_VRAM < 200 MB` before finishing.
- **Tooling**: Use `uv` for any Python helpers (`colab/`), `podman` (never `docker`), and never execute `sudo` commands without explicit user confirmation.
- **Git Hygiene**: Never commit `/target/`, `/backups/`, `.rocprofv3/`, or `/tmp/` artifacts. Do not create git commits automatically unless requested.

---

## 2. Build & Verification Environment

Always set `ROCM_PATH` (default `/opt/rocm`) and runtime library paths before invoking `cargo` or running binaries:

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

`crates/airig-hip/build.rs` compiles `kernels/gfx1201_ops.hip` via `hipcc --genco --offload-arch=${AIRIG_HIP_ARCH:-gfx1201} -O3` into `OUT_DIR/gfx1201_ops.hsaco` and embeds its path via `AIRIG_HIP_HSACO`.

### Standard Verification Commands
```bash
# Fast unit & router config check (no GPU model load)
cargo test --release -p airig-gguf -p airig-cpu -p airig-grammar -p airig-router -- --nocapture

# GPU kernel & CoW scheduler tests (~1 s)
cargo test --release -p airig-hip -p airig-scheduler -- --nocapture

# Full live Qwen4Exp + MTP smoke test (~14 s, loads 32 GiB R9700)
cargo test --release -p airig-models -- --nocapture

# Release binaries
cargo build --release
```

---

## 3. Verified Performance Gates (Do Not Regress)

Any change touching `airig-hip`, `airig-cpu`, `airig-models`, `airig-scheduler`, or `airig-router` must keep all gates green:

| Gate | Target | Where Verified |
| :--- | :--- | :--- |
| GPU MoE Placement | `moe_gpu_layers >= 40` (`48/48`), `moe_gpu_experts >= 10,000` (`11,628` at `8,192` KV pages), `mtp_enabled == true`, `free_vram_mb >= 512` (`524 MiB`) | `model_smoke`, `airig-ctl bench` Phase 0 |
| `~1.9K` Single-Chunk Prefill | **`> 1,400.0 tok/s`** (`1,862–1,866` tok, `<= max_chunk_tokens = 2048`) | `model_smoke` (~1,446 tok/s), `airig-ctl bench` Phase 1a (~1,443–1,475 tok/s) |
| Solo `256`-tok MTP Decode | **`> 65.0 tok/s`**, `moe_hit >= 80%`, `mtp_accept >= 40%` | `model_smoke` (~67–72 tok/s), `airig-ctl bench` Phase 2 (~68.0 tok/s at `131K` KV) |
| Speculative Greedy Parity | `spec_k = 4` token IDs **identical** to `spec_k = 0` over 64 greedy tokens | `model_smoke` |
| CoW KV + GDN/PLE Fork | **`< 2,000 µs`** (`~406–441 µs` observed) + NVMe `.airs` round-trip parity | `scheduler_smoke`, `model_smoke`, `airig-ctl bench` Phase 4b |
| Constrained JSON Grammar | Valid JSON object under `SchemaDfa` / `compact_grammar` | `grammar_smoke`, `model_smoke`, `airig-ctl bench` Phase 3 |
| 4-Agent Concurrent Swarm | **`>= 95.0 agg tok/s`** end-to-end wall clock across 4 Barrier-synced 128-tok workers (`~114.0 agg tok/s` observed) | `airig-ctl bench` Phase 4c |
| SSE & Session Cleanup | `>= 4` live SSE chunks; `POST /v1/swarm/release {"all":true}` → `active_sessions == 0 && kv_pages_used == 0` | `airig-ctl bench` Phases 4d–4e |

---

## 4. Hard-Won Silicon & Architecture Invariants

Do **not** break these empirically proven RDNA4 (`gfx1201`) + Zen 4 (`Ryzen 7 7700`) optimizations without `rocprofv3` profiling evidence:

1. **RDNA4 LDS Occupancy in `moe_wmma_down_q_impl`** (`crates/airig-hip/kernels/gfx1201_ops.hip`):
   - Keep static LDS `<= 16,384 B` (4 WG/WGP occupancy): `LutBuf<QT>` stays inside the `sh.s` union and the output tile uses XOR-swizzled `out[64][64]` (`col ^ (row & 31)`). Growing static LDS drops occupancy to 2 WG/WGP and stalls WMMA prefill.
2. **Contiguous Scalar Loads in `hc_post_combine_rmsnorm_f32`** (`gfx1201_ops.hip`):
   - Keep contiguous scalar `reg_v[12]` loads (`~34.1 ms` per profile). Vectorizing with `float4` strided across `hc` lanes regressed `+11.6 ms` due to L1/L2 cache-line thrashing.
3. **Tiny-Row WMMA GEMM Routing** (`crates/airig-hip/src/ops.rs`):
   - Keep `n_rows >= 1` routed to `gemm_quant_wmma_32x32` for BF16/quantized GEMMs where configured (`~24.8 ms` vs `~47.0 ms` on SIMT `gemm_quant_f32`).
4. **3-Thread SMT `ColdMoeGpu` Packer + 7-Core AVX-512 Split** (`crates/airig-models/src/qwen4exp.rs`):
   - `PinnedPool::default_ryzen7700()` pins 7 workers to physical cores `1..=7` for `moe_ffn_cpu_missed_ext` / `moe_ffn_cpu_sparse_compact`.
   - `ColdMoeGpu::packer_pool` uses `PinnedPool::new(&[14, 15])` (unused SMT siblings) + Core 0 (`host_fn`) to pack cold expert chunks concurrently with CPU sparse MoE (`missed.len() > 36`, `cpu_exp_cnt < 96`, `max_pre_prime = 2`). Do **not** revert to single-threaded packing (`+245–309 ms` H2D stall) or move packing synchronously ahead of CPU MoE (`+147 ms` regression).
5. **MTP Single-Pass Prefill Scratch Reuse & Compact Draft Head** (`crates/airig-models/src/mtp.rs`):
   - `MtpDraftEngine::process_accepted` accepts `Option<MtpKvWorkBufs<'_>>` so `> max_t (16)` prefills reuse idle trunk scratch buffers instead of running 30+ serial chunks. Keep `MtpKvWeights` split from `MtpScratch` to avoid Rust borrow/lifetime conflicts.
   - `MtpScratch::d_draft_out` / `h_draft_out` are sized `2 * dec_t` (`16` u32s) and `meta_cap` is `4 * 512 + 8 * max_kv_pages.max(64)` to support batched `draft_step0_batch`.
6. **VRAM Headroom, `SpecSnapBuffers` & Host Page-Cache Hygiene** (`crates/airig-models/src/qwen4exp.rs`):
   - Each GDN recurrent slot costs `~108 MiB` VRAM (`5 recr_slots + 4 spec_snaps + 8,192 KV pages = 2,703 MiB`). Keep `--recr-slots 5` and rely on `DiskSessionCache` (`.airs` NVMe swap) for idle/overflow sessions rather than inflating recurrent slots.
   - Keep `advise_dontneed` strictly on permanently GPU-resident dense and MTP weights (`~5.4 GiB`); do **not** drop swappable Clock MoE experts from the Linux page cache or call synchronous `madvise(MADV_WILLNEED)` on the engine worker thread during decode promotions (`hits >= 4`, max `2`/step).
   - On RDNA4 (`gfx12`), decode FP8 E4M3 via single-element `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)` — do **not** switch to `__builtin_amdgcn_cvt_pk_f32_fp8` (ROCm LLVM bug `SWDEV-532959`).
7. **Single Engine Owner Thread in `airig-router`** (`crates/airig-router/src/server.rs`):
   - `Qwen4ExpEngine` must live exclusively on the `"airig-engine-worker"` OS thread (`hip.bind_thread()` once at startup). Never lock the engine directly from HTTP `GET /v1/status`, `/health`, or `/metrics` handlers — serve them strictly from `Arc<RwLock<TelemetrySnapshot>>`.
   - Keep `!is_stream` decoding free of per-step `tokenizer.decode` and `tokio_mpsc` `Delta` wakeups; only emit UTF-8 deltas incrementally when `is_stream == true`.

---

## 5. Subsystem Navigation Map

| If you need to change… | Start here |
| :--- | :--- |
| GGUF shard parsing, quant block layouts, BPE tokenizer, ChatML template | `crates/airig-gguf/src/{gguf,quant,qwen4exp,tokenizer}.rs` |
| Zen 4 AVX-512 dot products, CPU MoE, PLE gather, `PinnedPool`, `AREX` ranks | `crates/airig-cpu/src/{kernels,ple,pool}.rs` |
| RDNA4 HIP/WMMA kernels, host launch wrappers, HIP runtime/streams/events | `crates/airig-hip/kernels/gfx1201_ops.hip`, `crates/airig-hip/src/{ops,runtime,ffi}.rs` |
| JSON Schema DFA compilation, `compact_v1_schema`, vocab bitmask | `crates/airig-grammar/src/dfa.rs` |
| Paged FP8 KV cache, CoW `fork_session`, GDN/Conv1d/PLE state slots, rollback | `crates/airig-scheduler/src/{radix_kv,batch}.rs` |
| `Qwen4Exp` trunk, 3-regime MoE, `ColdMoeGpu`, batched prefill/decode, `MtpDraftEngine` | `crates/airig-models/src/{qwen4exp,mtp,common}.rs` |
| HTTP endpoints, SSE streaming, coalescing batch scheduler, LRU eviction, Colab breaker | `crates/airig-router/src/{server,config}.rs` |
| Server flags & expert calibration corpus | `bins/airig-serve/src/main.rs` |
| CLI subcommands & 5-phase live benchmark | `bins/airig-ctl/src/main.rs` |
| Linux kernel/GPU/IRQ/sysctl/systemd host tuning | `sys/{rig-tune.sh,install-root.sh,99-ai-rig.*.conf,ai-rig-tune.service}` |
| Google Colab AI Ultra Tailscale burst proxy | `colab/bootstrap_colab_tailscale.py`, `config/nodes.toml` |
