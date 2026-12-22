# AGENTS.md — AI-Rig Engineering & Agent Guide

This file defines repository-specific architecture invariants, build/test commands, hardware guardrails, and performance gates for AI coding agents working in this repository (`v0.1.0`, MIT License).

---

## 1. Core Project Rules

- **Zero External Inference Runtimes**: AI-Rig is a bespoke Pure-Rust + raw `gfx1201` HIP (`libamdhip64`) + Zen 4 AVX-512 engine. Do **not** wrap, invoke, or depend on `llama.cpp`, vLLM, PyTorch, or external C++ inference wrappers in engine crates.
- **Read-Only Model Weights**: GGUF shards under `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/{models,mtp}` or paths in `config/nodes.toml` / `AIRIG_MODEL_SHARDS` / `AIRIG_MTP_PATH` are strictly **read-only**. Never modify, truncate, or delete model files.
- **Zero Compiler Warnings**: Every `cargo build --release --workspace` and `cargo test --release --workspace --no-run` across all workspace members must compile with **0 warnings**.
- **GPU & Process Cleanliness**:
  - Always use `amd-smi` (never `rocm-smi`) to inspect GPU memory and clocks.
  - Never use `pkill -f` on a substring that matches your own shell command line. Terminate live `airig-serve` instances with `pkill -KILL -x airig-serve` (or `systemctl --user stop ai-rig-serve.service`).
  - Do **not** run GPU-allocating tests (`airig-hip`, `airig-models`, `airig-scheduler`) while `ai-rig-serve.service` holds the 32 GiB R9700 VRAM; use `cargo test --release --workspace --no-run` to compile-check GPU test binaries without contention.
  - After live standalone tests or benchmarks, remove temporary logs (e.g., `/tmp/airig_*.log`) and verify `amd-smi metric -g 0 -m` shows `USED_VRAM < 200 MB` before finishing (unless leaving `ai-rig-serve.service` running for Pi).
- **Tooling**: Use `uv` for Python helpers, `podman` (never `docker`), and never execute `sudo` commands without explicit user confirmation.
- **Mandatory Self-Updated Docs, Merge & Push to `main`**: Whenever finishing any verified code, kernel, API, CLI, configuration, or benchmark change (unless the user explicitly requested a plan/audit/review-only task or no-commit mode), future coding agents MUST before concluding:
  1. **Self-Update All Docs**: Update `README.md`, `AGENTS.md` (benchmarks/gates, hardware invariants, subsystem map), `DESIGN.md`, `FEATURE_CHECKLIST.md`, and affected guides under `docs/` (`API_AND_CLI.md`, `HOW_IT_WORKS.md`, `OPERATIONS_AND_TUNING.md`, `MULTIMODAL.md`, `SELF_IMPROVING_LOOP.md`) / `knowledge/` to accurately reflect the live implementation and verified results.
  2. **Pass All Verification Gates**: Verify `cargo build --release --workspace` (`0` warnings), `cargo test --release --workspace --no-run` (`0` warnings), non-GPU unit/router tests, `(cd pi-extension && npm run check)`, and HSACO/GPU checks when safe (`USED_VRAM` uncontended).
  3. **Commit, Merge & Push to `main`**: Never commit `/target/`, `/backups/`, `.rocprofv3/`, `/tmp/`, `.pi/`, `config/nodes.toml`, or temporary symlinks. Commit clean changes on the working branch, merge cleanly into `main` (re-verifying after integrating any upstream `main` commits), and push `main` to `origin/main`. *(Note: the unattended nightly `autopilot/` service stays sandboxed on `autopilot/staging` by design.)*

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
# Release binaries & zero-warning compile check for all tests (GPU-safe)
cargo build --release --workspace
cargo test --release --workspace --no-run

# Fast unit & router config checks (no GPU model load)
cargo test --release -p airig-media -p airig-gguf -p airig-cpu -p airig-grammar -p airig-router -- --nocapture
cargo test --release -p airig-scheduler --lib -- --nocapture

# Pi extension typecheck & tests (Node v24 from ~/.nvm)
(cd pi-extension && npm run check)

# GPU kernel & CoW scheduler tests (~1 s, requires free GPU)
cargo test --release -p airig-hip -p airig-scheduler -- --nocapture

# Live model smoke & fidelity tests (requires free 32 GiB R9700 + model shards)
cargo test --release -p airig-models --test model_smoke -- --nocapture
cargo test --release -p airig-models --test deepseek41_smoke -- --nocapture
cargo test --release -p airig-models --test deepseek41_fidelity -- --ignored --nocapture
```

---

## 3. Verified Performance Gates (Do Not Regress)

Any change touching `airig-hip`, `airig-cpu`, `airig-models`, `airig-scheduler`, or `airig-router` must keep the relevant gates green:

### `Qwen4-35B-A3B` (`UD-Q5_K_XL`, `100%` VRAM, `229K` KV)
| Gate | Verified Result | Where Verified |
| :--- | :--- | :--- |
| Placement | `40/40` layers, **`10,240 / 10,240`** GPU experts, `mtp_enabled == true`, `free_vram_mb = 1116` (`>= 512`), `0` HSACO spills (`309/309`) | `airig-ctl bench` Phase 0 |
| Prefill (`1.4K` / `2.9K` / `6.35K`) | **`8,661.2–8,919.1 tok/s`** (`1,378` tok) / **`5,468.8–5,516.8 tok/s`** (`2,946` tok) / **`4,019.6–4,050.3 tok/s`** (`6,350` tok) | `airig-ctl bench` Phase 1a/1b/4a |
| Solo `256`-tok MTP Decode | **`180.60–181.85 tok/s`** (`moe_hit = 100.0%`, `mtp_accept = 62.1–63.3%`; `190.63` @ `71.6%`) | `airig-ctl bench` Phase 2 |
| `4×` CoW Fork & 4-Agent Swarm | **`329–334 µs` avg fork**, **`250.72–251.29 agg tok/s`** (`512` tok in `2,037–2,042 ms`) | `airig-ctl bench` Phases 4b–4c |

### `DeepSeek-V4.1-Flash-1214` (`748B`, `AREX-IQ2_TIERED` & `AREX-MXFP4_Q8_DENSE` + `DSpark` `spec_k=4`)
| Gate | Verified Result | Where Verified |
| :--- | :--- | :--- |
| Placement (`256K` All-VRAM) | `40/40` layers, **`2,172 / 15,360`** GPU experts, `3,718` DDR5 (`38.23 GiB`), `1,040` GTT tail slots (`9.24 GiB`), `free_vram_mb = 554`, `VmSwap = 0` | `airig-serve` `/v1/status` |
| Placement (`1M` Pinned-UVA) | `2,170 / 15,360` GPU experts (`+21 MiB` KV VRAM vs `256K`), `free_vram_mb = 552` | `airig-serve --kv-pages 65536 --recr-slots 1` |
| Cold `BF16` Mega-Slab Prefill | **`485.3 tok/s`** (`20,702` tok, `42.66 s`, **`+48.8%`** via `0`-ULP Layer-20 light-cone skip + 8-core `pack_warm_items`) / **`332.1 tok/s`** (`16,475` tok unskipped) / **`309.3 tok/s`** (`27,432` tok) | live `:8091` `256K` |
| NVMe `128`-Tok Radix KV | **`3.07 s` TTFT** (`20.6K` hit + `99`-tok tail edit) / **`1.55 s` TTFT** cross-restart (**`10,642 eff tok/s`**), **`31.4–34.6×`** (`428.4–481.5 ms`) in-session slab hit, **`16/16` lockstep parity** | `deepseek41_smoke`, live `:8091` |
| Decode (`AREX-IQ2_TIERED`, `spec_k=4`) | **`28.95 tok/s`** cold (`82.4%` hit, `83.7%` accept) / **`32.13 tok/s`** warm (`84.3%` hit; `20.20–27.81 tok/s` 64-tok sweep); live `:8091` SSE **`17.67 tok/s`** (`off`), **`13.78 tok/s`** `｜DSML｜` | `deepseek41_smoke`, live `:8091` |
| `H-AREX` Dual-Bank `Q8_0` Dense (`spec_k=4`) | `40/40` `Q8_0` dense (`7,569 MiB`) + **`380` `MXFP4` Bank A + `1,267–1,364` `ClassLRU` Bank B** (`1,647–1,744` GPU, `1,440` GTT `12.79 GiB`, `37.28 GiB` DDR5), **`22.98 tok/s` cold / `27.12 tok/s` warm** (`smoke`), **`27.09–28.98` Oracle / `19.66–20.54` `fenwick_tree`**, **`3.512–3.838` PPL** (`VmSwap = 0`) | `deepseek41_smoke`, `deepseek41_fidelity` |
| **`AREX-HAREX_H100_V1` + `DSpark-36E-V2-TrueMass-MXFP4`** (`190.34 GiB` Self-Contained Forged `H-AREX`) | `40/40` `Q8_0` dense (`7,569 MiB`) + **`2,679 MiB` `DSpark-36E-V2`** (`-1,141 MiB`, `0`-ULP 80-seq `<think>`+`code` slice) + **`380` `MXFP4` Bank A + `1,381` permanent + `+29` KV-lent (`270.1 MiB` `>64K` tail) `ClassLRU` Bank B** (`1,790` active GPU `<=64K`, `free_vram_mb = 518–544`, `VmSwap = 0`), **`2.537` Agg PPL** (`37/48` Top-1, `3/3 Screened==Full`), **`34.01 tok/s`** (`86.2%` accept) Oracle / **`29.27–29.80 tok/s`** 64-tok Rust sweep / **`16.77–18.39 tok/s`** (`69.6–78.9%` accept) live `:8091` `airig-ctl bench` (`256`-tok, **`2,068–2,368 tok/s`** `4.5K` Phase 1b; **`2,443.4 tok/s`** `5.6K` warm on `7d3e52b`) / **`12.22 tok/s`** (`49.0%` exact accept) live `:8091` `temp=0.7` Coupled Traversal Verification / **`13.16–14.83 tok/s` cold (`59.5–60.5%` accept, `+14%` vs V1) & `15.86–16.52 tok/s` warm** live `:8091` `<think>` 256-tok Rust codegen, **`18.09+ tok/s`** (`1.28×` / `+28.3%`, **`19.42` vs `18.48 tok/s` `+5.1%`** same-state `GK3`) at **`12/18` 6-pillar parity** (`JSD = 0.0102` nats, `100%` Top-5) | `deepseek41_smoke`, `deepseek41_fidelity`, `airig-ctl forge eval`, `airig-ctl bench` |
| **Opt-In Deterministic Tiered `PSR`** (`AIRIG_DSV41_PSR`, `arXiv:2610.34721`) | `AIRIG_DSV41_PSR=balanced` (`J=1, rows=2, λ=0.30/0.40`): **`28.52–30.56` cold / `36.28–37.71 tok/s` warm (`2.09×`)** live `:8091` `bench` (`7d3e52b` `sidecar=dual_5_1`: `28.52` cold `54.2%` hit / `36.28` warm `77.1%` hit, `5.6K` Phase 1b **`2,443.4 tok/s`**, **`-19.2%`** GPU kernel time `24,853 → 20,069 ms`, **`-24.0%`** launches `380,804 → 289,250`, `-77.8%` cold NVMe GB, critical lane flipped to `gpu_compute`), **`25.87` cold / `29.86 tok/s` warm (`2.07×`)** `<think>` Rust, **`27.00 tok/s` (`1.92×`)** 18-task avg at **`12/18` (`67%`) full 6-pillar parity** (`JSD = 0.0105` nats); `AIRIG_DSV41_PSR=turbo` (`J=0, λ=0.55/0.72`): **`41.49` cold / `47.05 tok/s` warm (`2.60×`)** live `:8091` `bench`, **`31.43` cold / `33.56 tok/s` warm (`2.51×`)** `<think>` Rust, **`32.73 tok/s` (`2.32×`)** 18-task avg at **`11/18` (`61%`)** (`VmSwap = 0`) | `airig-ctl bench --profile`, `airig-ctl forge eval`, `hip_smoke` |
| Uniform `MXFP4` + `Q8_0` Dense (`277.5 GiB`) | `AIRIG_DISABLE_HAREX=1`: **`1,070 / 15,360`** GPU `MXFP4` experts, **`3.129` Agg PPL** (`2.055` Rust `15/16` Top-1, `2.364` HIP), **`6.15–7.57 tok/s`** (`VmSwap = 0`) | `deepseek41_fidelity` |
| CoW Fork & Cleanup | **`296–654 µs`** fork (`< 2,000 µs` post-373-tok gate); `release --all` → `active_sessions == 0 && kv_pages_used == 0` | `deepseek41_smoke`, live `:8091` |

### `Qwen3.8-Flash-Next` (`model_smoke` Regression Gates)
| Gate | Target | Where Verified |
| :--- | :--- | :--- |
| GPU MoE Placement | `moe_gpu_layers >= 40` (`48/48`), `moe_gpu_experts >= 10,000` (`11,628–11,915`), `mtp_enabled == true`, `free_vram_mb >= 512` | `model_smoke` |
| `~1.9K` Single-Chunk Prefill | **`> 1,400.0 tok/s`** (`1,862–1,866` tok) | `model_smoke` |
| Solo `256`-tok MTP Decode | **`> 65.0 tok/s`**, `moe_hit >= 80%`, `mtp_accept >= 40%`, `spec_k=4 == spec_k=0` parity over 64 greedy tok | `model_smoke` |
| CoW Fork, Grammar & Swarm | `< 2,000 µs` fork, valid `SchemaDfa` JSON, `>= 95.0 agg tok/s` 4-agent swarm | `model_smoke`, `airig-ctl bench` |

---

## 4. Hard-Won Silicon & Architecture Invariants

Do **not** break these empirically proven RDNA4 (`gfx1201`) + Zen 4 (`Ryzen 7 7700`) optimizations without profiling evidence:

1. **RDNA4 LDS Occupancy, Local-Only Barriers (`barrier_lds`), `expf_hw`, `v_perm_b32` 4-Bit Unpack & Native `FP8`/`FP16`/`IU8` WMMA** (`crates/airig-hip/kernels/gfx1201_ops.hip`):
   - Keep static LDS `<= 16,384 B` (4 WG/WGP occupancy): `LutBuf<QT>` stays inside the `sh.s` union and the output tile uses XOR-swizzled `out[64][64]` (`col ^ (row & 31)`).
   - Keep pure-LDS workgroup barriers on `barrier_lds()` (`__builtin_amdgcn_fence(..., "workgroup", "local")` + `__builtin_amdgcn_s_barrier()`, cutting HSACO `global_inv scope:SCOPE_SE` from `378` → `3`) and softmax exponentials on `expf_hw()` (`__builtin_amdgcn_exp2f(x * log2e)`). Keep the 3 global-memory `__syncthreads()` in `moe_topk*_buckets_pack_f32` (with `__threadfence_system()` BEFORE `__syncthreads()` whenever `host_seq_out != nullptr` so all 8 waves flush PCIe writes before wave 0 signals `host_seq_out`).
   - Keep chunked 16-token FP16 WY-WMMA GDN prefill (`gdn_prefill_wy_wmma_gfx12`, `14,848 B` LDS, `0` spills, `rel_l2 = 2.81e-4` vs `gdn_step_f32`, opt-out `AIRIG_DISABLE_GDN_WY=1`), FP16 WMMA sparse QSA prefill (`attn_gqa_sparse_wmma_split_fp8_gfx12` for `n_tokens_q >= 32`, `14,976 B` LDS, `0` spills, `rel_l2 = 1.94e-4`, opt-out `AIRIG_DISABLE_SPARSE_WMMA=1`), native 16-head FP16-WMMA DeepSeek MLA (`dsv41_mla_attn_512_fp8_wmma_gfx12`, `128` threads, `13,136 B` LDS, `0` spills, `attn_dev_err = 1.61e-4`, `-34.3%` latency vs SIMT `dsv41_mla_attn_512_fp8_f32`, opt-out `AIRIG_DISABLE_MLA_WMMA=1`), exact IEEE-FP32 `float4`-tiled GEMM (`gemm_f32_tiled_gfx12`, `64×64×16`, `8,704 B` LDS, `0` spills, `rel_l2 = 7.43e-7`, `2.11×` faster F32 router/indexer prefill), fused dual-output decode GEMMs (`gemm_quant_dual` for `qkv+gate`, `q+kv`, and DeepSeek `q_a+kv`, `nt <= 8`), compile-time `Q8_0` `shexp_gate_up_glu_q8_0_mt{1,2,4,8}_f32` + nullable-gate `shexp_down_sigmoid_acc_q_mt_impl` (`rel_l2 = 6.78e-9`), and fused `mhc_post_combine_rmsnorm_noweight_f32` (`47` VGPRs, `64 B` LDS, `0` spills, `0.00e0` err, eliminating 92+ launches/step on DeepSeek-V4.1 + DSpark). Keep `gemm_wmma_64x64` (`64×128`, 3 waves/SIMD) default over opt-in `gemm_wmma_128x128` (`AIRIG_ENABLE_WMMA_128=1`, 2 waves/SIMD).
   - Keep `QT_MXFP4` routed through 3-instruction `v_perm_b32` E2M1→E4M3 (`mxfp4_4nib_to_e4m3`) and `QT_Q4_K`/`QT_Q5_K`/`QT_Q6_K` routed through `unpack_quant_8_fp8_ct<QT>` (`__builtin_amdgcn_cvt_pk_fp8_f32`) into native RDNA4 FP8 E4M3 WMMA (`moe_wmma_gate_up_fp8_impl` / `moe_wmma_down_fp8_impl`, `0` VGPR spills), plus zero-atomic BF16 MoE down (`moe_wmma_dn_bf16_*` + `moe_down_bkt_bf16_*` + vectorized `uint4` `moe_reduce_topk_bf16_add_f32` reusing dormant `scratch.conv_out` on `all_gpu` prefill layers with zero mid-layer `d2h_ev.synchronize()`, cutting `moe_wmma_dn_q6k` `4.11×`), 4-token register-blocked (`cs += 4`) specialized decode MoE kernels (`moe_gate_up_bkt_*` / `moe_down_bkt_w_*`), 32-bit `v_cvt_f32_ubyte` + branchless sign-XOR `IQ2_XXS`/`IQ2_S` unpack (`-17%` to `-20%` decode MoE latency) + specialized `moe_wmma_dn_iq2s` (`<= 16,384 B` LDS via L0-cached `D_IQ2S_GRID`), and fused `Q8_0` HC (`hc_down_silu_inject_q8_0_mt{1,2,4,8}`, `hc_up_pregated_q8_0_mt{1,2,4,8,16}_f32`, `hc_up_pregated_wmma_q8_0`, `rel_l2 = 2.35e-5`). Keep dense `Q8_0` WMMA (`gemm_wmma_64x64_q8_0` / `gemm_wmma_32x32_q8_0`) on compile-time `BF16` WMMA (do **not** route dense `Q8_0` through scalar-quantized `iu8` WMMA, which regresses `+152 ms`), keep attention WMMA (`attn_prefill_gqa_wmma_fp8_gfx12` / `attn_gqa_sparse_wmma_split_fp8_gfx12` / `dsv41_mla_attn_512_fp8_wmma_gfx12`) on `BF16`/`FP16` WMMA (quantizing `Q` and `P` to 3-bit-mantissa FP8 E4M3 degrades `rel_l2` to `2.3–5.9%`), keep `lut16_4nib_to_i8` (`v_perm_b32`) for `IQ4_NL`/`IQ4_XS` `gate+up` while leaving unclamped `IQ4_NL`/`IQ4_XS` `down` on `BF16` WMMA (`3.45e-3`), and keep `SPILLED=0` across all `309` HSACO kernels (`pack_w2bit_quant_gfx12` half-warp, `batched_head_gemm_quant_mt_impl` streamed `x`, `moe_down_resident_accum_f32` hoisted switch).
2. **Contiguous Scalar Loads in `hc_post_combine_rmsnorm_f32`** (`gfx1201_ops.hip`):
   - Keep contiguous scalar `reg_v[12]` loads; strided `float4` loads regressed `+11.6 ms`.
3. **2-Bit `iu8` WMMA `ScreenedLmHead` & Tiny-Row WMMA GEMM** (`gfx1201_ops.hip`, `crates/airig-hip/src/ops.rs`, `crates/airig-models/src/common.rs`):
   - Keep `n_rows >= 1` routed to `gemm_quant_wmma_32x32` where configured.
   - Keep Lloyd-Max 2-bit `iu8` WMMA screening + Top-512 exact rescoring (`head_screen_2bit_wmma_gfx12`, `head_pick_top4x128_f32`, `head_rescore_rows_f32`) for `ScreenedLmHead`.
4. **RDNA4 FP8 E4M3 & `SWA_RING_CAP = 256` Guards** (`gfx1201_ops.hip`):
   - Always decode FP8 E4M3 via single-element `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)` — do **not** use `__builtin_amdgcn_cvt_pk_f32_fp8` (ROCm LLVM bug `SWDEV-532959`).
   - Keep the `nt > 256` ring-write guard in `dsv41_store_kv_fp16` and the 512-element bitonic sort in `dsv41_radix_topk_i32` so top-512 indices stay deterministic across CoW forks and Radix restores.
5. **Zero-Stall Zen 4 `IQ*`/`MXFP4` VNNI & `io_uring` Async `O_DIRECT` Overlap** (`crates/airig-cpu/src/kernels.rs`, `crates/airig-models/src/deepseek41.rs`):
   - Keep 1-cycle 4-lane-replicated `_mm512_shuffle_epi8` (`vpshufb`) + balanced `-16 * a.sum` across all 8 `i32` lanes for 4-bit `MXFP4`/`IQ4_NL`/`IQ4_XS` (`82.34 GB/s`), `pack_u64x8_from_lut`, `pack_u32x16_from_lut`, branchless BMI2/SWAR `KSIGNS_IQ2XS`, `AtomicU8`-cached `has_avx512_vnni_bmi2()`, `vec_dot2_multi_q8_fast::<1..=5>`, and `#[inline]` (never `#[inline(always)]` on `#[target_feature]` fns — rustc rejects it). Do **not** reintroduce stack-array reloads (`_mm256_loadu_si256` after scalar stores) that stall Zen 4 store-to-load forwarding.
   - Keep worker-bound `IoUringDirectRing` (`URING_ENTRIES = 512`, `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN`, `IORING_REGISTER_FILES` `IOSQE_FIXED_FILE`, `IORING_REGISTER_BUFFERS` `IORING_OP_READ_FIXED` `<= 512 MiB` GTT iovecs, 1 MiB SQE dual-NVMe splitting, non-blocking `try_append_batch` delta SQE append + high-precision `> 90%` dual-drive `P2a` confident cold NVMe prefetch — do **not** loosen `P2a` to 3-way / `0.145`, which adds `+1.33 MB/visit` false-positive NVMe reads, and do **not** move `start_prestaged_regime_b` before FFN/Bank B/Bank A enqueue, which starves the GPU on `< 350`-tok Attention! + mutex-free `fallback_in_flight` wait fast-path), multi-token VNNI + `<= 8`-pair L3 sub-chunks + 8-core `0`-ULP CSR reduction in `moe_ffn_cpu_sparse_compact_with_host_clamped`, and `moe_ffn_cpu_missed_aos_clamped_async_cold` 64-tile work-stealing + `0`-ULP contiguous-prefix `Phase 2a` (`Down`) overlap. Do **not** busy-spin `hipEventQuery` on ROCm `ROCclr` (`+159 ms` PCIe HDP-flush/lock contention).
6. **3-Thread SMT `ColdMoeGpu` Packer + 7-Core AVX-512 Split** (`crates/airig-models/src/qwen4exp.rs`):
   - `PinnedPool::default_ryzen7700()` pins 7 workers to physical cores `1..=7`. `ColdMoeGpu::packer_pool` uses `PinnedPool::new(&[14, 15])` + Core 0 (`host_fn`). Do **not** revert to single-threaded packing.
7. **DeepSeek-V4.1 `H-AREX` Dual-Bank, `AREX-HAREX_H100_V1` Self-Contained Forge, `OASD-5`, Zero-SDMA HIP, GTT Tail Cache & `256K`/`1M` Split** (`crates/airig-models/src/deepseek41.rs`, `crates/airig-gguf/src/bin/airig-dsv41-quant.rs`, `crates/airig-hip/kernels/gfx1201_ops.hip`):
   - Keep `H-AREX` (`Dsv41GpuMoeHotBank` Bank A **`380` pinned Native `MXFP4` experts** / `38%` MoE VRAM cap on both companion and self-contained `ffn_*_exps_hot.weight` packs — raising default Bank A to `520` / `48%` starved `ClassLRU` Bank B by `-273` slots at `256K` KV and regressed 6-pillar throughput/score from `18.09 tok/s (12/18)` to `14.12 tok/s (9/18)`! + `Dsv41GpuMoeWeights` Bank B `ClassLRU` + single-pass `combined_e2s` `moe_reduce_topk` reduction + `advise_dontneed()` on `ffn_*_exps_hot.weight`) + **`DSpark-36E-V2-TrueMass-MXFP4`** (`2,679 MiB` VRAM `0`-ULP native `MXFP4`+`Q8_0` 80-seq `<think>`+`code` continuous routing-mass slice via `airig-dsv41-quant --dspark-compact --dspark-quant mxfp4 --dspark-keep-dense-q8 --dspark-keep-spec`; do **not** widen `DSpark` to `44E`, which takes `-47` `ClassLRU` Bank B slots, and do **not** apply REAM SwiGLU linear averaging or tail-KL entropy smoothing, which damps `p_top1` below `OASD-5`'s `0.22` threshold) + **`OASD-5`** (zero-SDMA `head_argmax_512` `h_draft_id_prob` Top-1 softmax pruning at uniform `0.22` + high-confidence `>= 0.48` 5th block-diffusion token `d_5` + elided `dsv41_dspark_conf` launches when `spec_min_p == 0.0`; do **not** bump `<think>` `OASD` to `0.27`, which prunes valid `airig-ctl bench` Phase 2 `<think>` drafts) + zero-SDMA `dsv41_hc_apply_pre_dual` + fused `moe_topk_sqrtsoftplus_buckets_pack_f32`.
   - In `airig-dsv41-quant --apply-phase-b-deltas`, always preserve the 3.24M-token intra-layer AREX coordinate system `0..n_expert` (never re-sort intra-layer `[0..k_lora)` across `[k_lora..n_expert)` using 32K-token tap counts) and pass pre-AREX `config/expert_rank_deepseek41_coding.bin` to `--base-arex` so Unsloth imatrix rows map to their exact original experts.
   - Back `Dsv41DecodeTailCache` (`12.79 GiB` / `1,440` slots on `H-AREX` & `AREX-IQ2_TIERED`; `9.81 GiB` / `560` slots on uniform `>= 200 GiB` `MXFP4`) with driver-owned ROCm GTT `PinnedHostBuffer` (`hipHostMalloc`) rather than multi-BO `hipHostRegister` (`userptr`), avoiding Linux `amdkfd` MMU-notifier PTE revalidation stalls after `munmap()` (`fork_session` `643–654 µs` vs `4,336 µs`).
   - Keep 8-class `ClassLRU` (`CRF` half-life = 128, `host_backed_start = (k_slots * 3) / 4` preserving `skip_ranks = 5,600` sidecar cache hits), Regime B (`REGIME_B_MAX_T = 16` — do **not** split `49..=144` short prefills into multi-sweep `forward_trunk_single` chunks, which `2–3×` NVMe layer barriers; keep `nt > 16` on single-sweep Regime C with cross-layer `allow_lookahead`, `dual_write_h_cur` up to `256`, `Dsv41DecodeTailCache` GTT hit bypass, `320 + 55*f` µs multi-token VNNI CPU overlap on `17..=384`-tok prefills, and `cpu_exps` empty on `> 384`-tok slabs so `finish_cold_moe_layer` runs 8-core parallel `pack_warm_items` + R9700 `64×64` BF16 WMMA) + `0`-ULP Layer-20 exact backward light-cone prompt skip in `forward_trunk_slab_prefill` (**`485.3 tok/s`** at `20.7K`), 1-kernel fused `probe_active` `moe_topk_sqrtsoftplus_buckets_pack` + pinned `PinnedHostBuffer<i32>` DMA for `DSpark`/`idx_pos_tmp`, Min-Max Makespan Dual-Engine cIOD PCIe `h2d_stream` (`REGIME_B_MAX_PCI_EXPS = 6`, zero-copy GTT `next_l <= cur_l` offload priority + zero-alloc stack buffers + VRAM D2D promotion), static DDR5 warm pool (`34.7–37.3 GiB`), and `5:1` dual-NVMe `O_DIRECT` cold sidecar so `VmSwap` stays `0`.
   - Keep `comp_kv_fp8` in VRAM when `recr_slots * max_ctx <= 262_144` (or `<= 65_536` on uniform `>= 200 GiB` packs without `H-AREX`) and spill `comp_kv` to `PinnedHostBuffer` UVA above that threshold while keeping `idx_k_fp8` + `raw_kv` in VRAM. When `!comp_kv_uva && max_ctx >= 32_768`, **Dynamic KV→Bank B VRAM Lending** (`Dsv41GpuMoeLentBank`, `DSV41_LENT_SENTINEL = i32::MAX - 1`, opt-out via `AIRIG_DISABLE_KV_LENDING=1`) borrows the unused `> max_ctx / 4` tail (`270.1 MiB` / `+29` extra GPU experts at `256K` `recr_slots=1`, scaling per `recr_slot`) with zero dynamic `hipMalloc`/`hipFree` and instant reclaim before any KV write crosses `kv_lent_watermark`.
   - Keep **Exact Coupled Block / Traversal Verification** (`crates/airig-models/src/spec_verify.rs`, `arXiv 2505.12398`), full-history O(1) **`NgramCopyDrafter`** (`AIRIG_DISABLE_COPY_DRAFT=1` opt-out, cold-start guarded by `observations >= 4` when neural drafter is active), **`OnlineTrustTracker`** (`AIRIG_DSPARK_TRUST_BAR`, default `0.12`, measured-solo pace guard `solo_steps_seen >= 4`), **Lazy Grammar Redraw** (`AIRIG_DISABLE_LAZY_GRAMMAR=1` opt-out, screening grammar steps via `ScreenedLmHead` and redrawing `FullLogits` only on DFA violation), and **Coherent Host-Pinned Router Mailbox** (`PinnedHostBuffer::alloc_coherent` + 8-wave `__threadfence_system()` + `host_seq_out` atomic acquire spin with 2 ms `d2h_ev` fallback, opt-out `AIRIG_DSV41_EVENT_SYNC=1`) active on `DeepSeekV41Engine` and `Qwen4ExpEngine`.
   - Keep **Opt-In Deterministic Tiered Prefetch-Steered Routing (`PSR`)** (`moe_topk_sqrtsoftplus_psr_buckets_pack_f32`, `12,868 B` LDS, `0` spills, `Dsv41PsrConfig` via `AIRIG_DSV41_PSR=off|nvme|balanced|fast|turbo|psr`, `arXiv:2610.34721`) off by default (`0`-ULP exact routing for prefill and default decode) and strictly decode-scoped (`is_decode == true`), preserving unmodified `sqrt(softplus(logit))` weight renormalization across all 8 selected experts, 1-VGPR packed 4-tier residency (`gm.combined_e2s` + dirty-tracked `host_res_bits_dev` / `Dsv41DecodeTailCache::res_bits`), and Top-`J` leading-row rescue (`J=1, rows=2` in `balanced` for `12/18` 6-pillar parity @ `30.6–37.7 tok/s`; `J=0` in `turbo` for `41.5–47.1 tok/s` `bench` / `32.73 tok/s` 18-task avg).
8. **Single Engine Owner Thread & Effort-Aware `<think>` Ceilings** (`crates/airig-router/src/server.rs`, `dsv41_chat.rs`):
   - `EngineBackend` lives exclusively on `"airig-engine-worker"` (`hip.bind_thread()` once). Serve `/v1/status`, `/health`, and `/metrics` strictly from `Arc<RwLock<TelemetrySnapshot>>`.
   - Keep `!is_stream` decoding free of per-step `tokenizer.decode` and `tokio_mpsc` `Delta` wakeups.
   - Preserve DeepSeek-V4.1 effort-aware `<think>` token ceilings (`minimal: 128`, `low: 384`, `medium: 640`, `high: 2560` [env `AIRIG_DSV41_HIGH_THINK_CAP`, `0` = uncapped], `xhigh: 3072`, `max: 4096`, with `+64`-token soft sentence/paragraph landing [never bare single `\n`], newline-prefixed `\n</think>` mid-line close, and quoted `` `</think>` `` / `"</think>"` protection across stream parsers & server), the `256`-token rolling `PenaltyTracker` (`PENALTY_MAX_TOKEN_COUNT = 6`, special-token exemptions for `</think>` / EOS / `｜DSML｜`), bounded `repeat_streak` nudges (`freq <= 0.10`, `pres <= 0.65`, `temp <= 0.75`), the 28-token/12-distinct/4x non-adjacent `detect_thinking_loop` shingle guard, and the tool-marker-exempt 32-token post-think shingle loop guard.
9. **Pi Extension Prefix Invariance & Safe Anti-Loop Defaults** (`pi-extension/`):
   - Do **not** re-enable mid-history `context_edit` trashing inside disposable subagents (`isSubagent`) or below 75% context window on local AI-Rig sessions (`resolveLiveContextTrashPolicy`), and do **not** reintroduce recurring swarm-nudge prompts (`AIRIG_EXECUTION_DISCIPLINE`, `[AI-RIG SWARM NUDGE]`, parent `airig-checkpoint`). Keep static, turn-invariant Turn-0 tool pruning (`filterIrrelevantTools` removing dead `codegraph_*` in unindexed repos and AI-Rig intel tools outside `ai-rig`) and skill-check / ASD-STE100 guidelines in `before_agent_start` (`promptGuidelines`, 0 KV misses), keep autonomy-first `ToolLoopGuard` recovery (rolling `EXACT_WINDOW_SIZE = 24` executed-probe window, 4-step consecutive-block soft-recovery ladder before `terminate: true`, stagnant-output novel recovery, `DEFAULT_MAX_BURST_TURNS = 120`, `armBurstHalt()` resetting `boostLevel = 0`, bounded `applyAntiLoopSamplingBoost` `freq <= 0.08`/`pres <= 0.55`/`temp <= 0.65`, and `turn_end` proactive `ctx.compact({ onComplete })` auto-resume via `airig-compact-resume`), and keep `dsv41_oracle.json` vendored at `crates/airig-gguf/tests/fixtures/dsv41_oracle.json` (overridable via `AIRIG_DSV41_ORACLE`).
10. **Zero-Regression Multimodal Vision (`mmproj`), `gfx1201_vision.hiph` & 3D M-RoPE** (`crates/airig-media/`, `crates/airig-hip/kernels/gfx1201_vision.hiph`, `crates/airig-models/src/vision.rs`, `crates/airig-router/src/media_router.rs`):
   - Keep `mmproj` and document/PDF pipelines 100% Pure Rust + raw `gfx1201` HIP (`image`, `resvg`, `hayro`, `lopdf`, `zip`, `quick-xml`, `calamine` — no Poppler/PDFium/MuPDF/llama.cpp wrappers).
   - Keep all 10 vision, 3D M-RoPE, and modality-forked VL routing (`moe_topk_sqrtsoftplus_bias_vl_f32`) HIP kernels isolated in `crates/airig-hip/kernels/gfx1201_vision.hiph` with `vision_full_attn_wmma_gfx12` keeping static LDS `<= 16,384 B` (`5,888 B`) and `.private_segment_fixed_size: 0` via `#pragma unroll` over `D_TILES`, and keep `stride_w_cols = 1` on `rmsnorm_grouped` in `StreamedVisionEncoder::run_deepseek41v`. Any `.hip`/`.hiph` edit must verify 0 VGPR/SGPR/LDS/spill drift on all 237 baseline LLM kernels (`clang-offload-bundler` + `llvm-readelf --notes`).
   - Keep `StreamedVisionEncoder` borrowing dormant trunk prefill scratch (`0 B` permanent VRAM, `0` dynamic `hipHostMalloc`/`hipHostFree` so `amdkfd` `munmap()` MMU-notifier stalls stay absent), using `MADV_DONTNEED` on `>= 100 GiB` packs (`VmSwap = 0`).
   - Keep `<｜deepseek_image｜>` (`129_264`) masked as `DSV41_ENGRAM_DEAD (-1)` in `compute_engram_indices` and zeroed in `gather_token_engram_f32_into`.
   - Keep `qsa_prep_iq_rope` on 1D KV cache slot positions (`start_pos + i`) in `Qwen4ExpEngine` and `MtpDraftEngine`, while routing 3D Interleaved M-RoPE (`qkv_prep_mrope3d_kv_fp8_strided`) / `mrope_pos_delta` strictly to GQA RoPE.
   - Keep `mix_media_spans_into_hash` a zero-cost no-op when `spans.is_empty()` and keep `.airs` `AIRSMM01` trailers strictly optional/backward compatible.
   - Keep HTTP `read_http_request` bounded (`AIRIG_MAX_BODY_MB`), SSRF-guarded (`http(s)://` blocked, `file://` opt-in via `AIRIG_ALLOW_LOCAL_FILE_URLS=1`), and media/document ingestion on a 2-permit `spawn_blocking` semaphore off `PinnedPool` cores `1..=7` and off Core 0.

---

11. **Stealth Browser `web_browse` & Agent Skills Discovery** (`crates/airig-router/src/{browser,skills,tools,server}.rs`, `.agents/skills/web-browser-bot-bypass/`):
   - Keep `web_browse` on non-headless Chromium under Xvfb (`1920x1080`) with CDP control, `--disable-blink-features=AutomationControlled`, native user-agent (never a stale `Chrome/136` override), locale flags (`--lang=pl-PL`, `--accept-lang=pl-PL,pl,en-US,en`), `--disable-gpu`, and a persistent profile inside `~/snap/chromium/common` when snap-confined. Do **not** revert to `--headless=new` / `--dump-dom` for bot-protected sites (DataDome/Cloudflare/reCAPTCHA/hCaptcha detect headless mode).
   - Keep process-group cleanup (`ChildGuard` kills `-pid` with `SIGKILL`) for Chromium/Xvfb wrappers (`chromium-browser` execs `/snap/bin/chromium` -> `snap-confine` + real `chrome`), and keep `BROWSER_CONCURRENCY = 1` plus `spawn_blocking` off `PinnedPool` cores.
   - Keep Agent Skills discovery roots (`AIRIG_SKILLS_DIR`, `~/.agents/skills`, `~/.config/opencode/skills`, `~/.claude/skills`, `~/.pi/agent/skills`, repo-local `.agents/skills`, `.opencode/skills`, `.pi/skills`), YAML frontmatter validation (`name`, `description`, `disable-model-invocation`), `<available_skills>` catalog injection into OpenAI/Anthropic system prompts, and relative-path containment checks in `load_skill_file`.
   - Keep the bundled skill `.agents/skills/web-browser-bot-bypass/` (`SKILL.md`, `scripts/probe_browser.mjs`, `references/verification.md`, `references/cdp-protocol.md`) and verified Allegro evidence (`title = "Allegro - atrakcyjne ceny - Strona Główna"`, `resolved_url = https://allegro.pl/?dd_referrer=`, `blocked_by_challenge = false`).
   - Keep `airig-serve --tools-only` for offline `/v1/tools*` verification without loading a model.


## 5. Subsystem Navigation Map

| If you need to change… | Start here |
| :--- | :--- |
| GGUF shard parsing, `mmproj` discovery/metadata, standard `.safetensors` LoRA (`lora_safetensors.rs`), quant blocks, `deepseek41`/`qwen4exp`/`glm5next` metadata, tokenizers | `crates/airig-gguf/src/{gguf,mmproj,lora_safetensors,quant,deepseek41,qwen4exp,tokenizer}.rs` |
| Pure-Rust image/EXIF, `resvg` SVG, `hayro`+`lopdf` PDF, Office/spreadsheet ingestion, `deepseek41v`/`qwen3vl_merger` preprocessors | `crates/airig-media/src/{lib,pdf,office,preprocess}.rs` |
| DeepSeek-V4.1 tiered mixed-precision quantizer, Phase B `.safetensors` delta/self-contained `H-AREX` merger, `DSpark` compactor, AREX permutation | `crates/airig-gguf/src/bin/airig-dsv41-quant.rs` |
| Zen 4 AVX-512 zero-stall VBMI/VNNI `IQ*` dots, AoS async cold MoE, PLE/Engram (`129_264` mask), `PinnedPool`, `AREX` | `crates/airig-cpu/src/{kernels,ple,pool}.rs` |
| RDNA4 HIP/WMMA kernels (`ScreenedLmHead`, FP8 FA/MLA, Sinkhorn mHC, bitonic Radix top-k, isolated vision & 3D M-RoPE kernels) | `crates/airig-hip/kernels/{gfx1201_ops.hip,gfx1201_vision.hiph}`, `crates/airig-hip/src/{ops,runtime,ffi}.rs` |
| JSON Schema DFA compilation, `compact_v1_schema`, vocab bitmask | `crates/airig-grammar/src/dfa.rs` |
| Paged FP8 KV cache (GQA & MLA/KDA/KPool), 3D M-RoPE & `MediaSpanMeta`, CoW `fork_session`, `.airs` (`AIRSMM01`) NVMe swap, rollback | `crates/airig-scheduler/src/{radix_kv,mla_kv,batch}.rs` |
| `EngineBackend`, `DeepSeekV41Engine`, `Qwen4ExpEngine` + `MtpDraftEngine`, `Glm5NextEngine`, `ScreenedLmHead`, `spec_verify`, `StreamedVisionEncoder` | `crates/airig-models/src/{backend,deepseek41,qwen4exp,glm5next,mtp,spec_verify,common,vision}.rs` |
| `DeepSeek-V4.1` calibration/RL rollout tapper (`dsv41-tap --rollouts-jsonl`), 18-task 6-pillar verifier (`forge eval`), MoE surgery, exact-FP8 healing, Colab H100 Phase A/B & GRPO LoRA forge, nightly Antigravity SDK RLVR loop | `crates/airig-forge/src/{dsv41_tap,eval,recipe}.rs`, `bins/airig-ctl/src/forge_cli.rs`, `scripts/colab/{colab_orchestrate,train_rl_lora_h100}.py`, `scripts/rl/*.py` |
| Local HTTP/HTTPS/SSE server, native rustls TLS, Passkey-only WebAuthn auth, built-in web/Agent-Skill/custom tool registry, stealth Chromium/Xvfb `web_browse`, Agent Skills discovery (`skills.rs`), embedded Chat PWA, `/v1/conversations`, `/v1/files`, multimodal ingestion, coalescing batcher, `｜DSML｜`/Qwen/GLM parsers, `TelemetrySnapshot`, `/v1/trajectories*` | `crates/airig-router/src/{server,tls,auth,tools,browser,skills,web_ui,conversations,media_router,dsv41_chat,qwen_chat,glm_chat,config}.rs`, `crates/airig-router/web/`, `.agents/skills/web-browser-bot-bypass/` |
| Architecture, API, operations, multimodal, & self-improving loop docs | `docs/{API_AND_CLI,HOW_IT_WORKS,MULTIMODAL,OPERATIONS_AND_TUNING,SELF_IMPROVING_LOOP}.md` |
| 6-lane `CLOCK_MONOTONIC_RAW` trajectory profiler, `SOL%` analyzer, bottleneck classifier, `SysfsSampler` | `crates/airig-trace/src/{lib,analyzer,sysfs,store}.rs` |
| `:8092` Control Plane, Realtime Dashboard, Pi SDK self-improving loop, HSACO & Rust↔HIP intel, Model Scout | `autopilot/src/*.ts`, `autopilot/src/intel/*.ts`, `dashboard/{index.html,styles.css,app.js}`, `config/autopilot_goals.toml` |
| RDNA4/Zen4/H-AREX silicon playbooks, official ISA audits, `experiments.jsonl`, CLI tools | `knowledge/{*.md,experiments.jsonl}`, `.pi/skills/ai-rig-engineering/SKILL.md`, `scripts/airig-tools.mjs` |
| Agent Skills (`SKILL.md` + bundled scripts/references) & stealth browser bot-bypass playbook | `.agents/skills/web-browser-bot-bypass/{SKILL.md,scripts/probe_browser.mjs,references/*.md}` |
| Server flags & expert calibration corpus | `bins/airig-serve/src/main.rs` |
| CLI subcommands, `repack-glm5`, & 5-phase live benchmark | `bins/airig-ctl/src/main.rs` |
| Pi coding agent extension (`context_trash`, `loop_guard`, `subagent`, `offload`) | `pi-extension/{extensions/index.ts,src/*.ts,test/harness.test.ts}` |
| Linux kernel/GPU/IRQ/sysctl/systemd host tuning & nightly RL timer | `sys/{rig-tune.sh,install-root.sh,99-ai-rig.*.conf,ai-rig-tune.service,ai-rig-rl-nightly.service,ai-rig-rl-nightly.timer}` |
