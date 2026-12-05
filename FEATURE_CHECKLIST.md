# AI-Rig Feature Checklist (`FEATURE_CHECKLIST.md`)

Status legend:
- `[x]` **Implemented & Verified** — live code + passing unit/GPU tests or live `:8091` verification on RDNA4 (`gfx1201`)
- `[~]` **Partial / Scaffolded** — configuration, types, or helper scripts present; awaiting additional hardware or runtime integration
- `[ ]` **Planned Roadmap** — targeted for multi-GPU and edge/Vulkan worker expansion

---

## 1. Model Loader, Quantization & Tokenizer (`crates/airig-gguf`)
- [x] Zero-copy `mmap` multi-shard GGUF v3 parser (`GgufModelSet`, Shard 1 + Shard 2 PLE + MTP sidecar) with `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` page-cache deduplication (`advise_dontneed_range` / `advise_dontneed_all`) and XDG data/cache discovery (`resolve_data_home`, `resolve_cache_home`)
- [x] Full 19-type quantization support (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, and `Q2_0 = 42`)
- [x] Exact dequant unit tests (`gguf_smoke`: `IQ4_NL`, `Q2_0`, IQ/K finite checks, live 2-shard + MTP verification)
- [x] Native `BpeTokenizer` with special token handling (`<|im_start|>`, `<|im_end|>`, EOS) and ChatML prompt formatting (`format_chat_prompt`)
- [x] `Qwen4ExpHyperParams` & `MtpHyperParams` GGUF metadata extraction
- [ ] Safetensors native FP8 loader (planned for GPU 1 native FP8 worker models such as `Qwen3.8-27B-FP8` / `Qwen3.6-35B-A3B-FP8`)

## 2. RDNA4 `gfx1201` HIP Kernels (`crates/airig-hip`)
- [x] Raw `libamdhip64` FFI + `build.rs` `hipcc --genco --offload-arch=gfx1201 -O3` HSACO build pipeline
- [x] `HipContext`, `HipStream`, `HipEvent`, `DeviceBuffer`, `PinnedHostBuffer` (`24.06 GB/s` H2D verified), `HipGraphExec` (`12.36 µs` launch verified)
- [x] 13-quant dense GEMV / GEMM + RDNA4 WMMA (`32×32`, `64×64`, 2-tile `BN=128`, `18.3×` speedup vs SIMT verified)
- [x] Bucketed MoE GPU kernels (`moe_topk_buckets_pack`, `moe_gate_up_bucketed`, `moe_down_bucketed_write`, `moe_reduce_topk`)
- [x] RDNA4 `64×64` WMMA MoE kernels (`moe_wmma_gate_up_q_impl`, `moe_wmma_down_q_impl` with `<= 16,384 B` static LDS + XOR-swizzled `out[64][64]`)
- [x] Fused mHC & norm kernels (`rmsnorm_f32_grouped`, `hc_post_combine_rmsnorm_f32`, `hc_down_silu_inject_bf16`, `hc_up_pregated_mt`, `shexp_gate_up_glu_mt`, `norm_gated_sigmoid_f32`)
- [x] Gated DeltaNet recurrent + snapshot kernels (`ssm_conv1d_silu_with_snap`, `gdn_step_with_snap_strided`, `ple_dilated_conv_silu_add_with_snap`) with exact rollback parity verified
- [x] Paged FP8 E4M3 `DKQ = 256` attention (`qkv_prep_rope_kv_fp8_strided`, GQA-8/12 Split-KV `attn_gqa_flash_decode_split_fp8_gfx12`, WMMA FlashAttention prefill, single-cycle RDNA4 `v_cvt_f32_fp8` decode)
- [x] Multi-row compact-vocab speculative argmax (`argmax_mapped_prob_f32`) & 2-stage GPU `topk_logits` (`topk_logits_stage{1,2}_f32`, `< 1 KB` D2H for `top_k <= 64`)
- [ ] Native `V_WMMA_F32_16X16X16_FP8_FP8` dense FP8 matrix path (for future FP8 worker models)
- [ ] Full HIP Graph capture of decode verify windows (low-level `HipGraphExec` verified; trunk capture deferred while dynamic CPU MoE overlap is active)

## 3. Zen 4 AVX-512 CPU Engine & Expert Ranking (`crates/airig-cpu`)
- [x] Runtime AVX-512 feature detection (`avx512f`, `avx512bw`, `avx512vnni`, `avx512vbmi`, `fma`)
- [x] AVX-512 VNNI/FMA quantized dot kernels across all 12+ live shard types (`cpu_smoke` verified against F32 reference)
- [x] `PinnedPool::default_ryzen7700()` pinning 7 physical worker cores (`CPUs 1..=7`) + `run_while_host` concurrent dispatch
- [x] 7-core cold-miss CPU MoE (`moe_ffn_cpu_missed_ext`: `73.9 µs` avg 1-cold-miss) and sparse compact prefill tail (`moe_ffn_cpu_sparse_compact_with_host`)
- [x] Per-Layer Embedding 3-gram hash gather (`PleGatherer`, `compute_ple_indices`: 1M-slot zero-write seqlock + `POSIX_FADV_RANDOM` `pread64` misses + `nt == 1` inline fast path, `6.0 µs` warm gather)
- [x] Binary `AREX` 48-layer hot-expert rank table (`load_expert_rank_table`, `save_expert_rank_table`, calibrated `config/expert_rank_qwen4exp.bin`)
- [ ] Dedicated `io_uring` (`O_DIRECT` + `READ_FIXED` QD256) layer-ahead PLE prefetcher (planned once 2TB Kingston Fury Renegade NVMe is installed)

## 4. Hybrid Model Engine & MTP Speculation (`crates/airig-models`)
- [x] Full 48-layer `Qwen4ExpEngine` serving `Qwen3.8-Flash-Next` (`IQ3_S`) with `48/48` GPU MoE layers (`12,385 / 24,576` experts in VRAM, `~91%` coding hit rate)
- [x] 3-regime hybrid MoE (`nt <= 16` decode overlap, `17..=64` domain promotion, `nt > 64` 16-slot `ColdMoeGpu` + 3-thread SMT `packer_pool` on CPUs 14/15 + sparse CPU tail)
- [x] `~1.9K` single-chunk prefill **`1,475.1 tok/s`** (`> 1,400` gate) & `~5.3K` multi-chunk prefill **`1,345.7 tok/s`**
- [x] `MtpDraftEngine` (`mtp-q2_0.gguf`, `947 MiB` VRAM, compact `49.1K` English/code draft head, fused `hc_post_combine_rmsnorm`, single-pass `MtpKvWorkBufs` trunk scratch reuse)
- [x] Exact greedy parity (`spec_k = 4` identical to `spec_k = 0`), GPU Top-K speculative rejection sampling (`sample_or_verify_topk`), solo `256`-tok **`72.61 tok/s`** (`temp=0.2`) / **`67.96 tok/s`** (`temp=0.0` at `131K` KV), and `6.7K`-prefix **`65.76 tok/s`** (`temp=0.2`) / **`66.30 tok/s`** (`temp=0.0`)
- [x] Exact 4-gram suffix extension inside `step_swarm_batch`
- [x] Batched multi-session trunk (`forward_trunk_multi`), batched multi-session prefill (`prefill_sessions_batch`), and batched `spec_k = 1` MTP drafting (`draft_step0_batch`)
- [x] Offline expert rank calibration mode (`airig-serve --calibrate-experts <OUT>`)
- [ ] Multi-GPU pipeline split (`--layer-split` across 2× R9700 for 100%-VRAM `IQ3_S` or 2-tier Architect + Worker)

## 5. CoW Radix KV + GDN Scheduler & Constrained Grammar (`crates/airig-scheduler`, `crates/airig-grammar`)
- [x] `SwarmStatePool`: paged FP8 E4M3 KV (`8,192` pages × `16` tok = `131,072` tok default) across 12 attention + 1 MTP layer, plus `5` GPU `RecurrentSlot`s and `4` `SpecSnapBuffers`
- [x] Sub-millisecond Copy-on-Write `fork_session` (`406–441 µs` live on R9700) with refcounted KV pages and exact GPU GDN/Conv1d/PLE clone
- [x] Atomic NVMe `.airs` session & `__syscache__` snapshots (`save_session_to_file` / `load_session_from_file`, `46.4 ms` load, `398 ms` cold-restart `6.7K` TTFT, bounded `AIRIG_DISK_CACHE_MB` LRU)
- [x] Exact KV + recurrent `rollback_tail` and `truncate_mtp_kv`
- [x] `SuffixDraftCache` (`batch.rs`)
- [x] Byte-level JSON Schema → DFA compiler (`SchemaDfa`, `CompiledGrammar`, `compact_v1_schema` 283 states, `22.4 µs` cached vocab mask)
- [ ] Cross-session prefix Radix hash sharing for un-forked independent requests with matching system prompts

## 6. Continuous-Batch Router, HTTP Gateway & CLI (`crates/airig-router`, `bins/`)
- [x] Dedicated `"airig-engine-worker"` OS thread with `mpsc::Sender<EngineCmd>` and non-blocking `Arc<RwLock<TelemetrySnapshot>>`
- [x] OpenAI-compatible `POST /v1/chat/completions` (JSON + real-time incremental UTF-8 SSE streaming, `response_format` `json_schema`/`json_object`, `compact_grammar`, `airig_stats`)
- [x] Anthropic-compatible `POST /v1/messages`
- [x] Swarm control endpoints: `POST /v1/swarm/fork`, `POST /v1/swarm/release` (`session_id` or `all: true`), `GET /v1/status`, `GET /health`, `GET /v1/models`, `GET /metrics` (Prometheus)
- [x] `5 ms` arrival coalescing (`MAX_ACTIVE_SLOTS = 4`), `admit_chat_batch` → `prefill_sessions_batch`, adaptive `spec_k` (`4 / 2 / 1`), **`114.01 agg tok/s`** end-to-end 4-worker swarm (`>= 95.0` gate)
- [x] `ephemeral` auto-release, `3600 s` idle sweep + capacity LRU eviction with automatic NVMe `.airs` spill/restore, `<|im_start|>system\n` `__syscache__` CoW + NVMe persistence, `max_tokens == 0` leader prefill, open-turn `<|im_end|>\n` guard
- [x] `airig-ctl` CLI (`status`, `models`, `fork`, `release <--all|SESSION_ID>`, `chat`, and 5-phase gated `bench`)
- [x] `SwarmConfig` TOML parser (`config/nodes.toml`) & `ColabCircuitBreaker` daily compute-unit cap (`router_smoke` verified)
- [~] Multi-node HTTP forwarding (`colab_tailscale_openai` forwarding implemented in `server.rs` + `colab/bootstrap_colab_tailscale.py` ready; general `openai_http` routing to `lan-worker-0` / `lan-worker-1` and live Colab end-to-end test pending active remote nodes)

## 7. Host Tuning, Mesh & Edge Deployment (`sys/`, `colab/`)
- [x] `sys/rig-tune.sh` (`--check`, `--dry-run`, `--apply`) auditing & tuning all 9 domains (TTM limit, `amd-pstate-epp` performance, discrete AMD GPU `COMPUTE` profile + runtime PM `on`, GPU IRQ → CPU 8 isolation, THP `madvise`/`defer`, VM sysctls, memlock/rtprio RLIMITs, NVMe `none` scheduler)
- [x] `sys/install-root.sh`, `sys/99-ai-rig.sysctl.conf`, `sys/99-ai-rig.limits.conf`, `sys/ai-rig-tune.service` (installed & verified on Ubuntu 24.04 + R9700)
- [~] `colab/bootstrap_colab_tailscale.py` private Tailscale proxy with `IDLE_SHUTDOWN_MIN` auto-`runtime.unassign()` (syntax verified via `--dry-check`; live Colab runtime burst awaiting user `TS_AUTHKEY`)
- [ ] `airig-vulkan` / `airig-edge` portable Vulkan CoopMat binary for auxiliary RDNA3/GCN/APU edge nodes
- [x] Full OpenAI tool-calling & reasoning gateway (`crates/airig-router/src/qwen_chat.rs` — Qwen3.8 GGUF template, streaming `<think>` -> `reasoning_content` + `<tool_call>` -> `tool_calls`, exact multi-turn KV+GDN prefix diffing)
- [x] Local Pi integration (`pi-extension/` — telemetry-driven `subagent` tool, `before_agent_start` swarm guidance, auto `/v1/swarm/release` cleanup, observation offload, ephemeral compaction, `ai-rig-serve.service` 131K KV pool)
- [ ] `airig-memory` embedded SQLiteGraph project semantic memory crate
