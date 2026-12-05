# How AI-Rig Works End-to-End (`docs/HOW_IT_WORKS.md`)

This guide walks through what actually happens inside AI-Rig from process startup through prefill, multi-agent CoW forking, continuous-batch speculative decoding, constrained JSON masking, and streaming cleanup.

---

## 1. Startup & VRAM Packing (`bins/airig-serve/src/main.rs` → `Qwen4ExpEngine::load`)

When `./target/release/airig-serve` starts:

1. **CLI & Config Parsing**: Reads `config/nodes.toml` (listen address `127.0.0.1:8091`, `default_model`, node roster, Colab circuit breaker settings) and constructs `EngineConfig::default()` (2 read-only GGUF shards, `mtp-q2_0.gguf`, `config/expert_rank_qwen4exp.bin`, `kv_pages = 8192` (`131,072` tokens), `recr_slots = 5`, `max_chunk_tokens = 2048`, `spec_k = 4`, `vram_safety_margin_mb = 680`).
2. **Zero-Copy GGUF Mapping & Page-Cache Deduplication (`airig-gguf`)**: `GgufModelSet::open` memory-maps Shard 1 (`~55.1 GB`) and Shard 2 PLE (`~28.8 GB`) with `mmap` (`PROT_READ`), builds the tensor index, parses `Qwen4ExpHyperParams`, initializes `BpeTokenizer`, and builds `VocabBytes`. As dense trunk tensors (`4,502 MiB`) and the MTP sidecar (`947 MiB`) finish uploading to VRAM, `advise_dontneed_range` / `advise_dontneed_all` (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED` on inward-4KiB-aligned offsets) release their duplicate host page-cache folios (`~5.4 GiB` freed).
3. **CPU Pool & Seqlock PLE Setup (`airig-cpu`)**:
   - `PinnedPool::default_ryzen7700()` spawns 7 worker threads pinned to physical Zen 4 cores `1..=7` (leaving Core 0 for HIP dispatch/orchestration, CPU 8 for discrete GPU IRQs, and SMT CPUs 14/15 for `ColdMoeGpu::packer_pool`).
   - `PleGatherer::from_gguf` sets `POSIX_FADV_RANDOM` on Shard 2's file descriptor (disabling Linux's `128 KiB` VFS readahead on random 90-byte misses) and initializes a 1M-slot zero-write seqlock cache (`6.0 µs` warm gather, with an inline single-core fast path when `nt == 1`).
4. **HIP Initialization & Static Allocations (`airig-hip`, `airig-scheduler`)**:
   - `HipContext::init(0)` binds R9700 GPU 0, creates a non-blocking `HipStream`, and loads `gfx1201_ops.hsaco` (including `3 MiB` `FlashDecodeWorkspace` and `256 KiB` `TopkLogitsWorkspace`).
   - Uploads dense weights (`4,502 MiB`).
   - Allocates `SwarmStatePool` (`8,192` FP8 KV pages + `5` GPU `RecurrentSlot`s) and `SpecSnapBuffers` (`4` recurrent rollback snapshots) = `2,703 MiB`.
   - Allocates `ScratchBuffers` (`max_chunk_tokens = 2048`), `ColdMoeGpu` (with `h2d_stream`, `cur_d2h_stream`, 16 event pairs, and `packer_pool` on CPUs 14/15), and `MtpDraftEngine` (`947 MiB` with compact `49.1K` draft head and fused `hc_post_combine_rmsnorm`).
5. **Calibrated 48-Layer Hot-Expert Fill**:
   - Queries free VRAM via `hip.info()`, reserves `vram_safety_margin_mb`, and walks `config/expert_rank_qwen4exp.bin` (`AREX` frequency/byte rank order) to upload the highest-value experts across **all 48 layers** (`11,628 / 24,576` experts = `22,285 MiB` at `8,192` KV pages), leaving `~524 MiB` free VRAM headroom, then sequentially pre-warms cold CPU experts into the Linux page cache.
6. **Gateway Launch (`airig-router`)**:
   - `spawn_engine_worker` moves `Qwen4ExpEngine` onto the dedicated `"airig-engine-worker"` OS thread, calls `eng.hip.bind_thread()` once, writes the initial `TelemetrySnapshot`, and starts the Tokio TCP accept loop on `127.0.0.1:8091`.

---

## 2. Request Arrival, Coalescing & Session Prep (`crates/airig-router/src/server.rs`)

When an HTTP request arrives on `:8091`:

- **Non-Blocking Reads**: `GET /v1/status`, `/health`, and `/metrics` immediately read `Arc<RwLock<TelemetrySnapshot>>` and return without touching the engine thread.
- **Chat / Fork / Release Dispatch**:
  - `POST /v1/chat/completions` parses JSON, optionally routes to an enabled `colab_tailscale_openai` node (if `ColabCircuitBreaker::allow_burst` permits), compiles `SchemaDfa` / `CompiledGrammar` if `compact_grammar` or `response_format` is set, determines `session_id` and `ephemeral` (defaults to `true` when `session_id` is omitted), creates a `tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>`, and pushes `EngineCmd::Chat` onto the `mpsc` channel.
- **5 ms Arrival Coalescing**:
  - When `"airig-engine-worker"` is idle and wakes on an `EngineCmd::Chat`, it waits up to `COALESCE_WINDOW = 5 ms` (breaking early if `MAX_ACTIVE_SLOTS = 4` commands arrive) so concurrent swarm workers arriving together (e.g., from a parallel tool fan-out or barrier) enter the exact same admission pass.
  - `EngineCmd::Fork` and `EngineCmd::Release` bypass the `5 ms` wait when idle and flush any buffered `chat_batch` before executing so strict FIFO ordering is preserved.
- **CoW Fork, Persistent NVMe `.airs` Swap & Open-Turn ChatML Safety (`admit_chat_batch`)**:
  - Before creating or forking sessions in a batch, all batch `session_id`s and `parent_id`s are placed in a `protected` slice passed to `sweep_idle_and_lru` so admitting worker 3 can never LRU-evict worker 0 or their shared leader. Whenever `sweep_idle_and_lru` evicts a non-ephemeral session (idle timeout or recurrent-slot pressure), `DiskSessionCache` atomically writes its `AIRS` v1 snapshot (`tokens`, packed FP8 K/V + MTP KV pages, and GPU `RecurrentSlot`) to `${AIRIG_CACHE_DIR:-~/.cache/ai-rig}/sessions/g_<geom>/<sid>.airs` and transparently restores it (`~46 ms`) on future turns or forks.
  - Large leading `<|im_start|>system\n...<|im_end|>` prefixes (`>= 256` tokens, e.g. Pi's `6.7K` tool schema) are cached as `__syscache_<hash>__` in VRAM (`~426 µs` CoW fork) AND persisted to NVMe (`398 ms` end-to-end cold-restart TTFT vs `~5.1 s` cold prefill, with direct 1-slot load fallback when 4 active slots are already busy).
  - If `parent_session_id` is provided and the child session doesn't exist yet (or `reset_session: true`), `state_pool.fork_session` performs a sub-ms CoW fork (refcounting KV pages + async D2D copy of GDN/Conv1d/PLE/MTP states).
  - `build_prompt_ids` formats either the full `messages` array (new session) or the latest user turn (continuing/forked session). When `max_tokens == 0` (leader prefill-only), `add_generation_prompt = false` leaves the prefix cleanly terminated at `<|im_end|>\n`. If a continuation targets a truncated session whose last `<|im_start|>` is newer than its last `<|im_end|>`, it automatically prepends `<|im_end|>\n`.

---

## 3. Batched & Chunked Prefill (`prefill_sessions_batch` / `prefill_session`)

- **Single Session (`B = 1`)**: `prefill_session` splits `prompt_tokens` into chunks of up to `max_chunk_tokens = 2048` and runs `forward_trunk_single` per chunk:
  - Gathers 3-gram PLE embeddings on CPU (`PleGatherer`) and copies them to GPU.
  - Runs 48 layers: optional PLE dilated conv → pre-attn mHC → GDN recurrent step (36 layers) or Full GQA `DKQ=256` FP8 KV append + FlashAttention (12 layers) → post-combine RMSNorm → pre-FFN mHC → **3-Regime Hybrid MoE** (for `~1.9K` single-chunk prefill, Regime C runs `64×64` WMMA MoE on resident GPU experts overlapped with 16-slot `ColdMoeGpu` PCIe streaming packed by Core 0 + CPUs 14/15 and sparse CPU AVX-512 tail on CPUs 1..7).
  - Syncs MTP KV cache across the entire chunk in **1 pass** by lending idle trunk buffers to `MtpDraftEngine::process_accepted` via `MtpKvWorkBufs` (`kv_only = true`).
  - Evaluates the final LM head (`eval_tail_output_head`) to produce `first_tok` (applying `CompiledGrammar` logit masking if present).
- **Coalesced Multi-Session Batch (`2 <= B <= 16`, `sum(prompt_tokens) <= 2048`)**:
  - `prefill_sessions_batch` packs all `B` sessions' new turn tokens into one contiguous `forward_trunk_multi` pass (1 shared 48-layer weight read instead of `B` serial reads, plus Regime C domain-expert promotion across all `B` prompts when `total_nt > 64`).
  - Syncs each session's MTP KV, gathers each session's final hidden row into a contiguous `B`-row slice of `res_hc`, runs `eval_tail_output_head(B, B, need_logits)`, and samples all `B` `first_tok` values.
- **Post-Admission Synchronization**:
  - Each slot pushes `first_tok` (unless `max_tokens == 0` or `first_tok == eos`), advances `CompiledGrammar` via `g.advance_token(&eng.vocab_bytes, first_tok)`, emits the initial UTF-8 delta if `is_stream == true`, and resets `slot.t_decode = Instant::now()` after all coalesced admissions finish so sibling prefill latency never skews per-slot decode speed.

---

## 4. Continuous-Batch Speculative Decode Loop (`step_swarm_batch`)

On every iteration while `!active_slots.is_empty()`:

1. **Adaptive Speculation Depth**:
   - `1` active slot → `spec_k = default_spec_k` (`4`)
   - `2` active slots → `spec_k = min(default_spec_k, 2)`
   - `3–4` active slots → `spec_k = min(default_spec_k, 1)` (matching `SpecSnapBuffers::max_snaps = 4`)
2. **Drafting Phase**:
   - When `2..=8` slots have `k_budget == 1` and no grammar, `MtpDraftEngine::draft_step0_batch` drafts for all of them in **one batched MTP layer + `40.5K` draft head pass** and **one `stream.synchronize()`**.
   - Otherwise, `MtpDraftEngine::draft_tokens` drafts up to `k_budget` tokens per slot (stopping on EOS, `best_prob < 0.25` at step 0, `min_p = 0.45` later, or grammar completion), followed by exact 4-gram suffix extension from the last `2,048` session tokens when greedy & unconstrained.
3. **Unified Target Verification**:
   - `B = 1` calls `forward_trunk_single` on `[anchor_tok, d_0..d_{k-1}]`; `B > 1` calls `forward_trunk_multi` across all `sum(1 + k_b) <= 16` tokens in one 48-layer weight read (Regime A hybrid MoE overlapping GPU resident experts with 7-core AVX-512 misses).
   - Recurrent GDN, Conv1d, and PLE states are snapshotted at every candidate index into `SpecSnapBuffers`.
4. **Verification, GPU Top-K Rejection Sampling, Exact Rollback & MTP Sync**:
   - When `grammar.is_none()` and `temperature > 0` (`top_k <= 64`), `eval_tail_output_head` runs 2-stage GPU `topk_logits` (`< 1 KB` D2H instead of `5.0 MB` full-logit D2H), and `sample_or_verify_topk` combines top-1 fast acceptance (`d == ids[0]`) with exact residual rejection sampling (`u < p(d)`) after `top_p` nucleus renormalization. When a `CompiledGrammar` is active, full logits are masked via `SchemaDfa`.
   - If `drop_cnt = k_len - a > 0` drafts were rejected, `state_pool.rollback_tail` frees rejected KV tokens and GPU D2D copies restore exact `gdn_states`, `conv_states`, and `ple_state` from `snap_idx = so + a`.
   - `mtp_eng.process_accepted` updates MTP KV for the `a` newly accepted drafts (`anchor_tok` is already in MTP KV from step 0) and saves the target trunk's latest `res_hc` row into `slot.mtp_pending_h`.
5. **Streaming vs Non-Streaming Emission & Cleanup**:
   - If `slot.is_stream == true`, `emit_utf8_delta` decodes `slot.generated`, strips trailing `'\u{FFFD}'` while `!done`, and sends only new valid UTF-8 bytes as `ChatStreamEvent::Delta`, which Tokio immediately flushes as an OpenAI `chat.completion.chunk` SSE frame.
   - If `slot.is_stream == false`, intermediate decodes and channel wakeups are skipped; `tokenizer.decode` runs once on `done`.
   - Finished slots send `ChatStreamEvent::Finished { full_text, stats }`, immediately release KV/GDN state if `ephemeral == true`, and refresh `TelemetrySnapshot`.
