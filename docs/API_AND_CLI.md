# AI-Rig Local HTTP API & CLI Reference (`docs/API_AND_CLI.md`)

Default local bind address: `http://127.0.0.1:8091` (configured via `[gateway].listen` in `config/nodes.toml` or `airig-serve --listen`).

---

## 1. Local HTTP Endpoints

### `GET /v1/status` and `GET /health`
Non-blocking read of the latest `TelemetrySnapshot` (never locks the GPU or stalls active batches).

Returns `status`, `engine`, `arch` (`deepseek41` / `qwen4exp` / `glm5-next`), `model`, `default_model`, `available_models` (with `id`, `aliases`, `loaded`), `swapping_to`, `gpu` (`total_vram_mb`, `free_vram_mb`, `dense_vram_mb`, `moe_vram_mb`, `mtp_vram_mb`, `kv_state_vram_mb`, `moe_gpu_experts`, `moe_total_experts`, `qsa_enabled`), `moe` (`hits`, `lookups`, `hit_rate`), `speculative` (`default_spec_k`, `drafts_proposed`, `drafts_accepted`, `accept_rate`), and `scheduler` (`kv_pages_used`, `kv_pages_total`, `kv_page_size`, `max_context_tokens`, `active_sessions`, `active_decode_slots`, `max_active_slots`, `max_recr_slots`, `cpu_pinned_workers`).

### `GET /v1/models`
Returns registered models and aliases from `config/nodes.toml` (plus `default`, `architect`, `worker`).

### `POST /v1/models/load`
Triggers an in-place GPU model hot-swap (`EngineCmd::SwapModel`) to any model ID or alias configured in `config/nodes.toml`. Drains active slots, spills non-ephemeral sessions to `.airs`, drops the old engine to free VRAM, and loads the target model.

### `GET /metrics`
Non-blocking Prometheus text exposition (`airig_vram_*`, `airig_kv_pages_*`, `airig_active_*`, `airig_moe_*`, `airig_mtp_*`, `airig_requests_total`, `airig_tokens_generated_total`, `airig_forks_total`).

### `POST /v1/chat/completions`
Local HTTP/SSE chat completions endpoint supporting:

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `default_model` | Registered model ID or alias (auto-hot-swaps if different from loaded model) |
| `messages` | `array` | `[]` | Chat messages (`system`, `user`, `assistant`, `tool`; preserves `reasoning_content` for DeepSeek-V4.1 prefix hits) |
| `tools` | `array` | `[]` | Tool definitions formatted natively (`｜DSML｜` for `deepseek41`, `<tool_call>` for `qwen4exp`/`glm5-next`) |
| `max_tokens` | `integer` | role-based | Max completion tokens (`0` = prefill-only leader priming) |
| `temperature`, `top_k`, `top_p`, `min_p` | `number` | model defaults | Sampling parameters (`temperature = 0.0` = greedy) |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | `number` | `0.0 / 0.0 / 1.0` | On-GPU token penalties |
| `reasoning_effort` / `thinking_budget_tokens` | `string` / `integer` | model default | Effort-aware `<think>` ceiling (`deepseek41`: `minimal: 128`, `low: 256`, `medium: 640`; `0` disables thinking) |
| `stream` | `boolean` | `false` | Live incremental UTF-8 SSE (`chat.completion.chunk` + `data: [DONE]`) |
| `session_id` / `prompt_cache_key` | `string` | auto (`req-N`) | Stateful KV/recurrent session affinity |
| `parent_session_id`, `reset_session`, `ephemeral` | mixed | — | Sub-ms CoW fork, reset, or auto-release on completion |
| `compact_grammar` / `response_format` | `bool` / `object` | `false` / `null` | `SchemaDfa` constrained JSON decoding (`json_object`, `json_schema`, or `compact_v1`) |

Responses include `usage` (with `prompt_tokens_details.cached_tokens`) and `airig_stats` (`prefill_ms`, `decode_ms`, `decode_tok_s`, `draft_accept_rate`, `moe_hit_rate`).

### `POST /v1/messages`
Alternate local messages endpoint accepting `model`, `system`, `messages`, `max_tokens`, `temperature`, and streaming/non-streaming responses.

### `POST /v1/swarm/fork` and `POST /v1/swarm/release`
- **`fork`**: `{"parent_session_id": "...", "child_session_id": "..."}` → returns `child_session_id`, `fork_latency_us`, and `inherited_tokens`.
- **`release`**: `{"session_id": "..."}` or `{"all": true}` → frees KV page refcounts and GPU recurrent slots, pruning user `.airs` files while retaining `__syscache_*.airs`.

---

## 2. CLI Reference

### `airig-serve` (`bins/airig-serve`)
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve --config config/nodes.toml [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `config/nodes.toml` (`127.0.0.1:8091`) | Override HTTP bind address |
| `--config <PATH>` | `config/nodes.toml` | Path to model registry TOML |
| `--model <ID_OR_ALIAS>` | `default_model` | Select which `[[models]]` entry loads on startup |
| `--shard <PATH>` | from model entry / auto-discover | Explicit GGUF shard path(s) (repeatable) |
| `--mtp <PATH>` | from model entry | MTP / `DSpark` draft sidecar GGUF path |
| `--engram <PATH>` | from model entry | DeepSeek-V4.1 `MXFP8` Engram lookup file |
| `--expert-ranks <PATH>` | from model entry | Calibrated `AREX` hot-expert rank table |
| `--adapter <PATH>` | `None` | Optional LoRA adapter path |
| `--kv-pages <N>` | model entry (`16384` `dsv41`, `14336` `qwen4`, `8192` `qwen3.8`) | Paged FP8 KV capacity (`16` tokens/page; `65536` = `1M` Pinned-UVA on `dsv41`) |
| `--recr-slots <N>` | model entry (`1` `dsv41` `256K`, `8` `qwen4`, `5` `qwen3.8`) | Concurrent GPU recurrent/MLA slots |
| `--max-gpu-moe-layers <N>` | `None` | Cap layers receiving GPU-resident MoE experts |
| `--spec-k <K>` | model entry (`4`) | Default speculative draft length (`0` disables) |
| `--spec-min-p <P>` | model entry (`0.30` `dsv41`) | Speculative draft confidence floor |
| `--no-mtp` | disabled | Disable MTP / `DSpark` loading (`spec_k = 0`) |
| `--calibrate-experts <OUT>` | `None` | Run built-in calibration corpus, write `AREX` ranks to `<OUT>`, and exit |

**Environment Variables**:
- `AIRIG_DATA_DIR`, `AIRIG_MODEL_SHARDS`, `AIRIG_MTP_PATH`, `AIRIG_EXPERT_RANK_PATH`: Shard/sidecar discovery overrides.
- `AIRIG_CACHE_DIR`: Base cache dir (default `~/.cache/ai-rig`) storing `sessions/*.airs`, `dsv41_cold_v1_*.{bin,idx}`, and `dsv41_radix_kv_v1/*.{rkv,swa}`.
- `AIRIG_RADIX_KV_DIR`: Override DeepSeek-V4.1 persistent NVMe Radix KV directory.
- `AIRIG_DISK_CACHE_MB`: `.airs` LRU cap in MiB (default `16384`; `0` disables).
- `AIRIG_DSV41_ORACLE`: Override path to `dsv41_oracle.json` for tests (defaults to vendored `crates/airig-gguf/tests/fixtures/dsv41_oracle.json`).

### `airig-ctl` (`bins/airig-ctl`)
```bash
./target/release/airig-ctl [--addr 127.0.0.1:8091] <status|models|chat|fork|release|bench|repack-glm5>
```
- `status`, `models`, `chat <PROMPT...>`, `fork <PARENT> <CHILD>`, `release <--all | SESSION_ID>`, `repack-glm5`, and `bench` (5-phase gated benchmark verifying placement, prefill, solo MTP decode, `SchemaDfa` JSON, `4×` CoW forks, 4-agent barrier swarm, SSE chunks, and zero-leak cleanup).

### `airig-dsv41-quant` (`crates/airig-gguf/src/bin/airig-dsv41-quant.rs`)
Offline DeepSeek-V4.1 tiered repacker and `AREX` tool:
- `--dspark-compact <in.gguf> --out-file <out.gguf>`: Re-quantize `DSpark` (`Q8_0 → IQ2_S`) for 100%-VRAM fit.
- `--blend-arex <a.bin> <b.bin> --weight <w> --out-arex <out.bin>`: Blend live coding and `imatrix` expert rankings.
- `--shards <dir_or_list> [--imatrix <path>] --sort-experts-by-arex <ranks.bin> --rig-tiered (--dry-run | --out-dir <dir>)`: Build `AREX-IQ2_TIERED` shards with physically permuted hot→cold expert slices and post-permutation `expert_rank.bin`.
