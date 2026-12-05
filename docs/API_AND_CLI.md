# AI-Rig HTTP API & CLI Reference (`docs/API_AND_CLI.md`)

Default gateway bind address: `http://127.0.0.1:8091` (configured via `[gateway].listen` in `config/nodes.toml` or `airig-serve --listen`).

---

## 1. HTTP API Endpoints

### `GET /v1/status` and `GET /health`
Non-blocking read of the latest `TelemetrySnapshot` (never locks the GPU or stalls active batches).

**Response (`200 OK`, `application/json`)**:
```json
{
  "status": "ok",
  "engine": "ai-rig",
  "model": "qwen3.8-flash-next",
  "gpu": {
    "device": "AMD Radeon AI PRO R9700",
    "total_vram_mb": 32624,
    "free_vram_mb": 524,
    "dense_vram_mb": 4502,
    "mtp_vram_mb": 947,
    "moe_gpu_layers": 48,
    "moe_total_layers": 48,
    "moe_gpu_experts": 11628,
    "moe_total_experts": 24576,
    "moe_vram_mb": 22285,
    "kv_state_vram_mb": 2703,
    "mtp_enabled": true
  },
  "moe": { "lookups": 0, "hits": 0, "hit_rate": 1.0 },
  "speculative": {
    "mtp_enabled": true,
    "default_spec_k": 4,
    "drafts_proposed": 0,
    "drafts_accepted": 0,
    "accept_rate": 0.0
  },
  "scheduler": {
    "kv_pages_used": 0,
    "kv_pages_total": 8192,
    "kv_page_size": 16,
    "max_context_tokens": 131072,
    "active_sessions": 0,
    "active_decode_slots": 0,
    "max_active_slots": 4,
    "cpu_pinned_workers": 7
  },
  "nodes": [ ... ],
  "colab_budget": {
    "enabled": false,
    "max_units_per_day": 80.0,
    "estimated_units_per_hour": 6.5,
    "units_used_today": 0.0,
    "idle_shutdown_min": 15
  }
}
```

### `GET /v1/models`
Returns an OpenAI-compatible model list containing the configured `default_model` plus aliases `default`, `architect`, and `worker`.

### `GET /metrics`
Non-blocking Prometheus text exposition (`text/plain; version=0.0.4`) exposing:
- `airig_vram_total_mb`, `airig_vram_free_mb`
- `airig_kv_pages_used`, `airig_kv_pages_total`
- `airig_active_sessions`, `airig_active_decode_slots`
- `airig_moe_gpu_experts`, `airig_moe_lookups_total`, `airig_moe_hits_total`, `airig_moe_hit_rate`
- `airig_mtp_drafts_proposed_total`, `airig_mtp_drafts_accepted_total`, `airig_mtp_accept_rate`
- `airig_requests_total`, `airig_tokens_generated_total`, `airig_forks_total`

---

### `POST /v1/chat/completions`
OpenAI-compatible chat completions with native AI-Rig extensions for CoW session state, constrained JSON decoding, and real-time incremental SSE streaming.

**Request JSON Fields**:
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `default_model` | Target model ID (or burst node model name) |
| `messages` | `array` | `[]` | `[{"role": "system"|"user"|"assistant", "content": "..."}]` |
| `max_tokens` | `integer` | role-based (`256` scout, `1024` architect/leader, `512` default) | Maximum tokens to generate. Pass `0` for prefill-only leader priming (`add_generation_prompt = false`) |
| `temperature` | `number` | `0.0` | `0.0` = greedy argmax; `> 0.0` = top-k/top-p sampling |
| `top_k` | `integer` | `20` | Top-k sampling cutoff |
| `top_p` | `number` | `0.95` | Nucleus sampling threshold |
| `stream` | `boolean` | `false` | Stream live incremental UTF-8 `text/event-stream` (`data: ...\n\n` + `data: [DONE]\n\n`) |
| `session_id` | `string` | auto (`req-N`) | Stateful KV/GDN session ID (also accepted under `extra_body.session_id`) |
| `parent_session_id` | `string` | `null` | Auto-fork from this parent session if `session_id` does not exist or `reset_session: true` (also under `extra_body`) |
| `reset_session` | `boolean` | `false` | Clear existing session state before prefilling (also under `extra_body`) |
| `ephemeral` | `boolean` | `!has_explicit_sid` | Release KV/GDN state immediately upon completion (also under `extra_body`) |
| `role` | `string` | `"default"` | Routing/token-budget hint (`scout`, `architect`, `leader`, or Colab `route_roles`, also under `extra_body`) |
| `compact_grammar` | `boolean` | `false` | Enforce built-in `SchemaDfa::compact_v1_schema()` (`{"thought": string, "tool": string, "args": object}`) |
| `response_format` | `object` | `null` | `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}` |

**Response JSON (`stream: false`)**:
Standard OpenAI `chat.completion` object plus `airig_stats`:
```json
{
  "id": "chatcmpl-1796259400",
  "object": "chat.completion",
  "created": 1796259400,
  "model": "qwen3.8-flash-next",
  "choices": [{ "index": 0, "message": { "role": "assistant", "content": "..." }, "finish_reason": "stop" }],
  "usage": { "prompt_tokens": 69, "completion_tokens": 256, "total_tokens": 325 },
  "airig_stats": {
    "session_id": "bench-solo",
    "prefill_ms": 317.2,
    "decode_ms": 3637.0,
    "decode_tok_s": 70.11,
    "total_ms": 3954.4,
    "drafts_proposed": 244,
    "drafts_accepted": 124,
    "draft_accept_rate": 0.508,
    "moe_lookups": 211680,
    "moe_hits": 193052,
    "moe_hit_rate": 0.912
  }
}
```
When `stream: true`, each decoded delta is flushed as `data: {"object":"chat.completion.chunk",...}\n\n`, ending with a final `"finish_reason":"stop"` chunk containing `usage` and `airig_stats`, followed by `data: [DONE]\n\n`.

---

### `POST /v1/messages`
Anthropic Messages API compatibility endpoint accepting `model`, optional top-level `system`, `messages`, `max_tokens`, and `temperature`. Executes as an ephemeral non-streaming session (`msg-N`) and returns an Anthropic `message` payload (`content: [{"type": "text", "text": "..."}]`, `usage: {"input_tokens", "output_tokens"}`).

---

### `POST /v1/swarm/fork`
Performs a sub-millisecond Copy-on-Write fork of KV pages + GPU GDN/Conv1d/PLE/MTP states from `parent_session_id` to `child_session_id`.

**Request**:
```json
{
  "parent_session_id": "bench-leader",
  "child_session_id": "bench-w0"
}
```
(`child_session_id` is optional; defaults to `fork-N`.)

**Response (`200 OK`)**:
```json
{
  "child_session_id": "bench-w0",
  "fork_latency_us": 420,
  "inherited_tokens": 299
}
```

---

### `POST /v1/swarm/release`
Releases one idle session or all idle sessions, freeing their KV page refcounts and GPU `RecurrentSlot`s, and pruning user `.airs` NVMe session snapshots (retaining `__syscache_*.airs` on `{"all": true}` so cold system-prompt prefill stays cached across releases and restarts).

**Request**:
- Release a single session: `{"session_id": "bench-leader"}`
- Release all idle sessions: `{"all": true}`

**Response (`200 OK`)**:
```json
{
  "released": ["bench-leader"],
  "released_count": 1,
  "active_sessions": 0,
  "kv_pages_used": 0
}
```

---

## 2. CLI Reference

### `airig-serve` (`bins/airig-serve`)
Main inference & HTTP gateway server.

```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--listen <HOST:PORT>` | from `config/nodes.toml` (`127.0.0.1:8091`) | Override HTTP bind address |
| `--config <PATH>` | `config/nodes.toml` | Path to mesh/gateway TOML configuration |
| `--shard <PATH>` | `AIRIG_MODEL_SHARDS` or `~/.local/share/ai-rig/models/...` | Specify GGUF shard path(s) (repeatable) |
| `--mtp <PATH>` | `AIRIG_MTP_PATH` or `~/.local/share/ai-rig/mtp/mtp-q2_0.gguf` | Specify MTP draft GGUF path |
| `--expert-ranks <PATH>` | `AIRIG_EXPERT_RANK_PATH` or `config/expert_rank_qwen4exp.bin` | Calibrated `AREX` expert rank table path |
| `--kv-pages <N>` | `8192` (`131,072` tokens @ `16` tok/page) | Total paged FP8 KV pages across 12 attn + 1 MTP layer |
| `--recr-slots <N>` | `5` (`leader + 4 workers`) | Number of GPU recurrent state slots (`~108 MiB` VRAM each) |
| `--max-gpu-moe-layers <N>` | `None` (fill all 48 layers) | Cap how many layers receive GPU-resident MoE experts |
| `--spec-k <K>` | `4` | Default speculative MTP draft length (`0` disables MTP) |
| `--no-mtp` | disabled | Do not load `mtp-q2_0.gguf` (`spec_k = 0`) |
| `--calibrate-experts <OUT>` | `None` | Run the built-in 15-prompt engineering calibration corpus (`CALIBRATION_CORPUS`), write binary `AREX` expert ranks to `<OUT>`, and exit |

**Environment Variables**:
- `AIRIG_DATA_DIR`: Base data directory for auto-discovered `models/` and `mtp/` GGUF files (default: `$XDG_DATA_HOME/ai-rig` or `~/.local/share/ai-rig`).
- `AIRIG_MODEL_SHARDS` / `AIRIG_MTP_PATH` / `AIRIG_EXPERT_RANK_PATH`: Explicit colon-separated shard override, MTP GGUF path, and `AREX` rank table path.
- `AIRIG_CACHE_DIR`: Base cache directory for persistent `.airs` NVMe session/prefix snapshots (default: `$XDG_CACHE_HOME/ai-rig` or `~/.cache/ai-rig`).
- `AIRIG_DISK_CACHE_MB`: Maximum disk budget in MiB for `sessions/` before LRU pruning (default: `16384` = `16 GiB`; `0` disables NVMe session swap).

### `airig-ctl` (`bins/airig-ctl`)
Zero-dependency CLI control client and 5-phase live benchmark harness.

```bash
./target/release/airig-ctl [--addr 127.0.0.1:8091] <SUBCOMMAND>
```

| Subcommand | Description |
| :--- | :--- |
| `status` | `GET /v1/status` (default when no subcommand is given) |
| `models` | `GET /v1/models` |
| `chat <PROMPT...>` | Send an ephemeral greedy `POST /v1/chat/completions` (`max_tokens: 64`) |
| `fork <PARENT> <CHILD>` | Call `POST /v1/swarm/fork` and print round-trip HTTP ms + JSON response |
| `release <--all \| SESSION_ID>` | Call `POST /v1/swarm/release` for all idle sessions or one named session |
| `bench` | Run the gated 5-phase live benchmark suite: Phase 0 status gate + warmup (`64`-tok decode + `15`-block prefill), Phase 1a `~1.9K` prefill (`> 1,400 tok/s`), Phase 1b `~5.3K` prefill, Phase 2 solo `256`-tok MTP (`> 65 tok/s`, `moe_hit >= 80%`, `accept >= 40%`), Phase 3 `compact_grammar` JSON validation, Phase 4 leader prefill (`max_tokens: 0`) + `4×` CoW forks (`< 2,000 µs`) + 4-thread `Barrier` `128`-tok swarm (`>= 95.0 agg tok/s`) + SSE stream check (`>= 4` chunks) + `release --all` leak check (`0` sessions / `0` KV pages), and Phase 5 Markdown summary table |

---

## 3. Multi-Agent CoW Swarm Pattern (Example)

```bash
# 1. Prime a shared repo context once with max_tokens=0 (no generation, clean <|im_end|>\n boundary)
curl -fsS http://127.0.0.1:8091/v1/chat/completions -d '{
  "session_id": "leader-1",
  "reset_session": true,
  "ephemeral": false,
  "max_tokens": 0,
  "messages": [
    {"role": "system", "content": "You are a concise Rust engineer."},
    {"role": "user", "content": "Shared repository context: ..."}
  ]
}'

# 2. Sub-ms CoW fork into parallel worker sessions
./target/release/airig-ctl fork leader-1 worker-tests
./target/release/airig-ctl fork leader-1 worker-audit

# 3. Fire worker completions concurrently (coalesced within 5 ms -> batched prefill + batched decode)
#    Setting ephemeral=true frees each worker slot automatically upon completion.

# 4. Release the leader when the swarm finishes
./target/release/airig-ctl release leader-1
```
