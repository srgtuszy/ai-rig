# AI-Rig Local HTTP API & CLI Reference (`docs/API_AND_CLI.md`)

Default local bind address: `http://127.0.0.1:8091` (configured via `[gateway].listen` in `config/nodes.toml` or `airig serve --listen`).

> **Security Note:** Enable `auth_passkey_enabled = true` in `config/nodes.toml` (or `--auth-passkey`) whenever exposing `airig serve` over HTTPS (`tls_listen`, `tailscale serve`, or a reverse proxy). Direct local loopback requests (`127.0.0.1` / `::1` with no proxy forwarding headers) remain exempted for `pi` and `airig` CLI subcommands.

---

## 1. Local HTTP Endpoints

### Unified AI-Rig Studio PWA (`GET /`, `/chat`, `/dashboard`, `/live.js`, `/dashboard.js`, `/manifest.webmanifest`, `/sw.js`)
Embedded zero-dependency responsive Progressive Web App served directly by `airig-serve` (override assets during UI development via `AIRIG_WEB_DIR`). Stamps a SHA-256 asset fingerprint (`ui_version`, exposed in `/v1/status` and `/v1/auth/status`) into cache-busted asset URLs and `/sw.js` (`Cache-Control: no-store, must-revalidate`, `updateViaCache: 'none'`) so installed PWAs automatically purge stale caches and reload within 4 seconds of any deploy once idle (never auto-reloading during active streaming or Live sessions). Combines:
- **Inference Chat & Live Camera/Voice Studio (`/` or `/chat`, `Live` button / `Ctrl+Shift+L`)**: Streaming chat with per-round segmented `<think>` blocks (`Latest` / `Expand` / **Reasoning & Tool Timeline** modal), collapsible earlier tool-call groups (`> 4` calls) & zero-jank in-place streaming scroll (`chatFollowBottom`), real-time hands-free Live Camera / Screen Share / Voice sessions (with `380 ms` pre-roll VAD, automatic barge-in interruption, `32×32` scene-change frame gating, turn WAV archival + inline message **Replay**, and a `24 kHz` **Voice Profiles & Cloner Reference Lab**), inline agentic web/skill/custom tool execution cards (`256` automatic tool rounds by default, `0` = unlimited up to `2,048`, `1–1,024` configurable), live model hot-swap, multimodal file uploads & PDF page/mode controls, full sampling/penalty/reasoning/grammar parameter tuning, Passkey manager, and persistent conversation history.
- **Silicon, 6-Lane Trajectory & Autopilot Dashboard (`/dashboard` or topbar `Chat | Dashboard` switcher / `Ctrl+Shift+D`)**: Live R9700/Zen 4/Dual-NVMe silicon telemetry, interactive 60fps 6-lane clock waterfall & trajectory diff/Perfetto exporter, 40-layer MoE stall heatmap, Autopilot goal contract & manual iteration/consolidation/rollback controls, live event stream, and suggestion-only Model Watch.

### `GET /v1/control/*` and `POST /v1/control/*`
Passkey-authenticated (and `Origin == Host` CSRF-verified) native in-process Autopilot control-plane routes (`crates/airig-autopilot::NightlyAutopilotScheduler` inside `airig serve` on `:8091`; optional external override via `AIRIG_CONTROL_PLANE_URL`):
- **`GET /v1/control/bootstrap`**, **`GET /v1/control/stream`** (SSE), **`GET /v1/control/health`**: Hydrates dashboard state (`controlPlaneOnline: true`) and streams live `autopilot_event` updates directly from the in-process Rust scheduler, `knowledge/experiments.jsonl`, and `knowledge/model_watch.json`.
- **`GET/POST /v1/control/goals`**, **`POST /v1/control/autopilot/{trigger,abort,rollback}`**, **`GET /v1/control/learning/status`**, **`POST /v1/control/learning/consolidate`**, **`GET /v1/control/model-watch`**, **`POST /v1/control/model-watch/{scan,status}`**: Manage Autopilot schedules, goal profiles, skill consolidation, binary rollback, and advisory Model Watch.

### `GET /v1/conversations`, `POST /v1/conversations`, `GET/PUT/DELETE /v1/conversations/{id}`, `POST /v1/conversations/{id}/turn`, `GET /v1/conversations/{id}/turn/stream`, `POST /v1/conversations/{id}/turn/stop`, `DELETE /v1/conversations`
Local persistent conversation history store under `${AIRIG_CONVERSATIONS_DIR:-~/.cache/ai-rig/conversations/}` (bounded by `AIRIG_MAX_CONVERSATIONS`, default `500`) plus background-resilient multi-round agent turn execution.
- **`GET /v1/conversations`**: Lists conversation summaries (`id`, `title`, `model`, `cwd`, `session_id`, `pinned`, `created_at`, `updated_at`, `message_count`, `preview`) sorted by pinned then newest.
- **`POST /v1/conversations`** / **`PUT /v1/conversations/{id}`**: Creates or updates a conversation record atomically on disk, reconciling stale shorter or uncompacted multi-tab/multi-device payloads against disk via `reconcile_incoming_conversation_with_disk` (preserving `"compacted": true` messages and newer turns unless `?truncate=true` is passed for explicit Edit/Regenerate, and overlaying any in-flight server-side turn snapshot).
- **`GET /v1/conversations/{id}`** / **`DELETE /v1/conversations/{id}`**: Retrieves (overlaying `turn_active: true` and live `snapshot` when a background turn is running) or deletes a single conversation.
- **`POST /v1/conversations/{id}/turn`**, **`GET /v1/conversations/{id}/turn/stream`**, **`POST /v1/conversations/{id}/turn/stop`**: Runs the multi-round model + `ToolRegistry` agent loop on the server (`256` rounds default, `1..=1,024` configurable, `0` = unlimited up to `2,048`) detached from client HTTP socket drops (checkpointing every tool step to disk so mobile screen locks or network switches never abort long turns), seeds the `24`-probe read-only-`bash` & heredoc-canonicalized duplicate-call loop guard across uncompacted prior turns and Resume clicks (with per-file mutation thrash capping after `3` overwrites of the same file), rejects & auto-recovers unclosed `eof`-truncated tool calls without executing partial arguments, escalates anti-loop sampling (`antiloop_streak >= 2` triggering clean Radix-KV loop-tail reset & historical `[AI-RIG LOOP GUARD]` attractor purge), heals cut-off `<think>` loop tails via `sanitize_reasoning_text`, caps `<think>` budget on repeated reasoning monologues, persistently compacts `conv.messages` on Round 0 and mid-turn (`compact_conversation_record` + `preserve_compacted_messages_from_disk` stale-tab guard + 4-tier `ensure_messages_fit_context_window`) while preserving `final_reasoning` and the leading KV/Radix prefix, parses hybrid DSML/XML tool blocks without leaking raw `｜DSML｜` tags into `assistant.content`, keeps `[AI-RIG NOTICE: ...]` synthesis instructions ephemeral in `live_messages` (never persisted into saved `tool_rounds`), intercepts `<｜DSML｜>` / `<tool_call>` / `<function_calls>` openers on forced-synthesis checkpoints with deterministic fallback summaries, streams live SSE `snapshot` / `delta` / `done` packets with automatic mobile wakeup re-attach, and cancels only on explicit `/turn/stop` (preserving streamed `<think>` text on the stopped turn).
- **`DELETE /v1/conversations`**: Clears unpinned conversations (pass `?all=true` to delete pinned entries too).

### `GET /v1/status` and `GET /health`
Non-blocking read of the latest `TelemetrySnapshot` (never locks the GPU or stalls active batches).

Returns `status`, `engine`, `arch` (`deepseek41` / `qwen4exp` / `glm5-next`), `model`, `active_adapter`, `default_model`, `available_models` (with `id`, `aliases`, `loaded`), `swapping_to`, `gpu` (`total_vram_mb`, `free_vram_mb`, `dense_vram_mb`, `moe_vram_mb`, `mtp_vram_mb`, `kv_state_vram_mb`, `moe_gpu_experts`, `moe_total_experts`, `qsa_enabled`), `moe` (`hits`, `lookups`, `hit_rate`), `speculative` (`default_spec_k`, `drafts_proposed`, `drafts_accepted`, `accept_rate`), `vision` (`enabled`, `mmproj`, `projector_type`, `cache_hits`, `cache_misses`), and `scheduler` (`kv_pages_used`, `kv_pages_total`, `kv_page_size`, `max_context_tokens`, `active_sessions`, `active_decode_slots`, `max_active_slots`, `max_recr_slots`, `cpu_pinned_workers`).

### `GET /v1/models`
Returns registered models and aliases from `config/nodes.toml` (plus `default`, `architect`, `worker`).

### `POST /v1/models/load`
Triggers an in-place GPU model hot-swap (`EngineCmd::SwapModel`) to any model ID or alias configured in `config/nodes.toml`. Drains active slots and spills non-ephemeral sessions to `.airs`. When the incoming `[[models]]` entry shares identical trunk shards and companion paths with the resident model and differs only in `adapter_path`, `airig-serve` activates or clears the `.safetensors` GPU LoRA in place (`~7.8 ms` cold upload / `~0.01 ms` VRAM-LRU switch) without reloading model shards; otherwise it drops the old engine to free VRAM and loads the target model.

### `POST /v1/adapters/load`
Hot-loads or clears a standard `.safetensors` LoRA adapter (`{"adapter": "<path|name|none>"}`) on the loaded engine (`EngineCmd::LoadAdapter`) with zero server restart and automatic KV-prefix hash isolation (`base_model_radix_fp ^ active_adapter_hash64`).

### `GET /metrics`
Non-blocking Prometheus text exposition (`airig_vram_*`, `airig_kv_pages_*`, `airig_active_*`, `airig_moe_*`, `airig_mtp_*`, `airig_requests_total`, `airig_tokens_generated_total`, `airig_forks_total`).

### `POST /v1/tokenize` (`/tokenize`) and `POST /v1/detokenize` (`/detokenize`)
Lock-free vLLM-compatible tokenization endpoints backed by `RouterState::active_tokenizer` (never queues behind active GPU prefill or decode batches):
- **`POST /v1/tokenize` (`/tokenize`)**: Accepts `{"prompt": "..."}` / `{"text": "..."}` (with optional `"add_special_tokens": true`) or `{"messages": [...], "tools": [...], "reasoning_effort": "...", "add_generation_prompt": true}` formatted with the loaded model's exact chat template (`deepseek41`, `qwen4exp`, or `glm5-next`). Pass `"return_token_strs": true` to include token string pieces. Returns `{"count": N, "max_model_len": M, "tokens": [...], "token_strs": [...]}`.
- **`POST /v1/detokenize` (`/detokenize`)**: Accepts `{"tokens": [u32...], "skip_special_tokens": false}` and returns `{"prompt": "..."}`.

> **HTTP Upload & Proxy Streaming Note:** `airig-serve` implements RFC 9110 `Expect: 100-continue` (validating `Content-Length <= AIRIG_MAX_BODY_MB` before replying `HTTP/1.1 100 Continue`, eliminating the 1,000 ms upload stall from `curl` / `httpx` / Python SDKs) and emits `Cache-Control: no-cache, no-transform` + `X-Accel-Buffering: no` on all SSE streams.

### `GET /v1/audio/status`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, and `/v1/audio/voices*`
Local zero-VRAM audio speech recognition, offline voice synthesis, and canonical `24,000 Hz` Voice Profile / Cloner & Replayer endpoints:
- **`GET /v1/audio/status`**: Reports `stt_enabled`, `stt_backend` (`pure_rust_whisper`), `stt_model`, `tts_enabled`, `tts_backend`, `tts_voices`, and `voice_cloner` (`active`, `backend`, `enrolled_profiles`, `ref_sample_rate = 24000`). Also embedded under `"audio"` in `GET /v1/status`.
- **`POST /v1/audio/transcriptions`**: Accepts raw `audio/wav` (or `audio/webm`, `audio/ogg`, `audio/mp4`, `audio/mpeg` via `ffmpeg` decode), `multipart/form-data` (`file`, optional `language`, `response_format`, `translate`), or `application/json` (`{"audio": "<base64 or data:URI>", "language": "en"}`). Runs Pure-Rust `WhisperEngine` off `PinnedPool` cores and returns `{"text": "...", "language": "en", "duration": 2.4, "inference_ms": 815, "model": "whisper-base"}`.
- **`POST /v1/audio/speech`**: Accepts `{"input": "...", "voice": "slt" | "voice_<id>", "speed": 1.0, "language": "en", "reference_audio"?: "...", "reference_text"?: "..."}` and returns `audio/wav` (`X-Airig-Voice-Mode: cloned | base | base_fallback`, `X-Airig-Voice-Profile`). Routes enrolled `voice_<id>` profiles or inline references to `AIRIG_VOICE_CLONER_URL` / `AIRIG_VOICE_CLONER_CMD` when configured, falling back cleanly to local `piper` / `espeak-ng` / `ffmpeg` `flite`.
- **`GET /v1/audio/voices`** & **`POST /v1/audio/voices`**: Lists built-in + enrolled `VoiceProfile` records, or enrolls a new voice sample (`multipart/form-data` or JSON base64 `audio` + `name` + optional `ref_text`), normalizing the reference clip into DC-centered, peak-normalized `24,000 Hz` mono PCM16 `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/voices/<id>/reference.wav` and auto-transcribing `ref_text` via `WhisperEngine` when omitted.
- **`GET /v1/audio/voices/{id}`**, **`GET /v1/audio/voices/{id}/sample`**, **`PUT /v1/audio/voices/{id}/embedding`**, **`DELETE /v1/audio/voices/{id}`**: Inspect profile metadata, stream back canonical `reference.wav` for instant Voice Replayer preview, attach precomputed `speaker.safetensors` / `speaker.bin` latents (`?format=safetensors&engine=...`), or delete a profile.

### `POST /v1/files`, `GET /v1/files`, `GET /v1/files/{id}`, `GET /v1/files/{id}/content`, and `DELETE /v1/files/{id}`
Content-addressed local attachment store (`file_<sha256>`) persisted under `${AIRIG_FILE_STORE_DIR:-~/.cache/ai-rig/files/}` (bounded by `AIRIG_FILE_STORE_MB`, default `2048 MiB`). Supports:
- **`POST /v1/files`**: Accepts `multipart/form-data` (`file`, optional `purpose`), `application/json` (`{"filename": "...", "data": "<base64 or data: URI>", "purpose": "user_data", "mime_type": "..."}`), or raw binary uploads with `Content-Type` + optional `X-File-Name` / `X-File-Purpose` headers (up to `AIRIG_MAX_BODY_MB`, default `128 MiB`; oversized requests return `413 Payload Too Large`). Returns `{"id": "file_<sha256>", "object": "file", "bytes": N, "created_at": TS, "filename": "...", "purpose": "...", "mime_type": "..."}`.
- **`GET /v1/files`** / **`GET /v1/files/{id}`**: List stored file metadata or retrieve one entry by ID.
- **`GET /v1/files/{id}/content`**: Streams the raw stored payload with inferred `Content-Type` (immutable cache headers + `Content-Security-Policy: sandbox` for non-raster files) for inline image previews and downloads in the Chat PWA.
- **`DELETE /v1/files/{id}`**: Delete stored payload + metadata (`{"id": "file_...", "object": "file", "deleted": true}`).

### `POST /v1/chat/completions`
Local HTTP/SSE chat completions endpoint supporting text and multimodal inputs (`messages[].content` string or block arrays):

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `default_model` | Registered model ID or alias (auto-hot-swaps if different from loaded model) |
| `messages` | `array` | `[]` | Chat messages (`system`, `developer`, `user`, `assistant`, `tool`; preserves `reasoning_content` for DeepSeek-V4.1 prefix hits). Content arrays accept OpenAI (`text`, `image_url`, `input_image`, `file`, `input_file`) and Anthropic/Pi (`image`, `document` with `base64`/`text`/`file_id`) blocks. |
| `tools` | `array` | `[]` | Tool definitions formatted natively (`｜DSML｜` for `deepseek41`, `<tool_call>` for `qwen4exp`/`glm5-next`) |
| `max_tokens` | `integer` | role-based | Max completion tokens (`0` = prefill-only leader priming) |
| `temperature`, `top_k`, `top_p`, `min_p` | `number` | model defaults | Sampling parameters (`temperature = 0.0` = greedy) |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | `number` | `0.0 / 0.0 / 1.0` | On-GPU token penalties (`256`-token rolling window, per-token count capped at `6`, special/control, DSML/XML structural keywords, & `1..=8`-byte ASCII syntax-delimiter/whitespace tokens exempt) |
| `stop` / `stop_sequences` | `string` / `array` | `null` | Up to 8 stop strings scanned incrementally in `O(L)` at UTF-8 character boundaries (halts GPU decode immediately on match) |
| `reasoning_effort` / `thinking_budget_tokens` | `string` / `integer` | model default | Effort-aware `<think>` ceiling (`deepseek41`: `minimal: 128`, `low: 384`, `medium: 640`, `high: 2560` [env `AIRIG_DSV41_HIGH_THINK_CAP`, `0` = uncapped], `xhigh: 3072`, `max: 4096`; `0` disables thinking) |
| `stream` | `boolean` | `false` | Live incremental UTF-8 SSE (`chat.completion.chunk` + `data: [DONE]`) |
| `session_id` / `prompt_cache_key` | `string` | auto (`req-N`) | Stateful KV/recurrent session affinity |
| `parent_session_id`, `reset_session`, `ephemeral` | mixed | — | Sub-ms CoW fork, reset, or auto-release on completion |
| `compact_grammar` / `response_format` | `bool` / `object` | `false` / `null` | `SchemaDfa` constrained JSON decoding (`json_object`, `json_schema`, or `compact_v1`) |

Responses include `usage` (with `prompt_tokens_details.cached_tokens`) and `airig_stats` (`prefill_ms`, `decode_ms`, `decode_tok_s`, `draft_accept_rate`, `moe_hit_rate`). Mid-turn content-loop or unclosed tool-call blocks (`truncated_tool_call` below `max_tokens`) automatically roll back the session's pre-turn KV checkpoint, retry transparently up to `2` times with bounded anti-loop escalation, and report `finish_reason: "length"` strictly when `generated_tokens >= max_tokens`.

### `POST /v1/messages`
Alternate local messages endpoint accepting `model`, `system` (string or multimodal content blocks), `messages` (text or multimodal `image` / `document` / `image_url` / `file` blocks), `max_tokens`, and `temperature`.

**Multimodal Attachment Blocks** (see [`docs/MULTIMODAL.md`](MULTIMODAL.md) for ViT/M-RoPE details):
- **Images & SVG**: `PNG`, `JPEG` (EXIF auto-orient), `WebP`, `GIF`, `BMP`, `TIFF`, and `SVG` via `data:` URI, base64 (`source.data` / `data`), or uploaded `file_<sha256>` (`file_id` / `url`).
- **PDFs**: `{"type": "file", "file": {"file_id": "file_...", "filename": "paper.pdf", "pages": "1-8,12", "pdf_mode": "hybrid", "max_visual_pages": 16}}` (`pdf_mode`: `hybrid` [default], `vision`, or `text`).
- **Documents & Spreadsheets**: `.docx`, `.pptx`, `.odt`, `.odp`, `.epub` (extracts structured text/tables **and inline embedded images**), `.xlsx`, `.xls`, `.ods`, `.csv`, `.tsv`, `.html`, `.rtf`, `.md`, and plain text/code.
- **SSRF Guard**: Remote `http(s)://` media URLs are rejected; `file://` URLs require `AIRIG_ALLOW_LOCAL_FILE_URLS=1`. Use `data:` URIs or `POST /v1/files`.

### `POST /v1/swarm/fork` and `POST /v1/swarm/release`
- **`fork`**: `{"parent_session_id": "...", "child_session_id": "..."}` → returns `child_session_id`, `fork_latency_us`, and `inherited_tokens`.
- **`release`**: `{"session_id": "..."}` or `{"all": true}` → frees KV page refcounts and GPU recurrent slots, pruning user `.airs` files while retaining `__syscache_*.airs`.

---

## 2. Unified Single-Binary CLI Reference (`bins/airig`)

All server, control, benchmark, forge, Autopilot, Tree-sitter Code Intel + MCP, HSACO audit, stealth browser probe, and GGUF quantization tools ship inside **one pure-Rust binary** (`./target/release/airig`), with automatic `argv[0]` multi-call symlink dispatch when invoked as `airig-serve`, `airig-ctl`, `code-intel`, `airig-dsv41-quant`, or `airig-gguf-quant`.

### `airig serve` (`bins/airig/src/serve_cmd.rs`)
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig serve --config config/nodes.toml [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `config/nodes.toml` (`127.0.0.1:8091`) | Override HTTP bind address |
| `--tls-listen <HOST:PORT>` | `None` (`AIRIG_TLS_LISTEN`) | Optional native rustls HTTPS bind address (e.g. `0.0.0.0:8443`) |
| `--tls-cert` / `--tls-key` | auto local CA or `tls/tailscale.{crt,key}` | Explicit PEM certificate chain and private key paths (`AIRIG_TLS_CERT`, `AIRIG_TLS_KEY`) |
| `--auth-passkey` / `--no-auth` | `config/nodes.toml` (`AIRIG_AUTH_PASSKEY`) | Enable/disable Passkey-only (WebAuthn) auth for remote/proxied traffic (direct `127.0.0.1` loopback with no proxy headers stays exempt by default) |
| `--auth-rp-id <DOMAIN>` | auto-discovered (`localhost`, `.local`, `.ts.net`) | Additional allowed WebAuthn RP ID domain (repeatable; `AIRIG_AUTH_RP_IDS`) |
| `--config <PATH>` | `config/nodes.toml` | Path to model registry TOML |
| `--model <ID_OR_ALIAS>` | `default_model` | Select which `[[models]]` entry loads on startup |
| `--shard <PATH>` | from model entry / auto-discover | Explicit GGUF shard path(s) (repeatable) |
| `--mtp <PATH>` | from model entry | MTP / `DSpark` draft sidecar GGUF path |
| `--mmproj <PATH>` | auto-discovered | Explicit multimodal `clip` projector GGUF path (overrides `AIRIG_MMPROJ_PATH`) |
| `--no-mmproj` | enabled | Disable multimodal vision projector discovery/loading |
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
| `--tools-only` | disabled | Serve only `/v1/tools*`, `/v1/mcp*`, and `/v1/skills*` without loading a model (offline tool/MCP/skill checks) |
| `--tool-list [--cwd <DIR>]` | disabled | Print unified `ToolRegistry` + MCP + Agent Skills JSON catalog for `<DIR>` and exit (zero GPU touch) |
| `--tool-exec <NAME> [--cwd <DIR>] [--args <JSON>]` | `None` | Execute one unified tool directly and exit (reads JSON args from `stdin` when `--args` is omitted; zero GPU touch) |

**Environment Variables**:
- `AIRIG_DATA_DIR`, `AIRIG_MODEL_SHARDS`, `AIRIG_MTP_PATH`, `AIRIG_MMPROJ_PATH`, `AIRIG_DISABLE_VISION`, `AIRIG_DSPARK_PATH`, `AIRIG_ENGRAM_PATH`, `AIRIG_EXPERT_RANK_PATH`, `AIRIG_DSV41_DIR`: Shard/sidecar/`mmproj` discovery overrides.
- `AIRIG_VISION_LRU_MB`, `AIRIG_FILE_STORE_DIR`, `AIRIG_FILE_STORE_MB`, `AIRIG_MAX_BODY_MB`, `AIRIG_MAX_PDF_VISUAL_PAGES`, `AIRIG_ALLOW_LOCAL_FILE_URLS`, `AIRIG_CONVERSATIONS_DIR`, `AIRIG_MAX_CONVERSATIONS`, `AIRIG_WEB_DIR`, `AIRIG_CONTROL_PLANE_URL`: Host BF16 vision embedding LRU size (`64` MiB), local `/v1/files` dir (`~/.cache/ai-rig/files`) & cap (`2048` MiB), HTTP upload cap (`128` MiB), default PDF visual page cap (`16`), opt-in `file://` URL reads (`1`), local `/v1/conversations` dir (`~/.cache/ai-rig/conversations`) & cap (`500`), optional dev override directory for the embedded Studio PWA assets, and optional remote Autopilot control-plane URL override (by default `/v1/control/*` is served natively in-process on `:8091`).
- `AIRIG_WHISPER_DIR`, `AIRIG_WHISPER_MODEL`, `AIRIG_VOICES_DIR`, `AIRIG_PIPER_MODEL`, `AIRIG_PREFER_FLITE`, `AIRIG_VOICE_CLONER_URL`, `AIRIG_VOICE_CLONER_CMD`: Local Pure-Rust Whisper directory/tier override (`base` default), enrolled `24 kHz` Voice Profile store directory (`~/.local/share/ai-rig/voices`), optional Piper `.onnx` model path, and pluggable zero-shot neural voice cloner HTTP webhook or CLI executable (`AIRIG_TTS_TEXT_FILE`, `AIRIG_TTS_REF_WAV`, `AIRIG_TTS_REF_TEXT`, `AIRIG_TTS_SPEAKER_EMBEDDING`, `AIRIG_TTS_OUT_WAV`).
- `AIRIG_TLS_LISTEN`, `AIRIG_TLS_CERT`, `AIRIG_TLS_KEY`, `AIRIG_TLS_DIR`, `AIRIG_AUTH_PASSKEY`, `AIRIG_AUTH_RP_IDS`: Native rustls HTTPS listener, PEM/local-CA directory (`~/.local/share/ai-rig/tls`), and WebAuthn Passkey-only auth overrides.
- `AIRIG_TOOLS_DIR`, `AIRIG_WORKSPACE_CWD`, `AIRIG_MCP_CONFIG`, `AIRIG_SEARCH_PROVIDER`, `AIRIG_SEARCH_URL`, `AIRIG_SEARCH_API_KEY`, `AIRIG_CHROMIUM_BIN`, `AIRIG_XVFB_BIN`, `AIRIG_BROWSER_PROFILE_DIR`, `AIRIG_BROWSER_LOCALE`, `AIRIG_BROWSER_ACCEPT_LANG`, `AIRIG_BROWSER_WINDOW_SIZE`, `AIRIG_SKILLS_DIR`: Custom tool manifest directory (`~/.config/ai-rig/tools.d/*.json`), default workspace `cwd` for coding/MCP/skill tools, global MCP config override (defaults to `~/.pi/agent/mcp.json` + `~/.config/ai-rig/mcp.json` + `<cwd>/.pi/mcp.json`; `code_intel` and `boa_engine` `codemode` run natively in-process in pure Rust with zero Node.js), web search backend (`exa` | `duckduckgo` | `searxng` | `brave` | `tavily`), Chromium/Xvfb binary overrides for `web_browse`, stealth browser locale (`pl-PL`), accept-language (`pl-PL,pl,en-US,en`), window size (`1440,900`), persistent profile dir (`~/snap/chromium/common/airig-browser-profile` when snap-confined), and colon-separated Agent Skills roots (`AIRIG_SKILLS_DIR`; defaults also include `~/.agents/skills`, `~/.config/opencode/skills`, `~/.claude/skills`, `~/.pi/agent/skills`, and `<cwd>/.{agents,opencode,pi}/skills`).
- `AIRIG_CACHE_DIR`: Base cache dir (default `~/.cache/ai-rig`) storing `sessions/*.airs`, `dsv41_cold_v1_*.{bin,idx}`, and `dsv41_radix_kv_v1/*.{rkv,swa}`.
- `AIRIG_RADIX_KV_DIR`: Override DeepSeek-V4.1 persistent NVMe Radix KV directory.
- `AIRIG_DISK_CACHE_MB`: `.airs` LRU cap in MiB (default `16384`; `0` disables).
- `AIRIG_HAREX_MXFP4_EXPERTS`, `AIRIG_HAREX_TAIL_DIR`, `AIRIG_DISABLE_HAREX`: Tune `H-AREX` Dual-Bank pinned Native `MXFP4` Bank A expert count (default `380`), override the `40/40` AREX-aligned companion fast-tier directory, or set `AIRIG_DISABLE_HAREX=1` to force uniform `277.5 GiB` `MXFP4` execution.
- `AIRIG_OASD_MIN_P`, `AIRIG_DISABLE_OASD`: Tune `DSpark` Offload-Aware Speculative Draft Pruning (`OASD-5`) Top-512 softmax confidence floor (default `0.22`; `>= 0.48` unlocks the 5th block-diffusion slot `d_5` when `--spec-min-p 0.0`), or set `AIRIG_DISABLE_OASD=1` to disable.
- `AIRIG_DSV41_PSR`: Opt-in Deterministic Tiered Prefetch-Steered Routing (`PSR`, `arXiv:2610.34721`) preset or float strength for `DeepSeek-V4.1` decode (`off` [default, `0`-ULP exact], `nvme`, `balanced` [`12/18` 6-pillar parity, `28.3–33.1` cold / `44.3–45.4 tok/s` warm `bench`], `fast`, `turbo` [`11/18`, `41.5–47.1 tok/s` `bench`, `31.4–33.6 tok/s` `<think>`, `32.73 tok/s` 18-task avg], `psr` [pre-gate `probe` enabled], or `<float>`). Fine-grained overrides: `AIRIG_PSR_HOST_LAMBDA`, `AIRIG_PSR_VRAM_LAMBDA`, `AIRIG_PSR_DRAFT_SLOPE`, `AIRIG_PSR_COLD_MIN_P`, `AIRIG_PSR_NVME_BUDGET`, `AIRIG_PSR_PCI_BUDGET`, `AIRIG_PSR_PROTECT_TOP_J`, `AIRIG_PSR_PROTECT_ROWS`, `AIRIG_PSR_PREFETCH`.
- `AIRIG_STAGE_OVERLAP`, `AIRIG_STAGE_THREADS`: Control Regime B concurrent SMT Core 8 `AsyncStageRunner` DDR5->pinned NT staging overlap with 8-core Zen 4 AVX-512 MoE (`AIRIG_STAGE_OVERLAP=1` default; `AIRIG_STAGE_THREADS=1` default, clamped `1..=3`, keeping physical Cores `1..7` SMT-free for VNNI).
- `AIRIG_ROUTER_PREFETCH`: Set to `1` to opt into pre-attention speculative router probing (`P2a`/`P2b`, off by default).
- `AIRIG_DISABLE_IO_URING`: Set to `1` to bypass Linux `io_uring` (`IORING_SETUP_COOP_TASKRUN`) `O_DIRECT` and fall back to threaded `pread+O_DIRECT`.
- `AIRIG_HOST_REGISTER_GB`: Optional GiB cap for `hipHostRegisterReadOnly` (`userptr`) on DDR5-warm GGUF `mmap` slices (default `0`, relying on driver-owned GTT `Dsv41DecodeTailCache` to avoid KFD MMU-notifier latency on `munmap()`).
- `AIRIG_DSV41_ORACLE`: Override path to `dsv41_oracle.json` for tests (defaults to vendored `crates/airig-gguf/tests/fixtures/dsv41_oracle.json`).

### `airig <CTL_CMD>` / `airig ctl` (`bins/airig/src/ctl_cmd.rs`)
```bash
./target/release/airig [--addr 127.0.0.1:8091] <status|models|load|upload|chat|auth|tools|fork|release|bench|repack-glm5|forge>
./target/release/airig autopilot <run-once [--mock-gpu]|scout|consolidate|rollback|goals>
./target/release/airig code-intel <explore|call-graph|ast|symbols|outline|refs|bridge-kernel|mcp> [ARGS]
./target/release/airig inspect-hsaco [--filter F] [--disasm K] [--fresh]
./target/release/airig search-knowledge <QUERY...>
./target/release/airig browser-probe <URL> [--wait-ms 5000] [--selector "<css>"] [--eval "<js>"] [--profile <dir>]
```
- `status`, `models`, `fork <PARENT> <CHILD>`, `release <--all | SESSION_ID>`, `repack-glm5`, and `bench [--profile] [--tag NAME]` (5-phase gated benchmark verifying placement, prefill, solo MTP decode, `SchemaDfa` JSON, `4×` CoW forks, 4-agent barrier swarm, SSE chunks, and zero-leak cleanup; `--profile` prints the saved trajectory's multi-engine rig concurrency, true GPU GDDR6 `GB/s`/`SOL%`/`TFLOP/s`, per-lane breakdown, and live `SysfsSampler` hardware summary).
- `auth <status | invite [--label NAME] | list | revoke PASSKEY_ID [--force]>`: Inspect Passkey/TLS status, mint a single-use 10-minute enrollment code for a new device, list registered passkeys, or revoke a passkey and its sessions.
- `tools <list | test TOOL_NAME JSON_ARGS>`: List all unified built-in (`read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, `update_state`, `code_intel`, `subagent`, `web_search`, `web_fetch`, `web_browse`, `skill`, `tool_search`, `codemode`, MCP resources, plus `ai-rig` silicon tools) + MCP + custom tools and execute a live tool test (`GET /v1/tools?cwd=...`, `POST /v1/tools/execute`, `GET/POST/DELETE /v1/mcp*`, `GET/POST /v1/skills*`).

**Agent Skills & Stealth Browser**:
- Built-in `skill` tool loads `SKILL.md` or a relative bundled file (`references/`, `scripts/`, `assets/`) from discovered Agent Skills. The catalog is injected as `<available_skills>` into OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` system prompts.
- `web_browse` runs non-headless Chromium under Xvfb (`1920x1080`) with CDP control, `--disable-blink-features=AutomationControlled`, native user-agent, locale flags, recursive Shadow-DOM hydration/selector/form-control piercing, and isolated Snap-safe profiles (`bash` automatically redirects ad-hoc manual `Xvfb` / `chromium --remote-debugging-port` scripts onto `web_browse` unless `AIRIG_ALLOW_RAW_BROWSER_BASH=1`). Verified on `https://allegro.pl/` (`blocked_by_challenge = false`) and Shadow-DOM SPA `https://xstation5.xtb.com/?branch=pl`.
- Bundled skill `.agents/skills/web-browser-bot-bypass/` includes `SKILL.md`, native `airig browser-probe` usage, `references/verification.md`, and `references/cdp-protocol.md`.
- Bundled skill `.agents/skills/rdna4-gfx1201-hip-kernels/` includes `SKILL.md`, `scripts/verify_gfx1201_hip.py` (`hipcc --genco -O3 -Werror` + Wave32/zero-spill/`<= 16 KiB` LDS AMDGPU ELF gate + live R9700 `REL_L2`/`SPEEDUP` benchmark runner), `scripts/selftest_gfx1201.py` (6-kernel `HIP01..HIP06` RDNA4 self-test & template generator), and `references/gfx1201-patterns.md` (Wave32, XOR-LDS, FP8 E4M3, WMMA v2, and `amd/AIG-Datasets` `gfx942 -> gfx1201` porting guide).
- `upload <FILE>`: Uploads a binary file to `POST /v1/files` (auto-detecting MIME from extension) and prints the `file_<sha256>` JSON receipt.
- `chat [--image IMG] [--file DOC] [--pages RANGE] [--pdf-mode hybrid|vision|text] [--max-tokens N] <PROMPT...>`: Sends text or multimodal queries (`< 1 MiB` images inline via `data:` URI; `>= 1 MiB` images & `--file` documents uploaded once via `POST /v1/files`).
- `forge <eval | dsv41-tap | import-subspace | merge | ...>`:
  - `forge import-subspace (--in-dir <DIR> | --shard <GGUF>) --edit <EDIT.safetensors|EDIT.npz> --out <ADAPTER.safetensors> [--name <NAME>] [--scale-mult <F32>]`: Projects a rank-$k$ directional subspace removal spec (`W' = W - s * B * B^T * W`, supporting both `.safetensors` and Fortran/C-ordered `.npz` packs) against read-only dense GGUF projections (`attn_output_b`/`attn_output`/`ssm_out` and `ffn_down_shexp`/`ffn_down`) to emit a zero-requantization BF16 GPU LoRA `.safetensors` adapter (`< 3.2 MiB` VRAM on `DeepSeek-V4.1`).
  - `forge eval [--baseline-dir <DIR> --save-baseline <JSON> | --baseline-cache <JSON>] [--forged-dir <DIR>] [--adapter <SAFETENSORS>] [--mtp-path <GGUF> | --no-mtp] [--kl-only] [--label <NAME>] --report-out <MD>`: Deterministic 2-layer quality & speed benchmark (`Layer 1`: 12 held-out multi-position `129,280`-vocab KL/JSD/Top-1/Top-5 probes; `Layer 2`: 18-task 6-pillar verifier across Reasoning, `rustc -Dwarnings` Rust Systems, `-O2` Stripped-ELF ASM RE & Security, `pi` Tool/`SchemaDfa` Harness, `10K` Long-Context, and STEM & World Knowledge with `0` LLM-as-judge).
  - `forge dsv41-tap --out-dir <DIR> --teacher-dir <DIR> [--mtp-path <GGUF>] [--n-seqs <N>] [--seq-len <N>] [--batch-seqs <N>] [--val-batches <N>] [--tap-start-layer <21..39>] [--keep-harex] [--dspark-only] [--on-policy] [--rollouts-jsonl <PATH>]`: Captures exact R9700 HIP calibration taps (`Dsv41CalibTapOut` `.safetensors` + SHA-256 `manifest.json`), streaming `<= 32,768`-token Mega-Slab super-chunks (`seq_len <= 4096`, `< 2.6 GiB` host RAM) for `DSpark` (`train_dspark_h100.py`) and `H-AREX` Phase B (`train_phase_b_h100.py`) distillation.

### `airig dsv41-quant` & `airig gguf-quant` (`bins/airig/src/{dsv41_quant,gguf_quant}.rs`) & `scripts/`
Offline DeepSeek-V4.1 tiered repacker, Phase B self-contained `H-AREX` delta merger, Path 1 / Option A streaming quantizer, and `AREX` tool:
- `--dspark-compact <in.gguf> [--imatrix <path>] [--dspark-quant <mxfp4|iq2_s|iq2_xxs|q2_0|iq3_xxs|iq3_s>] [--dspark-keep-dense-q8] [--dspark-keep-spec <L0;L1;L2>] --out-file <out.gguf>`: Either `0`-ULP losslessly slices top-`K` routed `MXFP4` experts + `Q8_0` dense layers + `F32` router rows (`--dspark-quant mxfp4 --dspark-keep-dense-q8 --dspark-keep-spec`, forging `2.59 GiB` `DSpark-36E-V2-TrueMass-MXFP4` in `~2 s` with zero double-quantization) or single-pass re-quantizes `DSpark` (`Q8_0 → IQ2_S` `4.5 GiB` or `IQ2_XXS` `3.70 GiB`, with a 2-bit double-quantization guard) for 100%-VRAM fit.
- `--apply-phase-b-deltas <deltas_dir> --shards <q8_dense_dir> [--fast-tail-shards <iq2_tiered_dir>] --base-arex <pre_arex.bin> [--imatrix <unsloth_imatrix>] --emit-self-contained-harex <k_hot> --out-dir <out_dir>`: Pure-Rust streaming Phase B `.safetensors` merger folding learned router rows, selection biases, `Q8_0` shared-expert heals, and Rank-64 LoRA deltas into top-`<k_hot>` `MXFP4` `blk.{il}.ffn_{gate,up,down}_exps_hot.weight` Bank A tensors and pre-AREX imatrix-weighted tiered `ffn_*_exps.weight` tensors while zero-double-quant copying cold `[k_hot..384)` slices (`190.34 GiB` `AREX-HAREX_H100_V1`).
- `--blend-arex <a.bin> <b.bin> --weight <w> --out-arex <out.bin>`: Blend live coding and `imatrix` expert rankings.
- `--shards <dir_or_list> [--imatrix <path>] --sort-experts-by-arex <ranks.bin> [--exclude-engram] <PROFILE> (--dry-run | --out-dir <dir>)`:
  - `--rig-tiered`: `142.4 GiB` `AREX-IQ2_TIERED` pack (`23.85–29.92 tok/s` `spec_k=4`).
  - `--arex-lossless-q8`: `277.5 GiB` `AREX-MXFP4_Q8_DENSE` pack (`100%` untouched native `MXFP4` routed experts + `Q8_0` imatrix 2D dense reclaiming `6.13 GiB` VRAM; hardlinks unchanged `AREX`-sorted shards in O(1) — `14.0 s` repack; runs at **`22.98–28.98 tok/s`** via automatic `H-AREX` Dual-Bank companion mounting or `6.15–7.57 tok/s` uniform with `AIRIG_DISABLE_HAREX=1`).
  - `--arex-lossless`: `284.6 GiB` zero-requantization pure `AREX` physical permutation.
  - `--path1-hybrid`: `~235 GiB` (`Q8_0` dense + lossless `MXFP4` `ffn_down_exps` + imatrix `IQ3_S` `L02..39` `ffn_gate/up_exps`).
  - `--path1-fast`: `~202 GiB` (`Q8_0` dense + imatrix `IQ3_S` `ffn_down_exps` + `IQ3_XXS` `L02..39` `ffn_gate/up_exps`).
- `scripts/fetch_and_pack_dsv41_path1.sh [--mode lossless|lossless-q8|hybrid|fast] [--dry-run] [--clean-raw]`: Resumable `hf-xet` fetch + single-pass `dspark-IQ2_XXS` compaction + `AREX` packing pipeline (reusing existing `engram-MXFP8`).
