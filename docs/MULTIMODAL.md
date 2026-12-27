# AI-Rig Multimodal & Document Inference Architecture (`docs/MULTIMODAL.md`)

AI-Rig supports native multimodal inference across **raster/vector images, PDFs, Office suites, spreadsheets, and structured documents** using 100% Pure Rust (`airig-media`), `mmap`-streamed `mmproj-*.gguf` sidecars (`airig-gguf/src/mmproj.rs`), and isolated AMD RDNA4 (`gfx1201`) HIP/WMMA vision & 3D M-RoPE kernels (`crates/airig-hip/kernels/gfx1201_vision.hiph`) — with **zero permanent VRAM growth** and **0.0% regression** on text-only LLM/MoE inference.

---

## 1. Zero-Regression Design Guarantees

Multimodal support is engineered so text-only workloads pay **zero** compute, memory, or latency tax and active LLM decode slots remain responsive while images/PDFs are processed:

1. **Zero Permanent VRAM Cost (`StreamedVisionEncoder`)**: Vision weights (`mmproj-*.gguf`) are never pinned in GDDR6. During image encoding (`crates/airig-models/src/vision.rs`), `StreamedVisionEncoder` streams each ViT layer from a read-only `mmap` directly into a **`VisionArena` backed by borrowed dormant prefill scratch buffers** (`Dsv41Scratch` or `Qwen4Exp` `ScratchBuffers`). All borrowed buffers return untouched before trunk prefill starts.
2. **Zero `amdkfd` `munmap()` Stalls**: Allocates `0 B` of dynamic `hipHostMalloc` / `hipHostFree` or multi-BO `hipHostRegister` (`userptr`) buffers during multimodal requests, avoiding Linux KFD MMU-notifier PTE revalidation overhead on subsequent CoW `fork_session` calls.
3. **Zero DDR5 MoE Displacement on `>= 100 GiB` Packs**: When `total_trunk_bytes >= 100 GiB` (e.g., `DeepSeek-V4.1-Flash-1214`), `StreamedVisionEncoder` issues `madvise(..., MADV_DONTNEED)` across the `mmproj` mapping after opening and after each uncached ViT encode so clean page-cache pages never evict warm DDR5 MoE experts (`VmSwap = 0`).
4. **0.0% Baseline HSACO Kernel Drift**: All 10 vision, 3D M-RoPE, and modality-forked VL routing kernels live in [`crates/airig-hip/kernels/gfx1201_vision.hiph`](../crates/airig-hip/kernels/gfx1201_vision.hiph) included at the tail of `gfx1201_ops.hip`. Unbundled ELF inspection (`clang-offload-bundler` + `llvm-readelf --notes`) verified **identical LDS, scratch, SGPR, and VGPR counts across all 237 baseline LLM kernels**.
5. **Fast-Path Text Bypass & Off-`PinnedPool` Ingestion**: `messages_need_media_ingest` short-circuits pure-text requests with zero allocations and zero `spawn_blocking` dispatch. When attachments are present, image decoding, PDF rasterization (`hayro`), and Office XML parsing run on a 2-permit `tokio::task::spawn_blocking` semaphore — never using `PinnedPool` AVX-512 cores `1..=7` or blocking GPU dispatch Core 0.
6. **Non-Stalling Decode Interleaving & `HostVisionEmbeddingLru`**: Multi-image/multi-page requests submit one `EngineCmd::EncodeVisionImage` per image; while active decode slots are running, `"airig-engine-worker"` yields between encoded images so ongoing SSE token generation stays smooth. Encoded BF16 trunk embeddings (`~2.7 MiB` per high-res image) are cached in a `64 MiB` host LRU (`AIRIG_VISION_LRU_MB`) keyed by canonical `RGB8 + resize geometry + projector type` SHA-256 so repeated multi-turn images hit in `< 1 µs`.

---

## 2. Supported Formats (`crates/airig-media`)

All decoding and rasterization is implemented in Pure Rust (`#0` Poppler / PDFium / MuPDF / OpenCV / ImageMagick C++ wrappers):

| Category | Formats | Backend Crate(s) | Output Segments |
| :--- | :--- | :--- | :--- |
| **Raster Images** | `PNG`, `JPEG` (with EXIF tags `1..=8` auto-orientation), `WebP`, `GIF`, `BMP`, `TIFF` | `image = "0.25"` | Alpha composited over opaque white into canonical `RgbImageU8` + SHA-256 |
| **Vector Graphics** | `SVG` (`.svg`, `image/svg+xml`, XML `<svg` sniff) | `resvg = "0.45"` (`usvg` + `tiny-skia`) | Rasterized over white up to `1024–2048 px` long edge into `RgbImageU8` |
| **PDF Documents** | `%PDF-` / `.pdf` (`PdfMode::{Hybrid, Vision, Text}`, `PageRange`) | `hayro = "0.10"` (`#![forbid(unsafe_code)]`) + `lopdf = "0.36"` | `Hybrid` (default): `hayro` raster at `144 DPI` (`max_visual_pages = 16`) + `lopdf` digital text anchors; falls back to structured text beyond `max_visual_pages`. `Vision`: visual pages only. `Text`: digital text only (auto-rasterizes scanned 0-glyph pages when vision is loaded). |
| **Word / Slides / E-Books** | `.docx`, `.pptx`, `.odt`, `.odp`, `.epub` | `zip = "2"` + `quick-xml = "0.37"` | Reading-order Markdown headings, paragraphs, & Markdown tables + **inline embedded images** (`word/media/*`, `ppt/media/*`, etc.) decoded in appearance order as interleaved `IngestedSegment::Image` |
| **Spreadsheets** | `.xlsx`, `.xls`, `.ods` | `calamine = "0.40"` | Structured per-sheet Markdown tables |
| **Delimited / Markup / Text** | `.csv`, `.tsv`, `.html`/`.xhtml`, `.rtf`, `.md`, plain text / code | Pure-Rust parsers in `office.rs` | Formatted Markdown tables or extracted UTF-8 text blocks |

---

## 3. Vision Tower & Projector Pipelines

### 3.1 `DeepSeek-V4.1-Flash-1214` (`clip.projector_type = "deepseek41v"`)
Discovered automatically from `~/models/deepseek-v4.1-flash-1214/mmproj-BF16.gguf` (`927.2 MiB`, `485M` params) whenever `projection_dim == 5120`:
1. **Preprocessor (`preprocess_deepseek41v`)**: Dynamic tiling grid planner (`plan_grid`, `min_pixels = 12,096`, `max_pixels = 2,152,080`), aspect-preserving Zen 4 AVX-512 strip-mined Pillow-exact bicubic resize (`64.12 -> 8.54 ms` on `3840×2160` 4K, `7.51×` faster, `max_diff = 0`, L2-tiled without 62 MiB intermediate DRAM buffers), symmetric `ImageOps.pad(..., fill=127)`, and an L1-resident `3 × 256` `[0.5, 0.5, 0.5]` mean/std + IEEE BF16 round-to-nearest-even (`bf16` RTNE) LUT (`0`-ULP parity).
2. **ViT Tower (`32` layers, `n_embd = 1024`, `n_head = 16`, `head_dim = 64`, `n_ff = 2816`)**:
   - Patch projection (`v.patch_embd.weight` + bias) via `vision_patch_linear_f32`.
   - `32` transformer blocks using RMSNorm (`1e-5`), independent `(row, col)` `GGML_ROPE_TYPE_VISION` (`theta = 10000.0`, `vision_qkv_split_rope2d_f32`), Wave32 BF16 WMMA non-causal FlashAttention (`vision_full_attn_wmma_gfx12`), and SwiGLU MLP.
3. **`3×3` Merge & Aligner (`v.post_ln`, `mm.1`, `mm.2`)**:
   - `v.post_ln` RMSNorm followed by `vision_unfold_pad_f32`: channel-outer `3×3` `F.unfold` (`col = c * 9 + dy * 3 + dx`, right/bottom zero-padding to multiples of `n_merge = 3`), expanding `[n_p, 1024] -> [llm_h * llm_w, 9216]`.
   - 2-layer **exact ERF GELU** MLP (`mm.1`: `9216 -> 5120`, `vision_gelu_f32(..., tanh_approx=false)`, `mm.2`: `5120 -> 5120`).
   - `vision_dsv41_frame_tokens_f32` inserts reading-order sentinels (`img_start`, `image_newline` at every row end, `img_end`), emitting `llm_h * (llm_w + 1) + 2` embeddings of dim `5120`.
4. **Trunk Injection, Modality-Forked VL Routing & Engram Suppression**:
   - `media_router` inserts `n_llm_tokens` repeats of `<｜deepseek_image｜>` (`ID 129_264`).
   - `crates/airig-cpu/src/ple.rs`: `compute_engram_indices` maps `129_264` to `DSV41_ENGRAM_DEAD (-1)` (blocking n-gram context hash contamination across image boundaries) and `gather_token_engram_f32_into` zeroes `engram_in` rows at image positions, keeping `dsv41_engram_inject_f32` unchanged.
   - `overwrite_chunk_media_spans` overwrites `self.scratch.cur_norm` immediately after `embed_gather` and before `repeat_hc` in both chunked `forward_trunk_slices` and `32K` mega-slab `run_trunk_slab_inner`.
   - **Modality-Forked MoE Routing (`blk.{0..39}.exp_probs_b_vl.bias`)**: `DeepSeekV41Engine` loads optional `exp_probs_b_vl.bias` (`60 KiB` total VRAM across all 40 layers) and dispatches `moe_topk_sqrtsoftplus_bias_vl_f32` strictly on multimodal prefill chunks containing visual spans, selecting `exp_probs_b_vl.bias` for `<｜deepseek_image｜>` (`129_264`) rows and `exp_probs_b.bias` for text rows while preserving unbiased `sqrt(softplus(logit))` weights and zero overhead on text-only prefill/decode.
   - **Radix KV Isolation**: `mix_media_spans_into_hash` mixes overlapping `MediaSpanMeta { token_start, token_len, llm_h, llm_w, content_sha256 }` digests into the `128`-token NVMe `.rkv` chain hash (strictly zero-cost no-op when `media_spans.is_empty()`).

### 3.2 `Qwen3.8-Flash-Next` & `Qwen4-35B-A3B` (`clip.projector_type = "qwen3vl_merger"`)
Supported for `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`865.5 MiB`, `projection_dim = 2560`, `is_deepstack_layers = [false; 27]`) and `Qwen4-35B-A3B` (`projection_dim = 2048`):
1. **Preprocessor (`preprocess_qwen3vl`)**: `smart_resize` aligned to `patch_size * n_merge = 32` (`min_pixels = 65,536`, `max_pixels = 2,097,152`), emitted in `2×2` spatial block order `(by, bx, dy, dx)`.
2. **ViT Tower (`27` layers, `n_embd = 1152`, `n_head = 16`, `head_dim = 72`, `n_ff = 4304`)**:
   - Still-image dual-frame Conv3D sum `(W0 + W1) * patches + bias` (`16×16×3 = 768 -> 1152`).
   - Bilinear `ALIGN_CORNERS` interpolation of `v.position_embd.weight` (`48×48` grid) via `vision_qwen3_pos_embd_add_f32`.
   - `27` LayerNorm (`1e-6`) + `GGML_ROPE_TYPE_VISION` + `vision_full_attn_wmma_gfx12` + tanh-GELU blocks, followed by `v.post_ln` and zero-copy `2×2` spatial merge (`[n_p/4, 4608] -> mm.0 + GELU(tanh) + mm.2 -> projection_dim`).
3. **3D Interleaved M-RoPE + `QSA` 1D Decoupling (`crates/airig-scheduler/src/radix_kv.rs`, `qwen4exp.rs`, `mtp.rs`)**:
   - Prompt renders `<|vision_start|>` + `n_llm_tokens × <|image_pad|>` (`248056`) + `<|vision_end|>`.
   - For text-only or pure pre-image tokens, RoPE uses normal 1D positions `start_pos + i`. When `media_spans` overlap a prefill chunk, `compute_qwen_mrope_positions` generates `[3 * nt]` `(t, h, w)` coordinates anchored at `img_base` and dispatches `qkv_prep_mrope3d_kv_fp8_strided` with `rope_sections = [hp.rope_sections[0], hp.rope_sections[1], hp.rope_sections[2]]`.
   - Subsequent text chunks, decode steps (`forward_trunk_multi`), and `MtpDraftEngine` (`process_accepted`, `draft_step0_batch`, `draft_tokens`) offset GQA RoPE positions by `session.mrope_pos_delta = sum(max(llm_h, llm_w) - token_len)` (`< 0`), while keeping **pure 1D KV cache slot positions `start_pos + i` in `d_pos` for `qsa_prep_iq_rope`** so `qsa_pool_paged_bf16`'s cached pool positions stay 100% consistent.
   - `SwarmStatePool` propagates `media_spans` and `mrope_pos_delta` across `fork_session`, `rollback_tail`, checkpoints, and optional backward-compatible `AIRSMM01` trailers on `.airs` snapshots.

---

## 4. Compiled `gfx1201` Vision & M-RoPE Kernel Resource Table

Verified directly via `/opt/rocm/llvm/bin/clang-offload-bundler` + `llvm-readelf --notes` on `gfx1201_ops.hsaco`:

| Kernel (`gfx1201_vision.hiph`) | Static LDS (B) | Scratch Spill (`priv`) | SGPRs | VGPRs | Role |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `vision_patch_linear_f32` | `2,176` | `0` | `20` | `29` | Patch Conv2D (`dsv41`) & summed temporal Conv3D (`qwen3vl`) + optional bias |
| `vision_add_bias_f32` | `0` | `0` | `24` | `11` | Row broadcast bias add |
| `vision_gelu_f32` | `0` | `0` | `8` | `8` | Exact `erff` GELU (`dsv41 mm.1`) & `tanhf` GELU (`qwen3vl`) |
| `vision_qwen3_pos_embd_add_f32` | `0` | `0` | `27` | `25` | Bilinear `ALIGN_CORNERS` 2D grid positional embedding + `2×2` block gather |
| `vision_qkv_split_rope2d_f32` | `0` | `0` | `27` | `24` | Split fused QKV `[3*E]` → `[n_head, n_p, hd]` + `GGML_ROPE_TYPE_VISION` |
| `vision_full_attn_wmma_gfx12` | `5,888` | `0` | `75` | `87` | Wave32 BF16 WMMA non-causal ViT FlashAttention (stationary register Q/S/P/O) |
| `vision_unfold_pad_f32` | `0` | `0` | `26` | `13` | `dsv41` channel-outer `3×3` `F.unfold` with right/bottom zero-padding |
| `vision_dsv41_frame_tokens_f32` | `0` | `0` | `25` | `11` | Inserts `img_start`, per-row `image_newline`, and `img_end` sentinels |
| `qkv_prep_mrope3d_kv_fp8_f32` | `1,088` | `0` | `42` | `26` | Interleaved 3D M-RoPE (`T/H/W`) + Q/K RMSNorm + Z-gate + FP8 KV page scatter |
| `moe_topk_sqrtsoftplus_bias_vl_f32` | `0` | `0` | `37` | `102` | Modality-forked `dsv41` MoE top-k routing (`exp_probs_b_vl.bias` on `129_264` rows, `exp_probs_b.bias` on text) |

---

## 5. Real-Time Live Camera, Voice, Replayer & Voice Cloner Architecture

AI-Rig Studio includes an interactive **Live Camera, Screen & Voice** session mode (`crates/airig-router/web/live.js`, `crates/airig-router/src/audio_router.rs`, `crates/airig-media/src/{audio,whisper}.rs`) built on the same zero-permanent-VRAM multimodal invariants:

1. **Zero-VRAM Pure-Rust `WhisperEngine` STT (`crates/airig-media/src/whisper.rs`)**:
   - Memory-maps local `WhisperSpec` (`faster-whisper-base` / `small`) `f16` tensor archives with zero external C++ or Python inference runtimes and `0 B` GPU VRAM usage.
   - Runs anti-aliased `16,000 Hz` windowed-sinc resampling, Slaney-normalized 80-mel log spectrogram extraction (`audio.rs`), and 4-thread x86_64 `AVX2` + `F16C` + `FMA` encoder-decoder inference (`POST /v1/audio/transcriptions`, `~800 ms` on CPU with automatic 99-language detection).
2. **Pre-Roll `16 kHz` VAD, Sentence-Pipelined TTS & Instant Barge-In (`web/live.js`)**:
   - Maintains a continuous `380 ms` circular `16 kHz` pre-roll ring buffer in Web Audio so speech onset detection never clips leading consonants, and monitors adaptive ambient noise floor for hands-free utterance commit and `240 ms` sustained-energy barge-in interruption while AI-Rig is speaking.
   - Streams Markdown-stripped clauses from `/v1/chat/completions` SSE directly into device `SpeechSynthesis` or pipelined local WAV chunks (`POST /v1/audio/speech` via `piper`, `espeak-ng`, or `ffmpeg` `libflite`).
3. **Perceptual `32×32` Scene-Diff Frame Gating & Stateful KV Reuse**:
   - Downscales webcam (`672 px` fast ~155 visual tokens, or `1008 px` HD ~352 tokens) and `getDisplayMedia` screen-share frames on an offscreen canvas.
   - In `Smart Scene-Diff` mode, compares `32×32` luma thumbnails between turns: steady camera views skip redundant ViT encoding and hit `99%` stateful KV cache reuse (`~1.5 s` follow-up turn even on `748B` `DeepSeek-V4.1`), while scene changes `>= 6.2%` append delta visual spans seamlessly.
4. **Turn Audio Replayer & Future-Proof `24 kHz` Voice Cloner Store (`LocalVoiceProfileStore`)**:
   - Spoken user utterances and concatenated assistant WAV responses archive automatically to `/v1/files` (`audio/wav`) as `msg.voice_clip` (kept separate from LLM document attachments), enabling 1-click **▶ Replay** and **+ Enroll Voice** directly on chat transcript messages.
   - `POST /v1/audio/voices` canonicalizes reference samples into DC-centered, `-1.5 dBFS` peak-normalized `24,000 Hz` mono PCM16 `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/voices/<id>/reference.wav` alongside `profile.json` (auto-transcribing `ref_text` via `WhisperEngine` when omitted, plus `PUT /v1/audio/voices/{id}/embedding` for `.safetensors` speaker latents) and dispatches pluggable zero-shot cloners via `AIRIG_VOICE_CLONER_URL` or `AIRIG_VOICE_CLONER_CMD`.
