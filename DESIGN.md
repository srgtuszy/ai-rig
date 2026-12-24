# AI-Rig Architecture & System Design (`DESIGN.md`)

AI-Rig is a vertically integrated pure-Rust + raw AMD RDNA4 (`gfx1201`) HIP/WMMA + Zen 4 AVX-512 multimodal inference runtime and local HTTP/SSE multi-agent gateway (`v0.1.0`, MIT License). It is built to run frontier sparse Mixture-of-Experts (MoE) models — from **`100%`-VRAM `Qwen4-35B-A3B`** (`180.6–181.9 tok/s` solo, `250.7–251.3 agg tok/s` 4-agent swarm, `4,020–8,919 tok/s` prefill) up to **`748B` `DeepSeek-V4.1-Flash-1214`** (**`18.09+ tok/s`** exact / **`27.00 tok/s`** `PSR=balanced` (`12/18` full 6-pillar parity) / **`32.73 tok/s`** `PSR=turbo` (`11/18`) 18-task 6-pillar avg, **`30.56–37.71 tok/s`** (`PSR=balanced`) and **`41.49–47.05 tok/s`** (`PSR=turbo`) vs `17.46–18.39 tok/s` (exact) live `:8091` `bench`, **`25.87–29.86 tok/s`** (`PSR=balanced`) and **`31.43–33.56 tok/s`** (`PSR=turbo`) vs `13.16–16.52 tok/s` (exact) live `<think>` Rust codegen, **`34.01 tok/s`** exact Oracle `spec_k=4`, and **`2.537` held-out PPL** on self-contained `190.34 GiB` **`AREX-HAREX_H100_V1` + `DSpark-36E-V2-TrueMass-MXFP4`**; `30.3 tok/s` warm / `27.9 tok/s` cold on `AREX-IQ2_TIERED`; **`485.3 tok/s`** cold `20.7K` Mega-Slab prefill; `256K` All-VRAM / `1M` Pinned-UVA) alongside zero-permanent-VRAM `mmproj` vision & Pure-Rust PDF/Office ingestion — on a single **32 GiB R9700 GPU + 64 GiB DDR5-6000 host + dual PCIe 4.0 NVMe**.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    Clients["Local Clients / Pi Coding Agent / airig-ctl"]

    subgraph Gateway["crates/airig-router (Tokio Multi-Thread HTTP/1.1 + SSE on 127.0.0.1:8091)"]
        HTTP["Async HTTP + SSE Handlers\n/v1/chat/completions · /v1/messages · /v1/files\n/v1/swarm/fork · /v1/swarm/release · /v1/models/load"]
        Media["media_router + airig-media\nPure-Rust Image/SVG · Hybrid hayro/lopdf PDF · Office XML"]
        Parsers["Model-Specific Templates & Parsers\ndsv41_chat (｜DSML｜) · qwen_chat · glm_chat"]
        Telem["Lock-Free Read Telemetry\n/v1/status · /health · /metrics\n(Arc<RwLock<TelemetrySnapshot>>)"]
    end

    subgraph Worker["Dedicated OS Thread: airig-engine-worker (HIP-Bound Once)"]
        Sched["Continuous Batch Loop (MAX_ACTIVE_SLOTS = 4)\n5 ms Coalesce · Interleaved ViT · Hot Swap · Adaptive spec_k"]
    end

    subgraph Engine["crates/airig-models (EngineBackend Dispatch)"]
        DSV41["DeepSeekV41Engine (40L, 15,360 Experts)\nMLA+SWA+Indexer · 32K BF16 Mega-Slab · DSpark · Engram"]
        Qwen["Qwen4ExpEngine (Qwen4-35B-A3B / Qwen3.8)\nGDN + GQA DKQ=256 + 3D M-RoPE + PLE + MtpDraftEngine"]
        GLM["Glm5NextEngine (glm5-next)\nSinkhorn mHC + KDA + MLA/KPool + GlmMtpEngine"]
        Vis["StreamedVisionEncoder (0 B Permanent VRAM)\ndeepseek41v & qwen3vl_merger + 64 MiB BF16 LRU"]
        Head["ScreenedLmHead (2-bit iu8 WMMA + Top-512 Rescore)"]
    end

    subgraph Core["Low-Level Crates"]
        Pool["airig-scheduler\nPaged FP8 GQA/MLA KV · 3D M-RoPE · CoW Forks · .airs (AIRSMM01)"]
        Radix["Persistent NVMe Radix KV Store\n~/.cache/ai-rig/dsv41_radix_kv_v1/*.{rkv,swa}"]
        Gram["airig-grammar\nSchemaDfa Byte-Level Logit Bitmask"]
        HIP["airig-hip\nlibamdhip64 FFI + gfx1201_ops.hsaco (WMMA, FP8, mHC, vision.hiph)"]
        CPU["airig-cpu\nZero-Stall Zen 4 AVX-512 VBMI/VNNI + Dual-NVMe O_DIRECT + Engram/PLE"]
        GGUF["airig-gguf\nZero-Copy Multi-Shard mmap GGUF v3 + mmproj + airig-dsv41-quant"]
    end

    Clients --> HTTP
    Clients --> Telem
    HTTP --> Media --> Parsers
    Parsers -->|"mpsc::Sender<EngineCmd>"| Sched
    Sched -->|"Refresh"| Telem
    Sched --> DSV41
    Sched --> Qwen
    Sched --> GLM
    DSV41 --> Vis
    Qwen --> Vis
    DSV41 --> Head
    Qwen --> Head
    DSV41 --> Radix
    DSV41 --> Pool
    Qwen --> Pool
    GLM --> Pool
    Sched --> Gram
    Engine --> HIP
    Engine --> CPU
    Engine --> GGUF
```

---

## 2. Multi-Architecture Backends & Memory Layouts

### 2.1 `deepseek41` — `DeepSeek-V4.1-Flash-1214` (`748B` Total, Zero Experts Dropped)
- **Model Anatomy**:
  - `552B` backbone: `40` layers, `384` routed experts/layer (`15,360` total), `hc_mult=4` Hyper-Connections, local `SWA-128` sliding-window rings (`raw_kv`, `O(1)` VRAM = `10.5 MiB` fixed), and 4 cross-layer shared MLA-512 + Lightning Indexer KV pools (`3,200 B/tok` in FP16, quantized to **`FP8 E4M3` + FP16 scale**).
  - `196B` Engram n-gram tables: `189 GiB` `MXFP8` lookup file streamed via zero-write seqlock + `pread64` (`gather_token_engram_f32_into`, inline fast path up to `192` cached tokens).
  - `DSpark` speculative draft sidecar: either `0`-ULP natively carved to **`DSpark-36E-V2-TrueMass-MXFP4` (`2.59 GiB`, `2,679 MiB` VRAM — saving `1,141 MiB` VRAM via 80-sequence `<think>` + `code/DSML` continuous routing-mass `128 -> 36` expert slicing directly from native `MXFP4` routed experts + `Q8_0` dense layers + `F32` routers with `0` double-quantization rounding, lifting `<think>` routing mass coverage to `79.9% / 91.9% / 99.3%` across `L0..L2` and live `bench` acceptance to `76.5–78.9%`)** or single-pass compacted from `Q8_0` (`7.5 GiB`) to **`IQ2_S` (`4.5 GiB`)** / **`IQ2_XXS` (`3.70 GiB`, `3,820 MiB` VRAM)** so `100%` stays resident in R9700 VRAM (`spec_k = 4`).
- **Custom `AREX` & Hardware-Aware Forged Packs (`airig-dsv41-quant.rs`, `airig-forge`, `scripts/colab/`)**:
  - **`AREX-HAREX_H100_V1` (`190.34 GiB` Self-Contained Forged `H-AREX` + `DSpark-36E-MXFP4`)**: Sequentially optimizes all `40` layers (`L00..L39`) against the untouched 40-layer `UD-Q8_K_XL` teacher stream (`L39` `lm_head` Top-64 KL `0.06188 -> 0.06139` nats) using tier-locality loss (`[0..64)` VRAM Bank A, `[64..200)` DDR5, `5×` NVMe tail penalty), `Q8_0` shared-expert healing, and Rank-64 LoRA folded into top-64 `MXFP4` `blk.{il}.ffn_{gate,up,down}_exps_hot.weight` tensors (`MADV_DONTNEED`-dropped after upload, `VmSwap = 0`) + pre-AREX imatrix-weighted tiered `ffn_*_exps.weight` (`--apply-phase-b-deltas --emit-self-contained-harex 64 --base-arex config/expert_rank_deepseek41_coding.bin`). With `380` pinned `MXFP4` Bank A experts + `1,381` dynamic `ClassLRU` Bank B slots (`1,761 / 15,360` GPU experts at `256K` All-VRAM KV), it achieves **`2.537` Held-Out PPL** (`37/48` Top-1), **`34.01 tok/s`** (`86.2%` accept) Oracle `spec_k=4`, **`20.87 tok/s`** `fenwick_tree`, and **`18.09 tok/s`** (`1.28×` / **`+28.3%`** speedup, faster on `18/18` tasks) at **`12/18` (`67%`)** deterministic 6-pillar parity (`JSD = 0.0105` nats).
  - **`AREX-IQ2_TIERED` (`142.4 GiB`, `--rig-tiered`)**: Mixed-precision per-layer quant (`ffn_gate/up` original on `0..=14`, `IQ2_XXS` on `15..=39`; `ffn_down` `IQ3_S` on `0..=1`, original on `2..=4, 14`, `IQ2_S` on `15..=24, 37..=39`, `IQ2_XXS` on `5..=13, 25..=36`; dense `Q8_0 → Q4_K` saving `1.97 GiB` VRAM) → **`23.85 tok/s` cold / `29.92 tok/s` warm** `spec_k=4` decode (`82.0%–84.0%` VRAM hit rate).
  - **`H-AREX` Dual-Bank on `AREX-MXFP4_Q8_DENSE` (`100% Q8_0` Dense Trunk + Companion Fast Tier)**: Automatically keeps **100% of `AREX-MXFP4_Q8_DENSE`'s `Q8_0` + `F32` dense trunk (`7,569 MiB` VRAM)** and permanently pins **`380` super-hot Native `MXFP4` experts** in VRAM Bank A (`Dsv41GpuMoeHotBank`, `IU8` 4-bit WMMA, tunable via `AIRIG_HAREX_MXFP4_EXPERTS`) while mounting the byte-verified `40/40` AREX-aligned fast tier into dynamic `ClassLRU` Bank B (`1,267–1,364` slots), `37.28 GiB` DDR5, `1,440` zero-copy GTT slots (`12.79 GiB`), and the existing `86.54 GiB` `5:1` dual-NVMe `O_DIRECT` sidecar (`0` extra disk bytes, `VmSwap = 0`) → **`22.98 tok/s` cold / `27.12 tok/s` warm** (`deepseek41_smoke`), **`27.09–28.98 tok/s`** Oracle, **`19.66–20.54 tok/s`** `fenwick_tree` `<think>` Rust codegen, and **`3.512–3.838` Agg Held-Out PPL** (vs `4.757` on `AREX-IQ2_TIERED`). Pass `AIRIG_DISABLE_HAREX=1` for uniform `277.5 GiB` `MXFP4` (`1,070` GPU experts, **`3.129` Agg PPL**, `2.055` Rust PPL `15/16` Top-1, `6.15–7.57 tok/s`). Unchanged `AREX`-sorted shards hardlink in O(1) (`14.0 s` total repack).
  - Physically reorders all `384` expert slices (and matching router rows/biases) hottest → coldest on disk via `--sort-experts-by-arex` using blended coding + `imatrix` saliency (`config/expert_rank_deepseek41_coding.bin`).
- **3-Tier Memory Layout (`256K` All-VRAM vs `1M` Pinned-UVA) & Dual-Engine Regime B Split-Join**:
  - **Tier 1 — R9700 VRAM (`32,624 MiB`)**: `2,268 / 15,360` GPU experts (`20,596 MiB` on `AREX-IQ2_TIERED`; `1,647–1,744` dual-bank experts on `H-AREX` `Q8_0`-dense; `1,070` on uniform `MXFP4`) managed by an **8-class `ClassLRU` (`CRF` half-life = 128 steps, retained across evictions)** + single-pass `combined_e2s` `moe_reduce_topk`, dense weights (`5,096–7,569 MiB`), `DSpark` (`3,820–4,630 MiB`), `256K` FP8 KV + state (`1,716 MiB` at `kv_pages = 16384, recr_slots = 1`), `526–610 MiB` free. At `1M` (`kv_pages = 65536`), `idx_k_fp8` stays in VRAM while `comp_kv_fp8` overflows to `PinnedHostBuffer` UVA (`kv_state = 1,737 MiB`, **`+21 MiB`** for `4×` context).
  - **Tier 2 — DDR5-6000 RAM (`64 GiB`, `VmSwap = 0`)**: `3,297–3,837` static warm CPU experts (`34.7–37.3 GiB`) + driver-owned ROCm GTT `PinnedHostBuffer` **`Dsv41DecodeTailCache`** (`12.79–12.84 GiB` / `1,440` slots on `H-AREX` & `IQ2_TIERED`; `9.81 GiB` / `560` slots on uniform `MXFP4`, zero-copy SDMA + zero KFD `userptr` MMU-notifier overhead). During Regime B (`nt <= 16`) decode, ready misses split across **cIOD PCIe x16 `h2d_stream`** (`~24.7 GB/s`, up to 6-expert bank-planar pipelined `gate+up` vs `down` AVX-512 NT staging `airig_cpu::copy_bytes_nt` + async `h2d_stream` `~500 GB/s` VRAM D2D/`e2s` `ClassLRU` promotion via GPU-only `promo_war_ev`/`promo_done_ev`) and **8-core Zen 4 AVX-512** (`~29.5 GB/s` multi-token VNNI) via an exact Min-Max Makespan balancer with zero-copy GTT offload priority (`gtt_tail_cpu_hits` reduced `-71%..-86%`) and zero-alloc stack buffers.
  - **Tier 3 — Dual-NVMe `5:1` `io_uring` `O_DIRECT` Cold Sidecar (`86.54–217.61 GiB`)**: Cold experts (`rank >= hot_skip_ranks`) packed 4K-aligned (`gate || up || down`) across `nvme0n1` and `nvme1n1`, streamed via worker-bound Linux 7.0 `io_uring` (`URING_ENTRIES = 512`, `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN`, `IOSQE_FIXED_FILE` registered fds, `IORING_OP_READ_FIXED` `<= 512 MiB` pinned GTT iovecs, 1 MiB SQE dual-NVMe splitting, dual-drive `P2a` pre-attention cold prefetch + non-blocking `try_append_batch` post-attention delta SQE append, optional `AIRIG_NVME_TAIL_SKIP_W`) with zero kernel worker wakeups, zero `pin_user_pages` page-table walks, and zero warm-DDR5 eviction.
- **`32K` Single-Sweep `BF16` Mega-Slab Prefill + `0`-ULP Layer-20 Light-Cone Prompt Skip & 8-Core Warm Packing**: `max_slab_chunks() = 32` (`32,768` tok at `max_chunk = 1024`) marches all tokens through each layer in one NVMe sweep with 8-core parallel `pack_warm_items` + R9700 `64×64` BF16 WMMA on `> 384`-tok slabs, and because compressed MLA + indexer KV sources terminate at layer `20` (`[2, 8, 14, 20]`), layers `21..=39` prune prefix sub-chunks outside the exact `SWA_WINDOW = 128` backward light-cone of output/Radix-anchor windows (**`485.3 tok/s`** cold at `20.7K`, **`+48.8%`** over `326.1 tok/s` unskipped; `309.3–332.1 tok/s` unskipped vs `~25 tok/s` token-major baseline). Short/medium Regime C prefills (`17..=384` tok) use `dual_write_h_cur`, merged `d2h_ev`, cross-layer `allow_lookahead`, `Dsv41DecodeTailCache` GTT hit bypass, and multi-token VNNI (`P=1..=5`) + `<= 8`-pair L3 sub-chunks + 8-core `0`-ULP CSR reduction (`+23–29%` faster short-prompt TTFT; `1,139 ms` `299`-tok Phase 4a).
- **Persistent `128`-Tok Content-Addressed NVMe Radix KV (`~/.cache/ai-rig/dsv41_radix_kv_v1`)**: Stores chained-hash `.rkv` + `.swa` anchor blocks on disk across restarts (`1.55 s` TTFT on `16.5K` prefix / **`10,642 eff tok/s`**, `8.69×` tail-edit speedup, **`16/16` lockstep parity**).

### 2.2 `qwen4exp` — `Qwen4-35B-A3B` (`100%` VRAM) & `Qwen3.8-Flash-Next`
- **`Qwen4-35B-A3B` (`UD-Q5_K_XL`, `40.2 GiB`)**: `40/40` layers, **`10,240 / 10,240` GPU experts**, embedded MTP (`680 MiB`), `ScreenedLmHead`, `14,336` FP8 + QSA KV pages (`229,376` tok), `recr_slots = 8`, `1,116 MiB` free VRAM → **`180.60–181.85 tok/s` solo** (`190.63` @ `71.6%` acc), **`250.72–251.29 agg tok/s` 4-agent swarm**, **`8,919.1 / 5,516.8 / 4,050.3 tok/s` prefill** (`1.4K / 2.9K / 6.35K`), **`329–334 µs` avg CoW fork**.
- **`Qwen3.8-Flash-Next` (`IQ3_S`, `~84 GB` 2-shard + `947 MiB` `mtp-q2_0.gguf`)**: `48/48` layers (`11,628–11,915 / 24,576` GPU experts at `8,192` KV pages, `524–530 MiB` free VRAM), `5` GDN/Conv1d/PLE slots, 3-regime hybrid MoE (`ColdMoeGpu` + 3-thread SMT packer on CPUs `14, 15` + 7-core AVX-512 on Cores `1..=7`) → **`72.61 tok/s` solo**, **`114.01 agg tok/s` swarm**, **`1,408–1,475 tok/s` prefill**, **`398 ms` `.airs` cold-restart `6.7K` TTFT**.

- **DeepSeek-V4.1 `H-AREX` Dual-Bank `Q8_0` Dense / `AREX-IQ2_TIERED` / `AREX-MXFP4_Q8_DENSE`** (`748B`): Includes native `deepseek41v` `mmproj-BF16.gguf` support (`927 MiB`, `32`-layer RMSNorm+SwiGLU ViT, `3×3` `F.unfold`, ERF-GELU aligner, `[img_start, (row..., image_newline)*H, img_end]` sentinels, `DSV41_ENGRAM_DEAD (-1)` placeholder suppression on `<｜deepseek_image｜>`, and content-hashed Radix `.rkv`/`.swa` prefix keys).
- **`qwen4exp`** (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`): Includes `qwen3vl_merger` support (`27`-layer LayerNorm+GELU ViT, dual-frame still Conv3D sum, bilinear `ALIGN_CORNERS` positional embedding, `2×2` merger, 3D Interleaved M-RoPE on GQA/MTP with 1D KV-slot isolation for `qsa_prep_iq_rope`, and optional `AIRSMM01` `.airs` trailers). See [`docs/MULTIMODAL.md`](docs/MULTIMODAL.md).

### 2.3 `glm5-next` — `GLM-5.3-Flash` (`320B / 18B` Active)
- Auto-dispatched via `EngineBackend` on `general.architecture = "glm5-next"`, using Sinkhorn-20 mHC, BF16 Kimi Delta Attention (KDA), NoPE FP8 MLA + causal `KPool` indexer (`mla_kv.rs`), `AIRS` v2 NVMe swap, and `glm_chat.rs`. Repacked offline via `airig-ctl repack-glm5`.

---

## 3. Custom RDNA4 (`gfx1201`) & Zen 4 AVX-512 Kernels

### 3.1 RDNA4 HIP/WMMA (`crates/airig-hip/kernels/gfx1201_ops.hip` + `gfx1201_vision.hiph`)
- **Isolated Vision & 3D M-RoPE Kernels (`gfx1201_vision.hiph`)**: 9 zero-spill RDNA4 kernels (`vision_patch_linear_f32`, `vision_add_bias_f32`, `vision_gelu_f32`, `vision_qwen3_pos_embd_add_f32`, `vision_qkv_split_rope2d_f32`, Wave32 BF16 WMMA `vision_full_attn_wmma_gfx12` at `5,888 B` LDS / `87` VGPRs, `vision_unfold_pad_f32`, `vision_dsv41_frame_tokens_f32`, and `qkv_prep_mrope3d_kv_fp8_f32`) with verified **0.0% baseline drift across all 227 LLM kernels**.
- **2-Bit Lloyd-Max `iu8` WMMA `ScreenedLmHead`**: `pack_w2bit_quant_gfx12`, `quant_q8_1_screen_f32`, `head_screen_2bit_wmma_gfx12` (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`), `head_pick_top4x128_f32` (128 WG Top-512), and `head_rescore_rows_f32` — cuts LM head latency/VRAM dramatically across `Qwen4-35B-A3B` and `DeepSeek-V4.1`.
- **19-Type Quantized GEMM/WMMA, `0`-Spill HSACO (`309/309`), `v_perm_b32` 4-Bit Unpack, Native `FP8`/`IU8` WMMA MoE & Zero-Atomic BF16 MoE Down**: On-the-fly register/LDS dequant for `F32..Q2_0` (including `IQ*` and `MXFP4`/`MXFP8`) with `0 B` register spills across all `309` compiled `gfx1201` kernels; exact IEEE-FP32 `float4`-tiled `gemm_f32_tiled_gfx12` (`64×64×16`, `2.11×` faster F32 router/indexer prefill); 3-instruction `v_perm_b32` E2M1→E4M3 (`mxfp4_4nib_to_e4m3`) and `unpack_quant_8_fp8_ct<QT>` (`__builtin_amdgcn_cvt_pk_fp8_f32`) feeding native RDNA4 FP8 E4M3 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, `0` spill) for `MXFP4`, `Q4_K`, `Q5_K`, and `Q6_K` `gate+up`/`down`; zero-atomic `BF16` MoE down (`moe_wmma_dn_bf16_*` + `moe_down_bkt_bf16_*` + `uint4` `moe_reduce_topk_bf16_add_f32`, `4.11×` faster `Q6_K` down prefill); 4-token-blocked (`cs += 4`) specialized MoE decode with 32-bit `v_cvt_f32_ubyte` + branchless sign-XOR `IQ2_XXS`/`IQ2_S` unpack (`-17%` to `-20%`) and specialized `moe_wmma_dn_iq2s`; fused `Q8_0` HC (`hc_down_silu_inject_q8_0_mt*`, `hc_up_pregated_q8_0_mt*`, `hc_up_pregated_wmma_q8_0`) and compile-time `Q8_0` `shexp_gate_up_glu_q8_0_mt*` + nullable-gate `shexp_down_sigmoid_acc`; `v_perm_b32` `IU8` WMMA for `IQ4_XS` `gate+up`; and static LDS capped at `<= 16,384 B` (4 WG/WGP) in `moe_wmma_down_q_impl` with XOR-swizzled `out[64][64]`.
- **DeepSeek-V4.1 FP8 MLA/Indexer (FP16-WMMA), Zero-SDMA Dual-Write, Fused mHC+RMSNorm & Coherent Host Mailbox**: `dsv41_compressor_pool_r2_fp8_f32`, `dsv41_store_kv_fp8`, `dsv41_indexer_score_fp8_f32`, native 16-head FP16-WMMA `dsv41_mla_attn_512_fp8_wmma_gfx12` (`13,136 B` LDS, `0` spill, `attn_dev_err = 1.61e-4`, `-34.3%` latency vs SIMT `dsv41_mla_attn_512_fp8_f32`, using single-element `__builtin_amdgcn_cvt_f32_fp8`, avoiding `SWDEV-532959`, plus `expf_hw()` hardware `v_exp_f32`), fused `q_a + kv` dual-output `Q8_0` GEMMs (`gemm_quant_dual`) and fused `run_clamped_shexp_add` (`5 -> 2` launches/layer, cutting total DeepSeek-V4.1 `PSR=balanced` GPU kernel time by `-19.2%` [`24,853 → 20,069 ms`] and `-24.0%` launches [`380,804 → 289,250`]; live `7d3e52b` `sidecar=dual_5_1` `bench`: `28.52 → 36.28 tok/s`, `2,443.4 tok/s` `5.6K` Phase 1b), `dsv41_hc_apply_pre_f32` VGPR->VRAM+GTT dual-write (eliminating 40 ROCm SDMA DtoH calls/step), fused `mhc_post_combine_rmsnorm_noweight_f32` (`47` VGPRs, `64 B` LDS, `0` spill, eliminating 92+ launches/step), 1-block 8-warp fused `moe_topk_sqrtsoftplus_buckets_pack_f32` (`6,212 B` LDS) with 8-wave `__threadfence_system()` + `PinnedHostBuffer::alloc_coherent` atomic `host_seq_out` mailbox (zero ROCclr ioctl sync), `nt > 256` ring guard in `dsv41_store_kv_fp16`, and 512-element bitonic sort in `dsv41_radix_topk_i32`.
- **RDNA4 Local-Only Barriers, WY-WMMA GDN Prefill, FP16 Sparse QSA WMMA & Dual-Output Decode GEMMs**: Workgroup-local `barrier_lds()` (`378 → 3` HSACO `global_inv` flushes), chunked 16-token FP16 WY-WMMA `gdn_prefill_wy_wmma_gfx12` (`14,848 B` LDS, `0` spill, `rel_l2 = 2.81e-4`), FP16 WMMA `attn_gqa_sparse_wmma_split_fp8_gfx12` (`14,976 B` LDS, `0` spill, `rel_l2 = 1.94e-4` for `nt_q >= 32`), fused `gemm_quant_dual` (`qkv+gate` & `q+kv`, `nt <= 8`), `attn_gqa_flash_decode_split_fp8_gfx12` (`DKQ = 256`, GQA-8/12), and `qkv_prep_rope_kv_fp8_strided`.

### 3.2 Zero-Stall Zen 4 AVX-512 (`crates/airig-cpu/src/kernels.rs`, `ple.rs`)
- **Pure-SIMD/BMI2 `IQ*` & 1-Cycle `vpshufb` 4-Bit Unpackers**: Eliminated stack-array reloads (`_mm256_loadu_si256` after scalar stores) across `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_S`, and `IQ3_XXS` via `pack_u64x8_from_lut`, `pack_u32x16_from_lut`, branchless BMI2/SWAR `KSIGNS_IQ2XS`, and `hsum_ps_512_pair_exact`, plus 4-lane-replicated `_mm512_shuffle_epi8` (`vpshufb`) + lane-balanced `-16 * a.sum` for `MXFP4`, `IQ4_NL`, and `IQ4_XS` (`[5120×2304]` 8-core `MXFP4`: **`82.34 GB/s`** @ `P=1`, **`121.9 µs/tok`** @ `P=5`) and `AtomicU8`-cached `has_avx512_vnni_bmi2()`.
- **Weight-Stationary Multi-Token VNNI (`vec_dot2_multi_q8_fast::<1..=5>`)**: Reads each expert weight once across all `1 + spec_k` verify tokens (`IQ2_XXS 2560×1536` 8-core: `131.1 µs/tok` @ `P=1` → **`62.4 µs/tok`** @ `P=4` → **`52.0 µs/tok`** @ `P=5`).
- **0-ULP Async `O_DIRECT` Phase 1a + Phase 2a / Phase 1b + Phase 2b Overlap**: `moe_ffn_cpu_missed_aos_clamped_async_cold` uses 64-tile dynamic work-stealing across Zen 4 cores and evaluates both `Gate + Up` (`Phase 1a`) and contiguous-prefix `quantize_q8 + Down` (`Phase 2a`, `0`-ULP bit-identical) for warm DDR5 experts inside the asynchronous NVMe `O_DIRECT` read shadow (`fetching_mask`).

---

## 4. Speculative Decoding, Grammar & CoW Scheduling

- **Speculative Decoding (`MtpDraftEngine`, `DSpark`, `OASD-5`, `NgramCopyDrafter`, `OnlineTrustTracker`, Lazy Grammar Redraw & Exact Traversal Verification)**: Exact greedy parity against `spec_k = 0`, device-chained greedy MTP drafting up to `spec_k = 7` (cumulative-confidence gating on bonus steps `4..7`), zero-SDMA `head_argmax_512` `out_id_prob_pairs` Top-1 softmax confidence (`OASD-5` pruning `< 22%` doomed tail drafts before cold NVMe I/O while emitting `DSpark`'s free 5th block-diffusion slot `d_5` when confidence `>= 48%`), **Exact Coupled Block / Traversal Verification (`crates/airig-models/src/spec_verify.rs`, `arXiv 2505.12398`)** using `head_topk_512` coupled draft distributions `Q_i` at `temperature > 0`, full-history O(1) **`NgramCopyDrafter`** (`TopKDist::point_mass` at `temp > 0` + `propose_after_tail`), **`OnlineTrustTracker`** acceptance-decile EMA + measured-solo pace governor, **Lazy Grammar Redraw** (screening constrained steps via `ScreenedLmHead` and redrawing single-row `FullLogits` only on DFA violation), and batched `draft_step0_batch` for multi-agent swarms.
- **Dynamic KV→Bank B VRAM Lending (`DeepSeekV41Engine`)**: On `256K` All-VRAM KV (`!comp_kv_uva`, `max_ctx >= 32K`), borrows the unused `> max_ctx / 4` (`> 64K`) tail of `comp_kv_fp8` + `idx_k_fp8` (`270.1 MiB` / **`+29` extra Bank B VRAM experts** at `recr_slots = 1`, `1,761 → 1,790` GPU experts, zero extra `hipMalloc`/`hipFree`) and reclaims instantaneously (`< 0.2 ms`) before any session writes past the watermark (re-arming automatically when sessions drop back `<= 64K`).
- **Byte-Level JSON Schema DFA (`crates/airig-grammar/src/dfa.rs`)**: `SchemaDfa` / `CompiledGrammar` masks invalid logits in **`22.6 µs`** (cached `compact_v1` 283-state DFA).
- **CoW Session Pools (`crates/airig-scheduler/src/{radix_kv,mla_kv}.rs`)**: Refcounted FP8 KV pages + async D2D recurrent state clone (`258.5 µs` `Qwen4-35B-A3B`, `296 µs` `DeepSeek-V4.1`, `412–426 µs` `Qwen3.8`), plus atomic NVMe `.airs` v1/v2 session swap (`${AIRIG_CACHE_DIR:-~/.cache/ai-rig}/sessions/`).

---

## 5. Local Router & Pi Coding Agent Integration

- **Dedicated Engine Thread, Embedded Chat PWA, Native SSL, Passkey Auth, Agent Skills & Extensible Tools (`crates/airig-router/src/{server,tls,auth,tools,browser,skills,media_router,conversations,web_ui}.rs`)**: `EngineBackend` lives exclusively on `"airig-engine-worker"` (`5 ms` arrival coalescing, `MAX_ACTIVE_SLOTS = 4`, model hot-swap via `EngineCmd::SwapModel`, per-image `EngineCmd::EncodeVisionImage` interleaving between decode steps, `POST/GET/DELETE /v1/files` + `/v1/files/{id}/content`, atomic local `/v1/conversations` history store, embedded zero-dependency installable Chat PWA at `/` & `/chat`, optional native `rustls` HTTPS listener (`tls_listen`) with persistent local Root CA (`/v1/tls/ca.crt`) or `tailscale cert` / `tailscale serve`, Passkey-only WebAuthn (`ES256`/`RS256`/`Ed25519`) authentication with direct-loopback exemption and proxy-header anti-spoofing, built-in `web_search` / SSRF-guarded `web_fetch` / stealth non-headless Chromium-under-Xvfb/CDP `web_browse` (persistent profile, native UA, locale matching) + built-in `skill` Agent Skills loader (`SKILL.md` + bundled references/scripts, discovered from `AIRIG_SKILLS_DIR`, `~/.agents/skills`, `~/.config/opencode/skills`, `~/.claude/skills`, `~/.pi/agent/skills`, and repo-local `.agents/skills`, `.opencode/skills`, `.pi/skills`, with `<available_skills>` catalog injection into OpenAI/Anthropic system prompts) + declarative `~/.config/ai-rig/tools.d/*.json` HTTP webhook & local CLI custom tools (`/v1/tools*`), `64 KiB` chunked/streaming reader up to `AIRIG_MAX_BODY_MB` with fast TLS-prefix rejection and `15s` header read timeout, bounded 2-permit off-`PinnedPool` Pure-Rust media/PDF/Office ingestion with SSRF guards, TCP/TLS disconnect cancellation, and non-blocking `/v1/status`, `/health`, and `/metrics`).
- **Native Chat & Tool Parsers**:
  - `dsv41_chat.rs`: Exact DeepSeek-V4.1 `｜DSML｜` template, `<tool_result>` reordering, incremental `Dsv41StreamParser` (with quoted `` `</think>` `` protection), and effort-aware `<think>` token ceilings (`minimal: 128`, `low: 384`, `medium: 640`, `high: 2560`, `xhigh: 3072`, `max: 4096`, `+64`-tok soft sentence/paragraph landing, `\n</think>` mid-line close), backed by a `256`-token special-token-exempt `PenaltyTracker` (`cnt <= 6`), bounded `repeat_streak` escalation, a 28-token/12-distinct/4x `detect_thinking_loop` shingle guard, and tool-marker-exempt 32-token post-think shingle loop detection.
  - `qwen_chat.rs` & `glm_chat.rs`: Streaming `<think>` + `<tool_call>` parsing and `tools.*` codemode name normalization.
- **Pi Extension (`pi-extension/`)**: Prefix-safe `context_trash` policy (disabled inside disposable subagents and below `75%` of context window on local AI-Rig, `160K` auto-compact on `256K` with automatic `onComplete` `airig-compact-resume` continuation), tightened subagent offload/burst caps (`5 KB`/`8 KB`, `10/14/28` turns), autonomy-first loop-guard v2 (rolling 24-probe executed-call window, 4-step consecutive-block soft-recovery ladder before `terminate: true`, stagnant-output novel recovery, `/tmp` heredoc shape collapsing, URL query/frame-ID output normalization, `120`-turn default parent burst cap with clean `boostLevel = 0` summary halt, bounded boost penalties `freq <= 0.08`, one-shot 24-probe action notice, no recurring swarm nudges or `AIRIG_EXECUTION_DISCIPLINE`), static Turn-0 tool pruning (`codegraph_*` when unindexed, AI-Rig intel tools outside `ai-rig`) & skill/ASD-STE100 `promptGuidelines`, and telemetry-clamped subagent helpers (`subagent`, `delegate_recon`, `delegate_research`, `run_isolated`).
