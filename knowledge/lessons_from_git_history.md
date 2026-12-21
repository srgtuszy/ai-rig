# Engineering Lessons & Anti-Regression Catalog from AI-Rig Git History

Distilled from AI-Rig's empirical development (`7ae93eb..9c51872`) on `gigachad` (`R9700 gfx1201` + `Ryzen 7 7700` + `64 GiB DDR5` + dual NVMe). **Consult this before proposing any edit so dead ends are never repeated.**

---

## 1. Proven High-Impact Wins (What Worked & Why)

1. **`H-AREX` Intra-Layer Dual-Precision MoE + `Q8_0` Dense Trunk (`54d23eb`, `49ee582`)**:
   - *Insight*: Dense attention/mHC/router weights (`7,569 MiB` in `Q8_0 + F32`) and the top ~2.5% super-hot routed experts (`380` Bank A native `MXFP4`) dominate held-out PPL (`4.757 → 3.512–3.838`), while mounting the byte-verified `40/40` AREX fast companion tier in dynamic `ClassLRU` Bank B + DDR5 + GTT preserves **`22.98–28.98 tok/s`** with `0` extra NVMe bytes.
   - *Single-Pass Reduction*: Merging Bank A and Bank B slot mappings into `combined_e2s` avoided a second reduction pass over `moe_out_tmp`.
2. **`OASD-5` Zero-SDMA Speculative Confidence Pruning & Free `d_5` (`54d23eb`)**:
   - *Insight*: In offloaded 748B MoE, a doomed tail draft token doesn't just cost GPU FLOPs — it triggers random cold NVMe + DDR5 expert misses! Writing `(top1_id, prob)` from `head_argmax_512` straight to GTT (`h_draft_id_prob`) and pruning `< 0.22` tails while unlocking `DSpark`'s already-computed 5th block-diffusion token `d_5` at `>= 0.48` raised net decode `tok/s` with zero extra draft latency.
3. **Zero-SDMA VGPR → VRAM + GTT Dual-Write (`54d23eb`)**:
   - *Insight*: `dsv41_hc_apply_pre_dual` writes `cur_norm` directly to VRAM and pinned GTT in one kernel, eliminating `40` `hipMemcpyAsync(DtoH)` SDMA calls per decode step.
4. **Fused 1-Block 8-Warp Top-K + Buckets + Meta Pack (`54d23eb`)**:
   - *Insight*: `moe_topk_sqrtsoftplus_buckets_pack_f32` (`6,212 B` LDS) collapsed three separate kernel launches (`moe_topk_sqrtsoftplus_bias` + `moe_build_buckets` + `moe_pack_meta_d2h`) into 1 launch × 40 layers = **80 fewer kernel launches per decode step**.
5. **Regime B Dual-Engine cIOD PCIe Split-Join + `ClassLRU` (`CRF` Half-Life 128) (`49ee582`)**:
   - *Insight*: Splitting ready missed experts simultaneously across PCIe x16 (`~26.5 GB/s` SDMA + VRAM D2D promotion) and single-CCD Zen 4 GMI3 (`~37–48 GB/s` AVX-512) aggregates both buses (`~64 GB/s` combined effective bandwidth!).
6. **`ScreenedLmHead` 2-Bit Lloyd-Max `iu8` WMMA + Top-512 Exact Rescore (`aa46a50`)**:
   - *Insight*: Full-vocab (`129K–152K` rows × `5120`) exact LM head GEMM across `5–6` verify tokens was a major VRAM + compute tax. 2-bit `iu8` WMMA screening + exact Top-512 rescoring slashed head latency while preserving greedy parity.
7. **Zero-Stall Zen 4 `vpshufb` 4-Bit & Pure-SIMD `IQ*` Multi-Token VNNI (`aa46a50`, `49ee582`)**:
   - *Insight*: Eliminating stack-array reloads (STLF stalls) and using 1-cycle 4-lane `_mm512_shuffle_epi8` + weight-stationary `P=1..=5` cut `IQ2_XXS` from `131.1 → 52.0 µs/tok` and pushed `MXFP4` to `82.34 GB/s` (`121.9 µs/tok` @ `P=5`).
8. **`32K` Single-Sweep BF16 Mega-Slab Prefill + `128`-Tok Persistent NVMe Radix KV (`aa46a50`)**:
   - *Insight*: Layer-major `32K` prefill sweeps the cold sidecar once instead of 32 times (`25 → 332 tok/s`), and content-addressed `.rkv`/`.swa` disk blocks give `1.55 s` (`10,642 eff tok/s`) cross-restart TTFT on `16.5K` prompts.
9. **Trajectory-Driven `0`-ULP `Phase 2a` NVMe Overlap + Linux `7.0` `IORING_OP_READ_FIXED` GTT Pinning + Min-Max Makespan Split-Join (`exp-012-20261220`)**:
   - *Insight*: Evaluating the contiguous ready prefix `[0..prefix_ready_len)` `Down` projection (`Phase 2a`) *before* `dio.wait_batch()` preserves `0`-ULP `f32` accumulation order while hiding `~70%` of warm DDR5 `Down` work inside async NVMe `O_DIRECT`. Combining worker-bound `SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN` + `7` `IOSQE_FIXED_FILE` fds + `27` `512 MiB` `IORING_OP_READ_FIXED` ROCm GTT buffers (`13.08 GiB` verified in `/proc/<pid>/fdinfo`) with Min-Max Makespan GTT-to-PCIe priority cut `gtt_tail_cpu_hits` by `-71%..-86%`, slashed `cpu_avx512` exposed time by `-878..-1,315 ms`, and lifted live `:8091` `AREX-HAREX_H100_V1` decode by **`+8.5%..+9.4%`** (`16.64 → 18.05–18.15 tok/s` `bench`; `13.29–13.46 → 14.54–14.67 tok/s` `<think>` Rust).
10. **Opt-In Deterministic 4-Tier Prefetch-Steered Routing (`PSR`, `arXiv:2610.34721`, `AIRIG_DSV41_PSR`)**:
   - *Insight*: DeepSeek-V4.1's `exp_probs_b` auxiliary-loss-free load-balancing bias pushes low-weight (`rel_w ~ 0.04–0.07`) cold NVMe tail experts into slots `k = 5..7` across `DSpark`'s 5-token verification block, causing `~73` synchronous `O_DIRECT` NVMe reads (`75 ms/step`, `40.7 GB` per 256-tok run) even though `174 / 384` VRAM+DDR5+GTT experts per layer already hold `> 91%` of natural routing mass. Applying scale-invariant $\Delta_t = p_{\max} - \bar{p}$ tiered bonuses + a `p < cold_min_p * p_max` cold-tail gate *inside* the fused GPU router (`moe_topk_sqrtsoftplus_psr_buckets_pack_f32`, `12,868 B` LDS, `0` spills) *before* top-8 selection fills all 8 slots with resident experts and renormalizes unmodified `sqrt(softplus(logit))` weights cleanly to `routed_scale`. Zero-probe post-attention `balanced` (`J=1, rows=2, use_probe=false`) beat `use_probe=true` (`37.71` vs `32.83 tok/s` `bench`, `29.86` vs `23.41 tok/s` `<think>`), cut cold NVMe traffic by **`-77.8%` (`40.7 → 9.05 GB`)**, flipped the critical lane from `nvme_io` to `gpu_compute`, and achieved **`12/18` (`67%`) full 6-pillar parity** at **`27.00 tok/s` (`1.92×`)** 18-task avg (`30.56–37.71 tok/s` `bench`), while `turbo` (`J=0`) reached **`41.49–47.05 tok/s` (`2.60×`)** `bench`, **`31.43–33.56 tok/s`** `<think>` Rust, and **`32.73 tok/s` (`2.32×`)** 18-task avg at **`11/18`**.

---

## 2. Known Regressions & Traps (NEVER Repeat These!)

| Trap / Failed Idea | Observed Failure / Regression | Root Silicon / OS Cause |
| :--- | :--- | :--- |
| **Strided `float4` global loads in `hc_post_combine_rmsnorm_f32`** | **`+11.6 ms` decode regression** | When Wave32 lanes stride across rows/columns, `float4` generates uncoalesced 16-byte sector requests instead of coalesced contiguous scalar `reg_v[12]` loads. |
| **Multi-BO `hipHostRegister` (`userptr`) for `Dsv41DecodeTailCache` (`AIRIG_HOST_REGISTER_GB > 0`)** | **`fork_session` regressed `650 µs → 4,336 µs` (`+3.7 ms`)** | ROCm `amdkfd` attaches Linux MMU-interval notifiers to `userptr` ranges; any `munmap()` triggers full PTE revalidation stalls. Use driver-owned `PinnedHostBuffer` (`hipHostMalloc`) instead! |
| **4-bit `iu8` WMMA on unclamped `IQ4_NL` / `IQ4_XS` `ffn_down`** | **Qwen3.8 `blk.17` `rel_l2` blew past `6.0e-3` gate** | Unclamped SwiGLU activations have large outliers that destroy dynamic `Q8_1` 32-elem block quantization fidelity. Restrict `iu8` `down` WMMA strictly to clamped `QT_MXFP4` (`limit = 10`). |
| **Packed `__builtin_amdgcn_cvt_pk_f32_fp8` on `gfx1201` ROCm 7.2** | **Miscompiled / corrupted FP8 values** | Known ROCm LLVM backend bug `SWDEV-532959`. Always use single-element `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)`. |
| **Static LDS `> 16,384 B` in WMMA MoE kernels** | **Occupancy drop (`4 → 2–3 WG/CU`) & throughput regression** | `gfx1201` has `64 KiB` LDS/CU (`128 KiB/WGP`). Exceeding `16,384 B` drops concurrent workgroups per CU below 4; keep `LutBuf<QT>` aliased inside `sh.s` union. |
| **Scalar store to stack array + `_mm256_loadu_si256` reload in Zen 4 `IQ*` dots** | **Severe CPU throughput stall (~2× slower)** | Mismatched width scalar stores followed by wide vector loads hit Zen 4 non-forwardable Store-to-Load Forwarding (STLF) penalty (~15–20 cycles/block). |
| **`#[inline(always)]` on `#[target_feature]` Rust functions** | **Hard `rustc` compile error** | LLVM/rustc forbids `inline(always)` across target-feature boundaries; always use `#[inline]`. |
| **Omitting `nt > 256` ring guard in `dsv41_store_kv_fp16` or non-deterministic Radix top-k** | **SWA ring wrap corruption on slab chunks `> 256` / fork divergence** | `SWA_RING_CAP = 256` only needs the last 256 tokens; `dsv41_radix_topk_i32` must use deterministic 512-element bitonic sort for CoW/Radix lockstep parity. |
| **Pre-attention speculative router probing (`AIRIG_ROUTER_PREFETCH=1`) enabled unconditionally** | **Net negative on some workloads (kept off by default)** | Extra `gate_inp` GEMM + top-k + D2H sync before attention costs GPU/PCIe overhead whenever post-attention routing shifts (`probe_delta_missed` forces `wait_batch()`). Only worthwhile if probe hit accuracy exceeds overhead. |
| **Mutating Pi conversation mid-history below 75% context or recurring swarm-nudge prompts** | **Destroyed `256K` Radix KV prefix cache hits (`f7a440d`)** | Any mid-prefix token mutation invalidates content-addressed `128`-tok Radix KV blocks, forcing multi-second re-prefills. Keep prefixes append-only! |
| **Tight user-space `hipEventQuery` spin-polling on `d2h_ev` (`exp-011-20261220`)** | **`d2h_sync_stall` regressed `+159.4 ms` (`+57.7 µs/layer`)** | ROCm `ROCclr` `hipEventQuery()` acquires internal stream/event locks and triggers PCIe HDP read-flush barriers on every call. Always use `hipEventSynchronize()`. |
| **Leaving uncached ROCm GTT `hipHostMalloc` tail-cache hits on Zen 4 CPU during cold NVMe waits** | **`gtt_tail_cpu_hits` spiked `+1,360` & slowed `cpu_moe_down`** | `hipHostMalloc` GTT pages are uncached/WC DMA memory on x86 (~2.2× slower CPU reads than cached DDR5) and sit at `ex >= k_warm` after `prefix_ready_len`. Always offload zero-copy GTT hits onto `h2d_stream` whenever `next_l <= cur_l`. |
