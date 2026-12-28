# Operations, Host Tuning & Local Configuration (`docs/OPERATIONS_AND_TUNING.md`)

This guide covers Linux host tuning (Zen 4 + RDNA4), `AREX` expert ranking, `config/nodes.toml` model profiles, persistent NVMe caches, and profiling.

---

## 1. Host OS & RDNA4 Hardware Tuning (`sys/`)

On Ubuntu 24.04 with AMD Ryzen 7 7700 + Radeon AI PRO R9700 (`gfx1201`), default desktop power/VM settings cause `710–3,437 ms` GPU stalls (runtime D3 suspend, `powersave` governor wakeup jitter, `vm.swappiness=60` swapping pinned memory, and GPU IRQs preempting AVX-512 worker cores).

### Audit & Install
```bash
./sys/rig-tune.sh --check     # Read-only audit across all 11 domains
./sys/rig-tune.sh --dry-run   # Print changes without modifying system
sudo ./sys/install-root.sh    # Install 54 GiB TTM, PCIe ASPM, NVMe APST cap, sysctl, limits & ai-rig-tune.service
```

Key tuned domains:
1. **TTM `pages_limit`**: `14,155,776` pages (`54 GiB`) via GRUB `ttm.pages_limit` / `ttm.page_pool_size`.
2. **CPU `amd-pstate-epp` & Boost**: `performance` governor/EPP, `boost = 1`.
3. **Discrete AMD GPU Dynamic Boost (`AIRIG_GPU_DPM_MODE`)**: `power/control = on` (blocks D3 runtime suspend) and `power_dpm_force_performance_level = auto` (default — unlocks RDNA4 `gfx1201`'s full dynamic `3,100–3,272 MHz` SMU boost up to the `300 W` PPT cap and `~10 W` idle; `high` and `profile_peak` clamp `MAX_CLK` to the `2,350 MHz` P-state ceiling and `profile_peak` draws `138 W` at idle, so keep them only as explicit profiling overrides via `AIRIG_GPU_DPM_MODE=high|profile_peak|manual`). `./sys/rig-tune.sh --check` audits live `pp_dpm_sclk` and `pp_dpm_mclk` levels.
4. **GPU IRQ Isolation**: Pins `amdgpu` PCI interrupts to `CPU 8` (SMT sibling of Core 0) so physical cores `1..=7` stay dedicated to AVX-512 MoE workers.
5. **THP & VM Sysctls** (`sys/99-ai-rig.sysctl.conf`): `vm.nr_hugepages=0`, `transparent_hugepage=madvise` (`defrag=defer`), `vm.swappiness=1`, `vm.compaction_proactiveness=0`, `vm.vfs_cache_pressure=50`, `vm.min_free_kbytes=65536`.
6. **RLIMITs** (`sys/99-ai-rig.limits.conf`): `memlock unlimited`, `rtprio 90`, `nice -20` for `@render` / `@video`.
7. **NVMe Scheduler, Low-Latency Queue & PCIe ASPM**: `none` on `/sys/block/nvme*/queue/scheduler`, `0` on `/sys/block/nvme*/queue/iostats` (eliminating per-I/O block accounting overhead on `6+2` worker `io_uring` `O_DIRECT` reads), `on` on `/sys/class/nvme/nvme*/device/power/control`, `nvme_core.default_ps_max_latency_us=2000` (blocking deep >2 ms APST PS4 sleep transitions), and `performance` on `/sys/module/pcie_aspm/parameters/policy` (`pcie_aspm.policy=performance` in GRUB).

---

## 2. Calibrating & Packing `AREX` Hot-Expert Rank Tables

AI-Rig packs the highest-value `(layer, expert)` slices across every MoE layer into R9700 VRAM using binary `AREX` rank tables in `config/`:
- `config/expert_rank_deepseek41.bin` & `config/expert_rank_deepseek41_coding.bin` (`40` layers × `384` experts)
- `config/expert_rank_qwen4_35b.bin` (`40` layers, all experts fit in VRAM)
- `config/expert_rank_qwen4exp.bin` (`48` layers × `512` experts)
- `config/expert_rank_glm5next.bin` (`42` layers × `288` experts)

Experts are scored by activation density per byte:
$$\text{score}(l, e) = \frac{\text{activations}(l, e) + 0.25 \cdot \sum \text{router\_weight}(l, e)}{\text{expert\_bytes}(l)}$$

Recalibrate on a model via `airig serve --calibrate-experts <OUT>`, blend/permute DeepSeek-V4.1 shards with `airig dsv41-quant` (`--blend-arex`, `--sort-experts-by-arex`, `--rig-tiered`, `--arex-lossless-q8`, `--path1-hybrid`, `--path1-fast`) and `scripts/fetch_and_pack_dsv41_path1.sh`, or merge 40-layer hardware-aware Phase B `.safetensors` deltas into a self-contained `H-AREX` pack via `airig dsv41-quant --apply-phase-b-deltas <deltas_dir> --base-arex config/expert_rank_deepseek41_coding.bin --emit-self-contained-harex 64`. When the input pack is already `deepseek41.arex_sorted = true`, `airig dsv41-quant` hardlinks unchanged `MXFP4` expert shards in O(1) (`0` extra disk bytes) and re-encodes only modified dense shards (`14.0 s` for `AREX-MXFP4_Q8_DENSE`).

---

## 3. Model Registry (`config/nodes.toml`)

`config/nodes.toml` configures the local `:8091` server and registered models (production `gigachad` `default_model = "deepseek-v4.1-flash-1214-harex-h100-v1"`):

| Model ID | Aliases | `kv_pages` | `recr_slots` | `spec_k` | Context |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `deepseek-v4.1-flash-1214-harex-h100-v1` | `deepseek-v4.1-harex-v1`, `dsv41-harex-v1` | `16384` | `2` (`1` for All-VRAM KV) | `4` (`min_p=0.0` `OASD-5`) | `2 × 256K` Concurrent Pinned-UVA (`1,790` GPU experts, `526 MiB` free, `773–836 µs` CoW fork, fused `mt12 + mb10` `spec_k=4` **`34.61–40.52 agg wall` / `46.23–55.38 agg decode tok/s`** at **`143.8–150.1 ms/step`**, **`3.30–3.40 TFLOP/s`**; opt-in `AIRIG_DSV41_PINGPONG=1` `34.10–35.04 agg wall` / `43.52–44.73 agg decode tok/s` at `53.4%` decode concurrency; solo `39.1–45.4 tok/s` warm `PSR=balanced`, `9,086–9,482 tok/s` warm `5.8K` / `2,428–2,553 tok/s` cold `5.6K` prefill, `2.537` PPL) |
| `deepseek-v4.1-flash-1214-harex-q8` | `deepseek-v4.1-harex`, `dsv41-harex` | `16384` | `1` | `4` (`min_p=0.0` `OASD-5`) | `256K` All-VRAM `100% Q8_0` Dense + `H-AREX` Dual-Bank (`22.98–28.98 tok/s`, `3.51–3.84` PPL) |
| `deepseek-v4.1-flash-1214-arex-iq2` | `deepseek-v4.1-flash`, `dsv41` | `16384` | `1` | `4` (`min_p=0.30`) | `256K` All-VRAM (`27.90–30.32 tok/s`; `--kv-pages 65536` for `1M` Pinned-UVA) |
| `qwen4-35b-a3b-abliterated-q5_k_xl` | `qwen4-35b-a3b`, `qwen4` | `14336` | `8` | `4` | `229K` (`100%` VRAM, `10,240/10,240` experts) |
| `qwen3.8-flash-next-abliterated-iq3_s` | `qwen3.8-flash-next`, `qwen3.8` | `8192` | `5` | `4` | `131K` |
| `huihui-glm-5.3-flash-abliterated-iq2` | `glm-5.3-flash`, `glm5` | `8192` | `5` | `4` | `131K` |

Optional secondary/remote `[[nodes]]` entries in `config/nodes.toml` are disabled by default (`enabled = false`). Add optional `mmproj_path = "/path/to/mmproj-BF16.gguf"` to any `[[models]]` block (or let `discover_mmproj_for_shards` auto-detect a matching `mmproj*.gguf` in the shard directory).

---

## 4. Persistent NVMe Caches & Disk Layout

| Cache Path | Contents | Lifecycle |
| :--- | :--- | :--- |
| `~/.cache/ai-rig/dsv41_cold_v1_*_s0.bin` + `.idx` & `/var/tmp/ai-rig-1000/..._s1.bin` (`86.5 GiB` on `IQ2_TIERED`; `217.6 GiB` on `MXFP4_Q8_DENSE`) | 4K-aligned `5:1` dual-NVMe cold-expert sidecar (`rank >= hot_skip_ranks`) | Auto-built once from read-only GGUF shards; zero-bounce Linux 7.0 `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, `IOSQE_FIXED_FILE`, `IORING_OP_READ_FIXED` GTT iovecs) 1 MiB SQE `O_DIRECT` reads |
| `~/.cache/ai-rig/dsv41_radix_kv_v1/*.{rkv,swa}` | Persistent `128`-token content-addressed DeepSeek-V4.1 Radix KV blocks (incorporates overlapping `MediaSpanMeta` hashes) | Survives server restarts (`1.55 s` `16.5K` TTFT); override via `AIRIG_RADIX_KV_DIR` |
| `~/.cache/ai-rig/sessions/g_<geom>/*.airs` | Atomic `AIRS` v1/v2 session & `__syscache__` snapshots (with optional `AIRSMM01` multimodal trailer) | Bounded by `AIRIG_DISK_CACHE_MB` (default `16384` MiB; `0` disables); `release --all` retains `__syscache__` |
| `~/.cache/ai-rig/files/file_<sha256>.{bin,json}` | Content-addressed local `/v1/files` attachment uploads (images, PDFs, Office documents) | Bounded by `AIRIG_FILE_STORE_MB` (default `2048` MiB); override via `AIRIG_FILE_STORE_DIR` |

---

## 5. Monitoring, Clean Shutdown & Profiling

```bash
# GPU VRAM / utilization (always use amd-smi, never rocm-smi)
amd-smi metric -g 0 -m

# Non-blocking server health & Prometheus metrics
./target/release/airig status
curl -fsS http://127.0.0.1:8091/metrics

# Systemd service management
systemctl --user status ai-rig-serve.service
journalctl --user -u ai-rig-serve.service -n 50 --no-pager

# Standalone shutdown & VRAM verify
systemctl --user stop ai-rig-serve.service   # (or pkill -KILL -x airig when running standalone)
sleep 1 && amd-smi metric -g 0 -m            # Confirm USED_VRAM < 200 MB
```

### Profile-Guided Optimization (PGO) Build (`scripts/build_pgo.sh`)
```bash
./scripts/build_pgo.sh              # 4-stage znver4 + Fat LTO + live :18091 LLVM PGO build (+3.6–5.9% throughput)
./scripts/build_pgo.sh --offline    # CPU/tokenizer/GGUF/HSACO offline PGO build (no GPU required)
```
When stopping `ai-rig-serve.service` before starting a new instance on a 64 GiB RAM host, wait 2–3 s for `amd-smi metric -g 0 -m` `USED_VRAM < 250 MB` (`amdkfd` async GTT teardown) and evict stale `target/` build file-cache pages so `VmSwap` stays `0 KiB`.

### Profiling HIP Kernels with `rocprofv3`
```bash
rocprofv3 --hip-trace --kernel-trace --output-directory /tmp/prof_run -- \
  ./target/release/deps/model_smoke-* --nocapture
```
Remove `/tmp/prof_run` and `.rocprofv3/` artifacts after profiling.

### Common Issues
- **`libamdhip64.so` not found**: Export `LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}"`.
- **Restarting `ai-rig-serve.service` takes ~16–25 s before `:8091` binds**: The engine loads the default model into VRAM/DDR5 before opening TCP. Wait for `GET /health` to return `200 OK` rather than using a fixed `sleep 8`.
- **Pi subagents re-prefilling slowly**: Run `/reload` in Pi so the updated prefix-safe `context_trash` policy and `160K` auto-compaction threshold take effect.
- **Dynamic KV→Bank B VRAM Lending (`AIRIG_DISABLE_KV_LENDING`)**: Enabled by default on `DeepSeek-V4.1` `256K` All-VRAM sessions (`!comp_kv_uva && max_ctx >= 32K`). Borrows the unused `> max_ctx / 4` (`> 64K`) tail of `comp_kv_fp8` + `idx_k_fp8` (`+29` extra GPU experts / `270.1 MiB` at `recr_slots = 1`, scaling per `recr_slot`) with zero dynamic `hipMalloc` and instant reclaim before any session writes past `64K`. Set `AIRIG_DISABLE_KV_LENDING=1` to disable.
- **Adaptive MTP Speculative Depth (`AIRIG_SPEC_K`, `AIRIG_MTP_ADAPTIVE_STOP`)**: `Qwen4ExpEngine` supports up to `spec_k = 7` (default `4` for offloaded `Qwen3.8`, `6` for all-VRAM `Qwen4-35B-A3B` when unpinned by `nodes.toml`), keeping greedy steps `0..3` at `best_prob >= 0.58` and gating bonus steps `4..7` on cumulative path confidence (`AIRIG_MTP_ADAPTIVE_STOP`, default `0.50`). At `temperature > 0.0`, both Qwen MTP and DeepSeek DSpark automatically use Coupled Top-K Drafting + Exact Block/Traversal Verification (`arXiv 2505.12398`).
- **GTT `PinnedHostBuffer` vs `hipHostRegister` (`userptr`) on ROCm `7.x`**: `Dsv41DecodeTailCache` (`12.79 GiB` / `1,440` slots on `H-AREX` & `AREX-IQ2_TIERED`; `9.81 GiB` / `560` slots on uniform `MXFP4`) uses driver-owned GTT `PinnedHostBuffer` (`hipHostMalloc`) by default (`AIRIG_HOST_REGISTER_GB=0`). Enabling large multi-BO `hipHostRegister` (`userptr`) attaches Linux `amdkfd` MMU-interval notifiers that add `~3.7 ms` of PTE revalidation after large `munmap()` calls right before CoW `fork_session`.
- **Cold `Qwen3.8` / `DeepSeek-V4.1` first request**: Remember `DeepSeek-V4.1` `256K` All-VRAM reserves `max_recr_slots = 1`, so parallel `delegate_recon` batches run sequentially (1 child at a time) and spill/restore the parent session via NVMe.
- **Optional DeepSeek-V4.1 Prefill, Tiered `PSR`, & NVMe Tail Knobs**:
  - `AIRIG_DSV41_PSR=<off|nvme|balanced|fast|turbo|psr|FLOAT>` (default `off` = strictly `0`-ULP exact routing): Enables deterministic 4-tier Prefetch-Steered / Cache-Aware Routing (`moe_topk_sqrtsoftplus_psr_buckets_pack_f32`, `arXiv:2610.34721`) during decode (`is_decode == true`, leaving prompt prefill `0`-ULP exact).
    - `balanced` (`lambda_host=0.30, lambda_vram=0.40, draft_slope=0.22, cold_min_p=0.38, protect_top_j=1, protect_rows=2, use_probe=false`): Cuts cold NVMe bytes by `-77.8%` (`40.7 → 9.05 GB`), flips the critical lane from `nvme_io` to `gpu_compute`, and delivers **`28.33–33.81` cold / `44.30–45.41 tok/s` warm (`2.47×`)** on `:8091` `airig-ctl bench` (Split-K MLA + fused derope, `Q8_0` `batched_head_gemm`, fused `rmsnorm+rope+store_kv`, unified single-launch multi-bank resident MoE [`Bank B + Bank A MXFP4 + Lent`, `-240` launches/step] + 6-token single-pass `MC_CHUNK=6` + `IQ2_XXS`/`IQ2_S` L0 LDS bypass, concurrent SMT Core 8 `AsyncStageRunner` [`AIRIG_STAGE_THREADS=1`] + overlap-aware `makespan` + 8-core `quantize_hq_range >= 4` + pipelined 2-stage GPU `gate+up`/`down` launch + `POSIX_FADV_WILLNEED` Engram readahead + async `h2d_stream` `ClassLRU` promotion: **`90.21 ms/step`** avg / **`85.14 ms/step`** boosted @ `3,100+ MHz`, **`252.2 GB/s`** GDDR6 `39.4%` SOL / `3.02–3.16 TFLOP/s`, **`cpu_avx512` `27.5 GB/s` (`57.3%` SOL)**, **`39.0–42.1%` decode multi-engine concurrency**, **`2,325–2,553 tok/s`** `5.6K` Phase 1b), **`25.87` cold / `29.86 tok/s` warm (`2.07×`)** on `<think>` Rust codegen, and **`27.00 tok/s` (`1.92×`)** 18-task average at **`12/18` (`67%`) full 6-pillar parity**. Note: keep `dual_5_1` (`6+2` workers) on TLC `nvme0` + QLC `nvme1` (rebalancing `1:1` exhausts QLC SLC cache and triggers heavy background SLC-folding/GC; Kingston `nvme0` `temp3_input = 82°C` is a static Phison E18 firmware sensor quirk while true `Composite` runs `38–56°C`).
    - `turbo` (`lambda_host=0.55, lambda_vram=0.72, draft_slope=0.28, cold_min_p=0.60, protect_top_j=0`): Delivers **`41.49` cold / `47.05 tok/s` warm (`2.60×`)** on `:8091` `bench`, **`31.43` cold / `33.56 tok/s` warm (`2.51×`)** on `<think>` Rust codegen, and **`32.73 tok/s` (`2.32×`)** 18-task average at **`11/18` (`61%`)**.
    - Fine-grained overrides: `AIRIG_PSR_HOST_LAMBDA`, `AIRIG_PSR_VRAM_LAMBDA`, `AIRIG_PSR_DRAFT_SLOPE`, `AIRIG_PSR_COLD_MIN_P`, `AIRIG_PSR_NVME_BUDGET`, `AIRIG_PSR_PCI_BUDGET`, `AIRIG_PSR_PROTECT_TOP_J`, `AIRIG_PSR_PROTECT_ROWS`, `AIRIG_PSR_PREFETCH`.
    - **Day-1 Model Bring-Up Note**: Offline cloud router-locality bias retraining is no longer required for `30+ tok/s` — local `AREX` sorting + intra-layer mixed-precision tiering (`45.3%` VRAM+DDR5+GTT residency) + `DSpark-36E` slicing + `AIRIG_DSV41_PSR=balanced` deliver the speedup directly, while Phase B shared-expert/LoRA healing (`3.51 → 2.537` PPL) remains an optional quality upgrade.
  - `AIRIG_DISABLE_PROMPT_SKIP=1`: Disables the default `0`-ULP Layer-20 backward light-cone Mega-Slab prompt skip (useful only for benchmarking full-slab MoE stress).
  - `AIRIG_DSV41_HIGH_THINK_CAP=<N>` (default `2560`; `0` = uncapped): Overrides the DeepSeek-V4.1 `high` reasoning-effort `<think>` token ceiling (`minimal: 128`, `low: 384`, `medium: 640`, `xhigh: 3072`, `max: 4096`).
  - `AIRIG_NVME_TAIL_SKIP_W=<0.0..0.25>` (default `0.0` = strictly `0`-ULP lossless): Optional fast-gear threshold that skips cold NVMe-only tail misses whose router weight is `< skip_w * max_w` while leaving VRAM, GTT, and DDR5 experts 100% intact.
- **RDNA4 Kernel, Speculative Drafter & Mailbox Overrides**:
  - `AIRIG_DSV41_EVENT_SYNC=1`: Fall back from the default zero-ioctl coherent PCIe router mailbox (`PinnedHostBuffer::alloc_coherent` + 8-wave `__threadfence_system()` + `host_seq_out` acquire spin) to `hipEventSynchronize`.
  - `AIRIG_DSV41_PINGPONG=<0|1>` (default `0`) & `AIRIG_DSV41_PINGPONG_PCI=<0|1>` (default `0`): Defaults to **fused `batch = 2` at full `spec_k = 4` + `OASD-5`** (`<= 12` tokens, overridable via `AIRIG_BATCH2_SPEC_K`) backed by zero-spill `mt12` (`Q8_0`/`F32` 4-token-prefetched + `gemm_splitk_f32_mt12`) + `mb10` (`MC_CHUNK = 10/8`) multi-bank MoE (`143.8 ms/step`, **`35.38 agg wall` / `46.01 agg decode tok/s`**, **`3.30 TFLOP/s`**). Set `AIRIG_DSV41_PINGPONG=1` to opt into staggered `A/B` half-layer ping-pong (`forward_trunk_pingpong_2`, `52.2–53.4%` decode concurrency, `96–100%` NVMe overlap, `172.4 ms/step`). Keep `AIRIG_DSV41_PINGPONG_PCI=0` on 2-channel DDR5 hosts to prevent concurrent PCIe NT staging from saturating the `48 GB/s` DDR5 bus against the background AVX-512 worker.
  - `AIRIG_DISABLE_COPY_DRAFT=1` / `AIRIG_DSPARK_TRUST_BAR=<0.0..0.95>` (default `0.12`) / `AIRIG_DISABLE_LAZY_GRAMMAR=1`: Disable full-history `NgramCopyDrafter`, tune `OnlineTrustTracker` survival threshold (`0.0` disables), or disable Lazy Grammar Redraw (`ScreenedLmHead` fast path on grammar-constrained requests).
  - `AIRIG_DISABLE_GDN_WY=1` / `AIRIG_DISABLE_SPARSE_WMMA=1` / `AIRIG_DISABLE_MLA_WMMA=1` / `AIRIG_ENABLE_WMMA_128=1`: Toggle chunked 16-token FP16 WY-WMMA GDN prefill, FP16 WMMA sparse QSA prefill (`nt_q >= 32`), native 16-head FP16-WMMA DeepSeek MLA (`dsv41_mla_attn_512_fp8_wmma_gfx12`), or opt-in `128×128×32` dense WMMA GEMM.
