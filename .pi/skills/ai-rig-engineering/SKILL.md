---
name: ai-rig-engineering
description: Expert performance, kernel, memory-hierarchy, and trajectory-profiling engineering workflow for AI-Rig (RDNA 4 gfx1201 HIP/WMMA, Zen 4 AVX-512 VNNI, Linux 7.0 io_uring Dual-NVMe, H-AREX Dual-Bank DeepSeek-V4.1, Qwen4Exp, and GLM-5.3). Activate whenever analyzing bottlenecks, inspecting trajectories, writing or reviewing Rust/HIP/SIMD engine code, or tuning prefill/decode throughput on gigachad.
---

# AI-Rig Systems & Silicon Engineering Skill

Use this skill whenever working on AI-Rig performance, trajectories, HIP (`gfx1201`) kernels, Zen 4 AVX-512 SIMD, `io_uring` NVMe streaming, `H-AREX` / `AREX` quantization, or router/scheduler internals.

## 1. Required Context & Official Playbooks (`knowledge/`)

Before proposing or writing any performance change, load the relevant reference from `knowledge/` (or query via `search_rig_knowledge`):

1. **Always start with**: `knowledge/tier0_core.md` (exact `gigachad` hardware rooflines, non-negotiable Goal Contract & Strongest-Quant Preservation floor, and the 6-Step Scientific Optimization Protocol) and `config/autopilot_goals.toml`.
2. **Prior wins & forbidden dead-ends**: `knowledge/experiments.jsonl` and `knowledge/lessons_from_git_history.md` — **never** repeat a documented negative result (e.g., strided `float4` loads, `hipHostRegister` `userptr` tail cache, unclamped `IQ4` `iu8` down WMMA, `__builtin_amdgcn_cvt_pk_f32_fp8`, stack-reload Zen 4 STLF stalls, or `> 16,384 B` static LDS).
3. **Vetted high-ROI leads**: `knowledge/official_reference_audit.md`.
4. **Domain playbooks**:
   - RDNA 4 (`gfx1201`) HIP, Wave32 WMMA v2, LDS swizzling, `VOPD`, `rocprofv3`: `knowledge/rdna4_gfx1201_playbook.md`
   - Zen 4 (`Ryzen 7 7700`) AVX-512 VNNI/VBMI, STLF rules, `PinnedPool`: `knowledge/zen4_avx512_playbook.md`
   - `DeepSeek-V4.1` 5-tier MoE, `H-AREX` Dual-Bank, `OASD-5`, Mega-Slab, Radix KV, Linux 7.0 `io_uring`: `knowledge/dsv41_memory_hierarchy_and_io_playbook.md`
   - Reading 6-lane trajectories & exposed critical-path diagnosis: `knowledge/profiling_and_diagnosis_playbook.md`

## 2. 3-Layer Code-Intelligence & Diagnostic Tools (No CodeGraph)

Do **not** use `codegraph` (CodeGraph ignores `.hip` files and misses Rust→HIP string-launch boundaries). Use AI-Rig's 3-layer stack instead:

1. **Cross-Language Rust ↔ HIP ↔ HSACO Bridge (`code_intel` / `node scripts/airig-tools.mjs code-intel ...`)**:
   - Maps symbols across `.rs`, `.hip`, `.cuh`, and `.ts`, and links every `crates/airig-hip/src/ops.rs` launch wrapper directly to its `extern "C" __global__` definition in `crates/airig-hip/kernels/gfx1201_ops.hip` AND its compiled AMDGPU ELF resource descriptor (`VGPR`, `SGPR`, static `LDS`, `scratch`).
2. **Static GPU-Free HSACO Resource & ISA Inspector (`inspect_hsaco` / `node scripts/airig-tools.mjs inspect-hsaco ...`)**:
   - Unbundles `__CLANG_OFFLOAD_BUNDLE__` (`hipv4-amdgcn-amd-amdhsa--gfx1201`) via `clang-offload-bundler`, parses `NT_AMDGPU_METADATA` via `llvm-readelf --notes`, enforces static `LDS <= 16,384 B` and `scratch == 0`, and optionally disassembles RDNA 4 ISA via `llvm-objdump -d --mcpu=gfx1201`.
3. **Trajectory & Bottleneck Inspector (`inspect_trajectories` / `query_trajectory_detail` or `GET http://127.0.0.1:8091/v1/trajectories`)**:
   - Always verify which lane owns **`exposed_critical_ms`** (`GPU_COMPUTE`, `PCIE_SDMA`, `HOST_CORE0`, `CPU_AVX512`, `NVME_IO`, `GATEWAY_SCHED`) before editing code.

## 3. Non-Negotiable Engineering Rules

- **Goal Contract**: Maximize prefill & decode `tok/s` while **preserving strongest quants** (`100% Q8_0 + F32` dense trunk, `>= 380` Bank A native `MXFP4` experts, `deepseek41_fidelity` Agg PPL `<= baseline + 0.01`, `100%` Rust codegen pass, greedy `spec_k=4 == spec_k=0` parity).
- **Zero Warnings & GPU Safety**: Every `cargo build --release --workspace` and `cargo test --release --workspace --no-run` must finish with **0 warnings**. Never run GPU-allocating tests while `ai-rig-serve.service` holds the 32 GiB R9700 VRAM.
- **Zero-Drift Multimodal & HSACO Bounds**: Keep vision/M-RoPE HIP kernels isolated in `gfx1201_vision.hiph` (`0.0%` baseline HSACO drift on the 227 LLM kernels), keep `mmproj` streamed into dormant scratch (`0 B` permanent VRAM), and never displace warm DDR5 MoE weights.
- **One Causal Hypothesis at a Time**: Back every change with a roofline calculation, keep diffs minimal and isolated, verify empirically, and log the result in `knowledge/experiments.jsonl`.
- **Mandatory Docs, Merge & Push to `main` (`AGENTS.md` §1)**: Whenever an interactive coding agent finishes a verified feature, fix, or config/benchmark change (unless the user asked for a plan/review/audit only), it MUST update `README.md`, `AGENTS.md`, `DESIGN.md`, `FEATURE_CHECKLIST.md`, and affected `docs/*.md`, verify all gates, commit cleanly, merge into `main`, and push `main` to `origin/main` *(the unattended nightly `autopilot/` loop remains sandboxed on `autopilot/staging`)*.
