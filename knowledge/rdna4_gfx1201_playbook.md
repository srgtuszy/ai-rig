# RDNA 4 (`gfx1201`) & ROCm 7.2.4 Kernel Engineering Playbook

Cross-referenced against **AMD "RDNA 4" Instruction Set Architecture Reference Guide (Doc ID 70651)**, **ROCm 7.2 HIP Performance Guidelines**, `amd-smi static -g 0` on `gigachad`, and unbundled `gfx1201_ops.hsaco` AMDGPU ELF metadata.

---

## 1. Exact `gfx1201` (Radeon AI PRO R9700) Microarchitecture

- **Topology**: `64 CUs` organized as **`32 WGPs` (Workgroup Processors)**, 2 CUs / 4 SIMD32 units per WGP. All AI-Rig HIP kernels compile with `.workgroup_processor_mode: 1` and `.wavefront_size: 32`.
- **LDS (Local Data Share)**:
  - Hardware provides **`128 KiB` per WGP (`64 KiB` per CU)** across **32 banks × 4 bytes (32-bit)** per bank.
  - **AI-Rig Static LDS Gate (`<= 16,384 B`)**: Keeping `.group_segment_fixed_size <= 16,384` guarantees at least `4` concurrent workgroups per CU (`8 WG/WGP`), hiding GDDR6/Infinity-Cache memory latency.
  - **Bank-Conflict Swizzling**: Consecutive lanes accessing `float` stride-1 (`addr / 4 % 32`) are conflict-free. For `64×64` matrix output tiles in LDS (`moe_wmma_down_q_impl`), always apply XOR column swizzling `col_swz = col ^ (row & 31)` and share union storage (`sh.s` aliasing `LutBuf<QT>` with staging tiles) so static LDS never exceeds `16,384 B`.
- **Memory Hierarchy**:
  - `32,624 MiB` GDDR6 @ `640 GB/s` (`256-bit`), `64 MiB` Infinity Cache (L3/MALL), `256 KiB` L2/shader-engine slice, `32 KiB` L0 vector cache per CU.
  - PCIe interface is Gen 5 capable (`32 GT/s`) operating at **`16.0 GT/s × 16` (PCIe 4.0 x16)** on `gigachad` (`~26.5 GB/s` practical `hipMemcpyAsync` SDMA throughput).
- **VGPRs, Occupancy & Dual-Issue (`VOPD`)**:
  - Wave32 waves allocate VGPRs in granules; spilling (`vgpr_spill_count > 0` or `.private_segment_fixed_size > 0`) routes through slow scratch memory and is **strictly forbidden (`max_scratch_spill_bytes = 0`)**.
  - RDNA 4 `VOPD` (`v_dual_*`) executes two VALU instructions in 1 cycle in Wave32 mode **only** when source operands `SRC0x` and `SRC0y` reside in different VGPR banks (`VGPR_idx % 4`) or reference the exact same register. Unrolling inner dequant loops (`#pragma unroll`) with independent accumulator pairs helps LLVM schedule `VOPD`.

---

## 2. RDNA 4 (`gfx12`) Wave32 WMMA v2 Rules

RDNA 4 uses updated **WMMA v2** `16×16×16` builtins (RDNA 3 `gfx11` v1 intrinsics fail instruction selection on `gfx1201`).

### 2.1 Column-Distributed Output Fragment Layout (Critical!)
In `gfx12` Wave32 `16×16×16` WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`, `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`), each lane `l` (`0..31`) holds **8 output elements** (`d[0..7]`):
$$\text{col} = l \bmod 16, \qquad \text{row}(j) = \left\lfloor \frac{l}{16} \right\rfloor \cdot 8 + j \quad (j \in 0..7)$$
- The fast-varying dimension across lanes `0..15` is **column $N$**, NOT row $M$. Treating `l % 16` as row silently transposes tiles!

### 2.2 Precision Guardrails in AI-Rig
- **4-Bit `iu8` WMMA (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`)**:
  - Safe and fast for `MXFP4` and `IQ4_XS` `gate+up` projections, and for **`QT_MXFP4` `down` projections when SwiGLU is clamped (`limit = 10`, `rel_l2 = 3.43e-4`)**.
  - **Do NOT** enable `iu8` dynamic-`Q8_1` activation quantization on unclamped `IQ4_NL`/`IQ4_XS` `down` projections (outlier activations blow up `Q8_1` block scale; keep unclamped `IQ4_*` `down` on BF16 WMMA so Qwen3.8 `blk.17` `rel_l2 < 6.0e-3`).
- **`ScreenedLmHead` 2-Bit `iu8` WMMA**:
  - `pack_w2bit_quant_gfx12` pre-packs vocab rows into 2-bit Lloyd-Max codes at load time; `quant_q8_1_screen_f32` → `head_screen_2bit_wmma_gfx12` → `head_pick_top4x128_f32` → `head_rescore_rows_f32` rescores exact Top-512 rows without degrading greedy parity or PPL.

---

## 3. ROCm 7.2.4 Gotchas & Proven `gfx1201` Patterns

1. **ROCm LLVM Bug `SWDEV-532959` (Packed FP8 Convert)**:
   - Never call `__builtin_amdgcn_cvt_pk_f32_fp8`. Always decode FP8 E4M3 via single-element `__builtin_amdgcn_cvt_f32_fp8(packed_u32, byte_sel)` (used across `dsv41_mla_attn_512_fp8_f32`, `dsv41_indexer_score_fp8_f32`, and `attn_gqa_flash_decode_split_fp8_gfx12`).
2. **Zero-SDMA VGPR → VRAM + GTT Dual-Write (`dsv41_hc_apply_pre_dual`)**:
   - Launching 40 separate `hipMemcpyAsync(DtoH)` SDMA calls per decode step (`1` per layer for `cur_norm`) adds `~1.8–2.5 ms/step` of ROCm SDMA command latency. Writing `cur_norm` from VGPRs directly to both VRAM (`d_out`) and mapped GTT pinned memory (`h_out` via `PinnedHostBuffer`) inside `dsv41_hc_apply_pre_f32` eliminates all 40 SDMA copies!
   - Look for any remaining small per-layer D2H/H2D copies (`< 64 KiB`) that can be folded into producer/consumer kernels via mapped GTT pointers + `d2h_ev`.
3. **Contiguous Scalar vs Strided Vector Global Loads**:
   - In `hc_post_combine_rmsnorm_f32`, keeping contiguous per-thread scalar `reg_v[12]` loads beat strided `float4` loads by **`11.6 ms`**. When threads stride across columns, `float4` breaks coalescing across the 32 lanes of a Wave32 wavefront (generating uncoalesced L0/L2 sector amplification). Ensure lane $l$ (`0..31`) reads contiguous `4 B` or `8 B` addresses (`base + l`) whenever possible!
4. **HIP Graph Multi-Stream Pitfall on `gfx1201`**:
   - Official ROCm `gfx1201` reports show multi-stream fork/join HIP Graph replays can suffer 3–4× queue-collision jitter unless hardware queues are bounded (`GPU_MAX_HW_QUEUES=2`) and dynamic device scalars (seq_len, pos) are updated synchronously or via graph kernel-node param updates rather than racing `hipMemcpyAsync`.
5. **Coherent vs Non-Coherent Host Pinned Memory (`hipHostMalloc`)**:
   - `HIP_HOST_MALLOC_DEFAULT` allocates coherent fine-grained host memory. For bulk GPU-read-only or boundary-synchronized streaming buffers (`hipHostMallocNonCoherent`), ROCm allows GPU L2 caching between synchronization points — verify carefully with parity tests if experimenting on UVA/GTT read buffers.
6. **1-Cycle VALU `v_bcnt_u32_b32` Parity vs `D_KSIGNS_IQ2XS` L0 Byte Gathers**:
   - Every entry `k7` (`0..127`) of `D_KSIGNS_IQ2XS[128]` equals `k7 | ((popcnt(k7) & 1) << 7)`. Computing `ksigns_iq2xs_dev(k7)` via inline `asm("v_bcnt_u32_b32 %0, %1, 0")` in `quant_tables.cuh` replaces uncoalesced per-lane L0 byte gathers across `IQ2_XXS`, `IQ2_XS`, and `IQ3_XXS`, frees `s_getpc_b64` table-pointer SGPRs, and eliminated SGPR spills (`107 -> 92/102` SGPRs, `0` spills) in `moe_gate_up_bkt_mb10_iq2{xxs,s}` with `0.00e0` GPU parity.
7. **Single-Load 2-Row Activation Reuse Across `MC_CHUNK` in Bucketed Decode MoE**:
   - In `moe_gate_up_bucketed_core` and `moe_down_bucketed_write_core` (`m >= 3`), unpack both output rows (`dr = 0, 1`) into registers *before* iterating over `mi < m` so each token activation (`x` or `hidden_buf`) is loaded from global memory once per token instead of twice (`-50%` activation global loads and `s_wait_loadcnt` stalls).
8. **AMDGPU VGPR-Array Unrolling & Branchless Zero-Padded LDS in `dsv41_mla_attn_512_fp8_wmma*`**:
   - Never use partial `#pragma unroll 2` on loops indexing register arrays (`q_reg[dt]`, `o_acc[dt]`) or tighten `__launch_bounds__(128, 2)` to `(128, 4)` — dynamic array indices or a `96`-VGPR clamp force Clang to spill `q_reg`/`o_acc` into `320 B` of private scratch (`71–74` VGPR spills). Instead, keep `__launch_bounds__(128, 2)` + full `#pragma unroll`, zero-pad invalid `j >= tile_cnt` LDS rows during Phase 1 `sh_k.fp16` load to eliminate 64 divergent `s_cbranch_vccnz` + `s_wait_dscnt 0` barriers in `P*V`/`K*Q`, and place `if ((dt & 1) == 1) asm volatile("" ::: "memory");` inside the unrolled loop to bound live scratch VGPRs (`192 -> 184` VGPRs, `0` spills, `-3.6%` live `mla_swa_indexer_attn` latency).
9. **Post-Lowering `AsmEvo`-Style AMDGCN `.s` Optimization (`asmevo_gfx1201.py`): Zero-LDS DPP, VOPD Bank Swizzling & Clamped `EXEC`-Free Global Loads**:
   - **Zero-LDS VALU Wave32 Butterfly (`v_permlanex16_b32` + Descending `v_add_f32_dpp`)**: `clang++ -O3` lowers `__shfl_xor` to `ds_bpermute_b32` + `s_wait_dscnt` + 5 VALU lane-math ops. Replacing `warp_reduce_sum`, `half_warp_reduce_sum`, `warp_reduce_max`, and `shfl_xor16_gfx12` with `v_permlanex16_b32 %0, %1, 0x76543210, 0xfedcba98` (4-bit lane nibble selectors — never `-1,-1` which broadcasts lane 15/31 — plus mandatory `"=&v"` earlyclobber so `vdst != vsrc0`) followed by descending `row_xmask:{8,4,2,1}` runs in 1-cycle VALU with `0` LDS traffic and **bit-exact `0.000e+00` IEEE-754 parity**.
   - **Clamped `EXEC`-Free Concurrent Global Loads (`SIInsertWaitcnts` Fix)**: Placing `global_load_*` inside a divergent `if (...)` (`if (j < tile_cnt)`, `if (mi < mc)`, `if (has_r1)`) forces LLVM's `SIInsertWaitcnts` pass to emit `s_wait_loadcnt 0x0` before leaving the basic block, serializing DRAM accesses. Pre-clamping indices/pointers (`scp = ok ? cp : 0`, `d_row1 = has_r1 ? d_row0 + rb_d : d_row0`) and specializing `K_MC = 1..6` in `moe_down_bkt_chunk_ct` cut `s_wait_loadcnt 0x0` stalls in half, delivering **`1.1278×` speedup** (`75.95 -> 67.35 µs`, **`0.000e+00` exact**, `199 -> 165` VGPRs) on `dsv41_mla_attn_512_fp8_wmma_splitk_gfx12` and **`1.1424×` (`mxfp4`) / `1.088–1.100×` (`iq2xxs`) speedup** (**`0.000e+00` exact**) on `moe_down_bkt_w_mb_*`.
   - **VOPD Odd/Even Destination + `src0/src1 % 4` Bank Swizzling (`dsv41_indexer_score_fp8_f32`)**: Pairing odd/even destinations (`v17 :: v22`, `v25 :: v30`) with alternating `(v6, v7)` / `(v8, v9)` `src0` banks and bank-disjoint `v[17:32]` `s_clause 0x3` loads + 4-way interleaved DPP + power-of-2 `cand_block_size` shift delivered **`1.685×` (inline HIP ASM) to `1.735×` (pure `.s`, `104.60 -> 60.30 µs`)** on live R9700 silicon.

---

## 4. Inspecting & Profiling HIP Kernels Without Guessing

### 4.1 Static GPU-Free Inspection (`inspect_hsaco` Tool)
`crates/airig-hip/build.rs` compiles `gfx1201_ops.hip` with `hipcc --genco --offload-arch=gfx1201 -O3`, producing a `__CLANG_OFFLOAD_BUNDLE__` fatbin (`gfx1201_ops.hsaco`).
Always run `inspect_hsaco` after editing `gfx1201_ops.hip` to check:
- `.group_segment_fixed_size` (`<= 16,384` B for high-occupancy WMMA/MoE kernels)
- `.private_segment_fixed_size == 0`, `.vgpr_spill_count == 0`, `.sgpr_spill_count == 0`
- `.vgpr_count` & `.sgpr_count` (lower VGPRs = more active Wave32 waves per SIMD)
- Optional RDNA4 ISA disassembly (`--disasm <kernel_name>`) to verify `v_wmma_*`, `v_dual_*`, `ds_read/load_b128`, and absence of redundant global reloads.

### 4.2 Hardware Profiling (`rocprofv3` in Phase B)
When GPU Compute (`stream`) is the exposed critical path in a trajectory:
```bash
rocprofv3 --stats --hip-trace --kernel-trace --output-format csv -d /tmp/airig_rocprof -- <cmd>
```
Always delete `/tmp/airig_rocprof` and `.rocprofv3/` artifacts immediately after parsing.
