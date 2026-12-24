use crate::{
    BottleneckFinding, BottleneckSeverity, ComponentAttribution, ComponentDelta, HardwareSample,
    HardwareSummary, LayerDelta, TraceLane, TrajectoryCollector, TrajectoryDiff, TrajectoryRecord,
    TrajectorySummary, mono_now_ns,
};
use std::borrow::Cow;

use serde_json::{Value, json};

fn merge_intervals(mut ivs: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ivs.retain(|&(s, e)| e > s);
    if ivs.is_empty() {
        return ivs;
    }
    ivs.sort_unstable_by_key(|&(s, _)| s);
    let mut out = Vec::with_capacity(ivs.len());
    let mut cur = ivs[0];
    for &(s, e) in &ivs[1..] {
        if s <= cur.1 {
            cur.1 = cur.1.max(e);
        } else {
            out.push(cur);
            cur = (s, e);
        }
    }
    out.push(cur);
    out
}

fn intervals_total_ns(ivs: &[(u64, u64)]) -> u64 {
    ivs.iter().map(|&(s, e)| e.saturating_sub(s)).sum()
}

fn summarize_hw_samples(samples: &[HardwareSample]) -> HardwareSummary {
    if samples.is_empty() {
        return HardwareSummary::default();
    }
    let n = samples.len() as f64;
    let mut sum_gpu_busy = 0.0f64;
    let mut peak_gpu_busy = 0u8;
    let mut sum_sclk = 0.0f64;
    let mut sum_mclk = 0.0f64;
    let mut sum_power = 0.0f64;
    let mut peak_power = 0.0f32;
    let mut sum_edge = 0.0f64;
    let mut sum_vram_t = 0.0f64;
    let mut sum_cpu = 0.0f64;
    let mut cpu_cnt = 0usize;
    let mut sum_cpu_worker = 0.0f64;
    let mut cpu_worker_cnt = 0usize;
    let mut sum_nvme_mb_s = 0.0f64;
    let mut peak_nvme_mb_s = 0.0f64;
    let mut peak_swap_kb = 0u64;

    for s in samples {
        sum_gpu_busy += s.gpu.busy_pct as f64;
        peak_gpu_busy = peak_gpu_busy.max(s.gpu.busy_pct);
        sum_sclk += s.gpu.sclk_mhz as f64;
        sum_mclk += s.gpu.mclk_mhz as f64;
        sum_power += s.gpu.power_w as f64;
        peak_power = peak_power.max(s.gpu.power_w);
        sum_edge += s.gpu.edge_temp_c as f64;
        sum_vram_t += s.gpu.vram_temp_c as f64;
        peak_swap_kb = peak_swap_kb.max(s.mem.proc_swap_kb);
        if !s.cores.is_empty() {
            let all_avg =
                s.cores.iter().map(|c| c.busy_pct as f64).sum::<f64>() / (s.cores.len() as f64);
            sum_cpu += all_avg;
            cpu_cnt += 1;
            let workers: Vec<f64> = s
                .cores
                .iter()
                .filter(|c| c.core_id >= 1 && c.core_id <= 7)
                .map(|c| c.busy_pct as f64)
                .collect();
            if !workers.is_empty() {
                sum_cpu_worker += workers.iter().sum::<f64>() / (workers.len() as f64);
                cpu_worker_cnt += 1;
            }
        }
        let nvme_tot: f64 = s.nvme.iter().map(|d| d.read_mb_s).sum();
        sum_nvme_mb_s += nvme_tot;
        peak_nvme_mb_s = peak_nvme_mb_s.max(nvme_tot);
    }

    HardwareSummary {
        sample_count: samples.len(),
        avg_gpu_busy_pct: sum_gpu_busy / n,
        peak_gpu_busy_pct: peak_gpu_busy,
        avg_gpu_sclk_mhz: sum_sclk / n,
        avg_gpu_mclk_mhz: sum_mclk / n,
        avg_gpu_power_w: sum_power / n,
        peak_gpu_power_w: peak_power,
        avg_gpu_edge_temp_c: sum_edge / n,
        avg_gpu_vram_temp_c: sum_vram_t / n,
        avg_cpu_busy_pct: if cpu_cnt > 0 {
            sum_cpu / (cpu_cnt as f64)
        } else {
            0.0
        },
        avg_cpu_worker_busy_pct: if cpu_worker_cnt > 0 {
            sum_cpu_worker / (cpu_worker_cnt as f64)
        } else {
            0.0
        },
        avg_nvme_read_mb_s: sum_nvme_mb_s / n,
        peak_nvme_read_mb_s: peak_nvme_mb_s,
        peak_vm_swap_kb: peak_swap_kb,
    }
}

pub fn analyze_trajectory(mut c: TrajectoryCollector) -> TrajectoryRecord {
    let end_abs_ns = mono_now_ns();
    let wall_ns = end_abs_ns.saturating_sub(c.t0_ns).max(1);
    let wall_ms = wall_ns as f64 / 1_000_000.0;

    // Build merged intervals per lane from recorded spans, falling back to aggregated layer counters
    // when running in `TraceLevel::StepSummary`.
    let mut lane_intervals: [Vec<(u64, u64)>; 6] = Default::default();
    let mut lane_bytes = [0u64; 6];
    let mut lane_flops = [0u64; 6];
    for sp in &c.spans {
        let idx = sp.lane as usize;
        lane_intervals[idx].push((sp.start_ns, sp.end_ns.min(wall_ns)));
        lane_bytes[idx] = lane_bytes[idx].saturating_add(sp.bytes);
        lane_flops[idx] = lane_flops[idx].saturating_add(sp.flops);
    }
    let mut merged_per_lane: [Vec<(u64, u64)>; 6] = Default::default();
    for i in 0..6 {
        merged_per_lane[i] = merge_intervals(std::mem::take(&mut lane_intervals[i]));
    }

    // Sweep-line over all interval boundaries to separate exclusive critical-path time vs overlapped time.
    let mut coords = Vec::with_capacity(c.spans.len() * 2 + 2);
    coords.push(0u64);
    coords.push(wall_ns);
    for ivs in &merged_per_lane {
        for &(s, e) in ivs {
            coords.push(s);
            coords.push(e);
        }
    }
    coords.sort_unstable();
    coords.dedup();

    let mut ptrs = [0usize; 6];
    let mut lane_active_ns = [0u64; 6];
    let mut lane_overlapped_ns = [0u64; 6];
    let mut lane_exposed_ns = [0u64; 6];
    let mut multi_engine_overlap_ns = 0u64;
    let mut sum_engine_active_ns = 0u64;
    let decode_start_ns = if c.decode_ms > 0.5 && c.prefill_ms > 0.0 {
        ((c.prefill_ms * 1_000_000.0) as u64).min(wall_ns.saturating_sub(1))
    } else {
        0u64
    };
    let mut dec_multi_overlap_ns = 0u64;
    let mut dec_sum_engine_ns = 0u64;
    const PHYS_MASK: u8 = (1u8 << (TraceLane::GpuCompute as usize))
        | (1u8 << (TraceLane::PcieSdma as usize))
        | (1u8 << (TraceLane::CpuAvx512 as usize))
        | (1u8 << (TraceLane::NvmeIo as usize));

    for win in coords.windows(2) {
        let (a, b) = (win[0], win[1]);
        if b <= a {
            continue;
        }
        let dt = b - a;
        let mut active_mask = 0u8;
        let mut active_cnt = 0u8;
        for lane_i in 0..6 {
            let ivs = &merged_per_lane[lane_i];
            while ptrs[lane_i] < ivs.len() && ivs[ptrs[lane_i]].1 <= a {
                ptrs[lane_i] += 1;
            }
            if ptrs[lane_i] < ivs.len() && ivs[ptrs[lane_i]].0 <= a && ivs[ptrs[lane_i]].1 >= b {
                active_mask |= 1u8 << lane_i;
                active_cnt += 1;
                lane_active_ns[lane_i] += dt;
            }
        }
        let phys_cnt = (active_mask & PHYS_MASK).count_ones();
        if phys_cnt >= 1 {
            sum_engine_active_ns = sum_engine_active_ns.saturating_add(dt.saturating_mul(phys_cnt as u64));
        }
        if phys_cnt >= 2 {
            multi_engine_overlap_ns = multi_engine_overlap_ns.saturating_add(dt);
        }
        if b > decode_start_ns {
            let dec_dt = b.saturating_sub(a.max(decode_start_ns));
            if phys_cnt >= 1 {
                dec_sum_engine_ns =
                    dec_sum_engine_ns.saturating_add(dec_dt.saturating_mul(phys_cnt as u64));
            }
            if phys_cnt >= 2 {
                dec_multi_overlap_ns = dec_multi_overlap_ns.saturating_add(dec_dt);
            }
        }
        if active_cnt == 1 {
            let sole = active_mask.trailing_zeros() as usize;
            lane_exposed_ns[sole] += dt;
        } else if active_cnt > 1 {
            for lane_i in 0..6 {
                if (active_mask & (1u8 << lane_i)) != 0 {
                    lane_overlapped_ns[lane_i] += dt;
                }
            }
            // Priority critical-path attribution when multiple lanes overlap (e.g. Host waiting on NVMe/CPU/GPU):
            // NvmeIo wait > CpuAvx512 > GpuCompute > PcieSdma > HostCore0 > GatewaySched
            let blocker = if (active_mask & (1 << (TraceLane::NvmeIo as usize))) != 0 {
                TraceLane::NvmeIo as usize
            } else if (active_mask & (1 << (TraceLane::CpuAvx512 as usize))) != 0 {
                TraceLane::CpuAvx512 as usize
            } else if (active_mask & (1 << (TraceLane::GpuCompute as usize))) != 0 {
                TraceLane::GpuCompute as usize
            } else if (active_mask & (1 << (TraceLane::PcieSdma as usize))) != 0 {
                TraceLane::PcieSdma as usize
            } else if (active_mask & (1 << (TraceLane::HostCore0 as usize))) != 0 {
                TraceLane::HostCore0 as usize
            } else {
                TraceLane::GatewaySched as usize
            };
            lane_exposed_ns[blocker] += dt;
        }
    }

    // Fallback enrichment from LayerProfile totals when StepSummary suppressed per-layer spans
    let sum_layer_gpu: u64 = c.layers.iter().map(|l| l.gpu_ns).sum();
    let sum_layer_pcie: u64 = c.layers.iter().map(|l| l.pcie_ns).sum();
    let sum_layer_sync: u64 = c.layers.iter().map(|l| l.sync_stall_ns).sum();
    let sum_layer_cpu: u64 = c
        .layers
        .iter()
        .map(|l| l.cpu_phase1a_ns + l.cpu_phase1b_ns)
        .sum();
    let sum_layer_nvme_wait: u64 = c.layers.iter().map(|l| l.nvme_wait_ns).sum();
    let sum_pcie_bytes: u64 = c.layers.iter().map(|l| l.pcie_bytes).sum();
    let sum_nvme_bytes: u64 = c.layers.iter().map(|l| l.nvme0_bytes + l.nvme1_bytes).sum();

    if intervals_total_ns(&merged_per_lane[TraceLane::GpuCompute as usize]) == 0 && sum_layer_gpu > 0
    {
        lane_active_ns[TraceLane::GpuCompute as usize] = sum_layer_gpu.min(wall_ns);
    }
    if intervals_total_ns(&merged_per_lane[TraceLane::PcieSdma as usize]) == 0 && sum_layer_pcie > 0
    {
        lane_active_ns[TraceLane::PcieSdma as usize] = sum_layer_pcie.min(wall_ns);
    }
    if intervals_total_ns(&merged_per_lane[TraceLane::HostCore0 as usize]) == 0 && sum_layer_sync > 0
    {
        lane_active_ns[TraceLane::HostCore0 as usize] = sum_layer_sync.min(wall_ns);
    }
    if intervals_total_ns(&merged_per_lane[TraceLane::CpuAvx512 as usize]) == 0 && sum_layer_cpu > 0
    {
        lane_active_ns[TraceLane::CpuAvx512 as usize] = sum_layer_cpu.min(wall_ns);
    }
    if intervals_total_ns(&merged_per_lane[TraceLane::NvmeIo as usize]) == 0
        && sum_layer_nvme_wait > 0
    {
        lane_active_ns[TraceLane::NvmeIo as usize] = sum_layer_nvme_wait.min(wall_ns);
        lane_exposed_ns[TraceLane::NvmeIo as usize] = sum_layer_nvme_wait.min(wall_ns);
    }
    lane_bytes[TraceLane::PcieSdma as usize] =
        lane_bytes[TraceLane::PcieSdma as usize].max(sum_pcie_bytes);
    lane_bytes[TraceLane::NvmeIo as usize] =
        lane_bytes[TraceLane::NvmeIo as usize].max(sum_nvme_bytes);

    let cpu_core_bytes: u64 = c.cores.iter().map(|cr| cr.est_bytes_read).sum();
    if cpu_core_bytes > 0 {
        lane_bytes[TraceLane::CpuAvx512 as usize] =
            lane_bytes[TraceLane::CpuAvx512 as usize].max(cpu_core_bytes);
    }

    let mut components = Vec::with_capacity(6);
    let mut critical_lane = TraceLane::GpuCompute;
    let mut best_exposed = 0u64;

    for lane in TraceLane::ALL {
        let i = lane as usize;
        let act_ms = lane_active_ns[i] as f64 / 1_000_000.0;
        let idle_ms = (wall_ms - act_ms).max(0.0);
        let util_pct = ((act_ms / wall_ms) * 100.0).clamp(0.0, 100.0);
        let ovl_ms = lane_overlapped_ns[i] as f64 / 1_000_000.0;
        let exp_ns = if lane_exposed_ns.iter().sum::<u64>() > 0 {
            lane_exposed_ns[i]
        } else {
            lane_active_ns[i]
        };
        if exp_ns >= best_exposed {
            best_exposed = exp_ns;
            critical_lane = lane;
        }
        let exp_ms = exp_ns as f64 / 1_000_000.0;
        let exp_pct = ((exp_ms / wall_ms) * 100.0).clamp(0.0, 100.0);
        let bytes = lane_bytes[i];
        let eff_gb_s = if lane_active_ns[i] > 0 && bytes > 0 {
            (bytes as f64) / (lane_active_ns[i] as f64)
        } else {
            0.0
        };
        let flops = lane_flops[i];
        let eff_tflops = if lane_active_ns[i] > 0 && flops > 0 {
            (flops as f64) / (lane_active_ns[i] as f64 * 1000.0)
        } else {
            0.0
        };
        // Speed-of-Light (SOL%) against gigachad physical bus ceilings (EvoKernel SOL-ExecBench pattern):
        // GpuCompute: 640 GB/s GDDR6 | PcieSdma: 26.5 GB/s PCIe 4.0 x16 | CpuAvx512: 48.0 GB/s Zen 4 GMI3 | NvmeIo: 8.8 GB/s 2xNVMe
        let ceiling_gb_s = match lane {
            TraceLane::GpuCompute => 640.0,
            TraceLane::PcieSdma => 26.5,
            TraceLane::CpuAvx512 => 48.0,
            TraceLane::NvmeIo => 8.8,
            _ => 0.0,
        };
        let sol_pct = if ceiling_gb_s > 0.0 && eff_gb_s > 0.0 {
            ((eff_gb_s / ceiling_gb_s) * 100.0).clamp(0.0, 100.0)
        } else if lane == TraceLane::GpuCompute {
            util_pct
        } else {
            0.0
        };
        components.push(ComponentAttribution {
            lane,
            active_ms: act_ms,
            idle_ms,
            utilization_pct: util_pct,
            overlapped_ms: ovl_ms,
            exposed_critical_ms: exp_ms,
            exposed_critical_pct: exp_pct,
            bytes_moved: bytes,
            effective_gb_s: eff_gb_s,
            flops,
            effective_tflops: eff_tflops,
            sol_pct,
        });
    }

    // MoE & speculative aggregates
    let mut vram_hits = 0u64;
    let mut total_lookups = 0u64;
    for lp in &c.layers {
        let vh = lp.vram_bank_a_hits + lp.vram_bank_b_hits;
        let misses = lp.gtt_tail_pcie_hits
            + lp.gtt_tail_cpu_hits
            + lp.ddr5_pcie_hits
            + lp.ddr5_cpu_hits
            + lp.nvme_cold_misses;
        vram_hits += vh;
        total_lookups += vh + misses;
    }
    let moe_hit_rate = if total_lookups > 0 {
        vram_hits as f64 / total_lookups as f64
    } else {
        1.0
    };
    let draft_accept_rate = if c.speculative.drafts_proposed > 0 {
        c.speculative.drafts_accepted as f64 / c.speculative.drafts_proposed as f64
    } else {
        0.0
    };

    // Deterministic 9-Class Bottleneck Classifier
    let mut bottlenecks = Vec::new();

    // 1. Memory Swap / VRAM Floor Check
    if c.quant.vm_swap_kb > 0 {
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("MEMORY_SWAP_OR_THROTTLE"),
            severity: BottleneckSeverity::Critical,
            lane: TraceLane::HostCore0,
            impact_ms: wall_ms * 0.25,
            impact_pct: 25.0,
            summary: format!(
                "Process VmSwap is {} KiB (must be 0); pinned/DDR5 pressure triggered Linux swap.",
                c.quant.vm_swap_kb
            ),
            code_anchor: Cow::Borrowed("sys/99-ai-rig.sysctl.conf · crates/airig-models/src/deepseek41.rs"),
        });
    }

    // 2. CPU Starved by Cold NVMe Wait
    let nvme_wait_ms = sum_layer_nvme_wait as f64 / 1_000_000.0;
    if nvme_wait_ms > wall_ms * 0.08 && nvme_wait_ms > 2.0 {
        let pct = (nvme_wait_ms / wall_ms) * 100.0;
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("CPU_STARVED_BY_NVME_IO"),
            severity: if pct > 20.0 {
                BottleneckSeverity::Critical
            } else {
                BottleneckSeverity::High
            },
            lane: TraceLane::NvmeIo,
            impact_ms: nvme_wait_ms,
            impact_pct: pct,
            summary: format!(
                "CPU blocked {:.2} ms ({:.1}% of wall) in dio.wait_batch() waiting on cold NVMe O_DIRECT.",
                nvme_wait_ms, pct
            ),
            code_anchor: Cow::Borrowed("crates/airig-models/src/deepseek41.rs::IoUringDirectRing"),
        });
    }

    // 3. GPU Starved by CPU Missed-Expert MoE
    let cpu_exp_ms = components[TraceLane::CpuAvx512 as usize].exposed_critical_ms;
    let gpu_act_ms = components[TraceLane::GpuCompute as usize].active_ms;
    if cpu_exp_ms > wall_ms * 0.15 && cpu_exp_ms > gpu_act_ms * 0.35 && cpu_exp_ms > 3.0 {
        let pct = (cpu_exp_ms / wall_ms) * 100.0;
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("GPU_STARVED_BY_CPU_MOE"),
            severity: if pct > 30.0 {
                BottleneckSeverity::High
            } else {
                BottleneckSeverity::Medium
            },
            lane: TraceLane::CpuAvx512,
            impact_ms: cpu_exp_ms,
            impact_pct: pct,
            summary: format!(
                "Zen 4 AVX-512 missed-expert evaluation sits on exposed critical path for {:.2} ms ({:.1}%).",
                cpu_exp_ms, pct
            ),
            code_anchor: Cow::Borrowed("crates/airig-cpu/src/kernels.rs::moe_ffn_cpu_missed_aos_clamped_async_cold"),
        });
    }

    // 4. Zen 4 Core Load Imbalance (`PinnedPool` straggler barrier skew)
    if c.cores.len() >= 2 {
        let max_busy = c.cores.iter().map(|x| x.busy_ns).max().unwrap_or(0);
        let sum_busy: u64 = c.cores.iter().map(|x| x.busy_ns).sum();
        let mean_busy = sum_busy / (c.cores.len() as u64);
        let sum_skew: u64 = c.cores.iter().map(|x| x.barrier_skew_ns).sum();
        let avg_skew_ms = (sum_skew / (c.cores.len() as u64)) as f64 / 1_000_000.0;
        if mean_busy > 500_000 && (max_busy as f64) > (mean_busy as f64) * 1.30 && avg_skew_ms > 1.5
        {
            let pct = (avg_skew_ms / wall_ms) * 100.0;
            bottlenecks.push(BottleneckFinding {
                code: Cow::Borrowed("CORE_LOAD_IMBALANCE"),
                severity: BottleneckSeverity::Medium,
                lane: TraceLane::CpuAvx512,
                impact_ms: avg_skew_ms,
                impact_pct: pct,
                summary: format!(
                    "PinnedPool core skew max/mean = {:.2}x ({:.2} ms avg barrier spin waste across {} workers).",
                    max_busy as f64 / mean_busy.max(1) as f64,
                    avg_skew_ms,
                    c.cores.len()
                ),
                code_anchor: Cow::Borrowed("crates/airig-cpu/src/pool.rs · crates/airig-cpu/src/kernels.rs"),
            });
        }
    }

    // 5. PCIe SDMA vs CPU AVX-512 Split-Join Imbalance
    let pcie_ms = sum_layer_pcie as f64 / 1_000_000.0;
    let cpu_ms = sum_layer_cpu as f64 / 1_000_000.0;
    if pcie_ms > 1.0 && cpu_ms > 3.0 && (cpu_ms - pcie_ms).abs() > cpu_ms.max(pcie_ms) * 0.45 {
        let gap_ms = (cpu_ms - pcie_ms).abs() * 0.4;
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("PCIE_CPU_SPLIT_IMBALANCE"),
            severity: BottleneckSeverity::Medium,
            lane: TraceLane::PcieSdma,
            impact_ms: gap_ms,
            impact_pct: (gap_ms / wall_ms) * 100.0,
            summary: format!(
                "Regime B Dual-Engine split uneven: PCIe SDMA={:.2} ms vs Zen 4 AVX-512={:.2} ms.",
                pcie_ms, cpu_ms
            ),
            code_anchor: Cow::Borrowed("crates/airig-models/src/deepseek41.rs::run_regime_b_dual_engine_missed"),
        });
    }

    // 6. Per-Layer Miss / Latency Outlier Spike
    if c.layers.len() >= 8 && total_lookups > 0 {
        let mut worst_layer = 0u16;
        let mut worst_cold = 0u64;
        let total_cold: u64 = c.layers.iter().map(|l| l.nvme_cold_misses).sum();
        for lp in &c.layers {
            if lp.nvme_cold_misses > worst_cold {
                worst_cold = lp.nvme_cold_misses;
                worst_layer = lp.layer;
            }
        }
        let mean_cold = total_cold as f64 / c.layers.len() as f64;
        if worst_cold >= 8 && (worst_cold as f64) > mean_cold * 2.5 {
            let est_ms = (c.layers[worst_layer as usize].nvme_wait_ns
                + c.layers[worst_layer as usize].cpu_phase1b_ns) as f64
                / 1_000_000.0;
            bottlenecks.push(BottleneckFinding {
                code: Cow::Borrowed("HOT_LAYER_MISS_SPIKE"),
                severity: BottleneckSeverity::Medium,
                lane: TraceLane::NvmeIo,
                impact_ms: est_ms,
                impact_pct: (est_ms / wall_ms) * 100.0,
                summary: format!(
                    "Layer {} incurred {} cold NVMe misses ({:.1}x mean layer cold misses).",
                    worst_layer,
                    worst_cold,
                    worst_cold as f64 / mean_cold.max(0.1)
                ),
                code_anchor: Cow::Borrowed("crates/airig-models/src/deepseek41.rs::Dsv41GpuMoeWeights"),
            });
        }
    }

    // 7. DSpark / MTP Speculative Overdraft Waste
    if c.speculative.drafts_proposed >= 16 && draft_accept_rate < 0.28 && total_lookups > 0 {
        let wasted_frac = (1.0 - draft_accept_rate) * 0.35;
        let est_ms = c.decode_ms * wasted_frac;
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("DSPARK_OVERDRAFT_WASTE"),
            severity: BottleneckSeverity::Medium,
            lane: TraceLane::GpuCompute,
            impact_ms: est_ms,
            impact_pct: (est_ms / wall_ms) * 100.0,
            summary: format!(
                "Low speculative accept rate ({:.1}% across {} proposed drafts) amplifying offloaded MoE work.",
                draft_accept_rate * 100.0,
                c.speculative.drafts_proposed
            ),
            code_anchor: Cow::Borrowed("crates/airig-models/src/deepseek41.rs (OASD-5 draft_tokens)"),
        });
    }

    // 8. Host <-> GPU Synchronization Bubble
    let sync_stall_ns: u64 = c.layers.iter().map(|l| l.sync_stall_ns).sum();
    let sync_stall_ms = sync_stall_ns as f64 / 1_000_000.0;
    if sync_stall_ms > wall_ms * 0.12 && sync_stall_ms > 2.5 {
        let pct = (sync_stall_ms / wall_ms) * 100.0;
        bottlenecks.push(BottleneckFinding {
            code: Cow::Borrowed("HOST_GPU_SYNC_BUBBLE"),
            severity: BottleneckSeverity::Medium,
            lane: TraceLane::HostCore0,
            impact_ms: sync_stall_ms,
            impact_pct: pct,
            summary: format!(
                "Host blocked {:.2} ms ({:.1}%) in d2h_ev/stream.synchronize() bubbles.",
                sync_stall_ms, pct
            ),
            code_anchor: Cow::Borrowed("crates/airig-models/src/deepseek41.rs::run_hybrid_moe_layer"),
        });
    }

    bottlenecks.sort_by(|a, b| b.impact_ms.total_cmp(&a.impact_ms));

    let uncached_prompt = c.prompt_tokens.saturating_sub(c.cached_tokens);
    let prefill_tok_s = if c.prefill_ms > 0.05 && uncached_prompt > 0 {
        (uncached_prompt as f64) / (c.prefill_ms / 1000.0)
    } else if c.prefill_ms > 0.05 && c.prompt_tokens > 0 {
        (c.prompt_tokens as f64) / (c.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if c.decode_ms > 0.05 && c.generated_tokens > 0 {
        (c.generated_tokens as f64) / (c.decode_ms / 1000.0)
    } else {
        0.0
    };

    let quant_ok = c.quant.vm_swap_kb == 0
        && (c.quant.arch != "deepseek41"
            || !c.quant.dense_q8_intact
            || c.quant.bank_a_mxfp4_experts >= 380);

    let hw_summary = summarize_hw_samples(&c.hw_samples);
    let rig_concurrency_pct =
        ((multi_engine_overlap_ns as f64) / (wall_ns as f64) * 100.0).clamp(0.0, 100.0);
    let mean_active_lanes = if sum_engine_active_ns > 0 {
        (sum_engine_active_ns as f64) / (wall_ns as f64)
    } else {
        // Fallback when StepSummary has no span timelines
        let phys_sum_ns = lane_active_ns[TraceLane::GpuCompute as usize]
            + lane_active_ns[TraceLane::PcieSdma as usize]
            + lane_active_ns[TraceLane::CpuAvx512 as usize]
            + lane_active_ns[TraceLane::NvmeIo as usize];
        (phys_sum_ns as f64) / (wall_ns as f64)
    };
    let dec_win_ns = wall_ns.saturating_sub(decode_start_ns).max(1);
    let decode_concurrency_pct = if c.decode_ms > 0.5 && dec_sum_engine_ns > 0 {
        ((dec_multi_overlap_ns as f64) / (dec_win_ns as f64) * 100.0).clamp(0.0, 100.0)
    } else {
        rig_concurrency_pct
    };
    let decode_mean_active_lanes = if c.decode_ms > 0.5 && dec_sum_engine_ns > 0 {
        (dec_sum_engine_ns as f64) / (dec_win_ns as f64)
    } else {
        mean_active_lanes
    };
    let gpu_comp = &components[TraceLane::GpuCompute as usize];

    c.spans.sort_by_key(|s| s.start_ns);

    TrajectoryRecord {
        summary: TrajectorySummary {
            id: c.id,
            tag: c.tag,
            timestamp_ms: c.timestamp_ms,
            model: c.model,
            arch: c.arch,
            prompt_tokens: c.prompt_tokens,
            cached_tokens: c.cached_tokens,
            generated_tokens: c.generated_tokens,
            wall_ms,
            prefill_ms: c.prefill_ms,
            decode_ms: c.decode_ms,
            prefill_tok_s,
            decode_tok_s,
            moe_hit_rate,
            draft_accept_rate,
            critical_lane,
            top_bottleneck: bottlenecks.first().map(|b| b.code.to_string()),
            quant_ok,
            rig_concurrency_pct,
            mean_active_lanes,
            decode_concurrency_pct,
            decode_mean_active_lanes,
            gpu_true_busy_pct: gpu_comp.utilization_pct,
            gpu_gddr_gb_s: gpu_comp.effective_gb_s,
            gpu_gddr_sol_pct: gpu_comp.sol_pct,
            gpu_tflops: gpu_comp.effective_tflops,
            hw_gpu_busy_pct: hw_summary.avg_gpu_busy_pct,
            hw_gpu_power_w: hw_summary.avg_gpu_power_w,
        },
        trace_level: c.level,
        quant: c.quant,
        speculative: c.speculative,
        components,
        bottlenecks,
        hw_summary,
        hw_samples: c.hw_samples,
        cores: c.cores,
        layers: c.layers,
        spans: c.spans,
    }
}

pub fn compare_trajectories(base: &TrajectoryRecord, cand: &TrajectoryRecord) -> TrajectoryDiff {
    let wall_speedup_pct = if cand.summary.wall_ms > 0.001 {
        ((base.summary.wall_ms - cand.summary.wall_ms) / base.summary.wall_ms.max(0.001)) * 100.0
    } else {
        0.0
    };
    let pct_delta = |b: f64, c: f64| -> f64 {
        if b > 0.001 {
            ((c - b) / b) * 100.0
        } else {
            0.0
        }
    };

    let mut component_deltas = Vec::with_capacity(6);
    for lane in TraceLane::ALL {
        let bc = base.components.iter().find(|x| x.lane == lane);
        let cc = cand.components.iter().find(|x| x.lane == lane);
        let ba = bc.map_or(0.0, |x| x.active_ms);
        let ca = cc.map_or(0.0, |x| x.active_ms);
        let be = bc.map_or(0.0, |x| x.exposed_critical_ms);
        let ce = cc.map_or(0.0, |x| x.exposed_critical_ms);
        component_deltas.push(ComponentDelta {
            lane,
            base_active_ms: ba,
            cand_active_ms: ca,
            delta_active_ms: ca - ba,
            base_exposed_ms: be,
            cand_exposed_ms: ce,
            delta_exposed_ms: ce - be,
        });
    }

    let n_layers = base.layers.len().min(cand.layers.len());
    let mut layer_deltas = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let bl = &base.layers[i];
        let cl = &cand.layers[i];
        let b_tot = (bl.gpu_ns.max(bl.cpu_phase1a_ns + bl.nvme_wait_ns + bl.cpu_phase1b_ns)
            + bl.sync_stall_ns) as f64
            / 1_000_000.0;
        let c_tot = (cl.gpu_ns.max(cl.cpu_phase1a_ns + cl.nvme_wait_ns + cl.cpu_phase1b_ns)
            + cl.sync_stall_ns) as f64
            / 1_000_000.0;
        let hit_pct = |lp: &crate::LayerProfile| -> f64 {
            let h = lp.vram_bank_a_hits + lp.vram_bank_b_hits;
            let tot = h
                + lp.gtt_tail_pcie_hits
                + lp.gtt_tail_cpu_hits
                + lp.ddr5_pcie_hits
                + lp.ddr5_cpu_hits
                + lp.nvme_cold_misses;
            if tot > 0 {
                (h as f64 / tot as f64) * 100.0
            } else {
                100.0
            }
        };
        layer_deltas.push(LayerDelta {
            layer: i as u16,
            base_total_ms: b_tot,
            cand_total_ms: c_tot,
            delta_ms: c_tot - b_tot,
            base_vram_hit_pct: hit_pct(bl),
            cand_vram_hit_pct: hit_pct(cl),
        });
    }

    let mut improved = layer_deltas.clone();
    improved.sort_by(|a, b| a.delta_ms.total_cmp(&b.delta_ms));
    improved.retain(|d| d.delta_ms < 0.0);
    improved.truncate(5);

    let mut regressed = layer_deltas;
    regressed.sort_by(|a, b| b.delta_ms.total_cmp(&a.delta_ms));
    regressed.retain(|d| d.delta_ms > 0.0);
    regressed.truncate(5);

    let bank_a_delta =
        (cand.quant.bank_a_mxfp4_experts as i64) - (base.quant.bank_a_mxfp4_experts as i64);
    let quant_preserved = cand.quant.vm_swap_kb == 0
        && (!base.quant.dense_q8_intact || cand.quant.dense_q8_intact)
        && cand.quant.bank_a_mxfp4_experts >= base.quant.bank_a_mxfp4_experts;

    TrajectoryDiff {
        baseline_id: base.summary.id.clone(),
        candidate_id: cand.summary.id.clone(),
        wall_speedup_pct,
        prefill_tok_s_delta_pct: pct_delta(
            base.summary.prefill_tok_s,
            cand.summary.prefill_tok_s,
        ),
        decode_tok_s_delta_pct: pct_delta(base.summary.decode_tok_s, cand.summary.decode_tok_s),
        moe_hit_rate_delta: cand.summary.moe_hit_rate - base.summary.moe_hit_rate,
        draft_accept_rate_delta: cand.summary.draft_accept_rate - base.summary.draft_accept_rate,
        quant_preserved,
        bank_a_mxfp4_delta: bank_a_delta,
        component_deltas,
        top_improved_layers: improved,
        top_regressed_layers: regressed,
    }
}

pub fn to_perfetto_json(rec: &TrajectoryRecord) -> Value {
    let mut events = Vec::with_capacity(rec.spans.len() + 12);
    events.push(json!({
        "name": "process_name",
        "ph": "M",
        "pid": 1,
        "tid": 0,
        "args": { "name": format!("AI-Rig ({})", rec.summary.model) }
    }));

    for lane in TraceLane::ALL {
        events.push(json!({
            "name": "thread_name",
            "ph": "M",
            "pid": 1,
            "tid": (lane as u32) + 1,
            "args": { "name": lane.as_str() }
        }));
    }

    for sp in &rec.spans {
        let ts_us = sp.start_ns as f64 / 1000.0;
        let dur_us = (sp.end_ns.saturating_sub(sp.start_ns)) as f64 / 1000.0;
        events.push(json!({
            "name": sp.phase,
            "cat": sp.lane.as_str(),
            "ph": "X",
            "pid": 1,
            "tid": (sp.lane as u32) + 1,
            "ts": ts_us,
            "dur": dur_us,
            "args": {
                "layer": sp.layer,
                "step": sp.step,
                "bytes": sp.bytes,
                "flops": sp.flops,
                "items": sp.items
            }
        }));
    }

    json!({
        "traceEvents": events,
        "displayTimeUnit": "ms"
    })
}
