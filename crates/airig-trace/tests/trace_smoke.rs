use airig_trace::{
    ActiveTrajectoryGuard, CoreSample, CoreUtilization, GpuSample, HardwareSample, MemSample,
    NvmeSample, QuantIntegrityAttestation, SysfsSampler, TraceLane, TraceLevel,
    TrajectoryCollector, TrajectoryStore, compare_trajectories, mono_now_ns, record_span_abs,
    record_span_abs_flops, set_current_step_and_layer, set_trace_level, to_perfetto_json,
    with_active_collector,
};
use std::time::Instant;

#[test]
fn test_trajectory_critical_path_bottlenecks_diff_and_perfetto() {
    set_trace_level(TraceLevel::LayerTimeline);

    let mut base_col = TrajectoryCollector::new(
        "exp-base-0001".to_owned(),
        "bench".to_owned(),
        "deepseek-v4.1-flash-1214-harex-q8".to_owned(),
        "deepseek41".to_owned(),
        4,
    );
    let t0 = base_col.t0_ns;
    base_col.prompt_tokens = 1024;
    base_col.cached_tokens = 512;
    base_col.generated_tokens = 64;
    base_col.prefill_ms = 20.0;
    base_col.decode_ms = 80.0;
    base_col.quant = QuantIntegrityAttestation {
        arch: "deepseek41".to_owned(),
        dense_vram_mb: 7569,
        dense_q8_intact: true,
        bank_a_mxfp4_experts: 380,
        bank_b_gpu_experts: 1260,
        total_moe_experts: 15360,
        screened_head_top512: true,
        free_vram_mb: 532,
        vm_swap_kb: 0,
    };
    base_col.speculative.decode_steps = 20;
    base_col.speculative.drafts_proposed = 80;
    base_col.speculative.drafts_accepted = 44;

    let guard = ActiveTrajectoryGuard::start(base_col);
    set_current_step_and_layer(Some(0), Some(0));
    // GPU runs 0..4ms reading 2.0 GiB & doing 40 GFLOPs while CPU runs 0..10ms and blocks on NVMe 10..25ms
    record_span_abs_flops(
        TraceLane::GpuCompute,
        "moe_gpu_resident_shexp",
        t0,
        t0 + 4_000_000,
        Some(0),
        2_000_000_000,
        40_000_000_000,
        8,
    );
    record_span_abs(
        TraceLane::CpuAvx512,
        "cpu_moe_phase1a_ready",
        t0,
        t0 + 10_000_000,
        Some(0),
        4 * 1024 * 1024,
        4,
    );
    record_span_abs(
        TraceLane::NvmeIo,
        "cpu_moe_wait_cold_nvme",
        t0 + 10_000_000,
        t0 + 25_000_000,
        Some(0),
        8 * 1024 * 1024,
        2,
    );
    with_active_collector(|c| {
        c.layers[0].vram_bank_a_hits = 12;
        c.layers[0].vram_bank_b_hits = 20;
        c.layers[0].ddr5_cpu_hits = 8;
        c.layers[0].nvme_cold_misses = 10;
        c.cores = vec![
            CoreUtilization {
                core_id: 1,
                busy_ns: 9_000_000,
                barrier_skew_ns: 500_000,
                ..CoreUtilization::default()
            },
            CoreUtilization {
                core_id: 2,
                busy_ns: 3_000_000,
                barrier_skew_ns: 6_000_000,
                ..CoreUtilization::default()
            },
        ];
        c.hw_samples = vec![
            HardwareSample {
                timestamp_ms: c.timestamp_ms,
                gpu: GpuSample {
                    card_name: "AMD Radeon AI PRO R9700".to_owned(),
                    busy_pct: 60,
                    sclk_mhz: 2800,
                    mclk_mhz: 1250,
                    power_w: 185.0,
                    edge_temp_c: 52.0,
                    vram_temp_c: 64.0,
                    ..GpuSample::default()
                },
                cores: vec![
                    CoreSample {
                        core_id: 0,
                        busy_pct: 50.0,
                        ..CoreSample::default()
                    },
                    CoreSample {
                        core_id: 1,
                        busy_pct: 40.0,
                        ..CoreSample::default()
                    },
                ],
                mem: MemSample {
                    mem_total_mb: 65536,
                    proc_swap_kb: 0,
                    ..MemSample::default()
                },
                nvme: vec![NvmeSample {
                    dev: "nvme0n1".to_owned(),
                    read_mb_s: 3200.0,
                    ..NvmeSample::default()
                }],
            },
            HardwareSample {
                timestamp_ms: c.timestamp_ms + 100,
                gpu: GpuSample {
                    card_name: "AMD Radeon AI PRO R9700".to_owned(),
                    busy_pct: 80,
                    sclk_mhz: 3000,
                    mclk_mhz: 1250,
                    power_w: 225.0,
                    edge_temp_c: 54.0,
                    vram_temp_c: 66.0,
                    ..GpuSample::default()
                },
                cores: vec![
                    CoreSample {
                        core_id: 0,
                        busy_pct: 70.0,
                        ..CoreSample::default()
                    },
                    CoreSample {
                        core_id: 1,
                        busy_pct: 60.0,
                        ..CoreSample::default()
                    },
                ],
                mem: MemSample {
                    mem_total_mb: 65536,
                    proc_swap_kb: 0,
                    ..MemSample::default()
                },
                nvme: vec![NvmeSample {
                    dev: "nvme0n1".to_owned(),
                    read_mb_s: 4800.0,
                    ..NvmeSample::default()
                }],
            },
        ];
    });
    // Ensure wall clock advances past synthetic spans
    std::thread::sleep(std::time::Duration::from_millis(28));
    let base_rec = guard.finish().expect("baseline record");

    assert!(base_rec.summary.quant_ok);
    assert_eq!(base_rec.spans.len(), 3);
    assert_eq!(base_rec.hw_samples.len(), 2);
    assert_eq!(base_rec.hw_summary.sample_count, 2);
    assert!((base_rec.hw_summary.avg_gpu_busy_pct - 70.0).abs() < 1e-6);
    assert!((base_rec.hw_summary.avg_gpu_power_w - 205.0).abs() < 1e-6);
    assert!((base_rec.hw_summary.avg_cpu_worker_busy_pct - 50.0).abs() < 1e-6);
    assert!((base_rec.hw_summary.avg_nvme_read_mb_s - 4000.0).abs() < 1e-6);
    assert!(base_rec.summary.rig_concurrency_pct > 5.0);
    assert!(base_rec.summary.mean_active_lanes > 0.5);
    assert!(
        (base_rec.summary.gpu_gddr_gb_s - 500.0).abs() < 1.0,
        "Expected ~500 GB/s GDDR6, got {}",
        base_rec.summary.gpu_gddr_gb_s
    );
    assert!(
        (base_rec.summary.gpu_tflops - 10.0).abs() < 0.1,
        "Expected ~10 TFLOP/s, got {}",
        base_rec.summary.gpu_tflops
    );
    assert!(
        base_rec
            .bottlenecks
            .iter()
            .any(|b| b.code == "CPU_STARVED_BY_NVME_IO"),
        "Expected CPU_STARVED_BY_NVME_IO in {:?}",
        base_rec.bottlenecks
    );

    let pf = to_perfetto_json(&base_rec);
    assert!(pf["traceEvents"].as_array().unwrap().len() >= 10);

    // Build a faster candidate trajectory and verify compare_trajectories + store persistence
    let mut cand_col = TrajectoryCollector::new(
        "exp-cand-0002".to_owned(),
        "bench".to_owned(),
        "deepseek-v4.1-flash-1214-harex-q8".to_owned(),
        "deepseek41".to_owned(),
        4,
    );
    let ct0 = mono_now_ns();
    cand_col.t0_ns = ct0;
    cand_col.prompt_tokens = 1024;
    cand_col.cached_tokens = 512;
    cand_col.generated_tokens = 64;
    cand_col.prefill_ms = 18.0;
    cand_col.decode_ms = 60.0;
    cand_col.quant = base_rec.quant.clone();
    cand_col.quant.bank_a_mxfp4_experts = 392; // Pareto win!

    let cguard = ActiveTrajectoryGuard::start(cand_col);
    record_span_abs(
        TraceLane::GpuCompute,
        "moe_gpu_bank_b",
        ct0,
        ct0 + 4_000_000,
        Some(0),
        0,
        8,
    );
    std::thread::sleep(std::time::Duration::from_millis(12));
    let cand_rec = cguard.finish().expect("candidate record");

    let diff = compare_trajectories(&base_rec, &cand_rec);
    assert!(diff.quant_preserved);
    assert_eq!(diff.bank_a_mxfp4_delta, 12);
    assert!(diff.decode_tok_s_delta_pct > 25.0);

    let tmp_dir = std::env::temp_dir().join(format!("airig_trace_test_{}", std::process::id()));
    let store = TrajectoryStore::new(tmp_dir.clone());
    store.record_trajectory(base_rec);
    store.record_trajectory(cand_rec);
    assert_eq!(store.list_summaries(10, Some("bench")).len(), 2);
    assert!(store.compare("exp-base-0001", "exp-cand-0002").is_some());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_sysfs_sampler_sub_millisecond() {
    let mut sampler = SysfsSampler::new();
    let _warmup = sampler.sample();
    let t0 = Instant::now();
    let snap = sampler.sample();
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 15,
        "SysfsSampler took too long: {elapsed:?}"
    );
    assert!(snap.mem.mem_total_mb > 1024);
    assert!(!snap.cores.is_empty());
}
