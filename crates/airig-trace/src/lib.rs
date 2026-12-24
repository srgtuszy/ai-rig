pub mod analyzer;
pub mod store;
pub mod sysfs;

pub use analyzer::{analyze_trajectory, compare_trajectories, to_perfetto_json};
pub use store::{EngineEvent, TrajectoryStore};
pub use sysfs::{CoreSample, GpuSample, HardwareSample, MemSample, NvmeSample, SysfsSampler};

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Runtime hot-toggleable profiling granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum TraceLevel {
    Off = 0,
    StepSummary = 1,
    LayerTimeline = 2,
    FullDetailed = 3,
}

impl TraceLevel {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::StepSummary,
            2 => Self::LayerTimeline,
            _ => Self::FullDetailed,
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "none" => Self::Off,
            "1" | "summary" | "step" | "step_summary" => Self::StepSummary,
            "2" | "layer" | "layer_timeline" | "timeline" => Self::LayerTimeline,
            "3" | "full" | "detailed" | "full_detailed" => Self::FullDetailed,
            _ => Self::StepSummary,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::StepSummary => "step_summary",
            Self::LayerTimeline => "layer_timeline",
            Self::FullDetailed => "full_detailed",
        }
    }
}

static GLOBAL_TRACE_LEVEL: AtomicU8 = AtomicU8::new(u8::MAX);
static TRAJECTORY_SEQ: AtomicU64 = AtomicU64::new(1);

fn init_trace_level_from_env() -> u8 {
    static INIT: OnceLock<u8> = OnceLock::new();
    let v = *INIT.get_or_init(|| {
        std::env::var("AIRIG_TRACE_LEVEL")
            .ok()
            .map(|s| TraceLevel::from_str_loose(&s) as u8)
            .unwrap_or(TraceLevel::StepSummary as u8)
    });
    let _ = GLOBAL_TRACE_LEVEL.compare_exchange(u8::MAX, v, Ordering::Relaxed, Ordering::Relaxed);
    GLOBAL_TRACE_LEVEL.load(Ordering::Relaxed)
}

#[inline]
pub fn trace_level() -> TraceLevel {
    let raw = GLOBAL_TRACE_LEVEL.load(Ordering::Relaxed);
    if raw == u8::MAX {
        TraceLevel::from_u8(init_trace_level_from_env())
    } else {
        TraceLevel::from_u8(raw)
    }
}

#[inline]
pub fn set_trace_level(level: TraceLevel) {
    let _ = init_trace_level_from_env();
    GLOBAL_TRACE_LEVEL.store(level as u8, Ordering::Relaxed);
}

#[inline]
pub fn trace_enabled() -> bool {
    trace_level() != TraceLevel::Off
}

#[inline]
pub fn layer_trace_enabled() -> bool {
    trace_level() >= TraceLevel::LayerTimeline
}

#[inline]
pub fn mono_now_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[inline]
pub fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn next_trajectory_id(prefix: &str) -> String {
    let seq = TRAJECTORY_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = unix_now_ms();
    let clean: String = prefix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    let p = if clean.is_empty() { "traj" } else { &clean };
    format!("{p}-{ts}-{seq:04}")
}

/// Six hardware/execution lanes aligned on the unified `CLOCK_MONOTONIC_RAW` clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceLane {
    GatewaySched = 0,
    GpuCompute = 1,
    PcieSdma = 2,
    HostCore0 = 3,
    CpuAvx512 = 4,
    NvmeIo = 5,
}

impl TraceLane {
    pub const ALL: [TraceLane; 6] = [
        Self::GatewaySched,
        Self::GpuCompute,
        Self::PcieSdma,
        Self::HostCore0,
        Self::CpuAvx512,
        Self::NvmeIo,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::GatewaySched => "gateway_sched",
            Self::GpuCompute => "gpu_compute",
            Self::PcieSdma => "pcie_sdma",
            Self::HostCore0 => "host_core0",
            Self::CpuAvx512 => "cpu_avx512",
            Self::NvmeIo => "nvme_io",
        }
    }
}

/// Text-free, prompt-injection-safe timing span.
/// `phase` is strictly an internal engine identifier (never user prompt or model text).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSpan {
    pub lane: TraceLane,
    pub phase: Cow<'static, str>,
    pub start_ns: u64,
    pub end_ns: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub flops: u64,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub items: u32,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Per-layer `[0..n_layers)` aggregation across the 5-tier MoE hierarchy & compute/IO lanes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerProfile {
    pub layer: u16,
    pub visits: u32,
    pub gpu_ns: u64,
    pub pcie_ns: u64,
    pub cpu_phase1a_ns: u64,
    pub nvme_wait_ns: u64,
    pub cpu_phase1b_ns: u64,
    pub sync_stall_ns: u64,
    pub vram_bank_a_hits: u64,
    pub vram_bank_b_hits: u64,
    pub gtt_tail_pcie_hits: u64,
    pub gtt_tail_cpu_hits: u64,
    pub ddr5_pcie_hits: u64,
    pub ddr5_cpu_hits: u64,
    pub nvme_cold_misses: u64,
    pub classlru_promotions: u64,
    pub pcie_bytes: u64,
    pub nvme0_bytes: u64,
    pub nvme1_bytes: u64,
}

/// Per-worker utilization captured from cache-line-padded `PinnedPool` counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoreUtilization {
    pub core_id: u8,
    pub busy_ns: u64,
    pub spin_idle_ns: u64,
    pub barrier_skew_ns: u64,
    pub parked_ns: u64,
    pub items_done: u64,
    pub est_bytes_read: u64,
}

/// Hard Goal-Contract attestation proving strongest model quants were preserved.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QuantIntegrityAttestation {
    pub arch: String,
    pub dense_vram_mb: usize,
    pub dense_q8_intact: bool,
    pub bank_a_mxfp4_experts: usize,
    pub bank_b_gpu_experts: usize,
    pub total_moe_experts: usize,
    pub screened_head_top512: bool,
    pub free_vram_mb: usize,
    pub vm_swap_kb: u64,
}

/// Speculative decoding (`DSpark` / `OASD-5` / `MTP`) profile for a trajectory.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeculativeProfile {
    pub decode_steps: u32,
    pub drafts_proposed: u64,
    pub drafts_pruned_oasd: u64,
    pub d5_unlocked: u64,
    pub drafts_accepted: u64,
    pub accepted_by_pos: [u64; 5],
}

/// Derived interval-union attribution for one `TraceLane`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentAttribution {
    pub lane: TraceLane,
    pub active_ms: f64,
    pub idle_ms: f64,
    pub utilization_pct: f64,
    pub overlapped_ms: f64,
    pub exposed_critical_ms: f64,
    pub exposed_critical_pct: f64,
    pub bytes_moved: u64,
    pub effective_gb_s: f64,
    #[serde(default)]
    pub flops: u64,
    #[serde(default)]
    pub effective_tflops: f64,
    pub sol_pct: f64,
}

/// Aggregated physical hardware telemetry from `SysfsSampler` over a trajectory's execution window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareSummary {
    pub sample_count: usize,
    pub avg_gpu_busy_pct: f64,
    pub peak_gpu_busy_pct: u8,
    pub avg_gpu_sclk_mhz: f64,
    pub avg_gpu_mclk_mhz: f64,
    pub avg_gpu_power_w: f64,
    pub peak_gpu_power_w: f32,
    pub avg_gpu_edge_temp_c: f64,
    pub avg_gpu_vram_temp_c: f64,
    pub avg_cpu_busy_pct: f64,
    pub avg_cpu_worker_busy_pct: f64,
    pub avg_nvme_read_mb_s: f64,
    pub peak_nvme_read_mb_s: f64,
    pub peak_vm_swap_kb: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckSeverity {
    Info,
    Medium,
    High,
    Critical,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckFinding {
    pub code: Cow<'static, str>,
    pub severity: BottleneckSeverity,
    pub lane: TraceLane,
    pub impact_ms: f64,
    pub impact_pct: f64,
    pub summary: String,
    pub code_anchor: Cow<'static, str>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectorySummary {
    pub id: String,
    pub tag: String,
    pub timestamp_ms: u64,
    pub model: String,
    pub arch: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub wall_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub moe_hit_rate: f64,
    pub draft_accept_rate: f64,
    pub critical_lane: TraceLane,
    pub top_bottleneck: Option<String>,
    pub quant_ok: bool,
    /// Percentage of wall time with >= 2 physical engines (GPU, PCIe, CPU AVX-512, NVMe) active in parallel.
    #[serde(default)]
    pub rig_concurrency_pct: f64,
    /// Mean number of simultaneously active physical engines across wall time (0.0..=4.0).
    #[serde(default)]
    pub mean_active_lanes: f64,
    /// Decode-window percentage of time with >= 2 physical engines active in parallel.
    #[serde(default)]
    pub decode_concurrency_pct: f64,
    /// Decode-window mean number of simultaneously active physical engines (0.0..=4.0).
    #[serde(default)]
    pub decode_mean_active_lanes: f64,
    /// True GPU kernel duty cycle (% of wall time executing GPU compute spans, excluding CPU/NVMe stalls).
    #[serde(default)]
    pub gpu_true_busy_pct: f64,
    /// Effective GDDR6 bandwidth across active GPU spans (GB/s).
    #[serde(default)]
    pub gpu_gddr_gb_s: f64,
    /// GDDR6 Speed-of-Light percentage against 640 GB/s physical ceiling.
    #[serde(default)]
    pub gpu_gddr_sol_pct: f64,
    /// Effective GPU compute throughput across active GPU spans (TFLOP/s).
    #[serde(default)]
    pub gpu_tflops: f64,
    /// Mean kernel-reported sysfs `gpu_busy_percent` during this request.
    #[serde(default)]
    pub hw_gpu_busy_pct: f64,
    /// Mean kernel-reported GPU board power draw (W) during this request.
    #[serde(default)]
    pub hw_gpu_power_w: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub summary: TrajectorySummary,
    pub trace_level: TraceLevel,
    pub quant: QuantIntegrityAttestation,
    pub speculative: SpeculativeProfile,
    pub components: Vec<ComponentAttribution>,
    pub bottlenecks: Vec<BottleneckFinding>,
    #[serde(default)]
    pub hw_summary: HardwareSummary,
    #[serde(default)]
    pub hw_samples: Vec<HardwareSample>,
    pub cores: Vec<CoreUtilization>,
    pub layers: Vec<LayerProfile>,
    pub spans: Vec<TraceSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerDelta {
    pub layer: u16,
    pub base_total_ms: f64,
    pub cand_total_ms: f64,
    pub delta_ms: f64,
    pub base_vram_hit_pct: f64,
    pub cand_vram_hit_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentDelta {
    pub lane: TraceLane,
    pub base_active_ms: f64,
    pub cand_active_ms: f64,
    pub delta_active_ms: f64,
    pub base_exposed_ms: f64,
    pub cand_exposed_ms: f64,
    pub delta_exposed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryDiff {
    pub baseline_id: String,
    pub candidate_id: String,
    pub wall_speedup_pct: f64,
    pub prefill_tok_s_delta_pct: f64,
    pub decode_tok_s_delta_pct: f64,
    pub moe_hit_rate_delta: f64,
    pub draft_accept_rate_delta: f64,
    pub quant_preserved: bool,
    pub bank_a_mxfp4_delta: i64,
    pub component_deltas: Vec<ComponentDelta>,
    pub top_improved_layers: Vec<LayerDelta>,
    pub top_regressed_layers: Vec<LayerDelta>,
}

const MAX_SPANS_PER_TRAJECTORY: usize = 32_768;

/// Mutable thread-local collector used on `"airig-engine-worker"` with zero lock contention.
pub struct TrajectoryCollector {
    pub id: String,
    pub tag: String,
    pub timestamp_ms: u64,
    pub t0_ns: u64,
    pub level: TraceLevel,
    pub model: String,
    pub arch: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub cur_step: Option<u32>,
    pub cur_layer: Option<u16>,
    pub quant: QuantIntegrityAttestation,
    pub speculative: SpeculativeProfile,
    pub hw_samples: Vec<HardwareSample>,
    pub cores: Vec<CoreUtilization>,
    pub layers: Vec<LayerProfile>,
    pub spans: Vec<TraceSpan>,
}

impl TrajectoryCollector {
    pub fn new(id: String, tag: String, model: String, arch: String, n_layers: usize) -> Self {
        let level = trace_level();
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(LayerProfile {
                layer: i as u16,
                ..LayerProfile::default()
            });
        }
        let span_cap = match level {
            TraceLevel::Off => 0,
            TraceLevel::StepSummary => 256,
            TraceLevel::LayerTimeline => 4096,
            TraceLevel::FullDetailed => 16384,
        };
        Self {
            id,
            tag,
            timestamp_ms: unix_now_ms(),
            t0_ns: mono_now_ns(),
            level,
            model,
            arch,
            prompt_tokens: 0,
            cached_tokens: 0,
            generated_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            cur_step: None,
            cur_layer: None,
            quant: QuantIntegrityAttestation::default(),
            speculative: SpeculativeProfile::default(),
            hw_samples: Vec::new(),
            cores: Vec::new(),
            layers,
            spans: Vec::with_capacity(span_cap),
        }
    }

    #[inline]
    pub fn rel_ns(&self, abs_ns: u64) -> u64 {
        abs_ns.saturating_sub(self.t0_ns)
    }

    #[inline]
    pub fn push_span_abs(
        &mut self,
        lane: TraceLane,
        phase: &'static str,
        start_abs_ns: u64,
        end_abs_ns: u64,
        layer: Option<u16>,
        bytes: u64,
        items: u32,
    ) {
        self.push_span_abs_full(lane, phase, start_abs_ns, end_abs_ns, layer, bytes, 0, items);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_span_abs_full(
        &mut self,
        lane: TraceLane,
        phase: &'static str,
        start_abs_ns: u64,
        end_abs_ns: u64,
        layer: Option<u16>,
        bytes: u64,
        flops: u64,
        items: u32,
    ) {
        if self.level == TraceLevel::Off || end_abs_ns <= start_abs_ns {
            return;
        }
        let dur_ns = end_abs_ns - start_abs_ns;
        let eff_layer = layer.or(self.cur_layer);
        if let Some(il) = eff_layer
            && (il as usize) < self.layers.len()
        {
            let lp = &mut self.layers[il as usize];
            match lane {
                TraceLane::GpuCompute => lp.gpu_ns = lp.gpu_ns.saturating_add(dur_ns),
                TraceLane::HostCore0 => {
                    if phase == "d2h_sync_stall" || phase == "step_end_sync" {
                        lp.sync_stall_ns = lp.sync_stall_ns.saturating_add(dur_ns);
                    }
                }
                TraceLane::PcieSdma => {
                    if phase == "d2h_sync_stall" || phase == "step_end_sync" {
                        lp.sync_stall_ns = lp.sync_stall_ns.saturating_add(dur_ns);
                    } else {
                        lp.pcie_ns = lp.pcie_ns.saturating_add(dur_ns);
                        lp.pcie_bytes = lp.pcie_bytes.saturating_add(bytes);
                    }
                }
                TraceLane::CpuAvx512 => {
                    if phase == "cpu_moe_phase1b_cold" {
                        lp.cpu_phase1b_ns = lp.cpu_phase1b_ns.saturating_add(dur_ns);
                    } else {
                        lp.cpu_phase1a_ns = lp.cpu_phase1a_ns.saturating_add(dur_ns);
                    }
                }
                TraceLane::NvmeIo => {
                    if phase == "cpu_moe_wait_cold_nvme" {
                        lp.nvme_wait_ns = lp.nvme_wait_ns.saturating_add(dur_ns);
                    } else if phase == "nvme0_direct_read" {
                        lp.nvme0_bytes = lp.nvme0_bytes.saturating_add(bytes);
                    } else if phase == "nvme1_direct_read" {
                        lp.nvme1_bytes = lp.nvme1_bytes.saturating_add(bytes);
                    }
                }
                _ => {}
            }
        }

        // At StepSummary level, keep only coarse step/request spans so vec stays tiny (<256 spans).
        if self.level == TraceLevel::StepSummary && eff_layer.is_some() {
            return;
        }
        if self.spans.len() < MAX_SPANS_PER_TRAJECTORY {
            self.spans.push(TraceSpan {
                lane,
                phase: Cow::Borrowed(phase),
                start_ns: self.rel_ns(start_abs_ns),
                end_ns: self.rel_ns(end_abs_ns),
                layer: eff_layer,
                step: self.cur_step,
                bytes,
                flops,
                items,
            });
        }
    }
}

thread_local! {
    static ACTIVE_COLLECTOR: RefCell<Option<TrajectoryCollector>> = const { RefCell::new(None) };
}

pub struct ActiveTrajectoryGuard {
    prev: Option<TrajectoryCollector>,
}

impl ActiveTrajectoryGuard {
    pub fn start(collector: TrajectoryCollector) -> Self {
        let prev = ACTIVE_COLLECTOR.with(|cell| cell.borrow_mut().replace(collector));
        Self { prev }
    }

    pub fn finish(mut self) -> Option<TrajectoryRecord> {
        let finished = ACTIVE_COLLECTOR.with(|cell| {
            let mut slot = cell.borrow_mut();
            let cur = slot.take();
            *slot = self.prev.take();
            cur
        });
        finished.and_then(|c| {
            if c.level == TraceLevel::Off {
                None
            } else {
                Some(analyze_trajectory(c))
            }
        })
    }
}

impl Drop for ActiveTrajectoryGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            ACTIVE_COLLECTOR.with(|cell| {
                *cell.borrow_mut() = Some(prev);
            });
        }
    }
}

pub fn swap_active_collector(
    next: Option<TrajectoryCollector>,
) -> Option<TrajectoryCollector> {
    ACTIVE_COLLECTOR.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), next))
}

#[inline]
pub fn with_active_collector<F: FnOnce(&mut TrajectoryCollector)>(f: F) {
    if !trace_enabled() {
        return;
    }
    ACTIVE_COLLECTOR.with(|cell| {
        if let Some(ref mut c) = *cell.borrow_mut() {
            f(c);
        }
    });
}

#[inline]
pub fn set_current_step_and_layer(step: Option<u32>, layer: Option<u16>) {
    with_active_collector(|c| {
        if let Some(s) = step {
            c.cur_step = Some(s);
        }
        c.cur_layer = layer;
        if let Some(il) = layer
            && (il as usize) < c.layers.len()
        {
            c.layers[il as usize].visits = c.layers[il as usize].visits.saturating_add(1);
        }
    });
}

#[inline]
pub fn record_span_abs(
    lane: TraceLane,
    phase: &'static str,
    start_abs_ns: u64,
    end_abs_ns: u64,
    layer: Option<u16>,
    bytes: u64,
    items: u32,
) {
    with_active_collector(|c| {
        c.push_span_abs(lane, phase, start_abs_ns, end_abs_ns, layer, bytes, items);
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn record_span_abs_flops(
    lane: TraceLane,
    phase: &'static str,
    start_abs_ns: u64,
    end_abs_ns: u64,
    layer: Option<u16>,
    bytes: u64,
    flops: u64,
    items: u32,
) {
    with_active_collector(|c| {
        c.push_span_abs_full(
            lane,
            phase,
            start_abs_ns,
            end_abs_ns,
            layer,
            bytes,
            flops,
            items,
        );
    });
}

/// Zero-overhead RAII host span timer when tracing is enabled.
pub struct SpanGuard {
    lane: TraceLane,
    phase: &'static str,
    start_ns: u64,
    layer: Option<u16>,
    bytes: u64,
    items: u32,
    enabled: bool,
}

impl SpanGuard {
    #[inline]
    pub fn enter(lane: TraceLane, phase: &'static str, layer: Option<u16>) -> Self {
        let enabled = trace_enabled();
        Self {
            lane,
            phase,
            start_ns: if enabled { mono_now_ns() } else { 0 },
            layer,
            bytes: 0,
            items: 0,
            enabled,
        }
    }

    #[inline]
    pub fn add_work(&mut self, bytes: u64, items: u32) {
        self.bytes = self.bytes.saturating_add(bytes);
        self.items = self.items.saturating_add(items);
    }
}

impl Drop for SpanGuard {
    #[inline]
    fn drop(&mut self) {
        if self.enabled {
            let end_ns = mono_now_ns();
            record_span_abs(
                self.lane,
                self.phase,
                self.start_ns,
                end_ns,
                self.layer,
                self.bytes,
                self.items,
            );
        }
    }
}
