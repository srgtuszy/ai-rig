use crate::unix_now_ms;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuSample {
    pub card_name: String,
    pub busy_pct: u8,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub gtt_used_mb: u64,
    pub gtt_total_mb: u64,
    pub sclk_mhz: u32,
    pub mclk_mhz: u32,
    pub power_w: f32,
    pub edge_temp_c: f32,
    pub vram_temp_c: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoreSample {
    pub core_id: u8,
    pub busy_pct: f32,
    pub irq_pct: f32,
    pub iowait_pct: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemSample {
    pub mem_total_mb: u64,
    pub mem_available_mb: u64,
    pub swap_used_mb: u64,
    pub proc_rss_mb: u64,
    pub proc_swap_kb: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NvmeSample {
    pub dev: String,
    pub read_mb_s: f64,
    pub write_mb_s: f64,
    pub read_iops: f64,
    pub in_flight: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareSample {
    pub timestamp_ms: u64,
    pub gpu: GpuSample,
    pub cores: Vec<CoreSample>,
    pub mem: MemSample,
    pub nvme: Vec<NvmeSample>,
}

#[derive(Clone, Copy, Default)]
struct RawCpuJiffies {
    user: u64,
    nice: u64,
    system: u64,
    idle: u64,
    iowait: u64,
    irq: u64,
    softirq: u64,
    steal: u64,
}

impl RawCpuJiffies {
    fn total(self) -> u64 {
        self.user
            + self.nice
            + self.system
            + self.idle
            + self.iowait
            + self.irq
            + self.softirq
            + self.steal
    }
}

#[derive(Clone, Default)]
struct RawDiskStat {
    dev: String,
    reads_completed: u64,
    sectors_read: u64,
    sectors_written: u64,
    in_flight: u64,
}

/// Pure-Rust `< 0.1 ms` sysfs/proc hardware telemetry reader (never spawns `amd-smi` subprocesses).
pub struct SysfsSampler {
    gpu_dev_dir: Option<PathBuf>,
    gpu_hwmon_dir: Option<PathBuf>,
    card_name: String,
    prev_cpu: Vec<RawCpuJiffies>,
    prev_disks: Vec<RawDiskStat>,
    prev_instant: Option<Instant>,
}

fn read_u64_trimmed(p: &Path) -> Option<u64> {
    fs::read_to_string(p).ok()?.trim().parse::<u64>().ok()
}

fn discover_discrete_amd_gpu() -> (Option<PathBuf>, Option<PathBuf>, String) {
    let drm = Path::new("/sys/class/drm");
    let Ok(entries) = fs::read_dir(drm) else {
        return (None, None, "none".to_owned());
    };
    let mut best_dir: Option<PathBuf> = None;
    let mut best_vram = 0u64;
    let mut best_name = String::from("AMD Radeon GPU");

    for ent in entries.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.starts_with("card") || s.contains('-') {
            continue;
        }
        let dev = ent.path().join("device");
        let vendor = fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        if !vendor.trim().eq_ignore_ascii_case("0x1002") {
            continue;
        }
        let vram_tot = read_u64_trimmed(&dev.join("mem_info_vram_total")).unwrap_or(0);
        if vram_tot > best_vram {
            best_vram = vram_tot;
            best_name = fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|x| x.trim().to_owned())
                .filter(|x| !x.is_empty())
                .unwrap_or_else(|| format!("AMD RDNA4 ({s})"));
            best_dir = Some(dev);
        }
    }

    let hwmon = best_dir.as_ref().and_then(|d| {
        let hm_root = d.join("hwmon");
        fs::read_dir(hm_root)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.is_dir())
    });

    (best_dir, hwmon, best_name)
}

fn parse_proc_stat() -> Vec<RawCpuJiffies> {
    let Ok(txt) = fs::read_to_string("/proc/stat") else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(16);
    for line in txt.lines() {
        if !line.starts_with("cpu") || line.starts_with("cpu ") {
            continue;
        }
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else {
            continue;
        };
        if !tag[3..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let nums: Vec<u64> = it.take(8).filter_map(|x| x.parse::<u64>().ok()).collect();
        if nums.len() >= 7 {
            out.push(RawCpuJiffies {
                user: nums[0],
                nice: nums[1],
                system: nums[2],
                idle: nums[3],
                iowait: nums[4],
                irq: nums[5],
                softirq: nums[6],
                steal: *nums.get(7).unwrap_or(&0),
            });
        }
    }
    out
}

fn parse_nvme_diskstats() -> Vec<RawDiskStat> {
    let Ok(txt) = fs::read_to_string("/proc/diskstats") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in txt.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 14 {
            continue;
        }
        let dev = cols[2];
        // Match whole NVMe namespaces like `nvme0n1`, `nvme1n1` (exclude partitions `p1`, `p2`).
        if dev.starts_with("nvme") && dev.contains('n') && !dev.contains('p') {
            out.push(RawDiskStat {
                dev: dev.to_owned(),
                reads_completed: cols[3].parse().unwrap_or(0),
                sectors_read: cols[5].parse().unwrap_or(0),
                sectors_written: cols[9].parse().unwrap_or(0),
                in_flight: cols[11].parse().unwrap_or(0),
            });
        }
    }
    out
}

pub fn read_self_vm_swap_kb() -> u64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmSwap:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}

impl Default for SysfsSampler {
    fn default() -> Self {
        Self::new()
    }
}

impl SysfsSampler {
    pub fn new() -> Self {
        let (gpu_dev_dir, gpu_hwmon_dir, card_name) = discover_discrete_amd_gpu();
        let prev_cpu = parse_proc_stat();
        let prev_disks = parse_nvme_diskstats();
        Self {
            gpu_dev_dir,
            gpu_hwmon_dir,
            card_name,
            prev_cpu,
            prev_disks,
            prev_instant: Some(Instant::now()),
        }
    }

    pub fn sample(&mut self) -> HardwareSample {
        let now = Instant::now();
        let dt_s = self
            .prev_instant
            .map(|p| now.duration_since(p).as_secs_f64().max(1e-3))
            .unwrap_or(0.2);
        self.prev_instant = Some(now);

        // 1. GPU via /sys/class/drm/card*/device
        let mut gpu = GpuSample {
            card_name: self.card_name.clone(),
            ..GpuSample::default()
        };
        if let Some(ref dev) = self.gpu_dev_dir {
            gpu.busy_pct = read_u64_trimmed(&dev.join("gpu_busy_percent")).unwrap_or(0) as u8;
            gpu.vram_used_mb =
                read_u64_trimmed(&dev.join("mem_info_vram_used")).unwrap_or(0) / (1024 * 1024);
            gpu.vram_total_mb =
                read_u64_trimmed(&dev.join("mem_info_vram_total")).unwrap_or(0) / (1024 * 1024);
            gpu.gtt_used_mb =
                read_u64_trimmed(&dev.join("mem_info_gtt_used")).unwrap_or(0) / (1024 * 1024);
            gpu.gtt_total_mb =
                read_u64_trimmed(&dev.join("mem_info_gtt_total")).unwrap_or(0) / (1024 * 1024);
        }
        if let Some(ref hm) = self.gpu_hwmon_dir {
            gpu.sclk_mhz =
                (read_u64_trimmed(&hm.join("freq1_input")).unwrap_or(0) / 1_000_000) as u32;
            gpu.mclk_mhz =
                (read_u64_trimmed(&hm.join("freq2_input")).unwrap_or(0) / 1_000_000) as u32;
            let uw = read_u64_trimmed(&hm.join("power1_average"))
                .or_else(|| read_u64_trimmed(&hm.join("power1_input")))
                .unwrap_or(0);
            gpu.power_w = (uw as f32) / 1_000_000.0;
            gpu.edge_temp_c =
                (read_u64_trimmed(&hm.join("temp1_input")).unwrap_or(0) as f32) / 1000.0;
            gpu.vram_temp_c =
                (read_u64_trimmed(&hm.join("temp3_input")).unwrap_or(0) as f32) / 1000.0;
        }

        // 2. Per-core CPU deltas
        let cur_cpu = parse_proc_stat();
        let mut cores = Vec::with_capacity(cur_cpu.len());
        for (idx, cur) in cur_cpu.iter().enumerate() {
            let prev = self.prev_cpu.get(idx).copied().unwrap_or(*cur);
            let dtot = cur.total().saturating_sub(prev.total());
            if dtot == 0 {
                cores.push(CoreSample {
                    core_id: idx as u8,
                    ..CoreSample::default()
                });
            } else {
                let didle = cur.idle.saturating_sub(prev.idle);
                let diow = cur.iowait.saturating_sub(prev.iowait);
                let dirq = cur
                    .irq
                    .saturating_sub(prev.irq)
                    .saturating_add(cur.softirq.saturating_sub(prev.softirq));
                let dbusy = dtot.saturating_sub(didle.saturating_add(diow));
                cores.push(CoreSample {
                    core_id: idx as u8,
                    busy_pct: ((dbusy as f32 / dtot as f32) * 100.0).clamp(0.0, 100.0),
                    irq_pct: ((dirq as f32 / dtot as f32) * 100.0).clamp(0.0, 100.0),
                    iowait_pct: ((diow as f32 / dtot as f32) * 100.0).clamp(0.0, 100.0),
                });
            }
        }
        self.prev_cpu = cur_cpu;

        // 3. Memory & VmSwap
        let mut mem = MemSample::default();
        if let Ok(mtxt) = fs::read_to_string("/proc/meminfo") {
            let mut swap_tot_kb = 0u64;
            let mut swap_free_kb = 0u64;
            for line in mtxt.lines() {
                if let Some(r) = line.strip_prefix("MemTotal:") {
                    mem.mem_total_mb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
                            / 1024;
                } else if let Some(r) = line.strip_prefix("MemAvailable:") {
                    mem.mem_available_mb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
                            / 1024;
                } else if let Some(r) = line.strip_prefix("SwapTotal:") {
                    swap_tot_kb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                } else if let Some(r) = line.strip_prefix("SwapFree:") {
                    swap_free_kb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                }
            }
            mem.swap_used_mb = swap_tot_kb.saturating_sub(swap_free_kb) / 1024;
        }
        if let Ok(stxt) = fs::read_to_string("/proc/self/status") {
            for line in stxt.lines() {
                if let Some(r) = line.strip_prefix("VmRSS:") {
                    mem.proc_rss_mb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
                            / 1024;
                } else if let Some(r) = line.strip_prefix("VmSwap:") {
                    mem.proc_swap_kb =
                        r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                }
            }
        }

        // 4. Dual-NVMe deltas
        let cur_disks = parse_nvme_diskstats();
        let mut nvme = Vec::with_capacity(cur_disks.len());
        for cur in &cur_disks {
            let prev = self.prev_disks.iter().find(|p| p.dev == cur.dev);
            let d_rsec = prev.map_or(0, |p| cur.sectors_read.saturating_sub(p.sectors_read));
            let d_wsec = prev.map_or(0, |p| cur.sectors_written.saturating_sub(p.sectors_written));
            let d_rio = prev.map_or(0, |p| cur.reads_completed.saturating_sub(p.reads_completed));
            nvme.push(NvmeSample {
                dev: cur.dev.clone(),
                read_mb_s: ((d_rsec as f64) * 512.0) / (1024.0 * 1024.0 * dt_s),
                write_mb_s: ((d_wsec as f64) * 512.0) / (1024.0 * 1024.0 * dt_s),
                read_iops: (d_rio as f64) / dt_s,
                in_flight: cur.in_flight,
            });
        }
        self.prev_disks = cur_disks;

        HardwareSample {
            timestamp_ms: unix_now_ms(),
            gpu,
            cores,
            mem,
            nvme,
        }
    }
}
