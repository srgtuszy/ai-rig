use serde_json::{Value, json};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct GpuLeaseTicket {
    pub ticket_id: String,
    pub holder_pid: u32,
    pub acquired_at_ms: u64,
    pub purpose: String,
    pub lock_path: PathBuf,
    released: bool,
}

impl GpuLeaseTicket {
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let Ok(raw) = fs::read_to_string(&self.lock_path)
            && let Ok(cur) = serde_json::from_str::<Value>(&raw)
        {
            if cur.get("ticketId").and_then(Value::as_str) == Some(self.ticket_id.as_str()) {
                let _ = fs::remove_file(&self.lock_path);
            }
            return;
        }
        let _ = fs::remove_file(&self.lock_path);
    }
}

impl Drop for GpuLeaseTicket {
    fn drop(&mut self) {
        self.release();
    }
}

fn is_pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    // Safety: signal 0 performs existence/permission check without sending a signal.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

pub async fn acquire_gpu_lease(
    purpose: &str,
    lock_path_override: Option<&Path>,
    timeout: Duration,
) -> Result<GpuLeaseTicket, String> {
    let lock_path = lock_path_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::temp_dir().join("airig-gpu0.lease.json"));
    let deadline = Instant::now() + timeout;
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let rnd: u32 = rand::random();
    let ticket_id = format!("gpu0-{now_ms}-{rnd:06x}");
    let my_pid = std::process::id();

    while Instant::now() < deadline {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let payload = json!({
                    "ticketId": ticket_id,
                    "holderPid": my_pid,
                    "acquiredAtMs": now_ms,
                    "purpose": purpose,
                });
                let _ = f.write_all(payload.to_string().as_bytes());
                return Ok(GpuLeaseTicket {
                    ticket_id,
                    holder_pid: my_pid,
                    acquired_at_ms: now_ms,
                    purpose: purpose.to_owned(),
                    lock_path,
                    released: false,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if let Ok(raw) = fs::read_to_string(&lock_path)
                    && let Ok(existing) = serde_json::from_str::<Value>(&raw)
                    && let Some(hpid) = existing.get("holderPid").and_then(Value::as_i64)
                    && !is_pid_alive(hpid as i32)
                {
                    let _ = fs::remove_file(&lock_path);
                    continue;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            Err(e) => {
                return Err(format!(
                    "open GPU lease lock {}: {e}",
                    lock_path.display()
                ));
            }
        }
    }
    Err(format!(
        "Timed out waiting for exclusive GPU-0 hardware lease ({})",
        lock_path.display()
    ))
}

#[derive(Debug, Clone, Copy)]
pub struct GpuVramAndThermal {
    pub used_vram_mb: u64,
    pub edge_temp_c: f64,
    pub vram_temp_c: f64,
}

pub fn query_amd_smi_vram_used_mb() -> GpuVramAndThermal {
    if let Ok(rd) = fs::read_dir("/sys/class/drm") {
        let mut best_dev: Option<PathBuf> = None;
        let mut best_tot = 0u64;
        for ent in rd.flatten() {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if !s.starts_with("card") || !s[4..].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let dev = ent.path().join("device");
            let vendor = fs::read_to_string(dev.join("vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if vendor != "0x1002" {
                continue;
            }
            let tot = fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0);
            if tot > best_tot {
                best_tot = tot;
                best_dev = Some(dev);
            }
        }
        if let Some(dev) = best_dev
            && let Ok(used_str) = fs::read_to_string(dev.join("mem_info_vram_used"))
            && let Ok(used_bytes) = used_str.trim().parse::<u64>()
        {
            let mut edge_temp_c = 0.0;
            let mut vram_temp_c = 0.0;
            if let Ok(hm_rd) = fs::read_dir(dev.join("hwmon"))
                && let Some(hm_ent) = hm_rd.flatten().next()
            {
                let hm_dir = hm_ent.path();
                if let Ok(t1) = fs::read_to_string(hm_dir.join("temp1_input"))
                    && let Ok(v) = t1.trim().parse::<f64>()
                {
                    edge_temp_c = v / 1000.0;
                }
                if let Ok(t3) = fs::read_to_string(hm_dir.join("temp3_input"))
                    && let Ok(v) = t3.trim().parse::<f64>()
                {
                    vram_temp_c = v / 1000.0;
                }
            }
            return GpuVramAndThermal {
                used_vram_mb: (used_bytes + 524_288) / (1024 * 1024),
                edge_temp_c,
                vram_temp_c,
            };
        }
    }

    if let Ok(out) = Command::new("amd-smi")
        .args(["metric", "-g", "0", "--json"])
        .output()
        && out.status.success()
        && let Ok(parsed) = serde_json::from_slice::<Value>(&out.stdout)
    {
        let g0 = parsed.pointer("/gpu_data/0");
        let used = g0
            .and_then(|g| g.pointer("/mem_usage/used_vram/value"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let edge = g0
            .and_then(|g| g.pointer("/temperature/edge/value"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let mem_t = g0
            .and_then(|g| g.pointer("/temperature/mem/value"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        return GpuVramAndThermal {
            used_vram_mb: used,
            edge_temp_c: edge,
            vram_temp_c: mem_t,
        };
    }

    GpuVramAndThermal {
        used_vram_mb: 0,
        edge_temp_c: 0.0,
        vram_temp_c: 0.0,
    }
}
