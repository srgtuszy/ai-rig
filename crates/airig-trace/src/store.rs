use crate::{
    HardwareSample, TrajectoryDiff, TrajectoryRecord, TrajectorySummary, compare_trajectories,
    unix_now_ms,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

const MAX_RAM_TRAJECTORIES: usize = 64;
const MAX_RAM_HW_SAMPLES: usize = 3600; // ~6 min at 100ms
const MAX_RAM_EVENTS: usize = 512;
const DEFAULT_TRAJ_DISK_CAP_MB: u64 = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub kind: Cow<'static, str>,
    pub session_id: Option<String>,
    pub detail: Value,
}

struct StoreInner {
    next_event_seq: u64,
    last_request_ms: u64,
    trajectories: VecDeque<TrajectoryRecord>,
    hw_samples: VecDeque<HardwareSample>,
    events: VecDeque<EngineEvent>,
}

pub struct TrajectoryStore {
    dir: PathBuf,
    max_disk_bytes: u64,
    inner: RwLock<StoreInner>,
}

fn default_trajectories_dir() -> PathBuf {
    if let Ok(d) = std::env::var("AIRIG_TRAJECTORY_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d);
    }
    let cache_base = std::env::var("AIRIG_CACHE_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
            PathBuf::from(home).join(".cache").join("ai-rig")
        });
    cache_base.join("trajectories")
}

impl Default for TrajectoryStore {
    fn default() -> Self {
        Self::new(default_trajectories_dir())
    }
}

impl TrajectoryStore {
    pub fn new(dir: PathBuf) -> Self {
        let cap_mb = std::env::var("AIRIG_TRAJECTORY_DISK_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_TRAJ_DISK_CAP_MB);
        let max_disk_bytes = cap_mb.saturating_mul(1024 * 1024);
        if max_disk_bytes > 0 {
            let _ = fs::create_dir_all(&dir);
        }
        Self {
            dir,
            max_disk_bytes,
            inner: RwLock::new(StoreInner {
                next_event_seq: 1,
                last_request_ms: 0,
                trajectories: VecDeque::with_capacity(MAX_RAM_TRAJECTORIES),
                hw_samples: VecDeque::with_capacity(MAX_RAM_HW_SAMPLES),
                events: VecDeque::with_capacity(MAX_RAM_EVENTS),
            }),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn mark_request_activity(&self) {
        if let Ok(mut g) = self.inner.write() {
            g.last_request_ms = unix_now_ms();
        }
    }

    pub fn last_request_ms(&self) -> u64 {
        self.inner.read().map(|g| g.last_request_ms).unwrap_or(0)
    }

    pub fn push_event(&self, kind: &'static str, session_id: Option<String>, detail: Value) -> EngineEvent {
        let mut g = self.inner.write().unwrap();
        let ev = EngineEvent {
            seq: g.next_event_seq,
            timestamp_ms: unix_now_ms(),
            kind: Cow::Borrowed(kind),
            session_id,
            detail,
        };
        g.next_event_seq += 1;
        if g.events.len() >= MAX_RAM_EVENTS {
            g.events.pop_front();
        }
        g.events.push_back(ev.clone());
        ev
    }

    pub fn push_hw_sample(&self, sample: HardwareSample) {
        if let Ok(mut g) = self.inner.write() {
            if g.hw_samples.len() >= MAX_RAM_HW_SAMPLES {
                g.hw_samples.pop_front();
            }
            g.hw_samples.push_back(sample);
        }
    }

    pub fn latest_hw_sample(&self) -> Option<HardwareSample> {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.hw_samples.back().cloned())
    }

    pub fn recent_hw_samples(&self, limit: usize) -> Vec<HardwareSample> {
        let Ok(g) = self.inner.read() else {
            return Vec::new();
        };
        let n = g.hw_samples.len();
        let skip = n.saturating_sub(limit);
        g.hw_samples.iter().skip(skip).cloned().collect()
    }

    /// Return `SysfsSampler` hardware snapshots covering `[start_ms, end_ms]` (padded by +/-250 ms
    /// so short requests capture bracketing samples). Falls back to the latest snapshot within 2 s.
    pub fn hw_samples_in_window(
        &self,
        start_ms: u64,
        end_ms: u64,
        max_samples: usize,
    ) -> Vec<HardwareSample> {
        let Ok(g) = self.inner.read() else {
            return Vec::new();
        };
        if g.hw_samples.is_empty() || max_samples == 0 {
            return Vec::new();
        }
        let lo = start_ms.saturating_sub(250);
        let hi = end_ms.max(start_ms).saturating_add(250);
        let mut matched: Vec<HardwareSample> = g
            .hw_samples
            .iter()
            .filter(|s| s.timestamp_ms >= lo && s.timestamp_ms <= hi)
            .cloned()
            .collect();
        if matched.is_empty()
            && let Some(last) = g.hw_samples.back()
            && end_ms.abs_diff(last.timestamp_ms) <= 2_000
        {
            matched.push(last.clone());
        }
        if matched.len() > max_samples {
            // Downsample evenly so long trajectories stay compact on disk.
            let step = (matched.len() as f64) / (max_samples as f64);
            let mut sampled = Vec::with_capacity(max_samples);
            for i in 0..max_samples {
                let idx = ((i as f64) * step) as usize;
                sampled.push(matched[idx.min(matched.len() - 1)].clone());
            }
            matched = sampled;
        }
        matched
    }

    pub fn recent_events_since(&self, after_seq: u64, limit: usize) -> Vec<EngineEvent> {
        let Ok(g) = self.inner.read() else {
            return Vec::new();
        };
        let filtered: Vec<EngineEvent> = g
            .events
            .iter()
            .filter(|e| e.seq > after_seq)
            .cloned()
            .collect();
        let skip = filtered.len().saturating_sub(limit);
        filtered.into_iter().skip(skip).collect()
    }

    pub fn record_trajectory(&self, rec: TrajectoryRecord) {
        if self.max_disk_bytes > 0 {
            let _ = self.persist_to_disk(&rec);
        }
        let mut g = self.inner.write().unwrap();
        g.last_request_ms = unix_now_ms();
        if g.trajectories.len() >= MAX_RAM_TRAJECTORIES {
            g.trajectories.pop_front();
        }
        g.trajectories.push_back(rec);
    }

    pub fn list_summaries(&self, limit: usize, tag_filter: Option<&str>) -> Vec<TrajectorySummary> {
        let mut out = Vec::new();
        let mut seen = ahash::AHashSet::new();
        if let Ok(g) = self.inner.read() {
            for r in g.trajectories.iter().rev() {
                if let Some(tf) = tag_filter
                    && !tf.is_empty()
                    && r.summary.tag != tf
                {
                    continue;
                }
                seen.insert(r.summary.id.clone());
                out.push(r.summary.clone());
                if out.len() >= limit {
                    return out;
                }
            }
        }
        // Supplement from disk index.jsonl if requested limit exceeds in-RAM ring
        let idx_path = self.dir.join("index.jsonl");
        if out.len() < limit
            && let Ok(txt) = fs::read_to_string(idx_path)
        {
            for line in txt.lines().rev() {
                if out.len() >= limit {
                    break;
                }
                if let Ok(sum) = serde_json::from_str::<TrajectorySummary>(line) {
                    if seen.contains(&sum.id) {
                        continue;
                    }
                    if let Some(tf) = tag_filter
                        && !tf.is_empty()
                        && sum.tag != tf
                    {
                        continue;
                    }
                    seen.insert(sum.id.clone());
                    out.push(sum);
                }
            }
        }
        out
    }

    pub fn get_trajectory(&self, id: &str) -> Option<TrajectoryRecord> {
        if let Ok(g) = self.inner.read()
            && let Some(r) = g.trajectories.iter().find(|r| r.summary.id == id)
        {
            return Some(r.clone());
        }
        // Safe filename check before disk lookup
        if id.is_empty()
            || id.len() > 96
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return None;
        }
        let p = self.dir.join(format!("{id}.json"));
        let bytes = fs::read(p).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    pub fn compare(&self, base_id: &str, cand_id: &str) -> Option<TrajectoryDiff> {
        let b = self.get_trajectory(base_id)?;
        let c = self.get_trajectory(cand_id)?;
        Some(compare_trajectories(&b, &c))
    }

    /// Anonymized text-free daytime workload shape summary (EvoInfer workload-capture pattern).
    pub fn summarize_workload_shapes(&self, limit: usize) -> Value {
        let list = self.list_summaries(limit, None);
        if list.is_empty() {
            return serde_json::json!({
                "sample_count": 0,
                "mean_prompt_tokens": 0,
                "p95_prompt_tokens": 0,
                "mean_cached_ratio": 0.0,
                "mean_generated_tokens": 0,
                "mean_decode_tok_s": 0.0,
                "top_bottlenecks": {}
            });
        }
        let n = list.len();
        let mut prompts: Vec<usize> = list.iter().map(|s| s.prompt_tokens).collect();
        prompts.sort_unstable();
        let p95_idx = ((n * 95) / 100).min(n - 1);
        let sum_prompt: usize = list.iter().map(|s| s.prompt_tokens).sum();
        let sum_cached: usize = list.iter().map(|s| s.cached_tokens).sum();
        let sum_gen: usize = list.iter().map(|s| s.generated_tokens).sum();
        let sum_dec: f64 = list.iter().map(|s| s.decode_tok_s).sum();
        let mut bmap: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for s in &list {
            if let Some(ref b) = s.top_bottleneck {
                *bmap.entry(b.clone()).or_insert(0) += 1;
            }
        }
        serde_json::json!({
            "sample_count": n,
            "mean_prompt_tokens": sum_prompt / n,
            "p95_prompt_tokens": prompts[p95_idx],
            "mean_cached_ratio": if sum_prompt > 0 { sum_cached as f64 / sum_prompt as f64 } else { 0.0 },
            "mean_generated_tokens": sum_gen / n,
            "mean_decode_tok_s": sum_dec / (n as f64),
            "top_bottlenecks": bmap,
        })
    }

    fn persist_to_disk(&self, rec: &TrajectoryRecord) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let file_path = self.dir.join(format!("{}.json", rec.summary.id));
        let tmp_path = self.dir.join(format!(".{}.json.tmp", rec.summary.id));
        let bytes = serde_json::to_vec(rec)?;
        fs::write(&tmp_path, &bytes)?;
        fs::rename(&tmp_path, &file_path)?;

        let idx_path = self.dir.join("index.jsonl");
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(idx_path)
            && let Ok(line) = serde_json::to_string(&rec.summary)
        {
            let _ = writeln!(f, "{line}");
        }
        self.enforce_disk_budget();
        Ok(())
    }

    fn enforce_disk_budget(&self) {
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files = Vec::new();
        let mut total = 0u64;
        for ent in rd.flatten() {
            let p = ent.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".json") {
                continue;
            }
            if let Ok(meta) = ent.metadata() {
                let len = meta.len();
                let mtime = meta.modified().ok();
                total = total.saturating_add(len);
                files.push((p, len, mtime));
            }
        }
        if total <= self.max_disk_bytes {
            return;
        }
        files.sort_by_key(|(_, _, m)| *m);
        for (p, len, _) in files {
            if total <= self.max_disk_bytes {
                break;
            }
            if fs::remove_file(p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}
