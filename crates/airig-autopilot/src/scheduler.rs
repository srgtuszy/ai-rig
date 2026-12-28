use crate::gates::BenchTrialMetrics;
use crate::goals::{AutopilotGoalsConfig, load_goals_config};
use crate::learning_runner::{KnowledgeConsolidationReport, run_knowledge_consolidation};
use crate::loop_runner::{AutopilotEvent, run_autopilot_iteration};
use crate::model_scout::run_advisory_model_scout_scan;
use airig_intel::knowledge::ExperimentRecord;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

pub fn parse_hh_mm_to_minutes(hhmm: &str) -> u32 {
    let mut parts = hhmm.split(':');
    let h = parts
        .next()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let m = parts
        .next()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    (h * 60 + m).min(1439)
}

pub fn is_within_local_window_minutes(cur_minutes: u32, start_hhmm: &str, end_hhmm: &str) -> bool {
    let start = parse_hh_mm_to_minutes(start_hhmm);
    let end = parse_hh_mm_to_minutes(end_hhmm);
    if start == end {
        return false;
    }
    if start < end {
        cur_minutes >= start && cur_minutes < end
    } else {
        cur_minutes >= start || cur_minutes < end
    }
}

pub fn local_date_and_minutes_now() -> (String, u32) {
    // Use libc::localtime_r for exact host local timezone matching systemd/cron
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&secs, &mut tm);
    }
    let year = tm.tm_year + 1900;
    let month = tm.tm_mon + 1;
    let day = tm.tm_mday;
    let mins = (tm.tm_hour.max(0) as u32) * 60 + (tm.tm_min.max(0) as u32);
    (format!("{year:04}-{month:02}-{day:02}"), mins.min(1439))
}

pub fn write_nightly_report(
    repo_root: &Path,
    date_key: &str,
    records: &[ExperimentRecord],
) -> Result<PathBuf, String> {
    let dir = repo_root.join("knowledge/nightly_reports");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let out_path = dir.join(format!("{date_key}.md"));

    let promoted_cnt = records
        .iter()
        .filter(|r| r.verdict == "PROMOTED" || r.verdict == "STAGED")
        .count();
    let mut lines = vec![
        format!("# AI-Rig Nightly Self-Improvement Digest — {date_key}"),
        String::new(),
        format!("- **Total Experiments Run**: {}", records.len()),
        format!("- **Promoted / Staged**: {promoted_cnt}"),
        format!("- **Rejected by Gates**: {}", records.len() - promoted_cnt),
        String::new(),
        "## Experiment Summary".into(),
        String::new(),
        "| ID | Category | Verdict | Hypothesis | Lesson |".into(),
        "| :--- | :--- | :--- | :--- | :--- |".into(),
    ];
    for r in records {
        let hyp = r.hypothesis.replace('|', "\\|");
        let les: String = r
            .lesson
            .replace('|', "\\|")
            .chars()
            .take(180)
            .collect();
        lines.push(format!(
            "| `{}` | `{}` | **{}** | {hyp} | {les} |",
            r.id, r.category, r.verdict
        ));
    }
    lines.push(String::new());
    fs::write(&out_path, lines.join("\n")).map_err(|e| e.to_string())?;
    Ok(out_path)
}

pub fn is_server_idle_for_autopilot(
    active_decode_slots: usize,
    last_request_ms: u64,
    now_ms: u64,
    min_idle_minutes: u64,
    last_autopilot_finish_ms: u64,
    self_traffic_grace_ms: u64,
) -> bool {
    if active_decode_slots > 0 {
        return false;
    }
    if last_request_ms == 0 {
        return true;
    }
    if last_autopilot_finish_ms > 0
        && last_request_ms <= last_autopilot_finish_ms.saturating_add(self_traffic_grace_ms)
    {
        return true;
    }
    now_ms.saturating_sub(last_request_ms) >= min_idle_minutes * 60_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutopilotSchedulerSnapshot {
    pub running: bool,
    pub phase: String,
    pub iterations_tonight: usize,
    pub consecutive_failures_tonight: usize,
    pub recent_logs: Vec<String>,
}

struct SchedulerInner {
    running: bool,
    phase: String,
    recent_logs: Vec<String>,
    current_night_key: String,
    iterations_tonight: usize,
    consecutive_failures_tonight: usize,
    records_tonight: Vec<ExperimentRecord>,
    cached_baseline_tonight: Option<(String, BenchTrialMetrics)>,
    last_autopilot_finish_ms: u64,
    last_scout_date_key: String,
    last_consolidation_date_key: String,
    abort_flag: Option<Arc<AtomicBool>>,
    detached_pid: Option<i32>,
}

impl Default for SchedulerInner {
    fn default() -> Self {
        Self {
            running: false,
            phase: "IDLE".into(),
            recent_logs: Vec::new(),
            current_night_key: String::new(),
            iterations_tonight: 0,
            consecutive_failures_tonight: 0,
            records_tonight: Vec::new(),
            cached_baseline_tonight: None,
            last_autopilot_finish_ms: 0,
            last_scout_date_key: String::new(),
            last_consolidation_date_key: String::new(),
            abort_flag: None,
            detached_pid: None,
        }
    }
}

pub struct NightlyAutopilotScheduler {
    repo_root: PathBuf,
    airig_base_url: String,
    hosted_in_serve: bool,
    inner: Mutex<SchedulerInner>,
    events_tx: broadcast::Sender<AutopilotEvent>,
}

impl NightlyAutopilotScheduler {
    pub fn new(repo_root: PathBuf, airig_base_url: String, hosted_in_serve: bool) -> Arc<Self> {
        let (events_tx, _) = broadcast::channel(256);
        Arc::new(Self {
            repo_root,
            airig_base_url: airig_base_url.trim_end_matches('/').to_owned(),
            hosted_in_serve,
            inner: Mutex::new(SchedulerInner::default()),
            events_tx,
        })
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<AutopilotEvent> {
        self.events_tx.subscribe()
    }

    pub fn emit_event(&self, ev: AutopilotEvent) {
        {
            let mut g = self.inner.lock().unwrap();
            if let Some(ref ph) = ev.phase {
                g.phase = ph.clone();
            }
            if let Some(ref msg) = ev.message {
                g.recent_logs.push(msg.clone());
                if g.recent_logs.len() > 250 {
                    let drop_n = g.recent_logs.len() - 250;
                    g.recent_logs.drain(0..drop_n);
                }
            }
        }
        let _ = self.events_tx.send(ev);
    }

    pub fn get_state(&self) -> AutopilotSchedulerSnapshot {
        let g = self.inner.lock().unwrap();
        AutopilotSchedulerSnapshot {
            running: g.running,
            phase: g.phase.clone(),
            iterations_tonight: g.iterations_tonight,
            consecutive_failures_tonight: g.consecutive_failures_tonight,
            recent_logs: g.recent_logs.clone(),
        }
    }

    pub fn start_background_ticker(self: &Arc<Self>) {
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            interval.tick().await;
            loop {
                interval.tick().await;
                sched.tick().await;
            }
        });
    }

    pub fn abort_active_run(&self) {
        let (flag, pid) = {
            let mut g = self.inner.lock().unwrap();
            (g.abort_flag.clone(), g.detached_pid.take())
        };
        if let Some(f) = flag {
            f.store(true, Ordering::Relaxed);
        }
        if let Some(p) = pid {
            unsafe {
                let _ = libc::kill(-p, libc::SIGTERM);
                let _ = libc::kill(p, libc::SIGTERM);
            }
        }
        self.emit_event(AutopilotEvent {
            phase: Some("ABORTED".into()),
            iteration_label: None,
            message: Some("[scheduler] Abort signal sent to active run.".into()),
            experiments_updated: None,
        });
    }

    pub async fn trigger_manual_iteration(self: &Arc<Self>, mock_gpu: bool) -> Result<(), String> {
        {
            let g = self.inner.lock().unwrap();
            if g.running {
                return Err("Autopilot iteration already running".into());
            }
        }
        let goals = load_goals_config(&self.repo_root);
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            sched.execute_single_iteration(goals, mock_gpu).await;
        });
        Ok(())
    }

    pub async fn trigger_knowledge_consolidation(
        &self,
    ) -> Result<KnowledgeConsolidationReport, String> {
        let goals = load_goals_config(&self.repo_root);
        self.emit_event(AutopilotEvent {
            phase: None,
            iteration_label: None,
            message: Some(
                "[learning] Running fast-layer knowledge & skill consolidation...".into(),
            ),
            experiments_updated: None,
        });
        let (report, record) = run_knowledge_consolidation(
            &self.repo_root,
            goals.learning.lookback_days,
            None,
            None,
            true,
        )
        .await?;
        self.inner.lock().unwrap().records_tonight.push(record);
        Ok(report)
    }

    async fn execute_single_iteration(self: &Arc<Self>, goals: AutopilotGoalsConfig, mock_gpu: bool) {
        let abort_flag = Arc::new(AtomicBool::new(false));
        let cached_base = {
            let mut g = self.inner.lock().unwrap();
            if g.running {
                return;
            }
            g.running = true;
            g.abort_flag = Some(Arc::clone(&abort_flag));
            g.cached_baseline_tonight.clone()
        };

        // When hosted inside `airig serve` (:8091) and running a real GPU iteration (`!mock_gpu`),
        // spawn detached `airig autopilot run-once` in a separate process group so Phase B stopping
        // `ai-rig-serve.service` does not terminate the Phase B runner itself.
        if self.hosted_in_serve && !mock_gpu {
            if let Ok(exe) = std::env::current_exe() {
                self.emit_event(AutopilotEvent {
                    phase: Some("PHASE_A_DIAGNOSE_EDIT".into()),
                    iteration_label: None,
                    message: Some(
                        "[scheduler] Launching detached `airig autopilot run-once` process group..."
                            .into(),
                    ),
                    experiments_updated: None,
                });
                let spawn_res = Command::new(exe)
                    .args(["autopilot", "run-once"])
                    .current_dir(&self.repo_root)
                    .env("AIRIG_URL", &self.airig_base_url)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .process_group(0)
                    .spawn();
                if let Ok(mut child) = spawn_res {
                    let pid = child.id() as i32;
                    self.inner.lock().unwrap().detached_pid = Some(pid);
                    let _ = tokio::task::spawn_blocking(move || child.wait()).await;
                }
            }
        } else {
            let ev_cb = |ev: AutopilotEvent| self.emit_event(ev);
            if let Ok(out) = run_autopilot_iteration(
                &self.repo_root,
                None,
                &self.airig_base_url,
                Some(goals),
                cached_base,
                mock_gpu,
                Some(abort_flag),
                None,
                &ev_cb,
            )
            .await
            {
                let mut g = self.inner.lock().unwrap();
                if let Some(nb) = out.next_baseline {
                    g.cached_baseline_tonight = Some(nb);
                }
                if let Some(rec) = out.record {
                    g.records_tonight.push(rec);
                    if out.promoted {
                        g.consecutive_failures_tonight = 0;
                    } else {
                        g.consecutive_failures_tonight += 1;
                    }
                }
            }
        }

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut g = self.inner.lock().unwrap();
        g.last_autopilot_finish_ms = now_ms;
        g.running = false;
        g.abort_flag = None;
        g.detached_pid = None;
        g.phase = "IDLE".into();
    }

    async fn check_server_idle(&self, goals: &AutopilotGoalsConfig) -> bool {
        let client = reqwest::Client::new();
        let Ok(resp) = client
            .get(format!("{}/v1/status", self.airig_base_url))
            .timeout(Duration::from_secs(3))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        let Ok(st) = resp.json::<Value>().await else {
            return false;
        };
        let active_slots = st
            .pointer("/scheduler/active_decode_slots")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let last_req_ms = st
            .get("last_request_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let last_fin = self.inner.lock().unwrap().last_autopilot_finish_ms;
        is_server_idle_for_autopilot(
            active_slots,
            last_req_ms,
            now_ms,
            goals.schedule.min_idle_minutes,
            last_fin,
            5_000,
        )
    }

    async fn tick(self: &Arc<Self>) {
        if self.inner.lock().unwrap().running {
            return;
        }
        let (date_key, cur_mins) = local_date_and_minutes_now();
        let goals = load_goals_config(&self.repo_root);

        {
            let mut g = self.inner.lock().unwrap();
            if g.current_night_key != date_key {
                if !g.current_night_key.is_empty() && !g.records_tonight.is_empty() {
                    let prev_key = g.current_night_key.clone();
                    let recs = g.records_tonight.clone();
                    let _ = write_nightly_report(&self.repo_root, &prev_key, &recs);
                }
                g.current_night_key = date_key.clone();
                g.iterations_tonight = 0;
                g.consecutive_failures_tonight = 0;
                g.records_tonight.clear();
                g.cached_baseline_tonight = None;
                g.last_autopilot_finish_ms = 0;
            }
        }

        let need_consol = {
            let g = self.inner.lock().unwrap();
            goals.learning.consolidate_knowledge_nightly
                && g.last_consolidation_date_key != date_key
                && is_within_local_window_minutes(
                    cur_mins,
                    &goals.learning.consolidation_local,
                    &goals.schedule.window_end_local,
                )
        };
        if need_consol {
            self.inner.lock().unwrap().last_consolidation_date_key = date_key.clone();
            let _ = self.trigger_knowledge_consolidation().await;
        }

        let need_scout = {
            let g = self.inner.lock().unwrap();
            goals.model_scout.enabled
                && g.last_scout_date_key != date_key
                && is_within_local_window_minutes(
                    cur_mins,
                    &goals.schedule.model_scout_local,
                    &goals.schedule.window_end_local,
                )
        };
        if need_scout {
            self.inner.lock().unwrap().last_scout_date_key = date_key.clone();
            self.emit_event(AutopilotEvent {
                phase: None,
                iteration_label: None,
                message: Some(format!(
                    "[scout] Running daily advisory Model Watch scan ({date_key})..."
                )),
                experiments_updated: None,
            });
            let _ =
                run_advisory_model_scout_scan(&self.repo_root, &goals.model_scout.watched_orgs)
                    .await;
            let recs = self.inner.lock().unwrap().records_tonight.clone();
            if !recs.is_empty()
                && let Ok(rp) = write_nightly_report(&self.repo_root, &date_key, &recs)
            {
                self.emit_event(AutopilotEvent {
                    phase: None,
                    iteration_label: None,
                    message: Some(format!(
                        "[scheduler] Wrote morning digest to {}",
                        rp.display()
                    )),
                    experiments_updated: None,
                });
            }
        }

        if !goals.schedule.enabled || goals.learning.mode == "knowledge_only" {
            return;
        }
        if !is_within_local_window_minutes(
            cur_mins,
            &goals.schedule.window_start_local,
            &goals.schedule.window_cutoff_local,
        ) {
            return;
        }
        {
            let g = self.inner.lock().unwrap();
            if g.iterations_tonight >= goals.schedule.max_iterations_per_night
                || g.consecutive_failures_tonight >= goals.schedule.max_consecutive_failures
            {
                return;
            }
        }
        if !self.check_server_idle(&goals).await {
            return;
        }

        let iter_num = {
            let mut g = self.inner.lock().unwrap();
            g.iterations_tonight += 1;
            g.iterations_tonight
        };
        self.emit_event(AutopilotEvent {
            phase: None,
            iteration_label: None,
            message: Some(format!(
                "[scheduler] Nightly window active & :8091 idle >= {}m — launching engine_perf iteration {iter_num}/{}",
                goals.schedule.min_idle_minutes, goals.schedule.max_iterations_per_night
            )),
            experiments_updated: None,
        });
        self.execute_single_iteration(goals, false).await;
    }
}
