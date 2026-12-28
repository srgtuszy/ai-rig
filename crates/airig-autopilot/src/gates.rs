use crate::goals::AutopilotGoalsConfig;
use airig_intel::hsaco::HsacoGateDiff;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantIntegritySample {
    pub dense_q8_intact: bool,
    pub dense_vram_mb: u64,
    pub bank_a_mxfp4_experts: usize,
    pub bank_b_class_lru_experts: usize,
    pub screened_lm_head_exact_top512: bool,
    pub free_vram_mb: u64,
    pub vm_swap_kb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchTrialMetrics {
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub fork_latency_us: f64,
    pub kv_pages_after_release: usize,
    pub active_sessions_after_release: usize,
    pub quant: QuantIntegritySample,
    pub trajectory_ids: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FidelityCheckResult {
    pub executed: bool,
    pub agg_ppl: Option<f64>,
    pub baseline_agg_ppl: Option<f64>,
    pub rust_codegen_passed: Option<bool>,
    pub greedy_spec_parity_passed: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GateEvaluationResult {
    pub passed: bool,
    pub verdict: String,
    pub decode_delta_pct: f64,
    pub prefill_delta_pct: f64,
    pub bank_a_mxfp4_delta: i64,
    pub weighted_goal_score_pct: f64,
    pub value_score: f64,
    pub reasons: Vec<String>,
}

pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

pub fn aggregate_trials(trials: &[BenchTrialMetrics]) -> Result<BenchTrialMetrics, String> {
    let Some(last) = trials.last() else {
        return Err("Cannot aggregate empty benchmark trial list".into());
    };
    let prefill_vals: Vec<f64> = trials.iter().map(|t| t.prefill_tok_s).collect();
    let decode_vals: Vec<f64> = trials.iter().map(|t| t.decode_tok_s).collect();

    Ok(BenchTrialMetrics {
        prefill_tok_s: median(&prefill_vals),
        decode_tok_s: median(&decode_vals),
        fork_latency_us: trials
            .iter()
            .map(|t| t.fork_latency_us)
            .fold(0.0f64, f64::max),
        kv_pages_after_release: trials
            .iter()
            .map(|t| t.kv_pages_after_release)
            .max()
            .unwrap_or(0),
        active_sessions_after_release: trials
            .iter()
            .map(|t| t.active_sessions_after_release)
            .max()
            .unwrap_or(0),
        quant: QuantIntegritySample {
            dense_q8_intact: trials.iter().all(|t| t.quant.dense_q8_intact),
            dense_vram_mb: trials
                .iter()
                .map(|t| t.quant.dense_vram_mb)
                .min()
                .unwrap_or(0),
            bank_a_mxfp4_experts: trials
                .iter()
                .map(|t| t.quant.bank_a_mxfp4_experts)
                .min()
                .unwrap_or(0),
            bank_b_class_lru_experts: trials
                .iter()
                .map(|t| t.quant.bank_b_class_lru_experts)
                .min()
                .unwrap_or(0),
            screened_lm_head_exact_top512: trials
                .iter()
                .all(|t| t.quant.screened_lm_head_exact_top512),
            free_vram_mb: trials
                .iter()
                .map(|t| t.quant.free_vram_mb)
                .min()
                .unwrap_or(0),
            vm_swap_kb: trials
                .iter()
                .map(|t| t.quant.vm_swap_kb)
                .max()
                .unwrap_or(0),
        },
        trajectory_ids: trials
            .iter()
            .flat_map(|t| {
                if t.trajectory_ids.is_empty() {
                    last.trajectory_ids.clone()
                } else {
                    t.trajectory_ids.clone()
                }
            })
            .collect(),
    })
}

pub fn evaluate_candidate_gates(
    goals: &AutopilotGoalsConfig,
    arch: &str,
    baseline: &BenchTrialMetrics,
    candidate: &BenchTrialMetrics,
    hsaco_diff: Option<&HsacoGateDiff>,
    fidelity: Option<&FidelityCheckResult>,
) -> GateEvaluationResult {
    let inv = &goals.invariants;
    let promo = &goals.promotion;
    let profile = goals.active_goal_profile();
    let mut reasons = Vec::new();
    let bank_delta =
        candidate.quant.bank_a_mxfp4_experts as i64 - baseline.quant.bank_a_mxfp4_experts as i64;

    if let Some(hd) = hsaco_diff
        && !hd.passed
    {
        let mut violations: Vec<String> = hd
            .new_lds_violations
            .iter()
            .map(|v| {
                format!(
                    "Kernel {} static LDS={}B exceeds {}B",
                    v.name, v.candidate_lds, v.limit
                )
            })
            .collect();
        violations.extend(hd.new_spill_violations.iter().map(|v| {
            format!(
                "Kernel {} introduced scratch spill ({}B scratch, {} VGPR spills)",
                v.name, v.candidate_scratch, v.candidate_vgpr_spills
            )
        }));
        if violations.is_empty() {
            violations.push("HSACO static resource gate failed".into());
        }
        return GateEvaluationResult {
            passed: false,
            verdict: "REJECTED_HSACO_SPILL".into(),
            decode_delta_pct: 0.0,
            prefill_delta_pct: 0.0,
            bank_a_mxfp4_delta: 0,
            weighted_goal_score_pct: 0.0,
            value_score: -1.0,
            reasons: violations,
        };
    }

    if arch == "deepseek41" {
        if inv.require_q8_dense_trunk && !candidate.quant.dense_q8_intact {
            reasons.push("Dense Q8_0 + F32 trunk attestation failed (denseQ8Intact == false)".into());
        }
        if candidate.quant.dense_vram_mb < inv.min_dense_vram_mb {
            reasons.push(format!(
                "Dense VRAM dropped to {} MiB (< floor {} MiB — quant downgrade forbidden)",
                candidate.quant.dense_vram_mb, inv.min_dense_vram_mb
            ));
        }
        let required_bank_a = inv
            .min_bank_a_mxfp4_experts
            .max(baseline.quant.bank_a_mxfp4_experts);
        if candidate.quant.bank_a_mxfp4_experts < required_bank_a {
            reasons.push(format!(
                "Bank A native MXFP4 experts dropped to {} (< floor {required_bank_a})",
                candidate.quant.bank_a_mxfp4_experts
            ));
        }
    }
    if inv.require_screened_lm_head_exact_top512
        && !candidate.quant.screened_lm_head_exact_top512
    {
        reasons.push("ScreenedLmHead exact Top-512 rescoring attestation failed".into());
    }
    if !reasons.is_empty() {
        return GateEvaluationResult {
            passed: false,
            verdict: "REJECTED_QUANT_FLOOR".into(),
            decode_delta_pct: 0.0,
            prefill_delta_pct: 0.0,
            bank_a_mxfp4_delta: bank_delta,
            weighted_goal_score_pct: 0.0,
            value_score: -1.0,
            reasons,
        };
    }

    if candidate.quant.free_vram_mb < inv.min_free_vram_mb {
        reasons.push(format!(
            "Free VRAM {} MiB < minimum {} MiB",
            candidate.quant.free_vram_mb, inv.min_free_vram_mb
        ));
    }
    if candidate.quant.vm_swap_kb > inv.max_vm_swap_kb {
        reasons.push(format!(
            "Process VmSwap {} KiB > {} KiB",
            candidate.quant.vm_swap_kb, inv.max_vm_swap_kb
        ));
    }
    if candidate.fork_latency_us > inv.max_fork_latency_us {
        reasons.push(format!(
            "CoW fork latency {:.1} us > {} us",
            candidate.fork_latency_us, inv.max_fork_latency_us
        ));
    }
    if inv.require_zero_kv_leak_on_release
        && (candidate.kv_pages_after_release != 0 || candidate.active_sessions_after_release != 0)
    {
        reasons.push(format!(
            "KV/session leak after release --all: kvPages={}, sessions={}",
            candidate.kv_pages_after_release, candidate.active_sessions_after_release
        ));
    }
    if !reasons.is_empty() {
        return GateEvaluationResult {
            passed: false,
            verdict: "REJECTED_INVARIANT".into(),
            decode_delta_pct: 0.0,
            prefill_delta_pct: 0.0,
            bank_a_mxfp4_delta: bank_delta,
            weighted_goal_score_pct: 0.0,
            value_score: -0.8,
            reasons,
        };
    }

    if let Some(fid) = fidelity
        && fid.executed
    {
        if inv.require_greedy_spec_parity && fid.greedy_spec_parity_passed == Some(false) {
            reasons.push("Greedy speculative parity failed (spec_k=4 != spec_k=0)".into());
        }
        if inv.require_rust_codegen_pass && fid.rust_codegen_passed == Some(false) {
            reasons.push("Rust codegen benchmark task failed verification".into());
        }
        if let (Some(agg), Some(base_agg)) = (fid.agg_ppl, fid.baseline_agg_ppl)
            && agg > base_agg + inv.max_ppl_delta
        {
            reasons.push(format!(
                "Aggregate PPL regressed to {agg:.4} (> baseline {base_agg:.4} + {})",
                inv.max_ppl_delta
            ));
        }
        if !reasons.is_empty() {
            return GateEvaluationResult {
                passed: false,
                verdict: "REJECTED_FIDELITY".into(),
                decode_delta_pct: 0.0,
                prefill_delta_pct: 0.0,
                bank_a_mxfp4_delta: bank_delta,
                weighted_goal_score_pct: 0.0,
                value_score: -0.9,
                reasons,
            };
        }
    }

    let decode_delta_pct = if baseline.decode_tok_s > 0.0 {
        ((candidate.decode_tok_s - baseline.decode_tok_s) / baseline.decode_tok_s) * 100.0
    } else {
        0.0
    };
    let prefill_delta_pct = if baseline.prefill_tok_s > 0.0 {
        ((candidate.prefill_tok_s - baseline.prefill_tok_s) / baseline.prefill_tok_s) * 100.0
    } else {
        0.0
    };
    let mxfp4_delta_pct = if baseline.quant.bank_a_mxfp4_experts > 0 {
        (bank_delta as f64 / baseline.quant.bank_a_mxfp4_experts as f64) * 100.0
    } else {
        0.0
    };

    if decode_delta_pct < -promo.max_secondary_regression_pct {
        reasons.push(format!(
            "Decode throughput regressed {decode_delta_pct:.2}% (exceeds -{}% tolerance)",
            promo.max_secondary_regression_pct
        ));
    }
    if prefill_delta_pct < -promo.max_secondary_regression_pct {
        reasons.push(format!(
            "Prefill throughput regressed {prefill_delta_pct:.2}% (exceeds -{}% tolerance)",
            promo.max_secondary_regression_pct
        ));
    }

    let weighted_goal_score_pct = profile.decode_weight * decode_delta_pct
        + profile.prefill_weight * prefill_delta_pct
        + profile.mxfp4_headroom_weight * mxfp4_delta_pct;

    let beat_primary = weighted_goal_score_pct >= promo.min_primary_improvement_pct
        || (decode_delta_pct >= promo.min_primary_improvement_pct
            && prefill_delta_pct >= -promo.max_secondary_regression_pct)
        || (prefill_delta_pct >= promo.min_primary_improvement_pct
            && decode_delta_pct >= -promo.max_secondary_regression_pct);

    if !beat_primary {
        reasons.push(format!(
            "Improvement below noise gate: decode {:+.2}%, prefill {:+.2}%, weighted={:.2}% (need >= +{}%)",
            decode_delta_pct,
            prefill_delta_pct,
            weighted_goal_score_pct,
            promo.min_primary_improvement_pct
        ));
    }

    if !reasons.is_empty() {
        return GateEvaluationResult {
            passed: false,
            verdict: "REJECTED_NO_GAIN".into(),
            decode_delta_pct,
            prefill_delta_pct,
            bank_a_mxfp4_delta: bank_delta,
            weighted_goal_score_pct,
            value_score: (-0.5f64).max(weighted_goal_score_pct / 10.0),
            reasons,
        };
    }

    let verdict = if promo.mode == "auto_promote" {
        "PROMOTED"
    } else {
        "STAGED"
    };
    let value_score = (0.4 + weighted_goal_score_pct / 10.0).clamp(0.25, 1.0);
    GateEvaluationResult {
        passed: true,
        verdict: verdict.into(),
        decode_delta_pct,
        prefill_delta_pct,
        bank_a_mxfp4_delta: bank_delta,
        weighted_goal_score_pct,
        value_score,
        reasons: vec![format!(
            "Passed all quant & hardware gates: decode {:+.2}%, prefill {:+.2}%, weighted +{:.2}%",
            decode_delta_pct, prefill_delta_pct, weighted_goal_score_pct
        )],
    }
}
