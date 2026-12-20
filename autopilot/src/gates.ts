import type { AutopilotGoalsConfig } from "./goals.ts";
import type { HsacoGateDiff } from "./intel/hsaco.ts";

export interface QuantIntegritySample {
	denseQ8Intact: boolean;
	denseVramMb: number;
	bankAMxfp4Experts: number;
	bankBClassLruExperts: number;
	screenedLmHeadExactTop512: boolean;
	freeVramMb: number;
	vmSwapKb: number;
}

export interface BenchTrialMetrics {
	prefillTokS: number;
	decodeTokS: number;
	forkLatencyUs: number;
	kvPagesAfterRelease: number;
	activeSessionsAfterRelease: number;
	quant: QuantIntegritySample;
	trajectoryIds: string[];
}

export interface FidelityCheckResult {
	executed: boolean;
	aggPpl?: number;
	baselineAggPpl?: number;
	rustCodegenPassed?: boolean;
	greedySpecParityPassed?: boolean;
}

export type GateVerdictCode =
	| "PROMOTED"
	| "STAGED"
	| "ABORTED_TURN_BUDGET"
	| "REJECTED_UNSUBMITTED"
	| "REJECTED_POLICY"
	| "REJECTED_COMPILE"
	| "REJECTED_HSACO_SPILL"
	| "REJECTED_QUANT_FLOOR"
	| "REJECTED_FIDELITY"
	| "REJECTED_INVARIANT"
	| "REJECTED_NO_GAIN";

export interface GateEvaluationResult {
	passed: boolean;
	verdict: GateVerdictCode;
	decodeDeltaPct: number;
	prefillDeltaPct: number;
	bankAMxfp4Delta: number;
	weightedGoalScorePct: number;
	valueScore: number;
	reasons: string[];
}

export function median(values: number[]): number {
	if (values.length === 0) return 0;
	const sorted = [...values].sort((a, b) => a - b);
	const mid = Math.floor(sorted.length / 2);
	return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function aggregateTrials(trials: BenchTrialMetrics[]): BenchTrialMetrics {
	if (trials.length === 0) {
		throw new Error("Cannot aggregate empty benchmark trial list");
	}
	const last = trials[trials.length - 1];
	return {
		prefillTokS: median(trials.map((t) => t.prefillTokS)),
		decodeTokS: median(trials.map((t) => t.decodeTokS)),
		forkLatencyUs: Math.max(...trials.map((t) => t.forkLatencyUs)),
		kvPagesAfterRelease: Math.max(...trials.map((t) => t.kvPagesAfterRelease)),
		activeSessionsAfterRelease: Math.max(...trials.map((t) => t.activeSessionsAfterRelease)),
		quant: {
			denseQ8Intact: trials.every((t) => t.quant.denseQ8Intact),
			denseVramMb: Math.min(...trials.map((t) => t.quant.denseVramMb)),
			bankAMxfp4Experts: Math.min(...trials.map((t) => t.quant.bankAMxfp4Experts)),
			bankBClassLruExperts: Math.min(...trials.map((t) => t.quant.bankBClassLruExperts)),
			screenedLmHeadExactTop512: trials.every((t) => t.quant.screenedLmHeadExactTop512),
			freeVramMb: Math.min(...trials.map((t) => t.quant.freeVramMb)),
			vmSwapKb: Math.max(...trials.map((t) => t.quant.vmSwapKb)),
		},
		trajectoryIds: trials.flatMap((t) => t.trajectoryIds.length ? t.trajectoryIds : last.trajectoryIds),
	};
}

/**
 * Deterministic Goal Contract & Strongest-Quant Preservation Gate Evaluator.
 * Enforces:
 * 1. HSACO LDS <= 16 KiB & 0 scratch spill regressions
 * 2. Strongest-Quant Floor (100% Q8_0 dense trunk, >= 380 Bank A MXFP4 experts, ScreenedLmHead Top-512)
 * 3. Memory & System Invariants (free VRAM >= 512 MiB, VmSwap == 0, fork < 2000 us, 0 KV leak)
 * 4. Fidelity & Parity (PPL <= baseline + 0.01, Rust codegen pass, greedy spec parity)
 * 5. Weighted Speed Goal Score >= minPrimaryImprovementPct (default +1.5%) & secondary regression <= 1.0%
 */
export function evaluateCandidateGates(params: {
	goals: AutopilotGoalsConfig;
	arch: string;
	baseline: BenchTrialMetrics;
	candidate: BenchTrialMetrics;
	hsacoDiff?: HsacoGateDiff;
	fidelity?: FidelityCheckResult;
}): GateEvaluationResult {
	const { goals, arch, baseline, candidate, hsacoDiff, fidelity } = params;
	const inv = goals.invariants;
	const promo = goals.promotion;
	const profile = goals.profiles[goals.activeProfile] ?? goals.profiles.max_speed_preserve_quant;
	const reasons: string[] = [];

	// 1. HSACO static kernel resource gate
	if (hsacoDiff && !hsacoDiff.passed) {
		const violations = [
			...hsacoDiff.newLdsViolations.map(
				(v) => `Kernel ${v.name} static LDS=${v.candidateLds}B exceeds ${v.limit}B`,
			),
			...hsacoDiff.newSpillViolations.map(
				(v) =>
					`Kernel ${v.name} introduced scratch spill (${v.candidateScratch}B scratch, ${v.candidateVgprSpills} VGPR spills)`,
			),
		];
		return {
			passed: false,
			verdict: "REJECTED_HSACO_SPILL",
			decodeDeltaPct: 0,
			prefillDeltaPct: 0,
			bankAMxfp4Delta: 0,
			weightedGoalScorePct: 0,
			valueScore: -1.0,
			reasons: violations.length > 0 ? violations : ["HSACO static resource gate failed"],
		};
	}

	// 2. Strongest-Quant Preservation Gate
	if (arch === "deepseek41") {
		if (inv.requireQ8DenseTrunk && !candidate.quant.denseQ8Intact) {
			reasons.push("Dense Q8_0 + F32 trunk attestation failed (denseQ8Intact == false)");
		}
		if (candidate.quant.denseVramMb < inv.minDenseVramMb) {
			reasons.push(
				`Dense VRAM dropped to ${candidate.quant.denseVramMb} MiB (< floor ${inv.minDenseVramMb} MiB — quant downgrade forbidden)`,
			);
		}
		const requiredBankA = Math.max(inv.minBankAMxfp4Experts, baseline.quant.bankAMxfp4Experts);
		if (candidate.quant.bankAMxfp4Experts < requiredBankA) {
			reasons.push(
				`Bank A native MXFP4 experts dropped to ${candidate.quant.bankAMxfp4Experts} (< floor ${requiredBankA})`,
			);
		}
	}
	if (inv.requireScreenedLmHeadExactTop512 && !candidate.quant.screenedLmHeadExactTop512) {
		reasons.push("ScreenedLmHead exact Top-512 rescoring attestation failed");
	}
	if (reasons.length > 0) {
		return {
			passed: false,
			verdict: "REJECTED_QUANT_FLOOR",
			decodeDeltaPct: 0,
			prefillDeltaPct: 0,
			bankAMxfp4Delta: candidate.quant.bankAMxfp4Experts - baseline.quant.bankAMxfp4Experts,
			weightedGoalScorePct: 0,
			valueScore: -1.0,
			reasons,
		};
	}

	// 3. Hardware, Memory & Scheduler Invariants
	if (candidate.quant.freeVramMb < inv.minFreeVramMb) {
		reasons.push(`Free VRAM ${candidate.quant.freeVramMb} MiB < minimum ${inv.minFreeVramMb} MiB`);
	}
	if (candidate.quant.vmSwapKb > inv.maxVmSwapKb) {
		reasons.push(`Process VmSwap ${candidate.quant.vmSwapKb} KiB > ${inv.maxVmSwapKb} KiB`);
	}
	if (candidate.forkLatencyUs > inv.maxForkLatencyUs) {
		reasons.push(`CoW fork latency ${candidate.forkLatencyUs.toFixed(1)} us > ${inv.maxForkLatencyUs} us`);
	}
	if (
		inv.requireZeroKvLeakOnRelease &&
		(candidate.kvPagesAfterRelease !== 0 || candidate.activeSessionsAfterRelease !== 0)
	) {
		reasons.push(
			`KV/session leak after release --all: kvPages=${candidate.kvPagesAfterRelease}, sessions=${candidate.activeSessionsAfterRelease}`,
		);
	}
	if (reasons.length > 0) {
		return {
			passed: false,
			verdict: "REJECTED_INVARIANT",
			decodeDeltaPct: 0,
			prefillDeltaPct: 0,
			bankAMxfp4Delta: candidate.quant.bankAMxfp4Experts - baseline.quant.bankAMxfp4Experts,
			weightedGoalScorePct: 0,
			valueScore: -0.8,
			reasons,
		};
	}

	// 4. Fidelity & Parity Gate (when kernel/model/attention/quant code changed)
	if (fidelity?.executed) {
		if (
			inv.requireGreedySpecParity &&
			fidelity.greedySpecParityPassed === false
		) {
			reasons.push("Greedy speculative parity failed (spec_k=4 != spec_k=0)");
		}
		if (
			inv.requireRustCodegenPass &&
			fidelity.rustCodegenPassed === false
		) {
			reasons.push("Rust codegen benchmark task failed verification");
		}
		if (
			typeof fidelity.aggPpl === "number" &&
			typeof fidelity.baselineAggPpl === "number" &&
			fidelity.aggPpl > fidelity.baselineAggPpl + inv.maxPplDelta
		) {
			reasons.push(
				`Aggregate PPL regressed to ${fidelity.aggPpl.toFixed(4)} (> baseline ${fidelity.baselineAggPpl.toFixed(4)} + ${inv.maxPplDelta})`,
			);
		}
		if (reasons.length > 0) {
			return {
				passed: false,
				verdict: "REJECTED_FIDELITY",
				decodeDeltaPct: 0,
				prefillDeltaPct: 0,
				bankAMxfp4Delta: candidate.quant.bankAMxfp4Experts - baseline.quant.bankAMxfp4Experts,
				weightedGoalScorePct: 0,
				valueScore: -0.9,
				reasons,
			};
		}
	}

	// 5. Speed & Goal Score Evaluation
	const decodeDeltaPct =
		baseline.decodeTokS > 0 ? ((candidate.decodeTokS - baseline.decodeTokS) / baseline.decodeTokS) * 100 : 0;
	const prefillDeltaPct =
		baseline.prefillTokS > 0 ? ((candidate.prefillTokS - baseline.prefillTokS) / baseline.prefillTokS) * 100 : 0;
	const bankAMxfp4Delta = candidate.quant.bankAMxfp4Experts - baseline.quant.bankAMxfp4Experts;
	const mxfp4DeltaPct =
		baseline.quant.bankAMxfp4Experts > 0 ? (bankAMxfp4Delta / baseline.quant.bankAMxfp4Experts) * 100 : 0;

	if (decodeDeltaPct < -promo.maxSecondaryRegressionPct) {
		reasons.push(
			`Decode throughput regressed ${decodeDeltaPct.toFixed(2)}% (exceeds -${promo.maxSecondaryRegressionPct}% tolerance)`,
		);
	}
	if (prefillDeltaPct < -promo.maxSecondaryRegressionPct) {
		reasons.push(
			`Prefill throughput regressed ${prefillDeltaPct.toFixed(2)}% (exceeds -${promo.maxSecondaryRegressionPct}% tolerance)`,
		);
	}

	const weightedGoalScorePct =
		profile.decodeWeight * decodeDeltaPct +
		profile.prefillWeight * prefillDeltaPct +
		profile.mxfp4HeadroomWeight * mxfp4DeltaPct;

	const beatPrimary =
		weightedGoalScorePct >= promo.minPrimaryImprovementPct ||
		(decodeDeltaPct >= promo.minPrimaryImprovementPct && prefillDeltaPct >= -promo.maxSecondaryRegressionPct) ||
		(prefillDeltaPct >= promo.minPrimaryImprovementPct && decodeDeltaPct >= -promo.maxSecondaryRegressionPct);

	if (!beatPrimary) {
		reasons.push(
			`Improvement below noise gate: decode ${decodeDeltaPct >= 0 ? "+" : ""}${decodeDeltaPct.toFixed(2)}%, ` +
				`prefill ${prefillDeltaPct >= 0 ? "+" : ""}${prefillDeltaPct.toFixed(2)}%, ` +
				`weighted=${weightedGoalScorePct.toFixed(2)}% (need >= +${promo.minPrimaryImprovementPct}%)`,
		);
	}

	if (reasons.length > 0) {
		return {
			passed: false,
			verdict: "REJECTED_NO_GAIN",
			decodeDeltaPct,
			prefillDeltaPct,
			bankAMxfp4Delta,
			weightedGoalScorePct,
			valueScore: Math.max(-0.5, weightedGoalScorePct / 10),
			reasons,
		};
	}

	const verdict: GateVerdictCode = promo.mode === "auto_promote" ? "PROMOTED" : "STAGED";
	const valueScore = Math.min(1.0, Math.max(0.25, 0.4 + weightedGoalScorePct / 10));
	return {
		passed: true,
		verdict,
		decodeDeltaPct,
		prefillDeltaPct,
		bankAMxfp4Delta,
		weightedGoalScorePct,
		valueScore,
		reasons: [
			`Passed all quant & hardware gates: decode ${decodeDeltaPct >= 0 ? "+" : ""}${decodeDeltaPct.toFixed(2)}%, prefill ${prefillDeltaPct >= 0 ? "+" : ""}${prefillDeltaPct.toFixed(2)}%, weighted +${weightedGoalScorePct.toFixed(2)}%`,
		],
	};
}
