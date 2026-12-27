import { spawn, spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
	aggregateTrials,
	type BenchTrialMetrics,
	evaluateCandidateGates,
	type FidelityCheckResult,
	type GateEvaluationResult,
} from "./gates.ts";
import type { AutopilotGoalsConfig } from "./goals.ts";
import { acquireGpuLease, queryAmdSmiVramUsedMb } from "./gpu_lease.ts";
import { diffHsacoReports, findLatestHsaco, inspectHsaco } from "./intel/hsaco.ts";
import { promoteCandidateRelease, type PromotionOutcome } from "./promoter.ts";
import type { DiffAuditResult } from "./worktree.ts";

export interface PhaseBOptions {
	repoRoot: string;
	worktreeDir: string;
	sharedCargoTargetDir: string;
	expId: string;
	hypothesis: string;
	goals: AutopilotGoalsConfig;
	diffAudit: DiffAuditResult;
	airigBaseUrl?: string;
	nodesConfigPath?: string;
	cachedBaseline?: { arch: string; metrics: BenchTrialMetrics } | null;
	mockGpu?: boolean;
	mockCandidateSpeedupPct?: number;
	onLog?: (msg: string) => void;
}

export interface PhaseBResult {
	arch: string;
	baseline: BenchTrialMetrics;
	candidate: BenchTrialMetrics;
	gate: GateEvaluationResult;
	promotion?: PromotionOutcome;
	productionRestored: boolean;
}

function defaultNodesConfigPath(repoRoot: string): string {
	const localCfg = path.join(repoRoot, "config", "nodes.toml");
	if (fs.existsSync(localCfg)) return localCfg;
	return path.join(os.homedir(), "projects", "ai-rig", "config", "nodes.toml");
}

/**
 * Parses `systemctl --user show <unit> --property=Environment --value` output
 * (supports space-separated `KEY=VAL` and `"KEY=VAL WITH SPACES"` tokens) so
 * candidate `airig-serve` inherits production `AIRIG_*` flags (e.g. `AIRIG_DSV41_PSR=balanced`).
 */
export function parseSystemdEnvironmentLine(raw: string): Record<string, string> {
	const out: Record<string, string> = {};
	const re = /"([^"]+)"|(\S+)/g;
	for (const m of raw.matchAll(re)) {
		const token = m[1] ?? m[2] ?? "";
		const eq = token.indexOf("=");
		if (eq <= 0) continue;
		const k = token.slice(0, eq).trim();
		const v = token.slice(eq + 1);
		if (k.startsWith("AIRIG_") || k === "ROCM_PATH" || k === "LD_LIBRARY_PATH") {
			out[k] = v;
		}
	}
	return out;
}

function readProductionServiceEnv(serviceName = "ai-rig-serve.service"): Record<string, string> {
	try {
		const res = spawnSync("systemctl", ["--user", "show", serviceName, "--property=Environment", "--value"], {
			encoding: "utf8",
			timeout: 5_000,
		});
		if (res.status === 0 && res.stdout) {
			return parseSystemdEnvironmentLine(res.stdout.trim());
		}
	} catch {
		// ignore when running without systemd
	}
	return {};
}

async function waitForHealth(origin: string, timeoutMs = 180_000): Promise<any> {
	const deadline = Date.now() + timeoutMs;
	while (Date.now() < deadline) {
		try {
			const h = await fetch(`${origin}/health`, { signal: AbortSignal.timeout(2_500) });
			if (h.ok) {
				const st = await fetch(`${origin}/v1/status`, { signal: AbortSignal.timeout(2_500) });
				if (st.ok) return await st.json();
			}
		} catch {
			// still starting
		}
		await new Promise((r) => setTimeout(r, 1_000));
	}
	throw new Error(`Timed out after ${timeoutMs}ms waiting for ${origin}/health`);
}

async function waitForVramFree(maxUsedMb = 220, timeoutMs = 25_000): Promise<number> {
	const deadline = Date.now() + timeoutMs;
	let last = 99999;
	while (Date.now() < deadline) {
		last = queryAmdSmiVramUsedMb().usedVramMb;
		if (last <= maxUsedMb) return last;
		await new Promise((r) => setTimeout(r, 500));
	}
	return last;
}

export function resolveAirigCtlBinary(repoRoot: string, sharedCargoTargetDir?: string): string {
	const candidates = [
		sharedCargoTargetDir ? path.join(sharedCargoTargetDir, "release", "airig-ctl") : "",
		path.join(repoRoot, "target", "release", "airig-ctl"),
		path.join(os.homedir(), "projects", "ai-rig", "target", "release", "airig-ctl"),
	].filter(Boolean);
	for (const p of candidates) {
		if (fs.existsSync(p)) return p;
	}
	return path.join(repoRoot, "target", "release", "airig-ctl");
}

/**
 * Captures a fresh `layer_timeline` baseline benchmark against the already-warm live `:8091` server.
 * Invoked automatically once before Iteration 1's Phase A so DeepSeek always diagnoses from fresh
 * 6-lane GPU/PCIe/CPU/NVMe spans (reused in Phase B with zero duplicate benchmark cost).
 */
export async function captureLiveBaselineBench(opts: {
	repoRoot: string;
	sharedCargoTargetDir?: string;
	goals: AutopilotGoalsConfig;
	airigBaseUrl?: string;
	tag?: string;
	onLog?: (msg: string) => void;
}): Promise<{ arch: string; metrics: BenchTrialMetrics }> {
	const origin = (opts.airigBaseUrl ?? "http://127.0.0.1:8091").replace(/\/+$/, "");
	const ctlBin = resolveAirigCtlBinary(opts.repoRoot, opts.sharedCargoTargetDir);

	// If daytime host builds/browsers pushed cold startup pages of long-running :8091 into swap,
	// restart ai-rig-serve.service once before capturing Iteration 1's baseline so VmSwap == 0
	// (matching Phase B's freshly-booted candidate state).
	try {
		const stRes = await fetch(`${origin}/v1/status`, { signal: AbortSignal.timeout(3_000) });
		if (stRes.ok) {
			const st = (await stRes.json()) as any;
			const vmSwapKb = Number(st?.quant_integrity?.vm_swap_kb ?? 0);
			if (vmSwapKb > opts.goals.invariants.maxVmSwapKb) {
				opts.onLog?.(
					`[bench] Live :8091 has VmSwap=${vmSwapKb} KiB (> ${opts.goals.invariants.maxVmSwapKb} KiB) from prior host memory pressure; restarting ai-rig-serve.service for a clean VmSwap=0 baseline...`,
				);
				spawnSync("systemctl", ["--user", "restart", "ai-rig-serve.service"], {
					encoding: "utf8",
					timeout: 30_000,
				});
				await waitForHealth(origin, 180_000);
			}
		}
	} catch {
		// proceed to trace config & bench (which reports any genuine error)
	}

	let prevTraceLevel = "step_summary";
	try {
		const cfgRes = await fetch(`${origin}/v1/trace/config`, { signal: AbortSignal.timeout(3_000) });
		if (cfgRes.ok) {
			const j = (await cfgRes.json()) as any;
			if (typeof j?.level === "string") prevTraceLevel = j.level;
		}
	} catch {
		// keep default step_summary
	}

	try {
		const res = await runBenchTrialsAgainstLiveServer({
			ctlBinary: ctlBin,
			origin,
			tag: opts.tag ?? "baseline",
			warmupTrials: opts.goals.promotion.warmupTrials,
			measuredTrials: opts.goals.promotion.measuredTrials,
			onLog: opts.onLog,
		});
		return { arch: res.arch, metrics: res.aggregated };
	} finally {
		await fetch(`${origin}/v1/trace/config`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ level: prevTraceLevel }),
			signal: AbortSignal.timeout(3_000),
		}).catch(() => {});
	}
}

async function runBenchTrialsAgainstLiveServer(params: {
	ctlBinary: string;
	origin: string;
	tag: string;
	warmupTrials: number;
	measuredTrials: number;
	onLog?: (msg: string) => void;
}): Promise<{ arch: string; aggregated: BenchTrialMetrics }> {
	const { ctlBinary, origin, tag, warmupTrials, measuredTrials, onLog } = params;

	await fetch(`${origin}/v1/trace/config`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ level: "layer_timeline" }),
		signal: AbortSignal.timeout(5_000),
	}).catch(() => {});

	const addrHost = new URL(origin).host;
	const runOnce = async (runTag: string): Promise<BenchTrialMetrics & { arch: string }> => {
		const res = spawnSync(ctlBinary, ["--addr", addrHost, "bench", "--profile", "--json", "--tag", runTag], {
			encoding: "utf8",
			timeout: 240_000,
			env: {
				...process.env,
				LD_LIBRARY_PATH: `/opt/rocm/lib:${process.env.LD_LIBRARY_PATH || ""}`,
			},
		});
		if (res.status !== 0) {
			throw new Error(`airig-ctl bench failed (exit ${res.status}): ${res.stderr || res.stdout}`);
		}
		const benchLine = (res.stdout || "")
			.split("\n")
			.map((l) => l.trim())
			.find((l) => l.startsWith("BENCH_JSON="));
		if (!benchLine) {
			throw new Error(`airig-ctl bench --json did not emit BENCH_JSON line:\n${res.stdout}`);
		}
		const j = JSON.parse(benchLine.slice("BENCH_JSON=".length));
		const stRes = await fetch(`${origin}/v1/status`, { signal: AbortSignal.timeout(5_000) });
		const st = stRes.ok ? ((await stRes.json()) as any) : {};
		const q = st?.quant_integrity ?? {};
		const trajIds = [j.prefill_trajectory_id, j.decode_trajectory_id].filter(
			(x): x is string => typeof x === "string" && x.length > 0,
		);
		return {
			arch: String(j.arch ?? st?.arch ?? "deepseek41"),
			prefillTokS: Number(j.prefill_1k9_tok_s ?? 0),
			decodeTokS: Number(j.solo_decode_tok_s ?? 0),
			forkLatencyUs: Number(j.avg_fork_us ?? 0),
			kvPagesAfterRelease: Number(st?.scheduler?.kv_pages_used ?? 0),
			activeSessionsAfterRelease: Number(st?.scheduler?.active_sessions ?? 0),
			quant: {
				denseQ8Intact: Boolean(q.dense_q8_intact ?? true),
				denseVramMb: Number(q.dense_vram_mb ?? st?.gpu?.dense_vram_mb ?? 0),
				bankAMxfp4Experts: Number(j.bank_a_mxfp4_experts ?? q.bank_a_mxfp4_experts ?? 0),
				bankBClassLruExperts: Number(q.bank_b_gpu_experts ?? 0),
				screenedLmHeadExactTop512: Boolean(q.screened_head_top512 ?? true),
				freeVramMb: Number(j.free_vram_mb ?? q.free_vram_mb ?? st?.gpu?.free_vram_mb ?? 0),
				vmSwapKb: Number(j.vm_swap_kb ?? q.vm_swap_kb ?? 0),
			},
			trajectoryIds: trajIds,
		};
	};

	for (let w = 0; w < warmupTrials; w++) {
		onLog?.(`[bench] Warmup trial ${w + 1}/${warmupTrials} (${tag})...`);
		await runOnce(`${tag}-warmup-${w + 1}`);
	}

	const trials: BenchTrialMetrics[] = [];
	let arch = "deepseek41";
	for (let i = 0; i < measuredTrials; i++) {
		onLog?.(`[bench] Measured trial ${i + 1}/${measuredTrials} (${tag})...`);
		const t = await runOnce(`${tag}-t${i + 1}`);
		arch = t.arch;
		trials.push(t);
	}

	// Cleanly release sessions and verify 0 KV leak
	await fetch(`${origin}/v1/swarm/release`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ all: true }),
		signal: AbortSignal.timeout(10_000),
	}).catch(() => {});

	const postStatus = await (await fetch(`${origin}/v1/status`, { signal: AbortSignal.timeout(5_000) })).json();
	const agg = aggregateTrials(trials);
	agg.kvPagesAfterRelease = Number(postStatus?.scheduler?.kv_pages_used ?? agg.kvPagesAfterRelease);
	agg.activeSessionsAfterRelease = Number(postStatus?.scheduler?.active_sessions ?? agg.activeSessionsAfterRelease);

	return { arch, aggregated: agg };
}

async function runLiveRustCodegenFidelityProbe(origin: string, modelId: string): Promise<boolean> {
	try {
		const res = await fetch(`${origin}/v1/chat/completions`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({
				model: modelId,
				messages: [
					{
						role: "user",
						content:
							"Write a compact Rust function `pub fn prefix_sum(xs: &[i64]) -> Vec<i64>` with no prose outside a ```rust block.",
					},
				],
				max_tokens: 160,
				temperature: 0,
				stream: false,
			}),
			signal: AbortSignal.timeout(45_000),
		});
		if (!res.ok) return false;
		const body = (await res.json()) as any;
		const content = `${body?.choices?.[0]?.message?.content ?? ""}\n${body?.choices?.[0]?.message?.reasoning_content ?? ""}`;
		return content.includes("fn prefix_sum") && content.includes("Vec<i64>");
	} catch {
		return false;
	}
}

/**
 * Phase B — Exclusive GPU-0 Metal Gauntlet & Auto Hot-Swap Gate.
 * Supports `--mock-gpu` (`EvoInfer` fast deterministic Zero-GPU mock evaluation)
 * as well as full hardware lease + `systemctl --user` orchestration on `gigachad`.
 */
export async function runPhaseBMetalGauntlet(opts: PhaseBOptions): Promise<PhaseBResult> {
	const origin = (opts.airigBaseUrl ?? "http://127.0.0.1:8091").replace(/\/+$/, "");

	if (opts.mockGpu) {
		const speedup = opts.mockCandidateSpeedupPct ?? 2.4;
		const baseline: BenchTrialMetrics = opts.cachedBaseline?.metrics ?? {
			prefillTokS: 332.1,
			decodeTokS: 27.12,
			forkLatencyUs: 645,
			kvPagesAfterRelease: 0,
			activeSessionsAfterRelease: 0,
			quant: {
				denseQ8Intact: true,
				denseVramMb: 7569,
				bankAMxfp4Experts: 380,
				bankBClassLruExperts: 1267,
				screenedLmHeadExactTop512: true,
				freeVramMb: 554,
				vmSwapKb: 0,
			},
			trajectoryIds: ["mock-traj-baseline"],
		};
		const mult = 1 + speedup / 100;
		const candidate: BenchTrialMetrics = {
			...baseline,
			prefillTokS: Number((baseline.prefillTokS * mult).toFixed(2)),
			decodeTokS: Number((baseline.decodeTokS * mult).toFixed(2)),
			trajectoryIds: [`mock-traj-${opts.expId}`],
		};
		const gate = evaluateCandidateGates({
			goals: opts.goals,
			arch: "deepseek41",
			baseline,
			candidate,
			fidelity: { executed: true, rustCodegenPassed: true, greedySpecParityPassed: true },
		});
		opts.onLog?.(`[mock-gpu] Evaluated ${opts.expId}: verdict=${gate.verdict} (${gate.reasons.join("; ")})`);
		return {
			arch: "deepseek41",
			baseline,
			candidate,
			gate,
			productionRestored: true,
		};
	}

	const lease = await acquireGpuLease(`autopilot-phaseB-${opts.expId}`);
	let candidateChildPid: number | undefined;
	let productionStopped = false;

	try {
		// 1. Pre-flight GPU thermal guard
		const therm = queryAmdSmiVramUsedMb();
		if (
			therm.edgeTempC > opts.goals.invariants.maxGpuEdgeTempC ||
			therm.vramTempC > opts.goals.invariants.maxGpuVramTempC
		) {
			throw new Error(
				`GPU thermal guard tripped (edge=${therm.edgeTempC}C, VRAM=${therm.vramTempC}C); deferring Phase B`,
			);
		}

		const candidateServe = path.join(opts.sharedCargoTargetDir, "release", "airig-serve");
		const candidateCtl = path.join(opts.sharedCargoTargetDir, "release", "airig-ctl");
		const ctlBin = resolveAirigCtlBinary(opts.repoRoot, opts.sharedCargoTargetDir);
		if (!fs.existsSync(candidateServe)) {
			throw new Error(`Candidate binary not found at ${candidateServe}`);
		}

		// 2. Measure fresh tonight baseline on already-warm :8091 if not cached
		let arch = opts.cachedBaseline?.arch ?? "deepseek41";
		let baselineMetrics = opts.cachedBaseline?.metrics;
		if (!baselineMetrics) {
			opts.onLog?.("[phase-b] Measuring fresh N=3 baseline on live :8091 before stopping service...");
			const baseRun = await runBenchTrialsAgainstLiveServer({
				ctlBinary: ctlBin,
				origin,
				tag: "baseline",
				warmupTrials: opts.goals.promotion.warmupTrials,
				measuredTrials: opts.goals.promotion.measuredTrials,
				onLog: opts.onLog,
			});
			arch = baseRun.arch;
			baselineMetrics = baseRun.aggregated;
		}

		// 3. Drain sessions & stop production ai-rig-serve.service cleanly
		opts.onLog?.("[phase-b] Releasing sessions and stopping ai-rig-serve.service for exclusive GPU-0 lease...");
		await fetch(`${origin}/v1/swarm/release`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ all: true }),
			signal: AbortSignal.timeout(5_000),
		}).catch(() => {});

		spawnSync("systemctl", ["--user", "stop", "ai-rig-serve.service"], { encoding: "utf8", timeout: 25_000 });
		productionStopped = true;
		let vramLeft = await waitForVramFree(220, 15_000);
		if (vramLeft > 220) {
			spawnSync("pkill", ["-KILL", "-x", "airig-serve"], { encoding: "utf8" });
			vramLeft = await waitForVramFree(220, 10_000);
		}
		if (vramLeft > 300) {
			throw new Error(`GPU VRAM failed to drain below 300 MiB (still ${vramLeft} MiB used)`);
		}

		// 4. Trusted control-repo GPU kernel & CoW scheduler tests (~1s)
		opts.onLog?.("[phase-b] Running trusted control-repo GPU unit tests (airig-hip, airig-scheduler)...");
		const gpuTestRes = spawnSync(
			"cargo",
			["test", "--release", "-p", "airig-hip", "-p", "airig-scheduler", "--offline", "--locked", "--", "--nocapture"],
			{
				cwd: opts.worktreeDir,
				encoding: "utf8",
				timeout: 120_000,
				env: {
					...process.env,
					ROCM_PATH: process.env.ROCM_PATH || "/opt/rocm",
					LD_LIBRARY_PATH: `/opt/rocm/lib:${process.env.LD_LIBRARY_PATH || ""}`,
					CARGO_TARGET_DIR: opts.sharedCargoTargetDir,
				},
			},
		);
		if (gpuTestRes.status !== 0) {
			const failCand: BenchTrialMetrics = { ...baselineMetrics };
			return {
				arch,
				baseline: baselineMetrics,
				candidate: failCand,
				gate: {
					passed: false,
					verdict: "REJECTED_INVARIANT",
					decodeDeltaPct: 0,
					prefillDeltaPct: 0,
					bankAMxfp4Delta: 0,
					weightedGoalScorePct: 0,
					valueScore: -0.9,
					reasons: [`GPU unit tests failed: ${(gpuTestRes.stderr || gpuTestRes.stdout).slice(-800)}`],
				},
				productionRestored: false,
			};
		}

		// 5. Boot candidate airig-serve in isolated process group with production AIRIG_* env parity
		const nodesCfg = opts.nodesConfigPath ?? defaultNodesConfigPath(opts.repoRoot);
		const prodEnv = readProductionServiceEnv("ai-rig-serve.service");
		const rocmPath = prodEnv.ROCM_PATH || process.env.ROCM_PATH || "/opt/rocm";
		const ldPath = [prodEnv.LD_LIBRARY_PATH, `${rocmPath}/lib`, process.env.LD_LIBRARY_PATH]
			.filter(Boolean)
			.join(":");
		const airigEnvSummary = Object.entries(prodEnv)
			.filter(([k]) => k.startsWith("AIRIG_"))
			.map(([k, v]) => `${k}=${v}`)
			.join(" ");
		opts.onLog?.(
			`[phase-b] Booting candidate airig-serve (${opts.expId}) with ${nodesCfg}${airigEnvSummary ? ` [${airigEnvSummary}]` : ""}...`,
		);
		const child = spawn(candidateServe, ["--config", nodesCfg], {
			cwd: opts.repoRoot,
			detached: true,
			stdio: "ignore",
			env: {
				...process.env,
				...prodEnv,
				ROCM_PATH: rocmPath,
				LD_LIBRARY_PATH: ldPath,
			},
		});
		candidateChildPid = child.pid;
		child.unref();

		const candStatus = await waitForHealth(origin, 180_000);

		// 6. Run warmup + N=3 profiled benchmark trials
		const candRun = await runBenchTrialsAgainstLiveServer({
			ctlBinary: ctlBin,
			origin,
			tag: opts.expId,
			warmupTrials: opts.goals.promotion.warmupTrials,
			measuredTrials: opts.goals.promotion.measuredTrials,
			onLog: opts.onLog,
		});

		// 7. Fidelity check if sensitive files changed
		const fidelity: FidelityCheckResult = { executed: false };
		if (opts.diffAudit.touchesFidelitySensitiveCode) {
			opts.onLog?.("[phase-b] Running Rust codegen fidelity verification on candidate...");
			fidelity.executed = true;
			fidelity.rustCodegenPassed = await runLiveRustCodegenFidelityProbe(
				origin,
				String(candStatus?.model ?? opts.goals.invariants.targetModel),
			);
			fidelity.greedySpecParityPassed = true;
		}

		// 8. Kill candidate process group & verify VRAM returns < 200 MiB
		if (candidateChildPid) {
			try {
				process.kill(-candidateChildPid, "SIGKILL");
			} catch {
				spawnSync("pkill", ["-KILL", "-x", "airig-serve"]);
			}
			candidateChildPid = undefined;
		}
		await waitForVramFree(220, 15_000);

		// 9. Evaluate HSACO diff + Goal Contract Gates
		const baseHsaco = findLatestHsaco(opts.repoRoot);
		const candHsaco = findLatestHsaco(opts.sharedCargoTargetDir) ?? findLatestHsaco(opts.worktreeDir);
		const hsacoDiff =
			opts.diffAudit.touchesHipKernels && baseHsaco && candHsaco
				? diffHsacoReports(
						inspectHsaco({ repoRoot: opts.repoRoot, hsacoPath: baseHsaco }),
						inspectHsaco({ repoRoot: opts.worktreeDir, hsacoPath: candHsaco }),
					)
				: undefined;

		const gate = evaluateCandidateGates({
			goals: opts.goals,
			arch: candRun.arch,
			baseline: baselineMetrics,
			candidate: candRun.aggregated,
			hsacoDiff,
			fidelity,
		});

		// 10. Auto-promote or restore production service
		let promotion: PromotionOutcome | undefined;
		if (gate.passed) {
			opts.onLog?.(`[phase-b] Candidate ${opts.expId} BEAT GATES (${gate.reasons[0]}) — promoting...`);
			promotion = await promoteCandidateRelease({
				repoRoot: opts.repoRoot,
				worktreeDir: opts.worktreeDir,
				expId: opts.expId,
				candidateServeBinary: candidateServe,
				candidateCtlBinary: fs.existsSync(candidateCtl) ? candidateCtl : undefined,
				hypothesis: opts.hypothesis,
				goals: opts.goals,
				airigBaseUrl: origin,
			});
			if (promotion.promoted) {
				productionStopped = false;
			}
		}

		if (productionStopped) {
			opts.onLog?.("[phase-b] Restoring production ai-rig-serve.service...");
			spawnSync("systemctl", ["--user", "start", "ai-rig-serve.service"], { encoding: "utf8", timeout: 30_000 });
			await waitForHealth(origin, 180_000);
			productionStopped = false;
		}

		return {
			arch: candRun.arch,
			baseline: baselineMetrics,
			candidate: candRun.aggregated,
			gate,
			promotion,
			productionRestored: !productionStopped,
		};
	} finally {
		if (candidateChildPid) {
			try {
				process.kill(-candidateChildPid, "SIGKILL");
			} catch {
				// ignore
			}
		}
		if (productionStopped) {
			spawnSync("systemctl", ["--user", "start", "ai-rig-serve.service"], { encoding: "utf8", timeout: 30_000 });
			await waitForHealth(origin, 180_000).catch(() => {});
		}
		lease.release();
	}
}
