import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AutopilotGoalsConfig } from "./goals.ts";
import { acquireGpuLease } from "./gpu_lease.ts";
import { appendExperimentRecord, type ExperimentRecord } from "./intel/knowledge.ts";
import type { AutopilotEvent } from "./loop.ts";

export interface ToolRlSprintState {
	nightsRun: number;
	lastRunDate: string;
	lastPassRate: number;
	bestPassRate: number;
	lastVerdict: string;
	activeAdapter: string | null;
	completedReason: string | null;
}

export interface KnowledgeConsolidationReport {
	timestamp: string;
	lookback_days: number;
	sessions_scanned: number;
	global_errors: Record<string, number>;
	skills_updated: Array<{
		name: string;
		repo: string;
		path: string;
		sessions: number;
		tool_calls: number;
		verified_cmds: number;
		recoveries: number;
		lines: number;
		sha256: string;
	}>;
	repo_tasks_path: string;
	repo_tasks_count: number;
}

export function rlNightlyDir(): string {
	return path.join(os.homedir(), ".local", "share", "ai-rig", "rl_nightly");
}

function rlPythonBin(): string {
	const venvPy = path.join(os.homedir(), ".local", "share", "ai-rig", "rl-venv", "bin", "python");
	return fs.existsSync(venvPy) ? venvPy : "python3";
}

export function loadSprintState(workDir = rlNightlyDir()): ToolRlSprintState {
	const p = path.join(workDir, "sprint_state.json");
	if (fs.existsSync(p)) {
		try {
			const parsed = JSON.parse(fs.readFileSync(p, "utf8"));
			return {
				nightsRun: Number(parsed.nightsRun ?? 0),
				lastRunDate: String(parsed.lastRunDate ?? ""),
				lastPassRate: Number(parsed.lastPassRate ?? 0),
				bestPassRate: Number(parsed.bestPassRate ?? 0),
				lastVerdict: String(parsed.lastVerdict ?? "NONE"),
				activeAdapter: typeof parsed.activeAdapter === "string" ? parsed.activeAdapter : null,
				completedReason: typeof parsed.completedReason === "string" ? parsed.completedReason : null,
			};
		} catch {
			// fall through to default
		}
	}
	return {
		nightsRun: 0,
		lastRunDate: "",
		lastPassRate: 0,
		bestPassRate: 0,
		lastVerdict: "NONE",
		activeAdapter: null,
		completedReason: null,
	};
}

export function saveSprintState(state: ToolRlSprintState, workDir = rlNightlyDir()): void {
	fs.mkdirSync(workDir, { recursive: true });
	fs.writeFileSync(path.join(workDir, "sprint_state.json"), `${JSON.stringify(state, null, 2)}\n`, "utf8");
}

/**
 * Bounded sprint handoff policy:
 * - Runs at most 1 Colab RLVR sprint per night inside `unified` or `tool_rl` mode.
 * - Automatically hands nights back to `engine_perf` once target pass rate (>= 9/10)
 *   or `toolRlMaxNights` is reached so Colab compute units are never wasted.
 */
export function shouldRunToolRlTonight(
	goals: AutopilotGoalsConfig,
	state: ToolRlSprintState,
	dateKey: string,
): { shouldRun: boolean; reason: string } {
	if (goals.learning.mode === "engine_perf" || goals.learning.mode === "knowledge_only") {
		return { shouldRun: false, reason: `learning.mode=${goals.learning.mode}` };
	}
	if (!goals.learning.toolRlEnabled) {
		return { shouldRun: false, reason: "learning.tool_rl_enabled=false" };
	}
	if (state.lastRunDate === dateKey) {
		return { shouldRun: false, reason: `already ran tool_rl sprint on ${dateKey}` };
	}
	if (state.bestPassRate >= goals.learning.toolRlTargetPassRate) {
		return {
			shouldRun: false,
			reason: `target pass rate met (${(state.bestPassRate * 100).toFixed(0)}% >= ${(goals.learning.toolRlTargetPassRate * 100).toFixed(0)}%)`,
		};
	}
	if (state.nightsRun >= goals.learning.toolRlMaxNights) {
		return {
			shouldRun: false,
			reason: `bounded sprint cap reached (${state.nightsRun}/${goals.learning.toolRlMaxNights} nights)`,
		};
	}
	return {
		shouldRun: true,
		reason: `sprint night ${state.nightsRun + 1}/${goals.learning.toolRlMaxNights} (best=${(state.bestPassRate * 100).toFixed(0)}%)`,
	};
}

function runSubprocessStreamed(
	cmd: string,
	args: string[],
	cwd: string,
	onLine: (line: string) => void,
	abortSignal?: AbortSignal,
): Promise<{ code: number; stdout: string; stderr: string }> {
	return new Promise((resolve, reject) => {
		const child = spawn(cmd, args, {
			cwd,
			stdio: ["ignore", "pipe", "pipe"],
			env: process.env,
		});
		let stdout = "";
		let stderr = "";
		const onAbort = () => {
			child.kill("SIGTERM");
		};
		if (abortSignal) {
			if (abortSignal.aborted) {
				child.kill("SIGTERM");
			} else {
				abortSignal.addEventListener("abort", onAbort, { once: true });
			}
		}
		child.stdout.on("data", (chunk: Buffer) => {
			const txt = chunk.toString("utf8");
			stdout += txt;
			for (const ln of txt.split("\n")) {
				if (ln.trim()) onLine(ln.trim());
			}
		});
		child.stderr.on("data", (chunk: Buffer) => {
			const txt = chunk.toString("utf8");
			stderr += txt;
			for (const ln of txt.split("\n")) {
				if (ln.trim()) onLine(`[stderr] ${ln.trim()}`);
			}
		});
		child.on("error", (err) => {
			abortSignal?.removeEventListener("abort", onAbort);
			reject(err);
		});
		child.on("close", (code) => {
			abortSignal?.removeEventListener("abort", onAbort);
			resolve({ code: code ?? 1, stdout, stderr });
		});
	});
}

export async function runKnowledgeConsolidation(params: {
	repoRoot: string;
	lookbackDays?: number;
	workDir?: string;
	skillsRoot?: string;
	appendExperiment?: boolean;
	onEvent?: (ev: AutopilotEvent) => void;
	abortSignal?: AbortSignal;
}): Promise<{ report: KnowledgeConsolidationReport; record: ExperimentRecord }> {
	const py = rlPythonBin();
	const script = path.join(params.repoRoot, "scripts", "rl", "consolidate_knowledge.py");
	const workDir = params.workDir ?? rlNightlyDir();
	const cliArgs = [
		script,
		"--repo-root",
		params.repoRoot,
		"--work-dir",
		workDir,
		"--lookback-days",
		String(params.lookbackDays ?? 14),
	];
	if (params.skillsRoot) {
		cliArgs.push("--skills-root", params.skillsRoot);
	}
	if (params.appendExperiment !== false) {
		cliArgs.push("--append-experiment");
	}
	params.onEvent?.({ message: `[learning] Running fast-layer knowledge & skill consolidation...` });
	const res = await runSubprocessStreamed(
		py,
		cliArgs,
		params.repoRoot,
		(ln) => params.onEvent?.({ message: `[consolidate] ${ln}` }),
		params.abortSignal,
	);
	if (res.code !== 0) {
		throw new Error(`consolidate_knowledge.py exited with code ${res.code}: ${res.stderr.slice(-400)}`);
	}
	const reportPath = path.join(workDir, "consolidation_latest.json");
	const report = JSON.parse(fs.readFileSync(reportPath, "utf8")) as KnowledgeConsolidationReport;
	const record: ExperimentRecord = {
		id: `consol-${Date.now()}`,
		timestamp: report.timestamp,
		commit: "runtime",
		model: "deepseek-v4.1-flash-1214-harex-h100-v1",
		category: "knowledge_consolidation",
		value_score: report.skills_updated.length,
		applicability_tags: ["skills", "memory", "pi_sessions"],
		hypothesis: "Consolidate verified daytime Pi session fixes and git lessons into local private SKILL.md playbooks.",
		files_changed: [],
		verdict: "PROMOTED",
		metrics: {
			sessions_scanned: report.sessions_scanned,
			skills_updated: report.skills_updated.length,
			repo_tasks_count: report.repo_tasks_count,
		},
		lesson: `Updated ${report.skills_updated.length} private local skills from ${report.sessions_scanned} Pi sessions (${report.repo_tasks_count} targeted RLVR tasks).`,
	};
	return { report, record };
}

export async function runToolRlSprintIteration(params: {
	repoRoot: string;
	goals: AutopilotGoalsConfig;
	dateKey: string;
	workDir?: string;
	onEvent?: (ev: AutopilotEvent) => void;
	abortSignal?: AbortSignal;
}): Promise<{ promoted: boolean; record: ExperimentRecord; sprintState: ToolRlSprintState }> {
	const workDir = params.workDir ?? rlNightlyDir();
	const py = rlPythonBin();
	const script = path.join(params.repoRoot, "scripts", "rl", "rl_nightly_sdk.py");
	const teacherDir = path.join(os.homedir(), "models", "deepseek-v4.1-flash-1214", "AREX-HAREX_H100_V1");

	params.onEvent?.({ message: "[learning] Acquiring exclusive GPU-0 lease for tool_rl sprint..." });
	const lease = await acquireGpuLease("autopilot_tool_rl_sprint");
	try {
		const cliArgs = [
			script,
			"--repo-root",
			params.repoRoot,
			"--work-dir",
			workDir,
			"--teacher-dir",
			teacherDir,
			"--model-id",
			params.goals.invariants.targetModel,
			"--colab-gpu",
			params.goals.learning.toolRlColabGpu,
			"--epochs",
			String(params.goals.learning.toolRlEpochs),
			"--lora-rank",
			String(params.goals.learning.toolRlLoraRank),
			"--max-val-kl",
			String(params.goals.learning.toolRlMaxValKl),
		];
		const res = await runSubprocessStreamed(
			py,
			cliArgs,
			params.repoRoot,
			(ln) => params.onEvent?.({ message: `[tool_rl] ${ln}` }),
			params.abortSignal,
		);
		if (res.code !== 0) {
			throw new Error(`rl_nightly_sdk.py exited with code ${res.code}: ${res.stderr.slice(-500)}`);
		}

		const summaryPath = path.join(workDir, "latest_rl_summary.json");
		const summary = fs.existsSync(summaryPath) ? JSON.parse(fs.readFileSync(summaryPath, "utf8")) : {};
		const promoted = Boolean(summary.promoted);
		const candRate = Number(summary.cand_pass_rate ?? 0);
		const prevState = loadSprintState(workDir);
		const nextBest = Math.max(prevState.bestPassRate, candRate);
		const nextNights = prevState.nightsRun + 1;
		let completedReason: string | null = null;
		if (nextBest >= params.goals.learning.toolRlTargetPassRate) {
			completedReason = `target_reached:${(nextBest * 100).toFixed(0)}%`;
		} else if (nextNights >= params.goals.learning.toolRlMaxNights) {
			completedReason = `max_nights_reached:${nextNights}`;
		}
		const sprintState: ToolRlSprintState = {
			nightsRun: nextNights,
			lastRunDate: params.dateKey,
			lastPassRate: candRate,
			bestPassRate: nextBest,
			lastVerdict: promoted ? "PROMOTED" : "REJECTED",
			activeAdapter: promoted ? (summary.adapter_path ?? prevState.activeAdapter) : prevState.activeAdapter,
			completedReason,
		};
		saveSprintState(sprintState, workDir);

		const record: ExperimentRecord = {
			id: `tool-rl-${summary.stamp ?? Date.now()}`,
			timestamp: new Date().toISOString(),
			commit: "runtime-lora",
			model: params.goals.invariants.targetModel,
			category: "tool_rl",
			value_score: promoted ? 5 : -1,
			applicability_tags: ["dsml", "tool_calling", "lora_safetensors", "grpo"],
			hypothesis: `Nightly L36..L39 GRPO LoRA sprint (night ${nextNights}/${params.goals.learning.toolRlMaxNights}).`,
			files_changed: summary.adapter_path ? [String(summary.adapter_path)] : [],
			verdict: promoted ? "PROMOTED" : "REJECTED_GATE",
			metrics: {
				base_passed: summary.base_passed ?? 0,
				cand_passed: summary.cand_passed ?? 0,
				cand_total: summary.cand_total ?? 10,
				final_val_kl: summary.rl_report?.final_val_kl ?? null,
			},
			lesson: String(summary.gate_detail ?? "Completed RLVR sprint iteration."),
		};
		appendExperimentRecord(params.repoRoot, record);
		return { promoted, record, sprintState };
	} finally {
		lease.release();
	}
}

export function getLearningStatus(repoRoot: string, workDir = rlNightlyDir()) {
	const sprintState = loadSprintState(workDir);
	const consolPath = path.join(workDir, "consolidation_latest.json");
	let consolidationLatest: KnowledgeConsolidationReport | null = null;
	if (fs.existsSync(consolPath)) {
		try {
			consolidationLatest = JSON.parse(fs.readFileSync(consolPath, "utf8")) as KnowledgeConsolidationReport;
		} catch {
			consolidationLatest = null;
		}
	}
	const skillsRoot = path.join(os.homedir(), ".agents", "skills");
	const learnedSkills: string[] = [];
	if (fs.existsSync(skillsRoot)) {
		for (const ent of fs.readdirSync(skillsRoot)) {
			if (ent.startsWith("airig-learned-") && fs.existsSync(path.join(skillsRoot, ent, "SKILL.md"))) {
				learnedSkills.push(ent);
			}
		}
	}
	const currentAdapter = path.join(os.homedir(), ".local", "share", "ai-rig", "adapters", "dsv41-pi-rl-current.safetensors");
	return {
		repoRoot,
		sprintState,
		consolidationLatest,
		learnedSkills: learnedSkills.sort(),
		currentAdapterExists: fs.existsSync(currentAdapter),
		currentAdapterPath: fs.existsSync(currentAdapter) ? currentAdapter : null,
	};
}
