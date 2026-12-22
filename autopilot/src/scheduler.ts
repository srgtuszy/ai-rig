import * as fs from "node:fs";
import * as path from "node:path";
import type { BenchTrialMetrics } from "./gates.ts";
import { type AutopilotGoalsConfig, loadGoalsConfig } from "./goals.ts";
import type { ExperimentRecord } from "./intel/knowledge.ts";
import {
	loadSprintState,
	runKnowledgeConsolidation,
	runToolRlSprintIteration,
	shouldRunToolRlTonight,
} from "./learning_runner.ts";
import { type AutopilotEvent, type AutopilotPhase, runAutopilotIteration } from "./loop.ts";
import { runAdvisoryModelScoutScan } from "./model_scout.ts";

function parseHhMmToMinutes(hhmm: string): number {
	const [hStr, mStr] = hhmm.split(":");
	const h = Number(hStr);
	const m = Number(mStr);
	if (!Number.isFinite(h) || !Number.isFinite(m)) return 0;
	return Math.max(0, Math.min(1439, h * 60 + m));
}

/**
 * Checks whether local minutes-since-midnight falls inside `[startMin, endMin)`,
 * handling wrap-around windows (e.g. `23:30` -> `05:30`) as well as same-day windows (`01:00` -> `05:30`).
 */
export function isWithinLocalWindow(now: Date, startHhMm: string, endHhMm: string): boolean {
	const cur = now.getHours() * 60 + now.getMinutes();
	const start = parseHhMmToMinutes(startHhMm);
	const end = parseHhMmToMinutes(endHhMm);
	if (start === end) return false;
	if (start < end) {
		return cur >= start && cur < end;
	}
	return cur >= start || cur < end;
}

export function writeNightlyReport(
	repoRoot: string,
	dateKey: string,
	records: ExperimentRecord[],
): string {
	const dir = path.join(repoRoot, "knowledge", "nightly_reports");
	fs.mkdirSync(dir, { recursive: true });
	const outPath = path.join(dir, `${dateKey}.md`);

	const promoted = records.filter((r) => r.verdict === "PROMOTED" || r.verdict === "STAGED");
	const lines: string[] = [
		`# AI-Rig Nightly Self-Improvement Digest — ${dateKey}`,
		"",
		`- **Total Experiments Run**: ${records.length}`,
		`- **Promoted / Staged**: ${promoted.length}`,
		`- **Rejected by Gates**: ${records.length - promoted.length}`,
		"",
		"## Experiment Summary",
		"",
		"| ID | Category | Verdict | Hypothesis | Lesson |",
		"| :--- | :--- | :--- | :--- | :--- |",
	];
	for (const r of records) {
		lines.push(
			`| \`${r.id}\` | \`${r.category}\` | **${r.verdict}** | ${r.hypothesis.replaceAll("|", "\\|")} | ${r.lesson.replaceAll("|", "\\|").slice(0, 180)} |`,
		);
	}
	lines.push("");
	fs.writeFileSync(outPath, lines.join("\n"), "utf8");
	return outPath;
}

export interface IdleCheckParams {
	activeDecodeSlots: number;
	lastRequestMs: number;
	nowMs: number;
	minIdleMinutes: number;
	lastAutopilotFinishMs?: number;
	selfTrafficGraceMs?: number;
}

/**
 * Determines whether `:8091` is idle enough to admit a nightly Autopilot iteration.
 * Never interrupts active decoding, and respects `minIdleMinutes` for real user traffic,
 * while ignoring Autopilot's own recent Phase A / baseline / release requests so
 * consecutive nightly iterations do not self-throttle for 15 minutes each.
 */
export function isServerIdleForAutopilot(params: IdleCheckParams): boolean {
	if (params.activeDecodeSlots > 0) return false;
	if (params.lastRequestMs <= 0) return true;
	const graceMs = params.selfTrafficGraceMs ?? 5_000;
	if (
		typeof params.lastAutopilotFinishMs === "number" &&
		params.lastAutopilotFinishMs > 0 &&
		params.lastRequestMs <= params.lastAutopilotFinishMs + graceMs
	) {
		return true;
	}
	return params.nowMs - params.lastRequestMs >= params.minIdleMinutes * 60_000;
}

export class NightlyAutopilotScheduler {
	private repoRoot: string;
	private airigBaseUrl: string;
	private onEvent: (ev: AutopilotEvent) => void;
	private timer: NodeJS.Timeout | null = null;
	private running = false;
	private abortController: AbortController | null = null;
	private phase: AutopilotPhase = "IDLE";
	private recentLogs: string[] = [];

	private currentNightKey = "";
	private iterationsTonight = 0;
	private consecutiveFailuresTonight = 0;
	private recordsTonight: ExperimentRecord[] = [];
	private cachedBaselineTonight: { arch: string; metrics: BenchTrialMetrics } | null = null;
	private lastAutopilotFinishMs = 0;
	private lastScoutDateKey = "";
	private lastConsolidationDateKey = "";

	constructor(params: {
		repoRoot: string;
		airigBaseUrl?: string;
		onEvent?: (ev: AutopilotEvent) => void;
	}) {
		this.repoRoot = params.repoRoot;
		this.airigBaseUrl = (params.airigBaseUrl ?? "http://127.0.0.1:8091").replace(/\/+$/, "");
		this.onEvent = (ev) => {
			if (ev.phase) this.phase = ev.phase;
			if (ev.message) {
				this.recentLogs.push(ev.message);
				if (this.recentLogs.length > 250) this.recentLogs.shift();
			}
			params.onEvent?.(ev);
		};
	}

	public getState() {
		return {
			running: this.running,
			phase: this.phase,
			iterationsTonight: this.iterationsTonight,
			consecutiveFailuresTonight: this.consecutiveFailuresTonight,
			recentLogs: this.recentLogs,
		};
	}

	public start(): void {
		if (this.timer) return;
		this.timer = setInterval(() => {
			this.tick().catch((err) => {
				this.onEvent({ message: `[scheduler] Tick error: ${err instanceof Error ? err.message : String(err)}` });
			});
		}, 60_000);
		this.timer.unref();
	}

	public stop(): void {
		if (this.timer) {
			clearInterval(this.timer);
			this.timer = null;
		}
		this.abortActiveRun();
	}

	public abortActiveRun(): void {
		if (this.abortController) {
			this.abortController.abort();
			this.onEvent({ phase: "ABORTED", message: "[scheduler] Abort signal sent to active run." });
		}
	}

	public async triggerManualIteration(options?: { mockGpu?: boolean }): Promise<void> {
		if (this.running) {
			throw new Error("An Autopilot iteration is already in progress");
		}
		const goals = loadGoalsConfig(this.repoRoot);
		await this.executeSingleIteration(goals, Boolean(options?.mockGpu));
	}

	public async triggerKnowledgeConsolidation(): Promise<ReturnType<typeof runKnowledgeConsolidation>> {
		const goals = loadGoalsConfig(this.repoRoot);
		const out = await runKnowledgeConsolidation({
			repoRoot: this.repoRoot,
			lookbackDays: goals.learning.lookbackDays,
			onEvent: this.onEvent,
		});
		this.recordsTonight.push(out.record);
		return out;
	}

	public async triggerToolRlSprint(): Promise<void> {
		if (this.running) {
			throw new Error("An Autopilot iteration is already in progress");
		}
		const goals = loadGoalsConfig(this.repoRoot);
		const now = new Date();
		const dateKey = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
		await this.executeToolRlSprint(goals, dateKey);
	}

	private async executeToolRlSprint(goals: AutopilotGoalsConfig, dateKey: string): Promise<void> {
		this.running = true;
		this.abortController = new AbortController();
		try {
			// Refresh fast-layer repo tasks & learned skills right before RLVR rollouts (zero GPU)
			if (goals.learning.consolidateKnowledgeNightly && this.lastConsolidationDateKey !== dateKey) {
				this.lastConsolidationDateKey = dateKey;
				const consol = await runKnowledgeConsolidation({
					repoRoot: this.repoRoot,
					lookbackDays: goals.learning.lookbackDays,
					onEvent: this.onEvent,
					abortSignal: this.abortController.signal,
				}).catch((err) => {
					this.onEvent({
						message: `[learning] Pre-RL knowledge consolidation failed: ${err instanceof Error ? err.message : String(err)}`,
					});
					return null;
				});
				if (consol?.record) this.recordsTonight.push(consol.record);
			}
			const out = await runToolRlSprintIteration({
				repoRoot: this.repoRoot,
				goals,
				dateKey,
				onEvent: this.onEvent,
				abortSignal: this.abortController.signal,
			});
			this.recordsTonight.push(out.record);
			if (out.promoted) {
				this.consecutiveFailuresTonight = 0;
			}
		} finally {
			this.lastAutopilotFinishMs = Date.now();
			this.running = false;
			this.abortController = null;
			this.phase = "IDLE";
		}
	}

	private async checkServerIdleForNightly(goals: AutopilotGoalsConfig): Promise<boolean> {
		try {
			const res = await fetch(`${this.airigBaseUrl}/v1/status`, { signal: AbortSignal.timeout(3_000) });
			if (!res.ok) return false;
			const st = (await res.json()) as any;
			const activeDecodeSlots = Number(st?.scheduler?.active_decode_slots ?? 0);
			const lastRequestMs = Number(st?.last_request_ms ?? 0);
			return isServerIdleForAutopilot({
				activeDecodeSlots,
				lastRequestMs,
				nowMs: Date.now(),
				minIdleMinutes: goals.schedule.minIdleMinutes,
				lastAutopilotFinishMs: this.lastAutopilotFinishMs,
			});
		} catch {
			return false;
		}
	}

	private async executeSingleIteration(goals: AutopilotGoalsConfig, mockGpu: boolean): Promise<void> {
		this.running = true;
		this.abortController = new AbortController();
		try {
			const out = await runAutopilotIteration({
				repoRoot: this.repoRoot,
				airigBaseUrl: this.airigBaseUrl,
				goals,
				cachedBaseline: this.cachedBaselineTonight,
				mockGpu,
				abortSignal: this.abortController.signal,
				onEvent: this.onEvent,
			});
			if (out.nextBaseline) {
				this.cachedBaselineTonight = out.nextBaseline;
			}
			if (out.record) {
				this.recordsTonight.push(out.record);
				if (out.promoted) {
					this.consecutiveFailuresTonight = 0;
				} else {
					this.consecutiveFailuresTonight += 1;
				}
			}
		} finally {
			this.lastAutopilotFinishMs = Date.now();
			this.running = false;
			this.abortController = null;
			this.phase = "IDLE";
		}
	}

	private async tick(): Promise<void> {
		if (this.running) return;
		const now = new Date();
		const dateKey = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
		const goals = loadGoalsConfig(this.repoRoot);

		if (this.currentNightKey !== dateKey) {
			if (this.currentNightKey && this.recordsTonight.length > 0) {
				writeNightlyReport(this.repoRoot, this.currentNightKey, this.recordsTonight);
			}
			this.currentNightKey = dateKey;
			this.iterationsTonight = 0;
			this.consecutiveFailuresTonight = 0;
			this.recordsTonight = [];
			this.cachedBaselineTonight = null;
			this.lastAutopilotFinishMs = 0;
		}

		// Daily Fast-Layer Knowledge & Skill Consolidation (zero GPU, auto-discovered SKILL.md playbooks)
		if (
			goals.learning.consolidateKnowledgeNightly &&
			this.lastConsolidationDateKey !== dateKey &&
			isWithinLocalWindow(now, goals.learning.consolidationLocal, goals.schedule.windowEndLocal)
		) {
			this.lastConsolidationDateKey = dateKey;
			this.onEvent({ message: `[learning] Running daily fast-layer knowledge consolidation (${dateKey})...` });
			const consol = await runKnowledgeConsolidation({
				repoRoot: this.repoRoot,
				lookbackDays: goals.learning.lookbackDays,
				onEvent: this.onEvent,
			}).catch((err) => {
				this.onEvent({
					message: `[learning] Daily consolidation failed: ${err instanceof Error ? err.message : String(err)}`,
				});
				return null;
			});
			if (consol?.record) this.recordsTonight.push(consol.record);
		}

		// Daily 05:45 Advisory Model Scout scan (suggestion-only, zero GPU needed)
		if (
			goals.modelScout.enabled &&
			this.lastScoutDateKey !== dateKey &&
			isWithinLocalWindow(now, goals.schedule.modelScoutLocal, goals.schedule.windowEndLocal)
		) {
			this.lastScoutDateKey = dateKey;
			this.onEvent({ message: `[scout] Running daily advisory Model Watch scan (${dateKey})...` });
			await runAdvisoryModelScoutScan(this.repoRoot, goals.modelScout.watchedOrgs).catch(() => {});
			if (this.recordsTonight.length > 0) {
				const reportPath = writeNightlyReport(this.repoRoot, dateKey, this.recordsTonight);
				this.onEvent({ message: `[scheduler] Wrote morning digest to ${reportPath}` });
			}
		}

		if (!goals.schedule.enabled) return;
		if (goals.learning.mode === "knowledge_only") return;
		if (!isWithinLocalWindow(now, goals.schedule.windowStartLocal, goals.schedule.windowCutoffLocal)) {
			return;
		}
		if (this.iterationsTonight >= goals.schedule.maxIterationsPerNight) return;
		if (this.consecutiveFailuresTonight >= goals.schedule.maxConsecutiveFailures) return;

		const isIdle = await this.checkServerIdleForNightly(goals);
		if (!isIdle) return;

		// Unified mode selector: run bounded `tool_rl` sprint (at most 1/night until >= 9/10 or cap),
		// then hand remaining nightly iterations back to `engine_perf`.
		const rlDecision = shouldRunToolRlTonight(goals, loadSprintState(), dateKey);
		if (rlDecision.shouldRun) {
			this.iterationsTonight += 1;
			this.onEvent({
				message: `[scheduler] Nightly window active & idle — running unified tool_rl sprint (${rlDecision.reason})`,
			});
			await this.executeToolRlSprint(goals, dateKey);
			return;
		}
		if (goals.learning.mode === "tool_rl") {
			return;
		}

		this.iterationsTonight += 1;
		this.onEvent({
			message: `[scheduler] Nightly window active & :8091 idle >= ${goals.schedule.minIdleMinutes}m — launching engine_perf iteration ${this.iterationsTonight}/${goals.schedule.maxIterationsPerNight} (tool_rl skipped: ${rlDecision.reason})`,
		});
		await this.executeSingleIteration(goals, false);
	}
}
