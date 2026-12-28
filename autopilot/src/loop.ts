import * as fs from "node:fs";
import * as path from "node:path";
import type { Model } from "@earendil-works/pi-ai";
import {
	createAgentSession,
	DefaultResourceLoader,
	getAgentDir,
	ModelRuntime,
	SessionManager,
	SettingsManager,
} from "@earendil-works/pi-coding-agent";
import { captureLiveBaselineBench, runPhaseBMetalGauntlet } from "./bench_runner.ts";
import type { BenchTrialMetrics, GateEvaluationResult } from "./gates.ts";
import { type AutopilotGoalsConfig, loadGoalsConfig } from "./goals.ts";
import { appendExperimentRecord, type ExperimentRecord, loadExperimentHistory } from "./intel/knowledge.ts";
import {
	type AutopilotToolSessionState,
	buildAutopilotTools,
	type CandidateSubmission,
} from "./tools.ts";
import { auditWorktreeDiff, createExperimentWorktree, removeExperimentWorktree } from "./worktree.ts";

export type AutopilotPhase =
	| "IDLE"
	| "PHASE_A_DIAGNOSE_EDIT"
	| "PHASE_B_METAL_BENCH"
	| "PHASE_C_POSTMORTEM"
	| "ABORTED";

export interface AutopilotEvent {
	phase?: AutopilotPhase;
	iterationLabel?: string;
	message?: string;
	experimentsUpdated?: boolean;
}

export interface AutopilotIterationOptions {
	repoRoot: string;
	expId?: string;
	airigBaseUrl?: string;
	goals?: AutopilotGoalsConfig;
	cachedBaseline?: { arch: string; metrics: BenchTrialMetrics } | null;
	mockGpu?: boolean;
	abortSignal?: AbortSignal;
	onEvent?: (ev: AutopilotEvent) => void;
	/**
	 * Optional deterministic hook for capturing a fresh pre-Phase-A baseline in tests.
	 */
	captureBaselineHook?: () => Promise<{ arch: string; metrics: BenchTrialMetrics }>;
	/**
	 * Optional deterministic driver used by unit tests and `--dry-run-synthetic`
	 * to exercise the full worktree -> sandbox -> diff audit -> Phase B -> experiments.jsonl
	 * loop without requiring a live LLM completion turn.
	 */
	syntheticDriver?: (ctx: {
		worktreeDir: string;
		baselineTrajectoryIds: string[];
		submit: (sub: CandidateSubmission) => void;
	}) => Promise<void>;
}

export interface AutopilotIterationOutcome {
	expId: string;
	submitted: CandidateSubmission | null;
	gate?: GateEvaluationResult;
	promoted: boolean;
	record?: ExperimentRecord;
	nextBaseline?: { arch: string; metrics: BenchTrialMetrics } | null;
}

function nextExperimentId(repoRoot: string): string {
	const hist = loadExperimentHistory(repoRoot);
	const num = String(hist.length + 1).padStart(3, "0");
	const dateTag = new Date().toISOString().slice(0, 10).replaceAll("-", "");
	return `exp-${num}-${dateTag}`;
}

async function resolveLocalAiRigModel(
	modelRuntime: ModelRuntime,
	targetModelId: string,
	airigBaseUrl: string,
): Promise<Model<any>> {
	if (!modelRuntime.hasConfiguredAuth("ai-rig")) {
		await modelRuntime.setRuntimeApiKey("ai-rig", "local-ai-rig").catch(() => {});
	}

	const configured =
		modelRuntime.getModel("ai-rig", targetModelId) ??
		modelRuntime.getModels("ai-rig")[0];
	if (configured) {
		return {
			...configured,
			maxTokens: Math.min(configured.maxTokens || 4096, 4096),
		};
	}

	const v1Url = `${airigBaseUrl.replace(/\/+$/, "")}/v1`;
	const fallback: Model<"openai-completions"> = {
		id: targetModelId,
		name: `AI-Rig Local (${targetModelId})`,
		api: "openai-completions",
		provider: "ai-rig",
		baseUrl: v1Url,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		reasoning: true,
		contextWindow: 262144,
		maxTokens: 4096,
	};
	return fallback;
}

export interface PhaseASteerContext {
	turnCount: number;
	maxTurns: number;
	editsApplied: number;
	lastCpuChecksPassed: boolean;
	submitted: boolean;
}

/**
 * Computes a targeted mid-phase steering message to prevent Phase A analysis paralysis
 * (e.g. spending all 18 turns calling read-only tools without ever editing or compiling).
 */
export function computePhaseASteerMessage(ctx: PhaseASteerContext): string | null {
	if (ctx.submitted) return null;
	const maxTurns = Math.max(6, ctx.maxTurns);
	const editDeadlineTurn = Math.max(4, Math.floor(maxTurns * 0.5));
	const finalEditTurn = Math.min(maxTurns - 4, editDeadlineTurn + 3);
	const checkTurn = Math.max(editDeadlineTurn + 2, maxTurns - 4);
	const submitTurn = Math.max(checkTurn + 1, maxTurns - 2);

	if (ctx.editsApplied === 0 && ctx.turnCount === editDeadlineTurn) {
		return (
			`PHASE A BUDGET CHECK (turn ${ctx.turnCount}/${maxTurns}): 0 edits applied so far. ` +
			`Stop broad code/trajectory exploration, commit to your strongest concrete hypothesis, ` +
			`and call edit_worktree_file within the next 1-2 turns.`
		);
	}
	if (ctx.editsApplied === 0 && ctx.turnCount === finalEditTurn && finalEditTurn !== editDeadlineTurn) {
		return (
			`FINAL EDIT WARNING (turn ${ctx.turnCount}/${maxTurns}): Still 0 edits applied. ` +
			`Apply one minimal surgical edit via edit_worktree_file on THIS turn so you have remaining turns ` +
			`for run_cpu_checks and submit_candidate_experiment.`
		);
	}
	if (ctx.editsApplied > 0 && !ctx.lastCpuChecksPassed && ctx.turnCount === checkTurn) {
		return (
			`PHASE A CHECKPOINT (turn ${ctx.turnCount}/${maxTurns}): You have ${ctx.editsApplied} edit(s) applied ` +
			`but run_cpu_checks has not passed yet. Call run_cpu_checks now.`
		);
	}
	if (ctx.editsApplied > 0 && ctx.lastCpuChecksPassed && ctx.turnCount === submitTurn) {
		return (
			`PHASE A SUBMIT NOW (turn ${ctx.turnCount}/${maxTurns}): run_cpu_checks is green. ` +
			`Call submit_candidate_experiment immediately.`
		);
	}
	return null;
}

function loadFrozenTier0SystemPrompt(repoRoot: string, goals: AutopilotGoalsConfig): string {
	const tier0Path = path.join(repoRoot, "knowledge", "tier0_core.md");
	const tier0 = fs.existsSync(tier0Path) ? fs.readFileSync(tier0Path, "utf8").trim() : "";
	const profile = goals.profiles[goals.activeProfile] ?? goals.profiles.max_speed_preserve_quant;
	const maxTurns = goals.sandbox.maxTurnsPerPhase;
	const editByTurn = Math.max(4, Math.floor(maxTurns * 0.5));

	return [
		tier0,
		"",
		"## Unattended Autopilot Contract (FROZEN PREFIX — DO NOT VIOLATE)",
		`- Active Goal Profile: \`${profile.name}\` — ${profile.description}`,
		`- Goal Weights: decode=${profile.decodeWeight}, prefill=${profile.prefillWeight}, mxfp4_headroom=${profile.mxfp4HeadroomWeight}`,
		`- Hard Quant Floors: 100% Q8_0+F32 dense trunk (>= ${goals.invariants.minDenseVramMb} MiB), >= ${goals.invariants.minBankAMxfp4Experts} Bank A native MXFP4 experts, ScreenedLmHead Top-512 exact rescoring, VmSwap == 0, free VRAM >= ${goals.invariants.minFreeVramMb} MiB.`,
		`- Sandbox Rules: Modify ONLY writable engine crates (<= ${goals.sandbox.maxFilesChanged} files, <= ${goals.sandbox.maxLinesChanged} changed lines). Tests, Cargo.toml, build.rs, bins, config, and autopilot are strictly read-only.`,
		`- Hard Turn Budget (${maxTurns} turns max — DO NOT EXHAUST IT READING):`,
		`  - Turns 1–${Math.max(3, editByTurn - 2)}: Diagnose quickly (1× inspect_trajectories, 1–2× query_trajectory_detail, 1–2× search_rig_knowledge, targeted code_intel/read_worktree_file).`,
		`  - By Turn ${editByTurn}: You MUST commit to ONE surgical hypothesis and apply it via edit_worktree_file.`,
		`  - Turns ${editByTurn + 1}–${maxTurns}: Run run_cpu_checks, fix any warnings/errors, and call submit_candidate_experiment.`,
		"- Required Workflow:",
		"  1. Call `inspect_trajectories` and `query_trajectory_detail` to find the highest-impact exposed critical-path bottleneck and lowest SOL% lane.",
		"  2. Call `search_rig_knowledge` to check playbooks and `REJECTED_*` prior experiments so you never repeat a dead end.",
		"  3. Use `code_intel` and `read_worktree_file` to inspect exact symbols/lines (and `inspect_hsaco` if touching HIP kernels).",
		"  4. Apply a minimal surgical optimization via `edit_worktree_file`.",
		"  5. Verify 0 warnings and passing CPU unit tests via `run_cpu_checks`.",
		"  6. Submit via `submit_candidate_experiment` with falsifiable hypothesis, trajectory evidence, roofline math, and checked prior experiment IDs.",
	].join("\n");
}

/**
 * Executes a complete 3-Phase Self-Improving Iteration:
 * - Phase A (Brain Online on `:8091`): Diagnose trajectories, search playbooks/lessons, edit isolated git worktree, verify 0-warning CPU build & HSACO.
 * - Phase B (Exclusive GPU-0 Metal Lease): Trusted GPU tests + N=3 profiled benchmark + Strongest-Quant & Fidelity Gates + Atomic Auto Hot-Swap.
 * - Phase C (Brain Online on `:8091`): Record grounded post-mortem lesson into `knowledge/experiments.jsonl` and clean up worktree.
 */
export async function runAutopilotIteration(
	opts: AutopilotIterationOptions,
): Promise<AutopilotIterationOutcome> {
	const goals = opts.goals ?? loadGoalsConfig(opts.repoRoot);
	const expId = opts.expId ?? nextExperimentId(opts.repoRoot);
	const airigBaseUrl = (opts.airigBaseUrl ?? "http://127.0.0.1:8091").replace(/\/+$/, "");
	const sharedCargoTargetDir = path.join(opts.repoRoot, ".airig-lab", "target-shared");
	fs.mkdirSync(sharedCargoTargetDir, { recursive: true });

	const emit = (ev: AutopilotEvent) => opts.onEvent?.(ev);
	const log = (message: string) => emit({ message: `[${expId}] ${message}` });

	const worktree = createExperimentWorktree(
		opts.repoRoot,
		expId,
		goals.sandbox,
		goals.promotion.stagingBranch,
	);
	const toolState: AutopilotToolSessionState = {
		lastCpuChecksPassed: false,
		lastCpuCheckSummary: "",
		compileAttempts: 0,
		editsApplied: 0,
		readCalls: 0,
		submitted: null,
		recordedLesson: null,
	};
	let turnCount = 0;
	let turnBudgetReached = false;
	let transcriptPath: string | null = null;

	try {
		// ================= PRE-PHASE A: FRESH LAYER_TIMELINE BASELINE (ITERATION 1) =================
		let resolvedBaseline = opts.cachedBaseline ?? null;
		if (!resolvedBaseline && (opts.captureBaselineHook || (!opts.mockGpu && !opts.syntheticDriver))) {
			emit({
				phase: "PHASE_A_DIAGNOSE_EDIT",
				iterationLabel: expId,
				message: `[${expId}] Capturing fresh N=${goals.promotion.measuredTrials} layer_timeline baseline trajectories on :8091 before Phase A...`,
			});
			resolvedBaseline = opts.captureBaselineHook
				? await opts.captureBaselineHook()
				: await captureLiveBaselineBench({
						repoRoot: opts.repoRoot,
						sharedCargoTargetDir,
						goals,
						airigBaseUrl,
						tag: "baseline",
						onLog: log,
					});
			log(
				`Baseline ready: decode=${resolvedBaseline.metrics.decodeTokS.toFixed(2)} tok/s, ` +
					`prefill=${resolvedBaseline.metrics.prefillTokS.toFixed(1)} tok/s, ` +
					`trajectories=[${resolvedBaseline.metrics.trajectoryIds.join(", ")}]`,
			);
		}
		const baselineTrajectoryIds = resolvedBaseline?.metrics.trajectoryIds ?? [];

		// ================= PHASE A: BRAIN-ONLINE DIAGNOSIS & SANDBOXED AUTHORING =================
		emit({
			phase: "PHASE_A_DIAGNOSE_EDIT",
			iterationLabel: expId,
			message: `[${expId}] Phase A started in isolated worktree ${worktree.worktreeDir}`,
		});

		if (opts.syntheticDriver) {
			await opts.syntheticDriver({
				worktreeDir: worktree.worktreeDir,
				baselineTrajectoryIds,
				submit: (sub) => {
					toolState.lastCpuChecksPassed = true;
					toolState.submitted = sub;
				},
			});
		} else {
			const authoringTools = buildAutopilotTools(
				{
					repoRoot: opts.repoRoot,
					worktreeDir: worktree.worktreeDir,
					expId,
					airigBaseUrl,
					goals,
					sharedCargoTargetDir,
					mockGpu: opts.mockGpu,
					getTurnContext: () => ({ turnCount, maxTurns: goals.sandbox.maxTurnsPerPhase }),
					onLog: log,
					onCandidateSubmitted: (sub) => {
						log(`Candidate submitted: ${sub.hypothesis}`);
					},
				},
				toolState,
				{ phase: "authoring" },
			);

			const agentDir = getAgentDir();
			const settingsManager = SettingsManager.create(worktree.worktreeDir, agentDir);
			const modelRuntime = await ModelRuntime.create({ allowModelNetwork: false });
			const model = await resolveLocalAiRigModel(
				modelRuntime,
				goals.invariants.targetModel,
				airigBaseUrl,
			);

			const frozenPrompt = loadFrozenTier0SystemPrompt(opts.repoRoot, goals);
			const loader = new DefaultResourceLoader({
				cwd: worktree.worktreeDir,
				agentDir,
				settingsManager,
				noExtensions: true,
				disabledBuiltinExtensions: ["mcp"],
				noPromptTemplates: true,
				noThemes: true,
				additionalSkillPaths: [
					path.join(opts.repoRoot, ".pi", "skills"),
					path.join(opts.repoRoot, ".agents", "skills"),
				],
				systemPrompt: frozenPrompt,
			});
			await loader.reload();

			const sessionLogDir = path.join(opts.repoRoot, ".airig-lab", "logs", expId);
			fs.mkdirSync(sessionLogDir, { recursive: true });
			const sessionManager = SessionManager.create(worktree.worktreeDir, sessionLogDir);
			transcriptPath = sessionManager.getSessionFile() ?? sessionLogDir;
			log(`Phase A transcript logging to ${transcriptPath}`);

			const { session } = await createAgentSession({
				cwd: worktree.worktreeDir,
				agentDir,
				modelRuntime,
				model,
				thinkingLevel: "high",
				noTools: "builtin",
				tools: authoringTools.map((t) => t.name),
				customTools: authoringTools,
				resourceLoader: loader,
				sessionManager,
				settingsManager,
			});

			const steeredTurns = new Set<number>();
			const unsub = session.subscribe((ev: any) => {
				if (opts.abortSignal?.aborted) {
					session.abort().catch(() => {});
					return;
				}
				if (ev.type === "turn_start") {
					turnCount += 1;
					log(`Phase A turn ${turnCount}/${goals.sandbox.maxTurnsPerPhase}`);
					if (turnCount > goals.sandbox.maxTurnsPerPhase) {
						turnBudgetReached = true;
						log("Turn budget reached; aborting Phase A session.");
						session.abort().catch(() => {});
						return;
					}
					if (!steeredTurns.has(turnCount)) {
						const steerMsg = computePhaseASteerMessage({
							turnCount,
							maxTurns: goals.sandbox.maxTurnsPerPhase,
							editsApplied: toolState.editsApplied,
							lastCpuChecksPassed: toolState.lastCpuChecksPassed,
							submitted: Boolean(toolState.submitted),
						});
						if (steerMsg) {
							steeredTurns.add(turnCount);
							log(`Steering Phase A: ${steerMsg}`);
							session.steer(steerMsg).catch(() => {});
						}
					}
				} else if (ev.type === "tool_execution_start") {
					log(`Tool -> ${ev.toolName}`);
				} else if (ev.type === "turn_end" && toolState.submitted) {
					session.abort().catch(() => {});
				}
			});

			try {
				const baselineHint =
					baselineTrajectoryIds.length > 0
						? ` Fresh layer_timeline baseline trajectories captured for this run: [${baselineTrajectoryIds.join(", ")}] — inspect them with query_trajectory_detail alongside daytime workload_shapes.`
						: "";
				const editByTurn = Math.max(4, Math.floor(goals.sandbox.maxTurnsPerPhase * 0.5));
				await session.prompt(
					`Begin experiment ${expId}.${baselineHint} Inspect recent AI-Rig trajectories and workload shapes, consult the playbooks and experiments.jsonl, identify one concrete exposed bottleneck with room on the hardware SOL% roofline, apply a surgical edit via edit_worktree_file by turn ${editByTurn} (budget: ${goals.sandbox.maxTurnsPerPhase} turns total), verify 0 warnings via run_cpu_checks, and call submit_candidate_experiment.`,
				);
				for (let retry = 0; retry < 2; retry++) {
					if (
						toolState.submitted ||
						turnBudgetReached ||
						opts.abortSignal?.aborted ||
						turnCount >= goals.sandbox.maxTurnsPerPhase - 1
					) {
						break;
					}
					const nudge =
						toolState.editsApplied === 0
							? `Your last turn ended without a tool call (0 edits applied so far, turn ${turnCount}/${goals.sandbox.maxTurnsPerPhase}). Do NOT write prose explanations — call edit_worktree_file NOW with one minimal surgical optimization, then run run_cpu_checks and submit_candidate_experiment.`
							: !toolState.lastCpuChecksPassed
								? `Your last turn ended with ${toolState.editsApplied} edit(s) applied but unverified. Call run_cpu_checks NOW.`
								: `run_cpu_checks passed. Call submit_candidate_experiment NOW.`;
					log(`Phase A recovery prompt (${retry + 1}/2): ${nudge}`);
					await session.prompt(nudge);
				}
			} finally {
				transcriptPath = sessionManager.getSessionFile() ?? transcriptPath;
				unsub();
				session.dispose();
			}
		}

		if (opts.abortSignal?.aborted) {
			emit({ phase: "ABORTED", message: `[${expId}] Aborted before Phase B.` });
			return { expId, submitted: null, promoted: false, nextBaseline: resolvedBaseline };
		}

		const diffAudit = auditWorktreeDiff(worktree.worktreeDir, goals.sandbox);
		if (!toolState.submitted || !diffAudit.ok || diffAudit.filesChanged.length === 0) {
			const verdict =
				turnBudgetReached && !toolState.submitted
					? "ABORTED_TURN_BUDGET"
					: !toolState.submitted
						? "REJECTED_UNSUBMITTED"
						: !diffAudit.ok
							? "REJECTED_POLICY"
							: "REJECTED_UNSUBMITTED";
			const why =
				turnBudgetReached && !toolState.submitted
					? `Phase A hit turn budget (${goals.sandbox.maxTurnsPerPhase} turns, ${toolState.editsApplied} edits, ${toolState.readCalls} read calls) without submitting a verified candidate`
					: !toolState.submitted
						? `Agent finished Phase A without submitting a verified candidate (${toolState.editsApplied} edits, ${toolState.readCalls} read calls)`
						: !diffAudit.ok
							? `Diff policy failed (${diffAudit.violations.join("; ")})`
							: "Worktree had 0 changed files after submission";
			log(`Skipping Phase B: ${why}`);
			const rec: ExperimentRecord = {
				id: expId,
				timestamp: new Date().toISOString(),
				commit: worktree.baseCommit.slice(0, 8),
				model: goals.invariants.targetModel,
				category: toolState.submitted?.category ?? "unsubmitted",
				stage: "bootstrap_compile",
				value_score: -0.3,
				applicability_tags: diffAudit.filesChanged,
				hypothesis: toolState.submitted?.hypothesis ?? "Unsubmitted Phase A exploration",
				files_changed: diffAudit.filesChanged,
				verdict,
				metrics: {
					turns_used: Math.min(turnCount, goals.sandbox.maxTurnsPerPhase),
					edits_applied: toolState.editsApplied,
					read_calls: toolState.readCalls,
					...(transcriptPath ? { transcript_path: transcriptPath } : {}),
				},
				lesson: `${why}. ${toolState.lastCpuCheckSummary.slice(0, 240)}`.trim(),
			};
			appendExperimentRecord(opts.repoRoot, rec);
			emit({ phase: "IDLE", experimentsUpdated: true, message: `[${expId}] Recorded ${rec.verdict}` });
			return {
				expId,
				submitted: toolState.submitted,
				promoted: false,
				record: rec,
				nextBaseline: resolvedBaseline,
			};
		}

		// ================= PHASE B: EXCLUSIVE GPU-0 BENCHMARK & HOT-SWAP GATE =================
		emit({
			phase: "PHASE_B_METAL_BENCH",
			iterationLabel: expId,
			message: `[${expId}] Phase B starting exclusive GPU-0 benchmark gauntlet...`,
		});

		const phaseB = await runPhaseBMetalGauntlet({
			repoRoot: opts.repoRoot,
			worktreeDir: worktree.worktreeDir,
			sharedCargoTargetDir,
			expId,
			hypothesis: toolState.submitted.hypothesis,
			goals,
			diffAudit,
			airigBaseUrl,
			cachedBaseline: resolvedBaseline,
			mockGpu: opts.mockGpu,
			onLog: log,
		});

		// ================= PHASE C: POST-MORTEM EPISODIC MEMORY UPDATE =================
		emit({
			phase: "PHASE_C_POSTMORTEM",
			iterationLabel: expId,
			message: `[${expId}] Phase C recording post-mortem (${phaseB.gate.verdict})...`,
		});

		const promoted = Boolean(phaseB.gate.passed && (phaseB.promotion?.ok ?? opts.mockGpu));
		const finalVerdict =
			phaseB.gate.passed && phaseB.promotion && !phaseB.promotion.ok
				? "REJECTED_INVARIANT"
				: phaseB.gate.verdict;

		const defaultLesson = [
			`${finalVerdict}: ${phaseB.gate.reasons.join("; ")}.`,
			`Baseline decode=${phaseB.baseline.decodeTokS.toFixed(2)} tok/s, prefill=${phaseB.baseline.prefillTokS.toFixed(1)} tok/s ->`,
			`Candidate decode=${phaseB.candidate.decodeTokS.toFixed(2)} tok/s (${phaseB.gate.decodeDeltaPct >= 0 ? "+" : ""}${phaseB.gate.decodeDeltaPct.toFixed(2)}%),`,
			`prefill=${phaseB.candidate.prefillTokS.toFixed(1)} tok/s (${phaseB.gate.prefillDeltaPct >= 0 ? "+" : ""}${phaseB.gate.prefillDeltaPct.toFixed(2)}%),`,
			`Bank A MXFP4=${phaseB.candidate.quant.bankAMxfp4Experts}.`,
			phaseB.promotion ? phaseB.promotion.reason : "",
		]
			.filter(Boolean)
			.join(" ");

		const stageMap: Record<CandidateSubmission["stage"], ExperimentRecord["stage"]> = {
			coarse: "bootstrap_compile",
			structural: "latency_refine",
			micro_polish: "latency_refine",
		};

		const record: ExperimentRecord = {
			id: expId,
			timestamp: new Date().toISOString(),
			commit: (phaseB.promotion?.mainCommit ?? phaseB.promotion?.stagingCommit ?? worktree.baseCommit).slice(0, 8),
			model: goals.invariants.targetModel,
			category: toolState.submitted.category,
			stage: stageMap[toolState.submitted.stage] ?? "latency_refine",
			value_score: Number(phaseB.gate.valueScore.toFixed(3)),
			applicability_tags: [
				toolState.submitted.category,
				toolState.submitted.stage,
				...diffAudit.filesChanged.map((f) => path.posix.basename(f)),
			],
			hypothesis: toolState.submitted.hypothesis,
			files_changed: diffAudit.filesChanged,
			verdict: finalVerdict,
			metrics: {
				baseline_decode_tok_s: phaseB.baseline.decodeTokS,
				candidate_decode_tok_s: phaseB.candidate.decodeTokS,
				decode_delta_pct: Number(phaseB.gate.decodeDeltaPct.toFixed(2)),
				baseline_prefill_tok_s: phaseB.baseline.prefillTokS,
				candidate_prefill_tok_s: phaseB.candidate.prefillTokS,
				prefill_delta_pct: Number(phaseB.gate.prefillDeltaPct.toFixed(2)),
				bank_a_mxfp4_experts: phaseB.candidate.quant.bankAMxfp4Experts,
				weighted_goal_score_pct: Number(phaseB.gate.weightedGoalScorePct.toFixed(2)),
				trajectory_ids: phaseB.candidate.trajectoryIds,
				mock_gpu: Boolean(opts.mockGpu),
				promoted_to_main: Boolean(phaseB.promotion?.promotedToMain),
				...(transcriptPath ? { transcript_path: transcriptPath } : {}),
			},
			lesson: toolState.recordedLesson ?? defaultLesson,
		};

		appendExperimentRecord(opts.repoRoot, record);

		const nextBaseline = promoted
			? { arch: phaseB.arch, metrics: phaseB.candidate }
			: { arch: phaseB.arch, metrics: phaseB.baseline };

		emit({
			phase: "IDLE",
			iterationLabel: expId,
			experimentsUpdated: true,
			message: `[${expId}] Completed: ${finalVerdict} (${record.lesson})`,
		});

		return {
			expId,
			submitted: toolState.submitted,
			gate: phaseB.gate,
			promoted,
			record,
			nextBaseline,
		};
	} finally {
		removeExperimentWorktree(opts.repoRoot, worktree);
		// Release any lingering Pi session KV pages on :8091 if online
		if (!opts.mockGpu) {
			await fetch(`${airigBaseUrl}/v1/swarm/release`, {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ all: true }),
				signal: AbortSignal.timeout(3_000),
			}).catch(() => {});
		}
	}
}
