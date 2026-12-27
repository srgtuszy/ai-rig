import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { defineTool, type ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { AutopilotGoalsConfig } from "./goals.ts";
import {
	bridgeHipKernels,
	exploreSymbolsAst,
	formatCallGraphReport,
	formatExploreReport,
	inspectFileAstTree,
	outlineFileAst,
	queryProjectCallGraph,
	rgSearch,
} from "./intel/code_intel.ts";
import { diffHsacoReports, findLatestHsaco, inspectHsaco } from "./intel/hsaco.ts";
import { searchRigKnowledge } from "./intel/knowledge.ts";
import { auditWorktreeDiff, validateWorktreePath } from "./worktree.ts";

export interface CandidateSubmission {
	hypothesis: string;
	bottleneckEvidence: string;
	rooflineMath: string;
	priorExperimentsChecked: string[];
	category: string;
	stage: "coarse" | "structural" | "micro_polish";
}

export interface AutopilotToolContext {
	repoRoot: string;
	worktreeDir: string;
	expId: string;
	airigBaseUrl: string;
	goals: AutopilotGoalsConfig;
	sharedCargoTargetDir: string;
	mockGpu?: boolean;
	getTurnContext?: () => { turnCount: number; maxTurns: number };
	onLog?: (msg: string) => void;
	onCandidateSubmitted: (sub: CandidateSubmission) => void;
	onLessonRecorded?: (lesson: string) => void;
}

export interface AutopilotToolSessionState {
	lastCpuChecksPassed: boolean;
	lastCpuCheckSummary: string;
	compileAttempts: number;
	editsApplied: number;
	readCalls: number;
	submitted: CandidateSubmission | null;
	recordedLesson: string | null;
}

function textResult(text: string, details?: Record<string, unknown>) {
	return {
		content: [{ type: "text" as const, text }],
		details: details ?? {},
	};
}

export function readTrajectoriesFallbackFromDisk(limit = 20): { summaries: any[]; dir: string } {
	const dir =
		process.env.AIRIG_TRAJECTORY_DIR ||
		process.env.AIRIG_TRACE_DIR ||
		path.join(os.homedir(), ".cache", "ai-rig", "trajectories");
	if (!fs.existsSync(dir)) return { summaries: [], dir };
	const files = fs
		.readdirSync(dir)
		.filter((f) => f.endsWith(".json"))
		.map((f) => path.join(dir, f));
	const summaries: any[] = [];
	for (const fp of files) {
		try {
			const parsed = JSON.parse(fs.readFileSync(fp, "utf8"));
			if (parsed?.summary) summaries.push(parsed.summary);
		} catch {
			// ignore partial file
		}
	}
	summaries.sort(
		(a, b) =>
			(b.timestamp_ms ?? b.created_unix_ms ?? 0) - (a.timestamp_ms ?? a.created_unix_ms ?? 0),
	);
	return { summaries: summaries.slice(0, limit), dir };
}

export function readSingleTrajectoryFromDisk(id: string): any | null {
	const dir =
		process.env.AIRIG_TRAJECTORY_DIR ||
		process.env.AIRIG_TRACE_DIR ||
		path.join(os.homedir(), ".cache", "ai-rig", "trajectories");
	const safe = id.replace(/[^A-Za-z0-9_.-]/g, "_");
	const fp = path.join(dir, `${safe}.json`);
	if (!fs.existsSync(fp)) return null;
	try {
		return JSON.parse(fs.readFileSync(fp, "utf8"));
	} catch {
		return null;
	}
}

function cargoEnv(sharedTargetDir: string): NodeJS.ProcessEnv {
	const rocm = process.env.ROCM_PATH || "/opt/rocm";
	return {
		...process.env,
		ROCM_PATH: rocm,
		PATH: `${os.homedir()}/.cargo/bin:${os.homedir()}/.local/bin:${rocm}/bin:${process.env.PATH || ""}`,
		LD_LIBRARY_PATH: `${rocm}/lib:${process.env.LD_LIBRARY_PATH || ""}`,
		CARGO_TARGET_DIR: sharedTargetDir,
		CARGO_BUILD_JOBS: process.env.CARGO_BUILD_JOBS || "6",
		RUSTFLAGS: "-D warnings",
	};
}

export function buildAutopilotTools(
	ctx: AutopilotToolContext,
	state: AutopilotToolSessionState,
	options?: { phase: "authoring" | "postmortem" },
): ToolDefinition<any>[] {
	const phase = options?.phase ?? "authoring";
	const origin = ctx.airigBaseUrl.replace(/\/+$/, "");

	const checkReadBudgetLock = (): string | null => {
		if (phase === "authoring" && ctx.getTurnContext && state.editsApplied === 0) {
			const { turnCount, maxTurns } = ctx.getTurnContext();
			const editDeadlineTurn = Math.max(4, Math.floor(maxTurns * 0.5));
			const hardLockTurn = Math.min(maxTurns - 4, editDeadlineTurn + 2);
			if ((turnCount >= hardLockTurn && state.readCalls >= 8) || state.readCalls >= 28) {
				return (
					`[PHASE A READ-LOCK: turn ${turnCount}/${maxTurns}, ${state.readCalls} read calls, edits_applied=0]\n` +
					`Read-only exploration tools are temporarily locked so you do not exhaust your ${maxTurns}-turn budget without submitting.\n` +
					`Call edit_worktree_file NOW with your surgical optimization based on the files you already read ` +
					`(read tools unlock automatically once edits_applied >= 1).`
				);
			}
		}
		return null;
	};

	const readResult = (text: string, details?: Record<string, unknown>) => {
		state.readCalls += 1;
		let out = text;
		if (phase === "authoring" && ctx.getTurnContext) {
			const { turnCount, maxTurns } = ctx.getTurnContext();
			const editDeadlineTurn = Math.max(4, Math.floor(maxTurns * 0.5));
			if (turnCount >= editDeadlineTurn && state.editsApplied === 0) {
				out +=
					`\n\n[PHASE A BUDGET: turn ${turnCount}/${maxTurns}, edits_applied=0 — ` +
					`stop exploring and apply one concrete surgical edit via edit_worktree_file now ` +
					`so you have turns left for run_cpu_checks and submit_candidate_experiment.]`;
			}
		}
		return textResult(out, details);
	};

	const inspectTrajectoriesTool = defineTool({
		name: "inspect_trajectories",
		label: "Inspect Trajectories & Workload Shapes",
		description:
			"List recent profiled AI-Rig trajectories (wall_ms, prefill/decode tok/s, critical_lane, top_bottleneck, quant integrity) and aggregated daytime workload shapes.",
		promptSnippet: "List recent profiled AI-Rig trajectories and daytime workload shapes",
		parameters: Type.Object({
			limit: Type.Optional(Type.Number({ description: "Max trajectories to return (default 12)" })),
		}),
		async execute(_id, params) {
			const limit = Math.min(40, Math.max(1, Number(params.limit ?? 12)));
			let trajectories: any[] = [];
			let shapes: any = null;
			try {
				const r = await fetch(`${origin}/v1/trajectories`, { signal: AbortSignal.timeout(3_000) });
				if (r.ok) {
					const j = (await r.json()) as any;
					trajectories = Array.isArray(j.trajectories) ? j.trajectories.slice(0, limit) : [];
				}
				const sr = await fetch(`${origin}/v1/workload/shapes`, { signal: AbortSignal.timeout(3_000) });
				if (sr.ok) shapes = await sr.json();
			} catch {
				// fallback to disk cache
			}
			if (trajectories.length === 0) {
				trajectories = readTrajectoriesFallbackFromDisk(limit).summaries;
			}
			return readResult(
				JSON.stringify({ count: trajectories.length, workload_shapes: shapes, trajectories }, null, 2),
				{ count: trajectories.length },
			);
		},
	});

	const queryTrajectoryDetailTool = defineTool({
		name: "query_trajectory_detail",
		label: "Query Trajectory 6-Lane Breakdown",
		description:
			"Inspect a specific trajectory's 6-lane SOL% & exposed critical-path table, ranked bottleneck findings, 40-layer timings, 16-core barrier skew, or compare two trajectories.",
		promptSnippet: "Inspect a trajectory's 6-lane SOL%, bottlenecks, 40-layer timings, or diff two trajectories",
		parameters: Type.Object({
			trajectory_id: Type.String({ description: "Trajectory ID to inspect" }),
			compare_against_id: Type.Optional(Type.String({ description: "Optional baseline trajectory ID for diff" })),
		}),
		async execute(_id, params) {
			if (params.compare_against_id) {
				try {
					const r = await fetch(
						`${origin}/v1/trajectories/compare?a=${encodeURIComponent(params.compare_against_id)}&b=${encodeURIComponent(params.trajectory_id)}`,
						{ signal: AbortSignal.timeout(4_000) },
					);
					if (r.ok) {
						return textResult(JSON.stringify(await r.json(), null, 2));
					}
				} catch {
					// continue to single fetch
				}
			}
			let traj: any = null;
			try {
				const r = await fetch(`${origin}/v1/trajectories/${encodeURIComponent(params.trajectory_id)}`, {
					signal: AbortSignal.timeout(4_000),
				});
				if (r.ok) traj = await r.json();
			} catch {
				// fallback
			}
			if (!traj) traj = readSingleTrajectoryFromDisk(params.trajectory_id);
			if (!traj) {
				return textResult(`Trajectory '${params.trajectory_id}' not found.`);
			}
			// Return compact diagnostic view without dumping thousands of raw micro-spans
			const compact = {
				summary: traj.summary,
				components: traj.components,
				bottlenecks: traj.bottlenecks,
				cores: traj.cores,
				slowest_layers: [...(traj.layers ?? [])]
					.sort(
						(a: any, b: any) =>
							b.gpu_ns + b.nvme_wait_ns + b.cpu_phase1a_ns - (a.gpu_ns + a.nvme_wait_ns + a.cpu_phase1a_ns),
					)
					.slice(0, 10),
				span_count: Array.isArray(traj.spans) ? traj.spans.length : 0,
			};
			return readResult(JSON.stringify(compact, null, 2));
		},
	});

	const searchKnowledgeTool = defineTool({
		name: "search_rig_knowledge",
		label: "Search AI-Rig Playbooks & Past Experiments",
		description:
			"Search RDNA4 gfx1201, Zen 4 AVX-512, DeepSeek-V4.1 H-AREX/GTT/io_uring playbooks, official ISA references, and value-ranked past experiments (including REJECTED_* dead-end warnings).",
		promptSnippet: "Search RDNA4/Zen4/H-AREX playbooks and past experiments.jsonl lessons",
		parameters: Type.Object({
			query: Type.String({ description: "Technical keywords, kernel name, bottleneck code, or subsystem" }),
			max_results: Type.Optional(Type.Number({ description: "Max hits (default 6)" })),
		}),
		async execute(_id, params) {
			const res = searchRigKnowledge(ctx.repoRoot, params.query, Math.min(12, Math.max(1, params.max_results ?? 6)));
			return readResult(JSON.stringify(res, null, 2), { warnings: res.rejectedWarnings.length });
		},
	});

	const codeIntelTool = defineTool({
		name: "code_intel",
		label: "Tree-sitter AST, Call-Graph & Rust+HIP+HSACO Code Intelligence",
		description:
			"Explore Tree-sitter AST symbol definitions + AST callers/callees (`explore`), trace multi-hop call graphs or shortest call paths `fnA -> fnB` (`call_graph`), inspect syntax trees (`ast`), outline file symbols (`symbols`), cross-reference Rust launch sites -> ops.rs -> gfx1201_ops.hip -> HSACO ELF VGPR/LDS (`bridge_kernel`), or run fast ripgrep (`rg_search`) inside the worktree.",
		promptSnippet:
			"Explore AST symbol definitions & call graphs (`explore`/`call_graph`), inspect ASTs (`ast`), trace Rust->HIP->HSACO bridges, or ripgrep",
		parameters: Type.Object({
			action: Type.Union([
				Type.Literal("explore"),
				Type.Literal("call_graph"),
				Type.Literal("ast"),
				Type.Literal("symbols"),
				Type.Literal("bridge_kernel"),
				Type.Literal("rg_search"),
			]),
			target: Type.String({
				description:
					"Symbol names for `explore`, function or `fnA -> fnB` for `call_graph`, relative file path for `ast`/`symbols`, kernel substring for `bridge_kernel`, or regex pattern for `rg_search`",
			}),
			path_filter: Type.Optional(Type.String({ description: "Optional file filter (`explore`/`call_graph`), line range `start-end` (`ast`), or glob (`rg_search`)" })),
		}),
		async execute(_id, params) {
			const locked = checkReadBudgetLock();
			if (locked) return textResult(locked);
			if (params.action === "explore") {
				const rep = await exploreSymbolsAst(ctx.worktreeDir, params.target, { fileFilter: params.path_filter });
				return readResult(formatExploreReport(rep));
			}
			if (params.action === "call_graph") {
				const cg = await queryProjectCallGraph(ctx.worktreeDir, params.target, {
					fileFilter: params.path_filter,
					depth: 2,
				});
				return readResult(formatCallGraphReport(cg));
			}
			if (params.action === "ast") {
				const check = validateWorktreePath(ctx.worktreeDir, params.target, "read", ctx.goals.sandbox);
				if (!check.ok) return textResult(`BLOCKED: ${check.reason}`);
				const m = params.path_filter?.trim().match(/^(\d+)(?:\s*[-:..]+\s*(\d+))?$/);
				const startLine = m ? Number(m[1]) : undefined;
				const endLine = m && m[2] ? Number(m[2]) : startLine ? startLine + 60 : undefined;
				const treeOut = await inspectFileAstTree(ctx.worktreeDir, check.normalizedRel, { startLine, endLine });
				return readResult(treeOut);
			}
			if (params.action === "symbols") {
				const check = validateWorktreePath(ctx.worktreeDir, params.target, "read", ctx.goals.sandbox);
				if (!check.ok) return textResult(`BLOCKED: ${check.reason}`);
				const out = await outlineFileAst(ctx.worktreeDir, check.normalizedRel);
				return readResult(
					JSON.stringify(
						{
							file: check.normalizedRel,
							language: out.language,
							count: out.symbols.length,
							symbols: out.symbols.slice(0, 80),
						},
						null,
						2,
					),
				);
			}
			if (params.action === "bridge_kernel") {
				const bridges = bridgeHipKernels(ctx.worktreeDir, params.target);
				return readResult(JSON.stringify({ query: params.target, count: bridges.length, bridges }, null, 2));
			}
			const hits = rgSearch(ctx.worktreeDir, params.target, {
				glob: params.path_filter,
				maxMatches: 40,
			});
			return readResult(hits);
		},
	});

	const inspectHsacoTool = defineTool({
		name: "inspect_hsaco",
		label: "Inspect Compiled gfx1201 HSACO ELF & RDNA4 ISA",
		description:
			"GPU-free static analysis of compiled `gfx1201_ops.hsaco`: VGPR/SGPR counts, static LDS bytes (<= 16,384 B rule), scratch spill bytes, WGP occupancy, baseline diff, or RDNA4 ISA disassembly.",
		promptSnippet: "Analyze compiled gfx1201_ops.hsaco VGPRs, LDS, scratch spills, occupancy, or RDNA4 ISA",
		parameters: Type.Object({
			kernel_filter: Type.Optional(Type.String({ description: "Substring filter for kernel names" })),
			disassemble_symbol: Type.Optional(Type.String({ description: "Exact kernel symbol to disassemble with llvm-objdump" })),
		}),
		async execute(_id, params) {
			const baseHsaco = findLatestHsaco(ctx.repoRoot);
			const candHsaco =
				findLatestHsaco(ctx.sharedCargoTargetDir) ??
				findLatestHsaco(ctx.worktreeDir);
			const activeHsaco = candHsaco ?? baseHsaco;
			if (!activeHsaco) {
				return textResult("No compiled gfx1201_ops.hsaco found yet. Run `run_cpu_checks` to build one.");
			}
			const report = inspectHsaco({
				repoRoot: ctx.worktreeDir,
				hsacoPath: activeHsaco,
				filter: params.kernel_filter,
				disasmKernel: params.disassemble_symbol,
				disasmMaxLines: 220,
			});
			let diff = undefined;
			if (baseHsaco && candHsaco && baseHsaco !== candHsaco) {
				diff = diffHsacoReports(
					inspectHsaco({ repoRoot: ctx.repoRoot, hsacoPath: baseHsaco }),
					inspectHsaco({ repoRoot: ctx.worktreeDir, hsacoPath: candHsaco }),
				);
			}
			return textResult(
				JSON.stringify(
					{
						hsacoPath: report.hsacoPath,
						totalKernels: report.totalKernels,
						diffAgainstBaseline: diff,
						disasm: report.disasm,
						kernels: report.kernels.slice(0, 60),
					},
					null,
					2,
				),
			);
		},
	});

	if (phase === "postmortem") {
		const recordLessonTool = defineTool({
			name: "record_experiment_lesson",
			label: "Record Experiment Post-Mortem Lesson",
			description:
				"Record a concise 1-3 sentence hardware/systems lesson explaining why the candidate experiment succeeded or failed so future iterations learn from it.",
			promptSnippet: "Record a concise post-mortem engineering lesson for experiments.jsonl",
			parameters: Type.Object({
				lesson: Type.String({ description: "Concise technical lesson grounded in measured metrics" }),
			}),
			async execute(_id, params) {
				state.recordedLesson = params.lesson.trim();
				ctx.onLessonRecorded?.(state.recordedLesson);
				return textResult(`Recorded post-mortem lesson for ${ctx.expId}.`);
			},
		});
		return [inspectTrajectoriesTool, queryTrajectoryDetailTool, searchKnowledgeTool, recordLessonTool];
	}

	const readWorktreeFileTool = defineTool({
		name: "read_worktree_file",
		label: "Read Worktree File",
		description: "Read line-numbered source lines from a file inside the isolated experiment worktree.",
		promptSnippet: "Read line-numbered source lines from a file in the isolated worktree",
		parameters: Type.Object({
			path: Type.String({ description: "Worktree-relative file path (e.g. crates/airig-cpu/src/kernels.rs)" }),
			start_line: Type.Optional(Type.Number({ description: "1-indexed start line (default 1)" })),
			end_line: Type.Optional(Type.Number({ description: "1-indexed inclusive end line (max 200 lines per call)" })),
		}),
		async execute(_id, params) {
			const locked = checkReadBudgetLock();
			if (locked) return textResult(locked);
			const check = validateWorktreePath(ctx.worktreeDir, params.path, "read", ctx.goals.sandbox);
			if (!check.ok) return textResult(`BLOCKED: ${check.reason}`);
			if (!fs.existsSync(check.absPath) || !fs.statSync(check.absPath).isFile()) {
				return textResult(`File not found: ${check.normalizedRel}`);
			}
			const lines = fs.readFileSync(check.absPath, "utf8").split("\n");
			const s = Math.max(1, Math.floor(params.start_line ?? 1));
			const e = Math.min(lines.length, Math.min(s + 199, Math.floor(params.end_line ?? s + 119)));
			const numbered = lines
				.slice(s - 1, e)
				.map((line, idx) => `${String(s + idx).padStart(5, " ")} | ${line}`)
				.join("\n");
			return readResult(`File: ${check.normalizedRel} (lines ${s}..${e} of ${lines.length})\n${numbered}`);
		},
	});

	const editWorktreeFileTool = defineTool({
		name: "edit_worktree_file",
		label: "Edit Engine File in Isolated Worktree",
		description:
			"Replace an exact unique `target` snippet with `replacement` inside a writable engine source file (`crates/*/src/**` or `crates/airig-hip/kernels/**`). Tests, build.rs, Cargo.toml, bins, and config are strictly read-only.",
		promptSnippet: "Edit a writable engine file (crates/*/src/** or kernels/**) inside the sandboxed worktree",
		parameters: Type.Object({
			path: Type.String({ description: "Worktree-relative path inside writable engine crates" }),
			target: Type.String({ description: "Exact existing text to replace (must occur uniquely)" }),
			replacement: Type.String({ description: "Exact replacement text" }),
		}),
		async execute(_id, params) {
			const check = validateWorktreePath(ctx.worktreeDir, params.path, "write", ctx.goals.sandbox);
			if (!check.ok) return textResult(`SANDBOX DENY: ${check.reason}`);
			if (!fs.existsSync(check.absPath)) {
				return textResult(`File does not exist: ${check.normalizedRel}`);
			}
			if (params.target === params.replacement) {
				return textResult(
					`Edit rejected: target and replacement are identical (0-line no-op in ${check.normalizedRel}). Provide an actual code change.`,
				);
			}
			const original = fs.readFileSync(check.absPath, "utf8");
			const firstIdx = original.indexOf(params.target);
			if (firstIdx < 0) {
				return textResult(`Edit failed: exact target snippet not found in ${check.normalizedRel}. Read surrounding lines first.`);
			}
			const secondIdx = original.indexOf(params.target, firstIdx + params.target.length);
			if (secondIdx >= 0) {
				return textResult(`Edit failed: target snippet matches multiple locations in ${check.normalizedRel}; include more surrounding context.`);
			}
			const updated =
				original.slice(0, firstIdx) + params.replacement + original.slice(firstIdx + params.target.length);
			fs.writeFileSync(check.absPath, updated, "utf8");

			const audit = auditWorktreeDiff(ctx.worktreeDir, ctx.goals.sandbox);
			if (!audit.ok) {
				// Immediately revert violating edit
				fs.writeFileSync(check.absPath, original, "utf8");
				return textResult(`DIFF POLICY VIOLATION (edit auto-reverted):\n- ${audit.violations.join("\n- ")}`);
			}

			state.lastCpuChecksPassed = false;
			state.editsApplied += 1;
			ctx.onLog?.(`[edit] Updated ${check.normalizedRel} (+${audit.linesAdded}/-${audit.linesRemoved} across ${audit.filesChanged.length} file(s))`);
			return textResult(
				`Updated ${check.normalizedRel}. Current worktree diff: ${audit.filesChanged.length} file(s), +${audit.linesAdded}/-${audit.linesRemoved} lines. Run \`run_cpu_checks\` next.`,
			);
		},
	});

	const runCpuChecksTool = defineTool({
		name: "run_cpu_checks",
		label: "Run Offline Zero-Warning Build, CPU Tests & HSACO Audit",
		description:
			"Run `cargo build --release --workspace --offline --locked`, `cargo test --release --workspace --no-run --offline --locked`, GPU-free unit tests, and HSACO LDS/spill regression checks without touching the live GPU.",
		promptSnippet: "Compile candidate with --offline --locked (0 warnings), run CPU unit tests, and audit HSACO",
		parameters: Type.Object({}),
		async execute() {
			state.compileAttempts += 1;
			if (state.compileAttempts > ctx.goals.sandbox.maxCompileRetries + 2) {
				return textResult(
					`ABORT: Exceeded maxCompileRetries (${ctx.goals.sandbox.maxCompileRetries}). Revert or abandon candidate.`,
				);
			}

			const audit = auditWorktreeDiff(ctx.worktreeDir, ctx.goals.sandbox);
			if (!audit.ok) {
				state.lastCpuChecksPassed = false;
				return textResult(`Diff policy failed:\n- ${audit.violations.join("\n- ")}`);
			}
			if (ctx.mockGpu) {
				state.lastCpuChecksPassed = true;
				state.lastCpuCheckSummary = "MOCK_GPU_OK: diff policy clean, 0 warnings, CPU unit tests green.";
				return textResult(state.lastCpuCheckSummary);
			}

			const env = cargoEnv(ctx.sharedCargoTargetDir);
			const offlineArgs = ctx.goals.sandbox.cargoOfflineLocked ? ["--offline", "--locked"] : [];
			const steps: Array<{ label: string; args: string[] }> = [
				{ label: "cargo build --release --workspace", args: ["build", "--release", "--workspace", ...offlineArgs] },
				{
					label: "cargo test --release --workspace --no-run",
					args: ["test", "--release", "--workspace", "--no-run", ...offlineArgs],
				},
				{
					label: "CPU & router fast unit tests",
					args: [
						"test",
						"--release",
						"-p",
						"airig-trace",
						"-p",
						"airig-gguf",
						"-p",
						"airig-cpu",
						"-p",
						"airig-grammar",
						"-p",
						"airig-router",
						...offlineArgs,
					],
				},
			];

			for (const step of steps) {
				ctx.onLog?.(`[cpu-check] Running ${step.label}...`);
				const res = spawnSync("cargo", step.args, {
					cwd: ctx.worktreeDir,
					env,
					encoding: "utf8",
					timeout: 300_000,
					maxBuffer: 16 * 1024 * 1024,
				});
				if (res.status !== 0) {
					state.lastCpuChecksPassed = false;
					const tail = `${res.stdout || ""}\n${res.stderr || ""}`.slice(-6000);
					state.lastCpuCheckSummary = `FAILED at '${step.label}' (exit ${res.status}):\n${tail}`;
					return textResult(state.lastCpuCheckSummary);
				}
			}

			// HSACO kernel resource regression gate when HIP files changed
			if (audit.touchesHipKernels) {
				const baseHsaco = findLatestHsaco(ctx.repoRoot);
				const candHsaco = (() => {
					const buildDir = path.join(ctx.sharedCargoTargetDir, "release", "build");
					if (!fs.existsSync(buildDir)) return null;
					let newest: { p: string; mtime: number } | null = null;
					for (const ent of fs.readdirSync(buildDir)) {
						if (!ent.startsWith("airig-hip-")) continue;
						const cand = path.join(buildDir, ent, "out", "gfx1201_ops.hsaco");
						if (fs.existsSync(cand)) {
							const mt = fs.statSync(cand).mtimeMs;
							if (!newest || mt > newest.mtime) newest = { p: cand, mtime: mt };
						}
					}
					return newest?.p ?? null;
				})();
				if (baseHsaco && candHsaco) {
					const hDiff = diffHsacoReports(
						inspectHsaco({ repoRoot: ctx.repoRoot, hsacoPath: baseHsaco }),
						inspectHsaco({ repoRoot: ctx.worktreeDir, hsacoPath: candHsaco }),
					);
					if (!hDiff.passed) {
						state.lastCpuChecksPassed = false;
						const msgs = [
							...hDiff.newLdsViolations.map((v) => `${v.name}: LDS ${v.candidateLds}B > ${v.limit}B`),
							...hDiff.newSpillViolations.map(
								(v) => `${v.name}: scratch=${v.candidateScratch}B spills=${v.candidateVgprSpills}`,
							),
						];
						state.lastCpuCheckSummary = `HSACO GATE FAILED:\n- ${msgs.join("\n- ")}`;
						return textResult(state.lastCpuCheckSummary);
					}
				}
			}

			state.lastCpuChecksPassed = true;
			state.lastCpuCheckSummary =
				`ALL CPU & STATIC GATES GREEN (0 warnings, unit tests passed, ${audit.filesChanged.length} file(s) modified). Ready for submit_candidate_experiment.`;
			ctx.onLog?.(`[cpu-check] ${state.lastCpuCheckSummary}`);
			return textResult(state.lastCpuCheckSummary);
		},
	});

	const submitCandidateTool = defineTool({
		name: "submit_candidate_experiment",
		label: "Submit Verified Candidate for Exclusive GPU Benchmark",
		description:
			"Submit the compiled, 0-warning worktree candidate to Phase B (exclusive GPU-0 benchmark + quant preservation + auto hot-swap gate). Requires trajectory bottleneck evidence, roofline math, and prior experiments checked.",
		promptSnippet: "Submit a compiled 0-warning candidate for Phase B exclusive GPU benchmark & hot-swap evaluation",
		parameters: Type.Object({
			hypothesis: Type.String({ description: "1-2 sentence falsifiable optimization hypothesis" }),
			bottleneck_evidence: Type.String({ description: "Trajectory ID, lane SOL%, and span/bottleneck metrics motivating this change" }),
			roofline_math: Type.String({ description: "Expected ms or GB/s improvement based on RDNA4/Zen4/PCIe4/NVMe roofline math" }),
			prior_experiments_checked: Type.Array(Type.String(), {
				description: "IDs from experiments.jsonl checked to avoid repeating dead ends (e.g. ['exp-000-baseline'])",
			}),
			category: Type.String({ description: "Subsystem category (e.g. cpu_vnni, hip_wmma, moe_cache, io_uring, scheduler)" }),
			stage: Type.Union([
				Type.Literal("coarse"),
				Type.Literal("structural"),
				Type.Literal("micro_polish"),
			]),
		}),
		async execute(_id, params) {
			const audit = auditWorktreeDiff(ctx.worktreeDir, ctx.goals.sandbox);
			if (!audit.ok) {
				return textResult(`REJECTED: Worktree diff violates sandbox policy:\n- ${audit.violations.join("\n- ")}`);
			}
			if (audit.filesChanged.length === 0) {
				return textResult("REJECTED: No files were modified in the worktree.");
			}
			if (!state.lastCpuChecksPassed) {
				return textResult("REJECTED: You must run `run_cpu_checks` and pass with 0 warnings before submitting.");
			}
			if (!params.prior_experiments_checked || params.prior_experiments_checked.length === 0) {
				return textResult("REJECTED: Check `search_rig_knowledge` first and pass at least one ID in `prior_experiments_checked`.");
			}
			const sub: CandidateSubmission = {
				hypothesis: params.hypothesis.trim(),
				bottleneckEvidence: params.bottleneck_evidence.trim(),
				rooflineMath: params.roofline_math.trim(),
				priorExperimentsChecked: params.prior_experiments_checked,
				category: params.category.trim(),
				stage: params.stage,
			};
			state.submitted = sub;
			ctx.onCandidateSubmitted(sub);
			return textResult(
				`SUBMITTED ${ctx.expId} (${sub.category} / ${sub.stage}) for Phase B exclusive GPU-0 benchmark evaluation. End your turn now.`,
			);
		},
	});

	return [
		inspectTrajectoriesTool,
		queryTrajectoryDetailTool,
		searchKnowledgeTool,
		codeIntelTool,
		inspectHsacoTool,
		readWorktreeFileTool,
		editWorktreeFileTool,
		runCpuChecksTool,
		submitCandidateTool,
	];
}
