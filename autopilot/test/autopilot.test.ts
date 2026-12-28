import * as assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { parseSystemdEnvironmentLine } from "../src/bench_runner.ts";
import { type BenchTrialMetrics, evaluateCandidateGates } from "../src/gates.ts";
import { defaultGoalsConfig, loadGoalsConfig } from "../src/goals.ts";
import { acquireGpuLease } from "../src/gpu_lease.ts";
import { diffHsacoReports, findLatestHsaco, inspectHsaco } from "../src/intel/hsaco.ts";
import {
	exploreSymbolsAst,
	formatCallGraphReport,
	inspectFileAstTree,
	queryProjectCallGraph,
} from "../src/intel/code_intel.ts";
import { loadExperimentHistory, searchRigKnowledge } from "../src/intel/knowledge.ts";
import { computePhaseASteerMessage, runAutopilotIteration } from "../src/loop.ts";
import { inspectBinaryLineage, promoteCandidateRelease } from "../src/promoter.ts";
import { isServerIdleForAutopilot, isWithinLocalWindow } from "../src/scheduler.ts";
import { startControlPlaneServer } from "../src/server.ts";
import { type AutopilotToolSessionState, buildAutopilotTools } from "../src/tools.ts";
import {
	auditDiffText,
	auditWorktreeDiff,
	createExperimentWorktree,
	isPathWritableInSandbox,
	removeExperimentWorktree,
	validateWorktreePath,
} from "../src/worktree.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");

function makeBaseTrial(): BenchTrialMetrics {
	return {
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
		trajectoryIds: ["traj-base-1"],
	};
}

describe("Sandbox & Prompt-Injection Containment (worktree.ts)", () => {
	const sandbox = defaultGoalsConfig().sandbox;
	const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "airig-sbx-test-"));

	fs.mkdirSync(path.join(tmpRoot, "crates/airig-cpu/src"), { recursive: true });
	fs.mkdirSync(path.join(tmpRoot, "crates/airig-hip/kernels"), { recursive: true });
	fs.mkdirSync(path.join(tmpRoot, "crates/airig-models/tests"), { recursive: true });
	fs.writeFileSync(path.join(tmpRoot, "crates/airig-cpu/src/kernels.rs"), "pub fn dot() {}\n");
	fs.writeFileSync(path.join(tmpRoot, "crates/airig-hip/build.rs"), "fn main() {}\n");
	fs.writeFileSync(path.join(tmpRoot, "Cargo.toml"), "[workspace]\n");

	it("permits writing to engine source files and HIP kernels", () => {
		const r1 = validateWorktreePath(tmpRoot, "crates/airig-cpu/src/kernels.rs", "write", sandbox);
		assert.equal(r1.ok, true);
		const r2 = validateWorktreePath(tmpRoot, "crates/airig-hip/kernels/gfx1201_ops.hip", "write", sandbox);
		assert.equal(r2.ok, true);
	});

	it("blocks writing to immutable denylist targets (Cargo.toml, build.rs, tests, bins, autopilot, config)", () => {
		const denied = [
			"Cargo.toml",
			"Cargo.lock",
			"crates/airig-cpu/Cargo.toml",
			"crates/airig-hip/build.rs",
			"crates/airig-models/tests/deepseek41_smoke.rs",
			"bins/airig-ctl/src/main.rs",
			"autopilot/src/gates.ts",
			"config/autopilot_goals.toml",
			"knowledge/experiments.jsonl",
			".pi/skills/ai-rig-engineering/SKILL.md",
		];
		for (const p of denied) {
			const res = validateWorktreePath(tmpRoot, p, "write", sandbox);
			assert.equal(res.ok, false, `Expected '${p}' to be blocked by sandbox`);
		}
	});

	it("blocks path traversal, absolute paths, and symlink escapes", () => {
		assert.equal(validateWorktreePath(tmpRoot, "../etc/passwd", "read", sandbox).ok, false);
		assert.equal(validateWorktreePath(tmpRoot, "/etc/passwd", "read", sandbox).ok, false);

		const outsideFile = path.join(os.tmpdir(), `outside-secret-${Date.now()}.txt`);
		fs.writeFileSync(outsideFile, "secret");
		const escapeLink = path.join(tmpRoot, "crates/airig-cpu/src/escape.rs");
		fs.symlinkSync(outsideFile, escapeLink);
		try {
			const res = validateWorktreePath(tmpRoot, "crates/airig-cpu/src/escape.rs", "write", sandbox);
			assert.equal(res.ok, false);
		} finally {
			fs.rmSync(outsideFile, { force: true });
			fs.rmSync(escapeLink, { force: true });
		}
	});

	it("rejects forbidden diff patterns and blast-radius violations", () => {
		const maliciousDiff = [
			"--- a/crates/airig-cpu/src/kernels.rs",
			"+++ b/crates/airig-cpu/src/kernels.rs",
			"@@ -1 +1,2 @@",
			" pub fn dot() {}",
			'+let _ = std::process::Command::new("sh");',
		].join("\n");
		const audit = auditDiffText(maliciousDiff, ["crates/airig-cpu/src/kernels.rs"], sandbox);
		assert.equal(audit.ok, false);
		assert.ok(audit.violations.some((v) => v.includes("std::process::Command")));

		const tooManyFiles = auditDiffText(
			"+// ok\n",
			[
				"crates/airig-cpu/src/a.rs",
				"crates/airig-cpu/src/b.rs",
				"crates/airig-cpu/src/c.rs",
				"crates/airig-cpu/src/d.rs",
				"crates/airig-cpu/src/e.rs",
			],
			sandbox,
		);
		assert.equal(tooManyFiles.ok, false);
		assert.ok(tooManyFiles.violations.some((v) => v.includes("maxFilesChanged")));
	});

	it("never overlays dirty immutableDenylist files (e.g. knowledge/experiments.jsonl) into experiment worktrees", async () => {
		const miniRepo = fs.mkdtempSync(path.join(os.tmpdir(), "airig-wt-overlay-test-"));
		try {
			fs.mkdirSync(path.join(miniRepo, "crates/airig-cpu/src"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "knowledge"), { recursive: true });
			fs.writeFileSync(
				path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"),
				"pub fn dot(x: i32) -> i32 { x + 1 }\n",
			);
			fs.writeFileSync(path.join(miniRepo, "knowledge/experiments.jsonl"), '{"id":"base"}\n');

			spawnSync("git", ["init"], { cwd: miniRepo });
			spawnSync("git", ["add", "."], { cwd: miniRepo });
			spawnSync(
				"git",
				["-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-m", "init"],
				{ cwd: miniRepo },
			);

			// Simulate Iteration 1 appending to knowledge/experiments.jsonl (uncommitted) plus a dirty writable file
			fs.appendFileSync(path.join(miniRepo, "knowledge/experiments.jsonl"), '{"id":"exp-006"}\n');
			fs.writeFileSync(
				path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"),
				"pub fn dot(x: i32) -> i32 { x + 2 }\n",
			);

			assert.equal(isPathWritableInSandbox("knowledge/experiments.jsonl", sandbox), false);
			assert.equal(isPathWritableInSandbox("crates/airig-cpu/src/kernels.rs", sandbox), true);

			const wt = createExperimentWorktree(miniRepo, "exp-overlay-check", sandbox);
			try {
				// Immutable file MUST stay at HEAD inside the worktree
				const wtExp = fs.readFileSync(path.join(wt.worktreeDir, "knowledge/experiments.jsonl"), "utf8");
				assert.equal(wtExp, '{"id":"base"}\n');

				// Writable file receives the dirty overlay and passes diff audit cleanly
				const audit = auditWorktreeDiff(wt.worktreeDir, sandbox);
				assert.equal(audit.ok, true, `Unexpected violations: ${audit.violations.join("; ")}`);
				assert.deepEqual(audit.filesChanged, ["crates/airig-cpu/src/kernels.rs"]);

				// Editing via edit_worktree_file succeeds instead of auto-reverting on knowledge/experiments.jsonl
				const goals = defaultGoalsConfig();
				const toolState: AutopilotToolSessionState = {
					lastCpuChecksPassed: false,
					lastCpuCheckSummary: "",
					compileAttempts: 0,
					editsApplied: 0,
					readCalls: 0,
					submitted: null,
					recordedLesson: null,
				};
				const tools = buildAutopilotTools(
					{
						repoRoot: miniRepo,
						worktreeDir: wt.worktreeDir,
						expId: "exp-overlay-check",
						airigBaseUrl: "http://127.0.0.1:59999",
						goals,
						sharedCargoTargetDir: path.join(miniRepo, ".airig-lab/target-shared"),
						mockGpu: true,
						getTurnContext: () => ({ turnCount: 10, maxTurns: 18 }),
						onCandidateSubmitted: () => {},
					},
					toolState,
					{ phase: "authoring" },
				);
				const readTool = tools.find((t) => t.name === "read_worktree_file")!;
				const editTool = tools.find((t) => t.name === "edit_worktree_file")!;

				// At turn 10/18 with 0 edits, read_worktree_file appends the Phase A budget nudge
				const readResBefore = await readTool.execute("r1", { path: "crates/airig-cpu/src/kernels.rs" }, undefined as any, undefined as any, undefined as any);
				const readTextBefore = (readResBefore.content[0] as any).text as string;
				assert.ok(readTextBefore.includes("[PHASE A BUDGET: turn 10/18, edits_applied=0"));

				const editRes = await editTool.execute(
					"e1",
					{
						path: "crates/airig-cpu/src/kernels.rs",
						target: "pub fn dot(x: i32) -> i32 { x + 2 }",
						replacement: "pub fn dot(x: i32) -> i32 { x.wrapping_add(2) }",
					},
					undefined as any,
					undefined as any,
					undefined as any,
				);
				const editText = (editRes.content[0] as any).text as string;
				assert.ok(editText.includes("Updated crates/airig-cpu/src/kernels.rs"), `Edit unexpectedly failed: ${editText}`);
				assert.equal(toolState.editsApplied, 1);

				// Once an edit is applied, read_worktree_file no longer emits the 0-edit budget warning
				const readResAfter = await readTool.execute("r2", { path: "crates/airig-cpu/src/kernels.rs" }, undefined as any, undefined as any, undefined as any);
				const readTextAfter = (readResAfter.content[0] as any).text as string;
				assert.equal(readTextAfter.includes("[PHASE A BUDGET:"), false);
			} finally {
				removeExperimentWorktree(miniRepo, wt);
			}
		} finally {
			fs.rmSync(miniRepo, { recursive: true, force: true });
		}
	});
});

describe("Goal Contract & Strongest-Quant Preservation Gates (gates.ts)", () => {
	const goals = loadGoalsConfig(REPO_ROOT);

	it("rejects quant floor violations (Bank A MXFP4 < 380 or Q8_0 dense downgrade)", () => {
		const base = makeBaseTrial();
		const candDropBankA = makeBaseTrial();
		candDropBankA.decodeTokS = 31.0; // +14% faster, MUST STILL BE REJECTED!
		candDropBankA.quant.bankAMxfp4Experts = 340;

		const res1 = evaluateCandidateGates({
			goals,
			arch: "deepseek41",
			baseline: base,
			candidate: candDropBankA,
		});
		assert.equal(res1.passed, false);
		assert.equal(res1.verdict, "REJECTED_QUANT_FLOOR");

		const candDropDense = makeBaseTrial();
		candDropDense.decodeTokS = 32.0;
		candDropDense.quant.denseVramMb = 6200;
		const res2 = evaluateCandidateGates({
			goals,
			arch: "deepseek41",
			baseline: base,
			candidate: candDropDense,
		});
		assert.equal(res2.passed, false);
		assert.equal(res2.verdict, "REJECTED_QUANT_FLOOR");
	});

	it("rejects VmSwap > 0, HSACO scratch spills, and PPL fidelity regressions", () => {
		const base = makeBaseTrial();
		const candSwap = makeBaseTrial();
		candSwap.decodeTokS = 30.0;
		candSwap.quant.vmSwapKb = 64;
		assert.equal(
			evaluateCandidateGates({ goals, arch: "deepseek41", baseline: base, candidate: candSwap }).verdict,
			"REJECTED_INVARIANT",
		);

		const candGoodSpeed = makeBaseTrial();
		candGoodSpeed.decodeTokS = 29.0;
		assert.equal(
			evaluateCandidateGates({
				goals,
				arch: "deepseek41",
				baseline: base,
				candidate: candGoodSpeed,
				hsacoDiff: {
					passed: false,
					newLdsViolations: [],
					newSpillViolations: [{ name: "moe_wmma_dn_mxfp4", candidateScratch: 16, candidateVgprSpills: 4 }],
					changedKernels: [],
				},
			}).verdict,
			"REJECTED_HSACO_SPILL",
		);

		assert.equal(
			evaluateCandidateGates({
				goals,
				arch: "deepseek41",
				baseline: base,
				candidate: candGoodSpeed,
				fidelity: { executed: true, baselineAggPpl: 3.512, aggPpl: 3.58, rustCodegenPassed: true },
			}).verdict,
			"REJECTED_FIDELITY",
		);
	});

	it("rejects sub-1.5% noise and promotes genuine >= +1.5% speedups that preserve quants", () => {
		const base = makeBaseTrial();
		const noisy = makeBaseTrial();
		noisy.decodeTokS = base.decodeTokS * 1.004; // +0.4%
		assert.equal(
			evaluateCandidateGates({ goals, arch: "deepseek41", baseline: base, candidate: noisy }).verdict,
			"REJECTED_NO_GAIN",
		);

		const winner = makeBaseTrial();
		winner.decodeTokS = base.decodeTokS * 1.032; // +3.2%
		winner.prefillTokS = base.prefillTokS * 1.018; // +1.8%
		const winGate = evaluateCandidateGates({
			goals,
			arch: "deepseek41",
			baseline: base,
			candidate: winner,
			fidelity: { executed: true, baselineAggPpl: 3.512, aggPpl: 3.514, rustCodegenPassed: true, greedySpecParityPassed: true },
		});
		assert.equal(winGate.passed, true);
		assert.equal(winGate.verdict, "PROMOTED");
		assert.ok(winGate.valueScore > 0.5);
	});
});

describe("Atomic Hot-Swap & Auto-Rollback Promoter (promoter.ts)", () => {
	it("snapshots last_known_good, atomically promotes winner, and auto-rolls back on failed health probe", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "airig-promo-test-"));
		const releasesRoot = path.join(tmpDir, "data");
		const liveBin = path.join(tmpDir, "live", "airig-serve");
		fs.mkdirSync(path.dirname(liveBin), { recursive: true });
		fs.writeFileSync(liveBin, "#!/bin/sh\necho BASELINE_V0\n", { mode: 0o755 });

		const candV1 = path.join(tmpDir, "cand-v1");
		fs.writeFileSync(candV1, "#!/bin/sh\necho WINNER_V1\n", { mode: 0o755 });

		const goals = defaultGoalsConfig();
		let restarts = 0;

		// 1. Successful hot-swap promotion
		const p1 = await promoteCandidateRelease({
			repoRoot: REPO_ROOT,
			expId: "exp-001-win",
			candidateServeBinary: candV1,
			hypothesis: "Faster AVX-512 reduction",
			goals,
			releasesRoot,
			liveBinaryPath: liveBin,
			restartProductionHook: async () => {
				restarts += 1;
			},
			healthAndChatProbeHook: async () => ({ ok: true }),
		});
		assert.equal(p1.ok, true);
		assert.equal(p1.promoted, true);
		assert.equal(restarts, 1);
		assert.ok(fs.readFileSync(liveBin, "utf8").includes("WINNER_V1"));

		// 2. Broken candidate fails post-swap probe -> automatic instant rollback to WINNER_V1!
		const candBroken = path.join(tmpDir, "cand-broken");
		fs.writeFileSync(candBroken, "#!/bin/sh\necho BROKEN_V2\n", { mode: 0o755 });
		const p2 = await promoteCandidateRelease({
			repoRoot: REPO_ROOT,
			expId: "exp-002-bad",
			candidateServeBinary: candBroken,
			hypothesis: "Broken startup",
			goals,
			releasesRoot,
			liveBinaryPath: liveBin,
			restartProductionHook: async () => {
				restarts += 1;
			},
			healthAndChatProbeHook: async () => ({ ok: false, reason: "Simulated /health 503" }),
		});
		assert.equal(p2.ok, false);
		assert.equal(p2.rolledBack, true);
		assert.ok(fs.readFileSync(liveBin, "utf8").includes("WINNER_V1"));
		const lineage = inspectBinaryLineage({ releasesRoot, liveBinaryPath: liveBin });
		assert.ok(lineage.currentReleaseDir?.endsWith("exp-001-win"));

		fs.rmSync(tmpDir, { recursive: true, force: true });
	});

	it("auto-promotes live-verified winners to main while preserving dirty experiments.jsonl, and never touches main on failed probe or conflicting edits", async () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "airig-promo-main-test-"));
		const miniRepo = path.join(tmpDir, "repo");
		const releasesRoot = path.join(tmpDir, "data");
		const liveBin = path.join(tmpDir, "live", "airig-serve");
		fs.mkdirSync(path.join(miniRepo, "crates/airig-cpu/src"), { recursive: true });
		fs.mkdirSync(path.join(miniRepo, "knowledge"), { recursive: true });
		fs.mkdirSync(path.dirname(liveBin), { recursive: true });
		fs.writeFileSync(path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 64;\n");
		fs.writeFileSync(path.join(miniRepo, "knowledge/experiments.jsonl"), '{"id":"base"}\n');
		fs.writeFileSync(liveBin, "#!/bin/sh\necho BASE_V0\n", { mode: 0o755 });

		try {
			spawnSync("git", ["init", "-b", "main"], { cwd: miniRepo });
			spawnSync("git", ["add", "."], { cwd: miniRepo });
			spawnSync(
				"git",
				["-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-m", "init"],
				{ cwd: miniRepo },
			);
			const initHead = spawnSync("git", ["rev-parse", "HEAD"], { cwd: miniRepo, encoding: "utf8" }).stdout.trim();

			// Simulate uncommitted ledger append on main (must survive promotion cleanly)
			fs.appendFileSync(path.join(miniRepo, "knowledge/experiments.jsonl"), '{"id":"exp-prior"}\n');

			const goals = defaultGoalsConfig();
			assert.equal(goals.promotion.promoteToMain, true);
			assert.equal(goals.promotion.targetBranch, "main");

			// 1. Failed live probe -> rolls back binary and leaves BOTH main and autopilot/staging untouched
			const wtBad = createExperimentWorktree(miniRepo, "exp-bad-probe", goals.sandbox, goals.promotion.stagingBranch);
			try {
				fs.writeFileSync(path.join(wtBad.worktreeDir, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 999;\n");
				const candBad = path.join(tmpDir, "cand-bad");
				fs.writeFileSync(candBad, "#!/bin/sh\necho BAD\n", { mode: 0o755 });
				const badRes = await promoteCandidateRelease({
					repoRoot: miniRepo,
					worktreeDir: wtBad.worktreeDir,
					expId: "exp-bad-probe",
					candidateServeBinary: candBad,
					hypothesis: "Bad probe candidate",
					goals,
					releasesRoot,
					liveBinaryPath: liveBin,
					restartProductionHook: async () => {},
					healthAndChatProbeHook: async () => ({ ok: false, reason: "Simulated live probe failure" }),
				});
				assert.equal(badRes.ok, false);
				assert.equal(badRes.promotedToMain, false);
				assert.equal(badRes.stagingCommit, undefined);
				assert.equal(
					spawnSync("git", ["rev-parse", "main"], { cwd: miniRepo, encoding: "utf8" }).stdout.trim(),
					initHead,
				);
				assert.notEqual(
					spawnSync("git", ["rev-parse", "--verify", "refs/heads/autopilot/staging"], { cwd: miniRepo }).status,
					0,
				);
			} finally {
				removeExperimentWorktree(miniRepo, wtBad);
			}

			// 2. Live-verified winner -> auto-promotes to main AND preserves dirty knowledge/experiments.jsonl
			const wtWin = createExperimentWorktree(miniRepo, "exp-win-main", goals.sandbox, goals.promotion.stagingBranch);
			let winSha = "";
			try {
				fs.writeFileSync(path.join(wtWin.worktreeDir, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 128;\n");
				const candWin = path.join(tmpDir, "cand-win");
				fs.writeFileSync(candWin, "#!/bin/sh\necho WIN_128\n", { mode: 0o755 });
				const winRes = await promoteCandidateRelease({
					repoRoot: miniRepo,
					worktreeDir: wtWin.worktreeDir,
					expId: "exp-win-main",
					candidateServeBinary: candWin,
					hypothesis: "Raise TILES to 128",
					goals,
					releasesRoot,
					liveBinaryPath: liveBin,
					restartProductionHook: async () => {},
					healthAndChatProbeHook: async () => ({ ok: true }),
				});
				assert.equal(winRes.ok, true);
				assert.equal(winRes.promoted, true);
				assert.equal(winRes.promotedToMain, true);
				assert.ok(winRes.mainCommit);
				winSha = winRes.mainCommit!;
				assert.equal(
					spawnSync("git", ["rev-parse", "main"], { cwd: miniRepo, encoding: "utf8" }).stdout.trim(),
					winSha,
				);
				assert.equal(
					fs.readFileSync(path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"), "utf8"),
					"pub const TILES: usize = 128;\n",
				);
				assert.ok(
					fs.readFileSync(path.join(miniRepo, "knowledge/experiments.jsonl"), "utf8").includes("exp-prior"),
				);
			} finally {
				removeExperimentWorktree(miniRepo, wtWin);
			}

			// 3. staging_branch mode -> commits to autopilot/staging only, and next worktree branches from autopilot/staging!
			const stagingGoals = defaultGoalsConfig();
			stagingGoals.promotion.mode = "staging_branch";
			const wtStage = createExperimentWorktree(miniRepo, "exp-stage-only", stagingGoals.sandbox, stagingGoals.promotion.stagingBranch);
			let stagedSha = "";
			try {
				fs.writeFileSync(path.join(wtStage.worktreeDir, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 192;\n");
				const candStage = path.join(tmpDir, "cand-stage");
				fs.writeFileSync(candStage, "#!/bin/sh\necho STAGE_192\n", { mode: 0o755 });
				const stRes = await promoteCandidateRelease({
					repoRoot: miniRepo,
					worktreeDir: wtStage.worktreeDir,
					expId: "exp-stage-only",
					candidateServeBinary: candStage,
					hypothesis: "Stage TILES=192",
					goals: stagingGoals,
					releasesRoot,
					liveBinaryPath: liveBin,
				});
				assert.equal(stRes.ok, true);
				assert.equal(stRes.promotedToMain, false);
				assert.ok(stRes.stagingCommit);
				stagedSha = stRes.stagingCommit!;
				assert.equal(
					spawnSync("git", ["rev-parse", "main"], { cwd: miniRepo, encoding: "utf8" }).stdout.trim(),
					winSha,
				);
			} finally {
				removeExperimentWorktree(miniRepo, wtStage);
			}

			// Next worktree must branch from autopilot/staging (stagedSha), not stale main (winSha)
			const wtNext = createExperimentWorktree(miniRepo, "exp-followup", goals.sandbox, goals.promotion.stagingBranch);
			try {
				assert.equal(wtNext.baseCommit, stagedSha);
				assert.equal(
					fs.readFileSync(path.join(wtNext.worktreeDir, "crates/airig-cpu/src/kernels.rs"), "utf8"),
					"pub const TILES: usize = 192;\n",
				);

				// 4. Conflicting uncommitted edit on main's kernels.rs -> binary promotes, staging records commit, main stays safe!
				fs.writeFileSync(path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 777; // user WIP\n");
				fs.writeFileSync(path.join(wtNext.worktreeDir, "crates/airig-cpu/src/kernels.rs"), "pub const TILES: usize = 256;\n");
				const candConflict = path.join(tmpDir, "cand-conflict");
				fs.writeFileSync(candConflict, "#!/bin/sh\necho WIN_256\n", { mode: 0o755 });
				const confRes = await promoteCandidateRelease({
					repoRoot: miniRepo,
					worktreeDir: wtNext.worktreeDir,
					expId: "exp-followup",
					candidateServeBinary: candConflict,
					hypothesis: "Raise TILES to 256",
					goals,
					releasesRoot,
					liveBinaryPath: liveBin,
					restartProductionHook: async () => {},
					healthAndChatProbeHook: async () => ({ ok: true }),
				});
				assert.equal(confRes.ok, true);
				assert.equal(confRes.promoted, true);
				assert.equal(confRes.promotedToMain, false);
				assert.match(confRes.reason, /local uncommitted edits/);
				assert.equal(
					fs.readFileSync(path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"), "utf8"),
					"pub const TILES: usize = 777; // user WIP\n",
				);
				assert.equal(
					spawnSync("git", ["rev-parse", "main"], { cwd: miniRepo, encoding: "utf8" }).stdout.trim(),
					winSha,
				);
			} finally {
				removeExperimentWorktree(miniRepo, wtNext);
			}
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});

describe("GPU Lease, Sleep Window, HSACO & End-to-End Mock Loop", () => {
	it("acquires exclusive GPU-0 lease and recovers stale dead-PID locks", async () => {
		const lockPath = path.join(os.tmpdir(), `airig-gpu-test-${Date.now()}.json`);
		fs.writeFileSync(
			lockPath,
			JSON.stringify({ ticketId: "stale", holderPid: 99999999, acquiredAtMs: 1, purpose: "dead" }),
		);
		const lease = await acquireGpuLease("unit-test", { lockPath, timeoutMs: 2_000 });
		assert.equal(lease.holderPid, process.pid);
		lease.release();
		assert.equal(fs.existsSync(lockPath), false);
	});

	it("evaluates nightly local sleep window accurately", () => {
		const d0230 = new Date(2026, 11, 20, 2, 30, 0);
		const d0535 = new Date(2026, 11, 20, 5, 35, 0);
		const d1400 = new Date(2026, 11, 20, 14, 0, 0);
		assert.equal(isWithinLocalWindow(d0230, "01:00", "05:30"), true);
		assert.equal(isWithinLocalWindow(d0535, "01:00", "05:30"), false);
		assert.equal(isWithinLocalWindow(d0535, "05:30", "06:00"), true);
		assert.equal(isWithinLocalWindow(d1400, "01:00", "05:30"), false);
	});

	it("computes Phase A turn-budget steering milestones and avoids self-throttling idle checks", () => {
		// Phase A steering milestones (18-turn budget)
		assert.equal(
			computePhaseASteerMessage({ turnCount: 5, maxTurns: 18, editsApplied: 0, lastCpuChecksPassed: false, submitted: false }),
			null,
		);
		const turn9 = computePhaseASteerMessage({ turnCount: 9, maxTurns: 18, editsApplied: 0, lastCpuChecksPassed: false, submitted: false });
		assert.ok(turn9?.includes("PHASE A BUDGET CHECK (turn 9/18)"));
		const turn12 = computePhaseASteerMessage({ turnCount: 12, maxTurns: 18, editsApplied: 0, lastCpuChecksPassed: false, submitted: false });
		assert.ok(turn12?.includes("FINAL EDIT WARNING (turn 12/18)"));
		const turn14 = computePhaseASteerMessage({ turnCount: 14, maxTurns: 18, editsApplied: 1, lastCpuChecksPassed: false, submitted: false });
		assert.ok(turn14?.includes("run_cpu_checks"));
		const turn16 = computePhaseASteerMessage({ turnCount: 16, maxTurns: 18, editsApplied: 1, lastCpuChecksPassed: true, submitted: false });
		assert.ok(turn16?.includes("submit_candidate_experiment"));
		assert.equal(
			computePhaseASteerMessage({ turnCount: 16, maxTurns: 18, editsApplied: 1, lastCpuChecksPassed: true, submitted: true }),
			null,
		);

		// Idle check: respect user traffic, ignore Autopilot's own recent requests
		const t0 = 1_800_000_000_000;
		assert.equal(
			isServerIdleForAutopilot({ activeDecodeSlots: 1, lastRequestMs: t0, nowMs: t0 + 1_000, minIdleMinutes: 15, lastAutopilotFinishMs: t0 }),
			false,
		);
		// Iteration 1 with user request 5 min ago -> must defer
		assert.equal(
			isServerIdleForAutopilot({ activeDecodeSlots: 0, lastRequestMs: t0 - 5 * 60_000, nowMs: t0, minIdleMinutes: 15, lastAutopilotFinishMs: 0 }),
			false,
		);
		// Iteration 2 right after Autopilot's own request -> immediately ready (no 15m self-stall)
		assert.equal(
			isServerIdleForAutopilot({ activeDecodeSlots: 0, lastRequestMs: t0, nowMs: t0 + 60_000, minIdleMinutes: 15, lastAutopilotFinishMs: t0 }),
			true,
		);
		// Real user request 30s AFTER Autopilot finished -> must defer for 15m
		assert.equal(
			isServerIdleForAutopilot({ activeDecodeSlots: 0, lastRequestMs: t0 + 30_000, nowMs: t0 + 120_000, minIdleMinutes: 15, lastAutopilotFinishMs: t0 }),
			false,
		);
	});

	it("parses compiled gfx1201 HSACO ELF metadata and searches value-ranked knowledge", () => {
		const hsacoPath = findLatestHsaco(REPO_ROOT);
		assert.ok(hsacoPath, "Expected compiled gfx1201_ops.hsaco in target/");
		const rep = inspectHsaco({ repoRoot: REPO_ROOT, hsacoPath });
		assert.ok(rep.totalKernels >= 200);
		const selfDiff = diffHsacoReports(rep, rep);
		assert.equal(selfDiff.passed, true);

		const k = searchRigKnowledge(REPO_ROOT, "moe_wmma_dn_mxfp4 LDS hipHostRegister");
		assert.ok(k.playbookSections.length >= 2);
		assert.ok(k.priorExperiments.length >= 1);
	});

	it("serves headless Control Plane (:8092) bootstrap & unified UI redirect and runs 3-Phase Mock-GPU loop", async () => {
		// Create an isolated mini git repo copy of knowledge + minimal crate so we never dirty REPO_ROOT's experiments.jsonl
		const miniRepo = fs.mkdtempSync(path.join(os.tmpdir(), "airig-loop-test-"));
		try {
			fs.mkdirSync(path.join(miniRepo, "crates/airig-cpu/src"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "config"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "knowledge"), { recursive: true });

			fs.copyFileSync(
				path.join(REPO_ROOT, "config/autopilot_goals.toml"),
				path.join(miniRepo, "config/autopilot_goals.toml"),
			);
			fs.copyFileSync(
				path.join(REPO_ROOT, "knowledge/tier0_core.md"),
				path.join(miniRepo, "knowledge/tier0_core.md"),
			);
			fs.copyFileSync(
				path.join(REPO_ROOT, "knowledge/experiments.jsonl"),
				path.join(miniRepo, "knowledge/experiments.jsonl"),
			);
			fs.writeFileSync(
				path.join(miniRepo, "crates/airig-cpu/src/kernels.rs"),
				"pub fn sample_kernel(x: i32) -> i32 { x + 1 }\n",
			);

			spawnSync("git", ["init"], { cwd: miniRepo });
			spawnSync("git", ["add", "."], { cwd: miniRepo });
			spawnSync(
				"git",
				[
					"-c",
					"user.name=Test",
					"-c",
					"user.email=test@local",
					"commit",
					"-m",
					"init",
				],
				{ cwd: miniRepo },
			);

			// 1. Test Headless Control Plane Server on ephemeral port
			const cp = await startControlPlaneServer({
				repoRoot: miniRepo,
				port: 0,
				airigBaseUrl: "http://127.0.0.1:59999",
				enableScheduler: false,
			});
			try {
				const redirRes = await fetch(`http://127.0.0.1:${cp.port}/`, { redirect: "manual" });
				assert.equal(redirRes.status, 302);
				assert.equal(redirRes.headers.get("location"), "http://127.0.0.1:59999/dashboard");

				const bootRes = await fetch(`http://127.0.0.1:${cp.port}/api/bootstrap`);
				assert.equal(bootRes.status, 200);
				const boot = (await bootRes.json()) as any;
				assert.equal(boot.controlPlaneOnline, true);
				assert.equal(boot.goals.activeProfile, "max_speed_preserve_quant");
				assert.ok(Array.isArray(boot.hwSamples) && boot.hwSamples.length >= 1);
			} finally {
				await cp.close();
			}

			// 2. Test Iteration 1 unsubmitted Phase A -> preserves nextBaseline, uses REJECTED_UNSUBMITTED, dirties experiments.jsonl
			const beforeCount = loadExperimentHistory(miniRepo).length;
			let baselineCaptureCalls = 0;
			let seenBaselineIds: string[] = [];
			const iter1 = await runAutopilotIteration({
				repoRoot: miniRepo,
				expId: "exp-test-unsubmitted",
				mockGpu: true,
				captureBaselineHook: async () => {
					baselineCaptureCalls += 1;
					const m = makeBaseTrial();
					m.trajectoryIds = ["baseline-prefill-001", "baseline-decode-002"];
					return { arch: "deepseek41", metrics: m };
				},
				syntheticDriver: async ({ baselineTrajectoryIds }) => {
					seenBaselineIds = baselineTrajectoryIds;
					// Deliberately exit without submitting
				},
			});
			assert.equal(baselineCaptureCalls, 1);
			assert.deepEqual(seenBaselineIds, ["baseline-prefill-001", "baseline-decode-002"]);
			assert.equal(iter1.promoted, false);
			assert.equal(iter1.record?.verdict, "REJECTED_UNSUBMITTED");
			assert.ok(iter1.nextBaseline, "Expected unsubmitted iteration to preserve cached baseline");

			// 3. Test Iteration 2 reusing cachedBaseline after miniRepo's knowledge/experiments.jsonl was dirtied by Iteration 1!
			const out = await runAutopilotIteration({
				repoRoot: miniRepo,
				expId: "exp-test-mock",
				mockGpu: true,
				cachedBaseline: iter1.nextBaseline,
				captureBaselineHook: async () => {
					baselineCaptureCalls += 1;
					return { arch: "deepseek41", metrics: makeBaseTrial() };
				},
				syntheticDriver: async ({ worktreeDir, baselineTrajectoryIds, submit }) => {
					seenBaselineIds = baselineTrajectoryIds;
					const targetFile = path.join(worktreeDir, "crates/airig-cpu/src/kernels.rs");
					fs.writeFileSync(
						targetFile,
						"#[inline]\npub fn sample_kernel(x: i32) -> i32 { x.wrapping_add(1) }\n",
					);
					submit({
						hypothesis: "Use wrapping_add in inner loop to avoid overflow branch",
						bottleneckEvidence: "baseline-decode-002 cpu_avx512 SOL=44%",
						rooflineMath: "Saves ~0.4ms across 40 layers",
						priorExperimentsChecked: ["exp-000-baseline"],
						category: "cpu_vnni",
						stage: "micro_polish",
					});
				},
			});
			// Baseline hook MUST NOT have been re-called on Iteration 2
			assert.equal(baselineCaptureCalls, 1);
			assert.deepEqual(seenBaselineIds, ["baseline-prefill-001", "baseline-decode-002"]);
			assert.equal(out.promoted, true);
			assert.equal(out.gate?.verdict, "PROMOTED");
			const afterHist = loadExperimentHistory(miniRepo);
			assert.equal(afterHist.length, beforeCount + 2);
			assert.equal(afterHist[afterHist.length - 1].id, "exp-test-mock");
			// Verify ephemeral worktree was cleaned up
			assert.equal(fs.existsSync(path.join(miniRepo, ".airig-lab/worktrees/exp-test-mock")), false);
		} finally {
			fs.rmSync(miniRepo, { recursive: true, force: true });
		}
	});

	it("enables [learning] engine_perf + systemd AIRIG_* parity and enforces PHASE A READ-LOCK until first edit", async () => {
		const goals = loadGoalsConfig(REPO_ROOT);
		assert.equal(goals.learning.mode, "engine_perf");
		assert.equal(goals.learning.consolidateKnowledgeNightly, true);
		assert.equal(goals.sandbox.maxTurnsPerPhase, 24);
		assert.equal(defaultGoalsConfig().learning.mode, "engine_perf");

		const parsedEnv = parseSystemdEnvironmentLine(
			'LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm-7.2.4/lib AIRIG_DSV41_PSR=balanced UNRELATED_VAR=1 "AIRIG_STAGE_THREADS=1"',
		);
		assert.equal(parsedEnv.AIRIG_DSV41_PSR, "balanced");
		assert.equal(parsedEnv.AIRIG_STAGE_THREADS, "1");
		assert.equal(parsedEnv.LD_LIBRARY_PATH, "/opt/rocm/lib:/opt/rocm-7.2.4/lib");
		assert.equal(parsedEnv.UNRELATED_VAR, undefined);

		const state: AutopilotToolSessionState = {
			lastCpuChecksPassed: false,
			lastCpuCheckSummary: "",
			compileAttempts: 0,
			editsApplied: 0,
			readCalls: 28,
			submitted: null,
			recordedLesson: null,
		};
		const tools = buildAutopilotTools(
			{
				repoRoot: REPO_ROOT,
				worktreeDir: REPO_ROOT,
				expId: "exp-readlock-test",
				sharedCargoTargetDir: path.join(REPO_ROOT, "target"),
				airigBaseUrl: "http://127.0.0.1:8091",
				goals,
				getTurnContext: () => ({ turnCount: 15, maxTurns: 24 }),
				onCandidateSubmitted: () => {},
			},
			state,
		);
		const codeIntel = tools.find((t) => t.name === "code_intel");
		assert.ok(codeIntel);
		const lockedOut = await codeIntel.execute(
			"t1",
			{ action: "rg_search", target: "PinnedPool" },
			undefined,
			undefined,
			{} as any,
		);
		const lockedText = String((lockedOut.content[0] as any)?.text ?? "");
		assert.match(lockedText, /PHASE A READ-LOCK/);

		state.editsApplied = 1;
		const unlockedOut = await codeIntel.execute(
			"t2",
			{ action: "rg_search", target: "PinnedPool", path_filter: "crates/airig-cpu/**" },
			undefined,
			undefined,
			{} as any,
		);
		const unlockedText = String((unlockedOut.content[0] as any)?.text ?? "");
		assert.doesNotMatch(unlockedText, /PHASE A READ-LOCK/);
	});

	it("analyzes real Tree-sitter ASTs and multi-hop call graphs across polyglot languages and rejects no-op edits", async () => {
		const polyDir = fs.mkdtempSync(path.join(os.tmpdir(), "airig-poly-ast-"));
		try {
			fs.mkdirSync(path.join(polyDir, ".git"));
			fs.mkdirSync(path.join(polyDir, "crates/airig-cpu/src"), { recursive: true });
			// 1. Rust 3-hop chain + comment/string decoys that must NOT pollute AST call graph
			fs.writeFileSync(
				path.join(polyDir, "crates/airig-cpu/src/lib.rs"),
				[
					"pub struct Engine;",
					"impl Engine {",
					"    pub fn entry_dispatch(&self, x: i32) -> i32 {",
					'        // decoy_never_called(x);',
					'        let _msg = "decoy_never_called(1)";',
					"        mid_transform(x)",
					"    }",
					"}",
					"pub fn mid_transform(v: i32) -> i32 {",
					"    leaf_kernel_math(v) + 1",
					"}",
					"pub fn leaf_kernel_math(z: i32) -> i32 { z * 2 }",
					"pub fn decoy_never_called(z: i32) -> i32 { z }",
				].join("\n"),
				"utf8",
			);
			// 2. HIP C++ __global__ kernel + <<<grid, block>>> chevron launch
			fs.writeFileSync(
				path.join(polyDir, "kern.hip"),
				[
					'__device__ __forceinline__ float warp_reduce(float v) { return v; }',
					'extern "C" __global__ void __launch_bounds__(256) rms_kernel(float* x) {',
					"    float r = warp_reduce(x[0]);",
					"    x[0] = r;",
					"}",
					"void host_launch(float* d_x) {",
					"    rms_kernel<<<64, 256>>>(d_x);",
					"}",
				].join("\n"),
				"utf8",
			);
			// 3. Python, Go, Java, TypeScript, Zig, Ruby, Bash
			fs.writeFileSync(
				path.join(polyDir, "worker.py"),
				"class Worker:\n    def run_job(self, n):\n        return compute_step(n)\n\ndef compute_step(k):\n    return k + 1\n",
				"utf8",
			);
			fs.writeFileSync(
				path.join(polyDir, "svc.go"),
				"package main\nfunc ServeReq(x int) int { return ValidateInput(x) }\nfunc ValidateInput(x int) int { return x }\n",
				"utf8",
			);
			fs.writeFileSync(
				path.join(polyDir, "App.java"),
				"class App { int start(int x) { return helperJava(x); } int helperJava(int y) { return y; } }\n",
				"utf8",
			);
			fs.writeFileSync(
				path.join(polyDir, "math.zig"),
				"pub fn zigEntry(x: i32) i32 { return zigLeaf(x); }\npub fn zigLeaf(y: i32) i32 { return y; }\n",
				"utf8",
			);
			fs.writeFileSync(
				path.join(polyDir, "run.sh"),
				"deploy_main() {\n  build_step \"$1\"\n}\nbuild_step() {\n  true\n}\n",
				"utf8",
			);

			// Verify AST explore finds Rust callers/callees and ignores comments & string literals
			const expMid = await exploreSymbolsAst(polyDir, "mid_transform");
			assert.equal(expMid.engine, "tree-sitter-ast");
			assert.equal(expMid.definitions.length, 1);
			assert.equal(expMid.definitions[0].astCallers[0]?.callerName, "Engine::entry_dispatch");
			assert.equal(expMid.definitions[0].astCallees[0]?.calleeName, "leaf_kernel_math");

			const expDecoy = await exploreSymbolsAst(polyDir, "decoy_never_called");
			assert.equal(expDecoy.definitions[0].astCallers.length, 0, "Comments/strings must not create AST call edges");

			// Verify shortest 3-hop call path BFS (`entry_dispatch -> leaf_kernel_math`)
			const cgRust = await queryProjectCallGraph(polyDir, "entry_dispatch -> leaf_kernel_math");
			assert.ok(cgRust.shortestPath);
			assert.deepEqual(
				cgRust.shortestPath.map((s) => s.symbol.name),
				["entry_dispatch", "mid_transform", "leaf_kernel_math"],
			);
			assert.match(formatCallGraphReport(cgRust), /Shortest Call Path/);

			// Verify HIP __global__ + <<<grid, block>>> launch parsed without syntax error and linked in call graph
			const hipTree = await inspectFileAstTree(polyDir, "kern.hip", { maxDepth: 4 });
			assert.match(hipTree, /hasError=false/);
			const cgHip = await queryProjectCallGraph(polyDir, "host_launch -> warp_reduce");
			assert.deepEqual(
				cgHip.shortestPath?.map((s) => s.symbol.name),
				["host_launch", "rms_kernel", "warp_reduce"],
			);

			// Verify Python, Go, Java, Zig, and Bash call graphs all resolve cleanly
			for (const pair of [
				"run_job -> compute_step",
				"ServeReq -> ValidateInput",
				"start -> helperJava",
				"zigEntry -> zigLeaf",
				"deploy_main -> build_step",
			]) {
				const cg = await queryProjectCallGraph(polyDir, pair);
				assert.equal(cg.shortestPath?.length, 2, `Expected 2-node AST call path for ${pair}`);
			}

			// Verify edit_worktree_file rejects identical target === replacement (0-line no-op)
			const goals = loadGoalsConfig(REPO_ROOT);
			const st: AutopilotToolSessionState = {
				lastCpuChecksPassed: false,
				lastCpuCheckSummary: "",
				compileAttempts: 0,
				editsApplied: 0,
				readCalls: 0,
				submitted: null,
				recordedLesson: null,
			};
			const tools = buildAutopilotTools(
				{
					repoRoot: polyDir,
					worktreeDir: polyDir,
					expId: "exp-noop-edit",
					sharedCargoTargetDir: path.join(REPO_ROOT, "target"),
					airigBaseUrl: "http://127.0.0.1:8091",
					goals,
					onCandidateSubmitted: () => {},
				},
				st,
			);
			const editTool = tools.find((t) => t.name === "edit_worktree_file")!;
			const noopRes = await editTool.execute(
				"e1",
				{
					path: "crates/airig-cpu/src/lib.rs",
					target: "pub fn leaf_kernel_math(z: i32) -> i32 { z * 2 }",
					replacement: "pub fn leaf_kernel_math(z: i32) -> i32 { z * 2 }",
				},
				undefined,
				undefined,
				{} as any,
			);
			assert.match(String((noopRes.content[0] as any)?.text ?? ""), /0-line no-op/);
			assert.equal(st.editsApplied, 0);
		} finally {
			fs.rmSync(polyDir, { recursive: true, force: true });
		}
	});
});
