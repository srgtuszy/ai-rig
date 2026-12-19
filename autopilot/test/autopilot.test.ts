import * as assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { type BenchTrialMetrics, evaluateCandidateGates } from "../src/gates.ts";
import { defaultGoalsConfig, loadGoalsConfig } from "../src/goals.ts";
import { acquireGpuLease } from "../src/gpu_lease.ts";
import { diffHsacoReports, findLatestHsaco, inspectHsaco } from "../src/intel/hsaco.ts";
import { loadExperimentHistory, searchRigKnowledge } from "../src/intel/knowledge.ts";
import { runAutopilotIteration } from "../src/loop.ts";
import { inspectBinaryLineage, promoteCandidateRelease } from "../src/promoter.ts";
import { isWithinLocalWindow } from "../src/scheduler.ts";
import { startControlPlaneServer } from "../src/server.ts";
import { auditDiffText, validateWorktreePath } from "../src/worktree.ts";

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

	it("serves Control Plane (:8092) bootstrap & dashboard assets and runs 3-Phase Mock-GPU loop", async () => {
		// Create an isolated mini git repo copy of knowledge + minimal crate so we never dirty REPO_ROOT's experiments.jsonl
		const miniRepo = fs.mkdtempSync(path.join(os.tmpdir(), "airig-loop-test-"));
		try {
			fs.mkdirSync(path.join(miniRepo, "crates/airig-cpu/src"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "config"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "knowledge"), { recursive: true });
			fs.mkdirSync(path.join(miniRepo, "dashboard"), { recursive: true });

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
			for (const asset of ["index.html", "styles.css", "app.js"]) {
				fs.copyFileSync(path.join(REPO_ROOT, "dashboard", asset), path.join(miniRepo, "dashboard", asset));
			}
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

			// 1. Test Control Plane Server on ephemeral port
			const cp = await startControlPlaneServer({
				repoRoot: miniRepo,
				port: 0,
				airigBaseUrl: "http://127.0.0.1:59999",
				enableScheduler: false,
			});
			try {
				const htmlRes = await fetch(`http://127.0.0.1:${cp.port}/`);
				assert.equal(htmlRes.status, 200);
				const html = await htmlRes.text();
				assert.ok(html.includes("AI-Rig Trajectory &amp; Autopilot Console"));

				const bootRes = await fetch(`http://127.0.0.1:${cp.port}/api/bootstrap`);
				assert.equal(bootRes.status, 200);
				const boot = (await bootRes.json()) as any;
				assert.equal(boot.goals.activeProfile, "max_speed_preserve_quant");
				assert.ok(Array.isArray(boot.hwSamples) && boot.hwSamples.length >= 1);
			} finally {
				await cp.close();
			}

			// 2. Test full 3-Phase runAutopilotIteration with pre-Phase-A baseline capture + syntheticDriver + mockGpu
			const beforeCount = loadExperimentHistory(miniRepo).length;
			let baselineCaptureCalls = 0;
			let seenBaselineIds: string[] = [];
			const out = await runAutopilotIteration({
				repoRoot: miniRepo,
				expId: "exp-test-mock",
				mockGpu: true,
				captureBaselineHook: async () => {
					baselineCaptureCalls += 1;
					const m = makeBaseTrial();
					m.trajectoryIds = ["baseline-prefill-001", "baseline-decode-002"];
					return { arch: "deepseek41", metrics: m };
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
			assert.equal(baselineCaptureCalls, 1);
			assert.deepEqual(seenBaselineIds, ["baseline-prefill-001", "baseline-decode-002"]);
			assert.equal(out.promoted, true);
			assert.equal(out.gate?.verdict, "PROMOTED");
			const afterHist = loadExperimentHistory(miniRepo);
			assert.equal(afterHist.length, beforeCount + 1);
			assert.equal(afterHist[afterHist.length - 1].id, "exp-test-mock");
			// Verify ephemeral worktree was cleaned up
			assert.equal(fs.existsSync(path.join(miniRepo, ".airig-lab/worktrees/exp-test-mock")), false);
		} finally {
			fs.rmSync(miniRepo, { recursive: true, force: true });
		}
	});
});
