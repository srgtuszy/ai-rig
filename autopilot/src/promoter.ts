import { spawnSync } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AutopilotGoalsConfig } from "./goals.ts";

export interface BinaryLineageState {
	releasesRoot: string;
	liveBinaryPath: string;
	currentReleaseDir: string | null;
	lastKnownGoodReleaseDir: string | null;
}

export interface PromotionOptions {
	repoRoot: string;
	worktreeDir?: string;
	expId: string;
	candidateServeBinary: string;
	candidateCtlBinary?: string;
	hypothesis: string;
	goals: AutopilotGoalsConfig;
	releasesRoot?: string;
	liveBinaryPath?: string;
	airigBaseUrl?: string;
	/** Custom restart & probe hooks for deterministic unit testing without systemd */
	restartProductionHook?: () => Promise<void>;
	healthAndChatProbeHook?: () => Promise<{ ok: boolean; reason?: string }>;
}

export interface PromotionOutcome {
	ok: boolean;
	promoted: boolean;
	rolledBack: boolean;
	releaseDir: string;
	stagingCommit?: string;
	reason: string;
}

export function defaultReleasesRoot(): string {
	const dataDir = process.env.AIRIG_DATA_DIR || path.join(os.homedir(), ".local", "share", "ai-rig");
	return dataDir;
}

export function defaultLiveBinaryPath(): string {
	return (
		process.env.AIRIG_LIVE_SERVE_BIN ||
		path.join(os.homedir(), "projects", "ai-rig", "target", "release", "airig-serve")
	);
}

function readSymlinkTargetOrNull(linkPath: string): string | null {
	try {
		if (!fs.existsSync(linkPath)) return null;
		return fs.realpathSync(linkPath);
	} catch {
		return null;
	}
}

export function inspectBinaryLineage(options?: {
	releasesRoot?: string;
	liveBinaryPath?: string;
}): BinaryLineageState {
	const root = options?.releasesRoot ?? defaultReleasesRoot();
	const binDir = path.join(root, "bin");
	return {
		releasesRoot: root,
		liveBinaryPath: options?.liveBinaryPath ?? defaultLiveBinaryPath(),
		currentReleaseDir: readSymlinkTargetOrNull(path.join(binDir, "current")),
		lastKnownGoodReleaseDir: readSymlinkTargetOrNull(path.join(binDir, "last_known_good")),
	};
}

function atomicSymlinkSwap(targetDir: string, linkPath: string): void {
	fs.mkdirSync(path.dirname(linkPath), { recursive: true });
	const tmpLink = `${linkPath}.tmp.${process.pid}.${Date.now()}`;
	try {
		fs.rmSync(tmpLink, { force: true });
	} catch {
		// ignore
	}
	fs.symlinkSync(targetDir, tmpLink);
	fs.renameSync(tmpLink, linkPath);
}

function atomicCopyExecutable(srcBin: string, dstBin: string): void {
	fs.mkdirSync(path.dirname(dstBin), { recursive: true });
	const tmpDst = `${dstBin}.tmp.${process.pid}.${Date.now()}`;
	fs.copyFileSync(srcBin, tmpDst);
	fs.chmodSync(tmpDst, 0o755);
	fs.renameSync(tmpDst, dstBin);
}

export async function defaultRestartProductionService(): Promise<void> {
	const res = spawnSync("systemctl", ["--user", "restart", "ai-rig-serve.service"], {
		encoding: "utf8",
		timeout: 30_000,
	});
	if (res.status !== 0) {
		throw new Error(`systemctl --user restart ai-rig-serve.service failed: ${res.stderr}`);
	}
}

export async function defaultHealthAndChatProbe(
	baseUrl: string,
	goals: AutopilotGoalsConfig,
): Promise<{ ok: boolean; reason?: string }> {
	const origin = baseUrl.replace(/\/+$/, "");
	const deadline = Date.now() + 180_000;
	let statusJson: any = null;

	while (Date.now() < deadline) {
		try {
			const h = await fetch(`${origin}/health`, { signal: AbortSignal.timeout(2_500) });
			if (h.ok) {
				const st = await fetch(`${origin}/v1/status`, { signal: AbortSignal.timeout(2_500) });
				if (st.ok) {
					statusJson = await st.json();
					break;
				}
			}
		} catch {
			// still loading shards into VRAM/DDR5
		}
		await new Promise((r) => setTimeout(r, 1_000));
	}

	if (!statusJson) {
		return { ok: false, reason: "Timed out waiting for /health and /v1/status after binary hot-swap" };
	}

	if (statusJson.arch === "deepseek41") {
		const q = statusJson.quant_integrity ?? {};
		if (goals.invariants.requireQ8DenseTrunk && q.dense_q8_intact === false) {
			return { ok: false, reason: "Post-swap /v1/status failed dense_q8_intact attestation" };
		}
		if (typeof q.bank_a_mxfp4_experts === "number" && q.bank_a_mxfp4_experts < goals.invariants.minBankAMxfp4Experts) {
			return {
				ok: false,
				reason: `Post-swap Bank A MXFP4 experts (${q.bank_a_mxfp4_experts}) < ${goals.invariants.minBankAMxfp4Experts}`,
			};
		}
	}

	if (goals.promotion.requireLiveChatProbe) {
		try {
			const chatRes = await fetch(`${origin}/v1/chat/completions`, {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: statusJson.model || goals.invariants.targetModel,
					messages: [{ role: "user", content: "Reply with the exact single word READY." }],
					max_tokens: 16,
					temperature: 0,
					stream: false,
				}),
				signal: AbortSignal.timeout(30_000),
			});
			if (!chatRes.ok) {
				return { ok: false, reason: `Post-swap live chat probe returned HTTP ${chatRes.status}` };
			}
			const body = (await chatRes.json()) as any;
			const text = String(body?.choices?.[0]?.message?.content ?? "");
			const reasoning = String(body?.choices?.[0]?.message?.reasoning_content ?? "");
			if (!text.trim() && !reasoning.trim()) {
				return { ok: false, reason: "Post-swap live chat probe returned empty completion" };
			}
		} catch (err) {
			return {
				ok: false,
				reason: `Post-swap live chat probe threw: ${err instanceof Error ? err.message : String(err)}`,
			};
		}
	}

	return { ok: true };
}

/**
 * Commits the winning worktree diff onto the local `autopilot/staging` branch without
 * touching the user's checked-out working tree or pushing to any remote.
 */
function recordWinningDiffOnStagingBranch(
	repoRoot: string,
	worktreeDir: string,
	stagingBranch: string,
	expId: string,
	hypothesis: string,
): string | undefined {
	try {
		spawnSync("git", ["add", "-u"], { cwd: worktreeDir, encoding: "utf8" });
		const commitRes = spawnSync(
			"git",
			["commit", "-m", `autopilot(${expId}): ${hypothesis.slice(0, 100)}`],
			{
				cwd: worktreeDir,
				encoding: "utf8",
				env: {
					...process.env,
					GIT_AUTHOR_NAME: "AI-Rig Autopilot",
					GIT_AUTHOR_EMAIL: "autopilot@ai-rig.local",
					GIT_COMMITTER_NAME: "AI-Rig Autopilot",
					GIT_COMMITTER_EMAIL: "autopilot@ai-rig.local",
				},
			},
		);
		if (commitRes.status !== 0) return undefined;
		const shaRes = spawnSync("git", ["rev-parse", "HEAD"], { cwd: worktreeDir, encoding: "utf8" });
		const sha = shaRes.stdout?.trim();
		if (sha) {
			spawnSync("git", ["branch", "-f", stagingBranch, sha], { cwd: repoRoot, encoding: "utf8" });
			return sha;
		}
	} catch {
		// non-fatal in mock/temp repos
	}
	return undefined;
}

/**
 * Atomically promotes a verified candidate binary into `~/.local/share/ai-rig/releases/<expId>/`,
 * snapshots the prior production binary as `last_known_good`, hot-swaps live `airig-serve`,
 * runs `/health` + quant floor + 1-turn live chat probe, and auto-rolls back on any failure.
 */
export async function promoteCandidateRelease(opts: PromotionOptions): Promise<PromotionOutcome> {
	const root = opts.releasesRoot ?? defaultReleasesRoot();
	const releasesDir = path.join(root, "releases");
	const binDir = path.join(root, "bin");
	const liveBin = opts.liveBinaryPath ?? defaultLiveBinaryPath();
	const airigUrl = opts.airigBaseUrl ?? "http://127.0.0.1:8091";

	fs.mkdirSync(releasesDir, { recursive: true });
	fs.mkdirSync(binDir, { recursive: true });

	const currentLink = path.join(binDir, "current");
	const lkgLink = path.join(binDir, "last_known_good");

	// 1. Ensure `last_known_good` always matches the actual `liveBin` on disk before overwriting it
	// (protects interactive daytime `cargo build --release` binaries from rolling back to an older release).
	const sha256File = (p: string): string | null => {
		try {
			if (!fs.existsSync(p)) return null;
			return crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
		} catch {
			return null;
		}
	};
	let prevGoodDir = readSymlinkTargetOrNull(currentLink) ?? readSymlinkTargetOrNull(lkgLink);
	const liveSha = sha256File(liveBin);
	const prevSha = prevGoodDir ? sha256File(path.join(prevGoodDir, "airig-serve")) : null;
	if (liveSha && (!prevGoodDir || liveSha !== prevSha)) {
		const snapDir = path.join(releasesDir, `baseline-pre-${opts.expId}-${Date.now()}`);
		fs.mkdirSync(snapDir, { recursive: true });
		atomicCopyExecutable(liveBin, path.join(snapDir, "airig-serve"));
		atomicSymlinkSwap(snapDir, lkgLink);
		prevGoodDir = snapDir;
	} else if (prevGoodDir) {
		atomicSymlinkSwap(prevGoodDir, lkgLink);
	}

	// 2. Stage new immutable release directory
	const releaseDir = path.join(releasesDir, opts.expId);
	fs.mkdirSync(releaseDir, { recursive: true });
	const stagedServe = path.join(releaseDir, "airig-serve");
	atomicCopyExecutable(opts.candidateServeBinary, stagedServe);
	if (opts.candidateCtlBinary && fs.existsSync(opts.candidateCtlBinary)) {
		atomicCopyExecutable(opts.candidateCtlBinary, path.join(releaseDir, "airig-ctl"));
	}

	const stagingCommit = opts.worktreeDir
		? recordWinningDiffOnStagingBranch(
				opts.repoRoot,
				opts.worktreeDir,
				opts.goals.promotion.stagingBranch,
				opts.expId,
				opts.hypothesis,
			)
		: undefined;

	if (opts.goals.promotion.mode === "staging_branch") {
		return {
			ok: true,
			promoted: false,
			rolledBack: false,
			releaseDir,
			stagingCommit,
			reason: `Staged release in ${releaseDir} and branch ${opts.goals.promotion.stagingBranch} (staging_branch mode)`,
		};
	}

	// 3. `auto_promote`: atomically swap `current` symlink + live `ExecStart` binary
	atomicSymlinkSwap(releaseDir, currentLink);
	atomicCopyExecutable(stagedServe, liveBin);

	const restartFn = opts.restartProductionHook ?? defaultRestartProductionService;
	const probeFn = opts.healthAndChatProbeHook ?? (() => defaultHealthAndChatProbe(airigUrl, opts.goals));

	try {
		await restartFn();
		const probe = await probeFn();
		if (!probe.ok) {
			throw new Error(probe.reason || "Post-swap health/chat probe failed");
		}
		return {
			ok: true,
			promoted: true,
			rolledBack: false,
			releaseDir,
			stagingCommit,
			reason: `Hot-swapped live airig-serve to ${opts.expId} and verified /health + quant floor + live chat probe`,
		};
	} catch (err) {
		const errMsg = err instanceof Error ? err.message : String(err);
		// Instant atomic rollback to last_known_good
		const rb = await rollbackToLastKnownGood({
			releasesRoot: root,
			liveBinaryPath: liveBin,
			restartProductionHook: restartFn,
		});
		return {
			ok: false,
			promoted: false,
			rolledBack: rb.ok,
			releaseDir,
			stagingCommit,
			reason: `Hot-swap probe failed (${errMsg}); auto-rollback=${rb.ok ? "RESTORED" : rb.reason}`,
		};
	}
}

export async function rollbackToLastKnownGood(options?: {
	releasesRoot?: string;
	liveBinaryPath?: string;
	restartProductionHook?: () => Promise<void>;
}): Promise<{ ok: boolean; restoredFrom: string | null; reason: string }> {
	const root = options?.releasesRoot ?? defaultReleasesRoot();
	const binDir = path.join(root, "bin");
	const liveBin = options?.liveBinaryPath ?? defaultLiveBinaryPath();
	const lkgDir = readSymlinkTargetOrNull(path.join(binDir, "last_known_good"));
	if (!lkgDir) {
		return { ok: false, restoredFrom: null, reason: "No last_known_good symlink found" };
	}
	const lkgServe = path.join(lkgDir, "airig-serve");
	if (!fs.existsSync(lkgServe)) {
		return { ok: false, restoredFrom: lkgDir, reason: `Missing binary at ${lkgServe}` };
	}

	atomicSymlinkSwap(lkgDir, path.join(binDir, "current"));
	atomicCopyExecutable(lkgServe, liveBin);

	const restartFn = options?.restartProductionHook ?? defaultRestartProductionService;
	await restartFn();
	return {
		ok: true,
		restoredFrom: lkgDir,
		reason: `Restored live airig-serve from ${lkgDir}`,
	};
}
