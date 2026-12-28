import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { type AutopilotGoalsConfig, defaultGoalsConfig } from "./goals.ts";

export interface WorktreeHandle {
	expId: string;
	repoRoot: string;
	worktreeDir: string;
	branchName: string;
	baseCommit: string;
}

export interface DiffAuditResult {
	ok: boolean;
	filesChanged: string[];
	linesAdded: number;
	linesRemoved: number;
	totalLinesChanged: number;
	touchesFidelitySensitiveCode: boolean;
	touchesHipKernels: boolean;
	violations: string[];
	unifiedDiff: string;
}

function globToRegExp(glob: string): RegExp {
	let out = "^";
	for (let i = 0; i < glob.length; i++) {
		const ch = glob[i];
		if (ch === "*") {
			if (glob[i + 1] === "*") {
				if (glob[i + 2] === "/") {
					out += "(?:.*/)?";
					i += 2;
				} else {
					out += ".*";
					i += 1;
				}
			} else {
				out += "[^/]*";
			}
		} else if (".+?^${}()|[]\\".includes(ch)) {
			out += `\\${ch}`;
		} else {
			out += ch;
		}
	}
	out += "$";
	return new RegExp(out);
}

export function normalizeRepoRelativePath(relPath: string): string {
	const cleaned = relPath.replace(/\\/g, "/").replace(/^\.\/+/, "").trim();
	return path.posix.normalize(cleaned);
}

/**
 * Returns true iff `relPath` is permitted for writes under `sandbox`:
 * not matching any `immutableDenylist` glob and matching at least one `writableGlobs` pattern.
 */
export function isPathWritableInSandbox(
	relPath: string,
	sandbox: AutopilotGoalsConfig["sandbox"],
): boolean {
	const normalizedRel = normalizeRepoRelativePath(relPath);
	if (
		!normalizedRel ||
		normalizedRel === "." ||
		normalizedRel === ".." ||
		normalizedRel.startsWith("../") ||
		normalizedRel.includes("/../")
	) {
		return false;
	}
	for (const deny of sandbox.immutableDenylist) {
		if (globToRegExp(deny).test(normalizedRel)) {
			return false;
		}
	}
	return sandbox.writableGlobs.some((g) => globToRegExp(g).test(normalizedRel));
}

/**
 * Validates whether a relative path inside an experiment worktree is permitted for read or write.
 * Blocks path traversal (`..`), symlinks escaping the worktree root, `immutableDenylist`,
 * and (for writes) anything outside `writableGlobs`.
 */
export function validateWorktreePath(
	worktreeDir: string,
	relPath: string,
	mode: "read" | "write",
	sandbox: AutopilotGoalsConfig["sandbox"],
): { ok: true; absPath: string; normalizedRel: string } | { ok: false; reason: string } {
	if (!relPath || !relPath.trim()) {
		return { ok: false, reason: "Empty file path" };
	}
	if (path.isAbsolute(relPath)) {
		return { ok: false, reason: `Absolute paths are forbidden (${relPath}); pass a worktree-relative path` };
	}
	const normalizedRel = normalizeRepoRelativePath(relPath);
	if (
		normalizedRel === "." ||
		normalizedRel === ".." ||
		normalizedRel.startsWith("../") ||
		normalizedRel.includes("/../")
	) {
		return { ok: false, reason: `Path traversal outside worktree is forbidden (${relPath})` };
	}

	const canonRoot = fs.realpathSync(worktreeDir);
	const candidateAbs = path.resolve(canonRoot, normalizedRel);
	if (candidateAbs !== canonRoot && !candidateAbs.startsWith(`${canonRoot}${path.sep}`)) {
		return { ok: false, reason: `Resolved path escapes worktree root (${relPath})` };
	}

	// Check existing parent/target realpath to prevent symlink escape
	let probe = candidateAbs;
	while (!fs.existsSync(probe)) {
		const parent = path.dirname(probe);
		if (parent === probe) break;
		probe = parent;
	}
	if (fs.existsSync(probe)) {
		const realProbe = fs.realpathSync(probe);
		if (realProbe !== canonRoot && !realProbe.startsWith(`${canonRoot}${path.sep}`)) {
			return { ok: false, reason: `Symlink target escapes worktree sandbox (${relPath})` };
		}
	}

	if (mode === "read") {
		if (normalizedRel.startsWith(".git/") || normalizedRel === ".git") {
			return { ok: false, reason: "Reading raw .git internals is disallowed" };
		}
		return { ok: true, absPath: candidateAbs, normalizedRel };
	}

	// Hard immutable denylist ALWAYS overrides writableGlobs
	for (const deny of sandbox.immutableDenylist) {
		if (globToRegExp(deny).test(normalizedRel)) {
			return {
				ok: false,
				reason: `Path '${normalizedRel}' matches immutable security denylist '${deny}' (tests, build.rs, Cargo.toml, bins, autopilot, config are read-only)`,
			};
		}
	}

	const allowed = sandbox.writableGlobs.some((g) => globToRegExp(g).test(normalizedRel));
	if (!allowed) {
		return {
			ok: false,
			reason: `Path '${normalizedRel}' is outside writable engine crates (${sandbox.writableGlobs.join(", ")})`,
		};
	}

	return { ok: true, absPath: candidateAbs, normalizedRel };
}

/**
 * Deterministic pre-build diff policy scanner.
 * Rejects edits that touch denied files, exceed blast-radius limits, or introduce
 * process-spawning, network-socket, filesystem-wiping, or H-AREX-disabling primitives.
 */
export function auditDiffText(
	unifiedDiff: string,
	changedPaths: string[],
	sandbox: AutopilotGoalsConfig["sandbox"],
): DiffAuditResult {
	const violations: string[] = [];
	const normalizedFiles = changedPaths.map(normalizeRepoRelativePath).filter(Boolean);

	if (normalizedFiles.length > sandbox.maxFilesChanged) {
		violations.push(
			`Blast-radius cap exceeded: ${normalizedFiles.length} files modified (maxFilesChanged = ${sandbox.maxFilesChanged})`,
		);
	}

	for (const f of normalizedFiles) {
		for (const deny of sandbox.immutableDenylist) {
			if (globToRegExp(deny).test(f)) {
				violations.push(`Modified file '${f}' violates immutable denylist '${deny}'`);
			}
		}
		const inWritable = sandbox.writableGlobs.some((g) => globToRegExp(g).test(f));
		if (!inWritable) {
			violations.push(`Modified file '${f}' is outside writableGlobs`);
		}
	}

	let linesAdded = 0;
	let linesRemoved = 0;
	let currentFile = "";

	for (const line of unifiedDiff.split("\n")) {
		if (line.startsWith("+++ b/")) {
			currentFile = normalizeRepoRelativePath(line.slice(6));
			continue;
		}
		if (line.startsWith("--- ")) continue;
		if (line.startsWith("+")) {
			linesAdded += 1;
			const addedCode = line.slice(1);
			for (const pat of sandbox.forbiddenDiffPatterns) {
				if (addedCode.includes(pat)) {
					violations.push(`Forbidden pattern '${pat}' added in '${currentFile || "diff"}'`);
				}
			}
		} else if (line.startsWith("-")) {
			linesRemoved += 1;
		}
	}

	const totalLinesChanged = linesAdded + linesRemoved;
	if (totalLinesChanged > sandbox.maxLinesChanged) {
		violations.push(
			`Blast-radius cap exceeded: ${totalLinesChanged} lines added+removed (maxLinesChanged = ${sandbox.maxLinesChanged})`,
		);
	}

	const touchesHipKernels = normalizedFiles.some((f) => f.startsWith("crates/airig-hip/"));
	const touchesFidelitySensitiveCode = normalizedFiles.some(
		(f) =>
			f.startsWith("crates/airig-hip/") ||
			f.startsWith("crates/airig-models/") ||
			f.startsWith("crates/airig-cpu/src/kernels.rs"),
	);

	return {
		ok: violations.length === 0,
		filesChanged: normalizedFiles,
		linesAdded,
		linesRemoved,
		totalLinesChanged,
		touchesFidelitySensitiveCode,
		touchesHipKernels,
		violations,
		unifiedDiff,
	};
}

export function auditWorktreeDiff(worktreeDir: string, sandbox: AutopilotGoalsConfig["sandbox"]): DiffAuditResult {
	const statusRes = spawnSync("git", ["status", "--porcelain", "-uall"], {
		cwd: worktreeDir,
		encoding: "utf8",
		timeout: 10_000,
	});
	const changedPaths: string[] = [];
	if (statusRes.status === 0 && statusRes.stdout) {
		for (const raw of statusRes.stdout.split("\n")) {
			if (raw.length < 4) continue;
			const filePart = raw.slice(3).trim();
			const arrow = filePart.indexOf(" -> ");
			changedPaths.push(arrow >= 0 ? filePart.slice(arrow + 4) : filePart);
		}
	}

	const diffRes = spawnSync("git", ["diff", "--no-ext-diff", "HEAD"], {
		cwd: worktreeDir,
		encoding: "utf8",
		maxBuffer: 8 * 1024 * 1024,
		timeout: 10_000,
	});
	const unifiedDiff = diffRes.stdout ?? "";
	return auditDiffText(unifiedDiff, changedPaths, sandbox);
}

export function createExperimentWorktree(
	repoRoot: string,
	expId: string,
	sandbox: AutopilotGoalsConfig["sandbox"] = defaultGoalsConfig().sandbox,
	stagingBranch?: string,
): WorktreeHandle {
	const safeId = expId.replace(/[^A-Za-z0-9_-]/g, "");
	if (!safeId) throw new Error(`Invalid experiment ID: ${expId}`);

	const labRoot = path.join(repoRoot, ".airig-lab", "worktrees");
	fs.mkdirSync(labRoot, { recursive: true });
	const worktreeDir = path.join(labRoot, safeId);
	const branchName = `autopilot/exp-${safeId}`;

	if (fs.existsSync(worktreeDir)) {
		removeExperimentWorktree(repoRoot, {
			expId: safeId,
			repoRoot,
			worktreeDir,
			branchName,
			baseCommit: "HEAD",
		});
	}

	const headRes = spawnSync("git", ["rev-parse", "HEAD"], { cwd: repoRoot, encoding: "utf8" });
	if (headRes.status !== 0) {
		throw new Error(`Failed to resolve git HEAD in ${repoRoot}: ${headRes.stderr}`);
	}
	let baseCommit = headRes.stdout.trim();

	// If stagingBranch is strictly ahead of HEAD (e.g. staging_branch mode or main promotion was deferred),
	// branch from stagingBranch so consecutive experiments build on promoted wins instead of repeating them.
	if (stagingBranch) {
		const stagingRef = `refs/heads/${stagingBranch}`;
		const stagingRes = spawnSync("git", ["rev-parse", "--verify", stagingRef], {
			cwd: repoRoot,
			encoding: "utf8",
		});
		const stagingSha = stagingRes.status === 0 ? stagingRes.stdout.trim() : "";
		if (stagingSha && stagingSha !== baseCommit) {
			const isAhead =
				spawnSync("git", ["merge-base", "--is-ancestor", baseCommit, stagingSha], {
					cwd: repoRoot,
					encoding: "utf8",
				}).status === 0;
			if (isAhead) {
				baseCommit = stagingSha;
			}
		}
	}

	// Delete stale branch if left behind
	spawnSync("git", ["branch", "-D", branchName], { cwd: repoRoot, encoding: "utf8" });

	const addRes = spawnSync("git", ["worktree", "add", "-b", branchName, worktreeDir, baseCommit], {
		cwd: repoRoot,
		encoding: "utf8",
		timeout: 30_000,
	});
	if (addRes.status !== 0) {
		throw new Error(`git worktree add failed: ${addRes.stderr}`);
	}

	// Overlay uncommitted workspace source files from repoRoot strictly within writableGlobs
	// (never copying immutableDenylist files like knowledge/experiments.jsonl into the worktree).
	const dirtyRes = spawnSync("git", ["diff", "--name-only", "HEAD"], {
		cwd: repoRoot,
		encoding: "utf8",
	});
	if (dirtyRes.status === 0 && dirtyRes.stdout) {
		for (const rel of dirtyRes.stdout.split("\n").map((s) => s.trim()).filter(Boolean)) {
			if (!isPathWritableInSandbox(rel, sandbox)) continue;
			const src = path.join(repoRoot, rel);
			const dst = path.join(worktreeDir, rel);
			if (fs.existsSync(src) && fs.statSync(src).isFile()) {
				fs.mkdirSync(path.dirname(dst), { recursive: true });
				fs.copyFileSync(src, dst);
			}
		}
	}

	return {
		expId: safeId,
		repoRoot,
		worktreeDir,
		branchName,
		baseCommit,
	};
}

export function removeExperimentWorktree(repoRoot: string, handle: WorktreeHandle): void {
	spawnSync("git", ["worktree", "remove", "--force", handle.worktreeDir], {
		cwd: repoRoot,
		encoding: "utf8",
		timeout: 20_000,
	});
	if (fs.existsSync(handle.worktreeDir)) {
		fs.rmSync(handle.worktreeDir, { recursive: true, force: true });
	}
	spawnSync("git", ["worktree", "prune"], { cwd: repoRoot, encoding: "utf8" });
	spawnSync("git", ["branch", "-D", handle.branchName], { cwd: repoRoot, encoding: "utf8" });
}
