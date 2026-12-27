import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExperimentRecord } from "./intel/knowledge.ts";
import type { AutopilotEvent } from "./loop.ts";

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
}

export function learningWorkDir(): string {
	return path.join(os.homedir(), ".local", "share", "ai-rig", "learning");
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
	const script = path.join(params.repoRoot, "scripts", "rl", "consolidate_knowledge.py");
	const workDir = params.workDir ?? learningWorkDir();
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
	params.onEvent?.({ message: "[learning] Running fast-layer knowledge & skill consolidation..." });
	const res = await runSubprocessStreamed(
		"python3",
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
		},
		lesson: `Updated ${report.skills_updated.length} private local skills from ${report.sessions_scanned} Pi sessions.`,
	};
	return { report, record };
}

export function getLearningStatus(repoRoot: string, workDir = learningWorkDir()) {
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
	return {
		repoRoot,
		consolidationLatest,
		learnedSkills: learnedSkills.sort(),
	};
}
