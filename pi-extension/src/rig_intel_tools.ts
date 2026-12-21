import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { resolveAiRigOrigin } from "./telemetry.ts";

export const AIRIG_INTEL_TOOL_NAMES = new Set([
	"inspect_trajectories",
	"search_rig_knowledge",
	"inspect_hsaco",
	"code_intel",
]);

export function findAiRigRepoRoot(startCwd: string): string | null {
	let cur = path.resolve(startCwd);
	while (true) {
		if (
			fs.existsSync(path.join(cur, "scripts", "airig-tools.mjs")) &&
			fs.existsSync(path.join(cur, "knowledge", "tier0_core.md"))
		) {
			return cur;
		}
		const parent = path.dirname(cur);
		if (parent === cur) return null;
		cur = parent;
	}
}

/**
 * Checks whether `startCwd` or an ancestor up to the git root has a local `.codegraph/codegraph.db`
 * index (ignoring global `~/.codegraph` daemon state).
 */
export function hasLocalCodeGraphIndex(startCwd: string): boolean {
	const homeDir = path.resolve(os.homedir());
	let cur = path.resolve(startCwd);
	while (true) {
		if (cur !== homeDir && fs.existsSync(path.join(cur, ".codegraph", "codegraph.db"))) {
			return true;
		}
		if (fs.existsSync(path.join(cur, ".git"))) {
			return false;
		}
		const parent = path.dirname(cur);
		if (parent === cur || cur === homeDir) return false;
		cur = parent;
	}
}

/**
 * Filters out irrelevant tool schemas statically at Turn 0 to cut prompt bloat and prevent
 * wasted tool calls (e.g. `codegraph_*` in unindexed repos or AI-Rig silicon tools outside ai-rig).
 */
export function filterIrrelevantTools(
	selectedTools: readonly string[],
	opts: { inAiRigRepo: boolean; hasCodeGraph: boolean },
): string[] {
	return selectedTools.filter((name) => {
		if (!opts.hasCodeGraph && name.startsWith("codegraph_")) return false;
		if (!opts.inAiRigRepo && AIRIG_INTEL_TOOL_NAMES.has(name)) return false;
		return true;
	});
}

function runAiRigCliTool(repoRoot: string, args: string[]): string {
	const script = path.join(repoRoot, "scripts", "airig-tools.mjs");
	const res = spawnSync(process.execPath, [script, ...args], {
		cwd: repoRoot,
		encoding: "utf8",
		timeout: 30_000,
		maxBuffer: 8 * 1024 * 1024,
	});
	if (res.status !== 0) {
		return `airig-tools error (exit ${res.status}): ${(res.stderr || res.stdout || "").trim()}`;
	}
	return (res.stdout || "").trim();
}

/**
 * Exposes AI-Rig's 3-layer Rust+HIP+HSACO code intelligence, trajectory profiler API,
 * and playbooks/experiments memory directly to interactive local DeepSeek sessions in Pi.
 */
export function registerAiRigIntelTools(pi: ExtensionAPI): void {
	pi.registerTool({
		name: "inspect_trajectories",
		label: "Inspect AI-Rig Trajectories",
		description:
			"Fetch recent 6-lane profiled AI-Rig trajectories (SOL%, critical lane, bottlenecks, quant integrity) or inspect a specific trajectory ID from :8091.",
		promptSnippet: "Inspect live AI-Rig 6-lane hardware trajectories, SOL%, and bottleneck findings",
		parameters: Type.Object({
			trajectory_id: Type.Optional(Type.String({ description: "Specific trajectory ID to inspect in detail" })),
			compare_against_id: Type.Optional(Type.String({ description: "Optional baseline trajectory ID for diff" })),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const origin = resolveAiRigOrigin(ctx.model?.baseUrl);
			try {
				if (params.trajectory_id && params.compare_against_id) {
					const r = await fetch(
						`${origin}/v1/trajectories/compare?a=${encodeURIComponent(params.compare_against_id)}&b=${encodeURIComponent(params.trajectory_id)}`,
						{ signal: AbortSignal.timeout(4_000) },
					);
					if (r.ok) {
						return { content: [{ type: "text", text: JSON.stringify(await r.json(), null, 2) }], details: {} };
					}
				}
				if (params.trajectory_id) {
					const r = await fetch(`${origin}/v1/trajectories/${encodeURIComponent(params.trajectory_id)}`, {
						signal: AbortSignal.timeout(4_000),
					});
					if (r.ok) {
						const traj = (await r.json()) as any;
						const compact = {
							summary: traj.summary,
							components: traj.components,
							bottlenecks: traj.bottlenecks,
							cores: traj.cores,
							slowest_layers: [...(traj.layers ?? [])]
								.sort((a: any, b: any) => b.gpu_ns + b.nvme_wait_ns - (a.gpu_ns + a.nvme_wait_ns))
								.slice(0, 10),
						};
						return { content: [{ type: "text", text: JSON.stringify(compact, null, 2) }], details: {} };
					}
				}
				const [trRes, wsRes] = await Promise.all([
					fetch(`${origin}/v1/trajectories`, { signal: AbortSignal.timeout(3_000) }),
					fetch(`${origin}/v1/workload/shapes`, { signal: AbortSignal.timeout(3_000) }),
				]);
				const trajectories = trRes.ok ? ((await trRes.json()) as any).trajectories ?? [] : [];
				const shapes = wsRes.ok ? await wsRes.json() : null;
				return {
					content: [
						{
							type: "text",
							text: JSON.stringify({ workload_shapes: shapes, trajectories: trajectories.slice(0, 15) }, null, 2),
						},
					],
					details: { count: trajectories.length },
				};
			} catch (err) {
				return {
					content: [
						{
							type: "text",
							text: `Failed to query AI-Rig trajectories at ${origin}: ${err instanceof Error ? err.message : String(err)}`,
						},
					],
					details: {},
				};
			}
		},
	});

	pi.registerTool({
		name: "search_rig_knowledge",
		label: "Search AI-Rig Playbooks & Past Experiments",
		description:
			"Search RDNA4 gfx1201, Zen 4 AVX-512, DeepSeek-V4.1 H-AREX/GTT/io_uring playbooks, official ISA audits, and past experiments.jsonl (including REJECTED_* warnings).",
		promptSnippet: "Search AI-Rig silicon playbooks, official ISA audits, and past experiments.jsonl",
		parameters: Type.Object({
			query: Type.String({ description: "Keywords, kernel name, bottleneck code, or subsystem" }),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const repo = findAiRigRepoRoot(ctx.cwd);
			if (!repo) {
				return {
					content: [{ type: "text", text: "Not inside an AI-Rig repository containing knowledge/tier0_core.md." }],
					details: {},
				};
			}
			const out = runAiRigCliTool(repo, ["search-knowledge", params.query]);
			return { content: [{ type: "text", text: out }], details: {} };
		},
	});

	pi.registerTool({
		name: "inspect_hsaco",
		label: "Inspect gfx1201 HSACO ELF & RDNA4 ISA",
		description:
			"GPU-free static analysis of compiled `gfx1201_ops.hsaco`: VGPR/SGPR counts, static LDS bytes (<= 16,384 B rule), scratch spills, occupancy, or RDNA4 ISA disassembly.",
		promptSnippet: "Inspect compiled gfx1201_ops.hsaco VGPRs, static LDS, scratch spills, or RDNA4 ISA",
		parameters: Type.Object({
			kernel_filter: Type.Optional(Type.String({ description: "Kernel name substring filter" })),
			disassemble_symbol: Type.Optional(Type.String({ description: "Exact kernel symbol to disassemble" })),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const repo = findAiRigRepoRoot(ctx.cwd);
			if (!repo) {
				return { content: [{ type: "text", text: "Not inside an AI-Rig repository." }], details: {} };
			}
			const args = ["inspect-hsaco"];
			if (params.kernel_filter) args.push("--filter", params.kernel_filter);
			if (params.disassemble_symbol) args.push("--disasm", params.disassemble_symbol);
			const out = runAiRigCliTool(repo, args);
			return { content: [{ type: "text", text: out }], details: {} };
		},
	});

	pi.registerTool({
		name: "code_intel",
		label: "AI-Rig Rust <-> HIP <-> HSACO Code Intelligence",
		description:
			"Outline Rust/.hip symbols (`symbols`) or trace 4-hop Rust launch sites -> ops.rs -> gfx1201_ops.hip -> HSACO ELF resources (`bridge_kernel`).",
		promptSnippet: "Trace Rust <-> HIP <-> HSACO kernel bridges or list Rust/.hip file symbols",
		parameters: Type.Object({
			action: Type.Union([Type.Literal("symbols"), Type.Literal("bridge_kernel")]),
			target: Type.String({ description: "Relative file path for `symbols` or kernel substring for `bridge_kernel`" }),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const repo = findAiRigRepoRoot(ctx.cwd);
			if (!repo) {
				return { content: [{ type: "text", text: "Not inside an AI-Rig repository." }], details: {} };
			}
			const cmd = params.action === "symbols" ? "symbols" : "bridge-kernel";
			const out = runAiRigCliTool(repo, [cmd, params.target]);
			return { content: [{ type: "text", text: out }], details: {} };
		},
	});
}
