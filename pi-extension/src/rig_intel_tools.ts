import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { resolveAiRigOrigin } from "./telemetry.ts";
import { executeUnifiedAiRigTool, SUPERSEDED_THIRD_PARTY_WEB_TOOLS } from "./unified_tools.ts";

const EXTENSION_REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

function resolveAirigBinary(repoHint?: string): string {
	const candidates = [
		process.env.AIRIG_BIN,
		repoHint ? path.join(repoHint, "target", "release", "airig") : undefined,
		path.join(EXTENSION_REPO_ROOT, "target", "release", "airig"),
		"airig",
	].filter((x): x is string => Boolean(x && x.trim()));
	for (const cand of candidates) {
		if (cand === "airig" || fs.existsSync(cand)) return cand;
	}
	return "airig";
}

/**
 * AI-Rig-specific hardware/profiler tools pruned outside `ai-rig` workspaces.
 * Note: `code_intel` is universal (works in EVERY repository) and is never pruned!
 */
export const AIRIG_ONLY_INTEL_TOOL_NAMES = new Set([
	"inspect_trajectories",
	"search_rig_knowledge",
	"inspect_hsaco",
]);

export function findAiRigRepoRoot(startCwd: string): string | null {
	let cur = path.resolve(startCwd);
	while (true) {
		if (
			fs.existsSync(path.join(cur, "Cargo.toml")) &&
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
 * Filters out irrelevant tool schemas statically at Turn 0 to cut prompt bloat and prevent
 * wasted tool calls: strips legacy `codegraph_*` tools unconditionally and restricts
 * AI-Rig hardware profiler tools outside `ai-rig`, while keeping universal `code_intel` active everywhere.
 */
export function filterIrrelevantTools(
	selectedTools: readonly string[],
	opts: { inAiRigRepo: boolean },
): string[] {
	return selectedTools.filter((name) => {
		if (name.startsWith("codegraph_")) return false;
		if (SUPERSEDED_THIRD_PARTY_WEB_TOOLS.has(name)) return false;
		if (!opts.inAiRigRepo && AIRIG_ONLY_INTEL_TOOL_NAMES.has(name)) return false;
		return true;
	});
}

function runAiRigCliTool(repoRoot: string, args: string[]): string {
	const bin = resolveAirigBinary(repoRoot);
	const res = spawnSync(bin, args, {
		cwd: repoRoot,
		encoding: "utf8",
		timeout: 30_000,
		maxBuffer: 8 * 1024 * 1024,
	});
	if (res.status !== 0) {
		return `airig error (exit ${res.status}): ${(res.stderr || res.stdout || "").trim()}`;
	}
	return (res.stdout || "").trim();
}

function runUniversalCodeIntel(projectDir: string, args: string[]): string {
	const bin = resolveAirigBinary(findAiRigRepoRoot(projectDir) ?? undefined);
	const res = spawnSync(bin, ["code-intel", ...args, "--project", projectDir], {
		cwd: projectDir,
		encoding: "utf8",
		timeout: 30_000,
		maxBuffer: 8 * 1024 * 1024,
	});
	if (res.status !== 0) {
		return `code_intel error (exit ${res.status}): ${(res.stderr || res.stdout || "").trim()}`;
	}
	return (res.stdout || "").trim();
}

/**
 * Exposes universal zero-daemon multi-language `code_intel` across all repositories,
 * plus AI-Rig's trajectory profiler API, HSACO inspector, and silicon playbooks inside `ai-rig`.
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
		label: "Universal Tree-sitter AST & Call-Graph Code Intelligence",
		description:
			"Tree-sitter AST & static Call-Graph code intelligence across 33+ programming languages (Rust, C, C++, HIP, CUDA, TypeScript, TSX, JavaScript, Python, Go, Java, C#, Kotlin, Swift, Ruby, Zig, Lua, Bash, PHP, Elixir, Scala, Solidity, Dart, OCaml, etc.) with zero background daemons. " +
			"Use `explore` for AST symbol definitions + AST callers/callees, `call_graph` for multi-hop call trees & shortest cross-file call paths (`fnA -> fnB`), `ast` to inspect raw Tree-sitter syntax trees, `symbols` to search AST declarations, `outline` for file outlines, `refs` for fast ripgrep, or `bridge_kernel` for AI-Rig Rust<->HIP<->HSACO bridges.",
		promptSnippet:
			"Explore Tree-sitter AST definitions & call graphs (`explore`/`call_graph`), inspect syntax trees (`ast`), outline files, or trace Rust<->HIP bridges",
		parameters: Type.Object({
			action: Type.Union([
				Type.Literal("explore"),
				Type.Literal("call_graph"),
				Type.Literal("ast"),
				Type.Literal("symbols"),
				Type.Literal("outline"),
				Type.Literal("refs"),
				Type.Literal("bridge_kernel"),
			]),
			target: Type.String({
				description:
					"Symbol names (`explore`/`symbols`), function or `caller -> callee` (`call_graph`), relative file path (`ast`/`outline`), regex (`refs`), or HIP kernel substring (`bridge_kernel`)",
			}),
			to_symbol: Type.Optional(Type.String({ description: "Optional destination symbol for `call_graph` shortest call-path BFS" })),
			direction: Type.Optional(
				Type.Union([Type.Literal("both"), Type.Literal("callers"), Type.Literal("callees")], {
					description: "Traversal direction for `call_graph` (default: both)",
				}),
			),
			depth: Type.Optional(Type.Number({ description: "Depth for `call_graph` (1..5, default 2) or `ast` (default 6)" })),
			lines: Type.Optional(Type.String({ description: "Optional line range `start-end` (e.g. `50-120`) for `ast`" })),
			file_filter: Type.Optional(Type.String({ description: "Optional file substring (`explore`/`symbols`/`call_graph`) or glob (`refs`)" })),
			project_path: Type.Optional(Type.String({ description: "Optional repository/directory path (defaults to cwd)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const unified = await executeUnifiedAiRigTool("code_intel", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			if (unified.ok) {
				return { content: [{ type: "text", text: unified.output }], details: unified.metadata ?? {} };
			}
			const targetDir = params.project_path ? path.resolve(ctx.cwd, params.project_path) : ctx.cwd;
			const cmdMap: Record<string, string> = {
				bridge_kernel: "bridge-kernel",
				call_graph: "call-graph",
			};
			const cmd = cmdMap[params.action] ?? params.action;
			const args = [cmd, params.target];
			if (params.to_symbol) args.push("--to", params.to_symbol);
			if (params.direction) args.push("--direction", params.direction);
			if (params.depth) args.push("--depth", String(params.depth));
			if (params.lines) args.push("--lines", params.lines);
			if (params.file_filter) {
				args.push(cmd === "refs" ? "--glob" : "--file", params.file_filter);
			}
			const out = runUniversalCodeIntel(targetDir, args);
			return { content: [{ type: "text", text: out }], details: {} };
		},
	});
}
