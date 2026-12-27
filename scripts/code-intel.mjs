#!/usr/bin/env node
/**
 * Universal Tree-sitter AST & Static Call-Graph Code Intel CLI & Stdio MCP Server (`code-intel`).
 *
 * Parses real concrete syntax trees (`web-tree-sitter` + 33+ WASM grammars: Rust, C, C++, HIP, CUDA,
 * TypeScript, TSX, JavaScript, Python, Go, Java, C#, Kotlin, Swift, Ruby, Zig, Lua, Bash, PHP, Elixir,
 * Scala, Solidity, Dart, Objective-C, OCaml, R, ReScript, Emacs Lisp, SystemRDL, TLA+, Vue, TOML, JSON,
 * HTML, CSS) and builds mtime-cached static bidirectional call graphs with zero background daemons.
 *
 * CLI Usage:
 *   code-intel explore "<symbols or question>" [--project <dir>] [--file <substr>] [--max <N>]
 *   code-intel call-graph "<symbol_or_A->B>" [--to <symbol>] [--depth <1..5>] [--direction <both|callers|callees>] [--project <dir>]
 *   code-intel ast <relFile> [--lines <start-end>] [--depth <N>] [--project <dir>]
 *   code-intel symbols "<query>" [--project <dir>] [--file <substr>] [--max <N>]
 *   code-intel outline <relFile> [--project <dir>]
 *   code-intel refs "<pattern>" [--project <dir>] [--glob <glob>]
 *   code-intel bridge-kernel "<kernel>" [--project <dir>]
 *   code-intel mcp
 */

import * as path from "node:path";
import {
	bridgeHipKernels,
	exploreSymbolsAst,
	formatCallGraphReport,
	formatExploreReport,
	inspectFileAstTree,
	outlineFileAst,
	queryProjectCallGraph,
	resolveProjectRoot,
	rgSearch,
	searchSymbolsAst,
} from "../autopilot/src/intel/code_intel.ts";

function getFlagValue(args, flag) {
	const idx = args.indexOf(flag);
	if (idx >= 0 && idx + 1 < args.length) return args[idx + 1];
	const pref = `${flag}=`;
	const eq = args.find((a) => a.startsWith(pref));
	return eq ? eq.slice(pref.length) : undefined;
}

function stripFlags(args, valuedFlags) {
	const out = [];
	for (let i = 0; i < args.length; i++) {
		const a = args[i];
		if (valuedFlags.includes(a)) {
			i += 1;
			continue;
		}
		if (valuedFlags.some((f) => a.startsWith(`${f}=`))) {
			continue;
		}
		out.push(a);
	}
	return out;
}

function parseLineRange(linesSpec) {
	if (!linesSpec || typeof linesSpec !== "string") return {};
	const m = linesSpec.trim().match(/^(\d+)(?:\s*[-:..]+\s*(\d+))?$/);
	if (!m) return {};
	const startLine = Number(m[1]);
	const endLine = m[2] ? Number(m[2]) : startLine + 60;
	return { startLine, endLine };
}

async function runAction(params) {
	const rawAction = String(params.action || "explore").trim();
	const action = rawAction.replace(/-/g, "_");
	const projectRoot = resolveProjectRoot(params.projectPath || process.cwd());
	const target = String(params.query ?? params.target ?? "").trim();

	if (action === "explore") {
		const rep = await exploreSymbolsAst(projectRoot, target, {
			fileFilter: params.fileFilter,
			maxSymbols: params.maxSymbols,
		});
		return formatExploreReport(rep);
	}
	if (action === "call_graph") {
		const dir =
			params.direction === "callers" || params.direction === "callees" || params.direction === "both"
				? params.direction
				: "both";
		const cg = await queryProjectCallGraph(projectRoot, target, {
			toSymbol: params.toSymbol,
			depth: params.depth ? Number(params.depth) : 2,
			direction: dir,
			fileFilter: params.fileFilter,
			maxRoots: params.maxSymbols ?? 3,
		});
		return formatCallGraphReport(cg);
	}
	if (action === "ast") {
		const range = parseLineRange(params.lines);
		const startLine = params.startLine ? Number(params.startLine) : range.startLine;
		const endLine = params.endLine ? Number(params.endLine) : range.endLine;
		return await inspectFileAstTree(projectRoot, target, {
			startLine,
			endLine,
			maxDepth: params.depth ? Number(params.depth) : 6,
			maxNodes: params.maxSymbols ? Number(params.maxSymbols) : 250,
		});
	}
	if (action === "symbols") {
		const res = await searchSymbolsAst(projectRoot, target, {
			fileFilter: params.fileFilter,
			limit: params.maxSymbols ?? 40,
		});
		return JSON.stringify(
			{
				projectRoot: res.projectRoot,
				languages: res.languages,
				count: res.symbols.length,
				symbols: res.symbols,
			},
			null,
			2,
		);
	}
	if (action === "outline") {
		const out = await outlineFileAst(projectRoot, target);
		return JSON.stringify(
			{
				projectRoot,
				file: target,
				language: out.language,
				hasSyntaxError: out.hasSyntaxError,
				count: out.symbols.length,
				symbols: out.symbols,
			},
			null,
			2,
		);
	}
	if (action === "refs" || action === "rg_search") {
		return rgSearch(projectRoot, target, {
			glob: params.fileFilter,
			maxMatches: params.maxSymbols ?? 50,
		});
	}
	if (action === "bridge_kernel") {
		const bridges = bridgeHipKernels(projectRoot, target);
		return JSON.stringify({ projectRoot, query: target, count: bridges.length, bridges }, null, 2);
	}
	throw new Error(
		`Unknown code-intel action '${rawAction}' (expected explore|call_graph|ast|symbols|outline|refs|bridge_kernel)`,
	);
}

const CODE_INTEL_TOOL_SCHEMA = {
	name: "code_intel",
	description:
		"Universal Tree-sitter AST & static Call-Graph code intelligence across 33+ programming languages (Rust, C, C++, HIP, CUDA, TypeScript, TSX, JavaScript, Python, Go, Java, C#, Kotlin, Swift, Ruby, Zig, Lua, Bash, PHP, Elixir, Scala, Solidity, Dart, OCaml, Objective-C, R, ReScript, etc.) with zero background daemons. " +
		"Actions: `explore` (AST symbol definitions + upstream AST callers + downstream AST callees + cross-file refs), " +
		"`call_graph` (multi-hop upstream/downstream call tree & shortest cross-file call path `A -> B`), " +
		"`ast` (inspect raw Tree-sitter syntax tree & syntax errors of a file/line-range), " +
		"`symbols` (search AST declarations), `outline` (file AST outline + callees), `refs` (fast ripgrep), `bridge_kernel` (AI-Rig Rust<->HIP<->HSACO bridge).",
	inputSchema: {
		type: "object",
		properties: {
			action: {
				type: "string",
				enum: ["explore", "call_graph", "ast", "symbols", "outline", "refs", "bridge_kernel"],
				description: "Operation to run (default: explore).",
			},
			query: {
				type: "string",
				description:
					"Symbol names for `explore`/`symbols`, function name or `caller -> callee` for `call_graph`, relative file path for `ast`/`outline`, regex for `refs`, or HIP kernel name for `bridge_kernel`.",
			},
			projectPath: {
				type: "string",
				description: "Absolute path to the target repository or directory (defaults to current working directory).",
			},
			toSymbol: {
				type: "string",
				description: "Optional destination symbol for `call_graph` shortest call-path search.",
			},
			direction: {
				type: "string",
				enum: ["both", "callers", "callees"],
				description: "Call-graph traversal direction for `call_graph` (default: both).",
			},
			depth: {
				type: "number",
				description: "Traversal depth for `call_graph` (1..5, default 2) or max tree depth for `ast` (default 6).",
			},
			lines: {
				type: "string",
				description: "Optional line range `start-end` (e.g. `100-180`) for `ast` inspection.",
			},
			fileFilter: {
				type: "string",
				description: "Optional file path substring (`explore`/`symbols`/`call_graph`) or glob (`refs`).",
			},
			maxSymbols: {
				type: "number",
				description: "Optional cap on returned symbols (`explore` default 5, `symbols` default 40) or max AST nodes (`ast` default 250).",
			},
		},
		required: ["query"],
	},
};

function startMcpStdioServer() {
	let useContentLengthFraming = null;
	let rawBuf = Buffer.alloc(0);
	let rpcQueue = Promise.resolve();

	const writeMessage = (obj) => {
		const json = JSON.stringify(obj);
		if (useContentLengthFraming) {
			const byteLen = Buffer.byteLength(json, "utf8");
			process.stdout.write(`Content-Length: ${byteLen}\r\n\r\n${json}`);
		} else {
			process.stdout.write(`${json}\n`);
		}
	};

	const handleRpc = async (msg) => {
		if (!msg || typeof msg !== "object") return;
		const { id, method, params } = msg;
		const hasId = id !== undefined && id !== null;

		try {
			if (method === "initialize") {
				const clientVersion = params?.protocolVersion;
				const protocolVersion =
					typeof clientVersion === "string" && clientVersion.length > 0 ? clientVersion : "2024-11-05";
				if (hasId) {
					writeMessage({
						jsonrpc: "2.0",
						id,
						result: {
							protocolVersion,
							capabilities: { tools: {} },
							serverInfo: { name: "code-intel", version: "0.3.0" },
						},
					});
				}
				return;
			}
			if (method === "notifications/initialized" || method === "notifications/cancelled") {
				return;
			}
			if (method === "ping") {
				if (hasId) writeMessage({ jsonrpc: "2.0", id, result: {} });
				return;
			}
			if (method === "tools/list") {
				if (hasId) {
					writeMessage({
						jsonrpc: "2.0",
						id,
						result: { tools: [CODE_INTEL_TOOL_SCHEMA] },
					});
				}
				return;
			}
			if (method === "tools/call") {
				const toolName = params?.name;
				const toolArgs = params?.arguments ?? {};
				if (toolName !== "code_intel") {
					if (hasId) {
						writeMessage({
							jsonrpc: "2.0",
							id,
							error: { code: -32602, message: `Unknown tool: ${toolName}` },
						});
					}
					return;
				}
				try {
					const text = await runAction(toolArgs);
					if (hasId) {
						writeMessage({
							jsonrpc: "2.0",
							id,
							result: {
								content: [{ type: "text", text }],
								isError: false,
							},
						});
					}
				} catch (toolErr) {
					if (hasId) {
						writeMessage({
							jsonrpc: "2.0",
							id,
							result: {
								content: [
									{
										type: "text",
										text: `code_intel error: ${toolErr instanceof Error ? toolErr.message : String(toolErr)}`,
									},
								],
								isError: true,
							},
						});
					}
				}
				return;
			}
			if (hasId) {
				writeMessage({
					jsonrpc: "2.0",
					id,
					error: { code: -32601, message: `Method not found: ${method}` },
				});
			}
		} catch (err) {
			if (hasId) {
				writeMessage({
					jsonrpc: "2.0",
					id,
					error: { code: -32603, message: err instanceof Error ? err.message : String(err) },
				});
			}
		}
	};

	const enqueueRpc = (msg) => {
		rpcQueue = rpcQueue.then(() => handleRpc(msg)).catch(() => {});
	};

	const drainBuffer = () => {
		while (rawBuf.length > 0) {
			if (useContentLengthFraming === null) {
				const preview = rawBuf.subarray(0, Math.min(64, rawBuf.length)).toString("utf8").trimStart();
				if (!preview) {
					rawBuf = Buffer.alloc(0);
					return;
				}
				useContentLengthFraming = /^Content-Length:/i.test(preview);
			}

			if (useContentLengthFraming) {
				const sepCrlf = rawBuf.indexOf("\r\n\r\n");
				const sepLf = rawBuf.indexOf("\n\n");
				let hdrEnd = -1;
				let sepLen = 4;
				if (sepCrlf >= 0 && (sepLf < 0 || sepCrlf <= sepLf)) {
					hdrEnd = sepCrlf;
					sepLen = 4;
				} else if (sepLf >= 0) {
					hdrEnd = sepLf;
					sepLen = 2;
				}
				if (hdrEnd < 0) return;
				const hdr = rawBuf.subarray(0, hdrEnd).toString("utf8");
				const m = hdr.match(/Content-Length:\s*(\d+)/i);
				if (!m) {
					rawBuf = rawBuf.subarray(hdrEnd + sepLen);
					continue;
				}
				const bodyLen = Number(m[1]);
				const totalLen = hdrEnd + sepLen + bodyLen;
				if (rawBuf.length < totalLen) return;
				const bodyStr = rawBuf.subarray(hdrEnd + sepLen, totalLen).toString("utf8");
				rawBuf = rawBuf.subarray(totalLen);
				try {
					enqueueRpc(JSON.parse(bodyStr));
				} catch {
					// ignore malformed frame
				}
			} else {
				const nl = rawBuf.indexOf("\n");
				if (nl < 0) return;
				const line = rawBuf.subarray(0, nl).toString("utf8").trim();
				rawBuf = rawBuf.subarray(nl + 1);
				if (!line) continue;
				try {
					enqueueRpc(JSON.parse(line));
				} catch {
					// ignore malformed line
				}
			}
		}
	};

	process.stdin.on("data", (chunk) => {
		rawBuf = Buffer.concat([rawBuf, Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)]);
		drainBuffer();
	});
	process.stdin.on("end", () => {
		rpcQueue.finally(() => process.exit(0));
	});
}

const [cmd, ...rest] = process.argv.slice(2);

if (cmd === "mcp" || cmd === "serve") {
	startMcpStdioServer();
} else if (
	cmd === "explore" ||
	cmd === "call-graph" ||
	cmd === "call_graph" ||
	cmd === "ast" ||
	cmd === "symbols" ||
	cmd === "outline" ||
	cmd === "refs" ||
	cmd === "bridge-kernel" ||
	cmd === "bridge_kernel"
) {
	const valuedFlags = ["--project", "--file", "--glob", "--max", "--to", "--depth", "--direction", "--lines"];
	const projectPath = getFlagValue(rest, "--project") ?? process.cwd();
	const fileFilter = getFlagValue(rest, "--file") ?? getFlagValue(rest, "--glob");
	const maxRaw = getFlagValue(rest, "--max");
	const toSymbol = getFlagValue(rest, "--to");
	const depthRaw = getFlagValue(rest, "--depth");
	const direction = getFlagValue(rest, "--direction");
	const lines = getFlagValue(rest, "--lines");
	const positional = stripFlags(rest, valuedFlags);
	const query = positional.join(" ").trim();

	const out = await runAction({
		action: cmd,
		query,
		projectPath: path.resolve(projectPath),
		fileFilter,
		maxSymbols: maxRaw ? Number(maxRaw) : undefined,
		toSymbol,
		depth: depthRaw ? Number(depthRaw) : undefined,
		direction,
		lines,
	});
	console.log(out);
} else {
	console.error(
		"Usage: code-intel <explore|call-graph|ast|symbols|outline|refs|bridge-kernel|mcp> <query_or_file> [--project <dir>] [--to <sym>] [--depth <N>] [--direction <both|callers|callees>] [--lines <start-end>] [--file <substr>] [--glob <glob>] [--max <N>]",
	);
	process.exit(1);
}
