#!/usr/bin/env node
/**
 * Zero-Daemon Multi-Language Code Intel CLI & Stdio MCP Server (`code-intel`).
 *
 * Works in any git repository or directory across Rust, C/C++, HIP/CUDA, TypeScript/JavaScript,
 * Python, and Go without background daemons or `.codegraph` SQLite indexes.
 *
 * CLI Usage:
 *   code-intel explore "<symbols or question>" [--project <dir>] [--file <substr>] [--max <N>]
 *   code-intel symbols "<query>" [--project <dir>] [--file <substr>]
 *   code-intel outline <relFile> [--project <dir>]
 *   code-intel refs "<pattern>" [--project <dir>] [--glob <glob>]
 *   code-intel bridge-kernel "<kernel>" [--project <dir>]
 *   code-intel mcp
 */

import * as path from "node:path";
import {
	bridgeHipKernels,
	exploreSymbols,
	extractFileSymbols,
	formatExploreReport,
	resolveProjectRoot,
	rgSearch,
	searchSymbols,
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

function runAction(params) {
	const action = params.action || "explore";
	const projectRoot = resolveProjectRoot(params.projectPath || process.cwd());
	const target = String(params.query ?? params.target ?? "").trim();

	if (action === "explore") {
		const rep = exploreSymbols(projectRoot, target, {
			fileFilter: params.fileFilter,
			maxSymbols: params.maxSymbols,
		});
		return formatExploreReport(rep);
	}
	if (action === "symbols") {
		const syms = searchSymbols(projectRoot, target, {
			fileFilter: params.fileFilter,
			limit: params.maxSymbols ?? 40,
		});
		return JSON.stringify({ projectRoot, count: syms.length, symbols: syms }, null, 2);
	}
	if (action === "outline") {
		const syms = extractFileSymbols(projectRoot, target);
		return JSON.stringify({ projectRoot, file: target, count: syms.length, symbols: syms }, null, 2);
	}
	if (action === "refs" || action === "rg_search") {
		return rgSearch(projectRoot, target, {
			glob: params.fileFilter,
			maxMatches: params.maxSymbols ?? 50,
		});
	}
	if (action === "bridge_kernel" || action === "bridge-kernel") {
		const bridges = bridgeHipKernels(projectRoot, target);
		return JSON.stringify({ projectRoot, query: target, count: bridges.length, bridges }, null, 2);
	}
	throw new Error(`Unknown code-intel action '${action}' (expected explore|symbols|outline|refs|bridge_kernel)`);
}

const CODE_INTEL_TOOL_SCHEMA = {
	name: "code_intel",
	description:
		"Zero-daemon multi-language code intelligence (Rust, C/C++, HIP/CUDA, TypeScript/JavaScript, Python, Go). " +
		"Use `explore` to fetch line-numbered symbol definitions + cross-file callers/references in one call (replaces codegraph_explore), " +
		"`symbols` to search symbol declarations, `outline` to list declarations in a file, `refs` for fast ripgrep references, " +
		"or `bridge_kernel` for 4-hop Rust <-> HIP <-> HSACO kernel bridges inside AI-Rig.",
	inputSchema: {
		type: "object",
		properties: {
			action: {
				type: "string",
				enum: ["explore", "symbols", "outline", "refs", "bridge_kernel"],
				description: "Operation to run (default: explore).",
			},
			query: {
				type: "string",
				description:
					"Symbol names/question for `explore` or `symbols`, relative file path for `outline`, regex for `refs`, or HIP kernel substring for `bridge_kernel`.",
			},
			projectPath: {
				type: "string",
				description: "Absolute path to the target repository or directory (defaults to current working directory).",
			},
			fileFilter: {
				type: "string",
				description: "Optional file path substring (`explore`/`symbols`) or glob (`refs`).",
			},
			maxSymbols: {
				type: "number",
				description: "Optional cap on returned symbol definitions (`explore` default 5, `symbols` default 40).",
			},
		},
		required: ["query"],
	},
};

function startMcpStdioServer() {
	let useContentLengthFraming = null;
	let rawBuf = Buffer.alloc(0);

	const writeMessage = (obj) => {
		const json = JSON.stringify(obj);
		if (useContentLengthFraming) {
			const byteLen = Buffer.byteLength(json, "utf8");
			process.stdout.write(`Content-Length: ${byteLen}\r\n\r\n${json}`);
		} else {
			process.stdout.write(`${json}\n`);
		}
	};

	const handleRpc = (msg) => {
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
							serverInfo: { name: "code-intel", version: "0.2.0" },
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
					const text = runAction(toolArgs);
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

	const drainBuffer = () => {
		while (rawBuf.length > 0) {
			// Skip leading CR/LF noise when unframed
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
					handleRpc(JSON.parse(bodyStr));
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
					handleRpc(JSON.parse(line));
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
	process.stdin.on("end", () => process.exit(0));
}

const [cmd, ...rest] = process.argv.slice(2);

if (cmd === "mcp" || cmd === "serve") {
	startMcpStdioServer();
} else if (
	cmd === "explore" ||
	cmd === "symbols" ||
	cmd === "outline" ||
	cmd === "refs" ||
	cmd === "bridge-kernel" ||
	cmd === "bridge_kernel"
) {
	const projectPath = getFlagValue(rest, "--project") ?? process.cwd();
	const fileFilter = getFlagValue(rest, "--file") ?? getFlagValue(rest, "--glob");
	const maxRaw = getFlagValue(rest, "--max");
	const maxSymbols = maxRaw ? Number(maxRaw) : undefined;
	const positional = stripFlags(rest, ["--project", "--file", "--glob", "--max"]);
	const query = positional.join(" ").trim();
	const out = runAction({
		action: cmd === "bridge-kernel" ? "bridge_kernel" : cmd,
		query,
		projectPath: path.resolve(projectPath),
		fileFilter,
		maxSymbols,
	});
	console.log(out);
} else {
	console.error(
		"Usage: code-intel <explore|symbols|outline|refs|bridge-kernel|mcp> <query_or_file> [--project <dir>] [--file <substr>] [--glob <glob>] [--max <N>]",
	);
	process.exit(1);
}
