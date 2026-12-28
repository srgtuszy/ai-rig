import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { resolveAiRigOrigin } from "./telemetry.ts";

const EXTENSION_REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

export interface UnifiedToolExecutionResult {
	ok: boolean;
	tool: string;
	output: string;
	duration_ms: number;
	truncated: boolean;
	error?: string;
	metadata?: Record<string, unknown>;
}

export interface CustomToolManifest {
	name: string;
	description: string;
	enabled?: boolean;
	kind: "http" | "command";
	parameters?: Record<string, unknown>;
}

/**
 * Legacy duplicate web tools from third-party `pi-web-access` that are superseded by
 * AI-Rig's unified `web_search`, `web_fetch`, and stealth Chromium/Xvfb `web_browse`.
 */
export const SUPERSEDED_THIRD_PARTY_WEB_TOOLS = new Set([
	"fetch_content",
	"get_search_content",
	"source_check",
]);

export function resolveToolsDir(): string {
	const explicit = process.env.AIRIG_TOOLS_DIR?.trim();
	if (explicit) return explicit;
	const xdg = process.env.XDG_CONFIG_HOME?.trim();
	if (xdg) return path.join(xdg, "ai-rig", "tools.d");
	return path.join(os.homedir(), ".config", "ai-rig", "tools.d");
}

export function discoverUnifiedSkillRoots(cwd: string): string[] {
	const roots: string[] = [];
	const addIfDir = (p: string) => {
		try {
			if (p && fs.existsSync(p) && fs.statSync(p).isDirectory()) {
				const resolved = path.resolve(p);
				if (!roots.includes(resolved)) roots.push(resolved);
			}
		} catch {
			// ignore inaccessible paths
		}
	};

	const envDirs = process.env.AIRIG_SKILLS_DIR?.trim();
	if (envDirs) {
		for (const part of envDirs.split(":")) {
			if (part.trim()) addIfDir(part.trim());
		}
	}

	const home = os.homedir();
	for (const rel of [".agents/skills", ".config/opencode/skills", ".claude/skills", ".pi/agent/skills"]) {
		addIfDir(path.join(home, rel));
	}

	let cur = path.resolve(cwd);
	while (true) {
		for (const rel of [".agents/skills", ".opencode/skills", ".pi/skills"]) {
			addIfDir(path.join(cur, rel));
		}
		if (fs.existsSync(path.join(cur, ".git"))) break;
		const parent = path.dirname(cur);
		if (parent === cur) break;
		cur = parent;
	}
	return roots;
}

export function loadCustomToolManifests(toolsDir = resolveToolsDir()): CustomToolManifest[] {
	try {
		if (!fs.existsSync(toolsDir) || !fs.statSync(toolsDir).isDirectory()) return [];
		const out: CustomToolManifest[] = [];
		for (const file of fs.readdirSync(toolsDir)) {
			if (!file.endsWith(".json")) continue;
			try {
				const raw = fs.readFileSync(path.join(toolsDir, file), "utf8");
				const parsed = JSON.parse(raw) as CustomToolManifest;
				if (
					parsed &&
					typeof parsed.name === "string" &&
					parsed.name.trim() &&
					typeof parsed.description === "string" &&
					parsed.enabled !== false &&
					(parsed.kind === "http" || parsed.kind === "command")
				) {
					out.push(parsed);
				}
			} catch {
				// skip malformed manifest
			}
		}
		out.sort((a, b) => a.name.localeCompare(b.name));
		return out;
	} catch {
		return [];
	}
}

export function findAiRigServeBinary(): string | null {
	const explicit = process.env.AIRIG_SERVE_BIN?.trim();
	if (explicit && fs.existsSync(explicit)) return explicit;

	const candidates = [
		path.join(EXTENSION_REPO_ROOT, "target", "release", "airig"),
		path.join(EXTENSION_REPO_ROOT, "target", "release", "airig-serve"),
		path.join(os.homedir(), "projects", "ai-rig", "target", "release", "airig"),
		path.join(os.homedir(), "projects", "ai-rig", "target", "release", "airig-serve"),
		path.join(os.homedir(), ".cargo", "bin", "airig"),
		path.join(os.homedir(), ".cargo", "bin", "airig-serve"),
		path.join(os.homedir(), ".local", "bin", "airig"),
		path.join(os.homedir(), ".local", "bin", "airig-serve"),
	];
	for (const cand of candidates) {
		if (fs.existsSync(cand)) return cand;
	}
	return null;
}

function execOfflineAiRigServeTool(
	binPath: string,
	toolName: string,
	args: Record<string, unknown>,
	cwd: string,
	signal?: AbortSignal,
	timeoutMs = 120_000,
): Promise<UnifiedToolExecutionResult | null> {
	return new Promise((resolve) => {
		const rocm = process.env.ROCM_PATH || "/opt/rocm";
		const ldLib = process.env.LD_LIBRARY_PATH ? `${rocm}/lib:${process.env.LD_LIBRARY_PATH}` : `${rocm}/lib`;
		const child = spawn(binPath, ["--tool-exec", toolName, "--cwd", cwd], {
			cwd,
			env: {
				...process.env,
				ROCM_PATH: rocm,
				LD_LIBRARY_PATH: ldLib,
			},
			stdio: ["pipe", "pipe", "pipe"],
		});

		const stdoutChunks: Buffer[] = [];
		let settled = false;
		const finish = (val: UnifiedToolExecutionResult | null) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			if (signal) signal.removeEventListener("abort", onAbort);
			resolve(val);
		};
		const onAbort = () => {
			child.kill("SIGKILL");
			finish({
				ok: false,
				tool: toolName,
				output: `Tool '${toolName}' aborted.`,
				duration_ms: 0,
				truncated: false,
				error: "Aborted",
			});
		};
		if (signal) {
			if (signal.aborted) {
				child.kill("SIGKILL");
				return resolve({
					ok: false,
					tool: toolName,
					output: `Tool '${toolName}' aborted.`,
					duration_ms: 0,
					truncated: false,
					error: "Aborted",
				});
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
			finish({
				ok: false,
				tool: toolName,
				output: `Tool '${toolName}' timed out after ${Math.round(timeoutMs / 1000)}s`,
				duration_ms: timeoutMs,
				truncated: false,
				error: "Timeout",
			});
		}, timeoutMs);

		child.stdout.on("data", (chunk: Buffer) => stdoutChunks.push(chunk));
		child.on("error", () => finish(null));
		child.on("close", () => {
			try {
				const raw = Buffer.concat(stdoutChunks).toString("utf8").trim();
				if (!raw) return finish(null);
				const parsed = JSON.parse(raw) as UnifiedToolExecutionResult;
				finish(parsed);
			} catch {
				finish(null);
			}
		});

		try {
			child.stdin.write(JSON.stringify(args ?? {}));
			child.stdin.end();
		} catch {
			// ignore broken pipe
		}
	});
}

/**
 * Executes a tool through AI-Rig's unified Rust `ToolRegistry`:
 * 1. Fast path: `POST http://127.0.0.1:8091/v1/tools/execute` on the live `airig serve` gateway
 *    (sharing warm search caches, stealth Chromium semaphore, file mutation locks, and MCP sessions with Web UI).
 * 2. Offline fallback: `airig --tool-exec <name> --cwd <cwd>` zero-GPU CLI invocation of the exact same Rust `ToolRegistry`.
 */
export async function executeUnifiedAiRigTool(
	toolName: string,
	args: Record<string, unknown>,
	opts: {
		cwd: string;
		baseUrl?: string;
		headers?: Record<string, string>;
		signal?: AbortSignal;
		timeoutMs?: number;
	},
): Promise<UnifiedToolExecutionResult> {
	const origin = resolveAiRigOrigin(opts.baseUrl);
	const timeoutMs = opts.timeoutMs ?? 120_000;

	// 1. Live gateway HTTP execution
	try {
		const timeoutSig = AbortSignal.timeout(timeoutMs);
		const combinedSig = opts.signal ? AbortSignal.any([opts.signal, timeoutSig]) : timeoutSig;
		const reqHeaders: Record<string, string> = {
			"Content-Type": "application/json",
			...(opts.headers ?? {}),
		};
		const res = await fetch(`${origin}/v1/tools/execute`, {
			method: "POST",
			headers: reqHeaders,
			body: JSON.stringify({
				name: toolName,
				arguments: args ?? {},
				cwd: opts.cwd,
			}),
			signal: combinedSig,
		});
		if (res.ok) {
			return (await res.json()) as UnifiedToolExecutionResult;
		}
	} catch (err) {
		if (opts.signal?.aborted) {
			return {
				ok: false,
				tool: toolName,
				output: `Tool '${toolName}' aborted.`,
				duration_ms: 0,
				truncated: false,
				error: "Aborted",
			};
		}
		// Fall through to offline Rust binary `--tool-exec` when :8091 is unreachable
		const _ = err;
	}

	// 2. Offline zero-GPU CLI fallback using the exact same Rust `ToolRegistry`
	const bin = findAiRigServeBinary();
	if (bin) {
		const cliRes = await execOfflineAiRigServeTool(bin, toolName, args ?? {}, opts.cwd, opts.signal, timeoutMs);
		if (cliRes) return cliRes;
	}

	return {
		ok: false,
		tool: toolName,
		output: `Unified AI-Rig tool runtime unavailable (neither ${origin}/v1/tools/execute nor compiled airig binary could be reached).`,
		duration_ms: 0,
		truncated: false,
		error: "Unified tool runtime unreachable",
	};
}

function toPiToolReturn(toolName: string, res: UnifiedToolExecutionResult): any {
	const meta = (res.metadata ?? {}) as Record<string, unknown>;
	const structured = meta.structured_content;

	if (res.ok && meta.kind === "image" && typeof meta.data_base64 === "string" && typeof meta.mime_type === "string") {
		return {
			content: [
				{ type: "text", text: res.output },
				{ type: "image", data: meta.data_base64, mimeType: meta.mime_type },
			],
			details: meta,
			...(structured !== undefined ? { structuredContent: structured } : {}),
		};
	}

	if (!res.ok) {
		if (toolName === "bash" && structured !== undefined) {
			return {
				content: [{ type: "text", text: res.output }],
				details: meta,
				structuredContent: structured,
				isError: true,
			};
		}
		throw new Error(res.error || res.output || `Tool '${toolName}' failed`);
	}

	return {
		content: [{ type: "text", text: res.output }],
		details: meta,
		...(structured !== undefined ? { structuredContent: structured } : {}),
	};
}

export function prepareUnifiedEditArguments(input: unknown): any {
	if (!input || typeof input !== "object" || Array.isArray(input)) return input;
	const args = { ...(input as Record<string, unknown>) };
	if (typeof args.edits === "string") {
		try {
			const parsed = JSON.parse(args.edits);
			if (Array.isArray(parsed)) args.edits = parsed;
			else if (parsed && typeof parsed === "object") args.edits = [parsed];
		} catch {
			// leave for backend error message
		}
	} else if (args.edits && typeof args.edits === "object" && !Array.isArray(args.edits)) {
		args.edits = [args.edits];
	}
	if (typeof args.oldText === "string" && typeof args.newText === "string") {
		const list = Array.isArray(args.edits) ? [...args.edits] : [];
		list.push({ oldText: args.oldText, newText: args.newText });
		delete args.oldText;
		delete args.newText;
		args.edits = list;
	}
	if (typeof args.target === "string" && typeof args.replacement === "string") {
		const list = Array.isArray(args.edits) ? [...args.edits] : [];
		list.push({ oldText: args.target, newText: args.replacement });
		delete args.target;
		delete args.replacement;
		args.edits = list;
	}
	return args;
}

export function registerSecondaryAiRigMcpServers(pi: ExtensionAPI): void {
	const piAny = pi as unknown as {
		registerMcpServer?: (name: string, config: Record<string, unknown>) => void;
	};
	if (typeof piAny.registerMcpServer !== "function") return;

	const xdg = process.env.XDG_CONFIG_HOME?.trim();
	const secondaryPath = xdg
		? path.join(xdg, "ai-rig", "mcp.json")
		: path.join(os.homedir(), ".config", "ai-rig", "mcp.json");
	if (!fs.existsSync(secondaryPath)) return;

	const primaryPath = path.join(os.homedir(), ".pi", "agent", "mcp.json");
	const primaryNames = new Set<string>();
	try {
		if (fs.existsSync(primaryPath)) {
			const pDoc = JSON.parse(fs.readFileSync(primaryPath, "utf8"));
			for (const k of Object.keys(pDoc?.mcpServers ?? {})) primaryNames.add(k);
		}
	} catch {
		// ignore
	}

	try {
		const sDoc = JSON.parse(fs.readFileSync(secondaryPath, "utf8"));
		const servers = sDoc?.mcpServers;
		if (!servers || typeof servers !== "object") return;
		for (const [name, cfg] of Object.entries(servers)) {
			if (primaryNames.has(name) || !cfg || typeof cfg !== "object") continue;
			try {
				piAny.registerMcpServer(name, cfg as Record<string, unknown>);
			} catch {
				// ignore invalid/duplicate server registration
			}
		}
	} catch {
		// ignore malformed secondary mcp.json
	}
}

/**
 * Registers all unified AI-Rig tools in Pi so both Pi and the AI-Rig Web UI share the
 * exact same schemas, behavior, stealth browser, skills, custom tools, and Rust implementation.
 */
export function registerUnifiedWorkspaceAndWebTools(
	pi: ExtensionAPI,
	opts: { isSubagent: boolean },
): void {
	// 1. Sync unified Agent Skill roots (`~/.config/opencode/skills`, `~/.claude/skills`, `AIRIG_SKILLS_DIR`, etc.)
	(pi as any).on?.("resources_discover", (event: { cwd?: string }) => ({
		skillPaths: discoverUnifiedSkillRoots(event?.cwd || process.cwd()),
	}));

	// 2. Sync any secondary `~/.config/ai-rig/mcp.json` servers into Pi's MCP runtime
	if (!opts.isSubagent) {
		registerSecondaryAiRigMcpServers(pi);
	}

	// 3. Workspace & Code Editing tools (unified Rust implementation)
	pi.registerTool({
		name: "read",
		label: "read",
		description:
			"Read the contents of a file (text or image). Output for text files is 1-indexed and capped to 2000 lines or 50 KB per call; pass offset and limit to paginate large files. Use read instead of cat or sed.",
		promptSnippet: "Read file contents",
		promptGuidelines: ["Use read to examine files instead of cat or sed."],
		parameters: Type.Object({
			path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
			offset: Type.Optional(Type.Number({ description: "Line number to start reading from (1-indexed)" })),
			limit: Type.Optional(Type.Number({ description: "Maximum number of lines to read" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("read", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("read", res);
		},
	});

	pi.registerTool({
		name: "write",
		label: "write",
		description:
			"Create a new file or overwrite an existing file with complete contents. Automatically creates parent directories if needed. Use edit instead of write for targeted modifications.",
		promptSnippet: "Create or overwrite files",
		promptGuidelines: ["Use write only for new files or complete rewrites."],
		parameters: Type.Object({
			path: Type.String({ description: "Path to the file to write (relative or absolute)" }),
			content: Type.String({ description: "Content to write to the file" }),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("write", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("write", res);
		},
	});

	const editItemSchema = Type.Object({
		oldText: Type.String({
			description:
				"Exact text for one targeted replacement. Must be unique in the original file and must not overlap other edits.",
		}),
		newText: Type.String({ description: "Replacement text for this targeted edit." }),
	});
	pi.registerTool({
		name: "edit",
		label: "edit",
		description:
			"Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. Merge nearby changes into one edit instead of emitting overlapping edits.",
		promptSnippet: "Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
		promptGuidelines: [
			"Use edit for targeted changes. Batch changes to one file in a single call.",
			"Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.",
		],
		parameters: Type.Object({
			path: Type.String({ description: "Path to the file to edit (relative or absolute)" }),
			edits: Type.Array(editItemSchema, {
				description: "One or more targeted replacements matched against the original file.",
			}),
		}),
		...( { prepareArguments: prepareUnifiedEditArguments } as any ),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const normalized = prepareUnifiedEditArguments(params);
			const res = await executeUnifiedAiRigTool("edit", normalized as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("edit", res);
		},
	});

	pi.registerTool({
		name: "bash",
		label: "bash",
		description:
			"Execute a bash command in the current working directory. Captures combined stdout and stderr, kills child process groups on timeout, and offloads outputs over 20 KB to .pi/scratch/tool-outputs/. Use web_browse instead of spawning manual Xvfb/Chromium CDP scripts.",
		promptSnippet: "Execute bash commands (cargo, git, npm, uv, etc.)",
		parameters: Type.Object({
			command: Type.String({ description: "Shell command to execute" }),
			timeout: Type.Optional(Type.Number({ description: "Timeout in seconds (default 120, max 1800)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const timeoutSec = typeof params.timeout === "number" && params.timeout > 0 ? params.timeout : 120;
			const res = await executeUnifiedAiRigTool("bash", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
				timeoutMs: Math.min(1_810_000, Math.round((timeoutSec + 10) * 1000)),
			});
			return toPiToolReturn("bash", res);
		},
	});

	pi.registerTool({
		name: "grep",
		label: "grep",
		description: "Search file contents for regex or literal patterns using ripgrep (respects .gitignore).",
		promptSnippet: "Search file contents for patterns (respects .gitignore)",
		parameters: Type.Object({
			pattern: Type.String({ description: "Regex or literal search pattern" }),
			path: Type.Optional(Type.String({ description: "Directory or file to search (default cwd)" })),
			glob: Type.Optional(Type.String({ description: "Optional file glob filter, e.g. '*.rs'" })),
			ignoreCase: Type.Optional(Type.Boolean({ description: "Case-insensitive search" })),
			literal: Type.Optional(Type.Boolean({ description: "Treat pattern as literal text" })),
			context: Type.Optional(Type.Number({ description: "Context lines around each match" })),
			limit: Type.Optional(Type.Number({ description: "Max matches to return (default 100)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("grep", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("grep", res);
		},
	});

	pi.registerTool({
		name: "find",
		label: "find",
		description: "Find files by glob or substring pattern in the workspace (respects .gitignore).",
		promptSnippet: "Find files by glob pattern (respects .gitignore)",
		parameters: Type.Object({
			pattern: Type.String({ description: "Glob pattern to match files, e.g. '*.rs' or '*router*'" }),
			path: Type.Optional(Type.String({ description: "Directory to search in (default cwd)" })),
			limit: Type.Optional(Type.Number({ description: "Maximum number of results (default 1000)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("find", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("find", res);
		},
	});

	pi.registerTool({
		name: "ls",
		label: "ls",
		description: "List directory contents (sorted alphabetically, directories suffixed with '/').",
		promptSnippet: "List directory contents",
		parameters: Type.Object({
			path: Type.Optional(Type.String({ description: "Directory to list (default cwd)" })),
			limit: Type.Optional(Type.Number({ description: "Maximum entries to return (default 500)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("ls", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("ls", res);
		},
	});

	// 4. Unified Web Search, Web Fetch, Stealth Chromium/Xvfb Web Browse & Agent Skill Loader
	pi.registerTool({
		name: "web_search",
		label: "Web Search",
		description:
			"Search the web for up-to-date information, documentation, news, or facts (Exa / DuckDuckGo / SearXNG / Brave / Tavily). Supports single `query` or batch `queries` array.",
		promptSnippet: "Search the web for current documentation, articles, and facts",
		parameters: Type.Object({
			query: Type.Optional(Type.String({ description: "Search query string" })),
			queries: Type.Optional(Type.Array(Type.String(), { description: "Batch of up to 5 search queries" })),
			max_results: Type.Optional(Type.Number({ description: "Max results per query (1-12, default 6)" })),
			numResults: Type.Optional(Type.Number({ description: "Alias for max_results" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("web_search", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
				timeoutMs: 45_000,
			});
			return toPiToolReturn("web_search", res);
		},
	});

	pi.registerTool({
		name: "web_fetch",
		label: "Web Fetch",
		description:
			"Fetch one or more web pages (`url` or `urls`) and extract clean readable Markdown text. Fast for docs, articles, and static pages; set render_js=true or use web_browse for JS-heavy sites.",
		promptSnippet: "Fetch web URLs and extract clean readable Markdown",
		parameters: Type.Object({
			url: Type.Optional(Type.String({ description: "The http:// or https:// URL to fetch" })),
			urls: Type.Optional(Type.Array(Type.String(), { description: "Optional batch of up to 5 URLs" })),
			max_chars: Type.Optional(Type.Number({ description: "Max characters to return (500-64000, default 16000)" })),
			include_links: Type.Optional(Type.Boolean({ description: "Keep inline markdown hyperlinks (default true)" })),
			render_js: Type.Optional(Type.Boolean({ description: "Render via stealth Chromium/Xvfb (default false)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("web_fetch", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
				timeoutMs: 45_000,
			});
			return toPiToolReturn("web_fetch", res);
		},
	});

	pi.registerTool({
		name: "web_browse",
		label: "Stealth Web Browse (Chromium + Xvfb)",
		description:
			"Built-in anti-bot stealth browser: open a URL in AI-Rig's real non-headless desktop Chromium session under Xvfb (bypasses Cloudflare, DataDome, and Turnstile headless detection; supports SPA hydration wait, recursive Web Component Shadow-DOM text and form-controls extraction, live CDP `evaluate`, and isolated Snap-safe profiles). Always prefer web_browse over manual Xvfb/Chromium scripts in bash.",
		promptSnippet: "Bypass bot detection and render JS/Shadow-DOM SPAs via stealth Chromium under Xvfb",
		parameters: Type.Object({
			url: Type.String({ description: "The http:// or https:// URL to open in Chromium" }),
			wait_ms: Type.Optional(Type.Number({ description: "Milliseconds for JS/SPA rendering to hydrate (500-20000, default 2500)" })),
			wait_for_selector: Type.Optional(Type.String({ description: "Optional CSS selector to wait for before extracting DOM (e.g. 'input[type=password]')" })),
			evaluate: Type.Optional(Type.String({ description: "Optional JavaScript expression evaluated in the live page via CDP after hydration" })),
			max_chars: Type.Optional(Type.Number({ description: "Max characters to return (500-64000, default 20000)" })),
			include_links: Type.Optional(Type.Boolean({ description: "Keep inline markdown hyperlinks (default true)" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("web_browse", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
				timeoutMs: 50_000,
			});
			return toPiToolReturn("web_browse", res);
		},
	});

	pi.registerTool({
		name: "skill",
		label: "Load Agent Skill",
		description:
			"Load an Agent Skill's SKILL.md instructions or bundled supporting file from <available_skills>. Pass `name` for SKILL.md, and optional relative `file` for references/scripts.",
		promptSnippet: "Load SKILL.md or bundled files for an Agent Skill from <available_skills>",
		parameters: Type.Object({
			name: Type.String({ description: "Skill name from <available_skills>" }),
			file: Type.Optional(Type.String({ description: "Optional relative file path inside the skill directory (default 'SKILL.md')" })),
		}),
		async execute(_id, params, signal, _onUpdate, ctx) {
			const res = await executeUnifiedAiRigTool("skill", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			return toPiToolReturn("skill", res);
		},
	});

	// 5. Register user-defined Custom HTTP & CLI tools from `~/.config/ai-rig/tools.d/*.json`
	for (const custom of loadCustomToolManifests()) {
		pi.registerTool({
			name: custom.name,
			label: custom.name,
			description: custom.description,
			promptSnippet: custom.description.slice(0, 120),
			parameters: Type.Unsafe<Record<string, unknown>>(
				custom.parameters && typeof custom.parameters === "object"
					? custom.parameters
					: { type: "object", properties: {} },
			),
			async execute(_id, params, signal, _onUpdate, ctx) {
				const res = await executeUnifiedAiRigTool(custom.name, (params ?? {}) as Record<string, unknown>, {
					cwd: ctx.cwd,
					baseUrl: ctx.model?.baseUrl,
					headers: ctx.model?.headers,
					signal,
					timeoutMs: 65_000,
				});
				return toPiToolReturn(custom.name, res);
			},
		});
	}
}
