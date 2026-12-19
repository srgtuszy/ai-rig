import { spawn } from "node:child_process";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentToolResult, ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Message } from "@earendil-works/pi-ai";
import {
	DEFAULT_MAX_BYTES,
	DEFAULT_MAX_LINES,
	type ExtensionAPI,
	formatReadLineRange,
	getMarkdownTheme,
	type JsonAgentSessionEvent,
	type ThemeColor,
	truncateHead,
	withFileMutationQueue,
} from "@earendil-works/pi-coding-agent";
import { Container, Markdown, Spacer, Text } from "@earendil-works/pi-tui";
import { type Static, Type } from "typebox";
import { type AgentConfig, type AgentScope, discoverAgents } from "./agents.ts";
import { ensurePiGitignore } from "./offload.ts";
import { readWorkingState } from "./state_ledger.ts";
import {
	computeSubagentBudget,
	AIRIG_MAX_ACTIVE_SLOTS,
	pollAiRigTelemetry,
	releaseAiRigSession,
	type SubagentBudgetDecision,
} from "./telemetry.ts";

const MAX_PARALLEL_TASKS = 8;
const DEFAULT_PARALLEL_CONCURRENCY = AIRIG_MAX_ACTIVE_SLOTS;
const COLLAPSED_ITEM_COUNT = 8;
const PER_TASK_OUTPUT_CAP = 16 * 1024;
const TRUNCATION_NOTICE_RESERVE = 320;
const HAS_NICE = process.platform === "linux" && fs.existsSync("/usr/bin/nice");

function formatTokens(count: number): string {
	if (count < 1000) return count.toString();
	if (count < 10000) return `${(count / 1000).toFixed(1)}k`;
	if (count < 1000000) return `${Math.round(count / 1000)}k`;
	return `${(count / 1000000).toFixed(1)}M`;
}

interface UsageStats {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	cost: number;
	contextTokens: number;
	turns: number;
}

function formatUsageStats(usage: UsageStats, model?: string): string {
	const parts: string[] = [];
	if (usage.turns) parts.push(`${usage.turns} turn${usage.turns > 1 ? "s" : ""}`);
	if (usage.input) parts.push(`↑${formatTokens(usage.input)}`);
	if (usage.output) parts.push(`↓${formatTokens(usage.output)}`);
	if (usage.cacheRead) parts.push(`R${formatTokens(usage.cacheRead)}`);
	if (usage.contextTokens && usage.contextTokens > 0) parts.push(`ctx:${formatTokens(usage.contextTokens)}`);
	if (model) parts.push(model);
	return parts.join(" ");
}

function formatToolCall(
	toolName: string,
	args: Record<string, unknown>,
	themeFg: (color: ThemeColor, text: string) => string,
): string {
	const shortenPath = (p: string) => {
		const home = os.homedir();
		return p.startsWith(home) ? `~${p.slice(home.length)}` : p;
	};
	switch (toolName) {
		case "bash": {
			const command = (args.command as string) || "...";
			const preview = command.length > 64 ? `${command.slice(0, 64)}...` : command;
			return themeFg("muted", "$ ") + themeFg("toolOutput", preview);
		}
		case "read": {
			const rawPath = (args.file_path || args.path || "...") as string;
			const lineRange = formatReadLineRange(args.offset as number | undefined, args.limit as number | undefined);
			return themeFg("muted", "read ") + themeFg("accent", shortenPath(rawPath)) + (lineRange ? themeFg("warning", lineRange) : "");
		}
		case "edit":
		case "write": {
			const rawPath = (args.file_path || args.path || "...") as string;
			return themeFg("muted", `${toolName} `) + themeFg("accent", shortenPath(rawPath));
		}
		case "grep": {
			const pattern = (args.pattern || "") as string;
			const rawPath = (args.path || ".") as string;
			return themeFg("muted", "grep ") + themeFg("accent", `/${pattern}/`) + themeFg("dim", ` in ${shortenPath(rawPath)}`);
		}
		default: {
			const argsStr = JSON.stringify(args);
			const preview = argsStr.length > 50 ? `${argsStr.slice(0, 50)}...` : argsStr;
			return themeFg("accent", toolName) + themeFg("dim", ` ${preview}`);
		}
	}
}

type ChildStatus = "pending" | "running" | "completed" | "failed" | "aborted";

export interface SingleResult {
	agent: string;
	agentSource: "builtin" | "user" | "project" | "unknown";
	task: string;
	status: ChildStatus;
	exitCode: number | null;
	messages: Message[];
	stderr: string;
	usage: UsageStats;
	model?: string;
	stopReason?: string;
	errorMessage?: string;
	terminationSignal?: NodeJS.Signals;
	step?: number;
}

export interface SubagentDetails {
	mode: "single" | "parallel" | "chain";
	results: SingleResult[];
	isError: boolean;
	budgetDecision?: SubagentBudgetDecision;
}

function getFinalOutput(messages: Message[]): string {
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i];
		if (msg.role === "assistant") {
			for (const part of msg.content) {
				if (part.type === "text") return part.text;
			}
		}
	}
	return "";
}

function isFailedResult(result: SingleResult): boolean {
	return result.status === "failed" || result.status === "aborted";
}

function getFailureEvidence(result: SingleResult): string {
	const evidence: string[] = [];
	const seen = new Set<string>();
	const add = (label: string, value: string | undefined) => {
		const text = value?.trim();
		if (!text || seen.has(text)) return;
		seen.add(text);
		evidence.push(`${label}: ${text}`);
	};
	add("Error", result.errorMessage);
	add("Signal", result.terminationSignal);
	add("stderr", result.stderr);
	add("Assistant output", getFinalOutput(result.messages));
	return evidence.join("\n\n") || "(no output)";
}

function getResultOutput(result: SingleResult): string {
	return isFailedResult(result) ? getFailureEvidence(result) : getFinalOutput(result.messages) || "(no output)";
}

function capSubagentOutput(output: string, cwd: string, agentName: string): string {
	const byteLength = Buffer.byteLength(output, "utf8");
	if (byteLength <= PER_TASK_OUTPUT_CAP) return output;

	let savedNote = "";
	try {
		ensurePiGitignore(cwd);
		const dir = path.join(cwd, ".pi", "scratch", "subagents");
		fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
		const filePath = path.join(dir, `${Date.now()}-${agentName.replace(/[^\w.-]+/g, "_")}.md`);
		fs.writeFileSync(filePath, output, { encoding: "utf8", mode: 0o600 });
		savedNote = ` Full output saved to ${filePath}.`;
	} catch {
		savedNote = "";
	}

	let truncated = output.slice(0, PER_TASK_OUTPUT_CAP);
	while (Buffer.byteLength(truncated, "utf8") > PER_TASK_OUTPUT_CAP) {
		truncated = truncated.slice(0, -1);
	}
	return `${truncated}\n\n[Subagent output capped at 16 KB (${byteLength - Buffer.byteLength(truncated, "utf8")} bytes omitted) to protect parent context.${savedNote}]`;
}

function truncateModelOutput(output: string): string {
	const initial = truncateHead(output);
	if (!initial.truncated) return output;
	const body = truncateHead(output, {
		maxLines: DEFAULT_MAX_LINES - 2,
		maxBytes: DEFAULT_MAX_BYTES - TRUNCATION_NOTICE_RESERVE,
	});
	const omittedBytes = initial.totalBytes - body.outputBytes;
	const notice = `[Output truncated: ${omittedBytes} bytes omitted. Full output preserved in tool details.]`;
	return body.content ? `${body.content}\n\n${notice}` : notice;
}

type DisplayItem = { type: "text"; text: string } | { type: "toolCall"; name: string; args: Record<string, any> };

function getDisplayItems(messages: Message[]): DisplayItem[] {
	const items: DisplayItem[] = [];
	for (const msg of messages) {
		if (msg.role === "assistant") {
			for (const part of msg.content) {
				if (part.type === "text") items.push({ type: "text", text: part.text });
				else if (part.type === "toolCall") items.push({ type: "toolCall", name: part.name, args: part.arguments });
			}
		}
	}
	return items;
}

async function mapWithConcurrencyLimit<TIn, TOut>(
	items: TIn[],
	concurrency: number,
	fn: (item: TIn, index: number) => Promise<TOut>,
): Promise<TOut[]> {
	if (items.length === 0) return [];
	const limit = Math.max(1, Math.min(concurrency, items.length));
	const results: TOut[] = new Array(items.length);
	let nextIndex = 0;
	const workers = new Array(limit).fill(null).map(async () => {
		while (true) {
			const current = nextIndex++;
			if (current >= items.length) return;
			results[current] = await fn(items[current], current);
		}
	});
	await Promise.all(workers);
	return results;
}

async function writePromptToTempFile(agentName: string, prompt: string): Promise<{ dir: string; filePath: string }> {
	const tmpDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "pi-airig-subagent-"));
	const safeName = agentName.replace(/[^\w.-]+/g, "_");
	const filePath = path.join(tmpDir, `prompt-${safeName}.md`);
	await withFileMutationQueue(filePath, async () => {
		await fs.promises.writeFile(filePath, prompt, { encoding: "utf8", mode: 0o600 });
	});
	return { dir: tmpDir, filePath };
}

function getPiInvocation(args: string[], niceLevel: number): { command: string; args: string[] } {
	const currentScript = process.argv[1];
	const isBunVirtualScript =
		currentScript !== undefined &&
		(currentScript.startsWith("/$bunfs/root/") || /^[A-Za-z]:[\\/]~BUN[\\/]root[\\/]/.test(currentScript));

	let baseCmd = "pi";
	let baseArgs = args;
	if (currentScript && !isBunVirtualScript && fs.existsSync(currentScript)) {
		baseCmd = process.execPath;
		baseArgs = [currentScript, ...args];
	} else if (!/^(node|bun)(\.exe)?$/i.test(path.basename(process.execPath))) {
		baseCmd = process.execPath;
		baseArgs = args;
	}

	if (HAS_NICE && niceLevel > 0) {
		return {
			command: "/usr/bin/nice",
			args: ["-n", String(niceLevel), baseCmd, ...baseArgs],
		};
	}
	return { command: baseCmd, args: baseArgs };
}

interface DispatchDefaults {
	model?: string;
	thinkingLevel?: ThinkingLevel;
	baseUrl?: string;
}

interface ResolvedAgent {
	agent?: AgentConfig;
	available: AgentConfig[];
	cwd: string;
}

function resolveAgent(defaultCwd: string, scope: AgentScope, name: string, builtinDir: string, cwd?: string): ResolvedAgent {
	const effectiveCwd = path.resolve(defaultCwd, cwd ?? ".");
	const discovery = discoverAgents(effectiveCwd, scope, builtinDir);
	return {
		agent: discovery.agents.find((candidate) => candidate.name === name),
		available: discovery.agents,
		cwd: effectiveCwd,
	};
}

export function buildSubagentTaskPrompt(cwd: string, task: string): string {
	const state = readWorkingState(cwd);
	if (!state) return `Task: ${task}`;
	return `<parent_working_state>\n${state}\n</parent_working_state>\n\nTask: ${task}`;
}

export function defaultChildMaxBurstTurns(agentName: string): string {
	switch (agentName) {
		case "worker":
			return "28";
		case "analyst":
		case "mcp-analyst":
		case "reviewer":
			return "14";
		default:
			return "10";
	}
}

export function defaultChildCheckpointTurns(agentName: string): string {
	switch (agentName) {
		case "worker":
			return "16";
		case "analyst":
		case "mcp-analyst":
		case "reviewer":
			return "9";
		default:
			return "7";
	}
}

async function runSingleAgent(
	dispatchDefaults: DispatchDefaults,
	resolvedAgent: ResolvedAgent,
	agentName: string,
	task: string,
	step: number | undefined,
	signal: AbortSignal | undefined,
	onUpdate: ((partial: AgentToolResult<SubagentDetails>) => void) | undefined,
	makeDetails: (results: SingleResult[]) => SubagentDetails,
): Promise<SingleResult> {
	const blankUsage: UsageStats = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 };
	if (signal?.aborted) {
		return {
			agent: agentName,
			agentSource: "unknown",
			task,
			status: "aborted",
			exitCode: null,
			messages: [],
			stderr: "",
			usage: blankUsage,
			errorMessage: "Subagent was aborted before starting",
			step,
		};
	}

	const agent = resolvedAgent.agent;
	if (!agent) {
		const available = resolvedAgent.available.map((c) => `"${c.name}"`).join(", ") || "none";
		return {
			agent: agentName,
			agentSource: "unknown",
			task,
			status: "failed",
			exitCode: null,
			messages: [],
			stderr: "",
			usage: blankUsage,
			errorMessage: `Unknown agent: "${agentName}". Available agents: ${available}.`,
			step,
		};
	}

	const args: string[] = ["--mode", "json", "-p", "--no-session"];
	if (!agent.mcp) {
		args.push("--no-mcp");
	}
	const model = agent.model ?? dispatchDefaults.model;
	if (model) args.push("--model", model);

	const thinking = agent.thinking ?? (!agent.model ? dispatchDefaults.thinkingLevel : undefined);
	if (thinking) args.push("--thinking", thinking);

	if (agent.tools && agent.tools.length > 0) {
		args.push("--tools", agent.tools.join(","));
	}

	let tmpPromptDir: string | null = null;
	let tmpPromptPath: string | null = null;
	// Dedicated AI-Rig session ID so multi-turn subagent tool loops reuse KV+GDN cache,
	// then release all pages immediately in `finally` when the child process exits.
	const childSessionId = `sub-${agent.name}-${crypto.randomUUID().slice(0, 8)}`;

	const currentResult: SingleResult = {
		agent: agentName,
		agentSource: agent.source,
		task,
		status: "running",
		exitCode: null,
		messages: [],
		stderr: "",
		usage: { ...blankUsage },
		model,
		step,
	};

	const emitUpdate = () => {
		onUpdate?.({
			content: [{ type: "text", text: getFinalOutput(currentResult.messages) || "(running...)" }],
			details: makeDetails([currentResult]),
		});
	};

	try {
		if (agent.systemPrompt.trim()) {
			const tmp = await writePromptToTempFile(agent.name, agent.systemPrompt);
			tmpPromptDir = tmp.dir;
			tmpPromptPath = tmp.filePath;
			args.push("--append-system-prompt", tmpPromptPath);
		}

		args.push(buildSubagentTaskPrompt(resolvedAgent.cwd, task));
		emitUpdate();

		let wasAborted = false;
		const childEnv: NodeJS.ProcessEnv = {
			...process.env,
			PI_AIRIG_SUBAGENT: "1",
			PI_AIRIG_SESSION_ID: childSessionId,
			PI_AIRIG_MAX_BURST_TURNS:
				process.env.PI_AIRIG_CHILD_MAX_BURST_TURNS ?? defaultChildMaxBurstTurns(agent.name),
			PI_AIRIG_CHECKPOINT_TURNS:
				process.env.PI_AIRIG_CHILD_CHECKPOINT_TURNS ?? defaultChildCheckpointTurns(agent.name),
			...(agent.ephemeral ? { PI_AIRIG_EPHEMERAL: "1" } : {}),
		};

		const outcome = await new Promise<{ code: number | null; signal: NodeJS.Signals | null; spawnError?: Error }>((resolve) => {
			const invocation = getPiInvocation(args, agent.nice);
			let settled = false;
			let exited = false;
			let closed = false;
			let killTimer: ReturnType<typeof setTimeout> | undefined;
			let buffer = "";

			const processLine = (line: string) => {
				if (!line.trim()) return;
				let event: JsonAgentSessionEvent;
				try {
					event = JSON.parse(line) as JsonAgentSessionEvent;
				} catch {
					return;
				}
				if (event.type !== "message_end") return;
				const m = event.message;
				if (m.role !== "user" && m.role !== "assistant" && m.role !== "toolResult") return;
				const message = m as Message;
				currentResult.messages.push(message);
				if (message.role === "assistant") {
					currentResult.usage.turns++;
					currentResult.usage.input += message.usage.input;
					currentResult.usage.output += message.usage.output;
					currentResult.usage.cacheRead += message.usage.cacheRead;
					currentResult.usage.cacheWrite += message.usage.cacheWrite;
					currentResult.usage.cost += message.usage.cost.total;
					currentResult.usage.contextTokens = message.usage.totalTokens;
					if (!currentResult.model) currentResult.model = message.model;
					currentResult.stopReason = message.stopReason;
					currentResult.errorMessage = message.errorMessage;
				}
				emitUpdate();
			};

			let proc: ReturnType<typeof spawn>;
			const finish = (res: { code: number | null; signal: NodeJS.Signals | null; spawnError?: Error }) => {
				if (settled) return;
				settled = true;
				closed = true;
				if (killTimer) clearTimeout(killTimer);
				if (signal) signal.removeEventListener("abort", abortProcess);
				resolve(res);
			};
			const abortProcess = () => {
				if (closed || exited || proc.exitCode !== null || proc.signalCode !== null) return;
				if (!proc.kill("SIGTERM")) return;
				wasAborted = true;
				killTimer = setTimeout(() => {
					if (!closed && !exited) proc.kill("SIGKILL");
				}, 5000);
			};

			try {
				proc = spawn(invocation.command, invocation.args, {
					cwd: resolvedAgent.cwd,
					env: childEnv,
					shell: false,
					stdio: ["ignore", "pipe", "pipe"],
				});
			} catch (err) {
				finish({ code: null, signal: null, spawnError: err instanceof Error ? err : new Error(String(err)) });
				return;
			}

			proc.stdout?.on("data", (data: Buffer) => {
				buffer += data.toString();
				const lines = buffer.split("\n");
				buffer = lines.pop() || "";
				for (const l of lines) processLine(l);
			});
			proc.stderr?.on("data", (data: Buffer) => {
				currentResult.stderr += data.toString();
			});
			proc.on("exit", () => {
				exited = true;
			});
			proc.on("close", (code: number | null, terminationSignal: NodeJS.Signals | null) => {
				if (buffer.trim()) processLine(buffer);
				finish({ code, signal: terminationSignal });
			});
			proc.on("error", (err: Error) => {
				finish({ code: null, signal: null, spawnError: err });
			});

			if (signal) {
				if (signal.aborted) abortProcess();
				else signal.addEventListener("abort", abortProcess, { once: true });
			}
		});

		currentResult.exitCode = outcome.code;
		currentResult.terminationSignal = outcome.signal ?? undefined;

		if (wasAborted) {
			currentResult.status = "aborted";
			currentResult.errorMessage ||= "Subagent was aborted";
		} else if (outcome.spawnError) {
			currentResult.status = "failed";
			currentResult.errorMessage = `Failed to spawn subagent: ${outcome.spawnError.message}`;
		} else if (outcome.signal) {
			currentResult.status = "failed";
			currentResult.errorMessage ||= `Subagent terminated by signal ${outcome.signal}`;
		} else if (outcome.code !== 0) {
			currentResult.status = "failed";
			currentResult.errorMessage ||= `Subagent exited with code ${outcome.code}`;
		} else if (currentResult.stopReason === "aborted") {
			currentResult.status = "aborted";
		} else if (currentResult.stopReason === "error") {
			currentResult.status = "failed";
		} else {
			currentResult.status = "completed";
		}
		return currentResult;
	} finally {
		// Always reclaim child KV pages + GDN recurrent slot on AI-Rig immediately on exit.
		await releaseAiRigSession({
			baseUrl: dispatchDefaults.baseUrl,
			sessionId: childSessionId,
			timeoutMs: 1500,
		}).catch(() => undefined);

		if (tmpPromptPath) {
			try {
				fs.unlinkSync(tmpPromptPath);
			} catch {
				/* ignore */
			}
		}
		if (tmpPromptDir) {
			try {
				fs.rmdirSync(tmpPromptDir);
			} catch {
				/* ignore */
			}
		}
	}
}

const TaskItem = Type.Object({
	agent: Type.String({ description: "Agent role (scout, researcher, runner, analyst, mcp-analyst, reviewer, worker)" }),
	task: Type.String({ description: "Self-contained task instructions for this subagent" }),
	cwd: Type.Optional(Type.String({ description: "Working directory for this subagent" })),
});

const ChainItem = Type.Object({
	agent: Type.String({ description: "Name of the agent to invoke" }),
	task: Type.String({ description: "Task with optional {previous} placeholder for prior step output" }),
	cwd: Type.Optional(Type.String({ description: "Working directory for this step" })),
});

const AgentScopeSchema = Type.Unsafe<AgentScope>({
	type: "string",
	enum: ["user", "project", "both"],
	description: 'Agent scope ("user" includes built-in package agents + ~/.pi/agent/agents). Default: "user".',
	default: "user",
});

const SubagentParams = Type.Object({
	agent: Type.Optional(Type.String({ description: "Agent name (single mode)" })),
	task: Type.Optional(Type.String({ description: "Task description (single mode)" })),
	tasks: Type.Optional(
		Type.Array(TaskItem, {
			description: "Parallel tasks (best for 2-4 disjoint read-only scout/analyst/researcher tasks on AI-Rig's 4-slot GPU batcher)",
		}),
	),
	chain: Type.Optional(
		Type.Array(ChainItem, {
			description: "Sequential pipeline (best for worker -> reviewer so builds/edits don't collide)",
		}),
	),
	concurrency: Type.Optional(
		Type.Integer({
			minimum: 1,
			maximum: 8,
			description: "Max concurrent parallel tasks (auto-clamped to AI-Rig active slots, free KV pages, and host RAM)",
		}),
	),
	agentScope: Type.Optional(AgentScopeSchema),
	confirmProjectAgents: Type.Optional(Type.Boolean({ default: true })),
	cwd: Type.Optional(Type.String({ description: "Working directory (single mode)" })),
});

const DelegateResearchParams = Type.Object({
	query: Type.String({ description: "Research query or documentation question to investigate" }),
	focus: Type.Optional(Type.String({ description: "Optional constraints, target versions, or sub-questions" })),
});

const DelegateReconParams = Type.Object({
	tasks: Type.Array(
		Type.Object({
			focus: Type.String({ description: "Specific slice or hypothesis to inspect" }),
			paths: Type.Optional(Type.String({ description: "Optional paths or globs to check" })),
			deep: Type.Optional(Type.Boolean({ description: "Set true to use analyst instead of scout" })),
			agent: Type.Optional(Type.String({ description: "Optional role override: scout (default) or analyst" })),
		}),
		{
			minItems: 1,
			maxItems: 4,
			description: "1-4 disjoint codebase recon tasks executed in parallel across AI-Rig GPU slots",
		},
	),
});

const RunIsolatedParams = Type.Object({
	goal: Type.String({ description: "Noisy CLI, log, runtime, or external-tool task to run in isolation" }),
	hints: Type.Optional(Type.String({ description: "Optional command clues, file paths, or constraints" })),
	allow_mcp: Type.Optional(Type.Boolean({ description: "Set true to enable configured MCP servers via mcp-analyst" })),
});

type TaskItemInput = Static<typeof TaskItem>;
type ChainItemInput = Static<typeof ChainItem>;

function makeSubagentDetails(
	mode: "single" | "parallel" | "chain",
	forceError = false,
	budgetDecision?: SubagentBudgetDecision,
) {
	return (results: SingleResult[]): SubagentDetails => ({
		mode,
		results,
		isError: forceError || results.some(isFailedResult),
		budgetDecision,
	});
}

async function executeSingleSubagent(params: {
	dispatchDefaults: DispatchDefaults;
	resolved: ResolvedAgent;
	agentName: string;
	task: string;
	cwd: string;
	signal: AbortSignal | undefined;
	onUpdate: ((partial: AgentToolResult<SubagentDetails>) => void) | undefined;
}): Promise<AgentToolResult<SubagentDetails>> {
	const makeSingle = makeSubagentDetails("single");
	const res = await runSingleAgent(
		params.dispatchDefaults,
		params.resolved,
		params.agentName,
		params.task,
		undefined,
		params.signal,
		params.onUpdate,
		makeSingle,
	);
	if (isFailedResult(res)) {
		return {
			content: [{ type: "text", text: truncateModelOutput(`Agent ${res.stopReason || res.status}: ${getResultOutput(res)}`) }],
			details: makeSingle([res]),
		};
	}
	return {
		content: [
			{
				type: "text",
				text: truncateModelOutput(capSubagentOutput(getFinalOutput(res.messages) || "(no output)", params.cwd, params.agentName)),
			},
		],
		details: makeSingle([res]),
	};
}

async function executeParallelSubagents(params: {
	dispatchDefaults: DispatchDefaults;
	tasks: TaskItemInput[];
	resolvedTasks: ResolvedAgent[];
	requestedConcurrency?: number;
	cwd: string;
	baseUrl?: string;
	signal: AbortSignal | undefined;
	onUpdate: ((partial: AgentToolResult<SubagentDetails>) => void) | undefined;
	uiNotify?: (msg: string, level: "info" | "warning" | "error") => void;
}): Promise<AgentToolResult<SubagentDetails>> {
	if (params.tasks.length > MAX_PARALLEL_TASKS) {
		return {
			content: [{ type: "text", text: `Too many parallel tasks (${params.tasks.length}). Max is ${MAX_PARALLEL_TASKS}.` }],
			details: makeSubagentDetails("parallel", true)([]),
		};
	}

	const requestedConc =
		params.requestedConcurrency ??
		(Number.parseInt(process.env.PI_SUBAGENT_CONCURRENCY ?? "", 10) || DEFAULT_PARALLEL_CONCURRENCY);
	const telemetry = await pollAiRigTelemetry({ baseUrl: params.baseUrl });
	let budget = computeSubagentBudget({
		requestedConcurrency: requestedConc,
		taskCount: params.tasks.length,
		telemetry,
	});

	const distinctLocalModels = new Set<string>();
	for (const r of params.resolvedTasks) {
		const m = r.agent?.model ?? params.dispatchDefaults.model;
		if (m && (m.startsWith("ai-rig/") || !m.includes("/"))) {
			distinctLocalModels.add(m.replace(/^ai-rig\//, "").split("+")[0]);
		}
	}
	if (distinctLocalModels.size > 1 && budget.effectiveConcurrency > 1) {
		budget = {
			...budget,
			effectiveConcurrency: 1,
			throttled: true,
			reason: `Clamped parallel subagents ${budget.requestedConcurrency} -> 1 (distinct local AI-Rig models [${Array.from(distinctLocalModels).join(", ")}] serialized to avoid single-GPU VRAM hot-swap thrashing)`,
		};
	}

	if (budget.throttled && params.uiNotify && budget.reason) {
		params.uiNotify(`pi-ai-rig: ${budget.reason}`, "warning");
	}

	const allResults: SingleResult[] = params.tasks.map((t) => ({
		agent: t.agent,
		agentSource: "unknown",
		task: t.task,
		status: "pending",
		exitCode: null,
		messages: [],
		stderr: "",
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 0, contextTokens: 0, turns: 0 },
	}));

	const emitParallelUpdate = () => {
		if (!params.onUpdate) return;
		const running = allResults.filter((r) => r.status === "running").length;
		const pending = allResults.filter((r) => r.status === "pending").length;
		const done = allResults.length - running - pending;
		params.onUpdate({
			content: [
				{
					type: "text",
					text: `Parallel (slots=${budget.effectiveConcurrency}): ${done}/${allResults.length} done, ${running} running, ${pending} pending...`,
				},
			],
			details: makeSubagentDetails("parallel", false, budget)([...allResults]),
		});
	};

	const results = await mapWithConcurrencyLimit(
		params.tasks,
		budget.effectiveConcurrency,
		async (t: TaskItemInput, idx: number) => {
			const res = await runSingleAgent(
				params.dispatchDefaults,
				params.resolvedTasks[idx],
				t.agent,
				t.task,
				undefined,
				params.signal,
				(partial: AgentToolResult<SubagentDetails>) => {
					if (partial.details?.results[0]) {
						allResults[idx] = partial.details.results[0];
						emitParallelUpdate();
					}
				},
				makeSubagentDetails("parallel", false, budget),
			);
			allResults[idx] = res;
			emitParallelUpdate();
			return res;
		},
	);

	const successCount = results.filter((r) => !isFailedResult(r)).length;
	const budgetHeader = budget.throttled && budget.reason ? `> AI-Rig backpressure: ${budget.reason}\n\n` : "";
	const summaries = results.map((r) => {
		const out = capSubagentOutput(getResultOutput(r), params.cwd, r.agent);
		return `### [${r.agent}] ${r.status}\n\n${out}`;
	});

	return {
		content: [
			{
				type: "text",
				text: `${budgetHeader}Parallel: ${successCount}/${results.length} succeeded (slots=${budget.effectiveConcurrency})\n\n${summaries.join("\n\n---\n\n")}`,
			},
		],
		details: makeSubagentDetails("parallel", false, budget)(results),
	};
}

function renderSubagentResult(
	result: AgentToolResult<SubagentDetails>,
	{ expanded }: { expanded: boolean },
	theme: { fg: (color: ThemeColor, text: string) => string; bold: (text: string) => string },
) {
	const details = result.details;
	if (!details || details.results.length === 0) {
		const first = result.content[0];
		return new Text(first?.type === "text" ? first.text : "(no output)", 0, 0);
	}
	const mdTheme = getMarkdownTheme();
	const iconOf = (r: SingleResult) =>
		r.status === "pending" || r.status === "running"
			? theme.fg("warning", "⏳")
			: isFailedResult(r)
				? theme.fg("error", "✗")
				: theme.fg("success", "✓");

	const renderItems = (items: DisplayItem[], limit?: number) => {
		const slice = limit ? items.slice(-limit) : items;
		return slice
			.map((it) =>
				it.type === "text"
					? theme.fg("toolOutput", expanded ? it.text : it.text.split("\n").slice(0, 3).join("\n"))
					: `${theme.fg("muted", "→ ")}${formatToolCall(it.name, it.args, theme.fg.bind(theme))}`,
			)
			.join("\n");
	};

	if (details.mode === "single" && details.results.length === 1) {
		const r = details.results[0];
		const items = getDisplayItems(r.messages);
		const usageStr = formatUsageStats(r.usage, r.model);
		if (expanded) {
			const c = new Container();
			c.addChild(new Text(`${iconOf(r)} ${theme.fg("toolTitle", theme.bold(r.agent))} (${r.agentSource})`, 0, 0));
			const finalOut = getFinalOutput(r.messages);
			if (finalOut) {
				c.addChild(new Spacer(1));
				c.addChild(new Markdown(finalOut.trim(), 0, 0, mdTheme));
			}
			if (usageStr) c.addChild(new Text(theme.fg("dim", usageStr), 0, 0));
			return c;
		}
		let text = `${iconOf(r)} ${theme.fg("toolTitle", theme.bold(r.agent))} (${r.agentSource})`;
		if (items.length > 0) text += `\n${renderItems(items, COLLAPSED_ITEM_COUNT)}`;
		if (usageStr) text += `\n${theme.fg("dim", usageStr)}`;
		return new Text(text, 0, 0);
	}

	const budgetBadge = details.budgetDecision
		? theme.fg("muted", ` [slots=${details.budgetDecision.effectiveConcurrency}, freeKV=${details.budgetDecision.kvPagesFree}p]`)
		: "";
	const doneCount = details.results.filter((r) => r.status === "completed").length;
	let text = `${theme.fg("toolTitle", theme.bold(`${details.mode} `))}${theme.fg("accent", `${doneCount}/${details.results.length} completed`)}${budgetBadge}`;
	for (const r of details.results) {
		const items = getDisplayItems(r.messages);
		text += `\n\n${theme.fg("muted", "─── ")}${theme.fg("accent", r.agent)} ${iconOf(r)}`;
		if (items.length > 0) text += `\n${renderItems(items, 4)}`;
		const u = formatUsageStats(r.usage);
		if (u) text += `\n${theme.fg("dim", u)}`;
	}
	if (!expanded) text += `\n${theme.fg("muted", "(Ctrl+O to expand)")}`;
	return new Text(text, 0, 0);
}

export function registerAiRigSubagentTool(pi: ExtensionAPI, builtinAgentsDir: string): void {
	pi.registerTool<typeof DelegateResearchParams, SubagentDetails>({
		name: "delegate_research",
		label: "Delegate Research",
		description:
			"Run isolated web/documentation lookup in a disposable researcher subagent and return a <3 KB cited brief without polluting main context.",
		parameters: DelegateResearchParams,
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const dispatchDefaults: DispatchDefaults = {
				model: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				thinkingLevel: ctx.thinkingLevel,
				baseUrl: ctx.model?.baseUrl,
			};
			const resolved = resolveAgent(ctx.cwd, "user", "researcher", builtinAgentsDir);
			const task = params.focus ? `${params.query}\nFocus: ${params.focus}` : params.query;
			return executeSingleSubagent({
				dispatchDefaults,
				resolved,
				agentName: "researcher",
				task,
				cwd: ctx.cwd,
				signal,
				onUpdate,
			});
		},
		renderResult: renderSubagentResult,
	});

	pi.registerTool<typeof DelegateReconParams, SubagentDetails>({
		name: "delegate_recon",
		label: "Delegate Recon",
		description:
			"Fan out 1-4 independent read-only codebase inspection tasks in parallel across AI-Rig's GPU slots and return compact summaries.",
		parameters: DelegateReconParams,
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const dispatchDefaults: DispatchDefaults = {
				model: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				thinkingLevel: ctx.thinkingLevel,
				baseUrl: ctx.model?.baseUrl,
			};
			const tasks: TaskItemInput[] = params.tasks.map((t) => ({
				agent: t.deep || t.agent === "analyst" ? "analyst" : "scout",
				task: `Investigate: ${t.focus}${t.paths ? `\nTarget paths: ${t.paths}` : ""}`,
			}));
			const resolvedTasks = tasks.map((t) => resolveAgent(ctx.cwd, "user", t.agent, builtinAgentsDir));
			return executeParallelSubagents({
				dispatchDefaults,
				tasks,
				resolvedTasks,
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				signal,
				onUpdate,
				uiNotify: ctx.hasUI ? ctx.ui.notify.bind(ctx.ui) : undefined,
			});
		},
		renderResult: renderSubagentResult,
	});

	pi.registerTool<typeof RunIsolatedParams, SubagentDetails>({
		name: "run_isolated",
		label: "Run Isolated",
		description:
			"Execute noisy CLI, test, log, or external MCP diagnostics inside an isolated runner/mcp-analyst subagent so raw logs stay out of main context.",
		parameters: RunIsolatedParams,
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const dispatchDefaults: DispatchDefaults = {
				model: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				thinkingLevel: ctx.thinkingLevel,
				baseUrl: ctx.model?.baseUrl,
			};
			const agentName = params.allow_mcp ? "mcp-analyst" : "runner";
			const resolved = resolveAgent(ctx.cwd, "user", agentName, builtinAgentsDir);
			const task = params.hints ? `${params.goal}\nHints: ${params.hints}` : params.goal;
			return executeSingleSubagent({
				dispatchDefaults,
				resolved,
				agentName,
				task,
				cwd: ctx.cwd,
				signal,
				onUpdate,
			});
		},
		renderResult: renderSubagentResult,
	});

	pi.registerTool<typeof SubagentParams, SubagentDetails>({
		name: "subagent",
		label: "Subagent",
		description: [
			"Delegate tasks to isolated Pi subagents on AI-Rig's 4-slot GPU batcher.",
			"Modes: single ({agent, task}), parallel ({tasks}), or chain ({chain} with {previous}, e.g. worker -> reviewer).",
			"Roles: scout (low think, fast recon), researcher (low think, web/docs), runner (low think, CLI/logs), analyst (medium think, deep slice), mcp-analyst (medium think, MCP), reviewer (medium think, diff audit), worker (high think, edits).",
			'Examples: {"agent":"scout","task":"Find where session cleanup runs"} | {"chain":[{"agent":"worker","task":"Fix bug"},{"agent":"reviewer","task":"Audit: {previous}"}]}',
		].join(" "),
		parameters: SubagentParams,

		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const agentScope: AgentScope = params.agentScope ?? "user";
			const dispatchDefaults: DispatchDefaults = {
				model: ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined,
				thinkingLevel: ctx.thinkingLevel,
				baseUrl: ctx.model?.baseUrl,
			};
			const discovery = discoverAgents(ctx.cwd, agentScope, builtinAgentsDir);
			const agents = discovery.agents;

			const hasChain = (params.chain?.length ?? 0) > 0;
			const hasTasks = (params.tasks?.length ?? 0) > 0;
			const hasSingle = Boolean(params.agent && params.task);
			const modeCount = Number(hasChain) + Number(hasTasks) + Number(hasSingle);

			if (modeCount !== 1) {
				const available = agents.map((a) => `${a.name} (${a.source})`).join(", ") || "none";
				return {
					content: [{ type: "text", text: `Provide exactly one of single, tasks, or chain.\nAvailable agents: ${available}` }],
					details: makeSubagentDetails("single", true)([]),
				};
			}

			const resolvedChain = (params.chain ?? []).map((s: ChainItemInput) =>
				resolveAgent(ctx.cwd, agentScope, s.agent, builtinAgentsDir, s.cwd),
			);
			const resolvedTasks = (params.tasks ?? []).map((t: TaskItemInput) =>
				resolveAgent(ctx.cwd, agentScope, t.agent, builtinAgentsDir, t.cwd),
			);
			const resolvedSingle = params.agent ? resolveAgent(ctx.cwd, agentScope, params.agent, builtinAgentsDir, params.cwd) : undefined;

			if ((agentScope === "project" || agentScope === "both") && (params.confirmProjectAgents ?? true) && ctx.hasUI) {
				const selected = hasChain ? resolvedChain : hasTasks ? resolvedTasks : resolvedSingle ? [resolvedSingle] : [];
				const untrusted: AgentConfig[] = [];
				const trustedDir =
					ctx.isProjectTrusted() && discovery.projectAgentsDir ? fs.realpathSync(discovery.projectAgentsDir) : undefined;
				for (const r of selected) {
					if (r.agent?.source === "project") {
						if (!trustedDir || fs.realpathSync(path.dirname(r.agent.filePath)) !== trustedDir) {
							untrusted.push(r.agent);
						}
					}
				}
				if (untrusted.length > 0) {
					const list = untrusted.map((a) => `- ${a.name}: ${a.filePath}`).join("\n");
					const ok = await ctx.ui.confirm("Run project-local agents?", `Sources:\n${list}`);
					if (!ok) {
						return {
							content: [{ type: "text", text: "Canceled: project-local agents not approved." }],
							details: makeSubagentDetails(hasChain ? "chain" : hasTasks ? "parallel" : "single")([]),
						};
					}
				}
			}

			if (params.chain && params.chain.length > 0) {
				const results: SingleResult[] = [];
				let previousOutput = "";
				const makeChain = makeSubagentDetails("chain");
				for (let i = 0; i < params.chain.length; i++) {
					const step = params.chain[i];
					const taskWithContext = step.task.replace(/\{previous\}/g, previousOutput);
					const chainUpdate = onUpdate
						? (partial: AgentToolResult<SubagentDetails>) => {
								const cur = partial.details?.results[0];
								if (cur) onUpdate({ content: partial.content, details: makeChain([...results, cur]) });
							}
						: undefined;

					const res = await runSingleAgent(
						dispatchDefaults,
						resolvedChain[i],
						step.agent,
						taskWithContext,
						i + 1,
						signal,
						chainUpdate,
						makeChain,
					);
					results.push(res);
					if (isFailedResult(res)) {
						return {
							content: [
								{
									type: "text",
									text: truncateModelOutput(`Chain stopped at step ${i + 1} (${step.agent}): ${getResultOutput(res)}`),
								},
							],
							details: makeChain(results),
						};
					}
					previousOutput = capSubagentOutput(getFinalOutput(res.messages), ctx.cwd, step.agent);
				}
				return {
					content: [{ type: "text", text: truncateModelOutput(previousOutput || "(no output)") }],
					details: makeChain(results),
				};
			}

			if (params.tasks && params.tasks.length > 0) {
				return executeParallelSubagents({
					dispatchDefaults,
					tasks: params.tasks,
					resolvedTasks,
					requestedConcurrency: params.concurrency,
					cwd: ctx.cwd,
					baseUrl: ctx.model?.baseUrl,
					signal,
					onUpdate,
					uiNotify: ctx.hasUI ? ctx.ui.notify.bind(ctx.ui) : undefined,
				});
			}

			if (params.agent && params.task && resolvedSingle) {
				return executeSingleSubagent({
					dispatchDefaults,
					resolved: resolvedSingle,
					agentName: params.agent,
					task: params.task,
					cwd: ctx.cwd,
					signal,
					onUpdate,
				});
			}

			return {
				content: [{ type: "text", text: `Invalid subagent parameters.` }],
				details: makeSubagentDetails("single", true)([]),
			};
		},

		renderCall(args, theme) {
			const scope: AgentScope = args.agentScope ?? "user";
			if (args.chain && args.chain.length > 0) {
				let text =
					theme.fg("toolTitle", theme.bold("subagent ")) +
					theme.fg("accent", `chain (${args.chain.length} steps)`) +
					theme.fg("muted", ` [${scope}]`);
				for (let i = 0; i < Math.min(args.chain.length, 3); i++) {
					const step = args.chain[i];
					const clean = step.task.replace(/\{previous\}/g, "").trim();
					text += `\n  ${theme.fg("muted", `${i + 1}.`)} ${theme.fg("accent", step.agent)} ${theme.fg("dim", clean.slice(0, 48))}`;
				}
				return new Text(text, 0, 0);
			}
			if (args.tasks && args.tasks.length > 0) {
				let text =
					theme.fg("toolTitle", theme.bold("subagent ")) +
					theme.fg("accent", `parallel (${args.tasks.length} tasks)`) +
					theme.fg("muted", ` [${scope}]`);
				for (const t of args.tasks.slice(0, 4)) {
					text += `\n  ${theme.fg("accent", t.agent)} ${theme.fg("dim", t.task.slice(0, 48))}`;
				}
				return new Text(text, 0, 0);
			}
			return new Text(
				`${theme.fg("toolTitle", theme.bold("subagent "))}${theme.fg("accent", args.agent || "...")}\n  ${theme.fg("dim", (args.task || "...").slice(0, 64))}`,
				0,
				0,
			);
		},

		renderResult: renderSubagentResult,
	});
}
