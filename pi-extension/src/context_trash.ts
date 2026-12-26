import * as fs from "node:fs";
import * as path from "node:path";
import { ensurePiGitignore } from "./offload.ts";

export interface ContextTrashCandidate {
	targetId: string;
	rule: "A_superseded_read" | "B_resolved_error" | "C_research" | "D_heavy_probe" | "E_old_swarm";
	toolName: string;
	filePath?: string;
	origChars: number;
	newChars: number;
	savedChars: number;
	replacementText: string;
}

export interface ContextTrashEditDraft {
	type: "context_edit";
	targetId: string;
	replacement: {
		content: Array<{ type: "text"; text: string }>;
	};
}

export interface ContextTrashPlan {
	shouldApply: boolean;
	reason: string;
	totalReclaimableChars: number;
	candidates: ContextTrashCandidate[];
	edits: ContextTrashEditDraft[];
}

export interface ProjectedMessageLike {
	sourceEntry?: {
		id?: string;
		type?: string;
		message?: Record<string, unknown>;
	};
	messages?: Array<Record<string, unknown>>;
}

export interface ContextTrashOptions {
	trigger: "turn_end" | "agent_before_settle" | "manual";
	cwd?: string;
	contextTokens?: number;
	force?: boolean;
	freshToolTurns?: number;
	freshShortTurns?: number;
	midRunThresholdChars?: number;
	highCtxTokens?: number;
	highCtxThresholdChars?: number;
	settleThresholdChars?: number;
}

const RESEARCH_TOOLS = new Set(["web_search", "fetch_content", "source_check"]);
const HEAVY_PROBE_TOOLS = new Set(["bash", "powershell", "grep", "find", "ls", "codemode"]);
const SWARM_TOOLS = new Set(["subagent", "delegate_research", "delegate_recon", "run_isolated"]);

function extractTextFromContent(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") continue;
		const rec = block as Record<string, unknown>;
		if (rec.type === "text" && typeof rec.text === "string") {
			parts.push(rec.text);
		}
	}
	return parts.join("\n");
}

function firstSignalLine(text: string, maxLen = 110): string {
	for (const raw of text.split(/\r?\n/)) {
		const trimmed = raw.replace(/\s+/g, " ").trim();
		if (!trimmed) continue;
		if (trimmed.startsWith("[Summary ")) continue;
		return trimmed.length > maxLen ? `${trimmed.slice(0, maxLen)}...` : trimmed;
	}
	return "(empty)";
}

function lastSignalLine(text: string, maxLen = 90): string {
	const lines = text.split(/\r?\n/);
	for (let i = lines.length - 1; i >= 0; i--) {
		const trimmed = lines[i].replace(/\s+/g, " ").trim();
		if (!trimmed) continue;
		if (trimmed.startsWith("[pi-ai-rig:") || trimmed.startsWith("[Summary ")) continue;
		return trimmed.length > maxLen ? `${trimmed.slice(0, maxLen)}...` : trimmed;
	}
	return "(empty)";
}

function persistTrashedRawText(cwd: string, targetId: string, rawText: string): string | null {
	try {
		ensurePiGitignore(cwd);
		const outDir = path.join(cwd, ".pi", "scratch", "tool-outputs");
		fs.mkdirSync(outDir, { recursive: true, mode: 0o700 });
		const safeId = targetId.replace(/[^A-Za-z0-9_.-]/g, "_").slice(-32) || "entry";
		const relPath = `.pi/scratch/tool-outputs/trashed-${safeId}.txt`;
		const absPath = path.join(cwd, relPath);
		if (!fs.existsSync(absPath)) {
			fs.writeFileSync(absPath, rawText, { encoding: "utf8", mode: 0o600 });
		}
		return relPath;
	} catch {
		return null;
	}
}

function extractSavedPointer(text: string): string | null {
	const offloadMatch = text.match(/Saved(?:\s+full\s+output)?\s+to:?\s*([^\s"'\]\)]+)|([.\w/-]*\.pi\/scratch\/[^\s"'\]\)]+)/i);
	if (offloadMatch) {
		return offloadMatch[1] ?? offloadMatch[2] ?? null;
	}
	return null;
}

interface ParsedToolCallMeta {
	name: string;
	args: Record<string, unknown>;
	turnIdx: number;
}

function parseReadRange(args: Record<string, unknown>): { filePath: string; start: number; end: number } | null {
	const filePath = String(args.path ?? args.file_path ?? "").trim();
	if (!filePath) return null;
	const offset = typeof args.offset === "number" && Number.isFinite(args.offset) ? Math.max(1, args.offset) : 1;
	const limit = typeof args.limit === "number" && Number.isFinite(args.limit) && args.limit > 0 ? args.limit : Number.MAX_SAFE_INTEGER;
	const start = offset;
	const end = limit === Number.MAX_SAFE_INTEGER ? Number.MAX_SAFE_INTEGER : offset + limit - 1;
	return { filePath, start, end };
}

function rangesOverlapOrContain(later: { start: number; end: number }, earlier: { start: number; end: number }): boolean {
	if (later.start === 1 && later.end === Number.MAX_SAFE_INTEGER) return true;
	return later.start <= earlier.start && later.end >= earlier.end;
}

export interface LiveContextTrashPolicyInput {
	isSubagent: boolean;
	isLocalAiRig: boolean;
	trigger: "turn_end" | "agent_before_settle";
	contextTokens: number;
	contextWindow?: number;
	force?: boolean;
}

export interface LiveContextTrashPolicy {
	allow: boolean;
	midRunThresholdChars?: number;
	highCtxTokens?: number;
	highCtxThresholdChars?: number;
	settleThresholdChars?: number;
}

export function resolveLiveContextTrashPolicy(input: LiveContextTrashPolicyInput): LiveContextTrashPolicy {
	if (input.force) {
		return { allow: true };
	}
	// Disposable subagents release 100% of KV pages on exit; mutating mid-history breaks causal KV reuse.
	if (input.isSubagent) {
		return { allow: false };
	}
	if (input.isLocalAiRig) {
		const window = input.contextWindow && input.contextWindow > 0 ? input.contextWindow : 131_072;
		const minTokens = Math.floor(window * 0.75);
		if (input.contextTokens < minTokens) {
			return { allow: false };
		}
		return {
			allow: true,
			midRunThresholdChars: 48_000,
			highCtxTokens: minTokens,
			highCtxThresholdChars: 48_000,
			settleThresholdChars: 48_000,
		};
	}
	return { allow: true };
}

export function resolveAutoCompactThreshold(
	contextWindow?: number,
	envVal = process.env.PI_AIRIG_COMPACT_TOKENS,
): number {
	const parsed = Number.parseInt(envVal ?? "", 10);
	if (Number.isFinite(parsed) && parsed > 0) return parsed;
	return (contextWindow ?? 0) >= 200_000 ? 160_000 : 72_000;
}

export interface ProactiveCompactPolicyInput {
	hasUI: boolean;
	isSubagent: boolean;
	compactInFlight: boolean;
	contextTokens: number;
	contextWindow?: number;
	turnsSinceLastCompact: number;
	envVal?: string;
}

/**
 * Proactive `turn_end` `ctx.compact()` aborts the active turn and relies on `onComplete`
 * to enqueue a follow-up turn. In headless `--print` / non-UI runs (`!hasUI`), `pi` exits
 * immediately on `agent_settled { aborted: true }` before `onComplete` runs, so headless
 * sessions must skip proactive `ctx.compact()` and defer to `pi`'s native compaction.
 */
export function shouldTriggerProactiveCompact(input: ProactiveCompactPolicyInput): boolean {
	if (!input.hasUI || input.isSubagent || input.compactInFlight) {
		return false;
	}
	if (input.turnsSinceLastCompact < 6) {
		return false;
	}
	const threshold = resolveAutoCompactThreshold(input.contextWindow, input.envVal);
	return input.contextTokens >= threshold;
}

/**
 * Computes epoch-batched ContextEdit replacements over live projected session entries.
 * Never returns `replacement: null` for toolResults so `<tool_call>`/`<tool_response>` pairing stays valid.
 */
export function planContextTrash(
	contextEntries: ProjectedMessageLike[],
	opts: ContextTrashOptions,
): ContextTrashPlan {
	const freshToolTurns = opts.freshToolTurns ?? 6;
	const freshShortTurns = opts.freshShortTurns ?? 4;
	const midRunThreshold = opts.midRunThresholdChars ?? 24_000;
	const highCtxTokens = opts.highCtxTokens ?? 48_000;
	const highCtxThreshold = opts.highCtxThresholdChars ?? 8_000;
	const settleThreshold = opts.settleThresholdChars ?? 8_000;

	const callMetaById = new Map<string, ParsedToolCallMeta>();
	const readHistoryByFile = new Map<string, Array<{ turnIdx: number; start: number; end: number }>>();
	const mutatedTurnByFile = new Map<string, number>();
	const laterSuccessTurnByTool = new Map<string, number>();
	let maxMutationTurn = -1;
	let totalAsstTurns = 0;

	interface ToolResultItem {
		entryId: string;
		toolCallId: string;
		toolName: string;
		isError: boolean;
		rawText: string;
		turnIdx: number;
	}
	const results: ToolResultItem[] = [];

	for (const ce of contextEntries) {
		const msg = ce.messages?.[0] ?? ce.sourceEntry?.message;
		const entryId = ce.sourceEntry?.id;
		if (!msg || typeof msg !== "object") continue;
		const role = msg.role;

		if (role === "assistant") {
			const turnIdx = totalAsstTurns++;
			const content = msg.content;
			if (Array.isArray(content)) {
				for (const block of content) {
					if (!block || typeof block !== "object") continue;
					const b = block as Record<string, unknown>;
					if (b.type !== "toolCall") continue;
					const id = String(b.id ?? "");
					const name = String(b.name ?? "");
					const args = (b.arguments && typeof b.arguments === "object" ? b.arguments : {}) as Record<string, unknown>;
					if (id) callMetaById.set(id, { name, args, turnIdx });
					if (name === "edit" || name === "write") {
						maxMutationTurn = Math.max(maxMutationTurn, turnIdx);
						const modPath = String(args.path ?? args.file_path ?? args.filePath ?? "").trim();
						if (modPath) {
							mutatedTurnByFile.set(modPath, Math.max(mutatedTurnByFile.get(modPath) ?? -1, turnIdx));
						}
					}
					if (name === "read") {
						const range = parseReadRange(args);
						if (range) {
							const arr = readHistoryByFile.get(range.filePath) ?? [];
							arr.push({ turnIdx, start: range.start, end: range.end });
							readHistoryByFile.set(range.filePath, arr);
						}
					}
				}
			}
			continue;
		}

		if (role === "toolResult" && entryId) {
			const toolCallId = String(msg.toolCallId ?? "");
			const callMeta = callMetaById.get(toolCallId);
			const toolName = String(msg.toolName ?? callMeta?.name ?? "unknown");
			const isError = Boolean(msg.isError);
			const rawText = extractTextFromContent(msg.content);
			const turnIdx = callMeta?.turnIdx ?? Math.max(0, totalAsstTurns - 1);
			if (!isError) {
				laterSuccessTurnByTool.set(toolName, Math.max(laterSuccessTurnByTool.get(toolName) ?? -1, turnIdx));
			}
			results.push({ entryId, toolCallId, toolName, isError, rawText, turnIdx });
		}
	}

	const candidates: ContextTrashCandidate[] = [];
	const currentTurnBase = Math.max(0, totalAsstTurns - 1);
	const rawByTargetId = new Map<string, { rawText: string; savedPtr: string | null }>();

	for (const r of results) {
		const rawText = r.rawText;
		if (rawText.startsWith("[TRASHED:")) continue;
		const origChars = rawText.length;
		const turnsAgo = Math.max(0, currentTurnBase - r.turnIdx);
		const callMeta = callMetaById.get(r.toolCallId);
		const savedPtr = extractSavedPointer(rawText);

		let candidateRule: ContextTrashCandidate["rule"] | null = null;
		let candidateFilePath: string | undefined;
		let replacementText = "";

		// Rule A: Superseded read (newer overlapping read at turnsAgo>=1 OR post-mutation read older than freshToolTurns)
		if (r.toolName === "read" && callMeta && origChars >= 600) {
			const range = parseReadRange(callMeta.args);
			if (range) {
				const history = readHistoryByFile.get(range.filePath) ?? [];
				const supersededBy =
					turnsAgo >= 1
						? history.find((h) => h.turnIdx > r.turnIdx && rangesOverlapOrContain(h, range))
						: undefined;
				const mutatedTurn = mutatedTurnByFile.get(range.filePath) ?? -1;
				const staleAfterMutation = mutatedTurn > r.turnIdx && turnsAgo >= freshToolTurns;
				if (supersededBy || staleAfterMutation) {
					candidateRule = "A_superseded_read";
					candidateFilePath = range.filePath;
					const span = range.end === Number.MAX_SAFE_INTEGER ? "" : `:${range.start}-${range.end}`;
					const why = supersededBy
						? `superseded at turn ${supersededBy.turnIdx}`
						: `mutated at turn ${mutatedTurn}`;
					replacementText = `[TRASHED: read(${range.filePath}${span}) ${why}; orig=${origChars} chars]`;
				}
			}
		}

		// Rule B: Resolved error outputs older than freshShortTurns
		if (!candidateRule && r.isError && turnsAgo >= freshShortTurns && origChars >= 250) {
			const resolved =
				(laterSuccessTurnByTool.get(r.toolName) ?? -1) > r.turnIdx ||
				maxMutationTurn > r.turnIdx;
			if (resolved) {
				candidateRule = "B_resolved_error";
				replacementText = `[TRASHED: resolved ${r.toolName} error (turn ${r.turnIdx}); summary=${firstSignalLine(rawText, 95)}; orig=${origChars} chars]`;
			}
		}

		// Rule C: Research tool outputs older than freshShortTurns
		if (
			!candidateRule &&
			(RESEARCH_TOOLS.has(r.toolName) || r.toolName.startsWith("mcp__")) &&
			turnsAgo >= freshShortTurns &&
			origChars >= 800
		) {
			candidateRule = "C_research";
			const ptrInfo = savedPtr ? ` saved=${savedPtr}` : "";
			replacementText = `[TRASHED: ${r.toolName} result (turn ${r.turnIdx}); lead=${firstSignalLine(rawText, 95)};${ptrInfo} orig=${origChars} chars]`;
		}

		// Rule D: Heavy bash/grep/find/ls/codemode outputs older than freshToolTurns
		if (
			!candidateRule &&
			HEAVY_PROBE_TOOLS.has(r.toolName) &&
			turnsAgo >= freshToolTurns &&
			origChars >= 1_200
		) {
			candidateRule = "D_heavy_probe";
			const lineCount = rawText.split(/\r?\n/).length;
			const cmdHint =
				callMeta?.args && typeof callMeta.args.command === "string"
					? firstSignalLine(callMeta.args.command, 60)
					: r.toolName;
			const ptrInfo = savedPtr ? ` saved=${savedPtr}` : "";
			replacementText = `[TRASHED: ${r.toolName} (${cmdHint}) turn=${r.turnIdx} lines=${lineCount}; lead=${firstSignalLine(rawText, 90)}; tail=${lastSignalLine(rawText, 90)};${ptrInfo} orig=${origChars} chars]`;
		}

		// Rule E: Verbose swarm outputs older than 10 turns
		if (
			!candidateRule &&
			SWARM_TOOLS.has(r.toolName) &&
			turnsAgo >= 10 &&
			origChars >= 2_400
		) {
			candidateRule = "E_old_swarm";
			const ptrInfo = savedPtr ? ` artifact=${savedPtr}` : "";
			replacementText = `[TRASHED: ${r.toolName} output (turn ${r.turnIdx}); outcome=${firstSignalLine(rawText, 120)};${ptrInfo} orig=${origChars} chars]`;
		}

		const minSavings = candidateRule === "B_resolved_error" ? 100 : 200;
		if (candidateRule && replacementText.length + minSavings <= origChars) {
			rawByTargetId.set(r.entryId, { rawText, savedPtr });
			const newChars = replacementText.length;
			candidates.push({
				targetId: r.entryId,
				rule: candidateRule,
				toolName: r.toolName,
				...(candidateFilePath ? { filePath: candidateFilePath } : {}),
				origChars,
				newChars,
				savedChars: origChars - newChars,
				replacementText,
			});
		}
	}

	const totalReclaimableChars = candidates.reduce((acc, c) => acc + c.savedChars, 0);
	const contextTokens = opts.contextTokens ?? 0;

	let shouldApply = false;
	let reason = "below_epoch_threshold";
	if (candidates.length > 0) {
		if (opts.force || opts.trigger === "manual") {
			shouldApply = true;
			reason = "manual_force";
		} else if (opts.trigger === "agent_before_settle" && totalReclaimableChars >= settleThreshold) {
			shouldApply = true;
			reason = "settle_epoch";
		} else if (totalReclaimableChars >= midRunThreshold) {
			shouldApply = true;
			reason = "mid_run_24k_epoch";
		} else if (contextTokens >= highCtxTokens && totalReclaimableChars >= highCtxThreshold) {
			shouldApply = true;
			reason = "high_context_8k_epoch";
		}
	}

	if (shouldApply && opts.cwd) {
		for (const c of candidates) {
			if (c.rule !== "C_research" && c.rule !== "D_heavy_probe") continue;
			const rawMeta = rawByTargetId.get(c.targetId);
			if (!rawMeta || rawMeta.savedPtr || c.origChars < 1500) continue;
			const savedPath = persistTrashedRawText(opts.cwd, c.targetId, rawMeta.rawText);
			if (savedPath) {
				c.replacementText = c.replacementText.replace(/;\s*orig=/, `; saved=${savedPath}; orig=`);
				c.newChars = c.replacementText.length;
				c.savedChars = c.origChars - c.newChars;
			}
		}
	}

	const finalSaved = candidates.reduce((acc, c) => acc + c.savedChars, 0);
	const edits: ContextTrashEditDraft[] = shouldApply
		? candidates.map((c) => ({
				type: "context_edit",
				targetId: c.targetId,
				replacement: { content: [{ type: "text", text: c.replacementText }] },
			}))
		: [];

	return {
		shouldApply,
		reason,
		totalReclaimableChars: finalSaved,
		candidates,
		edits,
	};
}
