import * as fs from "node:fs";
import * as path from "node:path";
import type { Message } from "@earendil-works/pi-ai";
import { normalizeBashShapeCommand, normalizeToolOutputForHash } from "./loop_guard.ts";
import { ensurePiGitignore } from "./offload.ts";

export interface AiRigCompactionDetails {
	readFiles: string[];
	modifiedFiles: string[];
	recentCommands: string[];
	technicalAnchors: string[];
	airigOneShot: boolean;
	continuityPath?: string;
}

export interface FileOpsLike {
	read?: Iterable<string> | string[];
	written?: Iterable<string> | string[];
	edited?: Iterable<string> | string[];
}

const TECHNICAL_ANCHOR_RE =
	/(?:\b0x[0-9a-fA-F]{6,16}\b|\b(?:127\.0\.0\.1|localhost):\d{2,5}\b|(?:^|(?<=[\s"'=`([,]))(\/[\w./-]+\.(?:gguf|db|jsonl|log|sock|toml|yaml|json)|[\w./-]+\.(?:gguf|db|jsonl|log|sock|toml|yaml|json))\b)/g;

const MAX_ANCHORS = 20;
const MAX_TOOL_RESULT_HEAD_CHARS = 1536;
const MAX_TOOL_RESULT_TAIL_CHARS = 512;
const MAX_TOTAL_ANCHOR_SCAN_CHARS = 65_536;

function boundAnchorSnippet(raw: string, headCap: number, tailCap: number): string {
	const maxLen = headCap + tailCap;
	if (raw.length <= maxLen) return raw;
	return tailCap > 0 ? `${raw.slice(0, headCap)}\n${raw.slice(-tailCap)}` : raw.slice(0, headCap);
}

function toSet(items?: Iterable<string> | string[]): Set<string> {
	const out = new Set<string>();
	if (!items) return out;
	for (const item of items) {
		if (typeof item === "string" && item.trim()) out.add(item.trim());
	}
	return out;
}

function assistantTurnSignature(msg: Message): { sig: string; hasTools: boolean } | null {
	if (msg.role !== "assistant" || !Array.isArray(msg.content)) return null;
	const toolParts: string[] = [];
	const textParts: string[] = [];
	for (const block of msg.content) {
		if (block.type === "toolCall") {
			const args = (block.arguments ?? {}) as Record<string, unknown>;
			if ((block.name === "bash" || block.name === "powershell") && typeof args.command === "string") {
				toolParts.push(`call:${block.name}:${normalizeBashShapeCommand(args.command)}`);
			} else {
				toolParts.push(`call:${block.name}:${JSON.stringify(args)}`);
			}
		} else if (block.type === "text" && typeof block.text === "string" && block.text.trim()) {
			textParts.push(`txt:${block.text.replace(/\s+/g, " ").trim()}`);
		}
	}
	if (toolParts.length > 0) {
		return { sig: toolParts.join("|"), hasTools: true };
	}
	return textParts.length > 0 ? { sig: textParts.join("|"), hasTools: false } : null;
}

function normalizedToolResultsDigest(results: Message[]): {
	digest: string;
	allErrors: boolean;
	allLoopGuardBlocked: boolean;
} {
	if (results.length === 0) return { digest: "", allErrors: false, allLoopGuardBlocked: false };
	let allErrors = true;
	let allLoopGuardBlocked = true;
	const parts: string[] = [];
	for (const res of results) {
		if (res.role !== "toolResult") continue;
		if (!res.isError) allErrors = false;
		const text = Array.isArray(res.content)
			? res.content
					.filter((c): c is { type: "text"; text: string } => c.type === "text")
					.map((c) => c.text)
					.join("\n")
			: "";
		if (!text.includes("[AI-RIG LOOP GUARD") && !text.includes("[AI-RIG CIRCUIT BREAKER]")) {
			allLoopGuardBlocked = false;
		}
		parts.push(`${res.toolName}:${Boolean(res.isError)}:${normalizeToolOutputForHash(text).slice(0, 512)}`);
	}
	return { digest: parts.join("|"), allErrors, allLoopGuardBlocked };
}

/**
 * Strips historical `<thinking>` blocks before serialization so compaction never feeds stale scratchpads
 * back into the summarizer prompt.
 */
export function stripThinkingFromMessages(messages: Message[]): Message[] {
	return messages.map((msg) => {
		if (msg.role !== "assistant" || !Array.isArray(msg.content)) {
			return msg;
		}
		const filtered = msg.content.filter((block) => block.type !== "thinking");
		if (filtered.length === msg.content.length) return msg;
		return { ...msg, content: filtered };
	});
}

/** Bounds serialized conversation text prior to compaction summarization. */
export function boundConversationForCompaction(text: string, maxChars = 120_000): string {
	if (text.length <= maxChars) return text;
	const marker = "\n\n[... middle transcript omitted for compaction budget ...]\n\n";
	const headCap = Math.min(24_000, Math.floor(maxChars * 0.2));
	const tailCap = Math.max(1000, maxChars - headCap - marker.length);
	return `${text.slice(0, headCap)}${marker}${text.slice(-tailCap)}`;
}

/**
 * Collapses consecutive duplicate or same-shape assistant + toolResult loop turns before compaction
 * so loop bursts never poison compaction summaries or `.pi/continuity.md`.
 */
export function deduplicateLoopMessages(messages: Message[]): { messages: Message[]; droppedTurns: number } {
	const out: Message[] = [];
	let prevSig: string | null = null;
	let prevResDigest = "";
	let prevWasLoopGuard = false;
	let droppedTurns = 0;
	let i = 0;
	while (i < messages.length) {
		const msg = messages[i];
		const parsed = assistantTurnSignature(msg);
		if (parsed !== null) {
			let j = i + 1;
			while (j < messages.length && messages[j].role === "toolResult") {
				j++;
			}
			const resMeta = normalizedToolResultsDigest(messages.slice(i + 1, j));
			const sameTurnShape = parsed.sig === prevSig;
			const redundantResult =
				resMeta.digest === prevResDigest || (parsed.hasTools && resMeta.allErrors);
			const consecutiveLoopGuardBlock = parsed.hasTools && resMeta.allLoopGuardBlocked && prevWasLoopGuard;
			if ((sameTurnShape && redundantResult) || consecutiveLoopGuardBlock) {
				droppedTurns++;
				i = j;
				continue;
			}
			prevSig = parsed.sig;
			prevResDigest = resMeta.digest;
			prevWasLoopGuard = resMeta.allLoopGuardBlocked;
			for (let k = i; k < j; k++) {
				out.push(messages[k]);
			}
			i = j;
			continue;
		}
		if (msg.role === "user") {
			prevSig = null;
			prevResDigest = "";
			prevWasLoopGuard = false;
		}
		out.push(msg);
		i++;
	}
	return { messages: out, droppedTurns };
}

export function extractDeterministicLedger(params: {
	llmMessages: Message[];
	fileOps?: FileOpsLike;
	previousDetails?: unknown;
}): Omit<AiRigCompactionDetails, "airigOneShot" | "continuityPath"> {
	const prev = (params.previousDetails ?? {}) as Partial<AiRigCompactionDetails>;
	const readSet = toSet(prev.readFiles);
	const modSet = toSet(prev.modifiedFiles);

	for (const f of toSet(params.fileOps?.read)) readSet.add(f);
	for (const f of toSet(params.fileOps?.written)) modSet.add(f);
	for (const f of toSet(params.fileOps?.edited)) modSet.add(f);

	const commands: string[] = [];
	const anchors = new Set<string>(Array.isArray(prev.technicalAnchors) ? prev.technicalAnchors : []);
	let scannedChars = 0;

	const collectAnchors = (raw: string, headCap = 4096, tailCap = 1024) => {
		if (!raw || anchors.size >= MAX_ANCHORS || scannedChars >= MAX_TOTAL_ANCHOR_SCAN_CHARS) return;
		const bounded = boundAnchorSnippet(raw, headCap, tailCap);
		const remaining = MAX_TOTAL_ANCHOR_SCAN_CHARS - scannedChars;
		const snippet = bounded.length > remaining ? bounded.slice(0, remaining) : bounded;
		scannedChars += snippet.length;
		const matches = snippet.match(TECHNICAL_ANCHOR_RE);
		if (!matches) return;
		for (const m of matches) {
			anchors.add(m);
			if (anchors.size >= MAX_ANCHORS) break;
		}
	};

	for (const msg of params.llmMessages) {
		if (msg.role === "assistant" && Array.isArray(msg.content)) {
			for (const block of msg.content) {
				if (block.type === "toolCall") {
					const args = (block.arguments ?? {}) as Record<string, unknown>;
					const filePath = (args.path ?? args.file_path) as string | undefined;
					if (typeof filePath === "string" && filePath.trim()) {
						const trimmedPath = filePath.trim();
						if (block.name === "read") readSet.add(trimmedPath);
						else if (block.name === "edit" || block.name === "write") modSet.add(trimmedPath);
						collectAnchors(trimmedPath, 512, 0);
					}
					if (block.name === "bash" && typeof args.command === "string") {
						const oneLine = args.command.replace(/\s+/g, " ").trim();
						if (oneLine) {
							commands.push(oneLine.length > 140 ? `${oneLine.slice(0, 137)}...` : oneLine);
						}
						collectAnchors(args.command, 3072, 1024);
					}
				} else if (block.type === "text" && typeof block.text === "string") {
					collectAnchors(block.text, 6144, 2048);
				}
			}
		} else if (msg.role === "user") {
			const text =
				typeof msg.content === "string"
					? msg.content
					: Array.isArray(msg.content)
						? msg.content
								.filter((c): c is { type: "text"; text: string } => c.type === "text")
								.map((c) => c.text)
								.join("\n")
						: "";
			collectAnchors(text, 6144, 2048);
		} else if (msg.role === "toolResult" && Array.isArray(msg.content)) {
			for (const part of msg.content) {
				if (part.type === "text" && typeof part.text === "string") {
					collectAnchors(part.text, MAX_TOOL_RESULT_HEAD_CHARS, MAX_TOOL_RESULT_TAIL_CHARS);
				}
			}
		}
	}

	for (const mod of modSet) readSet.delete(mod);

	return {
		readFiles: Array.from(readSet).slice(-25),
		modifiedFiles: Array.from(modSet).slice(-30),
		recentCommands: commands.slice(-8),
		technicalAnchors: Array.from(anchors).slice(-20),
	};
}

export function buildCompactionPrompts(params: {
	conversationText: string;
	previousSummary?: string;
	customInstructions?: string;
	isSplitTurn?: boolean;
}): { systemPrompt: string; userPrompt: string } {
	const systemPrompt = [
		"You are a precision technical state compactor for an autonomous software engineering agent.",
		"Verify internally that you have not dropped any concrete file paths, symbols, ports, tmux/server state, or user constraints.",
		"Output ONLY the structured markdown summary below, starting immediately with `## Goal`. Never invent facts.",
	].join(" ");

	const prevBlock = params.previousSummary
		? `\n<previous-continuity-summary>\n${params.previousSummary}\n</previous-continuity-summary>\n`
		: "";
	const customBlock = params.customInstructions
		? `\n<user-compaction-focus>\n${params.customInstructions}\n</user-compaction-focus>\n`
		: "";
	const splitNote = params.isSplitTurn
		? "\nNote: Compaction occurred mid-turn; be extra explicit about the immediate in-flight step so execution resumes seamlessly.\n"
		: "";

	const userPrompt = `${prevBlock}${customBlock}${splitNote}Summarize the following serialized agent transcript into these exact Markdown sections:

## Goal
[Exact objective(s) the user is pursuing]

## Constraints & Preferences
- [Explicit rules, safety boundaries, tooling requirements, things NOT to touch]

## Progress
### Done
- [x] [Completed milestones with concrete outcomes]
### In Progress
- [ ] [Active step at the cut point]
### Blocked / Open Issues
- [Current blockers or unresolved questions, or "None"]

## Technical Artifacts & Live Environment
- [Exact symbols, functions, addresses/error codes, ports, PIDs, tmux panes, service/server state]

## Key Decisions & Rejected Hypotheses
- **[Decision / Dead End]**: [Why it was chosen or ruled out — prevent repeating failed attempts]

## Next Steps
1. [Immediate next concrete action]
2. [Subsequent verification step]

## Critical Context
- [Any exact constants, error messages, command flags, or invariants needed verbatim]

<conversation>
${params.conversationText}
</conversation>`;

	return { systemPrompt, userPrompt };
}

export function appendDeterministicLedgerBlocks(
	llmSummary: string,
	ledger: Omit<AiRigCompactionDetails, "airigOneShot" | "continuityPath">,
): string {
	const sections: string[] = [llmSummary.trim()];

	if (ledger.technicalAnchors.length > 0) {
		sections.push(`<technical-anchors>\n${ledger.technicalAnchors.join(", ")}\n</technical-anchors>`);
	}
	if (ledger.recentCommands.length > 0) {
		sections.push(`<recent-commands>\n${ledger.recentCommands.map((c) => `$ ${c}`).join("\n")}\n</recent-commands>`);
	}
	if (ledger.readFiles.length > 0) {
		sections.push(`<read-files>\n${ledger.readFiles.join("\n")}\n</read-files>`);
	}
	if (ledger.modifiedFiles.length > 0) {
		sections.push(`<modified-files>\n${ledger.modifiedFiles.join("\n")}\n</modified-files>`);
	}

	return sections.join("\n\n");
}

export function persistContinuityBrief(cwd: string, sessionId: string | undefined, summary: string): string | undefined {
	try {
		ensurePiGitignore(cwd);
		const piDir = path.join(cwd, ".pi");
		const historyDir = path.join(piDir, "scratch", "continuity");
		fs.mkdirSync(historyDir, { recursive: true, mode: 0o700 });

		const header = `<!-- Auto-generated by pi-ai-rig at ${new Date().toISOString()} (session: ${sessionId ?? "unknown"}) -->\n\n`;
		const latestPath = path.join(piDir, "continuity.md");
		fs.writeFileSync(latestPath, header + summary + "\n", { encoding: "utf8", mode: 0o600 });

		const snapPath = path.join(historyDir, `${Date.now()}-${(sessionId ?? "session").slice(0, 8)}.md`);
		fs.writeFileSync(snapPath, header + summary + "\n", { encoding: "utf8", mode: 0o600 });
		return latestPath;
	} catch {
		return undefined;
	}
}
