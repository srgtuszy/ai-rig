import * as fs from "node:fs";
import * as path from "node:path";
import type { Message } from "@earendil-works/pi-ai";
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

const MAX_ANCHORS = 32;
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
		readFiles: Array.from(readSet).slice(-80),
		modifiedFiles: Array.from(modSet).slice(-80),
		recentCommands: commands.slice(-12),
		technicalAnchors: Array.from(anchors).slice(-32),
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
