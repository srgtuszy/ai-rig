import * as fs from "node:fs";
import * as path from "node:path";

export interface OffloadOptions {
	cwd: string;
	toolName: string;
	toolCallId: string;
	maxChars?: number;
	headChars?: number;
	tailChars?: number;
	maxAnchorLines?: number;
}

export interface OffloadOutcome {
	offloaded: boolean;
	text: string;
	savedPath?: string;
	originalChars: number;
	omittedChars: number;
}

const DEFAULT_MAX_CHARS = 10_000;
const READ_MAX_CHARS = 16_000;
const DEFAULT_HEAD_CHARS = 3_500;
const DEFAULT_TAIL_CHARS = 3_500;
const SUBAGENT_DEFAULT_MAX_CHARS = 5_000;
const SUBAGENT_READ_MAX_CHARS = 8_000;
const SUBAGENT_HEAD_CHARS = 1_800;
const SUBAGENT_TAIL_CHARS = 1_800;
const DEFAULT_MAX_ANCHORS = 20;

const OFFLOAD_INSPECTED_TOOLS = new Set([
	"bash",
	"powershell",
	"web_search",
	"web_fetch",
	"web_browse",
	"fetch_content",
	"source_check",
	"codemode",
	"grep",
	"find",
	"ls",
	"read",
]);

const HIGH_SIGNAL_LINE_RE =
	/(?:\b(?:error|exception|traceback|panic|fatal|failed|failure|segfault|sigkill|oom|denied|warning)\b|0x[0-9a-fA-F]{6,}|\bhttps?:\/\/\S+|\b127\.0\.0\.1:\d+)/i;

const PI_GITIGNORE_ENTRIES = [
	{ entry: "scratch/", matches: ["scratch/", "/scratch/", "scratch", "/scratch"] },
	{ entry: "continuity.md", matches: ["continuity.md", "/continuity.md"] },
] as const;

export function ensurePiGitignore(cwd: string): boolean {
	try {
		const piDir = path.join(cwd, ".pi");
		fs.mkdirSync(piDir, { recursive: true });
		const gitignorePath = path.join(piDir, ".gitignore");

		if (!fs.existsSync(gitignorePath)) {
			fs.writeFileSync(gitignorePath, "scratch/\ncontinuity.md\n", { encoding: "utf8" });
			return true;
		}

		const existing = fs.readFileSync(gitignorePath, "utf8");
		const existingLines = new Set(existing.split(/\r?\n/).map((line) => line.trim()));
		const missing: string[] = [];

		for (const rule of PI_GITIGNORE_ENTRIES) {
			if (!rule.matches.some((candidate) => existingLines.has(candidate))) {
				missing.push(rule.entry);
			}
		}

		if (missing.length > 0) {
			const prefix = existing.length > 0 && !existing.endsWith("\n") ? "\n" : "";
			fs.appendFileSync(gitignorePath, `${prefix}${missing.join("\n")}\n`, { encoding: "utf8" });
		}
		return true;
	} catch {
		return false;
	}
}

function snapForwardNewline(text: string, target: number): number {
	if (target >= text.length) return text.length;
	const nl = text.lastIndexOf("\n", target);
	return nl > target * 0.7 ? nl : target;
}

function snapBackwardNewline(text: string, startFrom: number): number {
	if (startFrom <= 0) return 0;
	const nl = text.indexOf("\n", startFrom);
	return nl !== -1 && nl - startFrom < (text.length - startFrom) * 0.3 ? nl + 1 : startFrom;
}

export function shouldInspectToolForOffload(toolName: string, parentToolCallId?: string): boolean {
	if (parentToolCallId) return false;
	return OFFLOAD_INSPECTED_TOOLS.has(toolName) || toolName.startsWith("mcp__");
}

export function defaultMaxCharsForTool(
	toolName: string,
	isSubagent = process.env.PI_AIRIG_SUBAGENT === "1",
): number {
	if (isSubagent) {
		return toolName === "read" ? SUBAGENT_READ_MAX_CHARS : SUBAGENT_DEFAULT_MAX_CHARS;
	}
	return toolName === "read" ? READ_MAX_CHARS : DEFAULT_MAX_CHARS;
}

export function summarizeObservationHeader(rawText: string, toolName: string): string {
	const lines = rawText.split(/\r?\n/);
	const errCount = (rawText.match(/\b(?:error|failed|exception|traceback|panic|denied|timeout|errno)\b/gi) ?? []).length;
	const refMatches = new Set(rawText.match(/(?:https?:\/\/[^\s"'<>]+|(?:\/[\w.-]+){2,}|[A-Za-z0-9_.-]+\.(?:ts|tsx|rs|py|md|json|kt|java|sh)\b)/g) ?? []);
	return `[Summary tool=${toolName} lines=${lines.length} bytes=${Buffer.byteLength(rawText, "utf8")} errors=${errCount} refs=${refMatches.size}]`;
}

export async function processLargeObservation(
	rawText: string,
	opts: {
		cwd: string;
		toolName: string;
		toolCallId: string;
		maxChars?: number;
		headChars?: number;
		tailChars?: number;
		maxAnchorLines?: number;
		distill?: (prompt: string) => Promise<string | null>;
	},
): Promise<{ offloaded: boolean; text: string; savedPath?: string; distilled?: boolean }> {
	const threshold = opts.maxChars ?? defaultMaxCharsForTool(opts.toolName);
	const out = offloadLargeObservation(rawText, {
		cwd: opts.cwd,
		toolName: opts.toolName,
		toolCallId: opts.toolCallId,
		maxChars: threshold,
		headChars: opts.headChars,
		tailChars: opts.tailChars,
		maxAnchorLines: opts.maxAnchorLines,
	});
	if (!out.offloaded) {
		return out;
	}
	const summaryLine = summarizeObservationHeader(rawText, opts.toolName);
	let textWithHeader = `${summaryLine}\n${out.text}`;
	let distilled = false;
	if (
		process.env.PI_AIRIG_DISTILL_LARGE_OUTPUTS === "1" &&
		rawText.length > 16_000 &&
		opts.distill
	) {
		try {
			const digest = await opts.distill(
				`Summarize this ${opts.toolName} output into concise bullet points preserving file paths, symbol names, errors, and concrete results (<250 words):\n\n${rawText.slice(0, 24_000)}`,
			);
			if (digest && digest.trim().length > 0) {
				textWithHeader = `${summaryLine}\n[Distilled Summary | full saved: ${out.savedPath ?? "n/a"}]\n${digest.trim()}\n\n${out.text.slice(0, 2000)}`;
				distilled = true;
			}
		} catch {
			// Fall back to deterministic offload text on distiller failure.
		}
	}
	return { ...out, text: textWithHeader, distilled };
}

export function offloadLargeObservation(rawText: string, opts: OffloadOptions): OffloadOutcome {
	const envCap = Number.parseInt(process.env.PI_AIRIG_OFFLOAD_CHARS ?? "", 10);
	const maxChars = opts.maxChars ?? (Number.isFinite(envCap) && envCap >= 4000 ? envCap : DEFAULT_MAX_CHARS);
	const originalChars = rawText.length;

	if (
		originalChars <= maxChars ||
		rawText.includes("lines omitted to protect context window") ||
		rawText.includes("bytes omitted. Full output saved to")
	) {
		return {
			offloaded: false,
			text: rawText,
			originalChars,
			omittedChars: 0,
		};
	}

	const isSubagent = process.env.PI_AIRIG_SUBAGENT === "1";
	const headLimit = opts.headChars ?? (isSubagent ? SUBAGENT_HEAD_CHARS : DEFAULT_HEAD_CHARS);
	const tailLimit = opts.tailChars ?? (isSubagent ? SUBAGENT_TAIL_CHARS : DEFAULT_TAIL_CHARS);
	const maxAnchors = opts.maxAnchorLines ?? DEFAULT_MAX_ANCHORS;

	const headEnd = snapForwardNewline(rawText, headLimit);
	const tailStart = Math.max(headEnd, snapBackwardNewline(rawText, originalChars - tailLimit));

	const head = rawText.slice(0, headEnd);
	const middle = rawText.slice(headEnd, tailStart);
	const tail = rawText.slice(tailStart);

	const anchorLines: string[] = [];
	const seen = new Set<string>();
	if (middle.length > 0 && maxAnchors > 0) {
		const midLines = middle.split("\n");
		const headLineOffset = head.split("\n").length;
		for (let i = 0; i < midLines.length; i++) {
			const trimmed = midLines[i].trim();
			if (!trimmed || trimmed.length > 240) continue;
			if (HIGH_SIGNAL_LINE_RE.test(trimmed) && !seen.has(trimmed)) {
				seen.add(trimmed);
				anchorLines.push(`L${headLineOffset + i}: ${trimmed}`);
				if (anchorLines.length >= maxAnchors) break;
			}
		}
	}

	let savedPath: string | undefined;
	try {
		ensurePiGitignore(opts.cwd);
		const scratchDir = path.join(opts.cwd, ".pi", "scratch", "tool-outputs");
		fs.mkdirSync(scratchDir, { recursive: true, mode: 0o700 });
		const safeTool = opts.toolName.replace(/[^\w.-]+/g, "_").slice(0, 32);
		const safeId = opts.toolCallId.replace(/[^\w.-]+/g, "_").slice(-16);
		savedPath = path.join(scratchDir, `${Date.now()}-${safeTool}-${safeId}.log`);
		fs.writeFileSync(savedPath, rawText, { encoding: "utf8", mode: 0o600 });
	} catch {
		savedPath = undefined;
	}

	const omittedChars = middle.length;
	const anchorSection =
		anchorLines.length > 0
			? `\n--- [High-signal lines from omitted ${omittedChars.toLocaleString()} chars] ---\n${anchorLines.join("\n")}\n--- [End high-signal lines] ---\n`
			: `\n... [${omittedChars.toLocaleString()} middle chars omitted to preserve prefix cache] ...\n`;

	const pointerFooter = savedPath
		? `\n[pi-ai-rig: Offloaded ${originalChars.toLocaleString()} chars -> ${savedPath}. Use read(path, offset, limit) or grep on that file if exact middle lines are needed.]`
		: `\n[pi-ai-rig: Truncated ${omittedChars.toLocaleString()} middle chars of ${originalChars.toLocaleString()} total chars.]`;

	return {
		offloaded: true,
		text: `${head}${anchorSection}${tail}${pointerFooter}`,
		savedPath,
		originalChars,
		omittedChars,
	};
}
