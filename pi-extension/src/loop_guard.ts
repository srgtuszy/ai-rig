import * as crypto from "node:crypto";

export interface LoopCheckDecision {
	block: boolean;
	terminate?: boolean;
	reason?: string;
	exactHits: number;
	coreHits: number;
	shapeHits?: number;
	consecutiveBlocks?: number;
}

export interface LoopResultOutcome {
	appendWarning?: string;
	identicalResultStreak: number;
	alternatingCycle?: boolean;
}

export interface TurnBurstStatus {
	burstTurns: number;
	checkpointTurns: number;
	maxBurstTurns: number;
	shouldCheckpoint: boolean;
	shouldHalt: boolean;
}

const GUARDED_PROBE_TOOLS = new Set([
	"bash",
	"powershell",
	"read",
	"grep",
	"find",
	"ls",
	"codemode",
	"web_search",
	"fetch_content",
	"source_check",
]);
const MUTATING_RESET_TOOLS = new Set(["edit", "write"]);
const SWARM_RESET_TOOLS = new Set(["subagent", "delegate_research", "delegate_recon", "run_isolated"]);
export const EXACT_WINDOW_SIZE = 24;
const SHAPE_WINDOW_SIZE = 12;
const OUTPUT_RING_SIZE = 6;
export const PROBE_STREAK_WARN_THRESHOLD = 24;
export const MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE = 4;
export const DEFAULT_MAX_BURST_TURNS = 512;
export const DEFAULT_SUBAGENT_MAX_BURST_TURNS = 120;
export const DEFAULT_CHECKPOINT_TURNS = 40;

function hasMinDistinctNonWsBytes(buf: Buffer, start: number, end: number, minDistinct: number): boolean {
	const seen = new Set<number>();
	for (let i = start; i < end; i++) {
		const b = buf[i];
		if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) continue;
		seen.add(b);
		if (seen.size >= minDistinct) return true;
	}
	return false;
}

function trimFuzzyTrailingSentenceLoop(text: string): string {
	const spans: Array<{ start: number; end: number; anchor: string }> = [];
	const re = /[^.!?\n]+(?:[.!?]+(?=\s|$)|(?=\n|$))/g;
	for (const m of text.matchAll(re)) {
		const raw = m[0] ?? "";
		const start = m.index ?? 0;
		const end = start + raw.length;
		const norm = raw
			.toLowerCase()
			.replace(/\d+/g, "#")
			.replace(/\s+/g, " ")
			.trim();
		spans.push({
			start,
			end,
			anchor: norm.length >= 36 ? norm.slice(0, 38) : "",
		});
	}
	if (spans.length < 4) return text;
	const tailStart = Math.max(0, spans.length - 14);
	const counts = new Map<string, { count: number; firstEnd: number }>();
	for (let i = tailStart; i < spans.length; i++) {
		const a = spans[i].anchor;
		if (!a) continue;
		const prev = counts.get(a);
		if (prev) {
			prev.count++;
		} else {
			counts.set(a, { count: 1, firstEnd: spans[i].end });
		}
	}
	let earliestCut = text.length;
	for (const info of counts.values()) {
		if (info.count >= 3 && info.firstEnd > 0 && info.firstEnd < earliestCut) {
			earliestCut = info.firstEnd;
		}
	}
	return earliestCut < text.length ? text.slice(0, earliestCut).trimEnd() : text;
}

export function normalizeReasoningForDedup(raw: string): string[] | null {
	let norm = raw
		.toLowerCase()
		.replace(/\d+/g, "#")
		.replace(/\s+/g, " ")
		.trim();
	let prev = "";
	while (norm !== prev) {
		prev = norm;
		norm = norm
			.replace(
				/^(?:i keep hitting loop guard\.?\s*|let me stop probing\.?\s*|i need to stop probing(?:\s+and\s+start\s+editing)?\.?\s*|good\.?\s*|now let me\s+|let me\s+|i need to\s+)/,
				"",
			)
			.trim();
	}
	if (norm.length < 120) return null;
	const sigs: string[] = [norm.slice(0, 140)];
	for (const rawSent of norm.split(/\.\s+/)) {
		const s = rawSent.trim();
		if (s.length >= 64) {
			const c = s.slice(0, 110);
			if (!sigs.includes(c)) {
				sigs.push(c);
				if (sigs.length >= 4) break;
			}
		}
	}
	return sigs;
}

export function condenseDuplicateReasoning(raw: string): string {
	let rest = raw.trim();
	let prev = "";
	while (rest !== prev) {
		prev = rest;
		rest = rest
			.replace(
				/^(?:I keep hitting loop guard\.?\s*|I keep getting blocked\.?\s*|Let me stop probing(?:\s+and\s+start\s+editing)?\.?\s*|I need to stop probing(?:\s+and\s+start\s+editing)?\.?\s*|Good\.?\s*)/i,
				"",
			)
			.trim();
	}
	const firstLine =
		rest
			.split(/\r?\n/)
			.map((l) => l.trim())
			.find((l) => l.length > 0) ?? "";
	const dotIdx = firstLine.indexOf(". ");
	const sentence = dotIdx >= 0 ? firstLine.slice(0, dotIdx + 1) : firstLine;
	if (!sentence) return "Proceeding to the next concrete action.";
	if (sentence.length <= 160) {
		return /[.!?]$/.test(sentence) ? sentence : `${sentence}.`;
	}
	const clipped = sentence.slice(0, 156).replace(/[^A-Za-z0-9)+'"`]+$/, "");
	return `${clipped}.`;
}

/**
 * Causally condenses duplicated cross-turn `reasoning_content` across assistant messages using an
 * 8-turn rolling signature window (digit-invariant + sentence-aligned). Never modifies the first
 * occurrence (keeping cached prefixes immutable), and condenses duplicate copies to 1 short
 * sentence instead of `""` so DeepSeek never sees `<think></think>` 0-token examples.
 */
export function deduplicateCrossTurnReasoning(messages: unknown[]): {
	messages: unknown[];
	strippedCount: number;
} {
	const recent: string[][] = [];
	let strippedCount = 0;
	const out = messages.map((m) => {
		if (!m || typeof m !== "object" || Array.isArray(m)) return m;
		const rec = m as Record<string, unknown>;
		if (rec.role !== "assistant" || typeof rec.reasoning_content !== "string") return m;
		if (!rec.reasoning_content.trim()) return m;
		const sigs = normalizeReasoningForDedup(rec.reasoning_content);
		if (!sigs) return m;
		const isDup = recent.some((prevSigs) => sigs.some((s) => prevSigs.includes(s)));
		if (isDup) {
			const condensed = condenseDuplicateReasoning(rec.reasoning_content);
			if (condensed === rec.reasoning_content) return m;
			strippedCount++;
			return { ...rec, reasoning_content: condensed };
		}
		recent.push(sigs);
		if (recent.length > 8) recent.shift();
		return m;
	});
	return { messages: strippedCount > 0 ? out : messages, strippedCount };
}

/**
 * Trims degenerated cyclic repetition tails (e.g. `"Let me read. Let me do that. Let me read. Let"`,
 * repeated paragraphs chopped mid-token, or 3+ fuzzy clause loops) from historical `<think>` /
 * `reasoning_content` strings so poisoned tails never contaminate subsequent turns.
 */
export function sanitizeReasoningText(raw: string): string {
	const trimmed = raw.trimEnd();
	if (trimmed.length < 40) return raw;
	let buf = Buffer.from(trimmed, "utf8");
	let changed = false;

	for (let pass = 0; pass < 3; pass++) {
		const n = buf.length;
		if (n < 40) break;
		let foundP = 0;

		const maxP4 = Math.min(Math.floor(n / 4), 24);
		for (let p = 10; p <= maxP4; p++) {
			const seg = buf.subarray(n - p, n);
			if (
				seg.equals(buf.subarray(n - 2 * p, n - p)) &&
				seg.equals(buf.subarray(n - 3 * p, n - 2 * p)) &&
				seg.equals(buf.subarray(n - 4 * p, n - 3 * p)) &&
				hasMinDistinctNonWsBytes(buf, n - p, n, 4)
			) {
				foundP = p;
				break;
			}
		}
		if (foundP === 0) {
			const maxP3 = Math.min(Math.floor(n / 3), 120);
			for (let p = 24; p <= maxP3; p++) {
				const seg = buf.subarray(n - p, n);
				if (
					seg.equals(buf.subarray(n - 2 * p, n - p)) &&
					seg.equals(buf.subarray(n - 3 * p, n - 2 * p)) &&
					hasMinDistinctNonWsBytes(buf, n - p, n, 5)
				) {
					foundP = p;
					break;
				}
			}
		}
		if (foundP === 0) {
			const maxP2 = Math.min(Math.floor(n / 2), 2400);
			for (let p = 72; p <= maxP2; p++) {
				const seg = buf.subarray(n - p, n);
				if (
					seg.equals(buf.subarray(n - 2 * p, n - p)) &&
					(seg.includes(". ") || seg.includes(".\n")) &&
					hasMinDistinctNonWsBytes(buf, n - p, n, 8)
				) {
					foundP = p;
					break;
				}
			}
		}
		if (foundP === 0) break;

		let p1 = n - foundP;
		let p2 = n;
		while (p1 > 0 && buf[p1 - 1] === buf[p2 - 1]) {
			p1--;
			p2--;
		}
		let keep = p1 + foundP;
		if (
			keep < n &&
			(buf[keep] === 0x2e || buf[keep] === 0x21 || buf[keep] === 0x3f) &&
			(keep === 0 || (buf[keep - 1] !== 0x2e && buf[keep - 1] !== 0x21 && buf[keep - 1] !== 0x3f))
		) {
			keep++;
		}
		while (keep < n && (buf[keep] & 0xc0) === 0x80) {
			keep++;
		}
		while (keep > 0 && (buf[keep - 1] === 0x20 || buf[keep - 1] === 0x09 || buf[keep - 1] === 0x0a || buf[keep - 1] === 0x0d)) {
			keep--;
		}
		if (keep >= n) break;
		buf = buf.subarray(0, keep);
		changed = true;
	}

	const afterExact = changed ? buf.toString("utf8") : trimmed;
	const afterFuzzy = trimFuzzyTrailingSentenceLoop(afterExact);
	if (afterFuzzy !== afterExact) {
		return afterFuzzy;
	}
	return changed ? afterExact : raw;
}

/**
 * Extracts a real (non-`/tmp`, non-`/dev/null`) workspace target path when a `bash` command
 * explicitly mutates workspace files (e.g. redirections `> file`, `tee file`, `sed -i ... file`,
 * `openssl ... -out file`, `cp`/`mv`/`rm`/`mkdir`/`patch`/`git apply`) so re-running a verification
 * command after a real workspace mutation is not false-positive blocked as a duplicate probe.
 */
export function extractBashWorkspaceMutationPath(command: string): string | null {
	const clean = normalizeBashCoreCommand(command);
	if (!clean) return null;

	// Check explicit `-out <path>` (e.g. openssl x509 -req ... -out certs/forged.pem)
	const outFlag = clean.match(/(?:^|\s)-out\s+(['"]?)([^\s;&|'"]+)\1/);
	if (outFlag?.[2] && !isScratchTmpPath(outFlag[2]) && outFlag[2] !== "/dev/null") {
		return outFlag[2];
	}

	// Check file-writing redirections (`> path`, `>> path`, ignoring `2>/dev/null`, `>&2`, `<<`)
	const redirRe = /(?:^|[^0-9<>])>>?\s*(['"]?)([^\s;&|<>()'"]+)\1/g;
	for (const m of clean.matchAll(redirRe)) {
		const target = m[2]?.trim() ?? "";
		if (target && target !== "/dev/null" && !target.startsWith("&") && !isScratchTmpPath(target)) {
			return target;
		}
	}

	// Check `tee <path>` or `sed -i ... <path>`
	const teeMatch = clean.match(/\btee\s+(?:-a\s+)?(['"]?)([^\s;&|'"]+)\1/);
	if (teeMatch?.[2] && teeMatch[2] !== "/dev/null" && !isScratchTmpPath(teeMatch[2])) {
		return teeMatch[2];
	}
	const sedInplace = clean.match(/\bsed\s+-i(?:\S*)?\s+(?:'[^']*'|"[^"]*"|\S+)\s+(['"]?)([^\s;&|'"]+)\1/);
	if (sedInplace?.[2] && !isScratchTmpPath(sedInplace[2])) {
		return sedInplace[2];
	}

	// Check explicit filesystem/git mutators targeting non-/tmp workspace paths
	const fsMut = clean.match(
		/(?:^|[;&|]\s*)(?:cp|mv|rm|mkdir|touch|patch)\s+(?:-[A-Za-z]+\s+)*(['"]?)([^\s;&|'"]+)\1(?:\s+(['"]?)([^\s;&|'"]+)\3)?/,
	);
	if (fsMut) {
		const dst = (fsMut[4] || fsMut[2] || "").trim();
		if (dst && !dst.startsWith("-") && dst !== "/dev/null" && !isScratchTmpPath(dst)) {
			return dst;
		}
	}
	if (/\bgit\s+(?:apply|checkout|restore|reset|cherry-pick|merge|am)\b/.test(clean)) {
		return ".git/worktree";
	}
	return null;
}

/**
 * Applies gentle, precision-safe anti-loop sampling nudges when ToolLoopGuard detects active
 * repetition, breaking greedy tie-locks without degrading exact code/version recall in `edit`.
 */
export function applyAntiLoopSamplingBoost(payload: Record<string, unknown>, boost: number): void {
	if (boost <= 0) return;
	const curTemp = typeof payload.temperature === "number" ? payload.temperature : 0.4;
	const curMinP = typeof payload.min_p === "number" ? payload.min_p : 0.05;
	const curPres = typeof payload.presence_penalty === "number" ? payload.presence_penalty : 0.0;
	const curFreq = typeof payload.frequency_penalty === "number" ? payload.frequency_penalty : 0.0;
	const curRep = typeof payload.repetition_penalty === "number" ? payload.repetition_penalty : 1.0;

	payload.temperature = Math.max(curTemp, boost >= 2 ? 0.55 : 0.45);
	payload.min_p = Math.max(curMinP, 0.05);
	payload.presence_penalty = Math.max(curPres, boost >= 2 ? 0.35 : 0.25);
	payload.frequency_penalty = Math.max(curFreq, boost >= 2 ? 0.04 : 0.02);
	payload.repetition_penalty = Math.max(curRep, boost >= 2 ? 1.03 : 1.02);
}

function parseEnvPositiveInt(name: string, fallback: number): number {
	const raw = process.env[name];
	if (!raw) return fallback;
	const parsed = Number.parseInt(raw, 10);
	return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function sha256Short(text: string): string {
	return crypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
}

function stableJson(value: unknown): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value);
	}
	if (Array.isArray(value)) {
		return `[${value.map(stableJson).join(",")}]`;
	}
	const obj = value as Record<string, unknown>;
	const keys = Object.keys(obj).sort();
	return `{${keys.map((k) => `${JSON.stringify(k)}:${stableJson(obj[k])}`).join(",")}}`;
}

function extractTargetPath(input: unknown): string {
	if (!input || typeof input !== "object") return "";
	const obj = input as Record<string, unknown>;
	return String(obj.path ?? obj.file_path ?? obj.filePath ?? "").trim();
}

function isScratchTmpPath(filePath: string): boolean {
	return filePath.startsWith("/tmp/") || filePath === "/tmp" || filePath.startsWith("/var/tmp/");
}

/**
 * Strips decorative `echo "=== ... ==="` banners, comment lines, and redundant whitespace
 * from a bash command so minor banner tweaks around the exact same probe share one core key.
 */
export function normalizeBashCoreCommand(command: string): string {
	const keptLines: string[] = [];
	for (const rawLine of command.split(/\r?\n/)) {
		const trimmed = rawLine.trim();
		if (!trimmed || trimmed.startsWith("#")) continue;
		if (/^echo(?:\s+-[neE]+)?\s*(?:["']===.*===["']|["']---.*---["'])?$/i.test(trimmed)) {
			continue;
		}
		keptLines.push(trimmed);
	}
	const joined = keptLines.join(" ; ").replace(/\s+/g, " ").trim();
	return joined || command.replace(/\s+/g, " ").trim();
}

/**
 * Collapses inline heredoc bodies targeting ephemeral `/tmp` or `/var/tmp` scripts so iterative
 * throwaway-script rewrites and one-line inline patches share one structural shape key while
 * leaving heredocs that operate on real workspace files distinct.
 */
function collapseTmpHeredocs(command: string): string {
	return command.replace(
		/<<-?\s*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1([^\r\n]*)\r?\n([\s\S]*?)(?:\r?\n[ \t]*\2(?=\r?\n|$)|$)/g,
		(full, _q, _delim, rest, body, offset, src) => {
			const lineStart = src.lastIndexOf("\n", offset) + 1;
			const headerLine = src.slice(lineStart, offset) + rest;
			if (
				headerLine.includes("/tmp/") ||
				headerLine.includes("/var/tmp/") ||
				body.includes("/tmp/") ||
				body.includes("/var/tmp/")
			) {
				return `<<TMP_HEREDOC${rest}`;
			}
			return full;
		},
	);
}

/**
 * Collapses volatile literals (timestamps, UUIDs, /tmp paths & heredocs, hex offsets, numeric args)
 * from bash/powershell commands so parameterized retries share a common shape key.
 * Intentionally NOT applied to structured `read` offsets/limits so sequential paging never false-positives.
 */
export function normalizeBashShapeCommand(command: string): string {
	let s = normalizeBashCoreCommand(collapseTmpHeredocs(command));
	let prev = "";
	while (s !== prev) {
		prev = s;
		s = s
			.replace(
				/(?:^|(?<=;\s*|&&\s*))(?:(?:cd\s+[^\s;&|]+|export\s+[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|[^\s;&|]+))\s*(?:&&|;)\s*)+/g,
				"",
			)
			.replace(/\btimeout\s+(?:-k\s+\S+\s+)?\d+[smh]?\s+/g, "");
	}
	return s
		.replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b/g, "<TS>")
		.replace(/\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b/g, "<TS>")
		.replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi, "<UUID>")
		.replace(/\/(?:tmp|var\/tmp)\/[A-Za-z0-9_.\-/]+/g, "/tmp/<TMP>")
		.replace(/\b0x[0-9a-fA-F]+\b/g, "<HEX>")
		.replace(/\b\d+\b/g, "<N>")
		.replace(/\s+/g, " ")
		.trim();
}

/** Normalizes timestamps, PIDs, URL query tokens, volatile hex/frame IDs, durations, and whitespace before hashing outputs. */
export function normalizeToolOutputForHash(rawText: string): string {
	return rawText
		.replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\b/g, "<TS>")
		.replace(/\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b/g, "<TS>")
		.replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi, "<UUID>")
		.replace(/([?&][A-Za-z0-9_.-]+=)[^&\s"'<>]+/g, "$1<VAL>")
		.replace(/\bframe=[0-9a-fA-F]{4,}\b/g, "frame=<HEX>")
		.replace(/\bpid(\s*[:=]\s*|\s+)\d+\b/gi, "pid$1<PID>")
		.replace(/\b0x[0-9a-fA-F]{4,}\b/g, "<HEX>")
		.replace(/\b[0-9a-fA-F]{12,}\b/g, "<HEX>")
		.replace(/\b\d+(?:\.\d+)?\s*(?:ms|us|ns)\b/g, "<DUR>")
		.replace(/\s+/g, " ")
		.trim();
}

function extractStagnantSignature(toolName: string, input: unknown): string {
	if ((toolName === "bash" || toolName === "powershell") && input && typeof input === "object") {
		const rawCmd = String((input as Record<string, unknown>).command ?? "");
		const shape = normalizeBashShapeCommand(rawCmd);
		const firstTok = shape.split(/\s+/)[0]?.toLowerCase() ?? "";
		return firstTok ? `${toolName}:${firstTok}` : toolName;
	}
	return toolName;
}

export function fingerprintToolCall(
	toolName: string,
	input: unknown,
): { exactKey: string; coreKey: string; shapeKey: string } {
	if ((toolName === "bash" || toolName === "powershell") && input && typeof input === "object") {
		const rawCmd = String((input as Record<string, unknown>).command ?? "");
		const exactNorm = rawCmd.replace(/\s+/g, " ").trim();
		const coreNorm = normalizeBashCoreCommand(rawCmd);
		const shapeNorm = normalizeBashShapeCommand(rawCmd);
		return {
			exactKey: `${toolName}:${sha256Short(exactNorm)}`,
			coreKey: `${toolName}:${sha256Short(coreNorm)}`,
			shapeKey: `${toolName}:${sha256Short(shapeNorm)}`,
		};
	}
	const canonical = stableJson(input ?? {});
	const digest = sha256Short(canonical);
	const key = `${toolName}:${digest}`;
	return {
		exactKey: key,
		coreKey: key,
		shapeKey: key,
	};
}

export class ToolLoopGuard {
	private exactWindow: string[] = [];
	private coreWindow: string[] = [];
	private shapeWindow: string[] = [];
	private readKeysByPath = new Map<string, Set<string>>();
	private editCountsByFile = new Map<string, number>();
	private failedExactMutations = new Set<string>();
	private failedEditsByPath = new Map<string, number>();
	private pendingCalls = new Map<
		string,
		{
			exactKey: string;
			coreKey: string;
			shapeKey: string;
			stagnantSig: string;
			shapeHits: number;
			novel: boolean;
			mutatedWorkspacePath: string | null;
			isMutation?: boolean;
			targetPath?: string;
		}
	>();
	private consecutiveBlocks = 0;
	private lastOutputDigest: string | null = null;
	private recentOutputDigests: string[] = [];
	private identicalOutputStreak = 0;
	private alternatingStreak = 0;
	private burstHalted = false;
	private stagnantOutputArmed = false;
	private stagnantSignature: string | null = null;
	private boostLevel = 0;
	private blockedTotal = 0;
	private circuitBreaksTotal = 0;
	private burstTurns = 0;
	private mainProbeStreak = 0;
	private probeStagnationWarned = false;

	reset(): void {
		this.onNewAgentRun();
		this.blockedTotal = 0;
		this.circuitBreaksTotal = 0;
	}

	/** Reset per-run counters on a new user turn. */
	onNewAgentRun(): void {
		this.exactWindow = [];
		this.coreWindow = [];
		this.shapeWindow = [];
		this.readKeysByPath.clear();
		this.editCountsByFile.clear();
		this.failedExactMutations.clear();
		this.failedEditsByPath.clear();
		this.pendingCalls.clear();
		this.consecutiveBlocks = 0;
		this.lastOutputDigest = null;
		this.recentOutputDigests = [];
		this.identicalOutputStreak = 0;
		this.alternatingStreak = 0;
		this.burstHalted = false;
		this.stagnantOutputArmed = false;
		this.stagnantSignature = null;
		this.boostLevel = 0;
		this.burstTurns = 0;
		this.mainProbeStreak = 0;
		this.probeStagnationWarned = false;
	}

	getBoostLevel(): number {
		return this.boostLevel;
	}

	getBurstTurns(): number {
		return this.burstTurns;
	}

	getMainProbeStreak(): number {
		return this.mainProbeStreak;
	}

	recordTurnEnd(checkpointOverride?: number, maxBurstOverride?: number): TurnBurstStatus {
		this.burstTurns++;
		const checkpointTurns =
			checkpointOverride ?? parseEnvPositiveInt("PI_AIRIG_CHECKPOINT_TURNS", DEFAULT_CHECKPOINT_TURNS);
		const maxBurstTurns =
			maxBurstOverride ?? parseEnvPositiveInt("PI_AIRIG_MAX_BURST_TURNS", DEFAULT_MAX_BURST_TURNS);
		const shouldHalt = this.burstTurns >= maxBurstTurns;
		const shouldCheckpoint = !shouldHalt && this.burstTurns > 0 && this.burstTurns % checkpointTurns === 0;
		return {
			burstTurns: this.burstTurns,
			checkpointTurns,
			maxBurstTurns,
			shouldCheckpoint,
			shouldHalt,
		};
	}

	/** Deprecated no-op retained for callers such as eval-session; automatic swarm nudges are disabled. */
	consumeProbeEscalationHint(): string | null {
		return null;
	}

	/**
	 * Seeds rolling probe & failed-edit windows from recent messages already in active branch context
	 * on `before_agent_start` (e.g. `"continue"` or `/resume`) so probes executed right before the
	 * user prompt are still recognized as already in context, while resetting per-turn block/burst counters.
	 */
	seedFromBranchMessages(messages: unknown[]): void {
		if (!Array.isArray(messages) || messages.length === 0) return;
		const tail = messages.slice(-48);
		const resultsById = new Map<string, { isError: boolean; text: string }>();
		for (const m of tail) {
			if (!m || typeof m !== "object") continue;
			const rec = m as Record<string, unknown>;
			if (rec.role === "toolResult" && typeof rec.toolCallId === "string") {
				const text = Array.isArray(rec.content)
					? rec.content
							.filter((c): c is { type: "text"; text: string } => Boolean(c && c.type === "text" && typeof c.text === "string"))
							.map((c) => c.text)
							.join("\n")
					: "";
				resultsById.set(rec.toolCallId, { isError: Boolean(rec.isError), text });
			}
		}
		for (const m of tail) {
			if (!m || typeof m !== "object") continue;
			const rec = m as Record<string, unknown>;
			if (rec.role !== "assistant" || !Array.isArray(rec.content)) continue;
			for (const b of rec.content) {
				if (!b || typeof b !== "object") continue;
				const blk = b as Record<string, unknown>;
				if (blk.type !== "toolCall" || typeof blk.name !== "string") continue;
				const callId = typeof blk.id === "string" ? blk.id : "";
				const res = callId ? resultsById.get(callId) : undefined;
				if (!res) continue;
				if (res.text.includes("[AI-RIG LOOP GUARD") || res.text.includes("[AI-RIG CIRCUIT BREAKER]")) {
					continue;
				}
				const toolName = blk.name;
				const input = blk.arguments ?? {};
				const targetPath = extractTargetPath(input);
				const { exactKey, coreKey, shapeKey } = fingerprintToolCall(toolName, input);
				if (MUTATING_RESET_TOOLS.has(toolName)) {
					if (res.isError) {
						this.failedExactMutations.add(exactKey);
						if (toolName === "edit" && targetPath && !isScratchTmpPath(targetPath)) {
							this.failedEditsByPath.set(targetPath, (this.failedEditsByPath.get(targetPath) ?? 0) + 1);
						}
					} else {
						if (targetPath) this.failedEditsByPath.delete(targetPath);
						this.failedExactMutations.clear();
						this.handleMutationTool({ path: targetPath });
					}
				} else if (GUARDED_PROBE_TOOLS.has(toolName)) {
					if (toolName === "read" && !res.isError && targetPath) {
						this.failedEditsByPath.delete(targetPath);
					}
					if (!res.isError && (toolName === "bash" || toolName === "powershell") && input && typeof input === "object") {
						const mutPath = extractBashWorkspaceMutationPath(String((input as Record<string, unknown>).command ?? ""));
						if (mutPath) {
							this.handleMutationTool({ path: mutPath });
						}
					}
					this.pushWindow(this.exactWindow, exactKey, EXACT_WINDOW_SIZE);
					this.pushWindow(this.coreWindow, coreKey, EXACT_WINDOW_SIZE);
					this.pushWindow(this.shapeWindow, shapeKey, SHAPE_WINDOW_SIZE);
				}
			}
		}
		this.consecutiveBlocks = 0;
		this.boostLevel = 0;
	}

	/**
	 * Steps back `consecutiveBlocks` from 4 to 3 for a single bounded post-circuit-break recovery
	 * turn so the agent can synthesize completed work or choose a genuinely different action while
	 * immediately halting again if it repeats another blocked probe.
	 */
	onCircuitRecoveryResume(): void {
		if (this.consecutiveBlocks >= MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE) {
			this.consecutiveBlocks = MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE - 1;
		}
		this.boostLevel = 1;
	}
	armBurstHalt(): void {
		this.burstHalted = true;
		this.boostLevel = 0;
	}

	/** Clears duplicate tracking for reads that were trashed from context so re-reading stays permitted. */
	forgetReadPaths(paths: string[]): void {
		for (const p of paths) {
			const keys = this.readKeysByPath.get(p);
			if (!keys) continue;
			this.exactWindow = this.exactWindow.filter((k) => !keys.has(k));
			this.coreWindow = this.coreWindow.filter((k) => !keys.has(k));
			this.shapeWindow = this.shapeWindow.filter((k) => !keys.has(k));
			this.readKeysByPath.delete(p);
		}
	}

	/**
	 * Clears prior probe fingerprints, burst counters, and recovery flags at compaction boundaries
	 * since old outputs left active context and a fresh autonomous phase is starting.
	 */
	onContextCompact(): void {
		this.exactWindow = [];
		this.coreWindow = [];
		this.shapeWindow = [];
		this.readKeysByPath.clear();
		this.failedExactMutations.clear();
		this.failedEditsByPath.clear();
		this.consecutiveBlocks = 0;
		this.lastOutputDigest = null;
		this.recentOutputDigests = [];
		this.identicalOutputStreak = 0;
		this.alternatingStreak = 0;
		this.burstHalted = false;
		this.stagnantOutputArmed = false;
		this.stagnantSignature = null;
		this.boostLevel = 0;
		this.burstTurns = 0;
		this.probeStagnationWarned = false;
	}

	getStats(): {
		blockedTotal: number;
		circuitBreaksTotal: number;
		boostLevel: number;
		burstTurns: number;
		mainProbeStreak: number;
	} {
		return {
			blockedTotal: this.blockedTotal,
			circuitBreaksTotal: this.circuitBreaksTotal,
			boostLevel: this.boostLevel,
			burstTurns: this.burstTurns,
			mainProbeStreak: this.mainProbeStreak,
		};
	}

	private countInWindow(window: string[], key: string): number {
		let count = 0;
		for (const k of window) {
			if (k === key) count++;
		}
		return count;
	}

	private pushWindow(window: string[], key: string, maxLen: number): void {
		window.push(key);
		if (window.length > maxLen) {
			window.shift();
		}
	}

	private buildRecoveryBlockDecision(params: {
		toolName: string;
		exactHits: number;
		coreHits: number;
		shapeHits: number;
		kind: "duplicate" | "shape" | "stagnant" | "failed_edit";
		targetPath?: string;
		exactDup?: boolean;
	}): LoopCheckDecision {
		this.consecutiveBlocks++;
		this.blockedTotal++;

		if (this.consecutiveBlocks >= MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE) {
			this.boostLevel = 2;
			this.circuitBreaksTotal++;
			this.stagnantOutputArmed = false;
			this.stagnantSignature = null;
			return {
				block: true,
				terminate: true,
				exactHits: params.exactHits,
				coreHits: params.coreHits,
				shapeHits: params.shapeHits,
				consecutiveBlocks: this.consecutiveBlocks,
				reason:
					`[AI-RIG CIRCUIT BREAKER] Halted runaway ${params.toolName} loop after ` +
					`${this.consecutiveBlocks} consecutive blocked calls without recovery.`,
			};
		}

		this.boostLevel = this.consecutiveBlocks >= 2 ? 2 : Math.max(this.boostLevel, 1);
		const prefix =
			this.consecutiveBlocks === MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE - 1
				? `[AI-RIG LOOP GUARD — FINAL RECOVERY CHANCE ${this.consecutiveBlocks}/${MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE}] `
				: this.consecutiveBlocks >= 2
					? `[AI-RIG LOOP GUARD — ESCALATION ${this.consecutiveBlocks}/${MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE}] `
					: "[AI-RIG LOOP GUARD — RECOVER] ";

		let detail: string;
		if (params.kind === "failed_edit") {
			detail = params.exactDup
				? `Blocked duplicate failing ${params.toolName} call: this exact oldText already failed to match${params.targetPath ? ` '${params.targetPath}'` : ""}. Call read on the target lines first instead of retrying the same edit.`
				: `Blocked repeated failing ${params.toolName} on '${params.targetPath ?? "file"}' after 2 failed edit attempts without reading the target lines. Call read on '${params.targetPath ?? "file"}' (with offset/limit) to copy exact lines first, or finish if the file is already updated.`;
		} else if (params.kind === "shape") {
			detail =
				`Blocked ${params.shapeHits}th same-shape ${params.toolName} probe in the last ${SHAPE_WINDOW_SIZE} executed probes. ` +
				"Stop iterating variations manually — consolidate into one bounded script, use existing context, or call edit/write directly.";
		} else if (params.kind === "stagnant") {
			detail =
				`Blocked stagnant ${params.toolName} retry after repeated identical outputs. ` +
				"Switch strategy now: inspect a different target, apply an edit/write directly, or run a genuinely different command.";
		} else {
			detail =
				`Blocked duplicate ${params.toolName} call: you already ran this exact probe recently and its output is already in context above. ` +
				"Do NOT repeat or tweak this command. Use the data already in context to call edit/write, run a different targeted check, or advance to the next step.";
		}

		const finalWarn =
			this.consecutiveBlocks === MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE - 1
				? " If your file edits and checks are already complete, stop calling tools and write your final response now; one more blocked call will halt tool execution."
				: "";

		return {
			block: true,
			terminate: false,
			exactHits: params.exactHits,
			coreHits: params.coreHits,
			shapeHits: params.shapeHits,
			consecutiveBlocks: this.consecutiveBlocks,
			reason: `${prefix}${detail}${finalWarn}`,
		};
	}

	private handleMutationTool(input: unknown): void {
		const targetPath = extractTargetPath(input);
		if (!targetPath || isScratchTmpPath(targetPath)) {
			// Ephemeral /tmp writes do not mutate real workspace state and must not reset loop guards.
			return;
		}
		const editsForFile = (this.editCountsByFile.get(targetPath) ?? 0) + 1;
		this.editCountsByFile.set(targetPath, editsForFile);
		this.consecutiveBlocks = 0;
		this.lastOutputDigest = null;
		this.recentOutputDigests = [];
		this.identicalOutputStreak = 0;
		this.alternatingStreak = 0;
		this.stagnantOutputArmed = false;
		this.stagnantSignature = null;
		this.boostLevel = Math.max(0, this.boostLevel - 1);
		this.mainProbeStreak = 0;
		this.probeStagnationWarned = false;

		if (editsForFile >= 12) {
			// Runaway single-file thrash (>=12 mutations without switching target): halve exact/core/shape windows.
			this.exactWindow = this.exactWindow.slice(Math.floor(this.exactWindow.length / 2));
			this.coreWindow = this.coreWindow.slice(Math.floor(this.coreWindow.length / 2));
			this.shapeWindow = this.shapeWindow.slice(Math.floor(this.shapeWindow.length / 2));
		} else if (editsForFile >= 3) {
			// Normal iterative edit-test-fix cycles (3..11 edits): clear exact/core windows so re-running
			// the verification command once right after an edit is never false-positive blocked, while
			// halving shapeWindow so parameterized thrashing stays bounded.
			this.exactWindow = [];
			this.coreWindow = [];
			this.shapeWindow = this.shapeWindow.slice(Math.floor(this.shapeWindow.length / 2));
		} else {
			this.exactWindow = [];
			this.coreWindow = [];
			this.shapeWindow = [];
		}
	}

	inspectToolCall(params: {
		toolCallId: string;
		toolName: string;
		input: unknown;
		parentToolCallId?: string;
	}): LoopCheckDecision {
		// Nested calls inside a `codemode` script are bounded by the script itself.
		if (params.parentToolCallId) {
			return { block: false, exactHits: 0, coreHits: 0, shapeHits: 0, consecutiveBlocks: 0 };
		}

		if (SWARM_RESET_TOOLS.has(params.toolName)) {
			this.consecutiveBlocks = 0;
			this.stagnantOutputArmed = false;
			this.stagnantSignature = null;
			this.mainProbeStreak = 0;
			return { block: false, exactHits: 1, coreHits: 1, shapeHits: 1, consecutiveBlocks: 0 };
		}

		// Hard stop only if the max autonomous burst ceiling already fired and the agent ignored the summary directive.
		if (this.burstHalted && (MUTATING_RESET_TOOLS.has(params.toolName) || GUARDED_PROBE_TOOLS.has(params.toolName))) {
			this.consecutiveBlocks++;
			this.blockedTotal++;
			this.circuitBreaksTotal++;
			this.burstHalted = false;
			this.boostLevel = 0;
			return {
				block: true,
				terminate: true,
				exactHits: 1,
				coreHits: 1,
				shapeHits: 1,
				consecutiveBlocks: this.consecutiveBlocks,
				reason:
					"[AI-RIG CIRCUIT BREAKER] Autonomous turn budget exhausted. " +
					"Stopping tool execution immediately.",
			};
		}

		if (MUTATING_RESET_TOOLS.has(params.toolName)) {
			const targetPath = extractTargetPath(params.input);
			const { exactKey, coreKey, shapeKey } = fingerprintToolCall(params.toolName, params.input);
			if (this.failedExactMutations.has(exactKey)) {
				return this.buildRecoveryBlockDecision({
					toolName: params.toolName,
					exactHits: 2,
					coreHits: 2,
					shapeHits: 2,
					kind: "failed_edit",
					targetPath,
					exactDup: true,
				});
			}
			const priorFails = targetPath ? (this.failedEditsByPath.get(targetPath) ?? 0) : 0;
			if (params.toolName === "edit" && targetPath && priorFails >= 2) {
				return this.buildRecoveryBlockDecision({
					toolName: params.toolName,
					exactHits: 1,
					coreHits: 1,
					shapeHits: priorFails + 1,
					kind: "failed_edit",
					targetPath,
					exactDup: false,
				});
			}
			// Defer `handleMutationTool` window/block reset until `recordToolResult` confirms `!isError`!
			this.pendingCalls.set(params.toolCallId, {
				exactKey,
				coreKey,
				shapeKey,
				stagnantSig: params.toolName,
				shapeHits: 1,
				novel: true,
				mutatedWorkspacePath: null,
				isMutation: true,
				targetPath,
			});
			return {
				block: false,
				exactHits: 1,
				coreHits: 1,
				shapeHits: 1,
				consecutiveBlocks: this.consecutiveBlocks,
			};
		}

		if (!GUARDED_PROBE_TOOLS.has(params.toolName)) {
			this.consecutiveBlocks = 0;
			this.stagnantOutputArmed = false;
			this.stagnantSignature = null;
			return { block: false, exactHits: 1, coreHits: 1, shapeHits: 1, consecutiveBlocks: 0 };
		}

		this.mainProbeStreak++;

		const { exactKey, coreKey, shapeKey } = fingerprintToolCall(params.toolName, params.input);
		const stagnantSig = extractStagnantSignature(params.toolName, params.input);
		const readTargetPath = params.toolName === "read" ? extractTargetPath(params.input) : "";
		if (readTargetPath) {
			let set = this.readKeysByPath.get(readTargetPath);
			if (!set) {
				set = new Set<string>();
				this.readKeysByPath.set(readTargetPath, set);
			}
			set.add(exactKey);
			set.add(coreKey);
			set.add(shapeKey);
		}

		const exactHits = this.countInWindow(this.exactWindow, exactKey) + 1;
		const coreHits = this.countInWindow(this.coreWindow, coreKey) + 1;
		const shapeHits = this.countInWindow(this.shapeWindow, shapeKey) + 1;

		if (this.stagnantOutputArmed) {
			// Allow a genuinely novel recovery probe (different command verb/tool and non-repeating);
			// soft-block continued retries of the stagnant command pattern.
			const sameStagnantVerb = this.stagnantSignature !== null && stagnantSig === this.stagnantSignature;
			if (!sameStagnantVerb && exactHits === 1 && coreHits === 1 && shapeHits === 1) {
				this.stagnantOutputArmed = false;
				this.stagnantSignature = null;
			} else {
				return this.buildRecoveryBlockDecision({
					toolName: params.toolName,
					exactHits,
					coreHits,
					shapeHits,
					kind: "stagnant",
				});
			}
		}

		if (exactHits >= 2 || coreHits >= 3) {
			return this.buildRecoveryBlockDecision({
				toolName: params.toolName,
				exactHits,
				coreHits,
				shapeHits,
				kind: "duplicate",
			});
		}

		if (shapeHits >= 6) {
			return this.buildRecoveryBlockDecision({
				toolName: params.toolName,
				exactHits,
				coreHits,
				shapeHits,
				kind: "shape",
			});
		}

		// Executed (non-blocked) call: record into rolling windows and reset consecutive block streak.
		this.pushWindow(this.exactWindow, exactKey, EXACT_WINDOW_SIZE);
		this.pushWindow(this.coreWindow, coreKey, EXACT_WINDOW_SIZE);
		this.pushWindow(this.shapeWindow, shapeKey, SHAPE_WINDOW_SIZE);
		this.consecutiveBlocks = 0;

		const mutatedWorkspacePath =
			(params.toolName === "bash" || params.toolName === "powershell") &&
			params.input &&
			typeof params.input === "object"
				? extractBashWorkspaceMutationPath(String((params.input as Record<string, unknown>).command ?? ""))
				: null;
		this.pendingCalls.set(params.toolCallId, {
			exactKey,
			coreKey,
			shapeKey,
			stagnantSig,
			shapeHits,
			novel: exactHits === 1 && coreHits === 1 && shapeHits === 1,
			mutatedWorkspacePath,
			targetPath: readTargetPath || undefined,
		});
		return { block: false, exactHits, coreHits, shapeHits, consecutiveBlocks: 0 };
	}

	recordToolResult(params: {
		toolCallId: string;
		toolName: string;
		rawText: string;
		isError?: boolean;
		parentToolCallId?: string;
	}): LoopResultOutcome {
		if (params.parentToolCallId) {
			return { identicalResultStreak: 0 };
		}
		if (MUTATING_RESET_TOOLS.has(params.toolName)) {
			const pending = this.pendingCalls.get(params.toolCallId);
			this.pendingCalls.delete(params.toolCallId);
			if (params.isError) {
				if (pending) {
					this.failedExactMutations.add(pending.exactKey);
					if (params.toolName === "edit" && pending.targetPath && !isScratchTmpPath(pending.targetPath)) {
						const fails = (this.failedEditsByPath.get(pending.targetPath) ?? 0) + 1;
						this.failedEditsByPath.set(pending.targetPath, fails);
						this.boostLevel = fails >= 2 ? 2 : Math.max(this.boostLevel, 1);
					} else {
						this.boostLevel = Math.max(this.boostLevel, 1);
					}
				}
				return { identicalResultStreak: this.identicalOutputStreak };
			}
			if (pending?.targetPath) {
				this.failedEditsByPath.delete(pending.targetPath);
			}
			this.failedExactMutations.clear();
			this.handleMutationTool({ path: pending?.targetPath ?? "" });
			return { identicalResultStreak: 0 };
		}
		if (!GUARDED_PROBE_TOOLS.has(params.toolName)) {
			return { identicalResultStreak: 0 };
		}
		const pending = this.pendingCalls.get(params.toolCallId);
		this.pendingCalls.delete(params.toolCallId);
		if (!pending) {
			return { identicalResultStreak: this.identicalOutputStreak };
		}
		if (params.toolName === "read" && !params.isError && pending.targetPath) {
			this.failedEditsByPath.delete(pending.targetPath);
		}

		const normalizedOut = normalizeToolOutputForHash(params.rawText);
		if (normalizedOut.length >= 24) {
			const digest = `${params.toolName}:${sha256Short(normalizedOut)}`;
			if (digest === this.lastOutputDigest) {
				this.identicalOutputStreak++;
			} else {
				this.lastOutputDigest = digest;
				this.identicalOutputStreak = 1;
			}
			this.recentOutputDigests.push(digest);
			if (this.recentOutputDigests.length > OUTPUT_RING_SIZE) {
				this.recentOutputDigests.shift();
			}
		} else {
			this.lastOutputDigest = null;
			this.identicalOutputStreak = 0;
		}

		let alternatingCycle = false;
		const ring = this.recentOutputDigests;
		const n = ring.length;
		const isPeriod2 =
			n >= 4 &&
			ring[n - 1] === ring[n - 3] &&
			ring[n - 2] === ring[n - 4] &&
			ring[n - 1] !== ring[n - 2];
		const isPeriod3 =
			n >= 6 &&
			ring[n - 1] === ring[n - 4] &&
			ring[n - 2] === ring[n - 5] &&
			ring[n - 3] === ring[n - 6] &&
			new Set(ring.slice(-3)).size > 1;
		if (isPeriod2 || isPeriod3) {
			alternatingCycle = true;
			this.alternatingStreak++;
		} else {
			this.alternatingStreak = 0;
		}

		if (this.identicalOutputStreak >= 4 || this.alternatingStreak >= 3) {
			this.boostLevel = 2;
			this.stagnantOutputArmed = true;
			this.stagnantSignature = pending.stagnantSig;
			return {
				identicalResultStreak: this.identicalOutputStreak,
				alternatingCycle,
				appendWarning:
					"\n\n[AI-RIG STAGNATION WARNING] Repeated/oscillating probes produced identical output. " +
					"Repeating this probe pattern will be blocked — switch to a genuinely different command, apply an edit/write directly, or act on confirmed findings now.",
			};
		}

		if (alternatingCycle) {
			this.boostLevel = Math.max(this.boostLevel, 1);
			return {
				identicalResultStreak: this.identicalOutputStreak,
				alternatingCycle: true,
				appendWarning:
					"\n\n[AI-RIG LOOP GUARD WARNING] Alternating probe cycle (A -> B -> A -> B) produced identical outputs. " +
					"Do NOT ping-pong between the same two probes — synthesize existing facts or switch to a genuinely different action.",
			};
		}

		if (this.identicalOutputStreak === 3) {
			this.boostLevel = Math.max(this.boostLevel, 1);
			return {
				identicalResultStreak: this.identicalOutputStreak,
				appendWarning:
					"\n\n[AI-RIG LOOP GUARD WARNING] The last 3 tool calls returned the exact same normalized output. " +
					"Do NOT run another variation of this probe — synthesize what this proves or switch strategy.",
			};
		}

		if (pending.shapeHits === 4 || pending.shapeHits === 5) {
			return {
				identicalResultStreak: this.identicalOutputStreak,
				appendWarning:
					`\n\n[AI-RIG SHAPE WARNING] ${pending.shapeHits} same-shape ${params.toolName} probes in the last ${SHAPE_WINDOW_SIZE} calls. ` +
					"Avoid repetitive manual variations (6th will be soft-blocked) — consolidate into a single bounded command/script or act on what you already have.",
			};
		}

		// One-shot stagnation notice after many read/probe calls with zero workspace edits.
		if (this.mainProbeStreak >= PROBE_STREAK_WARN_THRESHOLD && !this.probeStagnationWarned) {
			this.probeStagnationWarned = true;
			return {
				identicalResultStreak: this.identicalOutputStreak,
				appendWarning:
					`\n\n[AI-RIG PROBE STREAK NOTICE] ${this.mainProbeStreak} consecutive probe calls with zero workspace edits. ` +
					"Consolidate confirmed findings and transition to editing/implementing now unless a critical unknown remains.",
			};
		}

		// If a bash command genuinely mutated a non-/tmp workspace file and succeeded, clear stale
		// pre-mutation verification probes (capped after 3 mutations to the same file) while keeping
		// this command itself in the window so back-to-back identical re-runs stay guarded.
		if (!params.isError && pending.mutatedWorkspacePath) {
			this.handleMutationTool({ path: pending.mutatedWorkspacePath });
			this.pushWindow(this.exactWindow, pending.exactKey, EXACT_WINDOW_SIZE);
			this.pushWindow(this.coreWindow, pending.coreKey, EXACT_WINDOW_SIZE);
			this.pushWindow(this.shapeWindow, pending.shapeKey, SHAPE_WINDOW_SIZE);
			return { identicalResultStreak: 0 };
		}

		// Genuine novel probe with distinct output decays loop escalation smoothly.
		if (pending.novel && !params.isError) {
			this.consecutiveBlocks = 0;
			this.stagnantOutputArmed = false;
			this.stagnantSignature = null;
			this.boostLevel = Math.max(0, this.boostLevel - 1);
		}
		return { identicalResultStreak: this.identicalOutputStreak };
	}
}
