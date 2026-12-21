import * as crypto from "node:crypto";

export interface LoopCheckDecision {
	block: boolean;
	terminate?: boolean;
	reason?: string;
	exactHits: number;
	coreHits: number;
	shapeHits?: number;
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
const SHAPE_WINDOW_SIZE = 12;
const OUTPUT_RING_SIZE = 6;
const PROBE_STREAK_WARN_THRESHOLD = 18;
export const DEFAULT_MAX_BURST_TURNS = 30;
export const DEFAULT_CHECKPOINT_TURNS = 20;

/**
 * Applies bounded anti-loop sampling nudges when ToolLoopGuard detects active repetition.
 * Keeps `frequency_penalty` strictly <= 0.08 so common English words and punctuation are
 * never starved over the rolling penalty window.
 */
export function applyAntiLoopSamplingBoost(payload: Record<string, unknown>, boost: number): void {
	if (boost <= 0) return;
	const curTemp = typeof payload.temperature === "number" ? payload.temperature : 0.4;
	const curMinP = typeof payload.min_p === "number" ? payload.min_p : 0.05;
	const curPres = typeof payload.presence_penalty === "number" ? payload.presence_penalty : 0.2;
	const curFreq = typeof payload.frequency_penalty === "number" ? payload.frequency_penalty : 0.0;
	const curRep = typeof payload.repetition_penalty === "number" ? payload.repetition_penalty : 1.0;

	payload.temperature = Math.max(curTemp, boost >= 2 ? 0.65 : 0.55);
	payload.min_p = Math.max(curMinP, boost >= 2 ? 0.06 : 0.05);
	payload.presence_penalty = Math.max(curPres, boost >= 2 ? 0.55 : 0.4);
	payload.frequency_penalty = Math.max(curFreq, boost >= 2 ? 0.08 : 0.04);
	payload.repetition_penalty = Math.max(curRep, boost >= 2 ? 1.05 : 1.03);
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
	private exactCounts = new Map<string, number>();
	private coreCounts = new Map<string, number>();
	private shapeWindow: string[] = [];
	private readKeysByPath = new Map<string, Set<string>>();
	private editCountsByFile = new Map<string, number>();
	private pendingCalls = new Map<
		string,
		{ exactKey: string; coreKey: string; shapeKey: string; shapeHits: number; novel: boolean }
	>();
	private consecutiveBlocks = 0;
	private lastOutputDigest: string | null = null;
	private recentOutputDigests: string[] = [];
	private identicalOutputStreak = 0;
	private alternatingStreak = 0;
	private forceTerminateNextProbe = false;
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
		this.exactCounts.clear();
		this.coreCounts.clear();
		this.shapeWindow = [];
		this.readKeysByPath.clear();
		this.editCountsByFile.clear();
		this.pendingCalls.clear();
		this.consecutiveBlocks = 0;
		this.lastOutputDigest = null;
		this.recentOutputDigests = [];
		this.identicalOutputStreak = 0;
		this.alternatingStreak = 0;
		this.forceTerminateNextProbe = false;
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
	 * Arms deterministic termination if the model tries another tool call after hitting maxBurstTurns.
	 * Resets sampling boost to 0 so the final summary turn uses clean, coherent default sampling.
	 */
	armBurstHalt(): void {
		this.forceTerminateNextProbe = true;
		this.boostLevel = 0;
	}

	/** Clears duplicate tracking for reads that were trashed from context so re-reading stays permitted. */
	forgetReadPaths(paths: string[]): void {
		for (const p of paths) {
			const keys = this.readKeysByPath.get(p);
			if (!keys) continue;
			for (const k of keys) {
				this.exactCounts.delete(k);
				this.coreCounts.delete(k);
				this.shapeWindow = this.shapeWindow.filter((sk) => sk !== k);
			}
			this.readKeysByPath.delete(p);
		}
	}

	/** Clears prior probe fingerprints at compaction boundaries since old outputs left active context. */
	onContextCompact(): void {
		this.exactCounts.clear();
		this.coreCounts.clear();
		this.shapeWindow = [];
		this.readKeysByPath.clear();
		this.consecutiveBlocks = 0;
		this.lastOutputDigest = null;
		this.recentOutputDigests = [];
		this.identicalOutputStreak = 0;
		this.alternatingStreak = 0;
		this.forceTerminateNextProbe = false;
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

	private halveMapCounts(counts: Map<string, number>): void {
		for (const [k, v] of counts.entries()) {
			const next = Math.floor(v / 2);
			if (next <= 0) {
				counts.delete(k);
			} else {
				counts.set(k, next);
			}
		}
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
		this.forceTerminateNextProbe = false;
		this.boostLevel = Math.max(0, this.boostLevel - 1);
		this.mainProbeStreak = 0;
		this.probeStagnationWarned = false;

		if (editsForFile >= 3) {
			// Prevent tight edit-test-edit thrashing on the same file from wiping loop memory completely.
			this.halveMapCounts(this.exactCounts);
			this.halveMapCounts(this.coreCounts);
			const keepFrom = Math.floor(this.shapeWindow.length / 2);
			this.shapeWindow = this.shapeWindow.slice(keepFrom);
		} else {
			this.exactCounts.clear();
			this.coreCounts.clear();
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
			return { block: false, exactHits: 0, coreHits: 0, shapeHits: 0 };
		}

		if (SWARM_RESET_TOOLS.has(params.toolName)) {
			this.consecutiveBlocks = 0;
			this.mainProbeStreak = 0;
			return { block: false, exactHits: 1, coreHits: 1, shapeHits: 1 };
		}

		if (MUTATING_RESET_TOOLS.has(params.toolName)) {
			this.handleMutationTool(params.input);
			return { block: false, exactHits: 1, coreHits: 1, shapeHits: 1 };
		}

		if (!GUARDED_PROBE_TOOLS.has(params.toolName)) {
			this.consecutiveBlocks = 0;
			return { block: false, exactHits: 1, coreHits: 1, shapeHits: 1 };
		}

		this.mainProbeStreak++;

		const { exactKey, coreKey, shapeKey } = fingerprintToolCall(params.toolName, params.input);
		if (params.toolName === "read") {
			const fp = extractTargetPath(params.input);
			if (fp) {
				let set = this.readKeysByPath.get(fp);
				if (!set) {
					set = new Set<string>();
					this.readKeysByPath.set(fp, set);
				}
				set.add(exactKey);
				set.add(coreKey);
				set.add(shapeKey);
			}
		}
		const exactHits = (this.exactCounts.get(exactKey) ?? 0) + 1;
		const coreHits = (this.coreCounts.get(coreKey) ?? 0) + 1;
		this.exactCounts.set(exactKey, exactHits);
		this.coreCounts.set(coreKey, coreHits);

		this.shapeWindow.push(shapeKey);
		if (this.shapeWindow.length > SHAPE_WINDOW_SIZE) {
			this.shapeWindow.shift();
		}
		let shapeHits = 0;
		for (const k of this.shapeWindow) {
			if (k === shapeKey) shapeHits++;
		}

		if (
			this.forceTerminateNextProbe ||
			exactHits >= 3 ||
			coreHits >= 4 ||
			shapeHits >= 8 ||
			(exactHits >= 2 && this.consecutiveBlocks >= 1)
		) {
			this.consecutiveBlocks++;
			this.boostLevel = 2;
			this.blockedTotal++;
			this.circuitBreaksTotal++;
			this.forceTerminateNextProbe = false;
			return {
				block: true,
				terminate: true,
				exactHits,
				coreHits,
				shapeHits,
				reason:
					"[AI-RIG CIRCUIT BREAKER] Halted runaway tool loop (repeated exact or same-shape probes without progress). " +
					"Stopping turn immediately to protect context window — summarize confirmed facts and exact blocker for the user.",
			};
		}

		if (exactHits === 2 || coreHits === 3) {
			this.consecutiveBlocks++;
			this.boostLevel = Math.max(this.boostLevel, 1);
			this.blockedTotal++;
			return {
				block: true,
				terminate: false,
				exactHits,
				coreHits,
				shapeHits,
				reason:
					"[AI-RIG LOOP GUARD] Blocked duplicate tool call: you already ran this exact probe in the current run and its output is in context above. " +
					"Do NOT re-run the same command or minor variations. Synthesize existing evidence, read a different target, or apply an edit directly.",
			};
		}

		if (shapeHits >= 6) {
			this.consecutiveBlocks++;
			this.boostLevel = Math.max(this.boostLevel, 1);
			this.blockedTotal++;
			return {
				block: true,
				terminate: false,
				exactHits,
				coreHits,
				shapeHits,
				reason:
					`[AI-RIG LOOP GUARD] Blocked ${shapeHits}th same-shape ${params.toolName} probe in the last ${SHAPE_WINDOW_SIZE} probes. ` +
					"Stop iterating variations manually — consolidate into one bounded command/script, synthesize confirmed findings, or mutate code directly.",
			};
		}

		this.pendingCalls.set(params.toolCallId, {
			exactKey,
			coreKey,
			shapeKey,
			shapeHits,
			novel: exactHits === 1 && coreHits === 1 && shapeHits === 1,
		});
		return { block: false, exactHits, coreHits, shapeHits };
	}

	recordToolResult(params: {
		toolCallId: string;
		toolName: string;
		rawText: string;
		isError?: boolean;
		parentToolCallId?: string;
	}): LoopResultOutcome {
		if (params.parentToolCallId || !GUARDED_PROBE_TOOLS.has(params.toolName)) {
			return { identicalResultStreak: 0 };
		}
		const pending = this.pendingCalls.get(params.toolCallId);
		this.pendingCalls.delete(params.toolCallId);
		if (!pending) {
			return { identicalResultStreak: this.identicalOutputStreak };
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
			this.forceTerminateNextProbe = true;
			return {
				identicalResultStreak: this.identicalOutputStreak,
				alternatingCycle,
				appendWarning:
					"\n\n[AI-RIG CIRCUIT BREAKER WARNING] Repeated/oscillating probes produced identical output. " +
					"Any further redundant probe will terminate the turn — stop probing and report findings or change strategy now.",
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
					"Avoid repetitive manual variations (6th will be blocked) — consolidate into a single bounded command/script or act on what you already have.",
			};
		}

		// One-shot stagnation notice after many read/probe calls with zero workspace edits.
		if (this.mainProbeStreak >= PROBE_STREAK_WARN_THRESHOLD && !this.probeStagnationWarned) {
			this.probeStagnationWarned = true;
			return {
				identicalResultStreak: this.identicalOutputStreak,
				appendWarning:
					`\n\n[AI-RIG PROBE STREAK WARNING] ${this.mainProbeStreak} consecutive probe calls with zero workspace edits. ` +
					"Stop iterative probing; synthesize confirmed findings and either apply a concrete edit or report the exact blocker concisely.",
			};
		}

		// Genuine novel probe with distinct output decays loop escalation smoothly.
		if (pending.novel && !params.isError) {
			this.consecutiveBlocks = 0;
			this.boostLevel = Math.max(0, this.boostLevel - 1);
		}
		return { identicalResultStreak: this.identicalOutputStreak };
	}
}
