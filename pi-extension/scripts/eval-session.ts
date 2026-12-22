#!/usr/bin/env node
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { planContextTrash, type ProjectedMessageLike } from "../src/context_trash.ts";
import { ToolLoopGuard, normalizeBashShapeCommand } from "../src/loop_guard.ts";
import {
	defaultMaxCharsForTool,
	offloadLargeObservation,
	shouldInspectToolForOffload,
} from "../src/offload.ts";

export interface RawSessionEntry {
	type: string;
	id?: string;
	parentId?: string | null;
	timestamp?: string;
	message?: {
		role?: string;
		content?: unknown;
		usage?: {
			input?: number;
			output?: number;
			cacheRead?: number;
			cacheWrite?: number;
			reasoning?: number;
			totalTokens?: number;
		};
		stopReason?: string;
		toolCallId?: string;
		toolName?: string;
		isError?: boolean;
	};
	targetId?: string;
	replacement?: { content: unknown } | null;
	summary?: string;
	firstKeptEntryId?: string;
	tokensBefore?: number;
	customType?: string;
}

export interface SessionScore {
	file: string;
	assistant_turns: number;
	user_turns: number;
	max_burst_turns: number;
	aborts: number;
	aborts_per_100_turns: number;
	tool_calls_total: number;
	bash_calls: number;
	read_calls: number;
	edit_calls: number;
	repeated_shape_hits: number;
	repeated_shape_rate: number;
	tool_errors_total: number;
	tool_error_rate: number;
	schema_validation_errors: number;
	schema_error_rate: number;
	hallucinated_tools_dot: number;
	loop_guard_blocks: number;
	other_errors: number;
	prefix_kv_cache_hit_pct: number;
	peak_context_tokens: number;
	thinking_kb: number;
	visible_text_kb: number;
	thinking_to_text_ratio: number;
	compaction_count: number;
	mean_compaction_summary_kb: number;
	context_edit_count: number;
	context_edit_saved_kb: number;
	active_context_thinking_kb: number;
	active_context_chars_kb: number;
	swarm_calls: number;
}

const SWARM_TOOLS = new Set(["subagent", "delegate_research", "delegate_recon", "run_isolated"]);

export function extractActiveBranch(entries: RawSessionEntry[]): RawSessionEntry[] {
	if (entries.length === 0) return [];
	const byId = new Map<string, RawSessionEntry>();
	for (const e of entries) {
		if (e.id) byId.set(e.id, e);
	}
	const lastWithId = [...entries].reverse().find((e) => e.id);
	if (!lastWithId || !lastWithId.id) return entries;

	const chain: RawSessionEntry[] = [];
	const seen = new Set<string>();
	let cur: RawSessionEntry | undefined = lastWithId;
	while (cur) {
		if (cur.id) {
			if (seen.has(cur.id)) break;
			seen.add(cur.id);
		}
		chain.push(cur);
		cur = cur.parentId ? byId.get(cur.parentId) : undefined;
	}
	chain.reverse();
	return chain.length > 0 ? chain : entries;
}

function contentStats(content: unknown): { totalChars: number; thinkingChars: number; textChars: number; text: string } {
	if (typeof content === "string") {
		return { totalChars: content.length, thinkingChars: 0, textChars: content.length, text: content };
	}
	if (!Array.isArray(content)) {
		return { totalChars: 0, thinkingChars: 0, textChars: 0, text: "" };
	}
	let totalChars = 0;
	let thinkingChars = 0;
	let textChars = 0;
	const texts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") continue;
		const rec = block as Record<string, unknown>;
		if (rec.type === "thinking" && typeof rec.thinking === "string") {
			totalChars += rec.thinking.length;
			thinkingChars += rec.thinking.length;
		} else if (rec.type === "text" && typeof rec.text === "string") {
			totalChars += rec.text.length;
			textChars += rec.text.length;
			texts.push(rec.text);
		} else if (rec.type === "toolCall") {
			const serialized = JSON.stringify(rec.arguments ?? {});
			totalChars += serialized.length + String(rec.name ?? "").length;
		}
	}
	return { totalChars, thinkingChars, textChars, text: texts.join("\n") };
}

export function loadSessionEntries(filePath: string): RawSessionEntry[] {
	const raw = fs.readFileSync(filePath, "utf8");
	const entries: RawSessionEntry[] = [];
	for (const line of raw.split(/\r?\n/)) {
		const trimmed = line.trim();
		if (!trimmed) continue;
		entries.push(JSON.parse(trimmed) as RawSessionEntry);
	}
	return entries;
}

export function scoreSession(filePath: string): SessionScore {
	const allEntries = loadSessionEntries(filePath);
	const entries = extractActiveBranch(allEntries);

	let assistantTurns = 0;
	let userTurns = 0;
	let curBurst = 0;
	let maxBurstTurns = 0;
	let aborts = 0;
	let toolCallsTotal = 0;
	let bashCalls = 0;
	let readCalls = 0;
	let editCalls = 0;
	let repeatedShapeHits = 0;
	const bashShapeWindow: string[] = [];

	let toolErrorsTotal = 0;
	let schemaValidationErrors = 0;
	let hallucinatedToolsDot = 0;
	let loopGuardBlocks = 0;
	let otherErrors = 0;

	let sumInput = 0;
	let sumCacheRead = 0;
	let peakContextTokens = 0;
	let thinkingCharsTotal = 0;
	let visibleTextCharsTotal = 0;

	let compactionCount = 0;
	let compactionSummaryChars = 0;
	let contextEditCount = 0;
	let contextEditSavedChars = 0;
	let swarmCalls = 0;

	// Track projected active context respecting compaction & context_edit entries.
	const activeContents = new Map<string, { totalChars: number; thinkingChars: number }>();
	const activeOrder: Array<{ id?: string; kind: "message" | "compaction"; summaryChars?: number }> = [];

	for (const entry of entries) {
		if (entry.type === "compaction") {
			compactionCount++;
			const sumLen = typeof entry.summary === "string" ? entry.summary.length : 0;
			compactionSummaryChars += sumLen;
			if (typeof entry.tokensBefore === "number") {
				peakContextTokens = Math.max(peakContextTokens, entry.tokensBefore);
			}
			if (entry.firstKeptEntryId) {
				const keepIdx = activeOrder.findIndex((item) => item.id === entry.firstKeptEntryId);
				if (keepIdx > 0) {
					const dropped = activeOrder.splice(0, keepIdx);
					for (const d of dropped) {
						if (d.id) activeContents.delete(d.id);
					}
				}
			}
			activeOrder.unshift({ id: entry.id, kind: "compaction", summaryChars: sumLen });
			continue;
		}

		if (entry.type === "context_edit" && entry.targetId) {
			contextEditCount++;
			const prev = activeContents.get(entry.targetId);
			const nextStats = entry.replacement ? contentStats(entry.replacement.content) : { totalChars: 0, thinkingChars: 0, textChars: 0, text: "" };
			if (prev) {
				contextEditSavedChars += Math.max(0, prev.totalChars - nextStats.totalChars);
				if (entry.replacement === null) {
					activeContents.delete(entry.targetId);
				} else {
					activeContents.set(entry.targetId, { totalChars: nextStats.totalChars, thinkingChars: nextStats.thinkingChars });
				}
			}
			continue;
		}

		if (entry.type !== "message" || !entry.message) continue;
		const msg = entry.message;
		const stats = contentStats(msg.content);
		if (entry.id) {
			activeContents.set(entry.id, { totalChars: stats.totalChars, thinkingChars: stats.thinkingChars });
			activeOrder.push({ id: entry.id, kind: "message" });
		}

		if (msg.role === "user") {
			userTurns++;
			curBurst = 0;
			bashShapeWindow.length = 0;
			continue;
		}

		if (msg.role === "assistant") {
			assistantTurns++;
			curBurst++;
			maxBurstTurns = Math.max(maxBurstTurns, curBurst);
			if (msg.stopReason === "aborted") aborts++;

			thinkingCharsTotal += stats.thinkingChars;
			visibleTextCharsTotal += stats.textChars;

			if (msg.usage) {
				const inp = msg.usage.input ?? 0;
				const cr = msg.usage.cacheRead ?? 0;
				if (inp + cr > 0) {
					sumInput += inp;
					sumCacheRead += cr;
				}
				const totalTok = msg.usage.totalTokens ?? (inp + cr + (msg.usage.cacheWrite ?? 0) + (msg.usage.output ?? 0));
				peakContextTokens = Math.max(peakContextTokens, totalTok);
			}

			if (Array.isArray(msg.content)) {
				for (const block of msg.content) {
					if (!block || typeof block !== "object") continue;
					const rec = block as Record<string, unknown>;
					if (rec.type !== "toolCall") continue;
					toolCallsTotal++;
					const name = String(rec.name ?? "");
					if (SWARM_TOOLS.has(name)) swarmCalls++;
					if (name === "read") readCalls++;
					if (name === "edit") editCalls++;
					if (name === "bash" || name === "powershell") {
						bashCalls++;
						const args = (rec.arguments ?? {}) as Record<string, unknown>;
						const shape = `${name}:${normalizeBashShapeCommand(String(args.command ?? ""))}`;
						if (bashShapeWindow.includes(shape)) {
							repeatedShapeHits++;
						}
						bashShapeWindow.push(shape);
						if (bashShapeWindow.length > 12) bashShapeWindow.shift();
					}
				}
			}
			continue;
		}

		if (msg.role === "toolResult" && msg.isError) {
			toolErrorsTotal++;
			const tName = msg.toolName ?? "";
			if (stats.text.includes("Validation failed for tool")) {
				schemaValidationErrors++;
			}
			if (tName.startsWith("tools.") || /\bTool\s+tools\./i.test(stats.text)) {
				hallucinatedToolsDot++;
			} else if (
				stats.text.includes("[AI-RIG LOOP GUARD") ||
				stats.text.includes("[AI-RIG CIRCUIT BREAKER")
			) {
				loopGuardBlocks++;
			} else {
				otherErrors++;
			}
		}
	}

	let activeThinkingChars = 0;
	let activeTotalChars = 0;
	for (const item of activeOrder) {
		if (item.kind === "compaction") {
			activeTotalChars += item.summaryChars ?? 0;
		} else if (item.id) {
			const st = activeContents.get(item.id);
			if (st) {
				activeThinkingChars += st.thinkingChars;
				activeTotalChars += st.totalChars;
			}
		}
	}

	const denomCache = sumInput + sumCacheRead;
	return {
		file: path.basename(filePath),
		assistant_turns: assistantTurns,
		user_turns: userTurns,
		max_burst_turns: maxBurstTurns,
		aborts,
		aborts_per_100_turns: assistantTurns > 0 ? Number(((aborts / assistantTurns) * 100).toFixed(2)) : 0,
		tool_calls_total: toolCallsTotal,
		bash_calls: bashCalls,
		read_calls: readCalls,
		edit_calls: editCalls,
		repeated_shape_hits: repeatedShapeHits,
		repeated_shape_rate: bashCalls > 0 ? Number(((repeatedShapeHits / bashCalls) * 100).toFixed(2)) : 0,
		tool_errors_total: toolErrorsTotal,
		tool_error_rate: toolCallsTotal > 0 ? Number(((toolErrorsTotal / toolCallsTotal) * 100).toFixed(2)) : 0,
		schema_validation_errors: schemaValidationErrors,
		schema_error_rate: toolCallsTotal > 0 ? Number(((schemaValidationErrors / toolCallsTotal) * 100).toFixed(2)) : 0,
		hallucinated_tools_dot: hallucinatedToolsDot,
		loop_guard_blocks: loopGuardBlocks,
		other_errors: otherErrors,
		prefix_kv_cache_hit_pct: denomCache > 0 ? Number(((sumCacheRead / denomCache) * 100).toFixed(2)) : 0,
		peak_context_tokens: peakContextTokens,
		thinking_kb: Number((thinkingCharsTotal / 1024).toFixed(1)),
		visible_text_kb: Number((visibleTextCharsTotal / 1024).toFixed(1)),
		thinking_to_text_ratio: visibleTextCharsTotal > 0 ? Number((thinkingCharsTotal / visibleTextCharsTotal).toFixed(2)) : 0,
		compaction_count: compactionCount,
		mean_compaction_summary_kb: compactionCount > 0 ? Number((compactionSummaryChars / compactionCount / 1024).toFixed(2)) : 0,
		context_edit_count: contextEditCount,
		context_edit_saved_kb: Number((contextEditSavedChars / 1024).toFixed(1)),
		active_context_thinking_kb: Number((activeThinkingChars / 1024).toFixed(1)),
		active_context_chars_kb: Number((activeTotalChars / 1024).toFixed(1)),
		swarm_calls: swarmCalls,
	};
}

export interface ReplayReport {
	file: string;
	turns_total: number;
	max_raw_burst: number;
	first_checkpoint_turn: number | null;
	first_halt_turn: number | null;
	burst_halts_total: number;
	loop_blocks_total: number;
	circuit_breakers_total: number;
	shape_warnings: number;
	cycle_warnings: number;
	swarm_nudges_triggered: number;
	sequential_read_false_positives: number;
	offloaded_count: number;
	offloaded_saved_kb: number;
	trash_epochs: number;
	trashed_entries: number;
	trashed_saved_kb: number;
	blocked_samples: Array<{ turn: number; tool: string; command: string; reason: string }>;
}

export function replaySession(filePath: string): ReplayReport {
	const entries = extractActiveBranch(loadSessionEntries(filePath));
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-airig-replay-"));
	try {
		const guard = new ToolLoopGuard();
		const loopGuardResetOnCompact = () => guard.onContextCompact();
		const projected: ProjectedMessageLike[] = [];
		const entryIdxById = new Map<string, number>();

		let turnsTotal = 0;
		let curBurst = 0;
		let maxRawBurst = 0;
		let firstCheckpointTurn: number | null = null;
		let firstHaltTurn: number | null = null;
		let burstHaltsTotal = 0;
		let loopBlocksTotal = 0;
		let circuitBreakersTotal = 0;
		let shapeWarnings = 0;
		let cycleWarnings = 0;
		let swarmNudgesTriggered = 0;
		let seqReadFalsePositives = 0;
		let offloadedCount = 0;
		let offloadedSavedChars = 0;
		let trashEpochs = 0;
		let trashedEntries = 0;
		let trashedSavedChars = 0;
		let lastCtxTokens = 0;
		const lastReadMetaByFile = new Map<string, { offset?: number; limit?: number }>();
		const blockedSamples: ReplayReport["blocked_samples"] = [];

		let idx = 0;
		while (idx < entries.length) {
			const e = entries[idx];
			if (e.type === "compaction") {
				loopGuardResetOnCompact();
				if (e.firstKeptEntryId) {
					const keepPos = entryIdxById.get(e.firstKeptEntryId);
					if (keepPos !== undefined && keepPos > 0) {
						projected.splice(0, keepPos);
						entryIdxById.clear();
						projected.forEach((p, i) => {
							if (p.sourceEntry?.id) entryIdxById.set(p.sourceEntry.id, i);
						});
					}
				}
				idx++;
				continue;
			}
			if (e.type !== "message" || !e.message) {
				idx++;
				continue;
			}
			const msg = e.message;
			if (msg.role === "user") {
				guard.onNewAgentRun();
				curBurst = 0;
				const pItem: ProjectedMessageLike = { sourceEntry: { id: e.id ?? `u_${idx}` }, messages: [msg as Record<string, unknown>] };
				entryIdxById.set(pItem.sourceEntry!.id!, projected.length);
				projected.push(pItem);
				idx++;
				continue;
			}

			if (msg.role === "assistant") {
				turnsTotal++;
				curBurst++;
				maxRawBurst = Math.max(maxRawBurst, curBurst);
				if (msg.usage) {
					const tot = msg.usage.totalTokens ?? ((msg.usage.input ?? 0) + (msg.usage.cacheRead ?? 0));
					lastCtxTokens = tot;
				}
				const asstId = e.id ?? `a_${idx}`;
				const pAsst: ProjectedMessageLike = { sourceEntry: { id: asstId }, messages: [msg as Record<string, unknown>] };
				entryIdxById.set(asstId, projected.length);
				projected.push(pAsst);

				const calls: Array<{ id: string; name: string; input: unknown }> = [];
				if (Array.isArray(msg.content)) {
					for (const b of msg.content) {
						if (!b || typeof b !== "object") continue;
						const rec = b as Record<string, unknown>;
						if (rec.type !== "toolCall") continue;
						calls.push({
							id: String(rec.id ?? `tc_${idx}_${calls.length}`),
							name: String(rec.name ?? ""),
							input: rec.arguments ?? {},
						});
					}
				}

				for (const tc of calls) {
					let isSequentialPagingRead = false;
					if (tc.name === "read" && tc.input && typeof tc.input === "object") {
						const argsObj = tc.input as Record<string, unknown>;
						const fp = String(argsObj.path ?? argsObj.file_path ?? "");
						const prevMeta = lastReadMetaByFile.get(fp);
						if (
							fp &&
							prevMeta &&
							typeof argsObj.offset === "number" &&
							argsObj.offset !== prevMeta.offset
						) {
							isSequentialPagingRead = true;
						}
						if (fp) {
							lastReadMetaByFile.set(fp, {
								offset: typeof argsObj.offset === "number" ? argsObj.offset : undefined,
								limit: typeof argsObj.limit === "number" ? argsObj.limit : undefined,
							});
						}
					}

					const dec = guard.inspectToolCall({
						toolCallId: tc.id,
						toolName: tc.name,
						input: tc.input,
					});
					if (dec.block) {
						loopBlocksTotal++;
						if (dec.terminate) circuitBreakersTotal++;
						if (isSequentialPagingRead) seqReadFalsePositives++;
						if (blockedSamples.length < 10) {
							const rawCmd =
								tc.input && typeof tc.input === "object" && "command" in tc.input
									? String((tc.input as Record<string, unknown>).command)
									: JSON.stringify(tc.input);
							blockedSamples.push({
								turn: turnsTotal,
								tool: tc.name,
								command: rawCmd.replace(/\s+/g, " ").slice(0, 90),
								reason: (dec.reason ?? "").slice(0, 90),
							});
						}
					}
				}

				// Consume paired toolResult entries belonging to this assistant turn
				let j = idx + 1;
				let hadToolResults = false;
				while (j < entries.length && entries[j].type === "message" && entries[j].message?.role === "toolResult") {
					hadToolResults = true;
					const re = entries[j];
					const rmsg = re.message!;
					const resStats = contentStats(rmsg.content);
					const tcId = String(rmsg.toolCallId ?? "");
					const tName = String(rmsg.toolName ?? "unknown");
					const outcome = guard.recordToolResult({
						toolCallId: tcId,
						toolName: tName,
						rawText: resStats.text,
						isError: Boolean(rmsg.isError),
					});
					if (outcome.alternatingCycle) cycleWarnings++;
					if (outcome.appendWarning?.includes("SHAPE WARNING")) shapeWarnings++;
					if (guard.consumeProbeEscalationHint()) swarmNudgesTriggered++;

					let projectedText = resStats.text;
					if (shouldInspectToolForOffload(tName)) {
						const off = offloadLargeObservation(resStats.text, {
							cwd: tmpDir,
							toolName: tName,
							toolCallId: tcId || `r_${j}`,
							maxChars: defaultMaxCharsForTool(tName),
						});
						if (off.offloaded) {
							offloadedCount++;
							offloadedSavedChars += Math.max(0, resStats.text.length - off.text.length);
							projectedText = off.text;
						}
					}
					const resId = re.id ?? `r_${j}`;
					const pRes: ProjectedMessageLike = {
						sourceEntry: { id: resId },
						messages: [
							{
								role: "toolResult",
								toolCallId: tcId,
								toolName: tName,
								isError: Boolean(rmsg.isError),
								content: [{ type: "text", text: projectedText }],
							},
						],
					};
					entryIdxById.set(resId, projected.length);
					projected.push(pRes);
					j++;
				}

				const burst = guard.recordTurnEnd();
				if (hadToolResults) {
					if (burst.shouldCheckpoint && firstCheckpointTurn === null) {
						firstCheckpointTurn = turnsTotal;
					}
					if (burst.shouldHalt) {
						burstHaltsTotal++;
						if (firstHaltTurn === null) firstHaltTurn = turnsTotal;
					}
					const trashPlan = planContextTrash(projected, {
						trigger: "turn_end",
						contextTokens: lastCtxTokens,
					});
					if (trashPlan.shouldApply && trashPlan.edits.length > 0) {
						trashEpochs++;
						trashedEntries += trashPlan.edits.length;
						trashedSavedChars += trashPlan.totalReclaimableChars;
						const trashedPaths = trashPlan.candidates.map((c) => c.filePath).filter((p): p is string => Boolean(p));
						if (trashedPaths.length > 0) guard.forgetReadPaths(trashedPaths);
						for (const ed of trashPlan.edits) {
							const pPos = entryIdxById.get(ed.targetId);
							if (pPos !== undefined && projected[pPos]?.messages?.[0]) {
								projected[pPos].messages![0].content = ed.replacement.content;
							}
						}
					}
				}
				idx = j;
				continue;
			}
			idx++;
		}

		return {
			file: path.basename(filePath),
			turns_total: turnsTotal,
			max_raw_burst: maxRawBurst,
			first_checkpoint_turn: firstCheckpointTurn,
			first_halt_turn: firstHaltTurn,
			burst_halts_total: burstHaltsTotal,
			loop_blocks_total: loopBlocksTotal,
			circuit_breakers_total: circuitBreakersTotal,
			shape_warnings: shapeWarnings,
			cycle_warnings: cycleWarnings,
			swarm_nudges_triggered: swarmNudgesTriggered,
			sequential_read_false_positives: seqReadFalsePositives,
			offloaded_count: offloadedCount,
			offloaded_saved_kb: Number((offloadedSavedChars / 1024).toFixed(1)),
			trash_epochs: trashEpochs,
			trashed_entries: trashedEntries,
			trashed_saved_kb: Number((trashedSavedChars / 1024).toFixed(1)),
			blocked_samples: blockedSamples,
		};
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
}

function printScoreTable(scores: SessionScore[]): void {
	const keys = Object.keys(scores[0] ?? {}) as Array<keyof SessionScore>;
	const header = ["Metric", ...scores.map((s) => s.file.slice(0, 32))];
	console.log(`| ${header.join(" | ")} |`);
	console.log(`| ${header.map(() => "---").join(" | ")} |`);
	for (const k of keys) {
		if (k === "file") continue;
		const row = [String(k), ...scores.map((s) => String(s[k]))];
		console.log(`| ${row.join(" | ")} |`);
	}
}

function printReplayTable(reports: ReplayReport[]): void {
	const keys = (Object.keys(reports[0] ?? {}) as Array<keyof ReplayReport>).filter(
		(k) => k !== "file" && k !== "blocked_samples",
	);
	const header = ["Replay Metric", ...reports.map((r) => r.file.slice(0, 32))];
	console.log(`| ${header.join(" | ")} |`);
	console.log(`| ${header.map(() => "---").join(" | ")} |`);
	for (const k of keys) {
		const row = [String(k), ...reports.map((r) => String(r[k]))];
		console.log(`| ${row.join(" | ")} |`);
	}
	for (const r of reports) {
		if (r.blocked_samples.length > 0) {
			console.log(`\nBlocked samples (${r.file}):`);
			for (const b of r.blocked_samples) {
				console.log(`  - turn=${b.turn} ${b.tool}: ${b.command} -> ${b.reason}`);
			}
		}
	}
}

async function main(): Promise<void> {
	const args = process.argv.slice(2);
	if (args.length === 0 || args.includes("--help") || args.includes("-h")) {
		console.log("Usage: eval-session.ts [--score | --replay] <sessionA.jsonl> [sessionB.jsonl ...] [--json]");
		process.exit(0);
	}
	const wantJson = args.includes("--json");
	const scoreIdx = args.indexOf("--score");
	const replayIdx = args.indexOf("--replay");

	if (scoreIdx >= 0) {
		const paths = args.filter((a, i) => !a.startsWith("--") && i > scoreIdx);
		if (paths.length === 0) process.exit(1);
		const scores = paths.map((p) => scoreSession(p));
		if (wantJson) console.log(JSON.stringify(scores, null, 2));
		else printScoreTable(scores);
		return;
	}

	if (replayIdx >= 0) {
		const paths = args.filter((a, i) => !a.startsWith("--") && i > replayIdx);
		if (paths.length === 0) process.exit(1);
		const reports = paths.map((p) => replaySession(p));
		if (wantJson) console.log(JSON.stringify(reports, null, 2));
		else printReplayTable(reports);
		return;
	}

	console.error("Unsupported arguments. Use --score or --replay <session.jsonl>.");
	process.exit(1);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname);
if (isMain) {
	void main();
}
