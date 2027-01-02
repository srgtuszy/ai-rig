import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type JsonObject, type Usage, uuidv7 } from "@earendil-works/pi-ai";
import type {
	BoundaryResult,
	ExtensionAPI,
	ExtensionCommandContext,
	SessionBoundaryDraft,
	SessionEntry,
	ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import { BorderedLoader, convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { scoreSession } from "../scripts/eval-session.ts";
import {
	appendDeterministicLedgerBlocks,
	boundConversationForCompaction,
	buildCompactionPrompts,
	deduplicateLoopMessages,
	extractDeterministicLedger,
	persistContinuityBrief,
	stripThinkingFromMessages,
} from "../src/compaction.ts";
import {
	planContextTrash,
	type ProjectedMessageLike,
	resolveLiveContextTrashPolicy,
	shouldTriggerProactiveCompact,
} from "../src/context_trash.ts";
import {
	DEFAULT_SUBAGENT_MAX_BURST_TURNS,
	MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE,
	ToolLoopGuard,
	applyAntiLoopSamplingBoost,
	deduplicateCrossTurnReasoning,
	sanitizeReasoningText,
} from "../src/loop_guard.ts";
import { processLargeObservation, shouldInspectToolForOffload } from "../src/offload.ts";
import { readWorkingState, registerWorkingStateTool } from "../src/state_ledger.ts";
import {
	filterIrrelevantTools,
	findAiRigRepoRoot,
	registerAiRigIntelTools,
} from "../src/rig_intel_tools.ts";
import { registerAiRigSubagentTool, type SubagentDetails } from "../src/subagent.ts";
import { registerUnifiedWorkspaceAndWebTools } from "../src/unified_tools.ts";
import {
	completeOneShotSummary,
	AIRIG_TOKENS_PER_KV_PAGE,
	isPrivateOrLoopbackUrl,
	loadAiRigModel,
	pollAiRigTelemetry,
	releaseAiRigSession,
	stripReasoningScratchpads,
} from "../src/telemetry.ts";

const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BUILTIN_AGENTS_DIR = path.join(PACKAGE_ROOT, "agents");
const SWARM_TOOL_NAMES = new Set(["subagent", "delegate_research", "delegate_recon", "run_isolated"]);
const MAX_AUTO_COMPACT_RESUMES = 32;
const MAX_EMPTY_TURN_RESUMES = 2;
const MAX_CIRCUIT_BREAK_RESUMES = 1;

const STATIC_PROMPT_GUIDELINES: readonly string[] = [
	"Operate like a ruthless staff engineer: verify every symbol, path, and claim against live files, git history, or tool output before acting.",
	"Execute multi-step tasks autonomously end-to-end: continue calling tools across turns to implement, test, debug, and verify until the requested outcome is complete or genuinely blocked on missing external credentials or destructive confirmation.",
	"Check <available_skills> before starting work (including auto-learned `airig-learned-*` repo playbooks). Read matching SKILL.md on your first turn and follow it.",
	"Read target files before calling `edit`, use structured `edit` instead of `bash` text patching, batch independent reads, and run real build or test verification before reporting completion.",
	"On any tool or compiler error, diagnose the root cause once and pivot immediately. Never repeat identical failing commands or guess blind fixes.",
	"Keep <think> terse and execution-focused. Write user-facing prose in ASD-STE100 Simplified Technical English: active voice, simple tense, short sentences (<=20-25 words), explicit subjects and verbs, and lists for 3+ items.",
];

const HANDOFF_SYSTEM_PROMPT = [
	"You are a precision context-transfer assistant for an autonomous software engineering agent.",
	"Output ONLY a self-contained Markdown prompt for the new thread with:",
	"1. ## Context & Decisions (exact findings, constraints, rejected dead ends)",
	"2. ## Active Files & Technical Artifacts (exact paths, symbols, ports, tmux/server state)",
	"3. ## Task (clear, actionable objective based on the user's goal).",
].join(" ");

function entryToMessage(entry: SessionEntry): AgentMessage | undefined {
	if (entry.type === "message") return entry.message;
	if (entry.type === "compaction") {
		return {
			role: "compactionSummary",
			summary: entry.summary,
			tokensBefore: entry.tokensBefore,
			timestamp: new Date(entry.timestamp).getTime(),
		};
	}
	return undefined;
}

function getActiveBranchMessages(branch: SessionEntry[]): { messages: AgentMessage[]; lastCompactionDetails?: unknown } {
	let compactionIndex = -1;
	for (let i = branch.length - 1; i >= 0; i--) {
		if (branch[i].type === "compaction") {
			compactionIndex = i;
			break;
		}
	}
	if (compactionIndex < 0) {
		return {
			messages: branch.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		};
	}
	const compaction = branch[compactionIndex];
	if (compaction.type !== "compaction") {
		return {
			messages: branch.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		};
	}
	const firstKeptIndex = branch.findIndex((e) => e.id === compaction.firstKeptEntryId);
	const sliced = [
		compaction,
		...(firstKeptIndex >= 0 ? branch.slice(firstKeptIndex, compactionIndex) : []),
		...branch.slice(compactionIndex + 1),
	];
	return {
		messages: sliced.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		lastCompactionDetails: compaction.details,
	};
}

async function canUseAiRigOneShot(baseUrl?: string, headers?: Record<string, string>): Promise<boolean> {
	if (!baseUrl || !baseUrl.trim()) return false;
	if (isPrivateOrLoopbackUrl(baseUrl)) return true;
	const tel = await pollAiRigTelemetry({ baseUrl, timeoutMs: 800, headers });
	return tel.isAiRig;
}

export default function (pi: ExtensionAPI) {
	const isSubagent = process.env.PI_AIRIG_SUBAGENT === "1";
	const loopGuard = new ToolLoopGuard();
	const stats = {
		offloadedCount: 0,
		offloadedCharsSaved: 0,
		trashedCount: 0,
		trashedCharsSaved: 0,
		trashEpochs: 0,
		swarmCalls: 0,
		parallelSwarmBatches: 0,
		compactions: 0,
		compactInFlight: false,
		autoCompactResumes: 0,
		emptyTurnResumes: 0,
		circuitBreakResumes: 0,
		totalTurnsObserved: 0,
		lastAutoCompactTurn: -100,
		pendingForceTrash: false,
		lastInputTokens: 0,
		lastCacheReadTokens: 0,
		lastTotalPromptTokens: 0,
	};

	// 0. Hot-refresh `models.json` on `/reload` so contextWindow, samplingParams,
	//    and compat flags take effect without requiring a full TUI exit, while preserving
	//    the active thinking level (never clobbering `--thinking <level>` on startup).
	if (!isSubagent) {
		pi.on("session_start", async (event, ctx) => {
			loopGuard.reset();
			stats.compactInFlight = false;
			stats.autoCompactResumes = 0;
			stats.emptyTurnResumes = 0;
			stats.circuitBreakResumes = 0;
			if (event.reason !== "reload") return;
			try {
				const prevThinking = pi.getThinkingLevel();
				await ctx.modelRegistry.refresh();
				if (ctx.model) {
					const fresh = ctx.modelRegistry.find(ctx.model.provider, ctx.model.id);
					if (fresh) {
						await pi.setModel(fresh).catch(() => false);
						if (pi.getThinkingLevel() !== prevThinking) {
							pi.setThinkingLevel(prevThinking);
						}
					}
				}
			} catch {
				// Best-effort models.json refresh
			}
		});
	}

	// 1. Reset per-run loop guard, prune dead repo-irrelevant tools statically at Turn 0,
	//    and attach static, prefix-invariant skill & ASD-STE100 guidelines
	pi.on("before_agent_start", (event, ctx) => {
		const evRec = event as unknown as Record<string, unknown>;
		const evMsgs = Array.isArray(evRec.messages) ? evRec.messages : [];
		const lastEvMsg = evMsgs.length > 0 ? (evMsgs[evMsgs.length - 1] as Record<string, unknown>) : undefined;
		const isCircuitRecovery = lastEvMsg?.customType === "airig-circuit-recovery";
		if (!isCircuitRecovery) {
			loopGuard.onNewAgentRun();
			const { messages: branchMsgs } = getActiveBranchMessages(ctx.sessionManager.getBranch());
			if (branchMsgs.length > 0) {
				loopGuard.seedFromBranchMessages(branchMsgs);
			}
		}
		const opts = event.systemPromptOptions;
		if (opts) {
			if (Array.isArray(opts.selectedTools)) {
				const filtered = filterIrrelevantTools(opts.selectedTools, {
					inAiRigRepo: findAiRigRepoRoot(ctx.cwd) !== null,
				});
				if (filtered.length !== opts.selectedTools.length) {
					opts.selectedTools.splice(0, opts.selectedTools.length, ...filtered);
				}
			}
			if (Array.isArray(opts.promptGuidelines)) {
				for (const line of STATIC_PROMPT_GUIDELINES) {
					if (!opts.promptGuidelines.includes(line)) {
						opts.promptGuidelines.push(line);
					}
				}
			}
		}
		return undefined;
	});

	// 1b. Deterministic Agentic Tool-Loop Circuit Breaker
	pi.on("tool_call", (event, ctx) => {
		const decision = loopGuard.inspectToolCall({
			toolCallId: event.toolCallId,
			toolName: event.toolName,
			input: event.input,
			parentToolCallId: event.parentToolCallId,
		});
		if (!decision.block) return undefined;
		if (ctx.hasUI) {
			const streak = decision.consecutiveBlocks ?? 1;
			ctx.ui.notify(
				decision.terminate
					? `pi-ai-rig: Circuit breaker halted ${event.toolName} after ${streak} consecutive blocked call(s) (${decision.exactHits}x exact / ${decision.coreHits}x core).`
					: `pi-ai-rig: Soft-blocked duplicate ${event.toolName} (${streak}/${MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE} before halt; agent recovering).`,
				"warning",
			);
		}
		return {
			block: true,
			terminate: decision.terminate,
			reason: decision.reason,
		};
	});

	// 2. Prefix-Invariant Ingestion Offload Guard + Loop Stagnation Warning + Subagent error propagation
	pi.on("tool_result", async (event, ctx) => {
		if (SWARM_TOOL_NAMES.has(event.toolName)) {
			stats.swarmCalls++;
			const details = event.details as SubagentDetails | undefined;
			if (details?.mode === "parallel") stats.parallelSwarmBatches++;
			if (details?.isError) return { isError: true };
			return;
		}

		if (!event.isError && (event.toolName === "edit" || event.toolName === "write")) {
			stats.autoCompactResumes = 0;
			stats.circuitBreakResumes = 0;
		}

		const extractedText = Array.isArray(event.content)
			? event.content
					.filter((c): c is { type: "text"; text: string } => Boolean(c && c.type === "text" && typeof c.text === "string"))
					.map((c) => c.text)
					.join("\n")
			: "";

		const loopOutcome = loopGuard.recordToolResult({
			toolCallId: event.toolCallId,
			toolName: event.toolName,
			rawText: extractedText,
			isError: event.isError,
			parentToolCallId: event.parentToolCallId,
		});

		if (!Array.isArray(event.content) || event.content.length !== 1 || event.content[0]?.type !== "text") return;
		const rawText = event.content[0].text;

		const canOffload = shouldInspectToolForOffload(event.toolName, event.parentToolCallId);
		const model = ctx.model;
		const outcome = canOffload
			? await processLargeObservation(rawText, {
					cwd: ctx.cwd,
					toolName: event.toolName,
					toolCallId: event.toolCallId,
					distill:
						process.env.PI_AIRIG_DISTILL_LARGE_OUTPUTS === "1" && model
							? async (prompt) => {
									const ok = await canUseAiRigOneShot(model.baseUrl, model.headers);
									if (!ok) return null;
									const apiKey = await ctx.modelRegistry.getApiKeyForProvider(model.provider).catch(() => undefined);
									const res = await completeOneShotSummary({
										baseUrl: model.baseUrl,
										apiKey,
										headers: model.headers,
										modelId: model.id,
										userPrompt: prompt,
										maxTokens: 512,
										thinkingBudgetTokens: 0,
									});
									return res?.text ?? null;
								}
							: undefined,
				})
			: { offloaded: false, text: rawText, savedPath: undefined };

		if (!outcome.offloaded && !loopOutcome.appendWarning) return;

		if (outcome.offloaded) {
			stats.offloadedCount++;
			stats.offloadedCharsSaved += Math.max(0, rawText.length - outcome.text.length);
		}

		const finalText = `${outcome.text}${loopOutcome.appendWarning ?? ""}`;
		const patch: ToolResultEventResult = {
			content: [{ type: "text", text: finalText }],
		};

		if (
			event.structuredContent &&
			typeof event.structuredContent === "object" &&
			!Array.isArray(event.structuredContent) &&
			"output" in event.structuredContent
		) {
			patch.structuredContent = {
				...(event.structuredContent as JsonObject),
				output: finalText,
				...(outcome.offloaded ? { truncated: true } : {}),
				...(outcome.savedPath ? { full_output_path: outcome.savedPath } : {}),
			};
		}

		return patch;
	});

	// 2b. Epoch-Batched Context Trashing, Burst Checkpoint/Halt & Proactive Compaction
	pi.on("turn_end", (event, ctx): BoundaryResult | undefined => {
		stats.totalTurnsObserved++;
		const drafts: SessionBoundaryDraft[] = [...event.entries];
		const ctxUsage = ctx.getContextUsage?.();
		const ctxTokens = ctxUsage?.tokens ?? stats.lastTotalPromptTokens;
		const ctxWindow = ctxUsage?.contextWindow ?? ctx.model?.contextWindow;
		const isLocalAiRig =
			ctx.model?.provider === "ai-rig" || isPrivateOrLoopbackUrl(ctx.model?.baseUrl);

		const trashPolicy = resolveLiveContextTrashPolicy({
			isSubagent,
			isLocalAiRig,
			trigger: "turn_end",
			contextTokens: ctxTokens,
			contextWindow: ctxWindow,
			force: stats.pendingForceTrash,
		});
		if (trashPolicy.allow) {
			const plan = planContextTrash(event.context.contextEntries as unknown as ProjectedMessageLike[], {
				trigger: "turn_end",
				contextTokens: ctxTokens,
				force: stats.pendingForceTrash,
				cwd: ctx.cwd,
				midRunThresholdChars: trashPolicy.midRunThresholdChars,
				highCtxTokens: trashPolicy.highCtxTokens,
				highCtxThresholdChars: trashPolicy.highCtxThresholdChars,
				settleThresholdChars: trashPolicy.settleThresholdChars,
			});
			if (plan.shouldApply && plan.edits.length > 0) {
				stats.pendingForceTrash = false;
				stats.trashEpochs++;
				stats.trashedCount += plan.edits.length;
				stats.trashedCharsSaved += plan.totalReclaimableChars;
				const trashedPaths = plan.candidates.map((c) => c.filePath).filter((p): p is string => Boolean(p));
				if (trashedPaths.length > 0) loopGuard.forgetReadPaths(trashedPaths);
				drafts.push(...(plan.edits as SessionBoundaryDraft[]));
			}
		}

		const burst = loopGuard.recordTurnEnd(
			undefined,
			isSubagent ? DEFAULT_SUBAGENT_MAX_BURST_TURNS : undefined,
		);
		if (event.toolResults.length > 0) {
			if (burst.shouldHalt) {
				loopGuard.armBurstHalt();
				drafts.push({
					type: "custom_message",
					customType: "airig-burst-halt",
					display: true,
					content:
						"[AI-RIG BURST LIMIT REACHED] Autonomous turn budget exhausted. Do NOT call any further tools; summarize verified findings, exact current state, and any blocker for the user.",
				});
			} else if (burst.shouldCheckpoint && isSubagent) {
				drafts.push({
					type: "custom_message",
					customType: "airig-checkpoint",
					display: false,
					content: `[AI-RIG SUBAGENT ${burst.checkpointTurns}-TURN CHECKPOINT] Wrap up probing within your remaining turn budget and return a concise, verified report now — do not expand scope.`,
				});
			}

			if (
				shouldTriggerProactiveCompact({
					hasUI: ctx.hasUI,
					isSubagent,
					compactInFlight: stats.compactInFlight,
					contextTokens: ctxTokens,
					contextWindow: ctxWindow,
					turnsSinceLastCompact: stats.totalTurnsObserved - stats.lastAutoCompactTurn,
				})
			) {
				stats.lastAutoCompactTurn = stats.totalTurnsObserved;
				stats.compactInFlight = true;
				const allowAutoResume = stats.autoCompactResumes < MAX_AUTO_COMPACT_RESUMES;
				ctx.compact({
					onComplete: () => {
						stats.compactInFlight = false;
						loopGuard.onContextCompact();
						if (allowAutoResume && ctx.isIdle() && !ctx.hasPendingMessages()) {
							stats.autoCompactResumes++;
							pi.sendMessage(
								{
									customType: "airig-compact-resume",
									display: false,
									content:
										"[AI-RIG AUTO-COMPACT COMPLETE] Context compacted cleanly to preserve the KV window. " +
										"Resume the active task immediately from your last verified step and execute the next concrete action — do not stop to ask the user.",
								},
								{ triggerTurn: true, deliverAs: "followUp" },
							);
						}
					},
					onError: (err) => {
						stats.compactInFlight = false;
						if (ctx.hasUI && !/cancel|abort/i.test(err.message)) {
							ctx.ui.notify(`pi-ai-rig: Auto-compaction failed (${err.message}).`, "warning");
						}
					},
				});
			}
		}

		return drafts.length > event.entries.length ? { entries: drafts } : undefined;
	});

	pi.on("agent_before_settle", (event, ctx): BoundaryResult | undefined => {
		const ctxUsage = ctx.getContextUsage?.();
		const ctxTokens = ctxUsage?.tokens ?? stats.lastTotalPromptTokens;
		const ctxWindow = ctxUsage?.contextWindow ?? ctx.model?.contextWindow;
		const isLocalAiRig =
			ctx.model?.provider === "ai-rig" || isPrivateOrLoopbackUrl(ctx.model?.baseUrl);
		const trashPolicy = resolveLiveContextTrashPolicy({
			isSubagent,
			isLocalAiRig,
			trigger: "agent_before_settle",
			contextTokens: ctxTokens,
			contextWindow: ctxWindow,
			force: stats.pendingForceTrash,
		});
		if (!trashPolicy.allow) return undefined;
		const plan = planContextTrash(event.context.contextEntries as unknown as ProjectedMessageLike[], {
			trigger: "agent_before_settle",
			contextTokens: ctxTokens,
			force: stats.pendingForceTrash,
			cwd: ctx.cwd,
			midRunThresholdChars: trashPolicy.midRunThresholdChars,
			highCtxTokens: trashPolicy.highCtxTokens,
			highCtxThresholdChars: trashPolicy.highCtxThresholdChars,
			settleThresholdChars: trashPolicy.settleThresholdChars,
		});
		if (!plan.shouldApply || plan.edits.length === 0) return undefined;
		stats.pendingForceTrash = false;
		stats.trashEpochs++;
		stats.trashedCount += plan.edits.length;
		stats.trashedCharsSaved += plan.totalReclaimableChars;
		const trashedPaths = plan.candidates.map((c) => c.filePath).filter((p): p is string => Boolean(p));
		if (trashedPaths.length > 0) loopGuard.forgetReadPaths(trashedPaths);
		return {
			entries: [...event.entries, ...(plan.edits as SessionBoundaryDraft[])],
		};
	});

	// 3. Subagent Session ID / Ephemeral Injection + Anti-Loop Sampling Floor & Dynamic Escalation
	pi.on("before_provider_request", (event, ctx) => {
		const payload = event.payload;
		if (!payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;

		const subSessionId = process.env.PI_AIRIG_SESSION_ID;
		const ephemeral = process.env.PI_AIRIG_EPHEMERAL === "1";
		const isLocalAiRig =
			ctx.model?.provider === "ai-rig" || isPrivateOrLoopbackUrl(ctx.model?.baseUrl);
		const boost = loopGuard.getBoostLevel();

		if (!subSessionId && !ephemeral && !isLocalAiRig && boost === 0) return undefined;

		const p = { ...(payload as Record<string, unknown>) };
		if (subSessionId) p.session_id = subSessionId;
		if (ephemeral) p.ephemeral = true;

		if (isLocalAiRig && p.response_format === undefined) {
			const modelId = String(p.model ?? ctx.model?.id ?? "").toLowerCase();
			const isQwen38 = modelId.includes("qwen3.8");
			const isQwenMoe = modelId.includes("qwen4") || isQwen38;
			const curTemp = typeof p.temperature === "number" ? p.temperature : undefined;
			const curPres = typeof p.presence_penalty === "number" ? p.presence_penalty : undefined;
			const curFreq = typeof p.frequency_penalty === "number" ? p.frequency_penalty : undefined;
			const curRep = typeof p.repetition_penalty === "number" ? p.repetition_penalty : undefined;
			const hadNonZeroPenalties =
				(curPres !== undefined && curPres > 0) ||
				(curFreq !== undefined && curFreq > 0) ||
				(curRep !== undefined && Math.abs(curRep - 1.0) > 1e-6);

			if (isQwenMoe && (curTemp === undefined || curTemp > 0)) {
				// Enforce anti-loop sampling floors on sparse GDN/QSA Qwen MoEs.
				if (!hadNonZeroPenalties && curTemp !== undefined && curTemp <= 0.45) {
					p.temperature = isQwen38 ? 0.65 : 0.6;
				}
				if (p.min_p === undefined) p.min_p = 0.05;
				if (!hadNonZeroPenalties) {
					p.presence_penalty = isQwen38 ? 0.5 : 0.6;
					p.repetition_penalty = isQwen38 ? 1.04 : 1.05;
				}
			}

			if (Array.isArray(p.messages)) {
				let changedMsgs = false;
				const sanitizedMsgs = p.messages.map((m) => {
					if (!m || typeof m !== "object" || Array.isArray(m)) return m;
					const rec = m as Record<string, unknown>;
					if (rec.role !== "assistant" || typeof rec.reasoning_content !== "string") return m;
					const cleaned = sanitizeReasoningText(rec.reasoning_content);
					if (cleaned === rec.reasoning_content) return m;
					changedMsgs = true;
					return { ...rec, reasoning_content: cleaned };
				});
				const deduped = deduplicateCrossTurnReasoning(sanitizedMsgs);
				if (changedMsgs || deduped.strippedCount > 0) {
					p.messages = deduped.messages;
				}
			}

			if (boost > 0) {
				applyAntiLoopSamplingBoost(p, boost);
				p.antiloop_streak = boost;
			}
		}

		return p;
	});

	// 4. Real Engine Token & Prefix-Cache Hit Accounting (plus user-turn auto-resume budget reset)
	pi.on("message_end", (event) => {
		if (event.message.role === "user") {
			stats.autoCompactResumes = 0;
			stats.emptyTurnResumes = 0;
			stats.circuitBreakResumes = 0;
			return;
		}
		if (event.message.role !== "assistant") return;
		if (Array.isArray(event.message.content)) {
			const hasActionOrText = event.message.content.some(
				(c) => c.type === "toolCall" || (c.type === "text" && c.text.trim().length > 0),
			);
			if (hasActionOrText) {
				stats.emptyTurnResumes = 0;
			}
		}
		const u = event.message.usage;
		if (!u) return;
		stats.lastInputTokens = u.input;
		stats.lastCacheReadTokens = u.cacheRead;
		stats.lastTotalPromptTokens = u.input + u.cacheRead;
	});

	// 4a. Self-Healing Continuation on Empty Thinking-Only Turns (e.g. dropped/oversized tool call)
	pi.on("agent_end", (event, ctx) => {
		if (!ctx.hasUI || isSubagent || stats.compactInFlight) return;
		if (stats.emptyTurnResumes >= MAX_EMPTY_TURN_RESUMES) return;
		if (ctx.hasPendingMessages()) return;
		const last = event.messages[event.messages.length - 1];
		if (!last) return;
		if (
			last.role === "toolResult" &&
			stats.circuitBreakResumes < MAX_CIRCUIT_BREAK_RESUMES &&
			Array.isArray(last.content) &&
			last.content.some(
				(c) => c.type === "text" && typeof c.text === "string" && c.text.includes("[AI-RIG CIRCUIT BREAKER]"),
			)
		) {
			stats.circuitBreakResumes++;
			loopGuard.onCircuitRecoveryResume();
			pi.sendMessage(
				{
					customType: "airig-circuit-recovery",
					display: false,
					content:
						"[AI-RIG CIRCUIT RECOVERY] Duplicate probe loop paused. Do NOT repeat the blocked probe — " +
						"if your edits and verification are already complete in context above, write your final summary directly without calling tools; otherwise take a genuinely different action on remaining requirements.",
				},
				{ triggerTurn: true, deliverAs: "followUp" },
			);
			return;
		}
		if (last.role !== "assistant") return;
		if (last.stopReason !== "stop" && last.stopReason !== "length") return;
		if (!Array.isArray(last.content)) return;
		const hasToolCall = last.content.some((c) => c.type === "toolCall");
		const hasVisibleText = last.content.some((c) => c.type === "text" && c.text.trim().length > 0);
		const hasThinking = last.content.some((c) => c.type === "thinking" && c.thinking.trim().length > 0);
		if (hasToolCall || hasVisibleText || !hasThinking) return;

		stats.emptyTurnResumes++;
		pi.sendMessage(
			{
				customType: "airig-empty-turn-resume",
				display: false,
				content:
					"[AI-RIG EMPTY-TURN RECOVERY] Your previous turn finished thinking without emitting a complete tool call or visible text. " +
					"Re-issue your next concrete tool call now (for `edit`, prefer small targeted hunks) or write your final response.",
			},
			{ triggerTurn: true, deliverAs: "followUp" },
		);
	});

	// 4b. Background GPU Model Hot-Swap Pre-Warming on `/model` Selection
	if (!isSubagent) {
		pi.on("model_select", async (event, ctx) => {
			if (event.source === "restore") return;
			const target = event.model;
			if (!target || (target.provider !== "ai-rig" && !isPrivateOrLoopbackUrl(target.baseUrl))) return;

			const tel = await pollAiRigTelemetry({ baseUrl: target.baseUrl, timeoutMs: 900, headers: target.headers });
			if (!tel.reachable || !tel.isAiRig) return;
			if (tel.model === target.id && !tel.swappingTo) return;

			if (ctx.hasUI) {
				ctx.ui.notify(`pi-ai-rig: Hot-swapping GPU VRAM to ${target.id}...`, "info");
			}
			const res = await loadAiRigModel({
				baseUrl: target.baseUrl,
				modelId: target.id,
				headers: target.headers,
			});
			if (!ctx.hasUI) return;
			if (res.ok) {
				const secs = res.swapMs !== undefined ? `${(res.swapMs / 1000).toFixed(1)} s` : "ready";
				const vram = res.freeVramMb !== undefined ? `, ${res.freeVramMb} MiB VRAM free` : "";
				ctx.ui.notify(`pi-ai-rig: GPU loaded ${res.loadedModel ?? target.id} (${secs}${vram}).`, "info");
			} else if (res.error) {
				ctx.ui.notify(`pi-ai-rig: GPU hot-swap to ${target.id} failed (${res.error}).`, "warning");
			}
		});
	}

	// 5. Artifact-Anchored Ephemeral One-Shot Compaction + `.pi/continuity.md` Ledger
	pi.on("session_before_compact", async (event, ctx) => {
		const { preparation, branchEntries, customInstructions, signal } = event;
		const model = ctx.model;
		if (!model) return;

		const allMessages = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages];
		if (allMessages.length === 0) return;

		const rawLlmMessages = convertToLlm(allMessages);
		const strippedMessages = stripThinkingFromMessages(rawLlmMessages);
		const { messages: llmMessages } = deduplicateLoopMessages(strippedMessages);
		const conversationText = boundConversationForCompaction(serializeConversation(llmMessages), 120_000);

		let previousDetails: unknown;
		for (let i = branchEntries.length - 1; i >= 0; i--) {
			const entry = branchEntries[i];
			if (entry.type === "compaction") {
				previousDetails = entry.details;
				break;
			}
		}

		const ledger = extractDeterministicLedger({
			llmMessages,
			fileOps: preparation.fileOps,
			previousDetails,
		});

		const { systemPrompt, userPrompt } = buildCompactionPrompts({
			conversationText,
			previousSummary: preparation.previousSummary,
			customInstructions,
			isSplitTurn: preparation.isSplitTurn,
		});

		try {
			const apiKey = await ctx.modelRegistry.getApiKeyForProvider(model.provider).catch(() => undefined);
			const useDirectOneShot = await canUseAiRigOneShot(model.baseUrl, model.headers);

			let summaryText = "";
			let usage: Usage | undefined;
			let airigOneShot = false;

			if (useDirectOneShot) {
				const direct = await completeOneShotSummary({
					baseUrl: model.baseUrl,
					apiKey,
					headers: model.headers,
					modelId: model.id,
					systemPrompt,
					userPrompt,
					maxTokens: 2048,
					thinkingBudgetTokens: 512,
					signal,
				});
				if (direct?.text) {
					summaryText = direct.text;
					usage = direct.usage;
					airigOneShot = true;
				}
			}

			if (!summaryText) {
				const fallbackRes = await ctx.modelRegistry.complete(
					model,
					{
						systemPrompt,
						messages: [{ role: "user", content: [{ type: "text", text: userPrompt }], timestamp: Date.now() }],
					},
					{
						maxTokens: 2048,
						signal,
						cacheRetention: "none",
						sessionId: uuidv7(),
					},
				);
				summaryText = stripReasoningScratchpads(
					fallbackRes.content
						.filter((c): c is { type: "text"; text: string } => c.type === "text")
						.map((c) => c.text)
						.join("\n"),
				);
				usage = fallbackRes.usage;
			}

			if (!summaryText.trim()) return;

			const workingState = readWorkingState(ctx.cwd);
			const ledged = appendDeterministicLedgerBlocks(summaryText, ledger);
			const fullSummary = workingState
				? `${ledged}\n\n<working-state>\n${workingState}\n</working-state>`
				: ledged;
			loopGuard.onContextCompact();
			const continuityPath = persistContinuityBrief(ctx.cwd, ctx.sessionManager.getSessionId(), fullSummary);
			stats.compactions++;

			if (ctx.hasUI) {
				ctx.ui.notify(
					`pi-ai-rig: Compacted ${preparation.tokensBefore.toLocaleString()} tokens (${airigOneShot ? "ephemeral one-shot" : "standard"}${continuityPath ? ", saved .pi/continuity.md" : ""})`,
					"info",
				);
			}

			return {
				compaction: {
					summary: fullSummary,
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					usage,
					details: {
						...ledger,
						airigOneShot,
						continuityPath,
					},
				},
			};
		} catch (err) {
			if (!signal.aborted && ctx.hasUI) {
				ctx.ui.notify(
					`pi-ai-rig custom compaction failed (${err instanceof Error ? err.message : String(err)}), falling back to built-in compaction`,
					"warning",
				);
			}
			return;
		}
	});

	// 6. Phase-Transition `/handoff` Command
	pi.registerCommand("handoff", {
		description: "Distill active context into a fresh 0-token session (ephemeral one-shot on AI-Rig)",
		handler: async (args, ctx) => {
			if (ctx.mode !== "tui") {
				ctx.ui.notify("/handoff requires interactive TUI mode", "error");
				return;
			}
			if (!ctx.model) {
				ctx.ui.notify("No model selected", "error");
				return;
			}
			const goal = args.trim();
			if (!goal) {
				ctx.ui.notify("Usage: /handoff <goal for new session>", "warning");
				return;
			}

			const branch = ctx.sessionManager.getBranch();
			const { messages, lastCompactionDetails } = getActiveBranchMessages(branch);
			if (messages.length === 0) {
				ctx.ui.notify("No conversation history to hand off", "warning");
				return;
			}

			const llmMessages = convertToLlm(messages);
			const conversationText = serializeConversation(llmMessages);
			const ledger = extractDeterministicLedger({ llmMessages, previousDetails: lastCompactionDetails });
			const currentSessionFile = ctx.sessionManager.getSessionFile();
			const activeModel = ctx.model;

			const generated = await ctx.ui.custom<string | null>((tui, theme, _kb, done) => {
				const loader = new BorderedLoader(tui, theme, "Generating AI-Rig handoff brief...");
				loader.onAbort = () => done(null);

				(async () => {
					const userPrompt = `## Conversation History\n\n${conversationText}\n\n## Deterministic File Trail\nModified: ${ledger.modifiedFiles.join(", ") || "none"}\nRead: ${ledger.readFiles.slice(-25).join(", ") || "none"}\n\n## User's Goal for New Session\n\n${goal}`;
					const apiKey = await ctx.modelRegistry.getApiKeyForProvider(activeModel.provider).catch(() => undefined);
					if (await canUseAiRigOneShot(activeModel.baseUrl, activeModel.headers)) {
						const direct = await completeOneShotSummary({
							baseUrl: activeModel.baseUrl,
							apiKey,
							headers: activeModel.headers,
							modelId: activeModel.id,
							systemPrompt: HANDOFF_SYSTEM_PROMPT,
							userPrompt,
							maxTokens: 4096,
							signal: loader.signal,
						}).catch(() => null);

						if (direct?.text) return direct.text;
					}

					const res = await ctx.modelRegistry.complete(
						activeModel,
						{
							systemPrompt: HANDOFF_SYSTEM_PROMPT,
							messages: [{ role: "user", content: [{ type: "text", text: userPrompt }], timestamp: Date.now() }],
						},
						{ signal: loader.signal, cacheRetention: "none", sessionId: uuidv7() },
					);
					if (res.stopReason === "aborted") return null;
					return stripReasoningScratchpads(
						res.content
							.filter((c): c is { type: "text"; text: string } => c.type === "text")
							.map((c) => c.text)
							.join("\n"),
					);
				})()
					.then(done)
					.catch(() => done(null));

				return loader;
			});

			if (!generated) {
				ctx.ui.notify("Handoff cancelled", "info");
				return;
			}

			const edited = await ctx.ui.editor("Review handoff prompt", generated);
			if (edited === undefined) {
				ctx.ui.notify("Handoff cancelled", "info");
				return;
			}

			await ctx.newSession({
				parentSession: currentSessionFile,
				withSession: async (replacementCtx) => {
					replacementCtx.ui.setEditorText(edited);
					replacementCtx.ui.notify("Fresh session ready (parent linked). Submit when ready.", "info");
				},
			});
		},
	});

	// 7. Live AI-Rig Telemetry & Session Cleanup Commands
	const statusHandler = async (_args: string, ctx: ExtensionCommandContext) => {
		const ctxUsage = ctx.getContextUsage?.();
		const tel = await pollAiRigTelemetry({ baseUrl: ctx.model?.baseUrl });
		const reusePct =
			stats.lastTotalPromptTokens > 0
				? `${((stats.lastCacheReadTokens / stats.lastTotalPromptTokens) * 100).toFixed(1)}% (${stats.lastCacheReadTokens.toLocaleString()}/${stats.lastTotalPromptTokens.toLocaleString()} tok)`
				: "n/a";
		const kvCapTok = tel.kvPagesTotal * AIRIG_TOKENS_PER_KV_PAGE;
		const kvUsedTok = tel.kvPagesUsed * AIRIG_TOKENS_PER_KV_PAGE;
		const moePct = tel.moeHitRate !== undefined ? `${(tel.moeHitRate * 100).toFixed(1)}%` : "n/a";
		const mtpPct = tel.mtpAcceptRate !== undefined ? `${(tel.mtpAcceptRate * 100).toFixed(1)}%` : "n/a";
		const swapNote = tel.swappingTo ? ` [swapping -> ${tel.swappingTo}]` : "";
		const availModelsLine =
			tel.availableModels && tel.availableModels.length > 0
				? tel.availableModels.map((m) => (m.loaded ? `*${m.id}` : m.id)).join(", ")
				: tel.model ?? "n/a";

		const lgStats = loopGuard.getStats();
		const lines = [
			`[pi-ai-rig]`,
			`Pi projected context : ${ctxUsage?.tokens?.toLocaleString() ?? "0"} / ${ctxUsage?.contextWindow?.toLocaleString() ?? "?"} tokens (${ctxUsage?.percent?.toFixed(1) ?? "0"}%)`,
			`Prefix KV reuse      : ${reusePct}`,
			`AI-Rig server        : ${tel.reachable ? `${tel.baseUrl} (${tel.model ?? "loaded"}${tel.arch ? ` [${tel.arch}]` : ""}${swapNote}, slots=${tel.activeDecodeSlots}/${tel.maxActiveSlots}, sessions=${tel.activeSessions}${tel.maxRecrSlots ? `/${tel.maxRecrSlots}` : ""})` : `unreachable (${tel.baseUrl})`}`,
			`Registered models    : ${availModelsLine}`,
			`Paged FP8 KV pool    : ${tel.kvPagesUsed}/${tel.kvPagesTotal} pages (${kvUsedTok.toLocaleString()}/${kvCapTok.toLocaleString()} tok)`,
			`GPU / MoE / MTP / QSA: ${tel.freeVramMb !== undefined && tel.totalVramMb !== undefined ? `${(tel.totalVramMb - tel.freeVramMb).toFixed(0)}/${tel.totalVramMb.toFixed(0)} MiB VRAM` : "n/a"} | MoE ${tel.moeGpuExperts ?? "?"}/${tel.moeTotalExperts ?? "?"} (${moePct} hit) | MTP ${tel.mtpEnabled ? `on (${mtpPct} accept)` : "off"} | QSA ${tel.qsaEnabled ? "on" : "off"}`,
			`Host RAM             : ${(tel.hostFreeRamMib / 1024).toFixed(1)} GiB available / ${(tel.hostTotalRamMib / 1024).toFixed(1)} GiB RAM`,
			`Session savings      : ${stats.offloadedCount} output(s) offloaded (${Math.round(stats.offloadedCharsSaved / 1024)} KB saved), ${stats.compactions} compaction(s), ${lgStats.blockedTotal} duplicate tool loop(s) blocked (${lgStats.circuitBreaksTotal} circuit break(s))`,
			`Context trashed      : ${stats.trashedCount} item(s) across ${stats.trashEpochs} epoch(s) (${Math.round(stats.trashedCharsSaved / 1024)} KB reclaimed)`,
			`Swarm & bursts       : ${stats.swarmCalls} swarm call(s) (${stats.parallelSwarmBatches} parallel), ${lgStats.burstTurns} burst turn(s), ${lgStats.mainProbeStreak} probe streak`,
		];
		ctx.ui.notify(lines.join("\n"), "info");
	};

	pi.registerCommand("context-status", {
		description: "Show live Pi context projection, AI-Rig KV pool, MoE hit rate, MTP accept rate, and RAM",
		handler: statusHandler,
	});
	pi.registerCommand("airig-status", {
		description: "Alias for /context-status",
		handler: statusHandler,
	});
	const trashHandler = async (_args: string, ctx: ExtensionCommandContext) => {
		const projection = ctx.sessionManager.buildSessionProjection();
		const plan = planContextTrash(projection.entries as unknown as ProjectedMessageLike[], {
			trigger: "manual",
			force: true,
			cwd: ctx.cwd,
		});
		if (plan.candidates.length === 0) {
			ctx.ui.notify("pi-ai-rig: No stale tool results or superseded reads eligible for context trashing.", "info");
			return;
		}
		stats.pendingForceTrash = true;
		ctx.ui.notify(
			`pi-ai-rig: Armed context trash for ${plan.candidates.length} stale item(s) (~${Math.round(plan.totalReclaimableChars / 1024)} KB reclaimable) at the next boundary.`,
			"info",
		);
	};
	pi.registerCommand("trash-context", {
		description: "Stage ContextEdit trashing for stale tool outputs & superseded reads at the next boundary",
		handler: trashHandler,
	});
	pi.registerCommand("prune", {
		description: "Alias for /trash-context",
		handler: trashHandler,
	});
	pi.registerCommand("eval-session", {
		description: "Run Layer-1 scorecard metrics on the current active session JSONL",
		handler: async (_args, ctx) => {
			const sessionFile = ctx.sessionManager.getSessionFile();
			if (!sessionFile || !fs.existsSync(sessionFile)) {
				ctx.ui.notify("pi-ai-rig: No persisted session JSONL file found (disabled in --no-session mode).", "warning");
				return;
			}
			const s = scoreSession(sessionFile);
			const summary = [
				`[pi-ai-rig eval-session] ${s.file}`,
				`Turns / Bursts : ${s.assistant_turns} asst, ${s.user_turns} user, max_burst=${s.max_burst_turns}, aborts=${s.aborts} (${s.aborts_per_100_turns}/100t)`,
				`Loops & Errors : repeated_shape=${s.repeated_shape_hits}/${s.bash_calls} (${s.repeated_shape_rate}%), errors=${s.tool_errors_total} (tools.*=${s.hallucinated_tools_dot}, loop_guard=${s.loop_guard_blocks})`,
				`Context & KV   : peak=${s.peak_context_tokens.toLocaleString()} tok, kv_hit=${s.prefix_kv_cache_hit_pct}%, think=${s.thinking_kb} KB vs text=${s.visible_text_kb} KB (${s.thinking_to_text_ratio}x)`,
				`Hygiene/Swarm  : compactions=${s.compaction_count} (mean ${s.mean_compaction_summary_kb} KB), context_edits=${s.context_edit_count} (${s.context_edit_saved_kb} KB saved), swarm=${s.swarm_calls}`,
			];
			ctx.ui.notify(summary.join("\n"), "info");
		},
	});
	pi.registerCommand("airig-model", {
		description: "List or hot-swap active GPU model on AI-Rig (/airig-model [model-id-or-alias])",
		handler: async (args, ctx) => {
			const requested = args.trim();
			const baseUrl = ctx.model?.baseUrl;
			if (!requested) {
				const tel = await pollAiRigTelemetry({ baseUrl });
				if (!tel.reachable) {
					ctx.ui.notify(`pi-ai-rig: AI-Rig unreachable at ${tel.baseUrl}.`, "warning");
					return;
				}
				const rows =
					tel.availableModels && tel.availableModels.length > 0
						? tel.availableModels.map(
								(m) =>
									`  ${m.loaded ? "* " : "  "}${m.id}${m.aliases.length > 0 ? ` (aliases: ${m.aliases.join(", ")})` : ""}`,
							)
						: [`  * ${tel.model ?? "unknown"}`];
				ctx.ui.notify(
					[`[pi-ai-rig] Active GPU model: ${tel.model ?? "unknown"}${tel.swappingTo ? ` (swapping -> ${tel.swappingTo})` : ""}`, ...rows, `Use /model or /airig-model <id> to hot-swap.`].join("\n"),
					"info",
				);
				return;
			}

			const runSwap = async (signal?: AbortSignal) =>
				loadAiRigModel({
					baseUrl,
					modelId: requested,
					headers: ctx.model?.headers,
					signal,
				});

			const res =
				ctx.mode === "tui"
					? await ctx.ui.custom<Awaited<ReturnType<typeof runSwap>> | null>((tui, theme, _kb, done) => {
							const loader = new BorderedLoader(tui, theme, `Hot-swapping AI-Rig GPU to ${requested}...`);
							loader.onAbort = () => done(null);
							runSwap(loader.signal)
								.then(done)
								.catch((err) => done({ ok: false, error: err instanceof Error ? err.message : String(err) }));
							return loader;
						})
					: await runSwap();

			if (!res) {
				ctx.ui.notify("pi-ai-rig: Model hot-swap cancelled.", "info");
				return;
			}
			if (!res.ok) {
				ctx.ui.notify(`pi-ai-rig: Hot-swap failed: ${res.error ?? "unknown error"}`, "error");
				return;
			}

			const canonicalId = res.loadedModel ?? requested;
			const regModel =
				ctx.modelRegistry.find("ai-rig", canonicalId) ??
				ctx.modelRegistry.getAll().find((m) => m.id === canonicalId && isPrivateOrLoopbackUrl(m.baseUrl));
			if (regModel && ctx.model?.id !== regModel.id) {
				await pi.setModel(regModel).catch(() => false);
			}
			const secs = res.swapMs !== undefined ? `${(res.swapMs / 1000).toFixed(1)} s` : "ready";
			const vram = res.freeVramMb !== undefined ? `, ${res.freeVramMb} MiB VRAM free` : "";
			ctx.ui.notify(`pi-ai-rig: Active GPU model -> ${canonicalId} (${secs}${vram}).`, "info");
		},
	});
	pi.registerCommand("airig-release", {
		description: "Release all idle KV/GDN sessions on AI-Rig (/v1/swarm/release all=true)",
		handler: async (_args, ctx) => {
			const res = await releaseAiRigSession({ baseUrl: ctx.model?.baseUrl, all: true });
			if (res.ok) {
				ctx.ui.notify(
					`pi-ai-rig: Released ${res.releasedCount} idle session(s) (active=${res.activeSessions ?? 0}, kv_pages_used=${res.kvPagesUsed ?? 0}).`,
					"info",
				);
			} else {
				ctx.ui.notify("pi-ai-rig: Failed to reach AI-Rig /v1/swarm/release.", "warning");
			}
		},
	});

	// 8. Register Unified Workspace/Coding/Web/Skill/Custom Tools + Working State Ledger + Intel + Swarm
	registerUnifiedWorkspaceAndWebTools(pi, { isSubagent });
	if (!isSubagent) {
		registerWorkingStateTool(pi);
	}
	registerAiRigIntelTools(pi);
	if (!isSubagent || process.env.PI_AIRIG_ALLOW_NESTED_SUBAGENTS === "1") {
		registerAiRigSubagentTool(pi, BUILTIN_AGENTS_DIR);
	}
}
