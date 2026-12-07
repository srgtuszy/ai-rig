import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type JsonObject, type Usage, uuidv7 } from "@earendil-works/pi-ai";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	SessionEntry,
	ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import { BorderedLoader, convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import {
	appendDeterministicLedgerBlocks,
	buildCompactionPrompts,
	extractDeterministicLedger,
	persistContinuityBrief,
} from "../src/compaction.ts";
import { offloadLargeObservation, shouldInspectToolForOffload } from "../src/offload.ts";
import { registerAiRigSubagentTool, type SubagentDetails } from "../src/subagent.ts";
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
const AIRIG_CTL_BIN = path.resolve(PACKAGE_ROOT, "../target/release/airig-ctl");

const AIRIG_SUBAGENT_GUIDANCE = `## AI-Rig Local Subagent Orchestration
You are running directly on **AI-Rig** (\`http://127.0.0.1:8091/v1\`, 131K paged FP8 KV context, systemd user service \`ai-rig-serve.service\`, CLI \`${AIRIG_CTL_BIN}\`).
You have the \`subagent\` tool to delegate isolated work across AI-Rig's 4 concurrent GPU decode slots without bloating your main context window:
- **Parallel read-only fan-out** (\`subagent({ tasks: [{ agent: "scout"|"analyst", task: "..." }, ...] })\`): Use when investigating 2-4 independent files, modules, logs, or subsystems simultaneously. AI-Rig batches up to 4 slots concurrently on GPU and automatically releases each subagent's KV pages on exit.
- **Sequential edit/verify pipeline** (\`subagent({ chain: [{ agent: "worker", task: "..." }, { agent: "reviewer", task: "Review changes: {previous}" }] })\`): Use for multi-step edits, builds, or test runs so writers/compilers never contend.
- **Single isolated delegate** (\`subagent({ agent: "scout"|"analyst"|"reviewer"|"worker", task: "..." })\`): Use for a self-contained deep dive or independent diff review.
- **When NOT to spawn**: For trivial 1-file reads or quick checks, call \`read\`/\`grep\`/\`bash\` directly. Always give subagents explicit file paths, scope boundaries, and concise output expectations.`;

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
	const stats = {
		offloadedCount: 0,
		offloadedCharsSaved: 0,
		compactions: 0,
		lastInputTokens: 0,
		lastCacheReadTokens: 0,
		lastTotalPromptTokens: 0,
	};

	// 1. Teach parent Pi harness how and when to spawn AI-Rig subagents (deterministic prefix-safe append)
	if (!isSubagent) {
		pi.on("before_agent_start", (event) => {
			if (event.systemPrompt.includes("## AI-Rig Local Subagent Orchestration")) return undefined;
			return {
				systemPrompt: `${event.systemPrompt}\n\n${AIRIG_SUBAGENT_GUIDANCE}`,
			};
		});
	}

	// 2. Prefix-Invariant Ingestion Offload Guard + Subagent error propagation
	pi.on("tool_result", (event, ctx) => {
		if (event.toolName === "subagent") {
			const details = event.details as SubagentDetails | undefined;
			if (details?.isError) return { isError: true };
			return;
		}

		if (!shouldInspectToolForOffload(event.toolName, event.parentToolCallId)) return;
		if (!Array.isArray(event.content) || event.content.length !== 1 || event.content[0]?.type !== "text") return;

		const rawText = event.content[0].text;
		const outcome = offloadLargeObservation(rawText, {
			cwd: ctx.cwd,
			toolName: event.toolName,
			toolCallId: event.toolCallId,
		});
		if (!outcome.offloaded) return;

		stats.offloadedCount++;
		stats.offloadedCharsSaved += outcome.omittedChars;

		const patch: ToolResultEventResult = {
			content: [{ type: "text", text: outcome.text }],
		};

		if (
			event.structuredContent &&
			typeof event.structuredContent === "object" &&
			!Array.isArray(event.structuredContent) &&
			"output" in event.structuredContent
		) {
			patch.structuredContent = {
				...(event.structuredContent as JsonObject),
				output: outcome.text,
				truncated: true,
				...(outcome.savedPath ? { full_output_path: outcome.savedPath } : {}),
			};
		}

		return patch;
	});

	// 3. Subagent Session ID & Ephemeral Flag Injection
	pi.on("before_provider_request", (event) => {
		const subSessionId = process.env.PI_AIRIG_SESSION_ID;
		const ephemeral = process.env.PI_AIRIG_EPHEMERAL === "1";
		if (!subSessionId && !ephemeral) return undefined;
		const payload = event.payload;
		if (!payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;
		return {
			...(payload as Record<string, unknown>),
			...(subSessionId ? { session_id: subSessionId } : {}),
			...(ephemeral ? { ephemeral: true } : {}),
		};
	});

	// 4. Real Engine Token & Prefix-Cache Hit Accounting
	pi.on("message_end", (event) => {
		if (event.message.role !== "assistant") return;
		const u = event.message.usage;
		if (!u) return;
		stats.lastInputTokens = u.input;
		stats.lastCacheReadTokens = u.cacheRead;
		stats.lastTotalPromptTokens = u.input + u.cacheRead;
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

		const llmMessages = convertToLlm(allMessages);
		const conversationText = serializeConversation(llmMessages);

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
					maxTokens: 4096,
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
						maxTokens: 4096,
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

			const fullSummary = appendDeterministicLedgerBlocks(summaryText, ledger);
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

		const lines = [
			`[pi-ai-rig]`,
			`Pi projected context : ${ctxUsage?.tokens?.toLocaleString() ?? "0"} / ${ctxUsage?.contextWindow?.toLocaleString() ?? "?"} tokens (${ctxUsage?.percent?.toFixed(1) ?? "0"}%)`,
			`Prefix KV reuse      : ${reusePct}`,
			`AI-Rig server        : ${tel.reachable ? `${tel.baseUrl} (${tel.model ?? "loaded"}${tel.arch ? ` [${tel.arch}]` : ""}${swapNote}, slots=${tel.activeDecodeSlots}/${tel.maxActiveSlots}, sessions=${tel.activeSessions})` : `unreachable (${tel.baseUrl})`}`,
			`Registered models    : ${availModelsLine}`,
			`Paged FP8 KV pool    : ${tel.kvPagesUsed}/${tel.kvPagesTotal} pages (${kvUsedTok.toLocaleString()}/${kvCapTok.toLocaleString()} tok)`,
			`GPU / MoE / MTP      : ${tel.freeVramMb !== undefined && tel.totalVramMb !== undefined ? `${(tel.totalVramMb - tel.freeVramMb).toFixed(0)}/${tel.totalVramMb.toFixed(0)} MiB VRAM` : "n/a"} | MoE ${tel.moeGpuExperts ?? "?"}/${tel.moeTotalExperts ?? "?"} (${moePct} hit) | MTP ${tel.mtpEnabled ? `on (${mtpPct} accept)` : "off"}`,
			`Host RAM             : ${(tel.hostFreeRamMib / 1024).toFixed(1)} GiB available / ${(tel.hostTotalRamMib / 1024).toFixed(1)} GiB RAM`,
			`Session savings      : ${stats.offloadedCount} bloated tool output(s) offloaded (${Math.round(stats.offloadedCharsSaved / 1024)} KB saved), ${stats.compactions} compaction(s)`,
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

	// 8. Register Telemetry-Driven Subagent Tool (guarded against recursive subagent fork bombs)
	if (!isSubagent || process.env.PI_AIRIG_ALLOW_NESTED_SUBAGENTS === "1") {
		registerAiRigSubagentTool(pi, BUILTIN_AGENTS_DIR);
	}
}
