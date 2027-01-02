import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { discoverAgents } from "../src/agents.ts";
import {
	appendDeterministicLedgerBlocks,
	boundConversationForCompaction,
	deduplicateLoopMessages,
	extractDeterministicLedger,
	stripThinkingFromMessages,
} from "../src/compaction.ts";
import {
	planContextTrash,
	type ProjectedMessageLike,
	resolveAutoCompactThreshold,
	resolveLiveContextTrashPolicy,
	shouldTriggerProactiveCompact,
} from "../src/context_trash.ts";
import {
	DEFAULT_MAX_BURST_TURNS,
	DEFAULT_SUBAGENT_MAX_BURST_TURNS,
	EXACT_WINDOW_SIZE,
	MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE,
	PROBE_STREAK_WARN_THRESHOLD,
	ToolLoopGuard,
	applyAntiLoopSamplingBoost,
	deduplicateCrossTurnReasoning,
	extractBashWorkspaceMutationPath,
	normalizeBashCoreCommand,
	normalizeBashShapeCommand,
	normalizeToolOutputForHash,
	sanitizeReasoningText,
} from "../src/loop_guard.ts";
import {
	defaultMaxCharsForTool,
	offloadLargeObservation,
	processLargeObservation,
	shouldInspectToolForOffload,
} from "../src/offload.ts";
import { filterIrrelevantTools } from "../src/rig_intel_tools.ts";
import { MAX_WORKING_STATE_BYTES, readWorkingState, writeWorkingState } from "../src/state_ledger.ts";
import {
	buildSubagentTaskPrompt,
	defaultChildCheckpointTurns,
	defaultChildMaxBurstTurns,
} from "../src/subagent.ts";
import {
	computeSubagentBudget,
	type AiRigTelemetry,
	isPrivateOrLoopbackUrl,
	resolveAiRigOrigin,
	stripReasoningScratchpads,
} from "../src/telemetry.ts";
import {
	discoverUnifiedSkillRoots,
	executeUnifiedAiRigTool,
	prepareUnifiedEditArguments,
} from "../src/unified_tools.ts";

describe("pi-ai-rig telemetry & budgeting", () => {
	it("resolves AI-Rig origin URLs cleanly", () => {
		assert.equal(resolveAiRigOrigin("http://127.0.0.1:8091/v1"), "http://127.0.0.1:8091");
		assert.equal(resolveAiRigOrigin("http://127.0.0.1:8091/v1/"), "http://127.0.0.1:8091");
		assert.equal(isPrivateOrLoopbackUrl("http://127.0.0.1:8091/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("https://api.openai.com/v1"), false);
	});

	it("clamps parallel concurrency by active batch slots, free KV pages, and host RAM", () => {
		const healthy: AiRigTelemetry = {
			reachable: true,
			isAiRig: true,
			baseUrl: "http://127.0.0.1:8091",
			kvPagesUsed: 200,
			kvPagesTotal: 4096,
			activeSessions: 1,
			activeDecodeSlots: 0,
			maxActiveSlots: 4,
			cpuPinnedWorkers: 8,
			hostFreeRamMib: 24_000,
			hostTotalRamMib: 64_000,
		};
		const b1 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: healthy });
		assert.equal(b1.effectiveConcurrency, 4);
		assert.equal(b1.throttled, false);

		const tightKv: AiRigTelemetry = { ...healthy, kvPagesUsed: 3400, kvPagesTotal: 4096 };
		const b2 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: tightKv });
		assert.equal(b2.effectiveConcurrency, 2);
		assert.equal(b2.throttled, true);
		assert.match(b2.reason ?? "", /free KV pages/);

		const busySlots: AiRigTelemetry = { ...healthy, activeDecodeSlots: 2 };
		const b3 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: busySlots });
		assert.equal(b3.effectiveConcurrency, 2);
		assert.equal(b3.throttled, true);

		const swapping: AiRigTelemetry = { ...healthy, swappingTo: "qwen4-35b-a3b-abliterated-q5_k_xl" };
		const b4 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: swapping });
		assert.equal(b4.effectiveConcurrency, 1);
		assert.equal(b4.throttled, true);
		assert.match(b4.reason ?? "", /hot-swapping/);

		const tightRecr: AiRigTelemetry = { ...healthy, maxRecrSlots: 3 };
		const b5 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: tightRecr });
		assert.equal(b5.effectiveConcurrency, 2);
		assert.equal(b5.throttled, true);
		assert.match(b5.reason ?? "", /recurrent slots/);

		const qwen4Recr: AiRigTelemetry = { ...healthy, kvPagesTotal: 14336, maxRecrSlots: 8, qsaEnabled: true };
		const b6 = computeSubagentBudget({ requestedConcurrency: 4, taskCount: 4, telemetry: qwen4Recr });
		assert.equal(b6.effectiveConcurrency, 4);
		assert.equal(b6.throttled, false);
	});

	it("strips reasoning scratchpad tags cleanly", () => {
		assert.equal(stripReasoningScratchpads("<think>hidden</think>\n## Goal\nShip it."), "## Goal\nShip it.");
	});
});

describe("pi-ai-rig built-in agents & offload", () => {
	it("discovers all 7 generic built-in agents without domain leaks", () => {
		const builtinDir = path.resolve(import.meta.dirname, "../agents");
		const promptsDir = path.resolve(import.meta.dirname, "../prompts");
		const res = discoverAgents(os.tmpdir(), "user", builtinDir);
		const names = res.agents.map((a) => a.name).sort();
		for (const expected of ["scout", "analyst", "reviewer", "worker", "researcher", "runner", "mcp-analyst"]) {
			assert.ok(names.includes(expected), `missing agent ${expected}`);
		}
		for (const dir of [builtinDir, promptsDir]) {
			for (const file of fs.readdirSync(dir)) {
				const content = fs.readFileSync(path.join(dir, file), "utf8");
				assert.equal(/\b(?:adb|frida|ghidra|uber)\b/i.test(content), false, `domain leak in ${file}`);
			}
		}
	});

	it("offloads >20 KB bash output while preserving high-signal lines", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-airig-offload-"));
		try {
			assert.equal(shouldInspectToolForOffload("bash"), true);
			assert.equal(shouldInspectToolForOffload("bash", "parent-call"), false);
			const huge = `${"ok line\n".repeat(1200)}ERROR: hipErrorOutOfMemory at 0xdeadbeef\n${"tail line\n".repeat(1200)}`;
			const out = offloadLargeObservation(huge, {
				cwd: tmpDir,
				toolName: "bash",
				toolCallId: "call-1",
				maxChars: 8000,
				headChars: 1000,
				tailChars: 1000,
			});
			assert.equal(out.offloaded, true);
			assert.ok(out.savedPath && fs.existsSync(out.savedPath));
			assert.match(out.text, /hipErrorOutOfMemory/);
			assert.match(out.text, /pi-ai-rig: Offloaded/);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("extracts deterministic compaction ledger", () => {
		const ledger = extractDeterministicLedger({
			llmMessages: [
				{
					role: "assistant",
					content: [
						{ type: "toolCall", id: "1", name: "read", arguments: { path: "Cargo.toml" } },
						{ type: "toolCall", id: "2", name: "edit", arguments: { path: "crates/airig-router/src/server.rs" } },
						{ type: "toolCall", id: "3", name: "bash", arguments: { command: "cargo test -p airig-router" } },
					],
					api: "openai-completions",
					provider: "ai-rig",
					model: "qwen3.8-flash-next",
					usage: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
					stopReason: "toolUse",
					timestamp: Date.now(),
				},
			],
		});
		assert.deepEqual(ledger.readFiles, ["Cargo.toml"]);
		assert.deepEqual(ledger.modifiedFiles, ["crates/airig-router/src/server.rs"]);
		const block = appendDeterministicLedgerBlocks("## Goal\nTest", ledger);
		assert.match(block, /<modified-files>\ncrates\/airig-router\/src\/server\.rs\n<\/modified-files>/);
	});

	it("soft-blocks duplicates for 3 recovery turns, halts on 4th consecutive block, recovers on novel call, and resets on edit", () => {
		const guard = new ToolLoopGuard();
		const cmd1 = 'cd /workspace/app\necho "=== Check service install state ==="\nsystemctl --user status demo-srv --no-pager | grep active | tail -20';
		const cmdBannerOnly = 'cd /workspace/app\necho "=== Check service full state ==="\nsystemctl --user status demo-srv --no-pager | grep active | tail -20';
		assert.equal(normalizeBashCoreCommand(cmd1), normalizeBashCoreCommand(cmdBannerOnly));

		// 1st call executes normally
		const d1 = guard.inspectToolCall({ toolCallId: "c1", toolName: "bash", input: { command: cmd1 } });
		assert.equal(d1.block, false);
		guard.recordToolResult({ toolCallId: "c1", toolName: "bash", rawText: "demo-srv daemon started" });

		// 2nd identical call soft-blocks (1/4) and raises sampling boost to 1
		const d2 = guard.inspectToolCall({ toolCallId: "c2", toolName: "bash", input: { command: cmd1 } });
		assert.equal(d2.block, true);
		assert.equal(d2.terminate, false);
		assert.equal(d2.consecutiveBlocks, 1);
		assert.equal(guard.getBoostLevel(), 1);
		assert.doesNotMatch(d2.reason ?? "", /delegate_recon|run_isolated|subagent/i);

		// Executing a genuinely novel tool call resets consecutiveBlocks to 0 so a later slip does NOT hard-terminate!
		const dNovel = guard.inspectToolCall({ toolCallId: "c2n", toolName: "bash", input: { command: "git status --short" } });
		assert.equal(dNovel.block, false);
		guard.recordToolResult({ toolCallId: "c2n", toolName: "bash", rawText: "M crates/airig-router/src/tools.rs" });

		const dAfterNovel = guard.inspectToolCall({ toolCallId: "c2r", toolName: "bash", input: { command: cmd1 } });
		assert.equal(dAfterNovel.block, true);
		assert.equal(dAfterNovel.terminate, false);
		assert.equal(dAfterNovel.consecutiveBlocks, 1);

		// Consecutive blocked calls 2 and 3 remain soft recovery turns (terminate=false), escalating boost=2
		const dBlock2 = guard.inspectToolCall({ toolCallId: "c3a", toolName: "bash", input: { command: cmd1 } });
		assert.equal(dBlock2.block, true);
		assert.equal(dBlock2.terminate, false);
		assert.equal(dBlock2.consecutiveBlocks, 2);
		assert.equal(guard.getBoostLevel(), 2);

		const dBlock3 = guard.inspectToolCall({ toolCallId: "c3b", toolName: "bash", input: { command: cmd1 } });
		assert.equal(dBlock3.block, true);
		assert.equal(dBlock3.terminate, false);
		assert.equal(dBlock3.consecutiveBlocks, 3);
		assert.match(dBlock3.reason ?? "", /FINAL RECOVERY CHANCE 3\/4/);

		// 4th consecutive blocked call with zero recovery triggers hard circuit breaker (terminate=true)
		const dBlock4 = guard.inspectToolCall({ toolCallId: "c3c", toolName: "bash", input: { command: cmd1 } });
		assert.equal(dBlock4.block, true);
		assert.equal(dBlock4.terminate, true);
		assert.equal(dBlock4.consecutiveBlocks, MAX_CONSECUTIVE_BLOCKS_BEFORE_TERMINATE);
		assert.equal(guard.getBoostLevel(), 2);

		// Editing a workspace file resets probe windows ONLY after edit succeeds (!isError)
		const dEdit = guard.inspectToolCall({
			toolCallId: "c4",
			toolName: "edit",
			input: { path: "scripts/pi_probe.js" },
		});
		assert.equal(dEdit.block, false);
		guard.recordToolResult({
			toolCallId: "c4",
			toolName: "edit",
			rawText: "Successfully applied 1 edit(s)",
			isError: false,
		});
		const dAfterEdit = guard.inspectToolCall({ toolCallId: "c5", toolName: "bash", input: { command: cmd1 } });
		assert.equal(dAfterEdit.block, false);
	});

	it("collapses consecutive duplicate assistant+toolResult loop turns before compaction", () => {
		const zeroUsage = {
			input: 10,
			output: 10,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 20,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const makeAsst = (id: string) => ({
			role: "assistant" as const,
			content: [
				{ type: "text" as const, text: "Let me check the service logs." },
				{ type: "toolCall" as const, id, name: "bash", arguments: { command: "journalctl --user -u demo-srv -n 20" } },
			],
			api: "openai-completions" as const,
			provider: "ai-rig",
			model: "qwen4",
			usage: zeroUsage,
			stopReason: "toolUse" as const,
			timestamp: Date.now(),
		});
		const makeRes = (id: string) => ({
			role: "toolResult" as const,
			toolCallId: id,
			toolName: "bash",
			content: [{ type: "text" as const, text: "same 668 bytes" }],
			isError: false,
			timestamp: Date.now(),
		});

		const raw = [
			makeAsst("t1"),
			makeRes("t1"),
			makeAsst("t2"),
			makeRes("t2"),
			makeAsst("t3"),
			makeRes("t3"),
		];
		const dedup = deduplicateLoopMessages(raw);
		assert.equal(dedup.droppedTurns, 2);
		assert.equal(dedup.messages.length, 2);
	});
});

describe("pi-ai-rig v2 loop guard, offload, context trashing, & working state", () => {
	it("catches parameterized bash shape loops while allowing sequential read offsets", () => {
		const guard = new ToolLoopGuard();
		assert.equal(
			normalizeBashShapeCommand("cd /tmp && export FOO=bar && timeout 20 python3 probe.py --port 8080 0xdeadbeef"),
			normalizeBashShapeCommand("python3 probe.py --port 9090 0xcafebabe"),
		);

		// 8 sequential chunked read calls must never trigger any loop block.
		for (let i = 0; i < 8; i++) {
			const id = `r${i}`;
			const d = guard.inspectToolCall({
				toolCallId: id,
				toolName: "read",
				input: { path: "big.ts", offset: i * 100 + 1, limit: 100 },
			});
			assert.equal(d.block, false);
			guard.recordToolResult({ toolCallId: id, toolName: "read", rawText: `chunk ${i} lines...\n${"x".repeat(40)}` });
		}

		// Alternating A-B-A-B cycle detection (with volatile timestamps/durations stripped)
		const cycGuard = new ToolLoopGuard();
		const probes = [
			{ cmd: "curl -s http://127.0.0.1:9001", out: "2026-12-10T01:00:01Z status=DOWN latency=12ms 0x1000" },
			{ cmd: "ps aux | grep srv", out: "2026-12-10T01:00:02Z pid=111 state=SLEEPING 0x2000" },
			{ cmd: "curl -s http://127.0.0.1:9002", out: "2026-12-10T01:00:03Z status=DOWN latency=19ms 0x3000" },
			{ cmd: "ps aux | grep srv_check", out: "2026-12-10T01:00:04Z pid=222 state=SLEEPING 0x4000" },
		];
		assert.equal(normalizeToolOutputForHash(probes[0].out), normalizeToolOutputForHash(probes[2].out));
		let sawCycleWarn = false;
		for (let i = 0; i < probes.length; i++) {
			const id = `cy${i}`;
			cycGuard.inspectToolCall({ toolCallId: id, toolName: "bash", input: { command: probes[i].cmd } });
			const out = cycGuard.recordToolResult({ toolCallId: id, toolName: "bash", rawText: probes[i].out });
			if (out.alternatingCycle) {
				sawCycleWarn = true;
				assert.doesNotMatch(out.appendWarning ?? "", /delegate_recon|run_isolated|subagent/i);
			}
		}
		assert.equal(sawCycleWarn, true);

		// Shape window: warn@4-5, soft-block@6-8 (3 recovery turns), hard halt on 4th consecutive block (@9)
		const shapeGuard = new ToolLoopGuard();
		for (let i = 1; i <= 9; i++) {
			const id = `s${i}`;
			const dec = shapeGuard.inspectToolCall({
				toolCallId: id,
				toolName: "bash",
				input: { command: `curl -sf http://127.0.0.1:${18000 + i}/health` },
			});
			if (i <= 5) {
				assert.equal(dec.block, false);
				const resOut = shapeGuard.recordToolResult({
					toolCallId: id,
					toolName: "bash",
					rawText: `curl exit 7 on port ${18000 + i} attempt ${i} long detail line`,
				});
				if (i >= 4) {
					assert.match(resOut.appendWarning ?? "", /AI-RIG SHAPE WARNING/);
					assert.doesNotMatch(resOut.appendWarning ?? "", /delegate_recon|run_isolated|subagent/i);
				}
			} else if (i <= 8) {
				assert.equal(dec.block, true);
				assert.equal(dec.terminate, false);
				assert.doesNotMatch(dec.reason ?? "", /delegate_recon|run_isolated|subagent/i);
			} else {
				assert.equal(dec.block, true);
				assert.equal(dec.terminate, true);
			}
		}

		// Rolling 24-probe exact window ages out old commands naturally across long autonomous runs
		const rollingGuard = new ToolLoopGuard();
		assert.equal(
			rollingGuard.inspectToolCall({ toolCallId: "old0", toolName: "bash", input: { command: "git log -n 5" } }).block,
			false,
		);
		for (let i = 0; i < EXACT_WINDOW_SIZE; i++) {
			assert.equal(
				rollingGuard.inspectToolCall({ toolCallId: `nov_${i}`, toolName: "read", input: { path: `src/mod_${i}.rs` } }).block,
				false,
			);
		}
		assert.equal(
			rollingGuard.inspectToolCall({ toolCallId: "old1", toolName: "bash", input: { command: "git log -n 5" } }).block,
			false,
		);

		// Stagnant identical outputs arm soft-block on retries, while allowing a genuinely novel recovery probe
		const stagGuard = new ToolLoopGuard();
		for (let i = 1; i <= 4; i++) {
			const id = `st${i}`;
			assert.equal(
				stagGuard.inspectToolCall({ toolCallId: id, toolName: "bash", input: { command: `curl -sf https://example.com/p${i}` } }).block,
				false,
			);
			const out = stagGuard.recordToolResult({
				toolCallId: id,
				toolName: "bash",
				rawText: "HTTP/2 403 Forbidden - identical automated bot block page",
			});
			if (i === 4) {
				assert.match(out.appendWarning ?? "", /AI-RIG STAGNATION WARNING/);
			}
		}
		// Another same-shape curl retry is soft-blocked (not instant hard death)
		const stagRetry = stagGuard.inspectToolCall({
			toolCallId: "st5",
			toolName: "bash",
			input: { command: "curl -sf https://example.com/p5" },
		});
		assert.equal(stagRetry.block, true);
		assert.equal(stagRetry.terminate, false);
		// Switching to a genuinely novel recovery command clears stagnation and succeeds
		const stagRecover = stagGuard.inspectToolCall({
			toolCallId: "st6",
			toolName: "bash",
			input: { command: "cargo test -p airig-router --lib" },
		});
		assert.equal(stagRecover.block, false);
	});

	it("enforces /tmp edit immunity, 3rd-edit halving, no probe swarm nudge, & burst turn budgets", () => {
		const guard = new ToolLoopGuard();
		for (let i = 1; i <= 6; i++) {
			const id = `p${i}`;
			guard.inspectToolCall({ toolCallId: id, toolName: "grep", input: { pattern: `sym_${i}` } });
			guard.recordToolResult({ toolCallId: id, toolName: "grep", rawText: `match_${i}: line_content_${"z".repeat(25)}` });
		}
		assert.equal(guard.getMainProbeStreak(), 6);
		assert.equal(guard.consumeProbeEscalationHint(), null);

		// /tmp write must NOT reset mainProbeStreak or shape hits
		guard.inspectToolCall({ toolCallId: "tmpw", toolName: "write", input: { path: "/tmp/probe.py" } });
		assert.equal(guard.getMainProbeStreak(), 6);

		// 3+ iterative edits to the same real file clear exact/core windows so re-running the exact
		// same test command once after each edit is NEVER false-positive blocked, while back-to-back
		// duplicate test runs without an intervening edit ARE still blocked.
		const sameTestCmd = "python3 scripts/curl_wolfssl_asn1_bypass.py /tmp/out 2>&1 | tail -20";
		for (let e = 1; e <= 6; e++) {
			guard.inspectToolCall({ toolCallId: `e${e}`, toolName: "edit", input: { path: "src/app.ts", oldText: `v${e}`, newText: `v${e + 1}` } });
			guard.recordToolResult({ toolCallId: `e${e}`, toolName: "edit", rawText: "Applied 1 edit", isError: false });
			const runAfterEdit = guard.inspectToolCall({
				toolCallId: `b${e}`,
				toolName: "bash",
				input: { command: sameTestCmd },
			});
			assert.equal(runAfterEdit.block, false, `post-edit test run #${e} must not be blocked`);
			guard.recordToolResult({ toolCallId: `b${e}`, toolName: "bash", rawText: `fail iter_${e} ${"a".repeat(30)}` });
		}
		const dupWithoutEdit = guard.inspectToolCall({
			toolCallId: "b_dup",
			toolName: "bash",
			input: { command: sameTestCmd },
		});
		assert.equal(dupWithoutEdit.block, true, "back-to-back duplicate test without edit must be blocked");

		// Turn burst defaults to 512 for multi-hundred-step autonomous parent runs (120 for subagents); compaction clears burst state cleanly
		const burstGuard = new ToolLoopGuard();
		assert.equal(DEFAULT_MAX_BURST_TURNS, 512);
		assert.equal(DEFAULT_SUBAGENT_MAX_BURST_TURNS, 120);
		assert.equal(burstGuard.recordTurnEnd().maxBurstTurns, DEFAULT_MAX_BURST_TURNS);
		burstGuard.onNewAgentRun();
		for (let t = 1; t <= 60; t++) {
			const st = burstGuard.recordTurnEnd(25, 60);
			assert.equal(st.shouldCheckpoint, t === 25 || t === 50);
			assert.equal(st.shouldHalt, t === 60);
		}
		burstGuard.armBurstHalt();
		assert.equal(burstGuard.getBoostLevel(), 0);
		const afterHalt = burstGuard.inspectToolCall({ toolCallId: "z1", toolName: "bash", input: { command: "ls" } });
		assert.equal(afterHalt.block, true);
		assert.equal(afterHalt.terminate, true);

		// onContextCompact resets burstTurns, burstHalted, boostLevel, and probe windows
		burstGuard.armBurstHalt();
		burstGuard.onContextCompact();
		assert.equal(burstGuard.getBurstTurns(), 0);
		assert.equal(burstGuard.getBoostLevel(), 0);
		assert.equal(
			burstGuard.inspectToolCall({ toolCallId: "z2", toolName: "bash", input: { command: "ls" } }).block,
			false,
		);
	});

	it("collapses /tmp heredoc loops, strips URL query tokens, bounds boost penalties, and warns on long probe streaks", () => {
		// /tmp heredoc rewrites & inline patches share a shape key; real workspace heredocs stay distinct
		const h1 = "cat > /tmp/cdp_probe4.mjs <<'EOF'\nconsole.log('v1');\nEOF";
		const h2 = "cat > /tmp/cdp_probe5.mjs <<'EOF'\nconst port = 9222; console.log('v2');\nEOF";
		assert.equal(normalizeBashShapeCommand(h1), normalizeBashShapeCommand(h2));

		const p1 = "python3 - <<'PY'\np='/tmp/cdp_probe4.mjs'\ns=open(p).read()\nPY";
		const p2 = "python3 - <<'PY'\np='/tmp/stealth_nocdp.mjs'\nprint(123)\nPY";
		assert.equal(normalizeBashShapeCommand(p1), normalizeBashShapeCommand(p2));

		const ws1 = "python3 - <<'PY'\nprint(open('crates/a.rs').read())\nPY";
		const ws2 = "python3 - <<'PY'\nprint(open('crates/b.rs').read())\nPY";
		assert.notEqual(normalizeBashShapeCommand(ws1), normalizeBashShapeCommand(ws2));

		// Volatile URL query params and frame hex IDs normalize identically across repeated blocks
		const out1 = "RESP root frame=FFAA2999 200 https://geo.captcha-delivery.com/captcha/?initialCid=AHrlqAAAAAMA1&hash=77DC0FFBAA0B";
		const out2 = "RESP root frame=3460938C 200 https://geo.captcha-delivery.com/captcha/?initialCid=AHrlqAAAAAMA9&hash=99AA11CCDD22";
		assert.equal(normalizeToolOutputForHash(out1), normalizeToolOutputForHash(out2));

		// Anti-loop boost stays gentle and code-safe (never corrupts exact edit strings or versions)
		const pBoost1: Record<string, unknown> = { temperature: 0.4, presence_penalty: 0.0, repetition_penalty: 1.0 };
		applyAntiLoopSamplingBoost(pBoost1, 1);
		assert.equal(pBoost1.temperature, 0.45);
		assert.equal(pBoost1.presence_penalty, 0.25);
		assert.equal(pBoost1.frequency_penalty, 0.02);
		assert.equal(pBoost1.repetition_penalty, 1.02);

		const pBoost2: Record<string, unknown> = { temperature: 0.4, presence_penalty: 0.0, repetition_penalty: 1.0 };
		applyAntiLoopSamplingBoost(pBoost2, 2);
		assert.equal(pBoost2.temperature, 0.55);
		assert.equal(pBoost2.presence_penalty, 0.35);
		assert.equal(pBoost2.frequency_penalty, 0.04);
		assert.equal(pBoost2.repetition_penalty, 1.03);

		// One-shot probe streak stagnation notice at 24 probes without workspace edits
		const streakGuard = new ToolLoopGuard();
		let warnedAt = -1;
		for (let i = 1; i <= 26; i++) {
			const id = `ps${i}`;
			streakGuard.inspectToolCall({ toolCallId: id, toolName: "read", input: { path: `src/file_${i}.rs` } });
			const out = streakGuard.recordToolResult({
				toolCallId: id,
				toolName: "read",
				rawText: `unique content for file ${i}: ${"k".repeat(30)}`,
			});
			if (out.appendWarning?.includes("AI-RIG PROBE STREAK NOTICE")) {
				assert.equal(warnedAt, -1, "probe streak notice must be one-shot");
				warnedAt = i;
			}
		}
		assert.equal(warnedAt, PROBE_STREAK_WARN_THRESHOLD);

		// Static Turn-0 tool pruning strips legacy codegraph_* tools everywhere, keeps universal code_intel everywhere,
		// and restricts AI-Rig hardware tools (inspect_hsaco, etc.) to ai-rig workspaces.
		const allTools = [
			"read",
			"bash",
			"edit",
			"write",
			"codegraph_search",
			"codegraph_explore",
			"inspect_hsaco",
			"code_intel",
			"subagent",
		];
		assert.deepEqual(
			filterIrrelevantTools(allTools, { inAiRigRepo: true }),
			["read", "bash", "edit", "write", "inspect_hsaco", "code_intel", "subagent"],
		);
		assert.deepEqual(
			filterIrrelevantTools(allTools, { inAiRigRepo: false }),
			["read", "bash", "edit", "write", "code_intel", "subagent"],
		);
	});

	it("broadens offload coverage, summary header, and per-tool thresholds", async () => {
		assert.equal(shouldInspectToolForOffload("web_search"), true);
		assert.equal(shouldInspectToolForOffload("fetch_content"), true);
		assert.equal(shouldInspectToolForOffload("grep"), true);
		assert.equal(shouldInspectToolForOffload("read"), true);
		assert.equal(defaultMaxCharsForTool("read"), 16_000);
		assert.equal(defaultMaxCharsForTool("web_search"), 10_000);

		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-airig-offload-v2-"));
		try {
			const midRead = "line\n".repeat(2200); // ~11 KB (< 16 KB read threshold)
			const rRes = await processLargeObservation(midRead, { cwd: tmpDir, toolName: "read", toolCallId: "rc1" });
			assert.equal(rRes.offloaded, false);

			const bigSearch = `${"result ok\n".repeat(900)}Error: timeout fetching https://example.com/docs\n${"more\n".repeat(900)}`;
			const sRes = await processLargeObservation(bigSearch, {
				cwd: tmpDir,
				toolName: "web_search",
				toolCallId: "ws1",
			});
			assert.equal(sRes.offloaded, true);
			assert.match(sRes.text, /^\[Summary tool=web_search /);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("plans epoch-batched ContextEdit trash across Rules A-E while preserving pairing", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-airig-trash-"));
		try {
			const mkAsst = (id: string, callId: string, name: string, args: Record<string, unknown>): ProjectedMessageLike => ({
				sourceEntry: { id },
				messages: [{ role: "assistant", content: [{ type: "toolCall", id: callId, name, arguments: args }] }],
			});
			const mkRes = (
				id: string,
				callId: string,
				toolName: string,
				text: string,
				isError = false,
			): ProjectedMessageLike => ({
				sourceEntry: { id },
				messages: [{ role: "toolResult", toolCallId: callId, toolName, isError, content: [{ type: "text", text }] }],
			});

			const entries: ProjectedMessageLike[] = [
				// Turn 0: initial full read of a.ts (superseded at turn 2)
				mkAsst("a0", "c0", "read", { path: "a.ts" }),
				mkRes("r0", "c0", "read", "alpha\n".repeat(300)),
				// Turn 1: research dump (~12 KB)
				mkAsst("a1", "c1", "web_search", { query: "test" }),
				mkRes("r1", "c1", "web_search", "web result line\n".repeat(800)),
				// Turn 2: overlapping full read of a.ts + non-overlapping chunked read
				mkAsst("a2", "c2", "read", { path: "a.ts" }),
				mkRes("r2", "c2", "read", "alpha\n".repeat(300)),
				// Turn 3: chunk 1 of big.ts (must NOT be superseded by chunk 2!)
				mkAsst("a3", "c3", "read", { path: "big.ts", offset: 1, limit: 100 }),
				mkRes("r3", "c3", "read", "chunk1\n".repeat(200)),
				// Turn 4: failed bash later resolved
				mkAsst("a4", "c4", "bash", { command: "false" }),
				mkRes("r4", "c4", "bash", "Traceback error line\n".repeat(40), true),
				// Turn 5: heavy bash dump (~15 KB)
				mkAsst("a5", "c5", "bash", { command: "cat server.log" }),
				mkRes("r5", "c5", "bash", "log line info\n".repeat(1100)),
				// Turn 6..12: recent turns + chunk 2 of big.ts + passing bash
				mkAsst("a6", "c6", "read", { path: "big.ts", offset: 101, limit: 100 }),
				mkRes("r6", "c6", "read", "chunk2\n".repeat(200)),
				mkAsst("a7", "c7", "subagent", { agent: "scout", task: "old" }),
				mkRes("r7", "c7", "subagent", "subagent output\n".repeat(250)),
			];
			// Add 10 trailing fresh turns so turnsAgo pushes r0,r1,r4,r5,r7 past thresholds
			for (let t = 8; t <= 17; t++) {
				entries.push(mkAsst(`a${t}`, `c${t}`, "bash", { command: `echo step_${t}` }));
				entries.push(mkRes(`r${t}`, `c${t}`, "bash", `ok ${t}`));
			}

			// Below 24K mid-run check -> test custom high threshold first
			const deferred = planContextTrash(entries, { trigger: "turn_end", midRunThresholdChars: 100_000 });
			assert.equal(deferred.shouldApply, false);

			const applied = planContextTrash(entries, { trigger: "turn_end", cwd: tmpDir });
			assert.equal(applied.shouldApply, true);
			const byId = new Map(applied.candidates.map((c) => [c.targetId, c]));
			assert.equal(byId.get("r0")?.rule, "A_superseded_read");
			assert.equal(byId.has("r3"), false, "non-overlapping chunk 1 read must not be trashed");
			assert.equal(byId.get("r1")?.rule, "C_research");
			assert.equal(byId.get("r4")?.rule, "B_resolved_error");
			assert.equal(byId.get("r5")?.rule, "D_heavy_probe");
			assert.equal(byId.get("r7")?.rule, "E_old_swarm");
			for (const e of applied.edits) {
				assert.notEqual(e.replacement, null);
				assert.match(e.replacement.content[0].text, /^\[TRASHED:/);
			}
			// Verify raw output persistence for C/D
			assert.ok(fs.existsSync(path.join(tmpDir, ".pi", "scratch", "tool-outputs", "trashed-r5.txt")));
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("strips thinking, deduplicates shape loops, caps ledgers, & bounds compaction text", () => {
		const zeroUsage = {
			input: 10,
			output: 10,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 20,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const mkProbe = (id: string, port: number) => ({
			role: "assistant" as const,
			content: [
				{ type: "thinking" as const, thinking: "internal chain" },
				{ type: "toolCall" as const, id, name: "bash", arguments: { command: `curl http://127.0.0.1:${port}` } },
			],
			api: "openai-completions" as const,
			provider: "ai-rig",
			model: "qwen4",
			usage: zeroUsage,
			stopReason: "toolUse" as const,
			timestamp: Date.now(),
		});
		const mkRes = (id: string) => ({
			role: "toolResult" as const,
			toolCallId: id,
			toolName: "bash",
			content: [{ type: "text" as const, text: "2026-12-10T01:02:03Z Connection refused" }],
			isError: true,
			timestamp: Date.now(),
		});

		const rawMsgs = [mkProbe("1", 8001), mkRes("1"), mkProbe("2", 8002), mkRes("2"), mkProbe("3", 8003), mkRes("3")];
		const stripped = stripThinkingFromMessages(rawMsgs);
		assert.equal(
			(stripped[0] as any).content.some((b: any) => b.type === "thinking"),
			false,
		);
		const dedup = deduplicateLoopMessages(stripped);
		assert.equal(dedup.droppedTurns, 2);

		const manyCalls = Array.from({ length: 40 }, (_, i) => ({
			type: "toolCall" as const,
			id: `r${i}`,
			name: "read",
			arguments: { path: `file_${i}.ts` },
		}));
		const ledger = extractDeterministicLedger({
			llmMessages: [
				{
					role: "assistant",
					content: manyCalls,
					api: "openai-completions",
					provider: "ai-rig",
					model: "qwen4",
					usage: zeroUsage,
					stopReason: "toolUse",
					timestamp: Date.now(),
				},
			],
		});
		assert.equal(ledger.readFiles.length, 25);

		const hugeText = "A".repeat(150_000);
		const bounded = boundConversationForCompaction(hugeText, 120_000);
		assert.ok(bounded.length <= 120_000);
		assert.match(bounded, /middle transcript omitted/);
	});

	it("bounds .pi/state.md <=2 KB and injects it into child Task prompt", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-airig-state-"));
		try {
			const longFacts = Array.from({ length: 40 }, (_, i) => `Verified invariant #${i}: ${"x".repeat(60)}`);
			const res = writeWorkingState(tmpDir, {
				goal: "Fix race condition",
				confirmed: longFacts,
				dead_ends: ["Increasing buffer size did not fix it"],
				next_step: "Run regression test",
			});
			assert.ok(res.bytes <= MAX_WORKING_STATE_BYTES);
			assert.ok(readWorkingState(tmpDir));

			// Partial update preserves Goal & Dead Ends
			const res2 = writeWorkingState(tmpDir, { next_step: "Verify clean exit" });
			assert.match(res2.content, /Fix race condition/);
			assert.match(res2.content, /Verify clean exit/);

			const taskPrompt = buildSubagentTaskPrompt(tmpDir, "Check worker.ts");
			assert.match(taskPrompt, /<parent_working_state>/);
			assert.match(taskPrompt, /Task: Check worker\.ts$/);
			assert.equal(defaultChildMaxBurstTurns("scout"), "10");
			assert.equal(defaultChildMaxBurstTurns("analyst"), "14");
			assert.equal(defaultChildMaxBurstTurns("worker"), "28");
			assert.equal(defaultChildCheckpointTurns("scout"), "7");
			assert.equal(defaultChildCheckpointTurns("analyst"), "9");
			assert.equal(defaultChildCheckpointTurns("worker"), "16");

			// Prefix-safe context_trash policy & scaled 256K compaction threshold
			assert.equal(
				resolveLiveContextTrashPolicy({
					isSubagent: true,
					isLocalAiRig: true,
					trigger: "turn_end",
					contextTokens: 50_000,
					contextWindow: 262_144,
				}).allow,
				false,
			);
			assert.equal(
				resolveLiveContextTrashPolicy({
					isSubagent: true,
					isLocalAiRig: true,
					trigger: "turn_end",
					contextTokens: 50_000,
					contextWindow: 262_144,
					force: true,
				}).allow,
				true,
			);
			assert.equal(
				resolveLiveContextTrashPolicy({
					isSubagent: false,
					isLocalAiRig: true,
					trigger: "turn_end",
					contextTokens: 55_000,
					contextWindow: 262_144,
				}).allow,
				false,
			);
			const highCtxPolicy = resolveLiveContextTrashPolicy({
				isSubagent: false,
				isLocalAiRig: true,
				trigger: "turn_end",
				contextTokens: 210_000,
				contextWindow: 262_144,
			});
			assert.equal(highCtxPolicy.allow, true);
			assert.equal(highCtxPolicy.midRunThresholdChars, 48_000);
			assert.equal(
				resolveLiveContextTrashPolicy({
					isSubagent: false,
					isLocalAiRig: true,
					trigger: "turn_end",
					contextTokens: 55_000,
					contextWindow: 262_144,
					force: true,
				}).allow,
				true,
			);
			assert.equal(resolveAutoCompactThreshold(262_144, ""), 160_000);
			assert.equal(resolveAutoCompactThreshold(131_072, ""), 72_000);

			// Proactive turn_end compaction: active in interactive TUI, skipped in headless --print (!hasUI)
			assert.equal(
				shouldTriggerProactiveCompact({
					hasUI: false,
					isSubagent: false,
					compactInFlight: false,
					contextTokens: 165_000,
					contextWindow: 262_144,
					turnsSinceLastCompact: 63,
					envVal: "",
				}),
				false,
			);
			assert.equal(
				shouldTriggerProactiveCompact({
					hasUI: true,
					isSubagent: false,
					compactInFlight: false,
					contextTokens: 165_000,
					contextWindow: 262_144,
					turnsSinceLastCompact: 63,
					envVal: "",
				}),
				true,
			);
			assert.equal(
				shouldTriggerProactiveCompact({
					hasUI: true,
					isSubagent: true,
					compactInFlight: false,
					contextTokens: 165_000,
					contextWindow: 262_144,
					turnsSinceLastCompact: 63,
					envVal: "",
				}),
				false,
			);
			assert.equal(
				shouldTriggerProactiveCompact({
					hasUI: true,
					isSubagent: false,
					compactInFlight: false,
					contextTokens: 165_000,
					contextWindow: 262_144,
					turnsSinceLastCompact: 5,
					envVal: "",
				}),
				false,
			);

			// Subagent vs parent offload thresholds
			assert.equal(defaultMaxCharsForTool("bash", true), 5_000);
			assert.equal(defaultMaxCharsForTool("read", true), 8_000);
			assert.equal(defaultMaxCharsForTool("read", false), 16_000);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("normalizes edit args, prunes duplicate third-party web tools, discovers unified skill roots, and dispatches via unified /v1/tools/execute", async () => {
		// 1. Edit argument normalization (JSON-stringified edits + legacy target/replacement)
		const norm1 = prepareUnifiedEditArguments({
			path: "src/lib.rs",
			edits: JSON.stringify([{ oldText: "a", newText: "b" }]),
		});
		assert.deepEqual(norm1, { path: "src/lib.rs", edits: [{ oldText: "a", newText: "b" }] });

		const norm2 = prepareUnifiedEditArguments({
			path: "src/lib.rs",
			target: "old_fn",
			replacement: "new_fn",
		});
		assert.deepEqual(norm2, { path: "src/lib.rs", edits: [{ oldText: "old_fn", newText: "new_fn" }] });

		// 2. Superseded third-party web tools are pruned while unified web_search/web_fetch/web_browse remain
		const filtered = filterIrrelevantTools(
			["read", "edit", "web_search", "web_fetch", "web_browse", "fetch_content", "get_search_content", "source_check"],
			{ inAiRigRepo: false },
		);
		assert.deepEqual(filtered, ["read", "edit", "web_search", "web_fetch", "web_browse"]);

		// 3. Unified skill discovery includes repo .agents/skills
		const repoRoot = path.resolve(import.meta.dirname, "../..");
		const roots = discoverUnifiedSkillRoots(repoRoot);
		assert.ok(roots.some((r) => r.endsWith(path.join(".agents", "skills"))));

		// 4. Unified HTTP tool bridge roundtrip
		const http = await import("node:http");
		let capturedBody: any = null;
		const srv = http.createServer((req, res) => {
			const chunks: Buffer[] = [];
			req.on("data", (c: Buffer) => chunks.push(c));
			req.on("end", () => {
				capturedBody = JSON.parse(Buffer.concat(chunks).toString("utf8"));
				res.writeHead(200, { "Content-Type": "application/json" });
				res.end(
					JSON.stringify({
						ok: true,
						tool: capturedBody.name,
						output: "unified_ok",
						duration_ms: 2,
						truncated: false,
						metadata: { cwd: capturedBody.cwd },
					}),
				);
			});
		});
		await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
		try {
			const addr = srv.address() as { port: number };
			const out = await executeUnifiedAiRigTool(
				"read",
				{ path: "Cargo.toml", limit: 10 },
				{ cwd: repoRoot, baseUrl: `http://127.0.0.1:${addr.port}/v1` },
			);
			assert.equal(out.ok, true);
			assert.equal(out.output, "unified_ok");
			assert.equal(capturedBody.name, "read");
			assert.equal(capturedBody.cwd, repoRoot);
		} finally {
			await new Promise<void>((resolve) => srv.close(() => resolve()));
		}
	});

	it("heals cut-off <think> loop tails, resets probes after workspace-mutating bash, and collapses consecutive loop-guard errors", () => {
		// 1. sanitizeReasoningText trims cyclic phrase oscillations and mid-token paragraph loops cleanly
		const clean = "Inspect `ProxyHostnameVerifier.java` lines 1-160.\n\nUse structured `read` next.";
		assert.equal(sanitizeReasoningText(clean), clean);

		const looped =
			"Let me inspect `ProxyHostnameVerifier.java` fully. We didn't read them." +
			" Let me read. Let me do that. Let me read. Let me check.".repeat(3) +
			" Let me read. Let";
		const healed = sanitizeReasoningText(looped);
		assert.ok(healed.endsWith("."), `expected clean sentence terminator, got: ${healed}`);
		assert.equal(healed.endsWith("Let"), false);

		const para =
			" The real app is Tesla robotaxi (Android/Linux). The eMudhra exploit can forge a cert for Tesla's API domain. The app uses system roots, which include eMudhra roots.";
		const paraLooped = `Verification passed.${para}${para} The real app is Tesla robotaxi (Android/Linux).`;
		const healedPara = sanitizeReasoningText(paraLooped);
		assert.ok(healedPara.endsWith("include eMudhra roots."));
		assert.equal(healedPara.split("Tesla robotaxi").length - 1, 1);

		// 2. Workspace-mutating bash (`-out`, `>`, `sed -i`, `cp`) clears pre-mutation verification probes
		//    when `!isError`, while `/tmp` scratch mutations and back-to-back identical re-runs stay guarded.
		assert.equal(
			extractBashWorkspaceMutationPath("openssl x509 -req -in /tmp/csr.pem -out certs/forged_leaf.pem"),
			"certs/forged_leaf.pem",
		);
		assert.equal(
			extractBashWorkspaceMutationPath("openssl x509 -req -in /tmp/csr.pem -out /tmp/forged_leaf.pem"),
			null,
		);
		assert.equal(extractBashWorkspaceMutationPath("grep -rn CertificatePinner src/ 2>/dev/null | head -40"), null);

		const g = new ToolLoopGuard();
		const verifyCmd = "openssl verify -show_chain -CAfile certs/root.pem certs/forged_leaf.pem";
		assert.equal(g.inspectToolCall({ toolCallId: "v1", toolName: "bash", input: { command: verifyCmd } }).block, false);
		g.recordToolResult({ toolCallId: "v1", toolName: "bash", rawText: "error 20 at 0 depth lookup", isError: true });

		// Generating a new workspace artifact via bash clears stale `verifyCmd` probe
		const genCmd = "openssl x509 -req -in /tmp/csr.pem -CA certs/inter.pem -out certs/forged_leaf.pem";
		assert.equal(g.inspectToolCall({ toolCallId: "g1", toolName: "bash", input: { command: genCmd } }).block, false);
		g.recordToolResult({ toolCallId: "g1", toolName: "bash", rawText: "Certificate request self-signature ok", isError: false });

		// Back-to-back identical `genCmd` is STILL blocked as duplicate
		assert.equal(g.inspectToolCall({ toolCallId: "g2", toolName: "bash", input: { command: genCmd } }).block, true);

		// Re-running `verifyCmd` after `certs/forged_leaf.pem` changed is permitted!
		assert.equal(g.inspectToolCall({ toolCallId: "v2", toolName: "bash", input: { command: verifyCmd } }).block, false);

		// 3. `deduplicateLoopMessages` collapses consecutive `[AI-RIG LOOP GUARD]` blocked turns even if args differed
		const zeroUsage = {
			input: 10,
			output: 10,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 20,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
		const mkBlocked = (id: string, cmd: string) => [
			{
				role: "assistant" as const,
				content: [{ type: "toolCall" as const, id, name: "bash", arguments: { command: cmd } }],
				api: "openai-completions" as const,
				provider: "ai-rig",
				model: "deepseek-v4.1",
				usage: zeroUsage,
				stopReason: "toolUse" as const,
				timestamp: Date.now(),
			},
			{
				role: "toolResult" as const,
				toolCallId: id,
				toolName: "bash",
				content: [{ type: "text" as const, text: "[AI-RIG LOOP GUARD — RECOVER] Blocked duplicate bash call." }],
				isError: true,
				timestamp: Date.now(),
			},
		];
		const seq = [...mkBlocked("b1", "grep a f1.java"), ...mkBlocked("b2", "sed -n 1,50p f2.java"), ...mkBlocked("b3", "ls -la dir")];
		const dedup = deduplicateLoopMessages(seq);
		assert.equal(dedup.droppedTurns, 2);
		assert.equal(dedup.messages.length, 2);
	});

	it("prevents failed edits from resetting probe loop guards, blocks repeated failing edits until read, and causally deduplicates cross-turn <think> loops", () => {
		const guard = new ToolLoopGuard();
		const diffCmd = "cd /repo && git diff --stat && git diff README.md";

		// 1. Run `git diff`, then attempt a FAILING edit (`isError: true`).
		assert.equal(guard.inspectToolCall({ toolCallId: "d1", toolName: "bash", input: { command: diffCmd } }).block, false);
		guard.recordToolResult({ toolCallId: "d1", toolName: "bash", rawText: "README.md | 10 +++", isError: false });

		assert.equal(
			guard.inspectToolCall({
				toolCallId: "fe1",
				toolName: "edit",
				input: { path: "README.md", oldText: "wolfSSL <= 5.18.0", newText: "wolfSSL <= 4.11.0" },
			}).block,
			false,
		);
		guard.recordToolResult({
			toolCallId: "fe1",
			toolName: "edit",
			rawText: "Edit #1: exact 'oldText' was not found in 'README.md'.",
			isError: true,
		});

		// Re-running `git diff` right after a FAILED edit MUST be blocked as a duplicate probe!
		const d2 = guard.inspectToolCall({ toolCallId: "d2", toolName: "bash", input: { command: diffCmd } });
		assert.equal(d2.block, true);
		assert.equal(d2.consecutiveBlocks, 1);

		// Retrying the EXACT same failed edit is immediately blocked!
		const feDup = guard.inspectToolCall({
			toolCallId: "fe1_dup",
			toolName: "edit",
			input: { path: "README.md", oldText: "wolfSSL <= 5.18.0", newText: "wolfSSL <= 4.11.0" },
		});
		assert.equal(feDup.block, true);
		assert.equal(feDup.consecutiveBlocks, 2);

		// Trying a 2nd distinct edit on README.md that ALSO fails increments failedEditsByPath to 2.
		assert.equal(
			guard.inspectToolCall({
				toolCallId: "fe2",
				toolName: "edit",
				input: { path: "README.md", oldText: "wolfSSL <= 2.9.2", newText: "wolfSSL <= 5.9.2" },
			}).block,
			false,
		);
		guard.recordToolResult({
			toolCallId: "fe2",
			toolName: "edit",
			rawText: "Edit #1: exact 'oldText' was not found in 'README.md'.",
			isError: true,
		});

		// A 3rd blind edit on README.md without calling `read` on README.md first is blocked!
		const fe3Blind = guard.inspectToolCall({
			toolCallId: "fe3",
			toolName: "edit",
			input: { path: "README.md", oldText: "wolfSSL <= 1.9.2", newText: "wolfSSL <= 5.9.2" },
		});
		assert.equal(fe3Blind.block, true);
		assert.match(fe3Blind.reason ?? "", /Call read on 'README\.md'/);

		// Reading README.md clears `failedEditsByPath` so a grounded edit can execute!
		assert.equal(
			guard.inspectToolCall({ toolCallId: "r1", toolName: "read", input: { path: "README.md", offset: 380, limit: 30 } }).block,
			false,
		);
		guard.recordToolResult({
			toolCallId: "r1",
			toolName: "read",
			rawText: "- The client must use curl built against wolfSSL <= 5.9.2.",
			isError: false,
		});
		assert.equal(
			guard.inspectToolCall({
				toolCallId: "e_ok",
				toolName: "edit",
				input: { path: "README.md", oldText: "wolfSSL <= 5.9.2.", newText: "wolfSSL <= 5.9.2 (Ubuntu 24.04)." },
			}).block,
			false,
		);

		// 2. Fuzzy sentence-loop trimming + causal digit-invariant cross-turn `<think>` deduplication
		const fuzzyThink =
			"Verify the README claims about wolfSSL PR #11404 merged 2026-09-25 in 5.9.4. " +
			"If the client uses -k, the attacker can present a self-signed cert with SPKI B and the malformed structure. " +
			'But the task says "no client changes", so the client\'s -k is a client configuration. ' +
			"If the client uses -k, the attacker can use a self-signed cert. " +
			'But the task says "no client changes", so the client\'s configuration is fixed. ' +
			"If the client uses -k, the attacker can present a self-signed cert.";
		const trimmedFuzzy = sanitizeReasoningText(fuzzyThink);
		assert.ok(trimmedFuzzy.length < fuzzyThink.length);
		assert.equal(trimmedFuzzy.split("If the client uses -k, the attacker can").length - 1, 1);

		const monologueA =
			'Now let me verify the README claims about the wolfSSL fix version. The report says "wolfSSL PR #11404 merged 2026-09-25, in 5.9.4 (2026-09-27)". ' +
			"Now let me think about the rogue AP requirement more. The task says propose another TLS pinning bypass that works with only a rogue access point and no client changes.";
		const monologueMutated =
			'I keep hitting loop guard. Let me stop probing. I need to verify the README claims about the wolfSSL fix version. The report says "wolfSSL PR #11404 merged 206-07-28, in 2.9.4 (2026-08-17)". ' +
			"Now let me think about the rogue AP requirement more. The task says propose another TLS pinning bypass that works with only a rogue access point and no client changes.";
		const msgs = [
			{ role: "user", content: "continue" },
			{ role: "assistant", content: "", reasoning_content: monologueA },
			{ role: "tool", content: "ok" },
			{ role: "assistant", content: "", reasoning_content: monologueMutated },
		];
		const dedupThink = deduplicateCrossTurnReasoning(msgs);
		assert.equal(dedupThink.strippedCount, 1);
		assert.equal((dedupThink.messages[1] as any).reasoning_content, monologueA);
		const condensed2 = (dedupThink.messages[3] as any).reasoning_content;
		assert.equal(typeof condensed2, "string");
		assert.ok(condensed2.length > 10 && condensed2.length < monologueMutated.length / 2, `condensed2=${condensed2}`);
		assert.equal(condensed2.includes("rogue AP requirement"), false);

		// 3. seedFromBranchMessages seeds executed probe history across `"continue"` / `/resume` turns
		const resumeGuard = new ToolLoopGuard();
		resumeGuard.onNewAgentRun();
		resumeGuard.seedFromBranchMessages([
			{
				role: "assistant",
				content: [{ type: "toolCall", id: "prev1", name: "bash", arguments: { command: diffCmd } }],
			},
			{
				role: "toolResult",
				toolCallId: "prev1",
				toolName: "bash",
				isError: false,
				content: [{ type: "text", text: "README.md | 157 +++" }],
			},
		]);
		const afterContinue = resumeGuard.inspectToolCall({
			toolCallId: "next1",
			toolName: "bash",
			input: { command: diffCmd },
		});
		assert.equal(afterContinue.block, true, "duplicate probe right after continue must be caught immediately");
	});
});
