import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { discoverAgents } from "../src/agents.ts";
import { appendDeterministicLedgerBlocks, extractDeterministicLedger } from "../src/compaction.ts";
import { offloadLargeObservation, shouldInspectToolForOffload } from "../src/offload.ts";
import {
	computeSubagentBudget,
	type AiRigTelemetry,
	isPrivateOrLoopbackUrl,
	resolveAiRigOrigin,
	stripReasoningScratchpads,
} from "../src/telemetry.ts";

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
	});

	it("strips reasoning scratchpad tags cleanly", () => {
		assert.equal(stripReasoningScratchpads("<think>hidden</think>\n## Goal\nShip it."), "## Goal\nShip it.");
	});
});

describe("pi-ai-rig built-in agents & offload", () => {
	it("discovers all 4 built-in agents", () => {
		const builtinDir = path.resolve(import.meta.dirname, "../agents");
		const res = discoverAgents(os.tmpdir(), "user", builtinDir);
		const names = res.agents.map((a) => a.name).sort();
		assert.ok(names.includes("scout"));
		assert.ok(names.includes("analyst"));
		assert.ok(names.includes("reviewer"));
		assert.ok(names.includes("worker"));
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
});
