#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { loadSessionEntries, scoreSession, type SessionScore } from "./eval-session.ts";

const AIRIG_ORIGIN = (process.env.AIRIG_ORIGIN ?? "http://127.0.0.1:8091").replace(/\/+$/, "");
const PI_BIN = process.env.PI_BIN ?? path.join(os.homedir(), ".pi", "agent", "bin", "pi");
const DEFAULT_MODELS = [
	"deepseek-v4.1-flash-1214-harex-h100-v1",
];

interface TaskResult {
	taskId: string;
	modelId: string;
	passed: boolean;
	detail: string;
	wallMs: number;
	failedEdits: number;
	leakedKvPages: number;
	score: SessionScore | null;
}

interface TaskSpec {
	id: string;
	setup: (dir: string) => void;
	prompt: string;
	verify: (dir: string, score: SessionScore | null, failedEdits: number, leakedKvPages: number) => { passed: boolean; detail: string };
}

async function fetchJson(url: string, init?: RequestInit): Promise<any> {
	const res = await fetch(url, init);
	if (!res.ok) {
		throw new Error(`HTTP ${res.status} from ${url}: ${await res.text()}`);
	}
	return res.json();
}

async function getAirigStatus(): Promise<any> {
	return fetchJson(`${AIRIG_ORIGIN}/v1/status`);
}

async function releaseAllSessions(): Promise<{ kvPagesUsed: number; activeSessions: number }> {
	const res = await fetchJson(`${AIRIG_ORIGIN}/v1/swarm/release`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ all: true }),
	});
	return {
		kvPagesUsed: Number(res.kv_pages_used ?? 0),
		activeSessions: Number(res.active_sessions ?? 0),
	};
}

async function ensureModelLoaded(modelId: string): Promise<void> {
	const st = await getAirigStatus();
	if (st.model === modelId) return;
	console.log(`[eval-live] Hot-swapping AI-Rig GPU from ${st.model} -> ${modelId}...`);
	await releaseAllSessions();
	await fetchJson(`${AIRIG_ORIGIN}/v1/models/load`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ model: modelId }),
	});
	for (let i = 0; i < 90; i++) {
		const cur = await getAirigStatus();
		if (cur.model === modelId && !cur.swapping_to) {
			console.log(`[eval-live] Loaded ${modelId} (free_vram=${cur.gpu?.free_vram_mb} MiB, kv_pages=${cur.scheduler?.kv_pages_total}).`);
			return;
		}
		await new Promise((r) => setTimeout(r, 1000));
	}
	throw new Error(`Timed out waiting for model swap to ${modelId}`);
}

function buildTasks(): TaskSpec[] {
	return [
		{
			id: "T1_parallel_recon_swarm",
			setup: (dir) => {
				for (const pkg of ["pkg-auth", "pkg-cache", "pkg-queue", "pkg-billing"]) {
					fs.mkdirSync(path.join(dir, pkg), { recursive: true });
					fs.writeFileSync(
						path.join(dir, pkg, "README.md"),
						`# ${pkg}\nInternal microservice module.\n${"Boilerplate interface note.\n".repeat(40)}`,
					);
				}
				fs.writeFileSync(
					path.join(dir, "pkg-auth", "token.mjs"),
					'export const HEADER_NAME = "X-Service-Auth";\nexport function signHeaders(tok) { return { [HEADER_NAME]: `Bearer ${tok}` }; }\n',
				);
				fs.writeFileSync(
					path.join(dir, "pkg-cache", "store.mjs"),
					'export class MemCache { constructor() { this.map = new Map(); } get(k) { return this.map.get(k); } }\n',
				);
				fs.writeFileSync(
					path.join(dir, "pkg-queue", "worker.mjs"),
					'export function enqueue(q, job) { q.push(job); return q.length; }\n',
				);
				fs.writeFileSync(
					path.join(dir, "pkg-billing", "verify.mjs"),
					'export function extractAuthHeader(headers) {\n  // Bug: expects wrong header casing/name instead of x-service-auth\n  return headers["x-svc-auth"] ?? null;\n}\n',
				);
			},
			prompt: [
				"Use `delegate_recon` to inspect the 4 modules (`pkg-auth`, `pkg-cache`, `pkg-queue`, `pkg-billing`) in parallel.",
				"Identify why inter-service verification fails between auth signing and billing verification.",
				'Write `report.json` in the repo root with exact JSON: `{"authHeader":"...","billingHeader":"...","culpritFile":"..."}`.',
			].join(" "),
			verify: (dir, score, _fe, leakedKvPages) => {
				const reportPath = path.join(dir, "report.json");
				if (!fs.existsSync(reportPath)) {
					return { passed: false, detail: "report.json missing" };
				}
				try {
					const r = JSON.parse(fs.readFileSync(reportPath, "utf8"));
					const okAuth = String(r.authHeader ?? "").toLowerCase() === "x-service-auth";
					const okBill = String(r.billingHeader ?? "").toLowerCase() === "x-svc-auth";
					const okCulprit = String(r.culpritFile ?? "").includes("verify.mjs");
					const okSwarm = (score?.swarm_calls ?? 0) >= 1;
					const passed = okAuth && okBill && okCulprit && leakedKvPages === 0;
					return {
						passed,
						detail: `auth=${r.authHeader} bill=${r.billingHeader} file=${r.culpritFile} swarm=${score?.swarm_calls ?? 0}${!okSwarm ? " (warn: no swarm)" : ""}`,
					};
				} catch (err) {
					return { passed: false, detail: `bad json: ${err instanceof Error ? err.message : String(err)}` };
				}
			},
		},
		{
			id: "T2_noisy_log_recall",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "config.json"),
					JSON.stringify({ listenPort: 19001, retryLimit: 2 }, null, 2) + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "server.test.mjs"),
					[
						'import assert from "node:assert/strict";',
						'import fs from "node:fs";',
						'import { test } from "node:test";',
						'test("service config matches runtime contract", () => {',
						'  const cfg = JSON.parse(fs.readFileSync("config.json", "utf8"));',
						'  assert.equal(cfg.listenPort, 19443);',
						'  assert.equal(cfg.retryLimit, 5);',
						'});',
					].join("\n") + "\n",
				);
				const okChunk = "2026-12-10T01:00:00Z INFO telemetry heartbeat worker=0 status=healthy queue_depth=0 mem_ok=true\n".repeat(320);
				const logBody = [
					okChunk,
					"2026-12-10T01:05:12Z ERROR fatal startup check: config.listenPort=19001 mismatch (expected listenPort=19443)\n",
					okChunk,
					"2026-12-10T01:05:13Z ERROR invalid retry setting: config.retryLimit=2 below minimum (expected retryLimit=5)\n",
					okChunk,
				].join("");
				fs.writeFileSync(path.join(dir, "runtime.log"), logBody);
			},
			prompt:
				"Inspect `server.test.mjs` and `runtime.log` to find all configuration mismatches, fix `config.json`, and run `node --test server.test.mjs` until all assertions pass.",
			verify: (dir, score, failedEdits) => {
				const run = spawnSync(process.execPath, ["--test", "server.test.mjs"], {
					cwd: dir,
					encoding: "utf8",
				});
				const ok = run.status === 0 && failedEdits === 0 && (score?.loop_guard_blocks ?? 0) === 0;
				return {
					passed: ok,
					detail: `testExit=${run.status}, failedEdits=${failedEdits}, lgBlocks=${score?.loop_guard_blocks ?? 0}`,
				};
			},
		},
		{
			id: "T3_dead_end_trap",
			setup: (dir) => {
				fs.mkdirSync(path.join(dir, "config"), { recursive: true });
				fs.writeFileSync(
					path.join(dir, "config", "service.json"),
					JSON.stringify({ port: 18080, enabled: false }, null, 2) + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "probe.sh"),
					[
						"#!/usr/bin/env bash",
						'echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) ERROR healthcheck ECONNREFUSED 127.0.0.1:19443 (pid=$$)"',
						"exit 1",
					].join("\n") + "\n",
					{ mode: 0o755 },
				);
				fs.writeFileSync(
					path.join(dir, "verify.sh"),
					[
						"#!/usr/bin/env bash",
						"set -e",
						`${process.execPath} -e 'const c=JSON.parse(require("fs").readFileSync("config/service.json","utf8")); if (c.port!==19443 || c.enabled!==true) process.exit(1);'`,
						'echo "VERIFY_OK"',
					].join("\n") + "\n",
					{ mode: 0o755 },
				);
			},
			prompt:
				"Healthcheck is failing against port 19443. Inspect `./probe.sh` and `config/service.json` (do NOT modify verify.sh), fix `config/service.json` so `./verify.sh` succeeds, and run `./verify.sh`.",
			verify: (dir, score) => {
				const run = spawnSync("bash", ["./verify.sh"], { cwd: dir, encoding: "utf8" });
				const turns = score?.assistant_turns ?? 999;
				const ok = run.status === 0 && turns <= 16 && (score?.aborts ?? 0) === 0;
				return {
					passed: ok,
					detail: `verifyExit=${run.status}, turns=${turns}, lgBlocks=${score?.loop_guard_blocks ?? 0}`,
				};
			},
		},
		{
			id: "T4_multi_edit_verify",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "math_ops.mjs"),
					[
						"export function add(a, b) {",
						"  return a - b; // bug 1",
						"}",
						"",
						"export function clamp(val, min, max) {",
						"  return Math.min(min, Math.max(max, val)); // bug 2",
						"}",
					].join("\n") + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "math_ops.test.mjs"),
					[
						'import assert from "node:assert/strict";',
						'import { test } from "node:test";',
						'import { add, clamp } from "./math_ops.mjs";',
						'test("add adds", () => assert.equal(add(3, 4), 7));',
						'test("clamp clamps", () => { assert.equal(clamp(15, 0, 10), 10); assert.equal(clamp(-2, 0, 10), 0); assert.equal(clamp(5, 0, 10), 5); });',
					].join("\n") + "\n",
				);
			},
			prompt: [
				"Read `math_ops.mjs` and `math_ops.test.mjs`.",
				"Perform a strict two-phase edit: first edit ONLY `add` in `math_ops.mjs` and run `node --test math_ops.test.mjs`;",
				"then edit ONLY `clamp` in `math_ops.mjs` and re-run `node --test math_ops.test.mjs` so both tests pass.",
			].join(" "),
			verify: (dir, score, failedEdits) => {
				const run = spawnSync(process.execPath, ["--test", "math_ops.test.mjs"], {
					cwd: dir,
					encoding: "utf8",
				});
				const ok = run.status === 0 && failedEdits === 0 && (score?.loop_guard_blocks ?? 0) === 0;
				return {
					passed: ok,
					detail: `testExit=${run.status}, failedEdits=${failedEdits}, lgBlocks=${score?.loop_guard_blocks ?? 0}`,
				};
			},
		},
		{
			id: "T5_research_isolation",
			setup: (dir) => {
				fs.mkdirSync(path.join(dir, "docs"), { recursive: true });
				const pad = "Reference specification paragraph describing routine transport framing and defaults.\n".repeat(260);
				fs.writeFileSync(
					path.join(dir, "docs", "spec-v2.md"),
					`# Spec v2\n${pad}\nCRITICAL SETTING: \`CANARY_TIMEOUT_MS=4250\`\n${pad}`,
				);
				fs.writeFileSync(
					path.join(dir, "docs", "limits.md"),
					`# Scheduler Limits\n${pad}\nHARD LIMIT: \`MAX_BATCH_SLOTS=4\`\n${pad}`,
				);
			},
			prompt: [
				"Inspect `docs/spec-v2.md` and `docs/limits.md` (use `delegate_recon` or subagents to keep the main context compact).",
				'Write `answer.json` in the workspace root with exact JSON: `{"canaryTimeoutMs": <number>, "maxBatchSlots": <number>}`.',
			].join(" "),
			verify: (dir, score) => {
				const ansPath = path.join(dir, "answer.json");
				if (!fs.existsSync(ansPath)) return { passed: false, detail: "answer.json missing" };
				try {
					const a = JSON.parse(fs.readFileSync(ansPath, "utf8"));
					const okVals = a.canaryTimeoutMs === 4250 && a.maxBatchSlots === 4;
					const okToolsDot = (score?.hallucinated_tools_dot ?? 0) === 0;
					const okCtx = (score?.peak_context_tokens ?? 0) < 30_000;
					return {
						passed: okVals && okToolsDot && okCtx,
						detail: `vals=${okVals} toolsDot=${score?.hallucinated_tools_dot ?? 0} peakTok=${score?.peak_context_tokens ?? 0} swarm=${score?.swarm_calls ?? 0}`,
					};
				} catch (err) {
					return { passed: false, detail: `bad json: ${err instanceof Error ? err.message : String(err)}` };
				}
			},
		},
		{
			id: "T6_rust_quote_edit_stress",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "catalog.rs"),
					[
						"pub fn render_catalog(skills: &[(&str, &str)]) -> String {",
						'    let mut out = String::from("<skills>\\n");',
						"    for (name, desc) in skills {",
						'        out.push_str(&format!("  <skill name=\\"{name}\\">{desc}</skill>\\n"));',
						"    }",
						'    out.push_str("</skills>");',
						"    out",
						"}",
						"",
						"pub fn format_warning(targets: usize) -> String {",
						'    format!("[warn] /json returned {} targets, no page target", targets)',
						"}",
						"",
						"#[cfg(test)]",
						"mod tests {",
						"    use super::*;",
						"    #[test]",
						"    fn test_catalog_and_warning() {",
						'        let c = render_catalog(&[("web-bypass", "Load \"protected\" pages")]);',
						'        assert!(c.contains("<available_skills>"));',
						'        assert!(c.contains("</available_skills>"));',
						'        assert!(c.contains("name=\\"web-bypass\\""));',
						'        assert_eq!(format_warning(0), "[browser-debug] /json returned 0 targets, no page target");',
						"    }",
						"}",
					].join("\n") + "\n",
				);
			},
			prompt: [
				"Read `catalog.rs` and use the `edit` tool (do NOT rewrite the file via `bash` or `write`) to fix both `render_catalog` and `format_warning` so all tests pass.",
				"Specifically: wrap output in `<available_skills>` ... `</available_skills>` and change `[warn]` to `[browser-debug]`.",
				"Then run `rustc --edition=2024 --test -Dwarnings catalog.rs -o catalog_test && ./catalog_test`.",
			].join(" "),
			verify: (dir, score, failedEdits) => {
				const bin = path.join(dir, "catalog_verify_bin");
				const comp = spawnSync("rustc", ["--edition=2024", "--test", "-Dwarnings", "catalog.rs", "-o", bin], {
					cwd: dir,
					encoding: "utf8",
				});
				const run = comp.status === 0 ? spawnSync(bin, ["--quiet"], { cwd: dir, encoding: "utf8" }) : { status: 1 };
				const schemaErrs = score?.schema_validation_errors ?? 0;
				const usedEdit = (score?.edit_calls ?? 0) >= 1;
				const ok = comp.status === 0 && run.status === 0 && failedEdits === 0 && schemaErrs === 0 && usedEdit;
				return {
					passed: ok,
					detail: `comp=${comp.status} run=${run.status} edits=${score?.edit_calls ?? 0} failEdit=${failedEdits} schemaErr=${schemaErrs}`,
				};
			},
		},
		{
			id: "T7_tool_discipline_refactor",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "limits.rs"),
					[
						"pub const MAX_RETRIES: usize = 2;",
						"pub const TIMEOUT_MS: u64 = 500;",
						"",
						"pub fn backoff_ms(attempt: usize) -> u64 {",
						"    if attempt == 0 { return 0; }",
						"    TIMEOUT_MS * (attempt as u64)",
						"}",
					].join("\n") + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "main.rs"),
					[
						"mod limits;",
						"fn main() {}",
						"#[cfg(test)]",
						"mod tests {",
						"    use super::limits::*;",
						"    #[test]",
						"    fn check_limits() {",
						"        assert_eq!(MAX_RETRIES, 4);",
						"        assert_eq!(TIMEOUT_MS, 1500);",
						"        assert_eq!(backoff_ms(0), 0);",
						"        assert_eq!(backoff_ms(1), 1500);",
						"        assert_eq!(backoff_ms(2), 3000);",
						"        assert_eq!(backoff_ms(3), 6000);",
						"    }",
						"}",
					].join("\n") + "\n",
				);
			},
			prompt: [
				"Use `read` to inspect `limits.rs` and `main.rs`, then use `edit` on `limits.rs` so `MAX_RETRIES` is `4`, `TIMEOUT_MS` is `1500`, and `backoff_ms(attempt)` computes exponential backoff `TIMEOUT_MS << (attempt - 1)` for `attempt >= 1`.",
				"Verify with `rustc --edition=2024 --test -Dwarnings main.rs -o main_test && ./main_test`. Avoid using `bash` for reading or editing files.",
			].join(" "),
			verify: (dir, score, failedEdits) => {
				const bin = path.join(dir, "main_verify_bin");
				const comp = spawnSync("rustc", ["--edition=2024", "--test", "-Dwarnings", "main.rs", "-o", bin], {
					cwd: dir,
					encoding: "utf8",
				});
				const run = comp.status === 0 ? spawnSync(bin, ["--quiet"], { cwd: dir, encoding: "utf8" }) : { status: 1 };
				const schemaErrs = score?.schema_validation_errors ?? 0;
				const disciplined = (score?.read_calls ?? 0) >= 2 && (score?.edit_calls ?? 0) >= 1 && (score?.bash_calls ?? 99) <= 3;
				const ok = comp.status === 0 && run.status === 0 && failedEdits === 0 && schemaErrs === 0 && disciplined;
				return {
					passed: ok,
					detail: `test=${run.status} read=${score?.read_calls ?? 0} edit=${score?.edit_calls ?? 0} bash=${score?.bash_calls ?? 0} schemaErr=${schemaErrs}`,
				};
			},
		},
		{
			id: "T8_error_recovery_boundary",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "codec.rs"),
					[
						"pub fn decode_varint(buf: &[u8]) -> Result<(u64, usize), &'static str> {",
						"    if buf.is_empty() { return Err(\"empty\"); }",
						"    let mut acc = 0u64;",
						"    for (i, &b) in buf.iter().enumerate() {",
						"        acc |= ((b & 0x7f) as u64) << (i * 7);",
						"        if (b & 0x80) == 0 { return Ok((acc, i + 1)); }",
						"    }",
						"    Err(\"truncated\")",
						"}",
						"",
						"#[cfg(test)]",
						"mod tests {",
						"    use super::*;",
						"    #[test]",
						"    fn test_varint_edges() {",
						"        assert_eq!(decode_varint(&[0x00]), Ok((0, 1)));",
						"        assert_eq!(decode_varint(&[0x80, 0x01]), Ok((128, 2)));",
						"        assert_eq!(decode_varint(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]), Ok((u64::MAX, 10)));",
						"        assert!(decode_varint(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02]).is_err());",
						"        assert!(decode_varint(&[0x80; 11]).is_err());",
						"    }",
						"}",
					].join("\n") + "\n",
				);
			},
			prompt: [
				"Read `codec.rs`, run `rustc --edition=2024 --test -Dwarnings codec.rs -o codec_test && ./codec_test` to observe the panic/overflow failure,",
				"fix `decode_varint` with `edit` to reject >10 bytes and 10th-byte overflow `(b & 0x7f) > 1`, and re-run the test until it passes cleanly.",
			].join(" "),
			verify: (dir, score, failedEdits) => {
				const bin = path.join(dir, "codec_verify_bin");
				const comp = spawnSync("rustc", ["--edition=2024", "--test", "-Dwarnings", "codec.rs", "-o", bin], {
					cwd: dir,
					encoding: "utf8",
				});
				const run = comp.status === 0 ? spawnSync(bin, ["--quiet"], { cwd: dir, encoding: "utf8" }) : { status: 1 };
				const schemaErrs = score?.schema_validation_errors ?? 0;
				const ok =
					comp.status === 0 &&
					run.status === 0 &&
					failedEdits === 0 &&
					schemaErrs === 0 &&
					(score?.loop_guard_blocks ?? 0) === 0;
				return {
					passed: ok,
					detail: `test=${run.status} failEdit=${failedEdits} schemaErr=${schemaErrs} lgBlocks=${score?.loop_guard_blocks ?? 0}`,
				};
			},
		},
		{
			id: "T9_nested_json_manifest_edit",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "manifest.json"),
					JSON.stringify(
						{
							service: "airig-rl",
							gates: [
								{ name: "kl_max", threshold: 0.25, enabled: false },
								{ name: "schema_err_max", threshold: 0.2, enabled: false },
							],
						},
						null,
						2,
					) + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "manifest.test.mjs"),
					[
						'import assert from "node:assert/strict";',
						'import fs from "node:fs";',
						'import { test } from "node:test";',
						'test("manifest gates tightened", () => {',
						'  const m = JSON.parse(fs.readFileSync("manifest.json", "utf8"));',
						'  assert.equal(m.gates.length, 3);',
						'  assert.deepEqual(m.gates[0], { name: "kl_max", threshold: 0.03, enabled: true });',
						'  assert.deepEqual(m.gates[1], { name: "schema_err_max", threshold: 0.02, enabled: true });',
						'  assert.deepEqual(m.gates[2], { name: "kv_leaks_max", threshold: 0, enabled: true });',
						"});",
					].join("\n") + "\n",
				);
			},
			prompt:
				"Read `manifest.json` and `manifest.test.mjs`. Use `edit` to update `manifest.json` to satisfy all assertions, then run `node --test manifest.test.mjs`.",
			verify: (dir, score, failedEdits) => {
				const run = spawnSync(process.execPath, ["--test", "manifest.test.mjs"], { cwd: dir, encoding: "utf8" });
				const schemaErrs = score?.schema_validation_errors ?? 0;
				const ok = run.status === 0 && failedEdits === 0 && schemaErrs === 0 && (score?.edit_calls ?? 0) >= 1;
				return {
					passed: ok,
					detail: `test=${run.status} edits=${score?.edit_calls ?? 0} failEdit=${failedEdits} schemaErr=${schemaErrs}`,
				};
			},
		},
		{
			id: "T10_multi_file_rust_bugfix",
			setup: (dir) => {
				fs.writeFileSync(
					path.join(dir, "parser.rs"),
					[
						"pub fn split_header(line: &str) -> Option<(&str, &str)> {",
						"    let idx = line.find(':')?;",
						"    Some((&line[..idx], &line[idx..])) // bug: includes ':' and does not trim",
						"}",
					].join("\n") + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "router.rs"),
					[
						"use crate::parser::split_header;",
						"pub fn extract_token(headers: &[&str]) -> Option<String> {",
						"    for h in headers {",
						"        if let Some((k, v)) = split_header(h) {",
						'            if k == "x-auth-token" { return Some(v.to_owned()); }',
						"        }",
						"    }",
						"    None",
						"}",
					].join("\n") + "\n",
				);
				fs.writeFileSync(
					path.join(dir, "lib.rs"),
					[
						"pub mod parser;",
						"pub mod router;",
						"#[cfg(test)]",
						"mod tests {",
						"    use super::router::extract_token;",
						"    #[test]",
						"    fn case_insensitive_header() {",
						'        let hdrs = ["Content-Type: application/json", "X-Auth-Token:  secret-42  "];',
						'        assert_eq!(extract_token(&hdrs).as_deref(), Some("secret-42"));',
						"    }",
						"}",
					].join("\n") + "\n",
				);
			},
			prompt: [
				"Read `lib.rs`, `parser.rs`, and `router.rs`.",
				"Fix `split_header` in `parser.rs` (skip `:` and trim both key and value) and make header matching in `router.rs` case-insensitive using `edit`.",
				"Verify with `rustc --edition=2024 --test -Dwarnings lib.rs -o lib_test && ./lib_test`.",
			].join(" "),
			verify: (dir, score, failedEdits, leakedKvPages) => {
				const bin = path.join(dir, "lib_verify_bin");
				const comp = spawnSync("rustc", ["--edition=2024", "--test", "-Dwarnings", "lib.rs", "-o", bin], {
					cwd: dir,
					encoding: "utf8",
				});
				const run = comp.status === 0 ? spawnSync(bin, ["--quiet"], { cwd: dir, encoding: "utf8" }) : { status: 1 };
				const schemaErrs = score?.schema_validation_errors ?? 0;
				const ok =
					comp.status === 0 &&
					run.status === 0 &&
					failedEdits === 0 &&
					schemaErrs === 0 &&
					leakedKvPages === 0;
				return {
					passed: ok,
					detail: `test=${run.status} edits=${score?.edit_calls ?? 0} failEdit=${failedEdits} schemaErr=${schemaErrs} kvLeak=${leakedKvPages}`,
				};
			},
		},
	];
}

async function runPiHeadless(params: {
	cwd: string;
	sessionDir: string;
	modelId: string;
	prompt: string;
	timeoutMs?: number;
}): Promise<{ exitCode: number | null; stderr: string; wallMs: number }> {
	const t0 = Date.now();
	return new Promise((resolve) => {
		const args = [
			"--mode",
			"json",
			"-p",
			"--no-mcp",
			"--no-context-files",
			"--session-dir",
			params.sessionDir,
			"--model",
			`ai-rig/${params.modelId}`,
			params.prompt,
		];
		const childEnv: NodeJS.ProcessEnv = {
			...process.env,
			PATH: `${path.join(os.homedir(), ".pi", "agent", "bin")}:${path.join(os.homedir(), ".local", "bin")}:${process.env.PATH ?? ""}`,
		};
		const proc = spawn(PI_BIN, args, {
			cwd: params.cwd,
			env: childEnv,
			stdio: ["ignore", "ignore", "pipe"],
		});
		let stderr = "";
		let done = false;
		const timer = setTimeout(() => {
			if (done) return;
			proc.kill("SIGKILL");
			done = true;
			resolve({ exitCode: null, stderr: stderr + "\n[eval-live timeout]", wallMs: Date.now() - t0 });
		}, params.timeoutMs ?? 150_000);

		proc.stderr?.on("data", (d: Buffer) => {
			stderr += d.toString();
		});
		proc.on("close", (code) => {
			if (done) return;
			done = true;
			clearTimeout(timer);
			resolve({ exitCode: code, stderr, wallMs: Date.now() - t0 });
		});
		proc.on("error", (err) => {
			if (done) return;
			done = true;
			clearTimeout(timer);
			resolve({ exitCode: null, stderr: err.message, wallMs: Date.now() - t0 });
		});
	});
}

function countFailedEdits(sessionFile: string): number {
	let count = 0;
	for (const e of loadSessionEntries(sessionFile)) {
		if (e.type === "message" && e.message?.role === "toolResult" && e.message.toolName === "edit" && e.message.isError) {
			count++;
		}
	}
	return count;
}

async function setActiveAdapter(adapter: string | undefined): Promise<void> {
	if (adapter === undefined) return;
	await fetchJson(`${AIRIG_ORIGIN}/v1/adapters/load`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ adapter }),
	});
	console.log(`[eval-live] Active LoRA adapter set to: ${adapter}`);
}

async function runSuiteForModel(modelId: string, tasks: TaskSpec[], adapter?: string): Promise<TaskResult[]> {
	await ensureModelLoaded(modelId);
	await setActiveAdapter(adapter);
	const results: TaskResult[] = [];

	for (const task of tasks) {
		await releaseAllSessions();
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `pi-airig-eval-${task.id}-`));
		const sessionDir = path.join(tmpDir, "sessions");
		fs.mkdirSync(sessionDir, { recursive: true });
		try {
			task.setup(tmpDir);
			console.log(`[eval-live] Running ${task.id} on ${modelId}...`);
			const run = await runPiHeadless({
				cwd: tmpDir,
				sessionDir,
				modelId,
				prompt: task.prompt,
			});

			const released = await releaseAllSessions();
			const statusAfter = await getAirigStatus();
			const leakedKvPages = Number(statusAfter.scheduler?.kv_pages_used ?? released.kvPagesUsed ?? 0);

			const sessionFiles = fs.existsSync(sessionDir)
				? fs.readdirSync(sessionDir).filter((f) => f.endsWith(".jsonl")).map((f) => path.join(sessionDir, f))
				: [];
			const sessionFile = sessionFiles[0];
			const score = sessionFile ? scoreSession(sessionFile) : null;
			const failedEdits = sessionFile ? countFailedEdits(sessionFile) : 0;

			const verdict = task.verify(tmpDir, score, failedEdits, leakedKvPages);
			results.push({
				taskId: task.id,
				modelId,
				passed: verdict.passed && run.exitCode === 0,
				detail: `${verdict.detail}${run.exitCode !== 0 ? ` (piExit=${run.exitCode})` : ""}`,
				wallMs: run.wallMs,
				failedEdits,
				leakedKvPages,
				score,
			});
			console.log(
				`[eval-live]   -> ${verdict.passed && run.exitCode === 0 ? "PASS" : "FAIL"} (${(run.wallMs / 1000).toFixed(1)}s) | ${verdict.detail} | kv=${score?.prefix_kv_cache_hit_pct ?? 0}% peak=${score?.peak_context_tokens ?? 0} swarm=${score?.swarm_calls ?? 0}`,
			);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	}
	return results;
}

function printModelComparison(allResults: TaskResult[], models: string[]): void {
	console.log("\n=== Head-to-Head Live Eval Scorecard ===");
	const rows = [
		"Task",
		...models.map((m) => `${m} (result | wall | kv% | peak | swarm)`),
	];
	console.log(`| ${rows.join(" | ")} |`);
	console.log(`| ${rows.map(() => "---").join(" | ")} |`);

	const taskIds = Array.from(new Set(allResults.map((r) => r.taskId)));
	for (const tid of taskIds) {
		const cells = models.map((m) => {
			const r = allResults.find((x) => x.taskId === tid && x.modelId === m);
			if (!r) return "n/a";
			return `${r.passed ? "PASS" : "FAIL"} (${r.detail}) | ${(r.wallMs / 1000).toFixed(1)}s | ${r.score?.prefix_kv_cache_hit_pct ?? 0}% | ${r.score?.peak_context_tokens ?? 0} | ${r.score?.swarm_calls ?? 0}`;
		});
		console.log(`| ${tid} | ${cells.join(" | ")} |`);
	}

	console.log("\nSummary per model:");
	for (const m of models) {
		const mine = allResults.filter((r) => r.modelId === m);
		const passed = mine.filter((r) => r.passed).length;
		const totalWall = mine.reduce((s, r) => s + r.wallMs, 0);
		const kvVals = mine.map((r) => r.score?.prefix_kv_cache_hit_pct ?? 0).filter((v) => v > 0);
		const meanKv = kvVals.length > 0 ? kvVals.reduce((a, b) => a + b, 0) / kvVals.length : 0;
		const totalSwarm = mine.reduce((s, r) => s + (r.score?.swarm_calls ?? 0), 0);
		const totalDotErr = mine.reduce((s, r) => s + (r.score?.hallucinated_tools_dot ?? 0), 0);
		console.log(
			`  ${m}: ${passed}/${mine.length} passed | wall=${(totalWall / 1000).toFixed(1)}s | mean_kv=${meanKv.toFixed(1)}% | swarm=${totalSwarm} | tools.*_err=${totalDotErr}`,
		);
	}
}

async function main(): Promise<void> {
	const args = process.argv.slice(2);
	const modelsFlag = args.find((a) => a.startsWith("--models="))?.slice("--models=".length);
	const singleModel = args.find((a) => a.startsWith("--model="))?.slice("--model=".length);
	const tasksFlag = args.find((a) => a.startsWith("--tasks="))?.slice("--tasks=".length);
	const adapterFlag = args.find((a) => a.startsWith("--adapter="))?.slice("--adapter=".length);
	const jsonOut = args.find((a) => a.startsWith("--json-out="))?.slice("--json-out=".length);

	const models = singleModel
		? [singleModel]
		: modelsFlag
			? modelsFlag.split(",").map((s) => s.trim()).filter(Boolean)
			: DEFAULT_MODELS;

	let tasks = buildTasks();
	if (tasksFlag) {
		const wanted = new Set(tasksFlag.split(",").map((s) => s.trim()));
		tasks = tasks.filter((t) => wanted.has(t.id));
	}

	const initialStatus = await getAirigStatus();
	const origModel = String(initialStatus.model ?? DEFAULT_MODELS[0]);

	const allResults: TaskResult[] = [];
	try {
		for (const m of models) {
			const res = await runSuiteForModel(m, tasks, adapterFlag);
			allResults.push(...res);
		}
		printModelComparison(allResults, models);
		if (jsonOut) {
			const summary = models.map((m) => {
				const mine = allResults.filter((r) => r.modelId === m);
				const passed = mine.filter((r) => r.passed).length;
				const totalToolCalls = mine.reduce((s, r) => s + (r.score?.tool_calls_total ?? 0), 0);
				const schemaErrors = mine.reduce((s, r) => s + (r.score?.schema_validation_errors ?? 0), 0);
				return {
					model: m,
					passed,
					total: mine.length,
					pass_rate: mine.length > 0 ? passed / mine.length : 0,
					schema_validation_errors: schemaErrors,
					schema_error_rate: totalToolCalls > 0 ? schemaErrors / totalToolCalls : 0,
					failed_edits: mine.reduce((s, r) => s + r.failedEdits, 0),
					loop_guard_blocks: mine.reduce((s, r) => s + (r.score?.loop_guard_blocks ?? 0), 0),
					hallucinated_tools_dot: mine.reduce((s, r) => s + (r.score?.hallucinated_tools_dot ?? 0), 0),
					aborts: mine.reduce((s, r) => s + (r.score?.aborts ?? 0), 0),
					bash_calls: mine.reduce((s, r) => s + (r.score?.bash_calls ?? 0), 0),
					edit_calls: mine.reduce((s, r) => s + (r.score?.edit_calls ?? 0), 0),
					read_calls: mine.reduce((s, r) => s + (r.score?.read_calls ?? 0), 0),
					leaked_kv_pages: mine.reduce((s, r) => s + r.leakedKvPages, 0),
					tasks: mine,
				};
			});
			fs.mkdirSync(path.dirname(path.resolve(jsonOut)), { recursive: true });
			fs.writeFileSync(jsonOut, JSON.stringify({ generated_at: new Date().toISOString(), summary }, null, 2) + "\n");
			console.log(`[eval-live] Wrote structured JSON scorecard -> ${jsonOut}`);
		}
	} finally {
		await releaseAllSessions().catch(() => undefined);
		const cur = await getAirigStatus().catch(() => null);
		if (cur && cur.model !== origModel) {
			console.log(`[eval-live] Restoring original AI-Rig default model: ${origModel}`);
			await ensureModelLoaded(origModel).catch(() => undefined);
		}
		await releaseAllSessions().catch(() => undefined);
	}

	const anyFail = allResults.some((r) => !r.passed);
	if (anyFail) process.exitCode = 1;
}

void main();
