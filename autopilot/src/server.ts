import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { loadGoalsConfig, saveGoalsOverride } from "./goals.ts";
import { loadExperimentHistory } from "./intel/knowledge.ts";
import { getLearningStatus } from "./learning_runner.ts";
import {
	loadModelWatchState,
	runAdvisoryModelScoutScan,
	updateModelWatchItemStatus,
} from "./model_scout.ts";
import { inspectBinaryLineage, rollbackToLastKnownGood } from "./promoter.ts";
import { NightlyAutopilotScheduler } from "./scheduler.ts";
import { ControlPlaneSysfsSampler, type NodeHardwareSample } from "./sysfs_node.ts";
import { readSingleTrajectoryFromDisk, readTrajectoriesFallbackFromDisk } from "./tools.ts";

export interface ControlPlaneServerOptions {
	repoRoot: string;
	host?: string;
	port?: number;
	airigBaseUrl?: string;
	enableScheduler?: boolean;
}

export interface ControlPlaneServerHandle {
	server: http.Server;
	port: number;
	scheduler: NightlyAutopilotScheduler;
	close: () => Promise<void>;
}

function readJsonBody(req: http.IncomingMessage, maxBytes = 64 * 1024): Promise<any> {
	return new Promise((resolve, reject) => {
		const chunks: Buffer[] = [];
		let total = 0;
		req.on("data", (chunk: Buffer) => {
			total += chunk.length;
			if (total > maxBytes) {
				reject(new Error("Payload too large"));
				req.destroy();
				return;
			}
			chunks.push(chunk);
		});
		req.on("end", () => {
			if (chunks.length === 0) {
				resolve({});
				return;
			}
			try {
				resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
			} catch (err) {
				reject(err);
			}
		});
		req.on("error", reject);
	});
}

function sendJson(res: http.ServerResponse, status: number, payload: unknown): void {
	const body = JSON.stringify(payload);
	res.writeHead(status, {
		"Content-Type": "application/json; charset=utf-8",
		"Cache-Control": "no-store",
		"X-Content-Type-Options": "nosniff",
	});
	res.end(body);
}

function discoverLocalIpv6Prefixes(): string[] {
	const prefixes = new Set<string>();
	for (const addrs of Object.values(os.networkInterfaces())) {
		for (const a of addrs ?? []) {
			if (a.family === "IPv6" && !a.internal) {
				const groups = a.address.toLowerCase().split(":").slice(0, 4);
				if (groups.length === 4) prefixes.add(`${groups.join(":")}:`);
			}
		}
	}
	return Array.from(prefixes);
}

const LOCAL_IPV6_PREFIXES = discoverLocalIpv6Prefixes();

function isAllowedDashboardClientIp(rawAddr?: string): boolean {
	if (!rawAddr) return false;
	const addr = rawAddr.toLowerCase().replace(/^::ffff:/, "");
	if (addr === "127.0.0.1" || addr === "::1" || addr.startsWith("127.")) return true;
	if (addr.startsWith("fe80:") || addr.startsWith("fc") || addr.startsWith("fd")) return true;
	if (LOCAL_IPV6_PREFIXES.some((pfx) => addr.startsWith(pfx))) return true;

	const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(addr);
	if (m) {
		const [o1, o2] = [Number(m[1]), Number(m[2])];
		if (o1 === 10 || o1 === 127) return true;
		if (o1 === 192 && o2 === 168) return true;
		if (o1 === 172 && o2 >= 16 && o2 <= 31) return true;
		if (o1 === 100 && o2 >= 64 && o2 <= 127) return true; // Tailscale CGNAT
	}
	return false;
}

function buildPerfettoFallback(traj: any): unknown {
	const LANE_TID: Record<string, number> = {
		gateway_sched: 1,
		gpu_compute: 2,
		pcie_sdma: 3,
		host_core0: 4,
		cpu_avx512: 5,
		nvme_io: 6,
	};
	const events: any[] = [];
	for (const [name, tid] of Object.entries(LANE_TID)) {
		events.push({ name: "thread_name", ph: "M", pid: 1, tid, args: { name } });
	}
	for (const sp of traj.spans ?? []) {
		events.push({
			name: sp.phase,
			cat: sp.lane,
			ph: "X",
			pid: 1,
			tid: LANE_TID[sp.lane] ?? 1,
			ts: Number(((sp.start_ns ?? 0) / 1000).toFixed(2)),
			dur: Number((Math.max(100, (sp.end_ns ?? 0) - (sp.start_ns ?? 0)) / 1000).toFixed(2)),
			args: { layer: sp.layer, step: sp.step, bytes: sp.bytes },
		});
	}
	return { displayTimeUnit: "ms", traceEvents: events };
}

function compareTrajectoriesFallback(a: any, b: any): unknown {
	const sa = a.summary;
	const sb = b.summary;
	const wallSpeedupPct = sa.wall_ms > 0 ? ((sa.wall_ms - sb.wall_ms) / sa.wall_ms) * 100 : 0;
	const decodeDeltaPct = sa.decode_tok_s > 0 ? ((sb.decode_tok_s - sa.decode_tok_s) / sa.decode_tok_s) * 100 : 0;
	const prefillDeltaPct =
		sa.prefill_tok_s > 0 ? ((sb.prefill_tok_s - sa.prefill_tok_s) / sa.prefill_tok_s) * 100 : 0;
	const bankADelta =
		(sb.quant?.bank_a_mxfp4_experts ?? 0) - (sa.quant?.bank_a_mxfp4_experts ?? 0);
	const quantPreserved =
		Boolean(sb.quant?.dense_q8_intact ?? true) && bankADelta >= 0;
	return {
		baseline_id: sa.id,
		candidate_id: sb.id,
		wall_speedup_pct: wallSpeedupPct,
		decode_tok_s_delta_pct: decodeDeltaPct,
		prefill_tok_s_delta_pct: prefillDeltaPct,
		quant_preserved: quantPreserved,
		bank_a_mxfp4_delta: bankADelta,
	};
}

export async function startControlPlaneServer(
	opts: ControlPlaneServerOptions,
): Promise<ControlPlaneServerHandle> {
	const host = opts.host ?? "127.0.0.1";
	const port = opts.port ?? 8092;
	const origin8091 = (opts.airigBaseUrl ?? "http://127.0.0.1:8091").replace(/\/+$/, "");
	const dashboardDir = path.join(opts.repoRoot, "dashboard");

	const sseClients = new Set<http.ServerResponse>();
	const broadcastSse = (eventName: string, data: unknown) => {
		const msg = `event: ${eventName}\ndata: ${JSON.stringify(data)}\n\n`;
		for (const client of sseClients) {
			try {
				client.write(msg);
			} catch {
				sseClients.delete(client);
			}
		}
	};

	const scheduler = new NightlyAutopilotScheduler({
		repoRoot: opts.repoRoot,
		airigBaseUrl: origin8091,
		onEvent: (ev) => broadcastSse("autopilot_event", ev),
	});
	if (opts.enableScheduler !== false) {
		scheduler.start();
	}

	const sysfsSampler = new ControlPlaneSysfsSampler();
	const hwHistory: NodeHardwareSample[] = [sysfsSampler.sample()];
	let airigOnline = false;
	let latestStatus: any = null;
	let sseUpstreamConnected = false;
	let stopped = false;

	const pushHw = (sample: NodeHardwareSample) => {
		hwHistory.push(sample);
		if (hwHistory.length > 240) hwHistory.shift();
		broadcastSse("hw_sample", sample);
	};

	// Fallback 250ms local sysfs sampler whenever :8091 upstream SSE is disconnected
	const localHwTimer = setInterval(() => {
		if (!sseUpstreamConnected) {
			pushHw(sysfsSampler.sample());
		}
	}, 250);
	localHwTimer.unref();

	// Status poller (1.5s)
	const pollStatusOnce = async () => {
		try {
			const r = await fetch(`${origin8091}/v1/status`, { signal: AbortSignal.timeout(1_200) });
			if (r.ok) {
				latestStatus = await r.json();
				airigOnline = true;
				broadcastSse("airig_status", { online: true, mode: "online", status: latestStatus });
				return;
			}
		} catch {
			// offline
		}
		airigOnline = false;
		const mode = scheduler.getState().phase !== "IDLE" ? scheduler.getState().phase : "offline";
		broadcastSse("airig_status", { online: false, mode, status: latestStatus });
	};
	await pollStatusOnce();
	const statusTimer = setInterval(() => {
		pollStatusOnce().catch(() => {});
	}, 1_500);
	statusTimer.unref();

	// Resilient upstream :8091 SSE consumer loop
	const upstreamAbort = new AbortController();
	const runUpstreamSseLoop = async () => {
		while (!stopped) {
			try {
				const res = await fetch(`${origin8091}/v1/telemetry/stream`, {
					headers: { Accept: "text/event-stream" },
					signal: upstreamAbort.signal,
				});
				if (!res.ok || !res.body) {
					sseUpstreamConnected = false;
					await new Promise((r) => setTimeout(r, 1_500));
					continue;
				}
				sseUpstreamConnected = true;
				const decoder = new TextDecoder();
				let buf = "";
				for await (const chunk of res.body as any) {
					if (stopped) break;
					buf += decoder.decode(chunk, { stream: true });
					let sepIdx: number;
					while ((sepIdx = buf.indexOf("\n\n")) >= 0) {
						const frame = buf.slice(0, sepIdx);
						buf = buf.slice(sepIdx + 2);
						let evType = "message";
						const dataLines: string[] = [];
						for (const line of frame.split("\n")) {
							if (line.startsWith("event:")) evType = line.slice(6).trim();
							else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
						}
						if (dataLines.length === 0) continue;
						try {
							const parsed = JSON.parse(dataLines.join("\n"));
							if (evType === "hw_sample") {
								pushHw(parsed);
							} else if (evType === "engine_event" || evType === "trajectory_complete") {
								broadcastSse(evType, parsed);
							}
						} catch {
							// skip malformed frame
						}
					}
				}
			} catch {
				// reconnect after short delay
			}
			sseUpstreamConnected = false;
			if (!stopped) await new Promise((r) => setTimeout(r, 1_500));
		}
	};
	runUpstreamSseLoop().catch(() => {});

	const serveStatic = (res: http.ServerResponse, fileName: string, contentType: string) => {
		const fp = path.join(dashboardDir, fileName);
		if (!fs.existsSync(fp)) {
			sendJson(res, 404, { error: "Dashboard asset not found" });
			return;
		}
		res.writeHead(200, {
			"Content-Type": contentType,
			"Cache-Control": "no-cache",
			"X-Content-Type-Options": "nosniff",
			"Content-Security-Policy":
				"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'",
		});
		res.end(fs.readFileSync(fp));
	};

	const server = http.createServer(async (req, res) => {
		try {
			if (!isAllowedDashboardClientIp(req.socket.remoteAddress)) {
				sendJson(res, 403, { error: "Forbidden: dashboard accepts loopback, LAN, and Tailscale clients only" });
				return;
			}
			// Same-origin CSRF check on mutating requests
			if (req.method === "POST" && req.headers.origin) {
				try {
					const origHost = new URL(req.headers.origin).host;
					if (req.headers.host && origHost !== req.headers.host) {
						sendJson(res, 403, { error: "Cross-origin POST rejected" });
						return;
					}
				} catch {
					sendJson(res, 403, { error: "Malformed Origin header" });
					return;
				}
			}

			const url = new URL(req.url || "/", `http://${req.headers.host || "127.0.0.1:8092"}`);
			const p = url.pathname;

			if (req.method === "GET" && p === "/favicon.ico") {
				res.writeHead(204);
				res.end();
				return;
			}

			// Static Dashboard Assets
			if (req.method === "GET" && (p === "/" || p === "/index.html")) {
				serveStatic(res, "index.html", "text/html; charset=utf-8");
				return;
			}
			if (req.method === "GET" && p === "/styles.css") {
				serveStatic(res, "styles.css", "text/css; charset=utf-8");
				return;
			}
			if (req.method === "GET" && p === "/app.js") {
				serveStatic(res, "app.js", "application/javascript; charset=utf-8");
				return;
			}
			if (req.method === "GET" && p === "/health") {
				sendJson(res, 200, { ok: true, service: "airig-control-plane", airigOnline });
				return;
			}

			// Live Unified SSE Stream
			if (req.method === "GET" && p === "/api/stream") {
				res.writeHead(200, {
					"Content-Type": "text/event-stream",
					"Cache-Control": "no-cache",
					Connection: "keep-alive",
					"X-Accel-Buffering": "no",
				});
				res.write(`event: airig_status\ndata: ${JSON.stringify({ online: airigOnline, mode: airigOnline ? "online" : scheduler.getState().phase, status: latestStatus })}\n\n`);
				sseClients.add(res);
				req.on("close", () => sseClients.delete(res));
				return;
			}

			// Bootstrap snapshot for immediate dashboard hydration
			if (req.method === "GET" && p === "/api/bootstrap") {
				let trajectories: any[] = [];
				let workloadShapes: any = null;
				if (airigOnline) {
					try {
						const tr = await fetch(`${origin8091}/v1/trajectories`, { signal: AbortSignal.timeout(2_000) });
						if (tr.ok) trajectories = ((await tr.json()) as any).trajectories ?? [];
						const ws = await fetch(`${origin8091}/v1/workload/shapes`, { signal: AbortSignal.timeout(2_000) });
						if (ws.ok) workloadShapes = await ws.json();
					} catch {
						// fallback below
					}
				}
				if (trajectories.length === 0) {
					trajectories = readTrajectoriesFallbackFromDisk(30).summaries;
				}
				const lineage = inspectBinaryLineage();
				const schedState = scheduler.getState();
				sendJson(res, 200, {
					airigOnline,
					airigMode: airigOnline ? "online" : schedState.phase,
					status: latestStatus,
					hwSamples: hwHistory.slice(-120),
					trajectories,
					workloadShapes,
					experiments: loadExperimentHistory(opts.repoRoot),
					modelWatch: loadModelWatchState(opts.repoRoot),
					goals: loadGoalsConfig(opts.repoRoot),
					autopilotState: {
						...schedState,
						currentBinary: lineage.currentReleaseDir,
						lastKnownGoodBinary: lineage.lastKnownGoodReleaseDir,
					},
				});
				return;
			}

			// Trace config proxy
			if (p === "/api/trace/config") {
				if (req.method === "GET") {
					const r = await fetch(`${origin8091}/v1/trace/config`, { signal: AbortSignal.timeout(2_500) });
					sendJson(res, r.status, await r.json());
					return;
				}
				if (req.method === "POST") {
					const body = await readJsonBody(req);
					const r = await fetch(`${origin8091}/v1/trace/config`, {
						method: "POST",
						headers: { "Content-Type": "application/json" },
						body: JSON.stringify(body),
						signal: AbortSignal.timeout(2_500),
					});
					sendJson(res, r.status, await r.json());
					return;
				}
			}

			// Trajectories list, compare, detail & Perfetto export (with disk fallback)
			if (req.method === "GET" && p === "/api/trajectories") {
				try {
					const r = await fetch(`${origin8091}/v1/trajectories`, { signal: AbortSignal.timeout(2_500) });
					if (r.ok) {
						sendJson(res, 200, await r.json());
						return;
					}
				} catch {
					// fallback
				}
				sendJson(res, 200, { trajectories: readTrajectoriesFallbackFromDisk(40).summaries });
				return;
			}

			if (req.method === "GET" && p === "/api/trajectories/compare") {
				const a = url.searchParams.get("a") || "";
				const b = url.searchParams.get("b") || "";
				try {
					const r = await fetch(
						`${origin8091}/v1/trajectories/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`,
						{ signal: AbortSignal.timeout(3_000) },
					);
					if (r.ok) {
						sendJson(res, 200, await r.json());
						return;
					}
				} catch {
					// fallback
				}
				const ta = readSingleTrajectoryFromDisk(a);
				const tb = readSingleTrajectoryFromDisk(b);
				if (!ta || !tb) {
					sendJson(res, 404, { error: "Trajectory not found for comparison" });
					return;
				}
				sendJson(res, 200, compareTrajectoriesFallback(ta, tb));
				return;
			}

			const perfettoMatch = p.match(/^\/api\/trajectories\/([^/]+)\/perfetto$/);
			if (req.method === "GET" && perfettoMatch) {
				const id = decodeURIComponent(perfettoMatch[1]);
				try {
					const r = await fetch(`${origin8091}/v1/trajectories/${encodeURIComponent(id)}/perfetto`, {
						signal: AbortSignal.timeout(4_000),
					});
					if (r.ok) {
						sendJson(res, 200, await r.json());
						return;
					}
				} catch {
					// fallback
				}
				const diskTraj = readSingleTrajectoryFromDisk(id);
				if (!diskTraj) {
					sendJson(res, 404, { error: "Trajectory not found" });
					return;
				}
				sendJson(res, 200, buildPerfettoFallback(diskTraj));
				return;
			}

			const trajDetailMatch = p.match(/^\/api\/trajectories\/([^/]+)$/);
			if (req.method === "GET" && trajDetailMatch) {
				const id = decodeURIComponent(trajDetailMatch[1]);
				try {
					const r = await fetch(`${origin8091}/v1/trajectories/${encodeURIComponent(id)}`, {
						signal: AbortSignal.timeout(4_000),
					});
					if (r.ok) {
						sendJson(res, 200, await r.json());
						return;
					}
				} catch {
					// fallback
				}
				const diskTraj = readSingleTrajectoryFromDisk(id);
				if (!diskTraj) {
					sendJson(res, 404, { error: "Trajectory not found" });
					return;
				}
				sendJson(res, 200, diskTraj);
				return;
			}

			// Goal Contract API
			if (p === "/api/goals") {
				if (req.method === "GET") {
					sendJson(res, 200, loadGoalsConfig(opts.repoRoot));
					return;
				}
				if (req.method === "POST") {
					const body = await readJsonBody(req);
					const updated = saveGoalsOverride(opts.repoRoot, body);
					sendJson(res, 200, updated);
					return;
				}
			}

			// Autopilot Control Endpoints
			if (req.method === "POST" && p === "/api/autopilot/trigger") {
				const body = await readJsonBody(req);
				if (scheduler.getState().running) {
					sendJson(res, 409, { error: "Autopilot iteration already running" });
					return;
				}
				scheduler.triggerManualIteration({ mockGpu: Boolean(body?.mockGpu) }).catch((err) => {
					broadcastSse("autopilot_event", {
						phase: "IDLE",
						message: `[error] ${err instanceof Error ? err.message : String(err)}`,
					});
				});
				sendJson(res, 202, { ok: true, started: true, mockGpu: Boolean(body?.mockGpu) });
				return;
			}

			if (req.method === "POST" && p === "/api/autopilot/abort") {
				scheduler.abortActiveRun();
				sendJson(res, 200, { ok: true });
				return;
			}

			if (req.method === "POST" && p === "/api/autopilot/rollback") {
				const out = await rollbackToLastKnownGood();
				sendJson(res, out.ok ? 200 : 400, out);
				return;
			}

			// Unified Nightly Learning Endpoints (Fast-Layer Knowledge Consolidation + Bounded Tool-RL Sprint)
			if (req.method === "GET" && p === "/api/learning/status") {
				sendJson(res, 200, getLearningStatus(opts.repoRoot));
				return;
			}
			if (req.method === "POST" && p === "/api/learning/consolidate") {
				const out = await scheduler.triggerKnowledgeConsolidation();
				sendJson(res, 200, { ok: true, report: out.report });
				return;
			}
			if (req.method === "POST" && p === "/api/learning/tool-rl") {
				if (scheduler.getState().running) {
					sendJson(res, 409, { error: "Autopilot iteration already running" });
					return;
				}
				scheduler.triggerToolRlSprint().catch((err) => {
					broadcastSse("autopilot_event", {
						phase: "IDLE",
						message: `[tool_rl error] ${err instanceof Error ? err.message : String(err)}`,
					});
				});
				sendJson(res, 202, { ok: true, started: true });
				return;
			}

			// Advisory Model Watch Endpoints (Strictly Suggestion-Only)
			if (req.method === "GET" && p === "/api/model-watch") {
				sendJson(res, 200, loadModelWatchState(opts.repoRoot));
				return;
			}
			if (req.method === "POST" && p === "/api/model-watch/scan") {
				const goals = loadGoalsConfig(opts.repoRoot);
				const st = await runAdvisoryModelScoutScan(opts.repoRoot, goals.modelScout.watchedOrgs);
				sendJson(res, 200, st);
				return;
			}
			if (req.method === "POST" && p === "/api/model-watch/status") {
				const body = await readJsonBody(req);
				if (
					typeof body?.modelId !== "string" ||
					!["new", "bookmarked", "dismissed"].includes(body?.userState)
				) {
					sendJson(res, 400, { error: "Invalid modelId or userState" });
					return;
				}
				const st = updateModelWatchItemStatus(opts.repoRoot, body.modelId, body.userState);
				sendJson(res, 200, st);
				return;
			}

			sendJson(res, 404, { error: `Route not found: ${req.method} ${p}` });
		} catch (err) {
			sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
		}
	});

	await new Promise<void>((resolve, reject) => {
		server.once("error", reject);
		server.listen(port, host, () => resolve());
	});

	const boundAddr = server.address();
	const actualPort = typeof boundAddr === "object" && boundAddr ? boundAddr.port : port;

	return {
		server,
		port: actualPort,
		scheduler,
		close: async () => {
			stopped = true;
			upstreamAbort.abort();
			clearInterval(localHwTimer);
			clearInterval(statusTimer);
			scheduler.stop();
			for (const client of sseClients) {
				try {
					client.end();
				} catch {
					// ignore
				}
			}
			sseClients.clear();
			await new Promise<void>((resolve) => server.close(() => resolve()));
		},
	};
}
