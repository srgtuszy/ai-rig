import * as fs from "node:fs";
import * as os from "node:os";
import type { Usage } from "@earendil-works/pi-ai";

export const AIRIG_MAX_ACTIVE_SLOTS = 4;
export const AIRIG_TOKENS_PER_KV_PAGE = 16;

export interface AiRigTelemetry {
	reachable: boolean;
	isAiRig: boolean;
	baseUrl: string;
	model?: string;
	device?: string;
	totalVramMb?: number;
	freeVramMb?: number;
	moeGpuExperts?: number;
	moeTotalExperts?: number;
	moeHitRate?: number;
	mtpEnabled?: boolean;
	mtpAcceptRate?: number;
	kvPagesUsed: number;
	kvPagesTotal: number;
	activeSessions: number;
	activeDecodeSlots: number;
	maxActiveSlots: number;
	cpuPinnedWorkers: number;
	hostFreeRamMib: number;
	hostTotalRamMib: number;
}

export interface SubagentBudgetDecision {
	effectiveConcurrency: number;
	requestedConcurrency: number;
	maxSlots: number;
	kvPagesFree: number;
	hostFreeRamMib: number;
	requiredSafeRamMib: number;
	throttled: boolean;
	reason?: string;
}

export function readLinuxMemInfo(meminfoText?: string): { availableMib: number; totalMib: number } {
	try {
		const raw = meminfoText ?? fs.readFileSync("/proc/meminfo", "utf8");
		let totalKb = 0;
		let availKb = 0;
		for (const line of raw.split("\n")) {
			if (line.startsWith("MemTotal:")) {
				totalKb = Number.parseInt(line.replace(/\D+/g, ""), 10) || 0;
			} else if (line.startsWith("MemAvailable:")) {
				availKb = Number.parseInt(line.replace(/\D+/g, ""), 10) || 0;
			}
			if (totalKb > 0 && availKb > 0) break;
		}
		if (totalKb > 0 && availKb > 0) {
			return {
				availableMib: Math.round(availKb / 1024),
				totalMib: Math.round(totalKb / 1024),
			};
		}
	} catch {
		// Fall back to os module on non-Linux hosts.
	}
	return {
		availableMib: Math.round(os.freemem() / (1024 * 1024)),
		totalMib: Math.round(os.totalmem() / (1024 * 1024)),
	};
}

export function resolveAiRigOrigin(rawUrl?: string): string {
	const candidate = (rawUrl || process.env.AIRIG_URL || "http://127.0.0.1:8091")
		.split(";")[0]
		.trim()
		.replace(/\/+$/, "");
	return candidate.endsWith("/v1") ? candidate.slice(0, -3) : candidate;
}

export function isPrivateOrLoopbackUrl(rawUrl?: string): boolean {
	if (!rawUrl || !rawUrl.trim()) return false;
	const first = rawUrl.split(";")[0].trim();
	let parsed: URL;
	try {
		parsed = new URL(first);
	} catch {
		return false;
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;

	const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
	if (!host) return false;

	if (
		host === "localhost" ||
		host.endsWith(".localhost") ||
		host === "0.0.0.0" ||
		host === "::1" ||
		host === "::" ||
		host.endsWith(".ts.net") ||
		host.endsWith(".local") ||
		host.endsWith(".lan") ||
		host.endsWith(".internal") ||
		host.endsWith(".home.arpa")
	) {
		return true;
	}

	if (host.includes(":")) {
		return /^(?:fc|fd|fe80:)/i.test(host);
	}

	const ipv4Match = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
	if (ipv4Match) {
		const octets = [
			Number.parseInt(ipv4Match[1], 10),
			Number.parseInt(ipv4Match[2], 10),
			Number.parseInt(ipv4Match[3], 10),
			Number.parseInt(ipv4Match[4], 10),
		];
		if (octets.some((o) => o < 0 || o > 255)) return false;
		const [o1, o2] = octets;
		if (o1 === 127 || o1 === 10) return true;
		if (o1 === 192 && o2 === 168) return true;
		if (o1 === 172 && o2 >= 16 && o2 <= 31) return true;
		if (o1 === 169 && o2 === 254) return true;
		if (o1 === 100 && o2 >= 64 && o2 <= 127) return true;
		return false;
	}

	if (!host.includes(".")) return true;
	return false;
}

async function fetchJsonWithTimeout(url: string, timeoutMs: number, headers?: Record<string, string>): Promise<any | null> {
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const res = await fetch(url, {
			method: "GET",
			headers: { Accept: "application/json", ...(headers ?? {}) },
			signal: controller.signal,
		});
		if (!res.ok) return null;
		return await res.json();
	} catch {
		return null;
	} finally {
		clearTimeout(timer);
	}
}

export async function pollAiRigTelemetry(options?: {
	baseUrl?: string;
	timeoutMs?: number;
	headers?: Record<string, string>;
}): Promise<AiRigTelemetry> {
	const origin = resolveAiRigOrigin(options?.baseUrl);
	const timeoutMs = options?.timeoutMs ?? 1200;
	const mem = readLinuxMemInfo();

	const status = await fetchJsonWithTimeout(`${origin}/v1/status`, timeoutMs, options?.headers);
	if (!status) {
		return {
			reachable: false,
			isAiRig: false,
			baseUrl: origin,
			kvPagesUsed: 0,
			kvPagesTotal: 0,
			activeSessions: 0,
			activeDecodeSlots: 0,
			maxActiveSlots: AIRIG_MAX_ACTIVE_SLOTS,
			cpuPinnedWorkers: 0,
			hostFreeRamMib: mem.availableMib,
			hostTotalRamMib: mem.totalMib,
		};
	}

	const isAiRig = status?.engine === "ai-rig";
	const sched = status?.scheduler ?? {};
	const gpu = status?.gpu ?? {};
	const moe = status?.moe ?? {};
	const spec = status?.speculative ?? {};

	return {
		reachable: true,
		isAiRig,
		baseUrl: origin,
		model: typeof status?.model === "string" ? status.model : undefined,
		device: typeof gpu?.device === "string" ? gpu.device : undefined,
		totalVramMb: typeof gpu?.total_vram_mb === "number" ? gpu.total_vram_mb : undefined,
		freeVramMb: typeof gpu?.free_vram_mb === "number" ? gpu.free_vram_mb : undefined,
		moeGpuExperts: typeof gpu?.moe_gpu_experts === "number" ? gpu.moe_gpu_experts : undefined,
		moeTotalExperts: typeof gpu?.moe_total_experts === "number" ? gpu.moe_total_experts : undefined,
		moeHitRate: typeof moe?.hit_rate === "number" ? moe.hit_rate : undefined,
		mtpEnabled: typeof spec?.mtp_enabled === "boolean" ? spec.mtp_enabled : undefined,
		mtpAcceptRate: typeof spec?.accept_rate === "number" ? spec.accept_rate : undefined,
		kvPagesUsed: Number(sched?.kv_pages_used ?? 0) || 0,
		kvPagesTotal: Number(sched?.kv_pages_total ?? 0) || 0,
		activeSessions: Number(sched?.active_sessions ?? 0) || 0,
		activeDecodeSlots: Number(sched?.active_decode_slots ?? 0) || 0,
		maxActiveSlots: AIRIG_MAX_ACTIVE_SLOTS,
		cpuPinnedWorkers: Number(sched?.cpu_pinned_workers ?? 0) || 0,
		hostFreeRamMib: mem.availableMib,
		hostTotalRamMib: mem.totalMib,
	};
}

export async function releaseAiRigSession(params: {
	baseUrl?: string;
	sessionId?: string;
	all?: boolean;
	timeoutMs?: number;
}): Promise<{ ok: boolean; releasedCount: number; activeSessions?: number; kvPagesUsed?: number }> {
	const origin = resolveAiRigOrigin(params.baseUrl);
	const body = params.all ? { all: true } : { session_id: params.sessionId };
	if (!params.all && !params.sessionId) {
		return { ok: false, releasedCount: 0 };
	}
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), params.timeoutMs ?? 2000);
	try {
		const res = await fetch(`${origin}/v1/swarm/release`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify(body),
			signal: controller.signal,
		});
		if (!res.ok) return { ok: false, releasedCount: 0 };
		const data = (await res.json()) as any;
		return {
			ok: true,
			releasedCount: Number(data?.released_count ?? 0) || 0,
			activeSessions: typeof data?.active_sessions === "number" ? data.active_sessions : undefined,
			kvPagesUsed: typeof data?.kv_pages_used === "number" ? data.kv_pages_used : undefined,
		};
	} catch {
		return { ok: false, releasedCount: 0 };
	} finally {
		clearTimeout(timer);
	}
}

/**
 * Closed-loop concurrency scheduler tuned for AI-Rig's 4-slot continuous batcher:
 * 1. Never exceeds AI-Rig's `maxActiveSlots` (4) minus any external active decode slots.
 * 2. Reserves ~320 KV pages (~5K tokens) per concurrent subagent so parallel scouts
 *    never exhaust the paged FP8 KV pool alongside the parent session.
 * 3. Protects host RAM headroom (~2 GiB floor + 450 MiB per child Node/tool tree).
 */
export function computeSubagentBudget(params: {
	requestedConcurrency: number;
	taskCount: number;
	telemetry: AiRigTelemetry;
}): SubagentBudgetDecision {
	const requested = Math.max(1, Math.min(params.requestedConcurrency, params.taskCount));
	const maxSlots = Math.max(1, params.telemetry.maxActiveSlots);
	const freeDecodeSlots = params.telemetry.reachable
		? Math.max(1, maxSlots - params.telemetry.activeDecodeSlots)
		: maxSlots;
	const slotCapped = Math.min(requested, freeDecodeSlots);

	const kvPagesFree = Math.max(0, params.telemetry.kvPagesTotal - params.telemetry.kvPagesUsed);
	const pagesPerChild = 320; // ~5,120 tokens per concurrent subagent
	const kvSafeSlots =
		params.telemetry.reachable && params.telemetry.kvPagesTotal > 0
			? Math.max(1, Math.floor(kvPagesFree / pagesPerChild))
			: maxSlots;

	const ramFloorMib = 2048;
	const perSubagentProcessMib = 450;
	const availableForChildrenMib = params.telemetry.hostFreeRamMib - ramFloorMib;
	const ramSafeSlots =
		availableForChildrenMib <= perSubagentProcessMib
			? 1
			: Math.max(1, Math.floor(availableForChildrenMib / perSubagentProcessMib));

	const effective = Math.max(1, Math.min(slotCapped, kvSafeSlots, ramSafeSlots));
	const requiredSafeRamMib = ramFloorMib + requested * perSubagentProcessMib;

	if (effective < requested) {
		const reasons: string[] = [];
		if (params.telemetry.reachable && freeDecodeSlots < requested) {
			reasons.push(`free batch slots=${freeDecodeSlots}/${maxSlots}`);
		}
		if (params.telemetry.reachable && params.telemetry.kvPagesTotal > 0 && kvSafeSlots < requested) {
			reasons.push(`free KV pages=${kvPagesFree}/${params.telemetry.kvPagesTotal} (${(kvPagesFree * AIRIG_TOKENS_PER_KV_PAGE).toLocaleString()} tok)`);
		}
		if (ramSafeSlots < requested) {
			reasons.push(`free RAM=${params.telemetry.hostFreeRamMib} MiB (need >=${requiredSafeRamMib} MiB)`);
		}
		return {
			effectiveConcurrency: effective,
			requestedConcurrency: requested,
			maxSlots,
			kvPagesFree,
			hostFreeRamMib: params.telemetry.hostFreeRamMib,
			requiredSafeRamMib,
			throttled: true,
			reason: `Clamped parallel subagents ${requested} -> ${effective} (${reasons.join("; ")})`,
		};
	}

	return {
		effectiveConcurrency: effective,
		requestedConcurrency: requested,
		maxSlots,
		kvPagesFree,
		hostFreeRamMib: params.telemetry.hostFreeRamMib,
		requiredSafeRamMib,
		throttled: false,
	};
}

export function stripReasoningScratchpads(raw: string): string {
	return raw
		.replace(/<think>[\s\S]*?<\/think>/gi, "")
		.replace(/<scratchpad>[\s\S]*?<\/scratchpad>/gi, "")
		.replace(/<analysis>[\s\S]*?<\/analysis>/gi, "")
		.trim();
}

export interface OneShotCompletionResult {
	text: string;
	usage?: Usage;
	usedAiRigOneShot: boolean;
}

/**
 * Ephemeral one-shot completion for compaction & handoff.
 * Sends `ephemeral: true` and `reasoning_effort: "low"` to AI-Rig so
 * one-shot summaries auto-release their KV pages and recurrent slot immediately.
 */
export async function completeOneShotSummary(params: {
	baseUrl?: string;
	apiKey?: string;
	headers?: Record<string, string>;
	modelId: string;
	systemPrompt?: string;
	userPrompt: string;
	maxTokens?: number;
	signal?: AbortSignal;
}): Promise<OneShotCompletionResult | null> {
	const origin = resolveAiRigOrigin(params.baseUrl);
	const messages: Array<{ role: string; content: string }> = [];
	if (params.systemPrompt) {
		messages.push({ role: "system", content: params.systemPrompt });
	}
	messages.push({ role: "user", content: params.userPrompt });

	const reqHeaders: Record<string, string> = {
		"Content-Type": "application/json",
		...(params.headers ?? {}),
	};
	if (params.apiKey) {
		reqHeaders.Authorization = `Bearer ${params.apiKey}`;
	}

	const payload = {
		model: params.modelId,
		messages,
		stream: false,
		temperature: 0.2,
		max_tokens: params.maxTokens ?? 4096,
		enable_thinking: true,
		reasoning_effort: "low",
		ephemeral: true,
	};

	const res = await fetch(`${origin}/v1/chat/completions`, {
		method: "POST",
		headers: reqHeaders,
		body: JSON.stringify(payload),
		signal: params.signal,
	});
	if (!res.ok) {
		return null;
	}
	const data = (await res.json()) as any;
	const choice = data?.choices?.[0]?.message;
	const rawContent = typeof choice?.content === "string" ? choice.content : "";
	const cleaned = stripReasoningScratchpads(rawContent);
	if (!cleaned) return null;

	const promptTokens = Number(data?.usage?.prompt_tokens ?? 0) || 0;
	const completionTokens = Number(data?.usage?.completion_tokens ?? 0) || 0;
	const cachedTokens = Number(data?.usage?.prompt_tokens_details?.cached_tokens ?? 0) || 0;

	return {
		text: cleaned,
		usage: {
			input: Math.max(0, promptTokens - cachedTokens),
			output: completionTokens,
			cacheRead: cachedTokens,
			cacheWrite: 0,
			totalTokens: promptTokens + completionTokens,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		usedAiRigOneShot: true,
	};
}
