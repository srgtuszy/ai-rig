import * as fs from "node:fs";
import * as path from "node:path";

/**
 * Air-Gapped, Suggestion-Only Frontier Model Scout (`Pillar 0.2`).
 * SECURITY BOUNDARIES:
 * - Fetches ONLY structured JSON metadata from `https://huggingface.co/api/models` (hard domain check, redirect: "error").
 * - ZERO tools, ZERO shell, ZERO weight downloads, ZERO edits to `config/nodes.toml`.
 * - Output stored in `knowledge/model_watch.json` is strictly for human Dashboard rendering and NEVER enters Autopilot prompts.
 */

export interface ModelWatchCandidate {
	modelId: string;
	author: string;
	downloads: number;
	likes: number;
	lastModified: string;
	url: string;
	estimatedTotalParamsB: number | null;
	estimatedActiveParamsB: number | null;
	isMoe: boolean;
	backendCompatibility: "native_deepseek41" | "native_qwen4exp" | "native_glm5next" | "new_backend_required";
	rigFitTier: "100pct_vram" | "harex_hybrid_vram_ddr5_nvme" | "ddr5_warm_fit" | "exceeds_single_node_sweet_spot";
	estDecodeTokS: string;
	recommendationScore: number;
	rationale: string;
	userState: "new" | "bookmarked" | "dismissed";
}

export interface ModelWatchState {
	lastScanTimestamp: string | null;
	advisoryOnly: true;
	candidates: ModelWatchCandidate[];
	lastError?: string;
}

const ALLOWED_HOST = "huggingface.co";
const DEFAULT_ORGS = ["deepseek-ai", "Qwen", "zai-org", "THUDM", "moonshotai", "MiniMaxAI", "unsloth"];

function sanitizePlainText(input: unknown, maxLen = 140): string {
	const raw = String(input ?? "");
	return raw.replace(/[^\x20-\x7E]/g, "").slice(0, maxLen);
}

function parseParamScaleFromName(id: string): { totalB: number | null; activeB: number | null; isMoe: boolean } {
	const totalMatch = id.match(/(\d+(?:\.\d+)?)\s*[Bb]/);
	const activeMatch = id.match(/-[Aa](\d+(?:\.\d+)?)[Bb]/);
	const totalB = totalMatch ? Number(totalMatch[1]) : null;
	const activeB = activeMatch ? Number(activeMatch[1]) : null;
	const isMoe = activeB !== null || /moe|deepseek-v[34]|qwen[34].*-a\d|glm-5/i.test(id);
	return { totalB, activeB, isMoe };
}

function evaluateGigachadRoofline(modelId: string, tags: string[]): Omit<
	ModelWatchCandidate,
	"modelId" | "author" | "downloads" | "likes" | "lastModified" | "url" | "userState"
> {
	const idLow = modelId.toLowerCase();
	const tagStr = tags.join(" ").toLowerCase();
	const { totalB, activeB, isMoe } = parseParamScaleFromName(modelId);

	let backendCompatibility: ModelWatchCandidate["backendCompatibility"] = "new_backend_required";
	if (idLow.includes("deepseek-v4") || tagStr.includes("deepseek41")) {
		backendCompatibility = "native_deepseek41";
	} else if (idLow.includes("qwen4") || idLow.includes("qwen3.8") || idLow.includes("qwen3_next")) {
		backendCompatibility = "native_qwen4exp";
	} else if (idLow.includes("glm-5") || idLow.includes("glm5")) {
		backendCompatibility = "native_glm5next";
	}

	const effTotalB = totalB ?? (idLow.includes("deepseek-v4") ? 685 : null);
	const effActiveB = activeB ?? (isMoe && effTotalB ? Math.max(3, Math.round(effTotalB * 0.055)) : effTotalB);

	let rigFitTier: ModelWatchCandidate["rigFitTier"] = "harex_hybrid_vram_ddr5_nvme";
	let estDecodeTokS = "18–30 tok/s (spec_k=4)";
	let score = 50;

	if (effTotalB !== null && effTotalB <= 42) {
		rigFitTier = "100pct_vram";
		estDecodeTokS = effActiveB && effActiveB <= 4 ? "125–155 tok/s (100% VRAM)" : "28–55 tok/s (100% VRAM)";
		score += 25;
	} else if (effTotalB !== null && effTotalB <= 120) {
		rigFitTier = "ddr5_warm_fit";
		estDecodeTokS = "55–90 tok/s (VRAM + 64GiB DDR5)";
		score += 22;
	} else if (effTotalB !== null && effTotalB <= 800 && isMoe) {
		rigFitTier = "harex_hybrid_vram_ddr5_nvme";
		estDecodeTokS = "22–32 tok/s (H-AREX Q8_0 + MXFP4 + 2xNVMe)";
		score += 20;
	} else if (effTotalB !== null && effTotalB > 800) {
		rigFitTier = "exceeds_single_node_sweet_spot";
		estDecodeTokS = "< 12 tok/s (NVMe-bound)";
		score -= 15;
	}

	if (backendCompatibility !== "new_backend_required") score += 20;
	if (/coder|code|flash|instruct|r1|v4|qwen4|glm-5/i.test(modelId)) score += 10;
	if (/gguf|mxfp4|imatrix/i.test(`${modelId} ${tagStr}`)) score += 8;

	const rationale = [
		backendCompatibility === "new_backend_required"
			? "Requires new EngineBackend / GGUF arch wiring"
			: `Compatible with existing ${backendCompatibility.replace("native_", "")} backend`,
		effTotalB ? `~${effTotalB}B total${effActiveB ? ` (~${effActiveB}B active)` : ""}` : "Param count unspecified in ID",
		`Fit: ${rigFitTier.replaceAll("_", " ")} (${estDecodeTokS})`,
	].join(" · ");

	return {
		estimatedTotalParamsB: effTotalB,
		estimatedActiveParamsB: effActiveB,
		isMoe,
		backendCompatibility,
		rigFitTier,
		estDecodeTokS,
		recommendationScore: Math.max(0, Math.min(100, score)),
		rationale,
	};
}

export function loadModelWatchState(repoRoot: string): ModelWatchState {
	const p = path.join(repoRoot, "knowledge", "model_watch.json");
	if (!fs.existsSync(p)) {
		return { lastScanTimestamp: null, advisoryOnly: true, candidates: [] };
	}
	try {
		const parsed = JSON.parse(fs.readFileSync(p, "utf8")) as ModelWatchState;
		return {
			lastScanTimestamp: parsed.lastScanTimestamp ?? null,
			advisoryOnly: true,
			candidates: Array.isArray(parsed.candidates) ? parsed.candidates : [],
			lastError: parsed.lastError,
		};
	} catch {
		return { lastScanTimestamp: null, advisoryOnly: true, candidates: [] };
	}
}

export function updateModelWatchItemStatus(
	repoRoot: string,
	modelId: string,
	userState: "new" | "bookmarked" | "dismissed",
): ModelWatchState {
	const st = loadModelWatchState(repoRoot);
	for (const c of st.candidates) {
		if (c.modelId === modelId) {
			c.userState = userState;
		}
	}
	const p = path.join(repoRoot, "knowledge", "model_watch.json");
	fs.mkdirSync(path.dirname(p), { recursive: true });
	fs.writeFileSync(p, JSON.stringify(st, null, 2), "utf8");
	return st;
}

export async function runAdvisoryModelScoutScan(
	repoRoot: string,
	orgs: string[] = DEFAULT_ORGS,
): Promise<ModelWatchState> {
	const prev = loadModelWatchState(repoRoot);
	const prevStatus = new Map<string, ModelWatchCandidate["userState"]>();
	for (const c of prev.candidates) prevStatus.set(c.modelId, c.userState);

	const found = new Map<string, ModelWatchCandidate>();
	let lastError: string | undefined;

	for (const org of orgs) {
		const safeOrg = org.replace(/[^A-Za-z0-9_-]/g, "");
		if (!safeOrg) continue;
		const apiUrl = new URL("https://huggingface.co/api/models");
		if (apiUrl.hostname !== ALLOWED_HOST) continue;
		apiUrl.searchParams.set("author", safeOrg);
		apiUrl.searchParams.set("sort", "lastModified");
		apiUrl.searchParams.set("direction", "-1");
		apiUrl.searchParams.set("limit", "12");

		try {
			const res = await fetch(apiUrl.toString(), {
				method: "GET",
				redirect: "error",
				headers: { Accept: "application/json", "User-Agent": "ai-rig-advisory-model-scout/0.1" },
				signal: AbortSignal.timeout(8_000),
			});
			if (!res.ok) continue;
			const rawBytes = await res.arrayBuffer();
			if (rawBytes.byteLength > 2 * 1024 * 1024) continue;
			const items = JSON.parse(Buffer.from(rawBytes).toString("utf8"));
			if (!Array.isArray(items)) continue;

			for (const item of items) {
				const modelId = sanitizePlainText(item?.id ?? item?.modelId, 120);
				if (!modelId || !modelId.includes("/")) continue;
				// Filter out vision/audio/embedding-only models
				if (/whisper|tts|asr|rerank|embed|clip|vae|flux|sdxl/i.test(modelId)) continue;
				const tags = Array.isArray(item?.tags)
					? item.tags.slice(0, 20).map((t: unknown) => sanitizePlainText(t, 40))
					: [];
				const fit = evaluateGigachadRoofline(modelId, tags);
				found.set(modelId, {
					modelId,
					author: safeOrg,
					downloads: Number(item?.downloads ?? 0) || 0,
					likes: Number(item?.likes ?? 0) || 0,
					lastModified: sanitizePlainText(item?.lastModified ?? "", 40),
					url: `https://huggingface.co/${encodeURIComponent(safeOrg)}/${encodeURIComponent(modelId.split("/")[1] ?? "")}`,
					...fit,
					userState: prevStatus.get(modelId) ?? "new",
				});
			}
		} catch (err) {
			lastError = err instanceof Error ? sanitizePlainText(err.message, 120) : "network_unavailable";
		}
	}

	const merged = found.size > 0 ? Array.from(found.values()) : prev.candidates;
	merged.sort((a, b) => b.recommendationScore - a.recommendationScore || b.likes - a.likes);

	const nextState: ModelWatchState = {
		lastScanTimestamp: new Date().toISOString(),
		advisoryOnly: true,
		candidates: merged.slice(0, 40),
		...(lastError && found.size === 0 ? { lastError } : {}),
	};
	const outPath = path.join(repoRoot, "knowledge", "model_watch.json");
	fs.mkdirSync(path.dirname(outPath), { recursive: true });
	fs.writeFileSync(outPath, JSON.stringify(nextState, null, 2), "utf8");
	return nextState;
}
