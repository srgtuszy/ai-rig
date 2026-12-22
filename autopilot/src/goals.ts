import * as fs from "node:fs";
import * as path from "node:path";

export interface AutopilotGoalProfile {
	name: string;
	description: string;
	decodeWeight: number;
	prefillWeight: number;
	mxfp4HeadroomWeight: number;
}

export interface AutopilotGoalsConfig {
	activeProfile: string;
	schedule: {
		enabled: boolean;
		windowStartLocal: string;
		windowCutoffLocal: string;
		windowEndLocal: string;
		modelScoutLocal: string;
		minIdleMinutes: number;
		maxIterationsPerNight: number;
		maxConsecutiveFailures: number;
	};
	promotion: {
		mode: "auto_promote" | "staging_branch";
		stagingBranch: string;
		minPrimaryImprovementPct: number;
		maxSecondaryRegressionPct: number;
		measuredTrials: number;
		warmupTrials: number;
		requireLiveChatProbe: boolean;
	};
	invariants: {
		targetModel: string;
		requireQ8DenseTrunk: boolean;
		minDenseVramMb: number;
		minBankAMxfp4Experts: number;
		requireScreenedLmHeadExactTop512: boolean;
		requireGreedySpecParity: boolean;
		maxPplDelta: number;
		requireRustCodegenPass: boolean;
		minFreeVramMb: number;
		maxVmSwapKb: number;
		maxForkLatencyUs: number;
		requireZeroKvLeakOnRelease: boolean;
		requireZeroCompilerWarnings: boolean;
		maxStaticLdsBytes: number;
		maxScratchSpillBytes: number;
		maxGpuEdgeTempC: number;
		maxGpuVramTempC: number;
	};
	sandbox: {
		noBuiltinBash: boolean;
		cargoOfflineLocked: boolean;
		maxFilesChanged: number;
		maxLinesChanged: number;
		maxTurnsPerPhase: number;
		maxCompileRetries: number;
		writableGlobs: string[];
		immutableDenylist: string[];
		forbiddenDiffPatterns: string[];
	};
	profiles: Record<string, AutopilotGoalProfile>;
	modelScout: {
		enabled: boolean;
		advisoryOnly: true;
		allowedApiHosts: string[];
		watchedOrgs: string[];
	};
	learning: {
		mode: "unified" | "engine_perf" | "tool_rl" | "knowledge_only";
		consolidateKnowledgeNightly: boolean;
		consolidationLocal: string;
		lookbackDays: number;
		toolRlEnabled: boolean;
		toolRlMaxNights: number;
		toolRlTargetPassRate: number;
		toolRlColabGpu: string;
		toolRlEpochs: number;
		toolRlLoraRank: number;
		toolRlMaxValKl: number;
	};
}

export function defaultGoalsConfig(): AutopilotGoalsConfig {
	return {
		activeProfile: "max_speed_preserve_quant",
		schedule: {
			enabled: true,
			windowStartLocal: "01:00",
			windowCutoffLocal: "05:30",
			windowEndLocal: "06:00",
			modelScoutLocal: "05:45",
			minIdleMinutes: 15,
			maxIterationsPerNight: 6,
			maxConsecutiveFailures: 3,
		},
		promotion: {
			mode: "auto_promote",
			stagingBranch: "autopilot/staging",
			minPrimaryImprovementPct: 1.5,
			maxSecondaryRegressionPct: 1.0,
			measuredTrials: 3,
			warmupTrials: 1,
			requireLiveChatProbe: true,
		},
		invariants: {
			targetModel: "deepseek-v4.1-flash-1214-harex-q8",
			requireQ8DenseTrunk: true,
			minDenseVramMb: 7500,
			minBankAMxfp4Experts: 380,
			requireScreenedLmHeadExactTop512: true,
			requireGreedySpecParity: true,
			maxPplDelta: 0.01,
			requireRustCodegenPass: true,
			minFreeVramMb: 512,
			maxVmSwapKb: 0,
			maxForkLatencyUs: 2000,
			requireZeroKvLeakOnRelease: true,
			requireZeroCompilerWarnings: true,
			maxStaticLdsBytes: 16384,
			maxScratchSpillBytes: 0,
			maxGpuEdgeTempC: 95,
			maxGpuVramTempC: 92,
		},
		sandbox: {
			noBuiltinBash: true,
			cargoOfflineLocked: true,
			maxFilesChanged: 4,
			maxLinesChanged: 300,
			maxTurnsPerPhase: 18,
			maxCompileRetries: 4,
			writableGlobs: [
				"crates/airig-models/src/**",
				"crates/airig-cpu/src/**",
				"crates/airig-hip/src/**",
				"crates/airig-hip/kernels/**",
				"crates/airig-scheduler/src/**",
				"crates/airig-router/src/**",
				"crates/airig-grammar/src/**",
				"crates/airig-trace/src/**",
			],
			immutableDenylist: [
				"Cargo.toml",
				"Cargo.lock",
				"**/Cargo.toml",
				"**/build.rs",
				"crates/*/tests/**",
				"bins/**",
				"autopilot/**",
				"dashboard/**",
				"sys/**",
				"config/**",
				"scripts/**",
				"knowledge/experiments.jsonl",
				".pi/**",
				".git/**",
			],
			forbiddenDiffPatterns: [
				"std::process::Command",
				"tokio::process::Command",
				"TcpStream::connect",
				"UdpSocket::bind",
				"remove_dir_all",
				"libc::system",
				"libc::exec",
				"AIRIG_DISABLE_HAREX",
			],
		},
		profiles: {
			max_speed_preserve_quant: {
				name: "max_speed_preserve_quant",
				description:
					"Maximize cold/warm decode tok/s and 32K/Radix prefill tok/s while preserving 100% Q8_0 dense trunk and >= 380 MXFP4 Bank A experts.",
				decodeWeight: 0.55,
				prefillWeight: 0.35,
				mxfp4HeadroomWeight: 0.1,
			},
			decode_focus: {
				name: "decode_focus",
				description: "Prioritize single-stream and DSML tool-calling decode tok/s.",
				decodeWeight: 0.8,
				prefillWeight: 0.15,
				mxfp4HeadroomWeight: 0.05,
			},
			prefill_ttft_focus: {
				name: "prefill_ttft_focus",
				description: "Prioritize 32K BF16 Mega-Slab prefill tok/s and Radix KV TTFT.",
				decodeWeight: 0.2,
				prefillWeight: 0.75,
				mxfp4HeadroomWeight: 0.05,
			},
			expand_mxfp4_headroom: {
				name: "expand_mxfp4_headroom",
				description: "Reclaim scratch VRAM without losing speed to pin more native MXFP4 experts in Bank A.",
				decodeWeight: 0.35,
				prefillWeight: 0.2,
				mxfp4HeadroomWeight: 0.45,
			},
		},
		modelScout: {
			enabled: true,
			advisoryOnly: true,
			allowedApiHosts: ["huggingface.co", "api.github.com"],
			watchedOrgs: ["deepseek-ai", "Qwen", "THUDM", "zai-org", "moonshotai", "MiniMaxAI", "unsloth"],
		},
		learning: {
			mode: "unified",
			consolidateKnowledgeNightly: true,
			consolidationLocal: "05:35",
			lookbackDays: 14,
			toolRlEnabled: true,
			toolRlMaxNights: 5,
			toolRlTargetPassRate: 0.9,
			toolRlColabGpu: "A100",
			toolRlEpochs: 3,
			toolRlLoraRank: 32,
			toolRlMaxValKl: 0.025,
		},
	};
}

function parseSimpleScalar(raw: string): unknown {
	const v = raw.trim();
	if (v === "true") return true;
	if (v === "false") return false;
	if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
		return v.slice(1, -1);
	}
	const num = Number(v);
	if (!Number.isNaN(num) && v !== "") return num;
	return v;
}

/**
 * Lightweight TOML subset loader + runtime override store for `config/autopilot_goals.toml`.
 * Never relaxes immutable security/sandbox floors (`advisoryOnly`, `noBuiltinBash`, `immutableDenylist`).
 */
export function loadGoalsConfig(repoRoot: string): AutopilotGoalsConfig {
	const cfg = defaultGoalsConfig();
	const tomlPath = path.join(repoRoot, "config", "autopilot_goals.toml");
	if (fs.existsSync(tomlPath)) {
		const txt = fs.readFileSync(tomlPath, "utf8");
		let section = "";
		for (const rawLine of txt.split("\n")) {
			const noComment = rawLine.replace(/\s+#.*$/, "").trim();
			if (!noComment || noComment.startsWith("#")) continue;
			const secMatch = noComment.match(/^\[([A-Za-z0-9_.-]+)\]$/);
			if (secMatch) {
				section = secMatch[1];
				continue;
			}
			const kvMatch = noComment.match(/^([A-Za-z0-9_]+)\s*=\s*(.+)$/);
			if (!kvMatch) continue;
			const [, key, valRaw] = kvMatch;
			if (valRaw.startsWith("[")) continue;
			const val = parseSimpleScalar(valRaw);

			if (!section && key === "active_profile" && typeof val === "string") {
				cfg.activeProfile = val;
			} else if (section === "schedule") {
				if (key === "enabled" && typeof val === "boolean") cfg.schedule.enabled = val;
				if (key === "window_start_local" && typeof val === "string") cfg.schedule.windowStartLocal = val;
				if (key === "window_cutoff_local" && typeof val === "string") cfg.schedule.windowCutoffLocal = val;
				if (key === "window_end_local" && typeof val === "string") cfg.schedule.windowEndLocal = val;
				if (key === "model_scout_local" && typeof val === "string") cfg.schedule.modelScoutLocal = val;
				if (key === "min_idle_minutes" && typeof val === "number") cfg.schedule.minIdleMinutes = val;
				if (key === "max_iterations_per_night" && typeof val === "number") cfg.schedule.maxIterationsPerNight = val;
				if (key === "max_consecutive_failures" && typeof val === "number") cfg.schedule.maxConsecutiveFailures = val;
			} else if (section === "promotion") {
				if (key === "mode" && (val === "auto_promote" || val === "staging_branch")) cfg.promotion.mode = val;
				if (key === "min_primary_improvement_pct" && typeof val === "number") {
					cfg.promotion.minPrimaryImprovementPct = val;
				}
				if (key === "max_secondary_regression_pct" && typeof val === "number") {
					cfg.promotion.maxSecondaryRegressionPct = val;
				}
				if (key === "measured_trials" && typeof val === "number") cfg.promotion.measuredTrials = val;
			} else if (section === "invariants") {
				if (key === "target_model" && typeof val === "string") cfg.invariants.targetModel = val;
				if (key === "min_bank_a_mxfp4_experts" && typeof val === "number") {
					cfg.invariants.minBankAMxfp4Experts = Math.max(380, val);
				}
				if (key === "max_ppl_delta" && typeof val === "number") cfg.invariants.maxPplDelta = val;
				if (key === "min_free_vram_mb" && typeof val === "number") cfg.invariants.minFreeVramMb = Math.max(400, val);
			} else if (section === "learning") {
				if (
					key === "mode" &&
					(val === "unified" || val === "engine_perf" || val === "tool_rl" || val === "knowledge_only")
				) {
					cfg.learning.mode = val;
				}
				if (key === "consolidate_knowledge_nightly" && typeof val === "boolean") {
					cfg.learning.consolidateKnowledgeNightly = val;
				}
				if (key === "consolidation_local" && typeof val === "string") {
					cfg.learning.consolidationLocal = val;
				}
				if (key === "lookback_days" && typeof val === "number") {
					cfg.learning.lookbackDays = Math.max(1, Math.min(90, val));
				}
				if (key === "tool_rl_enabled" && typeof val === "boolean") cfg.learning.toolRlEnabled = val;
				if (key === "tool_rl_max_nights" && typeof val === "number") {
					cfg.learning.toolRlMaxNights = Math.max(1, Math.min(30, val));
				}
				if (key === "tool_rl_target_pass_rate" && typeof val === "number") {
					cfg.learning.toolRlTargetPassRate = Math.max(0.5, Math.min(1.0, val));
				}
				if (key === "tool_rl_colab_gpu" && typeof val === "string") cfg.learning.toolRlColabGpu = val;
				if (key === "tool_rl_epochs" && typeof val === "number") {
					cfg.learning.toolRlEpochs = Math.max(1, Math.min(10, val));
				}
				if (key === "tool_rl_lora_rank" && typeof val === "number") {
					cfg.learning.toolRlLoraRank = Math.max(4, Math.min(128, val));
				}
				if (key === "tool_rl_max_val_kl" && typeof val === "number") {
					cfg.learning.toolRlMaxValKl = Math.max(0.005, Math.min(0.1, val));
				}
			}
		}
	}

	// Optional dashboard UI runtime state override (strictly non-security preferences: activeProfile & schedule hours)
	const overridePath = path.join(repoRoot, "knowledge", "goals_override.json");
	if (fs.existsSync(overridePath)) {
		try {
			const ov = JSON.parse(fs.readFileSync(overridePath, "utf8"));
			if (typeof ov.activeProfile === "string" && cfg.profiles[ov.activeProfile]) {
				cfg.activeProfile = ov.activeProfile;
			}
			if (ov.schedule && typeof ov.schedule === "object") {
				if (typeof ov.schedule.enabled === "boolean") cfg.schedule.enabled = ov.schedule.enabled;
				if (typeof ov.schedule.windowStartLocal === "string") {
					cfg.schedule.windowStartLocal = ov.schedule.windowStartLocal;
				}
				if (typeof ov.schedule.windowCutoffLocal === "string") {
					cfg.schedule.windowCutoffLocal = ov.schedule.windowCutoffLocal;
				}
				if (typeof ov.schedule.windowEndLocal === "string") {
					cfg.schedule.windowEndLocal = ov.schedule.windowEndLocal;
				}
				if (typeof ov.schedule.minIdleMinutes === "number") {
					cfg.schedule.minIdleMinutes = Math.max(1, ov.schedule.minIdleMinutes);
				}
				if (typeof ov.schedule.maxIterationsPerNight === "number") {
					cfg.schedule.maxIterationsPerNight = Math.min(20, Math.max(1, ov.schedule.maxIterationsPerNight));
				}
			}
			if (ov.promotion?.mode === "auto_promote" || ov.promotion?.mode === "staging_branch") {
				cfg.promotion.mode = ov.promotion.mode;
			}
			if (ov.learning && typeof ov.learning === "object") {
				if (
					ov.learning.mode === "unified" ||
					ov.learning.mode === "engine_perf" ||
					ov.learning.mode === "tool_rl" ||
					ov.learning.mode === "knowledge_only"
				) {
					cfg.learning.mode = ov.learning.mode;
				}
				if (typeof ov.learning.consolidateKnowledgeNightly === "boolean") {
					cfg.learning.consolidateKnowledgeNightly = ov.learning.consolidateKnowledgeNightly;
				}
				if (typeof ov.learning.toolRlEnabled === "boolean") {
					cfg.learning.toolRlEnabled = ov.learning.toolRlEnabled;
				}
				if (typeof ov.learning.toolRlMaxNights === "number") {
					cfg.learning.toolRlMaxNights = Math.max(1, Math.min(30, ov.learning.toolRlMaxNights));
				}
				if (typeof ov.learning.toolRlTargetPassRate === "number") {
					cfg.learning.toolRlTargetPassRate = Math.max(0.5, Math.min(1.0, ov.learning.toolRlTargetPassRate));
				}
			}
		} catch {
			// ignore malformed override
		}
	}

	// Re-assert hard non-negotiable security floors
	cfg.sandbox.noBuiltinBash = true;
	cfg.sandbox.cargoOfflineLocked = true;
	cfg.modelScout.advisoryOnly = true;
	return cfg;
}

export function saveGoalsOverride(
	repoRoot: string,
	patch: {
		activeProfile?: string;
		schedule?: Partial<AutopilotGoalsConfig["schedule"]>;
		promotion?: { mode?: "auto_promote" | "staging_branch" };
		learning?: Partial<AutopilotGoalsConfig["learning"]>;
	},
): AutopilotGoalsConfig {
	const overridePath = path.join(repoRoot, "knowledge", "goals_override.json");
	fs.mkdirSync(path.dirname(overridePath), { recursive: true });
	let cur: Record<string, any> = {};
	if (fs.existsSync(overridePath)) {
		try {
			cur = JSON.parse(fs.readFileSync(overridePath, "utf8"));
		} catch {
			cur = {};
		}
	}
	if (patch.activeProfile) cur.activeProfile = patch.activeProfile;
	if (patch.schedule) cur.schedule = { ...(cur.schedule ?? {}), ...patch.schedule };
	if (patch.promotion) cur.promotion = { ...(cur.promotion ?? {}), ...patch.promotion };
	if (patch.learning) cur.learning = { ...(cur.learning ?? {}), ...patch.learning };
	fs.writeFileSync(overridePath, JSON.stringify(cur, null, 2), "utf8");
	return loadGoalsConfig(repoRoot);
}
