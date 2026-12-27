import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

export interface HsacoKernelMetrics {
	name: string;
	vgprCount: number;
	sgprCount: number;
	ldsBytes: number;
	scratchBytes: number;
	vgprSpills: number;
	sgprSpills: number;
	wavefrontSize: number;
	maxFlatWorkgroupSize: number;
	wgpMode: number;
	usesDynamicStack: boolean;
	estMaxWgPerCuByLds: number;
	estMaxWavesPerSimdByVgpr: number;
	ldsGateOk: boolean;
	spillGateOk: boolean;
}

export interface HsacoDisasmSummary {
	kernel: string;
	totalInstructions: number;
	wmmaCount: number;
	vopdDualIssueCount: number;
	ldsOpsCount: number;
	globalMemOpsCount: number;
	waitcntCount: number;
	snippet: string;
}

export interface HsacoGateDiff {
	passed: boolean;
	newLdsViolations: Array<{ name: string; baselineLds?: number; candidateLds: number; limit: number }>;
	newSpillViolations: Array<{ name: string; baselineScratch?: number; candidateScratch: number; candidateVgprSpills: number }>;
	changedKernels: Array<{
		name: string;
		vgprDelta: number;
		ldsDelta: number;
		scratchDelta: number;
		candidate: HsacoKernelMetrics;
	}>;
}

export function diffHsacoReports(
	baseline: HsacoInspectionReport,
	candidate: HsacoInspectionReport,
): HsacoGateDiff {
	const baseMap = new Map<string, HsacoKernelMetrics>();
	for (const k of baseline.kernels) baseMap.set(k.name, k);

	const newLdsViolations: HsacoGateDiff["newLdsViolations"] = [];
	const newSpillViolations: HsacoGateDiff["newSpillViolations"] = [];
	const changedKernels: HsacoGateDiff["changedKernels"] = [];

	for (const ck of candidate.kernels) {
		const bk = baseMap.get(ck.name);
		const changed =
			!bk ||
			bk.vgprCount !== ck.vgprCount ||
			bk.sgprCount !== ck.sgprCount ||
			bk.ldsBytes !== ck.ldsBytes ||
			bk.scratchBytes !== ck.scratchBytes ||
			bk.vgprSpills !== ck.vgprSpills;

		if (changed) {
			changedKernels.push({
				name: ck.name,
				vgprDelta: ck.vgprCount - (bk?.vgprCount ?? 0),
				ldsDelta: ck.ldsBytes - (bk?.ldsBytes ?? 0),
				scratchDelta: ck.scratchBytes - (bk?.scratchBytes ?? 0),
				candidate: ck,
			});
		}

		// Enforce strict <= 16,384 B LDS on any new kernel, any moe_wmma_dn_* kernel (Invariant #1),
		// or any kernel whose LDS grew past the limit vs baseline.
		const mustHold16k = ck.name.startsWith("moe_wmma_dn_") || !bk || bk.ldsGateOk;
		if (!ck.ldsGateOk && (mustHold16k || (bk && ck.ldsBytes > bk.ldsBytes))) {
			newLdsViolations.push({
				name: ck.name,
				baselineLds: bk?.ldsBytes,
				candidateLds: ck.ldsBytes,
				limit: candidate.maxLdsLimitBytes,
			});
		}

		if (!ck.spillGateOk && (!bk || bk.spillGateOk || ck.scratchBytes > bk.scratchBytes || ck.vgprSpills > bk.vgprSpills)) {
			newSpillViolations.push({
				name: ck.name,
				baselineScratch: bk?.scratchBytes,
				candidateScratch: ck.scratchBytes,
				candidateVgprSpills: ck.vgprSpills,
			});
		}
	}

	return {
		passed: newLdsViolations.length === 0 && newSpillViolations.length === 0,
		newLdsViolations,
		newSpillViolations,
		changedKernels,
	};
}

export interface HsacoInspectionReport {
	hsacoPath: string;
	totalKernels: number;
	maxLdsLimitBytes: number;
	ldsViolations: HsacoKernelMetrics[];
	spillViolations: HsacoKernelMetrics[];
	kernels: HsacoKernelMetrics[];
	disasm?: HsacoDisasmSummary;
}

function resolveRocmRoot(): string {
	if (process.env.ROCM_PATH && fs.existsSync(process.env.ROCM_PATH)) {
		return process.env.ROCM_PATH;
	}
	if (fs.existsSync("/opt/rocm")) return "/opt/rocm";
	return "/opt/rocm-7.2.4";
}

export function findLatestHsaco(repoOrTargetRoot: string): string | null {
	const candidatesRoots = [
		path.join(repoOrTargetRoot, "target", "release", "build"),
		path.join(repoOrTargetRoot, "release", "build"),
		path.join(repoOrTargetRoot, "target", "debug", "build"),
		path.join(repoOrTargetRoot, "debug", "build"),
	];

	let bestPath: string | null = null;
	let bestMtime = -1;

	for (const buildDir of candidatesRoots) {
		if (!fs.existsSync(buildDir)) continue;
		for (const entry of fs.readdirSync(buildDir)) {
			if (!entry.startsWith("airig-hip-")) continue;
			const candidate = path.join(buildDir, entry, "out", "gfx1201_ops.hsaco");
			if (fs.existsSync(candidate)) {
				const st = fs.statSync(candidate);
				if (st.mtimeMs > bestMtime) {
					bestMtime = st.mtimeMs;
					bestPath = candidate;
				}
			}
		}
	}
	return bestPath;
}

export function compileStandaloneHsaco(repoRoot: string, outPath: string): string {
	const rocm = resolveRocmRoot();
	const hipcc = path.join(rocm, "bin", "hipcc");
	const kernelSrc = path.join(repoRoot, "crates", "airig-hip", "kernels", "gfx1201_ops.hip");
	const includeDir = path.join(repoRoot, "crates", "airig-hip", "kernels");
	const arch = process.env.AIRIG_HIP_ARCH ?? "gfx1201";

	const args: string[] = [];
	const env: NodeJS.ProcessEnv = { ...process.env };
	if (fs.existsSync("/usr/lib/gcc/x86_64-linux-gnu/13")) {
		const prev = env.LIBRARY_PATH ?? "";
		env.LIBRARY_PATH = prev
			? `/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu:${prev}`
			: "/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu";
		args.push("--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13");
	}
	args.push("--genco", `--offload-arch=${arch}`, "-O3", "-I", includeDir, kernelSrc, "-o", outPath);

	execFileSync(hipcc, args, { env, stdio: ["ignore", "pipe", "pipe"], timeout: 120_000 });
	return outPath;
}

function unbundleToTempElf(hsacoPath: string, arch = "gfx1201"): { elfPath: string; cleanup: () => void } {
	const rocm = resolveRocmRoot();
	const bundler = path.join(rocm, "llvm", "bin", "clang-offload-bundler");
	const header = fs.readFileSync(hsacoPath).subarray(0, 24).toString("utf8");
	if (!header.startsWith("__CLANG_OFFLOAD_BUNDLE__")) {
		return { elfPath: hsacoPath, cleanup: () => {} };
	}
	const tmpFile = path.join(
		os.tmpdir(),
		`airig_hsaco_${process.pid}_${Date.now()}_${Math.random().toString(16).slice(2)}.o`,
	);
	execFileSync(
		bundler,
		[
			"--unbundle",
			"--type=o",
			`--targets=hipv4-amdgcn-amd-amdhsa--${arch}`,
			`--input=${hsacoPath}`,
			`--output=${tmpFile}`,
		],
		{ stdio: ["ignore", "pipe", "pipe"], timeout: 20_000 },
	);
	return {
		elfPath: tmpFile,
		cleanup: () => {
			try {
				fs.rmSync(tmpFile, { force: true });
			} catch {
				// best-effort temp cleanup
			}
		},
	};
}

function parseAmdgpuNotesYaml(notesOutput: string, maxLdsBytes: number): HsacoKernelMetrics[] {
	const kernels: HsacoKernelMetrics[] = [];
	const startIdx = notesOutput.indexOf("amdhsa.kernels:");
	if (startIdx < 0) return kernels;

	const body = notesOutput.slice(startIdx);
	// Split on top-level kernel list items under amdhsa.kernels (`  - .args:` or `  - .group_segment_fixed_size:`)
	const blocks = body.split(/\n  - (?=\.[a-z_]+:)/g).slice(1);
	for (const block of blocks) {
		const getNum = (key: string, fallback = 0): number => {
			const m = block.match(new RegExp(`^\\s*\\.${key}:\\s*(\\d+)`, "m"));
			return m ? Number(m[1]) : fallback;
		};
		const getStr = (key: string): string => {
			const m = block.match(new RegExp(`^\\s*\\.${key}:\\s*([^\\s\\n]+)`, "m"));
			return m ? m[1].trim() : "";
		};
		const getBool = (key: string): boolean => {
			const m = block.match(new RegExp(`^\\s*\\.${key}:\\s*(true|false)`, "m"));
			return m ? m[1] === "true" : false;
		};

		const name = getStr("name");
		if (!name) continue;
		const vgprCount = getNum("vgpr_count");
		const sgprCount = getNum("sgpr_count");
		const ldsBytes = getNum("group_segment_fixed_size");
		const scratchBytes = getNum("private_segment_fixed_size");
		const vgprSpills = getNum("vgpr_spill_count");
		const sgprSpills = getNum("sgpr_spill_count");
		const wavefrontSize = getNum("wavefront_size", 32);
		const maxFlatWorkgroupSize = getNum("max_flat_workgroup_size", 1024);
		const wgpMode = getNum("workgroup_processor_mode", 1);
		const usesDynamicStack = getBool("uses_dynamic_stack");

		// RDNA 4 (`gfx1201`): 64 KiB LDS per CU (128 KiB per WGP), up to 16 waves per SIMD32 (256 VGPR pool / SIMD32).
		const cuLdsBytes = 65_536;
		const estMaxWgPerCuByLds = ldsBytes === 0 ? 16 : Math.min(16, Math.floor(cuLdsBytes / ldsBytes));
		const vgprAlloc = Math.max(8, Math.ceil(vgprCount / 8) * 8);
		const estMaxWavesPerSimdByVgpr = Math.min(16, Math.max(1, Math.floor(256 / vgprAlloc)));

		kernels.push({
			name,
			vgprCount,
			sgprCount,
			ldsBytes,
			scratchBytes,
			vgprSpills,
			sgprSpills,
			wavefrontSize,
			maxFlatWorkgroupSize,
			wgpMode,
			usesDynamicStack,
			estMaxWgPerCuByLds,
			estMaxWavesPerSimdByVgpr,
			ldsGateOk: ldsBytes <= maxLdsBytes,
			spillGateOk: scratchBytes === 0 && vgprSpills === 0 && sgprSpills === 0 && !usesDynamicStack,
		});
	}
	return kernels;
}

function disassembleKernel(elfPath: string, kernelName: string, maxLines = 140): HsacoDisasmSummary {
	const rocm = resolveRocmRoot();
	const objdump = path.join(rocm, "llvm", "bin", "llvm-objdump");
	const raw = execFileSync(
		objdump,
		["-d", "--mcpu=gfx1201", `--disassemble-symbols=${kernelName}`, elfPath],
		{ encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 25_000, maxBuffer: 32 * 1024 * 1024 },
	);
	const instLines: string[] = [];
	let wmmaCount = 0;
	let vopdDualIssueCount = 0;
	let ldsOpsCount = 0;
	let globalMemOpsCount = 0;
	let waitcntCount = 0;

	for (const line of raw.split("\n")) {
		const trimmed = line.trim();
		if (!trimmed || trimmed.endsWith(":") || trimmed.startsWith("file format") || trimmed.startsWith("Disassembly")) {
			continue;
		}
		instLines.push(trimmed);
		if (/\bv_wmma_/i.test(trimmed)) wmmaCount++;
		if (/\bv_dual_/i.test(trimmed)) vopdDualIssueCount++;
		if (/\bds_(load|store|read|write|bpermute|swizzle)/i.test(trimmed)) ldsOpsCount++;
		if (/\b(global|buffer|flat)_(load|store|atomic)/i.test(trimmed)) globalMemOpsCount++;
		if (/\bs_wait/i.test(trimmed)) waitcntCount++;
	}

	return {
		kernel: kernelName,
		totalInstructions: instLines.length,
		wmmaCount,
		vopdDualIssueCount,
		ldsOpsCount,
		globalMemOpsCount,
		waitcntCount,
		snippet: instLines.slice(0, maxLines).join("\n"),
	};
}

export function inspectHsaco(options: {
	repoRoot: string;
	hsacoPath?: string;
	compileFresh?: boolean;
	filter?: string;
	disasmKernel?: string;
	maxLdsBytes?: number;
	disasmMaxLines?: number;
}): HsacoInspectionReport {
	const rocm = resolveRocmRoot();
	const readelf = path.join(rocm, "llvm", "bin", "llvm-readelf");
	const maxLdsBytes = options.maxLdsBytes ?? 16_384;

	let tempCompiled: string | null = null;
	let targetHsaco = options.hsacoPath ?? null;

	try {
		if (options.compileFresh) {
			tempCompiled = path.join(
				os.tmpdir(),
				`airig_fresh_${process.pid}_${Date.now()}.hsaco`,
			);
			targetHsaco = compileStandaloneHsaco(options.repoRoot, tempCompiled);
		} else if (!targetHsaco) {
			targetHsaco = findLatestHsaco(options.repoRoot);
			if (!targetHsaco) {
				tempCompiled = path.join(
					os.tmpdir(),
					`airig_fresh_${process.pid}_${Date.now()}.hsaco`,
				);
				targetHsaco = compileStandaloneHsaco(options.repoRoot, tempCompiled);
			}
		}

		const { elfPath, cleanup } = unbundleToTempElf(targetHsaco);
		try {
			const notesRaw = execFileSync(readelf, ["--notes", elfPath], {
				encoding: "utf8",
				stdio: ["ignore", "pipe", "pipe"],
				timeout: 20_000,
				maxBuffer: 32 * 1024 * 1024,
			});
			const allKernels = parseAmdgpuNotesYaml(notesRaw, maxLdsBytes);
			const ldsViolations = allKernels.filter((k) => !k.ldsGateOk);
			const spillViolations = allKernels.filter((k) => !k.spillGateOk);

			const needle = options.filter?.trim().toLowerCase();
			const filtered = needle
				? allKernels.filter((k) => k.name.toLowerCase().includes(needle))
				: allKernels;

			const disasm = options.disasmKernel
				? disassembleKernel(elfPath, options.disasmKernel, options.disasmMaxLines ?? 140)
				: undefined;

			return {
				hsacoPath: options.compileFresh ? "<freshly-compiled-gfx1201_ops.hip>" : targetHsaco,
				totalKernels: allKernels.length,
				maxLdsLimitBytes: maxLdsBytes,
				ldsViolations,
				spillViolations,
				kernels: filtered,
				disasm,
			};
		} finally {
			cleanup();
		}
	} finally {
		if (tempCompiled) {
			try {
				fs.rmSync(tempCompiled, { force: true });
			} catch {
				// ignore
			}
		}
	}
}
