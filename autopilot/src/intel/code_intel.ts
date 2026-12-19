import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { type HsacoKernelMetrics, inspectHsaco } from "./hsaco.ts";

export interface SymbolEntry {
	name: string;
	kind: "fn" | "struct" | "enum" | "trait" | "impl" | "hip_global" | "hip_device" | "hip_macro" | "ts_decl";
	file: string;
	line: number;
	signature: string;
}

export interface HipKernelBridgeEntry {
	hipKernelName: string;
	opsFieldName?: string;
	opsLoadLine?: number;
	opsWrapperMethods: Array<{ method: string; line: number }>;
	hipDefinition?: { file: string; line: number; kind: string; signature: string };
	rustEngineCallSites: Array<{ file: string; line: number; snippet: string }>;
	hsaco?: HsacoKernelMetrics;
}

const SKIP_DIRS = new Set(["target", "node_modules", ".git", ".airig-lab", "dist"]);

function walkSourceFiles(rootDir: string, exts: Set<string>, out: string[] = [], relBase = rootDir): string[] {
	if (!fs.existsSync(rootDir)) return out;
	for (const ent of fs.readdirSync(rootDir, { withFileTypes: true })) {
		if (SKIP_DIRS.has(ent.name)) continue;
		const full = path.join(rootDir, ent.name);
		if (ent.isDirectory()) {
			walkSourceFiles(full, exts, out, relBase);
		} else if (ent.isFile()) {
			const ext = path.extname(ent.name);
			if (exts.has(ext)) {
				out.push(path.relative(relBase, full));
			}
		}
	}
	return out;
}

export function extractFileSymbols(repoRoot: string, relFile: string): SymbolEntry[] {
	const full = path.join(repoRoot, relFile);
	if (!fs.existsSync(full)) return [];
	const ext = path.extname(relFile);
	const lines = fs.readFileSync(full, "utf8").split("\n");
	const symbols: SymbolEntry[] = [];

	for (let i = 0; i < lines.length; i++) {
		const raw = lines[i];
		const trimmed = raw.trim();
		if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("/*") || trimmed.startsWith("*")) continue;

		if (ext === ".rs") {
			let m = trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?fn\s+([A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({ name: m[1], kind: "fn", file: relFile, line: i + 1, signature: trimmed.slice(0, 140) });
				continue;
			}
			m = trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(struct|enum|trait)\s+([A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({
					name: m[2],
					kind: m[1] as "struct" | "enum" | "trait",
					file: relFile,
					line: i + 1,
					signature: trimmed.slice(0, 140),
				});
				continue;
			}
			m = trimmed.match(/^impl(?:<[^>]+>)?\s+([A-Za-z0-9_:<>]+)/);
			if (m) {
				symbols.push({ name: m[1], kind: "impl", file: relFile, line: i + 1, signature: trimmed.slice(0, 140) });
			}
		} else if (ext === ".hip" || ext === ".cuh") {
			let m = trimmed.match(/extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z0-9_#]+)/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: "hip_global",
					file: relFile,
					line: i + 1,
					signature: trimmed.slice(0, 160),
				});
				continue;
			}
			m = trimmed.match(/^(?:static\s+)?__device__\s+(?:__forceinline__\s+|inline\s+)?[^\s(]+\s+([A-Za-z0-9_]+)\s*\(/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: "hip_device",
					file: relFile,
					line: i + 1,
					signature: trimmed.slice(0, 160),
				});
				continue;
			}
			m = trimmed.match(/^#define\s+(DEFINE_[A-Za-z0-9_]+|INSTANTIATE_[A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: "hip_macro",
					file: relFile,
					line: i + 1,
					signature: trimmed.slice(0, 160),
				});
			}
		} else if (ext === ".ts" || ext === ".tsx") {
			const m = trimmed.match(/^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({ name: m[1], kind: "ts_decl", file: relFile, line: i + 1, signature: trimmed.slice(0, 140) });
			}
		}
	}
	return symbols;
}

export function searchSymbols(
	repoRoot: string,
	query: string,
	options?: { fileFilter?: string; limit?: number },
): SymbolEntry[] {
	const files = walkSourceFiles(repoRoot, new Set([".rs", ".hip", ".cuh", ".ts", ".tsx"]));
	const q = query.trim().toLowerCase();
	const fFilter = options?.fileFilter?.trim().toLowerCase();
	const limit = options?.limit ?? 40;

	const scored: Array<{ score: number; sym: SymbolEntry }> = [];
	for (const rel of files) {
		if (fFilter && !rel.toLowerCase().includes(fFilter)) continue;
		for (const sym of extractFileSymbols(repoRoot, rel)) {
			const low = sym.name.toLowerCase();
			let score = 0;
			if (low === q) score = 100;
			else if (low.startsWith(q)) score = 75;
			else if (low.includes(q)) score = 50;
			else if (sym.signature.toLowerCase().includes(q)) score = 25;
			if (score > 0) {
				if (sym.kind === "hip_global") score += 10;
				scored.push({ score, sym });
			}
		}
	}
	scored.sort((a, b) => b.score - a.score || a.sym.file.localeCompare(b.sym.file) || a.sym.line - b.sym.line);
	return scored.slice(0, limit).map((x) => x.sym);
}

export function bridgeHipKernels(
	repoRoot: string,
	query: string,
	options?: { includeHsaco?: boolean; limit?: number },
): HipKernelBridgeEntry[] {
	const opsRel = "crates/airig-hip/src/ops.rs";
	const hipRel = "crates/airig-hip/kernels/gfx1201_ops.hip";
	const opsFull = path.join(repoRoot, opsRel);
	const hipFull = path.join(repoRoot, hipRel);
	if (!fs.existsSync(opsFull) || !fs.existsSync(hipFull)) return [];

	const opsLines = fs.readFileSync(opsFull, "utf8").split("\n");
	const hipLines = fs.readFileSync(hipFull, "utf8").split("\n");

	// 1. Parse field -> kernel name from `ctx.function("...")` in ops.rs
	const fieldToKernel = new Map<string, { kernelName: string; line: number }>();
	const kernelToField = new Map<string, { fieldName: string; line: number }>();
	for (let i = 0; i < opsLines.length; i++) {
		const m = opsLines[i].match(/([A-Za-z0-9_]+)\s*:\s*ctx\s*\.\s*function\(\s*"([^"]+)"\s*\)/);
		if (m) {
			fieldToKernel.set(m[1], { kernelName: m[2], line: i + 1 });
			kernelToField.set(m[2], { fieldName: m[1], line: i + 1 });
		} else if (i + 1 < opsLines.length) {
			const joined = `${opsLines[i]} ${opsLines[i + 1]}`;
			const m2 = joined.match(/([A-Za-z0-9_]+)\s*:\s*ctx\s*\.\s*function\(\s*"([^"]+)"\s*\)/);
			if (m2) {
				fieldToKernel.set(m2[1], { kernelName: m2[2], line: i + 1 });
				kernelToField.set(m2[2], { fieldName: m2[1], line: i + 1 });
			}
		}
	}

	// 2. Map `pub fn <wrapper>` in `impl HipKernels` -> `self.<field>.launch` or `let f = &self.<field>`
	const fieldToWrappers = new Map<string, Array<{ method: string; line: number }>>();
	let currentMethod: { method: string; line: number } | null = null;
	for (let i = 0; i < opsLines.length; i++) {
		const line = opsLines[i];
		const fnMatch = line.match(/^\s*pub\s+fn\s+([A-Za-z0-9_]+)/);
		if (fnMatch) {
			currentMethod = { method: fnMatch[1], line: i + 1 };
		}
		if (currentMethod) {
			for (const m of line.matchAll(/self\.([A-Za-z0-9_]+)/g)) {
				const fld = m[1];
				if (fieldToKernel.has(fld)) {
					const list = fieldToWrappers.get(fld) ?? [];
					if (!list.some((w) => w.method === currentMethod!.method)) {
						list.push(currentMethod);
						fieldToWrappers.set(fld, list);
					}
				}
			}
		}
	}

	// 3. Parse HIP definitions (direct `extern "C" __global__` + macro instantiation lines)
	const hipDefs = new Map<string, { file: string; line: number; kind: string; signature: string }>();
	for (let i = 0; i < hipLines.length; i++) {
		const trimmed = hipLines[i].trim();
		const gm = trimmed.match(
			/extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z0-9_]+)\s*\(/,
		);
		if (gm) {
			hipDefs.set(gm[1], { file: hipRel, line: i + 1, kind: "extern_c_global", signature: trimmed.slice(0, 160) });
			continue;
		}
		// Macro instantiations like `INSTANTIATE_MOE_WMMA_DOWN(moe_wmma_dn_mxfp4, ...)` or `DEFINE_GEMM_MT(q8_0, ...)`
		for (const kName of kernelToField.keys()) {
			if (!hipDefs.has(kName) && trimmed.includes(kName)) {
				hipDefs.set(kName, { file: hipRel, line: i + 1, kind: "macro_or_alias", signature: trimmed.slice(0, 160) });
			}
		}
	}

	// 4. Optional HSACO metadata attachment
	const hsacoMap = new Map<string, HsacoKernelMetrics>();
	if (options?.includeHsaco !== false) {
		try {
			const rep = inspectHsaco({ repoRoot });
			for (const km of rep.kernels) {
				hsacoMap.set(km.name, km);
			}
		} catch {
			// HSACO optional when build artifacts don't exist yet
		}
	}

	// 5. Filter matching kernels by query (matches HIP kernel name, ops field, or Rust wrapper method)
	const q = query.trim().toLowerCase();
	const allKernelNames = new Set<string>([...kernelToField.keys(), ...hipDefs.keys(), ...hsacoMap.keys()]);
	const matched: string[] = [];

	for (const kName of allKernelNames) {
		const fld = kernelToField.get(kName)?.fieldName;
		const wrappers = fld ? (fieldToWrappers.get(fld) ?? []) : [];
		const hay = [kName, fld ?? "", ...wrappers.map((w) => w.method)].join(" ").toLowerCase();
		if (!q || hay.includes(q)) {
			matched.push(kName);
		}
	}
	matched.sort();
	const limited = matched.slice(0, options?.limit ?? 20);

	// 6. Locate engine call sites (`crates/airig-models/src/*.rs`) for matched wrapper methods
	const modelDir = path.join(repoRoot, "crates", "airig-models", "src");
	const modelFiles = fs.existsSync(modelDir)
		? fs
				.readdirSync(modelDir)
				.filter((f) => f.endsWith(".rs"))
				.map((f) => ({
					rel: path.join("crates/airig-models/src", f),
					lines: fs.readFileSync(path.join(modelDir, f), "utf8").split("\n"),
				}))
		: [];

	return limited.map((kName) => {
		const fldInfo = kernelToField.get(kName);
		const wrappers = fldInfo ? (fieldToWrappers.get(fldInfo.fieldName) ?? []) : [];
		const callSites: Array<{ file: string; line: number; snippet: string }> = [];
		if (wrappers.length > 0) {
			const methodRe = new RegExp(`\\.(?:${wrappers.map((w) => w.method).join("|")})\\s*\\(`);
			for (const mf of modelFiles) {
				for (let i = 0; i < mf.lines.length; i++) {
					if (methodRe.test(mf.lines[i])) {
						callSites.push({ file: mf.rel, line: i + 1, snippet: mf.lines[i].trim().slice(0, 140) });
						if (callSites.length >= 12) break;
					}
				}
			}
		}
		return {
			hipKernelName: kName,
			opsFieldName: fldInfo?.fieldName,
			opsLoadLine: fldInfo?.line,
			opsWrapperMethods: wrappers,
			hipDefinition: hipDefs.get(kName),
			rustEngineCallSites: callSites,
			hsaco: hsacoMap.get(kName),
		};
	});
}

export function rgSearch(
	repoRoot: string,
	pattern: string,
	options?: { glob?: string; maxMatches?: number },
): string {
	const maxMatches = options?.maxMatches ?? 60;
	const args = ["-n", "--no-heading", "--color=never", "-m", String(maxMatches)];
	if (options?.glob) {
		args.push("-g", options.glob);
	}
	args.push(pattern, ".");
	try {
		const out = execFileSync("rg", args, {
			cwd: repoRoot,
			encoding: "utf8",
			stdio: ["ignore", "pipe", "pipe"],
			timeout: 10_000,
			maxBuffer: 8 * 1024 * 1024,
		});
		const lines = out.trim().split("\n").filter(Boolean);
		return lines.slice(0, maxMatches).join("\n");
	} catch (err: any) {
		if (err && typeof err.status === "number" && err.status === 1) {
			return "(no matches)";
		}
		throw err;
	}
}
