import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { type HsacoKernelMetrics, inspectHsaco } from "./hsaco.ts";

export type SymbolKind =
	| "fn"
	| "struct"
	| "enum"
	| "trait"
	| "impl"
	| "type"
	| "const"
	| "mod"
	| "class"
	| "interface"
	| "hip_global"
	| "hip_device"
	| "hip_macro"
	| "ts_decl";

export interface SymbolEntry {
	name: string;
	kind: SymbolKind;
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

export interface ExploredSymbolBlock {
	symbol: SymbolEntry;
	startLine: number;
	endLine: number;
	snippet: string;
	references: string[];
}

export interface ExploreReport {
	projectRoot: string;
	query: string;
	terms: string[];
	definitions: ExploredSymbolBlock[];
	hipBridges: HipKernelBridgeEntry[];
	fallbackMatches?: string;
}

const SKIP_DIRS = new Set([
	"target",
	"node_modules",
	".git",
	".airig-lab",
	".codegraph",
	"dist",
	"build",
	"__pycache__",
	".venv",
	"venv",
	".next",
	"coverage",
]);

const CODE_EXTS = new Set([
	".rs",
	".hip",
	".hiph",
	".cu",
	".cuh",
	".c",
	".cc",
	".cpp",
	".cxx",
	".h",
	".hpp",
	".ts",
	".tsx",
	".js",
	".jsx",
	".mjs",
	".cjs",
	".py",
	".go",
]);

export function resolveProjectRoot(startDir: string): string {
	let cur = path.resolve(startDir);
	while (true) {
		if (fs.existsSync(path.join(cur, ".git"))) {
			return cur;
		}
		const parent = path.dirname(cur);
		if (parent === cur) return path.resolve(startDir);
		cur = parent;
	}
}

function walkSourceFiles(rootDir: string, exts: Set<string>, out: string[] = [], relBase = rootDir): string[] {
	if (!fs.existsSync(rootDir)) return out;
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(rootDir, { withFileTypes: true });
	} catch {
		return out;
	}
	for (const ent of entries) {
		if (SKIP_DIRS.has(ent.name)) continue;
		const full = path.join(rootDir, ent.name);
		if (ent.isDirectory()) {
			walkSourceFiles(full, exts, out, relBase);
		} else if (ent.isFile()) {
			const ext = path.extname(ent.name).toLowerCase();
			if (exts.has(ext)) {
				out.push(path.relative(relBase, full));
			}
		}
	}
	return out;
}

export function extractFileSymbols(repoRoot: string, relFile: string): SymbolEntry[] {
	const full = path.isAbsolute(relFile) ? relFile : path.join(repoRoot, relFile);
	const normRel = path.isAbsolute(relFile) ? path.relative(repoRoot, relFile) : relFile;
	if (!fs.existsSync(full)) return [];
	let stat: fs.Stats;
	try {
		stat = fs.statSync(full);
	} catch {
		return [];
	}
	if (!stat.isFile() || stat.size > 8 * 1024 * 1024) return [];

	const ext = path.extname(normRel).toLowerCase();
	const lines = fs.readFileSync(full, "utf8").split("\n");
	const symbols: SymbolEntry[] = [];

	for (let i = 0; i < lines.length; i++) {
		const raw = lines[i];
		const trimmed = raw.trim();
		if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("/*") || trimmed.startsWith("*")) continue;

		if (ext === ".rs") {
			let m = trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?fn\s+([A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({ name: m[1], kind: "fn", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
				continue;
			}
			m = trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(struct|enum|trait|type|const|mod)\s+([A-Za-z0-9_]+)/);
			if (m) {
				symbols.push({
					name: m[2],
					kind: m[1] as SymbolKind,
					file: normRel,
					line: i + 1,
					signature: trimmed.slice(0, 140),
				});
				continue;
			}
			m = trimmed.match(/^impl(?:<[^>]+>)?\s+([A-Za-z0-9_:<>]+)/);
			if (m) {
				symbols.push({ name: m[1], kind: "impl", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
			}
		} else if (
			ext === ".hip" ||
			ext === ".hiph" ||
			ext === ".cu" ||
			ext === ".cuh" ||
			ext === ".c" ||
			ext === ".cc" ||
			ext === ".cpp" ||
			ext === ".cxx" ||
			ext === ".h" ||
			ext === ".hpp"
		) {
			if (trimmed.startsWith("#") && !trimmed.startsWith("#define")) continue;
			let m = trimmed.match(/(?:extern\s+"C"\s+)?__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z0-9_#]+)/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: "hip_global",
					file: normRel,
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
					file: normRel,
					line: i + 1,
					signature: trimmed.slice(0, 160),
				});
				continue;
			}
			m = trimmed.match(/^#define\s+([A-Za-z_][A-Za-z0-9_]{2,})\b/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: "hip_macro",
					file: normRel,
					line: i + 1,
					signature: trimmed.slice(0, 160),
				});
				continue;
			}
			m = trimmed.match(/^(?:template\s*<[^>]+>\s*)?(struct|class|enum(?:\s+class)?)\s+([A-Za-z_][A-Za-z0-9_]*)\b/);
			if (m && !trimmed.endsWith(";")) {
				const kind: SymbolKind = m[1].startsWith("enum") ? "enum" : m[1] === "class" ? "class" : "struct";
				symbols.push({ name: m[2], kind, file: normRel, line: i + 1, signature: trimmed.slice(0, 160) });
				continue;
			}
			// Top-level C/C++ function declarations/definitions (unindented)
			if (!raw.startsWith(" ") && !raw.startsWith("\t")) {
				m = trimmed.match(
					/^(?:static\s+|inline\s+|extern\s+|constexpr\s+|virtual\s+)*[A-Za-z_][A-Za-z0-9_:<>*&\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/,
				);
				if (m && !["if", "for", "while", "switch", "return", "sizeof"].includes(m[1])) {
					symbols.push({ name: m[1], kind: "fn", file: normRel, line: i + 1, signature: trimmed.slice(0, 160) });
				}
			}
		} else if (
			ext === ".ts" ||
			ext === ".tsx" ||
			ext === ".js" ||
			ext === ".jsx" ||
			ext === ".mjs" ||
			ext === ".cjs"
		) {
			let m = trimmed.match(/^(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type|enum)\s+([A-Za-z0-9_$]+)/);
			if (m) {
				symbols.push({ name: m[2], kind: "ts_decl", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
				continue;
			}
			m = trimmed.match(/^(?:export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z0-9_$]+)\s*=>/);
			if (m) {
				symbols.push({ name: m[1], kind: "fn", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
			}
		} else if (ext === ".py") {
			if (trimmed.startsWith("#")) continue;
			const m = trimmed.match(/^(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b/);
			if (m) {
				symbols.push({
					name: m[2],
					kind: m[1] === "class" ? "class" : "fn",
					file: normRel,
					line: i + 1,
					signature: trimmed.slice(0, 140),
				});
			}
		} else if (ext === ".go") {
			let m = trimmed.match(/^func\s+(?:\([^)]+\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(/);
			if (m) {
				symbols.push({ name: m[1], kind: "fn", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
				continue;
			}
			m = trimmed.match(/^type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b/);
			if (m) {
				symbols.push({
					name: m[1],
					kind: m[2] === "interface" ? "interface" : "struct",
					file: normRel,
					line: i + 1,
					signature: trimmed.slice(0, 140),
				});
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
	const files = walkSourceFiles(repoRoot, CODE_EXTS);
	const q = query.trim().toLowerCase();
	const terms = q
		.split(/[\s,;|]+/)
		.map((t) => t.trim())
		.filter((t) => t.length >= 2);
	const fFilter = options?.fileFilter?.trim().toLowerCase();
	const limit = options?.limit ?? 40;

	const scored: Array<{ score: number; sym: SymbolEntry }> = [];
	for (const rel of files) {
		if (fFilter && !rel.toLowerCase().includes(fFilter)) continue;
		for (const sym of extractFileSymbols(repoRoot, rel)) {
			const low = sym.name.toLowerCase();
			const sigLow = sym.signature.toLowerCase();
			let score = 0;
			if (!q) {
				score = 10;
			} else if (low === q) {
				score = 120;
			} else if (low.startsWith(q)) {
				score = 85;
			} else if (low.includes(q)) {
				score = 60;
			} else if (sigLow.includes(q)) {
				score = 30;
			}
			for (const term of terms) {
				if (low === term) score = Math.max(score, 110);
				else if (low.startsWith(term)) score = Math.max(score, 80);
				else if (low.includes(term)) score += 35;
				else if (sigLow.includes(term)) score += 12;
			}
			if (score > 0) {
				if (sym.kind === "hip_global") score += 10;
				scored.push({ score, sym });
			}
		}
	}
	scored.sort((a, b) => b.score - a.score || a.sym.file.localeCompare(b.sym.file) || a.sym.line - b.sym.line);
	return scored.slice(0, limit).map((x) => x.sym);
}

function readNumberedSnippet(repoRoot: string, relFile: string, startLine: number, maxLines: number): {
	startLine: number;
	endLine: number;
	snippet: string;
} {
	const full = path.join(repoRoot, relFile);
	if (!fs.existsSync(full)) return { startLine, endLine: startLine, snippet: "" };
	const lines = fs.readFileSync(full, "utf8").split("\n");
	const s = Math.max(1, startLine);
	const e = Math.min(lines.length, s + Math.max(8, maxLines) - 1);
	const snippet = lines
		.slice(s - 1, e)
		.map((ln, idx) => `${String(s + idx).padStart(5, " ")} | ${ln}`)
		.join("\n");
	return { startLine: s, endLine: e, snippet };
}

function findSymbolReferences(repoRoot: string, sym: SymbolEntry, maxRefs = 10): string[] {
	if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(sym.name) || sym.name.length < 3) return [];
	const raw = rgSearch(repoRoot, `\\b${sym.name}\\b`, { maxMatches: maxRefs + 6 });
	if (raw === "(no matches)") return [];
	const defPrefix = `${sym.file}:${sym.line}:`;
	const defPrefixDot = `./${sym.file}:${sym.line}:`;
	const out: string[] = [];
	for (const line of raw.split("\n")) {
		const clean = line.startsWith("./") ? line.slice(2) : line;
		if (clean.startsWith(defPrefix) || line.startsWith(defPrefixDot)) continue;
		out.push(clean);
		if (out.length >= maxRefs) break;
	}
	return out;
}

const STOP_WORDS = new Set([
	"the",
	"and",
	"for",
	"with",
	"from",
	"into",
	"where",
	"what",
	"when",
	"how",
	"does",
	"that",
	"this",
	"call",
	"calls",
	"path",
	"paths",
	"between",
	"function",
	"struct",
	"class",
	"file",
	"code",
]);

/**
 * Zero-daemon multi-symbol code exploration (replaces `codegraph_explore` / `codegraph explore`):
 * locates top matching symbol definitions across the repository, extracts line-numbered source bodies,
 * finds cross-file call sites/references via `rg`, and attaches 4-hop Rust <-> HIP <-> HSACO kernel bridges
 * automatically when inside an AI-Rig HIP workspace.
 */
export function exploreSymbols(
	startDir: string,
	query: string,
	options?: { fileFilter?: string; maxSymbols?: number; contextLines?: number },
): ExploreReport {
	const projectRoot = resolveProjectRoot(startDir);
	const maxSymbols = Math.min(10, Math.max(1, options?.maxSymbols ?? 5));
	const contextLines = Math.min(80, Math.max(12, options?.contextLines ?? 28));
	const terms = query
		.split(/[^A-Za-z0-9_]+/)
		.map((t) => t.trim())
		.filter((t) => t.length >= 3 && !STOP_WORDS.has(t.toLowerCase()));

	const effectiveQuery = terms.length > 0 ? terms.join(" ") : query.trim();
	const matched = searchSymbols(projectRoot, effectiveQuery, {
		fileFilter: options?.fileFilter,
		limit: maxSymbols * 3,
	});

	// Deduplicate by file:line while diversifying across distinct symbol names
	const picked: SymbolEntry[] = [];
	const seenLoc = new Set<string>();
	const seenNames = new Map<string, number>();
	for (const sym of matched) {
		const loc = `${sym.file}:${sym.line}`;
		if (seenLoc.has(loc)) continue;
		const cnt = seenNames.get(sym.name) ?? 0;
		if (cnt >= 2 && picked.length < maxSymbols) continue;
		seenLoc.add(loc);
		seenNames.set(sym.name, cnt + 1);
		picked.push(sym);
		if (picked.length >= maxSymbols) break;
	}

	const definitions: ExploredSymbolBlock[] = picked.map((symbol) => {
		const block = readNumberedSnippet(projectRoot, symbol.file, symbol.line, contextLines);
		const references = findSymbolReferences(projectRoot, symbol, 8);
		return {
			symbol,
			startLine: block.startLine,
			endLine: block.endLine,
			snippet: block.snippet,
			references,
		};
	});

	let hipBridges: HipKernelBridgeEntry[] = [];
	if (fs.existsSync(path.join(projectRoot, "crates", "airig-hip", "src", "ops.rs"))) {
		for (const term of terms.slice(0, 3)) {
			const b = bridgeHipKernels(projectRoot, term, { limit: 3 });
			for (const entry of b) {
				if (!hipBridges.some((x) => x.hipKernelName === entry.hipKernelName)) {
					hipBridges.push(entry);
				}
			}
			if (hipBridges.length >= 4) break;
		}
	}

	let fallbackMatches: string | undefined;
	if (definitions.length === 0 && terms.length > 0) {
		fallbackMatches = rgSearch(projectRoot, terms[0], {
			glob: options?.fileFilter,
			maxMatches: 25,
		});
	}

	return {
		projectRoot,
		query,
		terms,
		definitions,
		hipBridges: hipBridges.slice(0, 4),
		fallbackMatches,
	};
}

export function formatExploreReport(rep: ExploreReport): string {
	const lines: string[] = [`# Code Intel Explore — ${rep.projectRoot}`, `Query: ${rep.query}`];
	if (rep.definitions.length === 0) {
		lines.push("", "No matching symbol definitions found.");
		if (rep.fallbackMatches) {
			lines.push("", "## Text Matches (`rg`)", rep.fallbackMatches);
		}
		return lines.join("\n");
	}

	for (const def of rep.definitions) {
		lines.push(
			"",
			`## [${def.symbol.kind}] \`${def.symbol.name}\` — ${def.symbol.file}:${def.startLine}-${def.endLine}`,
			def.snippet,
		);
		if (def.references.length > 0) {
			lines.push("Callers / References:");
			for (const ref of def.references) {
				lines.push(`  - ${ref}`);
			}
		}
	}

	if (rep.hipBridges.length > 0) {
		lines.push("", "## Rust <-> HIP <-> HSACO Bridges");
		lines.push(JSON.stringify(rep.hipBridges, null, 2));
	}
	return lines.join("\n");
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

	// 5. Filter matching kernels by query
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
