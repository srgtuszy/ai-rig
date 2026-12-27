import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import {
	analyzeFileWithTreeSitter,
	type AstSymbol,
	type AstSymbolKind,
	buildProjectAstGraph,
	formatCallGraphReport,
	inspectFileAstTree,
	queryProjectCallGraph,
	type ResolvedCallEdge,
	SUPPORTED_SOURCE_EXTENSIONS,
} from "./ast_engine.ts";
import { type HsacoKernelMetrics, inspectHsaco } from "./hsaco.ts";

export {
	analyzeFileWithTreeSitter,
	type AstSymbol,
	type AstSymbolKind,
	buildProjectAstGraph,
	formatCallGraphReport,
	inspectFileAstTree,
	queryProjectCallGraph,
	SUPPORTED_SOURCE_EXTENSIONS,
};

export type SymbolKind = AstSymbolKind;

export interface SymbolEntry {
	name: string;
	qualifiedName?: string;
	scope?: string;
	kind: SymbolKind;
	language?: string;
	file: string;
	line: number;
	endLine?: number;
	signature: string;
	calleeCount?: number;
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
	astEndLine?: number;
	snippet: string;
	astCallers: ResolvedCallEdge[];
	astCallees: ResolvedCallEdge[];
	externalCallees: string[];
	references: string[];
}

export interface ExploreReport {
	projectRoot: string;
	engine: "tree-sitter-ast" | "fallback";
	languagesIndexed?: Record<string, number>;
	query: string;
	terms: string[];
	definitions: ExploredSymbolBlock[];
	hipBridges: HipKernelBridgeEntry[];
	fallbackMatches?: string;
}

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

function readNumberedSnippet(
	repoRoot: string,
	relFile: string,
	startLine: number,
	endLineInclusive: number,
): { startLine: number; endLine: number; snippet: string } {
	const full = path.join(repoRoot, relFile);
	if (!fs.existsSync(full)) return { startLine, endLine: startLine, snippet: "" };
	const lines = fs.readFileSync(full, "utf8").split("\n");
	const s = Math.max(1, startLine);
	const e = Math.min(lines.length, Math.max(s, endLineInclusive));
	const snippet = lines
		.slice(s - 1, e)
		.map((ln, idx) => `${String(s + idx).padStart(5, " ")} | ${ln}`)
		.join("\n");
	return { startLine: s, endLine: e, snippet };
}

function findSymbolReferences(repoRoot: string, sym: { name: string; file: string; line: number }, maxRefs = 8): string[] {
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

function astSymbolToEntry(s: AstSymbol): SymbolEntry {
	return {
		name: s.name,
		qualifiedName: s.qualifiedName,
		scope: s.scope,
		kind: s.kind,
		language: s.language,
		file: s.file,
		line: s.line,
		endLine: s.endLine,
		signature: s.signature,
		calleeCount: s.calls.length,
	};
}

/**
 * AST-powered file outline across 33+ Tree-sitter languages.
 */
export async function outlineFileAst(repoRoot: string, relFile: string): Promise<{
	language: string;
	hasSyntaxError: boolean;
	symbols: Array<SymbolEntry & { callees: string[] }>;
}> {
	const parsed = await analyzeFileWithTreeSitter(repoRoot, relFile);
	if (!parsed) {
		const fallback = extractFileSymbols(repoRoot, relFile);
		return {
			language: path.extname(relFile).replace(/^\./, "") || "unknown",
			hasSyntaxError: false,
			symbols: fallback.map((s) => ({ ...s, callees: [] })),
		};
	}
	return {
		language: parsed.language,
		hasSyntaxError: parsed.hasSyntaxError,
		symbols: parsed.symbols.map((s) => ({
			...astSymbolToEntry(s),
			callees: Array.from(new Set(s.calls.map((c) => (c.qualifier ? `${c.qualifier}.${c.callee}` : c.callee)))).slice(0, 25),
		})),
	};
}

/**
 * AST-powered multi-language symbol search across the project.
 */
export async function searchSymbolsAst(
	startDir: string,
	query: string,
	options?: { fileFilter?: string; limit?: number },
): Promise<{ projectRoot: string; languages: Record<string, number>; symbols: SymbolEntry[] }> {
	const projectRoot = resolveProjectRoot(startDir);
	const graph = await buildProjectAstGraph(projectRoot, { fileFilter: options?.fileFilter });
	const q = query.trim().toLowerCase();
	const terms = q
		.split(/[\s,;|]+/)
		.map((t) => t.trim())
		.filter((t) => t.length >= 2);
	const limit = options?.limit ?? 40;

	const scored: Array<{ score: number; sym: AstSymbol }> = [];
	for (const sym of graph.symbols) {
		const nLow = sym.name.toLowerCase();
		const qLow = sym.qualifiedName.toLowerCase();
		const sigLow = sym.signature.toLowerCase();
		let score = 0;
		if (!q) {
			score = 10;
		} else if (nLow === q || qLow === q) {
			score = 140;
		} else if (qLow.endsWith(`::${q}`) || qLow.endsWith(`.${q}`)) {
			score = 125;
		} else if (nLow.startsWith(q)) {
			score = 90;
		} else if (nLow.includes(q) || qLow.includes(q)) {
			score = 65;
		} else if (sigLow.includes(q)) {
			score = 30;
		}
		for (const term of terms) {
			if (nLow === term) score = Math.max(score, 120);
			else if (nLow.startsWith(term)) score = Math.max(score, 85);
			else if (nLow.includes(term) || qLow.includes(term)) score += 35;
			else if (sigLow.includes(term)) score += 12;
		}
		if (score > 0) {
			if (sym.kind === "hip_global") score += 12;
			else if (sym.kind === "fn" || sym.kind === "method") score += 6;
			scored.push({ score, sym });
		}
	}

	scored.sort((a, b) => b.score - a.score || a.sym.file.localeCompare(b.sym.file) || a.sym.line - b.sym.line);
	return {
		projectRoot,
		languages: graph.languages,
		symbols: scored.slice(0, limit).map((x) => astSymbolToEntry(x.sym)),
	};
}

/**
 * Real Tree-sitter AST + Static Call-Graph multi-symbol explorer (`code-intel explore`).
 * Returns AST-bounded source bodies, AST upstream callers, AST downstream callees,
 * cross-file references, and AI-Rig 4-hop Rust <-> HIP <-> HSACO kernel bridges.
 */
export async function exploreSymbolsAst(
	startDir: string,
	query: string,
	options?: { fileFilter?: string; maxSymbols?: number; maxLinesPerSymbol?: number },
): Promise<ExploreReport> {
	const projectRoot = resolveProjectRoot(startDir);
	const maxSymbols = Math.min(10, Math.max(1, options?.maxSymbols ?? 5));
	const maxLinesPerSymbol = Math.min(90, Math.max(14, options?.maxLinesPerSymbol ?? 42));
	const terms = query
		.split(/[^A-Za-z0-9_]+/)
		.map((t) => t.trim())
		.filter((t) => t.length >= 2 && !STOP_WORDS.has(t.toLowerCase()));

	const graph = await buildProjectAstGraph(projectRoot, { fileFilter: options?.fileFilter });
	const q = (terms.length > 0 ? terms.join(" ") : query.trim()).toLowerCase();

	const scored: Array<{ score: number; sym: AstSymbol }> = [];
	for (const sym of graph.symbols) {
		const nLow = sym.name.toLowerCase();
		const qLow = sym.qualifiedName.toLowerCase();
		let score = 0;
		if (nLow === q || qLow === q) score = 150;
		for (const term of terms) {
			const tLow = term.toLowerCase();
			if (nLow === tLow || qLow === tLow) score += 120;
			else if (qLow.endsWith(`::${tLow}`) || qLow.endsWith(`.${tLow}`)) score += 105;
			else if (nLow.startsWith(tLow)) score += 70;
			else if (nLow.includes(tLow) || qLow.includes(tLow)) score += 40;
		}
		if (score > 0) {
			if (sym.kind === "hip_global") score += 12;
			else if (sym.kind === "fn" || sym.kind === "method") score += 8;
			scored.push({ score, sym });
		}
	}
	scored.sort((a, b) => b.score - a.score || a.sym.file.localeCompare(b.sym.file) || a.sym.line - b.sym.line);

	const picked: AstSymbol[] = [];
	const seenLoc = new Set<string>();
	const seenNames = new Map<string, number>();
	for (const { sym } of scored) {
		const loc = `${sym.file}:${sym.line}`;
		if (seenLoc.has(loc)) continue;
		const cnt = seenNames.get(sym.name) ?? 0;
		if (cnt >= 2 && picked.length < maxSymbols) continue;
		seenLoc.add(loc);
		seenNames.set(sym.name, cnt + 1);
		picked.push(sym);
		if (picked.length >= maxSymbols) break;
	}

	const definitions: ExploredSymbolBlock[] = picked.map((sym) => {
		const targetEnd = Math.min(sym.endLine, sym.line + maxLinesPerSymbol - 1);
		const block = readNumberedSnippet(projectRoot, sym.file, sym.line, targetEnd);
		const astCallers = (graph.incoming.get(sym.id) ?? []).slice(0, 10);
		const astCallees = (graph.outgoing.get(sym.id) ?? []).slice(0, 12);
		const extRaw = graph.externalCalls.get(sym.id) ?? [];
		const externalCallees = Array.from(
			new Set(extRaw.map((c) => (c.qualifier ? `${c.qualifier}.${c.callee}` : c.callee))),
		).slice(0, 12);

		// Avoid duplicating lines already shown in AST callers
		const callerLineKeys = new Set(astCallers.map((e) => `${e.callerFile}:${e.callLine}:`));
		const references = findSymbolReferences(projectRoot, sym, 10).filter(
			(r) => !Array.from(callerLineKeys).some((k) => r.startsWith(k)),
		);

		return {
			symbol: astSymbolToEntry(sym),
			startLine: block.startLine,
			endLine: block.endLine,
			astEndLine: sym.endLine,
			snippet: block.snippet,
			astCallers,
			astCallees,
			externalCallees,
			references: references.slice(0, 6),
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
		engine: "tree-sitter-ast",
		languagesIndexed: graph.languages,
		query,
		terms,
		definitions,
		hipBridges: hipBridges.slice(0, 4),
		fallbackMatches,
	};
}

export function formatExploreReport(rep: ExploreReport): string {
	const langSummary = rep.languagesIndexed
		? Object.entries(rep.languagesIndexed)
				.map(([k, v]) => `${k}:${v}`)
				.join(", ")
		: "";
	const lines: string[] = [
		`# Code Intel AST Explore — ${rep.projectRoot}${langSummary ? ` [${langSummary}]` : ""}`,
		`Query: ${rep.query}`,
	];

	if (rep.definitions.length === 0) {
		lines.push("", "No matching AST symbol definitions found.");
		if (rep.fallbackMatches) {
			lines.push("", "## Text Matches (`rg`)", rep.fallbackMatches);
		}
		return lines.join("\n");
	}

	for (const def of rep.definitions) {
		const qName = def.symbol.qualifiedName || def.symbol.name;
		const langTag = def.symbol.language ? `, ${def.symbol.language}` : "";
		const truncNote =
			def.astEndLine && def.astEndLine > def.endLine ? ` (AST body ends at L${def.astEndLine})` : "";
		lines.push(
			"",
			`## [${def.symbol.kind}${langTag}] \`${qName}\` — ${def.symbol.file}:${def.startLine}-${def.endLine}${truncNote}`,
			def.snippet,
		);
		if (def.astCallers.length > 0) {
			lines.push("AST Callers (enclosing functions):");
			for (const c of def.astCallers) {
				lines.push(`  <- \`${c.callerName}\` (${c.callerFile}:${c.callerLine}) [calls at L${c.callLine}]`);
			}
		}
		if (def.astCallees.length > 0) {
			lines.push("AST Callees (in-repo definitions):");
			for (const c of def.astCallees) {
				lines.push(`  -> \`${c.calleeName}\` (${c.calleeFile}:${c.calleeLine}) [called at L${c.callLine}]`);
			}
		}
		if (def.externalCallees.length > 0) {
			lines.push(`External Callees: ${def.externalCallees.join(", ")}`);
		}
		if (def.references.length > 0) {
			lines.push("Other References:");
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

// Synchronous lightweight fallback scanner preserved for backward compatibility
export function extractFileSymbols(repoRoot: string, relFile: string): SymbolEntry[] {
	const full = path.isAbsolute(relFile) ? relFile : path.join(repoRoot, relFile);
	const normRel = path.isAbsolute(relFile) ? path.relative(repoRoot, relFile) : relFile;
	if (!fs.existsSync(full) || !fs.statSync(full).isFile()) return [];
	const ext = path.extname(normRel).toLowerCase();
	const lines = fs.readFileSync(full, "utf8").split("\n");
	const symbols: SymbolEntry[] = [];

	for (let i = 0; i < lines.length; i++) {
		const trimmed = lines[i].trim();
		if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("/*") || trimmed.startsWith("*")) continue;
		if (ext === ".rs") {
			const m =
				trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?(fn)\s+([A-Za-z0-9_]+)/) ??
				trimmed.match(/^(?:pub(?:\([^)]+\))?\s+)?(struct|enum|trait|type|const|mod)\s+([A-Za-z0-9_]+)/);
			if (m) symbols.push({ name: m[2], kind: m[1] as SymbolKind, file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
		} else if (ext === ".ts" || ext === ".tsx" || ext === ".js" || ext === ".mjs") {
			const m = trimmed.match(/^(?:export\s+)?(?:async\s+)?(function|class|interface|type|enum)\s+([A-Za-z0-9_$]+)/);
			if (m) symbols.push({ name: m[2], kind: "ts_decl", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
		} else if (ext === ".py") {
			const m = trimmed.match(/^(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)/);
			if (m) symbols.push({ name: m[2], kind: m[1] === "class" ? "class" : "fn", file: normRel, line: i + 1, signature: trimmed.slice(0, 140) });
		}
	}
	return symbols;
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
