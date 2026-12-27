import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import * as TreeSitterModule from "web-tree-sitter";

const ParserClass: any = (TreeSitterModule as any).Parser ?? (TreeSitterModule as any).default ?? TreeSitterModule;

const INTEL_DIR = path.dirname(fileURLToPath(import.meta.url));
const AUTOPILOT_ROOT = path.resolve(INTEL_DIR, "..", "..");
const WASM_OUT_DIR = path.join(AUTOPILOT_ROOT, "node_modules", "tree-sitter-wasms", "out");

export type AstSymbolKind =
	| "fn"
	| "method"
	| "struct"
	| "class"
	| "enum"
	| "trait"
	| "interface"
	| "impl"
	| "type"
	| "const"
	| "mod"
	| "hip_global"
	| "hip_device"
	| "hip_macro"
	| "ts_decl";

export interface AstCallSite {
	callee: string;
	qualifier?: string;
	line: number;
	isMacro?: boolean;
}

export interface AstSymbol {
	id: string;
	name: string;
	qualifiedName: string;
	scope?: string;
	kind: AstSymbolKind;
	language: string;
	file: string;
	line: number;
	endLine: number;
	signature: string;
	calls: AstCallSite[];
}

export interface CachedFileAst {
	mtimeMs: number;
	size: number;
	language: string;
	hasSyntaxError: boolean;
	symbols: AstSymbol[];
	moduleCalls: AstCallSite[];
}

export interface ResolvedCallEdge {
	callerId: string;
	callerName: string;
	callerFile: string;
	callerLine: number;
	calleeId: string;
	calleeName: string;
	calleeFile: string;
	calleeLine: number;
	callLine: number;
	qualifier?: string;
}

export interface ProjectAstGraph {
	projectRoot: string;
	fileCount: number;
	symbolCount: number;
	languages: Record<string, number>;
	symbols: AstSymbol[];
	symbolById: Map<string, AstSymbol>;
	symbolsByName: Map<string, AstSymbol[]>;
	outgoing: Map<string, ResolvedCallEdge[]>;
	incoming: Map<string, ResolvedCallEdge[]>;
	externalCalls: Map<string, AstCallSite[]>;
}

export interface CallGraphTreeNode {
	symbol: AstSymbol;
	callLine?: number;
	cycle?: boolean;
	children: CallGraphTreeNode[];
}

export interface CallGraphReport {
	projectRoot: string;
	focalSymbols: AstSymbol[];
	direction: "both" | "callers" | "callees";
	depth: number;
	callersTrees: CallGraphTreeNode[];
	calleesTrees: CallGraphTreeNode[];
	externalCallees: Record<string, string[]>;
	shortestPath?: Array<{
		symbol: AstSymbol;
		callLineToNext?: number;
	}>;
	toSymbolQuery?: string;
}

const EXT_TO_GRAMMAR: Record<string, { wasm: string; displayLang: string }> = {
	".rs": { wasm: "rust", displayLang: "rust" },
	".c": { wasm: "c", displayLang: "c" },
	".h": { wasm: "cpp", displayLang: "cpp" },
	".hh": { wasm: "cpp", displayLang: "cpp" },
	".hpp": { wasm: "cpp", displayLang: "cpp" },
	".hxx": { wasm: "cpp", displayLang: "cpp" },
	".cc": { wasm: "cpp", displayLang: "cpp" },
	".cpp": { wasm: "cpp", displayLang: "cpp" },
	".cxx": { wasm: "cpp", displayLang: "cpp" },
	".ino": { wasm: "cpp", displayLang: "cpp" },
	".hip": { wasm: "cpp", displayLang: "hip" },
	".hiph": { wasm: "cpp", displayLang: "hip" },
	".cu": { wasm: "cpp", displayLang: "cuda" },
	".cuh": { wasm: "cpp", displayLang: "cuda" },
	".ts": { wasm: "typescript", displayLang: "typescript" },
	".mts": { wasm: "typescript", displayLang: "typescript" },
	".cts": { wasm: "typescript", displayLang: "typescript" },
	".tsx": { wasm: "tsx", displayLang: "tsx" },
	".js": { wasm: "javascript", displayLang: "javascript" },
	".mjs": { wasm: "javascript", displayLang: "javascript" },
	".cjs": { wasm: "javascript", displayLang: "javascript" },
	".jsx": { wasm: "tsx", displayLang: "jsx" },
	".py": { wasm: "python", displayLang: "python" },
	".pyi": { wasm: "python", displayLang: "python" },
	".pyw": { wasm: "python", displayLang: "python" },
	".go": { wasm: "go", displayLang: "go" },
	".java": { wasm: "java", displayLang: "java" },
	".cs": { wasm: "c_sharp", displayLang: "c_sharp" },
	".kt": { wasm: "kotlin", displayLang: "kotlin" },
	".kts": { wasm: "kotlin", displayLang: "kotlin" },
	".swift": { wasm: "swift", displayLang: "swift" },
	".rb": { wasm: "ruby", displayLang: "ruby" },
	".rake": { wasm: "ruby", displayLang: "ruby" },
	".gemspec": { wasm: "ruby", displayLang: "ruby" },
	".zig": { wasm: "zig", displayLang: "zig" },
	".lua": { wasm: "lua", displayLang: "lua" },
	".sh": { wasm: "bash", displayLang: "bash" },
	".bash": { wasm: "bash", displayLang: "bash" },
	".zsh": { wasm: "bash", displayLang: "bash" },
	".php": { wasm: "php", displayLang: "php" },
	".ex": { wasm: "elixir", displayLang: "elixir" },
	".exs": { wasm: "elixir", displayLang: "elixir" },
	".scala": { wasm: "scala", displayLang: "scala" },
	".sc": { wasm: "scala", displayLang: "scala" },
	".sol": { wasm: "solidity", displayLang: "solidity" },
	".dart": { wasm: "dart", displayLang: "dart" },
	".m": { wasm: "objc", displayLang: "objc" },
	".mm": { wasm: "objc", displayLang: "objc" },
	".ml": { wasm: "ocaml", displayLang: "ocaml" },
	".mli": { wasm: "ocaml", displayLang: "ocaml" },
	".r": { wasm: "r", displayLang: "r" },
	".R": { wasm: "r", displayLang: "r" },
	".res": { wasm: "rescript", displayLang: "rescript" },
	".resi": { wasm: "rescript", displayLang: "rescript" },
	".el": { wasm: "elisp", displayLang: "elisp" },
	".rdl": { wasm: "systemrdl", displayLang: "systemrdl" },
	".tla": { wasm: "tlaplus", displayLang: "tlaplus" },
	".vue": { wasm: "vue", displayLang: "vue" },
	".toml": { wasm: "toml", displayLang: "toml" },
	".json": { wasm: "json", displayLang: "json" },
	".html": { wasm: "html", displayLang: "html" },
	".htm": { wasm: "html", displayLang: "html" },
	".css": { wasm: "css", displayLang: "css" },
};

export const SUPPORTED_SOURCE_EXTENSIONS = new Set(Object.keys(EXT_TO_GRAMMAR));

// Structural data/markup formats are supported for `ast` inspection, while code languages index into the call graph.
const NON_CALLGRAPH_GRAMMARS = new Set(["json", "toml", "html", "css"]);

let initPromise: Promise<void> | null = null;
let sharedParser: any = null;
const languageCache = new Map<string, any | null>();

async function ensureTreeSitterInitialized(): Promise<any> {
	if (!initPromise) {
		initPromise = (async () => {
			await ParserClass.init();
			sharedParser = new ParserClass();
		})();
	}
	await initPromise;
	return sharedParser;
}

async function loadGrammar(wasmName: string): Promise<any | null> {
	if (languageCache.has(wasmName)) {
		return languageCache.get(wasmName) ?? null;
	}
	await ensureTreeSitterInitialized();
	const LangLoader: any = (TreeSitterModule as any).Language ?? ParserClass.Language;
	const wasmPath = path.join(WASM_OUT_DIR, `tree-sitter-${wasmName}.wasm`);
	if (!fs.existsSync(wasmPath) || !LangLoader?.load) {
		languageCache.set(wasmName, null);
		return null;
	}
	try {
		const lang = await LangLoader.load(wasmPath);
		languageCache.set(wasmName, lang);
		return lang;
	} catch {
		languageCache.set(wasmName, null);
		return null;
	}
}

/**
 * Line-and-column-preserving normalizer for HIP/CUDA extensions so `tree-sitter-cpp`
 * builds clean ASTs for `__global__` / `__device__` / `__launch_bounds__` kernels
 * and parses `kernel<<<grid, block, shmem, stream>>>(args)` launches as `call_expression`!
 */
export function normalizeHipCudaForCppParser(source: string): string {
	const blankPreservingNewlines = (s: string) => s.replace(/[^\n]/g, " ");
	let out = source.replace(
		/\b(?:__global__|__device__|__host__|__forceinline__|__noinline__|__shared__|__constant__|__managed__|__restrict__|__restrict)\b/g,
		(m) => " ".repeat(m.length),
	);
	out = out.replace(/__launch_bounds__\s*\([^)]*\)/g, blankPreservingNewlines);
	// Convert `ident<<<...>>>(` into `ident       (` preserving exact byte & line offsets
	out = out.replace(/([A-Za-z0-9_>])\s*(<<<[\s\S]*?>>>)(\s*\()/g, (full, pre, chev, openParen) => {
		const gapLen = full.length - pre.length - openParen.length;
		const mid = full.slice(pre.length, full.length - openParen.length);
		return pre + blankPreservingNewlines(mid).slice(0, gapLen) + openParen;
	});
	return out;
}

const IDENTIFIER_NODE_TYPES = new Set([
	"identifier",
	"type_identifier",
	"field_identifier",
	"property_identifier",
	"simple_identifier",
	"constant",
	"word",
	"name",
	"destructor_name",
	"operator_name",
]);

const CONTAINER_NODE_KIND: Record<string, AstSymbolKind> = {
	struct_item: "struct",
	struct_specifier: "struct",
	struct_declaration: "struct",
	enum_item: "enum",
	enum_specifier: "enum",
	enum_declaration: "enum",
	trait_item: "trait",
	trait_declaration: "trait",
	trait_definition: "trait",
	interface_declaration: "interface",
	impl_item: "impl",
	class_declaration: "class",
	class_definition: "class",
	class_specifier: "class",
	class: "class",
	contract_declaration: "class",
	object_definition: "class",
	object_declaration: "class",
	mod_item: "mod",
	module: "mod",
	module_definition: "mod",
	namespace_definition: "mod",
	type_item: "type",
	type_alias_declaration: "type",
	type_spec: "type",
	type_definition: "type",
	const_item: "const",
	static_item: "const",
	preproc_def: "hip_macro",
	preproc_function_def: "hip_macro",
};

const CALLABLE_NODE_TYPES = new Set([
	"function_item",
	"function_definition",
	"function_declaration",
	"generator_function_declaration",
	"function_definition_statement",
	"local_function_declaration",
	"method_definition",
	"method_declaration",
	"constructor_declaration",
	"method",
	"singleton_method",
]);

const CALL_EXPR_NODE_TYPES = new Set([
	"call_expression",
	"call",
	"method_invocation",
	"invocation_expression",
	"function_call_expression",
	"member_call_expression",
	"scoped_call_expression",
	"macro_invocation",
	"command",
]);

const NOISY_CALLEE_NAMES = new Set([
	"if",
	"for",
	"while",
	"switch",
	"return",
	"sizeof",
	"typeof",
	"catch",
	"Some",
	"None",
	"Ok",
	"Err",
	"Box",
	"Vec",
	"Arc",
	"Mutex",
	"String",
	"Number",
	"Boolean",
	"Object",
	"Array",
	"Map",
	"Set",
	"Promise",
	"Error",
	"len",
	"range",
	"isinstance",
	"str",
	"int",
	"float",
	"list",
	"dict",
	"set",
	"tuple",
	"print",
	"println",
	"eprintln",
	"format",
	"write",
	"writeln",
	"vec",
	"assert",
	"assert_eq",
	"debug_assert",
	"echo",
]);

function extractRightmostIdentifier(node: any): { name: string; qualifier?: string } | null {
	if (!node) return null;
	if (IDENTIFIER_NODE_TYPES.has(node.type)) {
		const txt = String(node.text ?? "").trim();
		return txt ? { name: txt } : null;
	}
	if (node.type === "variable_name") {
		const inner = node.namedChildren?.find((c: any) => IDENTIFIER_NODE_TYPES.has(c.type));
		const txt = String((inner ?? node).text ?? "").replace(/^\$/, "").trim();
		return txt ? { name: txt } : null;
	}

	// Member / scoped / qualified / attribute / navigation expressions across languages
	const memberFieldNames = ["field", "property", "attribute", "name", "member", "method", "right", "suffix"];
	const objectFieldNames = ["object", "argument", "operand", "expression", "scope", "path", "value", "target", "left", "table", "receiver"];

	let rightNode: any = null;
	for (const f of memberFieldNames) {
		const child = node.childForFieldName?.(f);
		if (child) {
			rightNode = child;
			break;
		}
	}
	let leftNode: any = null;
	for (const f of objectFieldNames) {
		const child = node.childForFieldName?.(f);
		if (child && child !== rightNode) {
			leftNode = child;
			break;
		}
	}

	if (rightNode) {
		const r = extractRightmostIdentifier(rightNode);
		if (r) {
			const qTxt = leftNode ? String(leftNode.text ?? "").trim() : undefined;
			const cleanQ = qTxt && qTxt.length <= 48 ? qTxt.replace(/^(&|\*|\$)+/, "") : r.qualifier;
			return { name: r.name, qualifier: cleanQ || r.qualifier };
		}
	}

	const named: any[] = node.namedChildren ?? [];
	for (let i = named.length - 1; i >= 0; i--) {
		const child = named[i];
		if (
			child.type === "arguments" ||
			child.type === "argument_list" ||
			child.type === "value_arguments" ||
			child.type === "type_arguments" ||
			child.type === "call_suffix" ||
			child.type === "parameter_list" ||
			child.type === "parameters" ||
			child.type === "formal_parameters"
		) {
			continue;
		}
		const sub = extractRightmostIdentifier(child);
		if (sub) {
			if (!sub.qualifier && i > 0) {
				const prevTxt = String(named[i - 1].text ?? "").trim();
				if (prevTxt && prevTxt.length <= 48 && /^[A-Za-z0-9_:$@.]+$/.test(prevTxt)) {
					return { name: sub.name, qualifier: prevTxt };
				}
			}
			return sub;
		}
	}
	return null;
}

function extractDeclaratorName(node: any): { name: string; qualifier?: string } | null {
	if (!node) return null;
	if (IDENTIFIER_NODE_TYPES.has(node.type)) {
		return { name: String(node.text ?? "").trim() };
	}
	if (node.type === "qualified_identifier" || node.type === "scoped_identifier" || node.type === "variable") {
		return extractRightmostIdentifier(node);
	}
	const decl = node.childForFieldName?.("declarator") ?? node.childForFieldName?.("name");
	if (decl) return extractDeclaratorName(decl);
	for (const c of node.namedChildren ?? []) {
		if (
			c.type === "parameter_list" ||
			c.type === "parameters" ||
			c.type === "compound_statement" ||
			c.type === "type_qualifier" ||
			c.type === "primitive_type"
		) {
			continue;
		}
		const found = extractDeclaratorName(c);
		if (found) return found;
	}
	return null;
}

function extractSignatureLine(origLines: string[], startRow: number, endRow: number): string {
	const chunks: string[] = [];
	const maxRow = Math.min(origLines.length - 1, endRow, startRow + 4);
	for (let r = startRow; r <= maxRow; r++) {
		const t = (origLines[r] ?? "").trim();
		if (!t) continue;
		chunks.push(t);
		if (t.includes("{") || t.endsWith(":") || t.endsWith(";")) break;
	}
	const joined = chunks.join(" ").replace(/\s+/g, " ");
	const braceIdx = joined.indexOf("{");
	const clean = braceIdx > 0 ? joined.slice(0, braceIdx).trim() : joined;
	return clean.slice(0, 180);
}

function extractCallFromNode(node: any): AstCallSite | null {
	const line = (node.startPosition?.row ?? 0) + 1;
	if (node.type === "macro_invocation") {
		const mac = node.childForFieldName?.("macro") ?? node.namedChildren?.[0];
		const id = extractRightmostIdentifier(mac);
		if (!id || NOISY_CALLEE_NAMES.has(id.name)) return null;
		return { callee: id.name, qualifier: id.qualifier, line, isMacro: true };
	}
	if (node.type === "command") {
		const cmdName = node.childForFieldName?.("name") ?? node.namedChildren?.[0];
		const id = extractRightmostIdentifier(cmdName);
		if (!id || NOISY_CALLEE_NAMES.has(id.name) || id.name.length < 2) return null;
		return { callee: id.name, line };
	}
	if (node.type === "method_invocation") {
		// Java: `(method_invocation object: (...) name: (identifier) arguments: (...))`
		const nameNode = node.childForFieldName?.("name");
		const objNode = node.childForFieldName?.("object");
		const id = extractRightmostIdentifier(nameNode);
		if (!id || NOISY_CALLEE_NAMES.has(id.name)) return null;
		const qual = objNode ? String(objNode.text ?? "").trim() : undefined;
		return { callee: id.name, qualifier: qual && qual.length <= 48 ? qual : undefined, line };
	}
	if (node.type === "member_call_expression" || node.type === "scoped_call_expression") {
		// PHP
		const nameNode = node.childForFieldName?.("name");
		const objNode = node.childForFieldName?.("object") ?? node.childForFieldName?.("scope");
		const id = extractRightmostIdentifier(nameNode);
		if (!id || NOISY_CALLEE_NAMES.has(id.name)) return null;
		const qual = objNode ? String(objNode.text ?? "").replace(/^\$/, "").trim() : undefined;
		return { callee: id.name, qualifier: qual && qual.length <= 48 ? qual : undefined, line };
	}
	if (node.type === "call" && node.childForFieldName?.("method")) {
		// Ruby: `(call receiver: (...) method: (identifier) arguments: (...))`
		const mNode = node.childForFieldName("method");
		const rNode = node.childForFieldName("receiver");
		const id = extractRightmostIdentifier(mNode);
		if (!id || NOISY_CALLEE_NAMES.has(id.name)) return null;
		const qual = rNode ? String(rNode.text ?? "").trim() : undefined;
		return { callee: id.name, qualifier: qual && qual.length <= 48 ? qual : undefined, line };
	}

	const fnField =
		node.childForFieldName?.("function") ??
		node.childForFieldName?.("target") ??
		node.namedChildren?.[0];
	const id = extractRightmostIdentifier(fnField);
	if (!id || !id.name || NOISY_CALLEE_NAMES.has(id.name)) return null;
	if (!/^[A-Za-z_][A-Za-z0-9_$!?]*$/.test(id.name)) return null;
	return { callee: id.name, qualifier: id.qualifier, line };
}

function isNestedCallableBoundary(node: any): boolean {
	if (CALLABLE_NODE_TYPES.has(node.type)) return true;
	if (node.type === "variable_declarator") {
		const val = node.childForFieldName?.("value");
		if (val && (val.type === "arrow_function" || val.type === "function_expression" || val.type === "function")) {
			return true;
		}
	}
	if (node.type === "call") {
		// Elixir `def` / `defp` / `defmodule`
		const t = node.childForFieldName?.("target");
		const kw = t ? String(t.text ?? "") : "";
		if (kw === "def" || kw === "defp" || kw === "defmacro" || kw === "defmodule") return true;
	}
	return false;
}

function collectCallsInSubtree(rootNode: any, isRootCallable: boolean): AstCallSite[] {
	const calls: AstCallSite[] = [];
	const seen = new Set<string>();

	const visit = (n: any, isRoot: boolean) => {
		if (!n) return;
		if (!isRoot && isNestedCallableBoundary(n)) {
			return;
		}
		if (CALL_EXPR_NODE_TYPES.has(n.type)) {
			const c = extractCallFromNode(n);
			if (c) {
				const key = `${c.line}:${c.qualifier ?? ""}:${c.callee}`;
				if (!seen.has(key)) {
					seen.add(key);
					calls.push(c);
				}
			}
		}
		for (const child of n.namedChildren ?? []) {
			visit(child, false);
		}
	};

	visit(rootNode, isRootCallable);
	return calls;
}

export async function analyzeFileWithTreeSitter(
	projectRoot: string,
	relFile: string,
	rawSource?: string,
): Promise<CachedFileAst | null> {
	const ext = path.extname(relFile);
	const grammarInfo = EXT_TO_GRAMMAR[ext] ?? EXT_TO_GRAMMAR[ext.toLowerCase()];
	if (!grammarInfo) return null;

	const fullPath = path.isAbsolute(relFile) ? relFile : path.join(projectRoot, relFile);
	const normRel = path.isAbsolute(relFile) ? path.relative(projectRoot, relFile) : relFile;
	let stat: fs.Stats;
	try {
		stat = fs.statSync(fullPath);
	} catch {
		return null;
	}
	if (!stat.isFile() || stat.size > 6 * 1024 * 1024) return null;

	const langObj = await loadGrammar(grammarInfo.wasm);
	if (!langObj) return null;

	const source = rawSource ?? fs.readFileSync(fullPath, "utf8");
	const origLines = source.split("\n");
	const parseInput =
		grammarInfo.wasm === "cpp" && (ext === ".hip" || ext === ".hiph" || ext === ".cu" || ext === ".cuh" || source.includes("__global__") || source.includes("<<<"))
			? normalizeHipCudaForCppParser(source)
			: source;

	const parser = await ensureTreeSitterInitialized();
	let tree: any = null;
	try {
		parser.setLanguage(langObj);
		tree = parser.parse(parseInput);
		const root = tree.rootNode;
		const symbols: AstSymbol[] = [];

		if (!NON_CALLGRAPH_GRAMMARS.has(grammarInfo.wasm)) {
			const walkDecls = (node: any, scopeStack: string[]) => {
				if (!node) return;
				const nType: string = node.type;
				const startRow: number = node.startPosition?.row ?? 0;
				const endRow: number = node.endPosition?.row ?? startRow;
				const curScope = scopeStack.length > 0 ? scopeStack[scopeStack.length - 1] : undefined;

				// Elixir `defmodule` / `def` / `defp`
				if (grammarInfo.wasm === "elixir" && nType === "call") {
					const target = node.childForFieldName?.("target");
					const kw = target ? String(target.text ?? "") : "";
					const argsNode = node.namedChildren?.find((c: any) => c.type === "arguments");
					if (kw === "defmodule" && argsNode) {
						const modName = String(argsNode.namedChildren?.[0]?.text ?? "").trim();
						if (modName) {
							const sig = extractSignatureLine(origLines, startRow, endRow);
							symbols.push({
								id: `${normRel}:${startRow + 1}:${modName}`,
								name: modName,
								qualifiedName: modName,
								kind: "mod",
								language: grammarInfo.displayLang,
								file: normRel,
								line: startRow + 1,
								endLine: endRow + 1,
								signature: sig,
								calls: [],
							});
							for (const child of node.namedChildren ?? []) {
								walkDecls(child, [...scopeStack, modName]);
							}
							return;
						}
					} else if ((kw === "def" || kw === "defp" || kw === "defmacro") && argsNode) {
						const head = argsNode.namedChildren?.[0];
						const fnId =
							head?.type === "call"
								? extractRightmostIdentifier(head.childForFieldName?.("target") ?? head.namedChildren?.[0])
								: extractRightmostIdentifier(head);
						if (fnId?.name) {
							const qName = curScope ? `${curScope}.${fnId.name}` : fnId.name;
							const calls = collectCallsInSubtree(node, true).filter(
								(c) => !(c.line === startRow + 1 && (c.callee === fnId.name || c.callee === kw)),
							);
							symbols.push({
								id: `${normRel}:${startRow + 1}:${qName}`,
								name: fnId.name,
								qualifiedName: qName,
								scope: curScope,
								kind: curScope ? "method" : "fn",
								language: grammarInfo.displayLang,
								file: normRel,
								line: startRow + 1,
								endLine: endRow + 1,
								signature: extractSignatureLine(origLines, startRow, endRow),
								calls,
							});
							return;
						}
					}
				}

				// Container / Type declarations
				if (nType in CONTAINER_NODE_KIND) {
					const baseKind = CONTAINER_NODE_KIND[nType];
					let symName = "";
					if (nType === "impl_item") {
						const typeNode = node.childForFieldName?.("type");
						symName = String(typeNode?.text ?? "")
							.replace(/<.*$/, "")
							.trim();
					} else {
						const nameNode = node.childForFieldName?.("name");
						const id = nameNode ? extractRightmostIdentifier(nameNode) : null;
						if (id?.name) {
							symName = id.name;
						} else {
							const directId = (node.namedChildren ?? []).find((c: any) => IDENTIFIER_NODE_TYPES.has(c.type));
							symName = directId ? String(directId.text ?? "").trim() : "";
						}
					}

					if (symName && !(nType === "struct_specifier" && endRow === startRow && !String(node.text ?? "").includes("{"))) {
						const qName = curScope && baseKind !== "impl" ? `${curScope}::${symName}` : symName;
						symbols.push({
							id: `${normRel}:${startRow + 1}:${baseKind}:${qName}`,
							name: symName,
							qualifiedName: qName,
							scope: curScope,
							kind: baseKind,
							language: grammarInfo.displayLang,
							file: normRel,
							line: startRow + 1,
							endLine: endRow + 1,
							signature: extractSignatureLine(origLines, startRow, endRow),
							calls: [],
						});
						const pushesScope =
							baseKind === "class" ||
							baseKind === "struct" ||
							baseKind === "impl" ||
							baseKind === "trait" ||
							baseKind === "interface" ||
							baseKind === "mod";
						const nextStack = pushesScope ? [...scopeStack, symName] : scopeStack;
						for (const child of node.namedChildren ?? []) {
							walkDecls(child, nextStack);
						}
						return;
					}
				}

				// Callable declarations (`fn`, `method`, `hip_global`, `hip_device`)
				let callableName: string | undefined;
				let callableScope = curScope;
				let isCallable = false;

				if (CALLABLE_NODE_TYPES.has(nType)) {
					const declId =
						extractDeclaratorName(node.childForFieldName?.("name")) ??
						extractDeclaratorName(node.childForFieldName?.("declarator")) ??
						extractRightmostIdentifier(
							(node.namedChildren ?? []).find((c: any) => IDENTIFIER_NODE_TYPES.has(c.type)),
						);
					if (declId?.name) {
						callableName = declId.name;
						if (declId.qualifier && !callableScope) callableScope = declId.qualifier;
						isCallable = true;
					}
				} else if (nType === "variable_declarator") {
					const val = node.childForFieldName?.("value");
					if (val && (val.type === "arrow_function" || val.type === "function_expression" || val.type === "function")) {
						const nameId = extractDeclaratorName(node.childForFieldName?.("name"));
						if (nameId?.name) {
							callableName = nameId.name;
							isCallable = true;
						}
					}
				} else if (grammarInfo.wasm === "ocaml" && nType === "let_binding") {
					const pat = node.childForFieldName?.("pattern") ?? node.namedChildren?.[0];
					const id = extractRightmostIdentifier(pat);
					if (id?.name) {
						callableName = id.name;
						isCallable = true;
					}
				}

				if (isCallable && callableName) {
					const sig = extractSignatureLine(origLines, startRow, endRow);
					let kind: AstSymbolKind = callableScope ? "method" : "fn";
					if (grammarInfo.wasm === "cpp") {
						const headerSlice = origLines.slice(Math.max(0, startRow - 1), Math.min(origLines.length, startRow + 3)).join(" ");
						if (/\b__global__\b/.test(headerSlice)) kind = "hip_global";
						else if (/\b__device__\b/.test(headerSlice)) kind = "hip_device";
					}
					const qName = callableScope ? `${callableScope}::${callableName}` : callableName;
					const calls = collectCallsInSubtree(node, true);
					symbols.push({
						id: `${normRel}:${startRow + 1}:${qName}`,
						name: callableName,
						qualifiedName: qName,
						scope: callableScope,
						kind,
						language: grammarInfo.displayLang,
						file: normRel,
						line: startRow + 1,
						endLine: endRow + 1,
						signature: sig,
						calls,
					});
					// Also recurse in case nested named classes/functions exist inside body
					for (const child of node.namedChildren ?? []) {
						walkDecls(child, [...scopeStack, callableName]);
					}
					return;
				}

				for (const child of node.namedChildren ?? []) {
					walkDecls(child, scopeStack);
				}
			};

			walkDecls(root, []);
		}

		const moduleCalls = NON_CALLGRAPH_GRAMMARS.has(grammarInfo.wasm) ? [] : collectCallsInSubtree(root, false);

		return {
			mtimeMs: stat.mtimeMs,
			size: stat.size,
			language: grammarInfo.displayLang,
			hasSyntaxError: Boolean(root.hasError),
			symbols,
			moduleCalls,
		};
	} catch {
		// Isolate individual external-scanner WASM failures (e.g. bash <<EOF heredoc in tree-sitter-wasms)
		// and re-create the shared Parser instance so subsequent files remain unaffected.
		sharedParser = new ParserClass();
		return null;
	} finally {
		if (tree) {
			try {
				tree.delete();
			} catch {
				// ignore
			}
		}
	}
}

const SKIP_WALK_DIRS = new Set([
	"target",
	"node_modules",
	".git",
	".airig-lab",
	".codegraph",
	"dist",
	"build",
	"out",
	"__pycache__",
	".venv",
	"venv",
	".next",
	"coverage",
	".cache",
]);

function walkSupportedFiles(rootDir: string, out: string[] = [], relBase = rootDir): string[] {
	if (!fs.existsSync(rootDir)) return out;
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(rootDir, { withFileTypes: true });
	} catch {
		return out;
	}
	for (const ent of entries) {
		if (SKIP_WALK_DIRS.has(ent.name)) continue;
		const full = path.join(rootDir, ent.name);
		if (ent.isDirectory()) {
			walkSupportedFiles(full, out, relBase);
		} else if (ent.isFile()) {
			const ext = path.extname(ent.name);
			const info = EXT_TO_GRAMMAR[ext] ?? EXT_TO_GRAMMAR[ext.toLowerCase()];
			if (info && !NON_CALLGRAPH_GRAMMARS.has(info.wasm)) {
				out.push(path.relative(relBase, full));
			}
		}
	}
	return out;
}

interface DiskAstCache {
	version: 2;
	projectRoot: string;
	files: Record<string, CachedFileAst>;
}

function getCacheFilePath(projectRoot: string): string {
	const hash = crypto.createHash("sha1").update(projectRoot).digest("hex").slice(0, 16);
	const dir = path.join(os.tmpdir(), "airig-code-intel-cache");
	fs.mkdirSync(dir, { recursive: true });
	return path.join(dir, `ast-v2-${hash}.json`);
}

function isCallableKind(kind: AstSymbolKind): boolean {
	return kind === "fn" || kind === "method" || kind === "hip_global" || kind === "hip_device";
}

const GENERIC_METHOD_NAMES = new Set([
	"new",
	"default",
	"from",
	"into",
	"try_from",
	"try_into",
	"clone",
	"push",
	"push_str",
	"pop",
	"insert",
	"remove",
	"get",
	"get_mut",
	"set",
	"len",
	"is_empty",
	"clear",
	"iter",
	"into_iter",
	"collect",
	"unwrap",
	"expect",
	"ok",
	"err",
	"map",
	"map_err",
	"and_then",
	"unwrap_or",
	"unwrap_or_default",
	"parse",
	"trim",
	"split",
	"join",
	"contains",
	"starts_with",
	"ends_with",
	"as_str",
	"as_bytes",
	"as_slice",
	"to_string",
	"to_owned",
	"to_vec",
	"read",
	"write",
	"flush",
	"close",
	"open",
	"init",
	"build",
]);

function resolveCalleeTarget(
	caller: AstSymbol,
	call: AstCallSite,
	candidates: AstSymbol[],
): AstSymbol | null {
	const callables = candidates.filter((c) => isCallableKind(c.kind));
	const pool = callables.length > 0 ? callables : candidates;
	if (pool.length === 0) return null;

	const qRaw = call.qualifier?.trim();
	const qLow = qRaw?.toLowerCase();
	const isSelfQual = qLow === "this" || qLow === "self" || qLow === "super";
	const isUpperTypeQualifier = Boolean(qRaw && /^[A-Z][A-Za-z0-9_]*$/.test(qRaw) && !isSelfQual);
	const isGenericMethod = GENERIC_METHOD_NAMES.has(call.callee);

	// Guard against false cross-type edges (e.g. `String::new()` or `out.push_str()` matching an unrelated struct's `new` / `push_str`).
	if (isUpperTypeQualifier || isGenericMethod) {
		const strictMatches = pool.filter((cand) => {
			if (isSelfQual && caller.scope && cand.scope === caller.scope) return true;
			if (!qLow) return !isGenericMethod && cand.file === caller.file;
			if (cand.scope && (cand.scope.toLowerCase() === qLow || qLow.endsWith(`::${cand.scope.toLowerCase()}`))) {
				return true;
			}
			const base = path.basename(cand.file, path.extname(cand.file)).toLowerCase();
			return !isUpperTypeQualifier && (base === qLow || qLow.endsWith(`::${base}`) || qLow.endsWith(`.${base}`));
		});
		if (strictMatches.length === 0) return null;
		if (strictMatches.length === 1) return strictMatches[0];
		candidates = strictMatches;
	} else if (pool.length === 1) {
		return pool[0];
	}

	const activePool = candidates.filter((c) => isCallableKind(c.kind));
	const finalPool = activePool.length > 0 ? activePool : candidates;
	let best = finalPool[0];
	let bestScore = -999;

	for (const cand of finalPool) {
		let score = 0;
		if (cand.id === caller.id) score -= 5; // slight tie-breaker away from trivial self unless recursive
		if (cand.file === caller.file) score += 25;
		if (path.dirname(cand.file) === path.dirname(caller.file)) score += 10;
		if (isCallableKind(cand.kind)) score += 20;

		if (qLow) {
			if (isSelfQual && caller.scope && cand.scope === caller.scope) {
				score += 60;
			} else if (cand.scope && cand.scope.toLowerCase() === qLow) {
				score += 55;
			} else if (cand.scope && qLow.endsWith(cand.scope.toLowerCase())) {
				score += 40;
			} else {
				const base = path.basename(cand.file, path.extname(cand.file)).toLowerCase();
				if (base === qLow || qLow.endsWith(`::${base}`) || qLow.endsWith(`.${base}`)) {
					score += 45;
				}
			}
		} else if (caller.scope && cand.scope === caller.scope && cand.file === caller.file) {
			score += 20;
		}

		if (score > bestScore) {
			bestScore = score;
			best = cand;
		}
	}
	return best;
}

/**
 * Builds or incrementally refreshes the full multi-language Tree-sitter AST & static Call Graph
 * for `projectRoot` (using an mtime-keyed cache in `/tmp/airig-code-intel-cache/` so repositories
 * stay 100% clean with zero background daemons).
 */
export async function buildProjectAstGraph(
	projectRoot: string,
	options?: { fileFilter?: string; maxFiles?: number },
): Promise<ProjectAstGraph> {
	const absRoot = path.resolve(projectRoot);
	const cachePath = getCacheFilePath(absRoot);
	let diskCache: DiskAstCache = { version: 2, projectRoot: absRoot, files: {} };
	if (fs.existsSync(cachePath)) {
		try {
			const parsed = JSON.parse(fs.readFileSync(cachePath, "utf8")) as DiskAstCache;
			if (parsed?.version === 2 && parsed.files) {
				diskCache = parsed;
			}
		} catch {
			// rebuild cache cleanly
		}
	}

	const allFiles = walkSupportedFiles(absRoot).slice(0, options?.maxFiles ?? 4000);
	const nextFiles: Record<string, CachedFileAst> = {};
	let cacheDirty = false;

	for (const rel of allFiles) {
		const full = path.join(absRoot, rel);
		let st: fs.Stats;
		try {
			st = fs.statSync(full);
		} catch {
			continue;
		}
		if (st.size > 6 * 1024 * 1024) continue;

		const prev = diskCache.files[rel];
		if (prev && prev.mtimeMs === st.mtimeMs && prev.size === st.size) {
			nextFiles[rel] = prev;
			continue;
		}

		const parsed = await analyzeFileWithTreeSitter(absRoot, rel);
		if (parsed) {
			nextFiles[rel] = parsed;
			cacheDirty = true;
		}
	}

	if (Object.keys(diskCache.files).length !== Object.keys(nextFiles).length) {
		cacheDirty = true;
	}
	if (cacheDirty) {
		try {
			const outCache: DiskAstCache = { version: 2, projectRoot: absRoot, files: nextFiles };
			fs.writeFileSync(cachePath, JSON.stringify(outCache), "utf8");
		} catch {
			// non-fatal if /tmp is read-only
		}
	}

	const fFilter = options?.fileFilter?.trim().toLowerCase();
	const symbols: AstSymbol[] = [];
	const languages: Record<string, number> = {};
	const symbolById = new Map<string, AstSymbol>();
	const symbolsByName = new Map<string, AstSymbol[]>();

	for (const [rel, fileAst] of Object.entries(nextFiles)) {
		languages[fileAst.language] = (languages[fileAst.language] ?? 0) + 1;
		for (const sym of fileAst.symbols) {
			symbols.push(sym);
			symbolById.set(sym.id, sym);
			const list = symbolsByName.get(sym.name) ?? [];
			list.push(sym);
			symbolsByName.set(sym.name, list);
		}
		if (fileAst.moduleCalls.length > 0) {
			const modSym: AstSymbol = {
				id: `${rel}:1:<module>`,
				name: `<module:${path.basename(rel)}>`,
				qualifiedName: `<module:${rel}>`,
				kind: "mod",
				language: fileAst.language,
				file: rel,
				line: 1,
				endLine: 1,
				signature: `module ${rel}`,
				calls: fileAst.moduleCalls,
			};
			symbolById.set(modSym.id, modSym);
		}
	}

	// Build bidirectional static Call Graph edges across all parsed files
	const outgoing = new Map<string, ResolvedCallEdge[]>();
	const incoming = new Map<string, ResolvedCallEdge[]>();
	const externalCalls = new Map<string, AstCallSite[]>();

	for (const caller of symbolById.values()) {
		if (!caller.calls || caller.calls.length === 0) continue;
		const outEdges: ResolvedCallEdge[] = [];
		const extList: AstCallSite[] = [];
		const seenTargetIds = new Set<string>();

		for (const call of caller.calls) {
			const candidates = symbolsByName.get(call.callee);
			if (!candidates || candidates.length === 0) {
				extList.push(call);
				continue;
			}
			const target = resolveCalleeTarget(caller, call, candidates);
			if (!target) {
				extList.push(call);
				continue;
			}
			const edgeKey = `${target.id}@${call.line}`;
			if (seenTargetIds.has(edgeKey)) continue;
			seenTargetIds.add(edgeKey);

			const edge: ResolvedCallEdge = {
				callerId: caller.id,
				callerName: caller.qualifiedName,
				callerFile: caller.file,
				callerLine: caller.line,
				calleeId: target.id,
				calleeName: target.qualifiedName,
				calleeFile: target.file,
				calleeLine: target.line,
				callLine: call.line,
				qualifier: call.qualifier,
			};
			outEdges.push(edge);
			const inList = incoming.get(target.id) ?? [];
			inList.push(edge);
			incoming.set(target.id, inList);
		}

		if (outEdges.length > 0) outgoing.set(caller.id, outEdges);
		if (extList.length > 0) externalCalls.set(caller.id, extList);
	}

	const filteredSymbols = fFilter ? symbols.filter((s) => s.file.toLowerCase().includes(fFilter)) : symbols;

	return {
		projectRoot: absRoot,
		fileCount: Object.keys(nextFiles).length,
		symbolCount: filteredSymbols.length,
		languages,
		symbols: filteredSymbols,
		symbolById,
		symbolsByName,
		outgoing,
		incoming,
		externalCalls,
	};
}

function rankMatchingSymbols(graph: ProjectAstGraph, query: string, preferCallable = true): AstSymbol[] {
	const q = query.trim().toLowerCase();
	const allSyms = Array.from(graph.symbolById.values()).filter((s) => !s.name.startsWith("<module:"));
	const scored: Array<{ score: number; sym: AstSymbol }> = [];

	for (const sym of allSyms) {
		const nLow = sym.name.toLowerCase();
		const qLow = sym.qualifiedName.toLowerCase();
		let score = 0;
		if (qLow === q || nLow === q) score = 150;
		else if (qLow.endsWith(`::${q}`) || qLow.endsWith(`.${q}`)) score = 135;
		else if (nLow.startsWith(q)) score = 90;
		else if (nLow.includes(q) || qLow.includes(q)) score = 60;
		if (score > 0) {
			if (preferCallable && isCallableKind(sym.kind)) score += 20;
			scored.push({ score, sym });
		}
	}
	scored.sort((a, b) => b.score - a.score || a.sym.file.localeCompare(b.sym.file) || a.sym.line - b.sym.line);
	return scored.map((x) => x.sym);
}

function buildCallTree(
	graph: ProjectAstGraph,
	rootSym: AstSymbol,
	dir: "callers" | "callees",
	maxDepth: number,
	maxBreadth = 12,
): CallGraphTreeNode {
	const expand = (sym: AstSymbol, depthRem: number, callLine: number | undefined, ancestors: Set<string>): CallGraphTreeNode => {
		if (depthRem <= 0) {
			return { symbol: sym, callLine, children: [] };
		}
		const edges = (dir === "callers" ? graph.incoming.get(sym.id) : graph.outgoing.get(sym.id)) ?? [];
		// Deduplicate multiple calls between the same pair (keep first callLine)
		const uniqueByPeer = new Map<string, ResolvedCallEdge>();
		for (const e of edges) {
			const peerId = dir === "callers" ? e.callerId : e.calleeId;
			if (!uniqueByPeer.has(peerId)) uniqueByPeer.set(peerId, e);
		}

		const children: CallGraphTreeNode[] = [];
		for (const [peerId, edge] of Array.from(uniqueByPeer.entries()).slice(0, maxBreadth)) {
			const peerSym = graph.symbolById.get(peerId);
			if (!peerSym) continue;
			if (ancestors.has(peerId)) {
				children.push({ symbol: peerSym, callLine: edge.callLine, cycle: true, children: [] });
				continue;
			}
			const nextAnc = new Set(ancestors);
			nextAnc.add(peerId);
			children.push(expand(peerSym, depthRem - 1, edge.callLine, nextAnc));
		}
		return { symbol: sym, callLine, children };
	};

	return expand(rootSym, maxDepth, undefined, new Set([rootSym.id]));
}

function findShortestCallPath(
	graph: ProjectAstGraph,
	sources: AstSymbol[],
	targets: AstSymbol[],
): Array<{ symbol: AstSymbol; callLineToNext?: number }> | undefined {
	const targetIds = new Set(targets.map((t) => t.id));
	const queue: string[] = [];
	const visited = new Set<string>();
	const prev = new Map<string, { fromId: string; callLine: number }>();

	for (const s of sources) {
		if (targetIds.has(s.id)) return [{ symbol: s }];
		visited.add(s.id);
		queue.push(s.id);
	}

	while (queue.length > 0) {
		const curId = queue.shift()!;
		for (const edge of graph.outgoing.get(curId) ?? []) {
			const nextId = edge.calleeId;
			if (visited.has(nextId)) continue;
			visited.add(nextId);
			prev.set(nextId, { fromId: curId, callLine: edge.callLine });
			if (targetIds.has(nextId)) {
				// Reconstruct path
				const chain: Array<{ symbol: AstSymbol; callLineToNext?: number }> = [];
				let walkId: string | undefined = nextId;
				let nextCallLine: number | undefined = undefined;
				while (walkId) {
					const sym = graph.symbolById.get(walkId);
					if (sym) chain.push({ symbol: sym, callLineToNext: nextCallLine });
					const step = prev.get(walkId);
					if (!step) break;
					nextCallLine = step.callLine;
					walkId = step.fromId;
				}
				chain.reverse();
				return chain;
			}
			queue.push(nextId);
		}
	}
	return undefined;
}

export async function queryProjectCallGraph(
	projectRoot: string,
	query: string,
	options?: {
		toSymbol?: string;
		depth?: number;
		direction?: "both" | "callers" | "callees";
		fileFilter?: string;
		maxRoots?: number;
	},
): Promise<CallGraphReport> {
	const graph = await buildProjectAstGraph(projectRoot, { fileFilter: options?.fileFilter });
	let fromQuery = query.trim();
	let toQuery = options?.toSymbol?.trim();

	// Support `"callerFn -> calleeFn"` shorthand
	if (!toQuery && fromQuery.includes("->")) {
		const parts = fromQuery.split("->").map((p) => p.trim()).filter(Boolean);
		if (parts.length === 2) {
			fromQuery = parts[0];
			toQuery = parts[1];
		}
	}

	const depth = Math.min(5, Math.max(1, options?.depth ?? 2));
	const direction = options?.direction ?? "both";
	const focalSymbols = rankMatchingSymbols(graph, fromQuery, true).slice(0, options?.maxRoots ?? 3);

	const callersTrees =
		direction === "both" || direction === "callers"
			? focalSymbols.map((s) => buildCallTree(graph, s, "callers", depth))
			: [];
	const calleesTrees =
		direction === "both" || direction === "callees"
			? focalSymbols.map((s) => buildCallTree(graph, s, "callees", depth))
			: [];

	const externalCallees: Record<string, string[]> = {};
	for (const s of focalSymbols) {
		const ext = graph.externalCalls.get(s.id) ?? [];
		const uniq = Array.from(new Set(ext.map((c) => (c.qualifier ? `${c.qualifier}.${c.callee}` : c.callee))));
		if (uniq.length > 0) externalCallees[s.id] = uniq.slice(0, 20);
	}

	let shortestPath: CallGraphReport["shortestPath"];
	if (toQuery && focalSymbols.length > 0) {
		const targetSyms = rankMatchingSymbols(graph, toQuery, true).slice(0, 6);
		if (targetSyms.length > 0) {
			shortestPath = findShortestCallPath(graph, focalSymbols, targetSyms);
		}
	}

	return {
		projectRoot: graph.projectRoot,
		focalSymbols,
		direction,
		depth,
		callersTrees,
		calleesTrees,
		externalCallees,
		shortestPath,
		toSymbolQuery: toQuery,
	};
}

export function formatCallGraphReport(rep: CallGraphReport): string {
	const lines: string[] = [`# AST Call Graph — ${rep.projectRoot}`];
	if (rep.focalSymbols.length === 0) {
		lines.push("No matching callable symbols found in AST index.");
		return lines.join("\n");
	}

	if (rep.toSymbolQuery) {
		lines.push("", `## Shortest Call Path (\`${rep.focalSymbols[0].qualifiedName}\` -> \`${rep.toSymbolQuery}\`)`);
		if (!rep.shortestPath || rep.shortestPath.length === 0) {
			lines.push("  (no static AST call path found)");
		} else {
			for (let i = 0; i < rep.shortestPath.length; i++) {
				const step = rep.shortestPath[i];
				const prefix = i === 0 ? "  START " : "     -> ";
				const via = step.callLineToNext ? `  [calls next at L${step.callLineToNext}]` : "";
				lines.push(
					`${prefix}[${step.symbol.kind}] \`${step.symbol.qualifiedName}\` (${step.symbol.file}:${step.symbol.line}-${step.symbol.endLine})${via}`,
				);
			}
		}
	}

	const renderTree = (node: CallGraphTreeNode, indent: string, edgeLabel: "called at" | "calls at", isRoot = false) => {
		const loc = `${node.symbol.file}:${node.symbol.line}`;
		const callInfo = !isRoot && node.callLine ? ` [${edgeLabel} L${node.callLine}]` : "";
		const cyc = node.cycle ? " (cycle)" : "";
		lines.push(`${indent}- [${node.symbol.kind}] \`${node.symbol.qualifiedName}\` (${loc})${callInfo}${cyc}`);
		for (const ch of node.children) {
			renderTree(ch, `${indent}  `, edgeLabel, false);
		}
	};

	if (rep.callersTrees.length > 0) {
		lines.push("", `## Upstream Callers (depth=${rep.depth})`);
		for (const t of rep.callersTrees) {
			if (t.children.length === 0) {
				lines.push(`- [${t.symbol.kind}] \`${t.symbol.qualifiedName}\` (${t.symbol.file}:${t.symbol.line}) — 0 in-repo AST callers`);
			} else {
				renderTree(t, "", "called at", true);
			}
		}
	}

	if (rep.calleesTrees.length > 0) {
		lines.push("", `## Downstream Callees (depth=${rep.depth})`);
		for (const t of rep.calleesTrees) {
			if (t.children.length === 0) {
				lines.push(`- [${t.symbol.kind}] \`${t.symbol.qualifiedName}\` (${t.symbol.file}:${t.symbol.line}) — 0 in-repo AST callees`);
			} else {
				renderTree(t, "", "calls at", true);
			}
			const ext = rep.externalCallees[t.symbol.id];
			if (ext && ext.length > 0) {
				lines.push(`  - External / stdlib calls: ${ext.join(", ")}`);
			}
		}
	}

	return lines.join("\n");
}

/**
 * Inspects the raw Tree-sitter concrete syntax tree (`ast` action) of any supported file/line-range.
 */
export async function inspectFileAstTree(
	projectRoot: string,
	relFile: string,
	options?: { startLine?: number; endLine?: number; maxDepth?: number; maxNodes?: number },
): Promise<string> {
	const fullPath = path.isAbsolute(relFile) ? relFile : path.join(projectRoot, relFile);
	const normRel = path.isAbsolute(relFile) ? path.relative(projectRoot, relFile) : relFile;
	if (!fs.existsSync(fullPath)) {
		throw new Error(`File not found: ${normRel}`);
	}

	const ext = path.extname(normRel);
	const grammarInfo = EXT_TO_GRAMMAR[ext] ?? EXT_TO_GRAMMAR[ext.toLowerCase()];
	if (!grammarInfo) {
		throw new Error(
			`Unsupported extension '${ext}' for Tree-sitter AST inspection. Supported: ${Array.from(SUPPORTED_SOURCE_EXTENSIONS).join(", ")}`,
		);
	}
	const langObj = await loadGrammar(grammarInfo.wasm);
	if (!langObj) {
		throw new Error(`Tree-sitter WASM grammar '${grammarInfo.wasm}' could not be loaded.`);
	}

	const source = fs.readFileSync(fullPath, "utf8");
	const parseInput =
		grammarInfo.wasm === "cpp" && (ext === ".hip" || ext === ".hiph" || ext === ".cu" || ext === ".cuh" || source.includes("__global__") || source.includes("<<<"))
			? normalizeHipCudaForCppParser(source)
			: source;

	const parser = await ensureTreeSitterInitialized();
	const sLine = Math.max(1, options?.startLine ?? 1);
	const eLine = Math.max(sLine, options?.endLine ?? 999_999);
	const maxDepth = Math.min(14, Math.max(1, options?.maxDepth ?? 6));
	const maxNodes = Math.min(800, Math.max(20, options?.maxNodes ?? 250));
	let tree: any = null;
	try {
		parser.setLanguage(langObj);
		tree = parser.parse(parseInput);
		const root = tree.rootNode;
		const lines: string[] = [
			`# Tree-sitter AST — ${normRel} (language=${grammarInfo.displayLang}, grammar=${grammarInfo.wasm}, hasError=${Boolean(root.hasError)})`,
		];
		if (options?.startLine || options?.endLine) {
			lines.push(`Range filter: L${sLine}..L${eLine}, maxDepth=${maxDepth}`);
		}

		let emitted = 0;
		let truncated = false;

		const dump = (node: any, fieldName: string | null, depth: number) => {
			if (!node || truncated) return;
			const nStart = (node.startPosition?.row ?? 0) + 1;
			const nEnd = (node.endPosition?.row ?? 0) + 1;
			if (nEnd < sLine || nStart > eLine) return;

			if (emitted >= maxNodes) {
				truncated = true;
				return;
			}
			emitted += 1;

			const indent = "  ".repeat(depth);
			const fieldPrefix = fieldName ? `${fieldName}: ` : "";
			const pos = `[L${nStart}:${(node.startPosition?.column ?? 0) + 1}-L${nEnd}:${(node.endPosition?.column ?? 0) + 1}]`;
			const namedChildren: any[] = node.namedChildren ?? [];
			let preview = "";
			if (namedChildren.length === 0 || IDENTIFIER_NODE_TYPES.has(node.type)) {
				const rawTxt = source.slice(node.startIndex, Math.min(node.endIndex, node.startIndex + 64)).replace(/\s+/g, " ").trim();
				if (rawTxt) preview = ` "${rawTxt}"`;
			}
			const errFlag = node.type === "ERROR" || node.isMissing ? " <!SYNTAX_ERROR>" : "";
			lines.push(`${indent}${fieldPrefix}(${node.type}) ${pos}${preview}${errFlag}`);

			if (depth >= maxDepth) return;
			for (let i = 0; i < (node.childCount ?? 0); i++) {
				const ch = node.child(i);
				if (!ch || !ch.isNamed) continue;
				const fName = node.fieldNameForChild ? node.fieldNameForChild(i) : null;
				dump(ch, fName ?? null, depth + 1);
			}
		};

		dump(root, null, 0);
		if (truncated) {
			lines.push(`... (truncated at ${maxNodes} AST nodes; narrow --lines or --depth for deeper subtree)`);
		}
		return lines.join("\n");
	} catch (err) {
		sharedParser = new ParserClass();
		throw new Error(`Tree-sitter WASM parser failed on ${normRel}: ${err instanceof Error ? err.message : String(err)}`);
	} finally {
		if (tree) {
			try {
				tree.delete();
			} catch {
				// ignore
			}
		}
	}
}
