#!/usr/bin/env node
// Unified Codemode JavaScript sandbox runner for AI-Rig (`ToolRegistry` / Web UI / CLI).
// Reads JSON config from stdin:
//   { code, callbackUrl, token, cwd, storePath, allTools }
// Executes `code` inside an async function with `tools`, `ALL_TOOLS`, `searchTools`,
// `describeTool`, `api`, `store`, `load`, `text`, and `console`, dispatching nested tool
// calls back to `ToolRegistry` over `callbackUrl`.

import * as fs from "node:fs";
import * as path from "node:path";
import * as util from "node:util";

async function readStdinJson() {
	const chunks = [];
	for await (const chunk of process.stdin) {
		chunks.push(chunk);
	}
	return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

function loadStoreFile(storePath) {
	if (!storePath) return {};
	try {
		if (fs.existsSync(storePath)) {
			const parsed = JSON.parse(fs.readFileSync(storePath, "utf8"));
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
		}
	} catch {
		// ignore corrupt scratch store
	}
	return {};
}

function saveStoreFile(storePath, data) {
	if (!storePath) return;
	try {
		fs.mkdirSync(path.dirname(storePath), { recursive: true, mode: 0o700 });
		fs.writeFileSync(storePath, JSON.stringify(data, null, 2), { encoding: "utf8", mode: 0o600 });
	} catch {
		// best effort
	}
}

function normalizeComparable(s) {
	return String(s || "")
		.toLowerCase()
		.replace(/[^a-z0-9]/g, "");
}

function tokenize(text) {
	return String(text || "")
		.toLowerCase()
		.split(/[^a-z0-9]+/)
		.filter(Boolean);
}

function bm25Search(allTools, query, limit = 8) {
	const terms = tokenize(query);
	if (terms.length === 0) return allTools.slice(0, limit);
	const scored = [];
	for (const tool of allTools) {
		const hay = `${tool.name} ${tool.name} ${tool.server || ""} ${tool.description || ""}`.toLowerCase();
		let score = 0;
		for (const term of terms) {
			if (tool.name.toLowerCase().includes(term)) score += 3;
			if (hay.includes(term)) score += 1;
		}
		if (score > 0) scored.push({ score, tool });
	}
	scored.sort((a, b) => b.score - a.score || a.tool.name.localeCompare(b.tool.name));
	return scored.slice(0, limit).map((s) => ({
		name: s.tool.name,
		server: s.tool.server || null,
		exposure: s.tool.exposure || "direct",
		description: s.tool.description,
		parameters: s.tool.parameters,
	}));
}

function formatVal(v) {
	if (typeof v === "string") return v;
	return util.inspect(v, { depth: 5, maxArrayLength: 100, breakLength: 100 });
}

const payload = await readStdinJson();
const { code, callbackUrl, token, cwd, storePath, allTools = [] } = payload;

const logs = [];
const nestedCalls = [];
let callSeq = 0;
const kvStore = loadStoreFile(storePath);
let storeDirty = false;

const customConsole = {
	log: (...args) => logs.push(args.map(formatVal).join(" ")),
	info: (...args) => logs.push(args.map(formatVal).join(" ")),
	warn: (...args) => logs.push(`[warn] ${args.map(formatVal).join(" ")}`),
	error: (...args) => logs.push(`[error] ${args.map(formatVal).join(" ")}`),
};

const byExactName = new Map();
const byComparableName = new Map();
const byServerNamespace = new Map();

for (const t of allTools) {
	byExactName.set(t.name, t);
	byComparableName.set(normalizeComparable(t.name), t);
	if (t.name.startsWith("mcp__")) {
		const rest = t.name.slice(5);
		const sep = rest.indexOf("__");
		if (sep > 0) {
			const ns = rest.slice(0, sep);
			const shortTool = rest.slice(sep + 2);
			if (!byServerNamespace.has(ns)) byServerNamespace.set(ns, new Map());
			byServerNamespace.get(ns).set(shortTool, t.name);
			byServerNamespace.get(ns).set(normalizeComparable(shortTool), t.name);
		}
	}
}

async function invokeHostTool(resolvedName, args) {
	const seq = ++callSeq;
	const t0 = Date.now();
	const rec = {
		id: `cm/${seq}`,
		name: resolvedName,
		args: JSON.stringify(args ?? {}).slice(0, 180),
		status: "running",
		durationMs: 0,
	};
	nestedCalls.push(rec);

	const res = await fetch(callbackUrl, {
		method: "POST",
		headers: {
			"Content-Type": "application/json",
			Authorization: `Bearer ${token}`,
		},
		body: JSON.stringify({
			name: resolvedName,
			arguments: args && typeof args === "object" ? args : {},
			cwd,
		}),
	});
	const data = await res.json();
	rec.durationMs = Date.now() - t0;

	const structured = data?.metadata?.structured_content;
	if (!data.ok) {
		// Bash non-zero exit resolves to structured output in codemode just like Pi's bash tool!
		if (resolvedName === "bash" && structured && typeof structured === "object") {
			rec.status = "ok";
			return structured;
		}
		rec.status = "error";
		rec.error = String(data.error || data.output || `Tool ${resolvedName} failed`).slice(0, 240);
		throw new Error(data.output || data.error || `Tool ${resolvedName} failed`);
	}
	rec.status = "ok";
	if (structured !== undefined) return structured;
	return data.output ?? "";
}

function resolveToolName(prop) {
	if (byExactName.has(prop)) return prop;
	const comp = normalizeComparable(prop);
	if (byComparableName.has(comp)) return byComparableName.get(comp).name;
	return null;
}

const toolsProxy = new Proxy(
	{},
	{
		get(_target, prop) {
			if (typeof prop !== "string") return undefined;
			const direct = resolveToolName(prop);
			if (direct) {
				return (args = {}) => invokeHostTool(direct, args);
			}
			const nsKey = prop.replace(/-/g, "_");
			const nsMap =
				byServerNamespace.get(nsKey) ||
				Array.from(byServerNamespace.entries()).find(
					([k]) => normalizeComparable(k) === normalizeComparable(nsKey),
				)?.[1];
			if (nsMap) {
				return new Proxy(
					{},
					{
						get(_nsTarget, subProp) {
							if (typeof subProp !== "string") return undefined;
							const full =
								nsMap.get(subProp) ||
								nsMap.get(normalizeComparable(subProp)) ||
								`mcp__${nsKey}__${subProp}`;
							return (args = {}) => invokeHostTool(full, args);
						},
					},
				);
			}
			return (args = {}) => invokeHostTool(prop, args);
		},
	},
);

function describeTool(name) {
	const resolved = resolveToolName(name);
	if (!resolved) return null;
	return byExactName.get(resolved) || null;
}

function api(namespace) {
	if (!namespace) {
		return allTools.map((t) => ({
			name: t.name,
			server: t.server || null,
			exposure: t.exposure || "direct",
			description: t.description,
			parameters: t.parameters,
		}));
	}
	const needle = normalizeComparable(String(namespace).replace(/^mcp__/, ""));
	return allTools
		.filter(
			(t) =>
				normalizeComparable(t.server || "") === needle ||
				normalizeComparable(t.name).startsWith(`mcp${needle}`),
		)
		.map((t) => ({
			name: t.name,
			description: t.description,
			parameters: t.parameters,
		}));
}

function store(key, value) {
	storeDirty = true;
	if (value === undefined) {
		delete kvStore[String(key)];
	} else {
		kvStore[String(key)] = value;
	}
	return value;
}

function load(key, fallback = undefined) {
	const k = String(key);
	return Object.prototype.hasOwnProperty.call(kvStore, k) ? kvStore[k] : fallback;
}

class EarlyExit {
	constructor(val) {
		this.val = val;
	}
}
function exit(val) {
	throw new EarlyExit(val);
}
function text(val) {
	logs.push(formatVal(val));
	return val;
}

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
let ok = true;
let returnVal = undefined;
let errorText = null;

try {
	const stripped = String(code || "").replace(/^\s*\/\/\s*@options:[^\n]*\n?/, "");
	const fn = new AsyncFunction(
		"tools",
		"ALL_TOOLS",
		"searchTools",
		"describeTool",
		"api",
		"store",
		"load",
		"text",
		"exit",
		"console",
		stripped,
	);
	returnVal = await fn(
		toolsProxy,
		allTools,
		(q, lim) => bm25Search(allTools, q, lim),
		describeTool,
		api,
		store,
		load,
		text,
		exit,
		customConsole,
	);
} catch (err) {
	if (err instanceof EarlyExit) {
		returnVal = err.val;
	} else {
		ok = false;
		errorText = err instanceof Error ? err.stack || err.message : String(err);
	}
}

if (ok && storeDirty) {
	saveStoreFile(storePath, kvStore);
}

const sections = [];
if (logs.length > 0) sections.push(logs.join("\n"));
if (returnVal !== undefined) sections.push(formatVal(returnVal));
const bodyOut = sections.join("\n\n").trim();

const finalOutput = ok
	? `Script completed${bodyOut ? `\n${bodyOut}` : "\n(no output)"}`
	: `Script failed${bodyOut ? `\n${bodyOut}` : ""}\nScript error: ${errorText}`;

process.stdout.write(
	JSON.stringify({
		ok,
		output: finalOutput,
		error: errorText,
		calls: nestedCalls,
	}),
);
