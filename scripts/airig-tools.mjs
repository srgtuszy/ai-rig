#!/usr/bin/env node
// Fast CLI entrypoint for AI-Rig 3-Layer Code Intelligence, HSACO Resource/ISA Inspection, and Knowledge Search.
// Usage:
//   node --experimental-strip-types scripts/airig-tools.mjs inspect-hsaco [--filter moe_wmma] [--disasm <kernel>] [--fresh]
//   node --experimental-strip-types scripts/airig-tools.mjs bridge-kernel <query>
//   node --experimental-strip-types scripts/airig-tools.mjs symbols <query> [--file <substr>]
//   node --experimental-strip-types scripts/airig-tools.mjs outline <relFile>
//   node --experimental-strip-types scripts/airig-tools.mjs search-knowledge <query...>

import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
	bridgeHipKernels,
	exploreSymbolsAst,
	formatCallGraphReport,
	formatExploreReport,
	inspectFileAstTree,
	outlineFileAst,
	queryProjectCallGraph,
	searchSymbolsAst,
} from "../autopilot/src/intel/code_intel.ts";
import { inspectHsaco } from "../autopilot/src/intel/hsaco.ts";
import { searchRigKnowledge } from "../autopilot/src/intel/knowledge.ts";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function getFlagValue(args, flag) {
	const idx = args.indexOf(flag);
	if (idx >= 0 && idx + 1 < args.length) return args[idx + 1];
	const pref = `${flag}=`;
	const eq = args.find((a) => a.startsWith(pref));
	return eq ? eq.slice(pref.length) : undefined;
}

const [cmd, ...rest] = process.argv.slice(2);

if (cmd === "inspect-hsaco") {
	const filter = getFlagValue(rest, "--filter");
	const disasmKernel = getFlagValue(rest, "--disasm");
	const compileFresh = rest.includes("--fresh");
	const report = inspectHsaco({
		repoRoot: REPO_ROOT,
		filter,
		disasmKernel,
		compileFresh,
	});
	console.log(
		JSON.stringify(
			{
				hsacoPath: report.hsacoPath,
				totalKernels: report.totalKernels,
				maxLdsLimitBytes: report.maxLdsLimitBytes,
				ldsViolationCount: report.ldsViolations.length,
				spillViolationCount: report.spillViolations.length,
				ldsViolations: report.ldsViolations,
				spillViolations: report.spillViolations,
				matchingKernels: report.kernels.slice(0, 40),
				disasm: report.disasm,
			},
			null,
			2,
		),
	);
} else if (cmd === "explore") {
	const fileFilter = getFlagValue(rest, "--file");
	const positional = rest.filter((a, i) => a !== "--file" && (i === 0 || rest[i - 1] !== "--file") && !a.startsWith("--file="));
	console.log(formatExploreReport(await exploreSymbolsAst(REPO_ROOT, positional.join(" "), { fileFilter })));
} else if (cmd === "call-graph" || cmd === "call_graph") {
	const toSymbol = getFlagValue(rest, "--to");
	const depthRaw = getFlagValue(rest, "--depth");
	const positional = rest.filter(
		(a, i) =>
			a !== "--to" &&
			a !== "--depth" &&
			(i === 0 || (rest[i - 1] !== "--to" && rest[i - 1] !== "--depth")) &&
			!a.startsWith("--to=") &&
			!a.startsWith("--depth="),
	);
	console.log(
		formatCallGraphReport(
			await queryProjectCallGraph(REPO_ROOT, positional.join(" "), {
				toSymbol,
				depth: depthRaw ? Number(depthRaw) : 2,
			}),
		),
	);
} else if (cmd === "ast") {
	const relFile = rest[0] ?? "";
	console.log(await inspectFileAstTree(REPO_ROOT, relFile));
} else if (cmd === "bridge-kernel") {
	const q = rest.join(" ");
	console.log(JSON.stringify(bridgeHipKernels(REPO_ROOT, q), null, 2));
} else if (cmd === "symbols") {
	const fileFilter = getFlagValue(rest, "--file");
	const positional = rest.filter((a, i) => a !== "--file" && (i === 0 || rest[i - 1] !== "--file") && !a.startsWith("--file="));
	const res = await searchSymbolsAst(REPO_ROOT, positional.join(" "), { fileFilter });
	console.log(JSON.stringify(res.symbols, null, 2));
} else if (cmd === "outline") {
	const relFile = rest[0] ?? "";
	const out = await outlineFileAst(REPO_ROOT, relFile);
	console.log(JSON.stringify(out.symbols, null, 2));
} else if (cmd === "search-knowledge") {
	console.log(JSON.stringify(searchRigKnowledge(REPO_ROOT, rest.join(" ")), null, 2));
} else {
	console.error(
		"Usage: node --experimental-strip-types scripts/airig-tools.mjs <explore|call-graph|ast|inspect-hsaco|bridge-kernel|symbols|outline|search-knowledge> [args...]",
	);
	process.exit(1);
}
