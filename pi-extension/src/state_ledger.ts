import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { ensurePiGitignore } from "./offload.ts";
import { executeUnifiedAiRigTool } from "./unified_tools.ts";

export const MAX_WORKING_STATE_BYTES = 2048;

export interface WorkingStatePatch {
	goal?: string;
	confirmed?: string[];
	dead_ends?: string[];
	next_step?: string;
}

interface ParsedWorkingState {
	goal: string;
	confirmed: string[];
	deadEnds: string[];
	nextStep: string;
}

export function getWorkingStatePath(cwd: string): string {
	return path.join(cwd, ".pi", "state.md");
}

export function readWorkingState(cwd: string): string | null {
	try {
		const p = getWorkingStatePath(cwd);
		if (!fs.existsSync(p)) return null;
		const raw = fs.readFileSync(p, "utf8").trim();
		return raw.length > 0 ? raw : null;
	} catch {
		return null;
	}
}

function parseWorkingState(raw: string): ParsedWorkingState {
	const out: ParsedWorkingState = { goal: "", confirmed: [], deadEnds: [], nextStep: "" };
	let section: keyof ParsedWorkingState | null = null;
	for (const line of raw.split(/\r?\n/)) {
		const trimmed = line.trim();
		if (/^##\s+Goal/i.test(trimmed)) {
			section = "goal";
			continue;
		}
		if (/^##\s+Confirmed/i.test(trimmed)) {
			section = "confirmed";
			continue;
		}
		if (/^##\s+(?:Ruled-Out\s+)?Dead\s+Ends/i.test(trimmed)) {
			section = "deadEnds";
			continue;
		}
		if (/^##\s+Next\s+Step/i.test(trimmed)) {
			section = "nextStep";
			continue;
		}
		if (!trimmed || !section) continue;
		const bulletText = trimmed.replace(/^[-*]\s+/, "").trim();
		if (!bulletText) continue;
		if (section === "goal") {
			out.goal = out.goal ? `${out.goal} ${trimmed}` : trimmed;
		} else if (section === "nextStep") {
			out.nextStep = out.nextStep ? `${out.nextStep} ${trimmed}` : trimmed;
		} else if (section === "confirmed") {
			if (!out.confirmed.includes(bulletText)) out.confirmed.push(bulletText);
		} else if (section === "deadEnds") {
			if (!out.deadEnds.includes(bulletText)) out.deadEnds.push(bulletText);
		}
	}
	return out;
}

function mergeUniqueItems(existing: string[], incoming?: string[]): string[] {
	const merged = [...existing];
	if (!incoming) return merged;
	for (const raw of incoming) {
		const item = raw.replace(/\s+/g, " ").trim();
		if (item && !merged.includes(item)) {
			merged.push(item);
		}
	}
	return merged;
}

function renderWorkingState(state: ParsedWorkingState): string {
	const lines: string[] = [];
	if (state.goal) {
		lines.push("## Goal", state.goal, "");
	}
	if (state.confirmed.length > 0) {
		lines.push("## Confirmed Facts", ...state.confirmed.map((c) => `- ${c}`), "");
	}
	if (state.deadEnds.length > 0) {
		lines.push("## Ruled-Out Dead Ends", ...state.deadEnds.map((d) => `- ${d}`), "");
	}
	if (state.nextStep) {
		lines.push("## Next Step", state.nextStep, "");
	}
	return lines.join("\n").trim() + "\n";
}

function boundWorkingState(state: ParsedWorkingState): string {
	let rendered = renderWorkingState(state);
	while (Buffer.byteLength(rendered, "utf8") > MAX_WORKING_STATE_BYTES) {
		if (state.confirmed.length > state.deadEnds.length && state.confirmed.length > 1) {
			state.confirmed.shift();
		} else if (state.deadEnds.length > 1) {
			state.deadEnds.shift();
		} else if (state.confirmed.length > 0) {
			state.confirmed.shift();
		} else if (state.deadEnds.length > 0) {
			state.deadEnds.shift();
		} else {
			break;
		}
		rendered = renderWorkingState(state);
	}
	if (Buffer.byteLength(rendered, "utf8") > MAX_WORKING_STATE_BYTES) {
		let cut = rendered;
		while (Buffer.byteLength(cut, "utf8") > MAX_WORKING_STATE_BYTES - 1) {
			cut = cut.slice(0, Math.max(0, cut.length - 32));
		}
		return cut.trimEnd() + "\n";
	}
	return rendered;
}

export function writeWorkingState(
	cwd: string,
	patch: WorkingStatePatch,
): { path: string; content: string; bytes: number } {
	ensurePiGitignore(cwd);
	const existingRaw = readWorkingState(cwd);
	const state: ParsedWorkingState = existingRaw
		? parseWorkingState(existingRaw)
		: { goal: "", confirmed: [], deadEnds: [], nextStep: "" };

	if (patch.goal !== undefined) {
		state.goal = patch.goal.replace(/\s+/g, " ").trim();
	}
	state.confirmed = mergeUniqueItems(state.confirmed, patch.confirmed);
	state.deadEnds = mergeUniqueItems(state.deadEnds, patch.dead_ends);
	if (patch.next_step !== undefined) {
		state.nextStep = patch.next_step.replace(/\s+/g, " ").trim();
	}

	const bounded = boundWorkingState(state);
	const filePath = getWorkingStatePath(cwd);
	fs.mkdirSync(path.dirname(filePath), { recursive: true, mode: 0o700 });
	fs.writeFileSync(filePath, bounded, { encoding: "utf8", mode: 0o600 });
	return { path: filePath, content: bounded, bytes: Buffer.byteLength(bounded, "utf8") };
}

const UpdateStateParams = Type.Object({
	goal: Type.Optional(Type.String({ description: "Concise current goal" })),
	confirmed: Type.Optional(Type.Array(Type.String(), { description: "Verified facts with exact paths/symbols" })),
	dead_ends: Type.Optional(Type.Array(Type.String(), { description: "Hypotheses/approaches confirmed not to work" })),
	next_step: Type.Optional(Type.String({ description: "Immediate concrete next action" })),
});

export function registerWorkingStateTool(pi: ExtensionAPI): void {
	pi.registerTool({
		name: "update_state",
		label: "Update Working State",
		description:
			"Update the compact <=2 KB working state ledger (.pi/state.md) with goal, confirmed facts, ruled-out dead ends, and next step. Preserved across compactions and automatically shared with subagents.",
		parameters: UpdateStateParams,
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const unified = await executeUnifiedAiRigTool("update_state", params as Record<string, unknown>, {
				cwd: ctx.cwd,
				baseUrl: ctx.model?.baseUrl,
				headers: ctx.model?.headers,
				signal,
			});
			if (unified.ok) {
				return {
					content: [{ type: "text", text: unified.output }],
					details: unified.metadata ?? {},
				};
			}
			const res = writeWorkingState(ctx.cwd, {
				goal: params.goal,
				confirmed: params.confirmed,
				dead_ends: params.dead_ends,
				next_step: params.next_step,
			});
			return {
				content: [{ type: "text", text: `Updated .pi/state.md (${res.bytes} bytes)\n\n${res.content.trim()}` }],
				details: { path: res.path, bytes: res.bytes },
			};
		},
	});
}
