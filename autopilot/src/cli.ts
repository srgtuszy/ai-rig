import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { loadGoalsConfig } from "./goals.ts";
import { runKnowledgeConsolidation, runToolRlSprintIteration } from "./learning_runner.ts";
import { runAutopilotIteration } from "./loop.ts";
import { runAdvisoryModelScoutScan } from "./model_scout.ts";
import { rollbackToLastKnownGood } from "./promoter.ts";
import { startControlPlaneServer } from "./server.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");

async function main(): Promise<void> {
	const args = process.argv.slice(2);
	const cmd = args[0] || "serve";
	const mockGpu = args.includes("--mock-gpu");
	const portIdx = args.indexOf("--port");
	const port = portIdx >= 0 && args[portIdx + 1] ? Number(args[portIdx + 1]) : 8092;

	const hostIdx = args.indexOf("--host");
	const host =
		(hostIdx >= 0 && args[hostIdx + 1] ? args[hostIdx + 1] : undefined) ||
		process.env.AIRIG_DASHBOARD_HOST ||
		"::";

	if (cmd === "serve") {
		const handle = await startControlPlaneServer({
			repoRoot: REPO_ROOT,
			host,
			port,
			airigBaseUrl: process.env.AIRIG_URL || "http://127.0.0.1:8091",
		});
		console.log(
			`[airig-autopilot] Control Plane & Realtime Dashboard listening on http://127.0.0.1:${handle.port} (bind=${host})`,
		);
		const shutdown = async () => {
			await handle.close();
			process.exit(0);
		};
		process.on("SIGINT", shutdown);
		process.on("SIGTERM", shutdown);
		return;
	}

	if (cmd === "run-once") {
		const out = await runAutopilotIteration({
			repoRoot: REPO_ROOT,
			airigBaseUrl: process.env.AIRIG_URL || "http://127.0.0.1:8091",
			mockGpu,
			onEvent: (ev) => {
				if (ev.message) console.log(ev.message);
			},
		});
		console.log(JSON.stringify(out, null, 2));
		return;
	}

	if (cmd === "scout") {
		const goals = loadGoalsConfig(REPO_ROOT);
		const state = await runAdvisoryModelScoutScan(REPO_ROOT, goals.modelScout.watchedOrgs);
		console.log(
			`[scout] Advisory scan complete (${state.candidates.length} candidates cached in knowledge/model_watch.json)`,
		);
		for (const c of state.candidates.slice(0, 8)) {
			console.log(`  - [${c.recommendationScore}] ${c.modelId}: ${c.rationale}`);
		}
		return;
	}

	if (cmd === "consolidate") {
		const goals = loadGoalsConfig(REPO_ROOT);
		const out = await runKnowledgeConsolidation({
			repoRoot: REPO_ROOT,
			lookbackDays: goals.learning.lookbackDays,
			onEvent: (ev) => {
				if (ev.message) console.log(ev.message);
			},
		});
		console.log(JSON.stringify(out.report, null, 2));
		return;
	}

	if (cmd === "tool-rl") {
		const goals = loadGoalsConfig(REPO_ROOT);
		const now = new Date();
		const dateKey = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
		const out = await runToolRlSprintIteration({
			repoRoot: REPO_ROOT,
			goals,
			dateKey,
			onEvent: (ev) => {
				if (ev.message) console.log(ev.message);
			},
		});
		console.log(JSON.stringify(out, null, 2));
		return;
	}

	if (cmd === "rollback") {
		const out = await rollbackToLastKnownGood();
		console.log(JSON.stringify(out, null, 2));
		process.exit(out.ok ? 0 : 1);
	}

	console.error(`Unknown command '${cmd}'. Expected: serve | run-once [--mock-gpu] | scout | consolidate | tool-rl | rollback`);
	process.exit(1);
}

main().catch((err) => {
	console.error(err);
	process.exit(1);
});
