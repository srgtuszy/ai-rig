import * as fs from "node:fs";
import * as path from "node:path";

export interface KnowledgeSectionHit {
	file: string;
	heading: string;
	lineStart: number;
	lineEnd: number;
	score: number;
	excerpt: string;
}

export interface ExperimentRecord {
	id: string;
	timestamp: string;
	commit: string;
	model: string;
	category: string;
	stage?: "bootstrap_compile" | "correctness_fix" | "latency_refine";
	value_score?: number;
	applicability_tags?: string[];
	hypothesis: string;
	files_changed: string[];
	verdict: string;
	metrics?: Record<string, unknown>;
	lesson: string;
}

export interface KnowledgeSearchResult {
	query: string;
	priorExperiments: ExperimentRecord[];
	rejectedWarnings: ExperimentRecord[];
	playbookSections: KnowledgeSectionHit[];
}

interface RawSection {
	file: string;
	heading: string;
	lineStart: number;
	lineEnd: number;
	text: string;
}

function tokenizeQuery(q: string): string[] {
	return Array.from(
		new Set(
			q
				.toLowerCase()
				.split(/[^a-z0-9_]+/g)
				.filter((t) => t.length >= 2),
		),
	);
}

function loadMarkdownSections(knowledgeDir: string, repoRoot: string): RawSection[] {
	if (!fs.existsSync(knowledgeDir)) return [];
	const sections: RawSection[] = [];
	const files = fs
		.readdirSync(knowledgeDir)
		.filter((f) => f.endsWith(".md"))
		.sort();

	for (const fname of files) {
		const full = path.join(knowledgeDir, fname);
		const rel = path.relative(repoRoot, full);
		const lines = fs.readFileSync(full, "utf8").split("\n");
		let curHeading = fname;
		let curStart = 1;
		let buf: string[] = [];

		const flush = (endLine: number) => {
			if (buf.length > 0) {
				sections.push({
					file: rel,
					heading: curHeading,
					lineStart: curStart,
					lineEnd: endLine,
					text: buf.join("\n").trim(),
				});
			}
		};

		for (let i = 0; i < lines.length; i++) {
			const m = lines[i].match(/^(#{1,3})\s+(.+)/);
			if (m && i > 0) {
				flush(i);
				curHeading = m[2].trim();
				curStart = i + 1;
				buf = [lines[i]];
			} else {
				if (i === 0 && m) curHeading = m[2].trim();
				buf.push(lines[i]);
			}
		}
		flush(lines.length);
	}
	return sections;
}

export function loadExperimentHistory(repoRoot: string): ExperimentRecord[] {
	const expFile = path.join(repoRoot, "knowledge", "experiments.jsonl");
	if (!fs.existsSync(expFile)) return [];
	const records: ExperimentRecord[] = [];
	for (const line of fs.readFileSync(expFile, "utf8").split("\n")) {
		const trimmed = line.trim();
		if (!trimmed) continue;
		try {
			records.push(JSON.parse(trimmed) as ExperimentRecord);
		} catch {
			// skip malformed line
		}
	}
	return records;
}

export function appendExperimentRecord(repoRoot: string, record: ExperimentRecord): void {
	const expFile = path.join(repoRoot, "knowledge", "experiments.jsonl");
	fs.mkdirSync(path.dirname(expFile), { recursive: true });
	fs.appendFileSync(expFile, `${JSON.stringify(record)}\n`, "utf8");
}

export function searchRigKnowledge(
	repoRoot: string,
	query: string,
	maxSections = 6,
): KnowledgeSearchResult {
	const knowledgeDir = path.join(repoRoot, "knowledge");
	const terms = tokenizeQuery(query);
	const sections = loadMarkdownSections(knowledgeDir, repoRoot);
	const experiments = loadExperimentHistory(repoRoot);

	const scoredSections: KnowledgeSectionHit[] = [];
	for (const sec of sections) {
		const hay = `${sec.file} ${sec.heading}\n${sec.text}`.toLowerCase();
		const headingLow = sec.heading.toLowerCase();
		let score = 0;
		for (const t of terms) {
			if (headingLow.includes(t)) score += 6;
			let pos = 0;
			let hits = 0;
			while ((pos = hay.indexOf(t, pos)) !== -1 && hits < 8) {
				hits++;
				pos += t.length;
			}
			score += hits * 1.5;
		}
		if (score > 0 || terms.length === 0) {
			scoredSections.push({
				file: sec.file,
				heading: sec.heading,
				lineStart: sec.lineStart,
				lineEnd: sec.lineEnd,
				score: Number(score.toFixed(2)),
				excerpt: sec.text.length > 1600 ? `${sec.text.slice(0, 1600)}\n...(truncated)` : sec.text,
			});
		}
	}
	scoredSections.sort((a, b) => b.score - a.score);

	const matchedExps: Array<{ score: number; exp: ExperimentRecord }> = [];
	for (const exp of experiments) {
		const tagsStr = (exp.applicability_tags ?? []).join(" ");
		const hay = `${exp.category} ${exp.stage ?? ""} ${tagsStr} ${exp.hypothesis} ${exp.lesson} ${exp.files_changed.join(" ")}`.toLowerCase();
		let score = 0;
		for (const t of terms) {
			if (hay.includes(t)) score += 4;
			if (tagsStr.toLowerCase().includes(t)) score += 3;
		}
		// EvoKernel Value-Driven Q-weighting: prioritize high-gain winners and high-severity traps
		const valBoost = typeof exp.value_score === "number" ? Math.min(8, Math.abs(exp.value_score)) : 0;
		if (score > 0 || terms.length === 0) {
			matchedExps.push({ score: score + valBoost, exp });
		}
	}
	matchedExps.sort((a, b) => b.score - a.score);

	const rejectedWarnings = experiments.filter((e) => e.verdict.startsWith("REJECTED"));
	const relevantRejected = matchedExps
		.map((x) => x.exp)
		.filter((e) => e.verdict.startsWith("REJECTED"));

	return {
		query,
		priorExperiments: matchedExps.slice(0, 6).map((x) => x.exp),
		rejectedWarnings: relevantRejected.length > 0 ? relevantRejected : rejectedWarnings.slice(0, 4),
		playbookSections: scoredSections.slice(0, maxSections),
	};
}
