use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeSectionHit {
    pub file: String,
    pub heading: String,
    pub line_start: usize,
    pub line_end: usize,
    pub score: f64,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentRecord {
    pub id: String,
    pub timestamp: String,
    pub commit: String,
    pub model: String,
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability_tags: Option<Vec<String>>,
    pub hypothesis: String,
    #[serde(default)]
    pub files_changed: Vec<String>,
    pub verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Value>,
    pub lesson: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeSearchResult {
    pub query: String,
    pub prior_experiments: Vec<ExperimentRecord>,
    pub rejected_warnings: Vec<ExperimentRecord>,
    pub playbook_sections: Vec<KnowledgeSectionHit>,
}

struct RawSection {
    file: String,
    heading: String,
    line_start: usize,
    line_end: usize,
    text: String,
}

fn tokenize_query(q: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in q.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            let tok = std::mem::take(&mut cur);
            if tok.len() >= 2 && seen.insert(tok.clone()) {
                out.push(tok);
            }
        }
    }
    if cur.len() >= 2 && seen.insert(cur.clone()) {
        out.push(cur);
    }
    out
}

fn parse_markdown_heading(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=3).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if rest.starts_with(char::is_whitespace) {
            return Some(rest.trim());
        }
    }
    None
}

fn load_markdown_sections(knowledge_dir: &Path, repo_root: &Path) -> Vec<RawSection> {
    let Ok(rd) = fs::read_dir(knowledge_dir) else {
        return Vec::new();
    };
    let mut files: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|f| f.ends_with(".md"))
        .collect();
    files.sort();

    let mut sections = Vec::new();
    for fname in files {
        let full = knowledge_dir.join(&fname);
        let rel = full
            .strip_prefix(repo_root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| format!("knowledge/{fname}"));
        let Ok(raw) = fs::read_to_string(&full) else {
            continue;
        };
        let lines: Vec<&str> = raw.split('\n').collect();
        let mut cur_heading = fname.clone();
        let mut cur_start = 1usize;
        let mut buf: Vec<&str> = Vec::new();

        for (i, &ln) in lines.iter().enumerate() {
            if let Some(h) = parse_markdown_heading(ln) {
                if i > 0 {
                    if !buf.is_empty() {
                        sections.push(RawSection {
                            file: rel.clone(),
                            heading: cur_heading,
                            line_start: cur_start,
                            line_end: i,
                            text: buf.join("\n").trim().to_owned(),
                        });
                    }
                    cur_heading = h.to_owned();
                    cur_start = i + 1;
                    buf = vec![ln];
                } else {
                    cur_heading = h.to_owned();
                    buf.push(ln);
                }
            } else {
                buf.push(ln);
            }
        }
        if !buf.is_empty() {
            sections.push(RawSection {
                file: rel,
                heading: cur_heading,
                line_start: cur_start,
                line_end: lines.len(),
                text: buf.join("\n").trim().to_owned(),
            });
        }
    }
    sections
}

pub fn load_experiment_history(repo_root: &Path) -> Vec<ExperimentRecord> {
    let exp_file = repo_root.join("knowledge/experiments.jsonl");
    let Ok(raw) = fs::read_to_string(exp_file) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<ExperimentRecord>(trimmed) {
            records.push(rec);
        }
    }
    records
}

pub fn append_experiment_record(repo_root: &Path, record: &ExperimentRecord) -> Result<(), String> {
    let exp_file = repo_root.join("knowledge/experiments.jsonl");
    if let Some(parent) = exp_file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create knowledge dir: {e}"))?;
    }
    let line = serde_json::to_string(record).map_err(|e| format!("serialize record: {e}"))?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&exp_file)
        .map_err(|e| format!("open {}: {e}", exp_file.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("append {}: {e}", exp_file.display()))
}

pub fn search_rig_knowledge(
    repo_root: &Path,
    query: &str,
    max_sections: usize,
) -> KnowledgeSearchResult {
    let knowledge_dir = repo_root.join("knowledge");
    let terms = tokenize_query(query);
    let sections = load_markdown_sections(&knowledge_dir, repo_root);
    let experiments = load_experiment_history(repo_root);

    let mut scored_sections: Vec<KnowledgeSectionHit> = Vec::new();
    for sec in sections {
        let hay = format!("{} {}\n{}", sec.file, sec.heading, sec.text).to_ascii_lowercase();
        let heading_low = sec.heading.to_ascii_lowercase();
        let mut score = 0.0f64;
        for t in &terms {
            if heading_low.contains(t.as_str()) {
                score += 6.0;
            }
            let mut pos = 0usize;
            let mut hits = 0usize;
            while let Some(rel) = hay[pos..].find(t.as_str()) {
                hits += 1;
                pos += rel + t.len();
                if hits >= 8 {
                    break;
                }
            }
            score += (hits as f64) * 1.5;
        }
        if score > 0.0 || terms.is_empty() {
            let excerpt = if sec.text.chars().count() > 1600 {
                let s: String = sec.text.chars().take(1600).collect();
                format!("{s}\n...(truncated)")
            } else {
                sec.text
            };
            scored_sections.push(KnowledgeSectionHit {
                file: sec.file,
                heading: sec.heading,
                line_start: sec.line_start,
                line_end: sec.line_end,
                score: (score * 100.0).round() / 100.0,
                excerpt,
            });
        }
    }
    scored_sections.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut matched_exps: Vec<(f64, ExperimentRecord)> = Vec::new();
    for exp in &experiments {
        let tags_str = exp
            .applicability_tags
            .as_ref()
            .map(|v| v.join(" "))
            .unwrap_or_default();
        let tags_low = tags_str.to_ascii_lowercase();
        let hay = format!(
            "{} {} {} {} {} {}",
            exp.category,
            exp.stage.as_deref().unwrap_or(""),
            tags_str,
            exp.hypothesis,
            exp.lesson,
            exp.files_changed.join(" ")
        )
        .to_ascii_lowercase();
        let mut score = 0.0f64;
        for t in &terms {
            if hay.contains(t.as_str()) {
                score += 4.0;
            }
            if tags_low.contains(t.as_str()) {
                score += 3.0;
            }
        }
        let val_boost = exp.value_score.map(|v| v.abs().min(8.0)).unwrap_or(0.0);
        if score > 0.0 || terms.is_empty() {
            matched_exps.push((score + val_boost, exp.clone()));
        }
    }
    matched_exps.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let rejected_all: Vec<ExperimentRecord> = experiments
        .iter()
        .filter(|e| e.verdict.starts_with("REJECTED"))
        .cloned()
        .collect();
    let relevant_rejected: Vec<ExperimentRecord> = matched_exps
        .iter()
        .map(|(_, e)| e)
        .filter(|e| e.verdict.starts_with("REJECTED"))
        .cloned()
        .collect();

    KnowledgeSearchResult {
        query: query.to_owned(),
        prior_experiments: matched_exps.into_iter().take(6).map(|(_, e)| e).collect(),
        rejected_warnings: if !relevant_rejected.is_empty() {
            relevant_rejected
        } else {
            rejected_all.into_iter().take(4).collect()
        },
        playbook_sections: scored_sections.into_iter().take(max_sections).collect(),
    }
}
