use crate::ast_engine::{
    AstSymbol, ResolvedCallEdge, analyze_file_with_tree_sitter, build_project_ast_graph,
    format_call_graph_report, inspect_file_ast_tree, query_project_call_graph,
};
use crate::hsaco::{HsacoKernelMetrics, InspectHsacoOptions, inspect_hsaco};
use crate::knowledge::search_rig_knowledge;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolEntry {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub file: String,
    pub line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<usize>,
    pub signature: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub callee_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpsWrapperMethod {
    pub method: String,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HipDefLocation {
    pub file: String,
    pub line: usize,
    pub kind: String,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RustCallSite {
    pub file: String,
    pub line: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HipKernelBridgeEntry {
    pub hip_kernel_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ops_field_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ops_load_line: Option<usize>,
    pub ops_wrapper_methods: Vec<OpsWrapperMethod>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hip_definition: Option<HipDefLocation>,
    pub rust_engine_call_sites: Vec<RustCallSite>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hsaco: Option<HsacoKernelMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExploredSymbolBlock {
    pub symbol: SymbolEntry,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ast_end_line: Option<usize>,
    pub snippet: String,
    pub ast_callers: Vec<ResolvedCallEdge>,
    pub ast_callees: Vec<ResolvedCallEdge>,
    pub external_callees: Vec<String>,
    pub references: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExploreReport {
    pub project_root: String,
    pub engine: String,
    pub languages_indexed: BTreeMap<String, usize>,
    pub query: String,
    pub terms: Vec<String>,
    pub definitions: Vec<ExploredSymbolBlock>,
    pub hip_bridges: Vec<HipKernelBridgeEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_matches: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OutlinedSymbolEntry {
    #[serde(flatten)]
    pub entry: SymbolEntry,
    pub callees: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OutlineReport {
    pub language: String,
    pub has_syntax_error: bool,
    pub symbols: Vec<OutlinedSymbolEntry>,
}

pub fn resolve_project_root(start_dir: &Path) -> PathBuf {
    let mut cur = fs::canonicalize(start_dir).unwrap_or_else(|_| start_dir.to_path_buf());
    loop {
        if cur.join(".git").exists() {
            return cur;
        }
        if !cur.pop() {
            return fs::canonicalize(start_dir).unwrap_or_else(|_| start_dir.to_path_buf());
        }
    }
}

fn ast_symbol_to_entry(s: &AstSymbol) -> SymbolEntry {
    SymbolEntry {
        name: s.name.clone(),
        qualified_name: Some(s.qualified_name.clone()),
        scope: s.scope.clone(),
        kind: s.kind.clone(),
        language: Some(s.language.clone()),
        file: s.file.clone(),
        line: s.line,
        end_line: Some(s.end_line),
        signature: s.signature.clone(),
        callee_count: Some(s.calls.len()),
    }
}

fn read_numbered_snippet(
    repo_root: &Path,
    rel_file: &str,
    start_line: usize,
    end_line_inclusive: usize,
) -> (usize, usize, String) {
    let full = repo_root.join(rel_file);
    let Ok(raw) = fs::read_to_string(full) else {
        return (start_line, start_line, String::new());
    };
    let lines: Vec<&str> = raw.split('\n').collect();
    if lines.is_empty() {
        return (1, 1, String::new());
    }
    let s = start_line.max(1).min(lines.len());
    let e = end_line_inclusive.max(s).min(lines.len());
    let snippet = lines[s - 1..e]
        .iter()
        .enumerate()
        .map(|(idx, ln)| format!("{:>5} | {ln}", s + idx))
        .collect::<Vec<_>>()
        .join("\n");
    (s, e, snippet)
}

pub fn rg_search(
    repo_root: &Path,
    pattern: &str,
    glob: Option<&str>,
    max_matches: usize,
) -> String {
    let cap = max_matches.max(1);
    let mut cmd = Command::new("rg");
    cmd.arg("-n")
        .arg("--no-heading")
        .arg("--color=never")
        .arg("-m")
        .arg(cap.to_string());
    if let Some(g) = glob.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.arg("-g").arg(g);
    }
    cmd.arg(pattern).arg(".").current_dir(repo_root);
    match cmd.output() {
        Ok(out) => {
            let txt = String::from_utf8_lossy(&out.stdout);
            let lines: Vec<&str> = txt.lines().take(cap).collect();
            if lines.is_empty() {
                "(no matches)".into()
            } else {
                lines.join("\n")
            }
        }
        Err(_) => "(no matches)".into(),
    }
}

fn find_symbol_references(
    repo_root: &Path,
    sym_name: &str,
    sym_file: &str,
    sym_line: usize,
    max_refs: usize,
) -> Vec<String> {
    if sym_name.len() < 3
        || !sym_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Vec::new();
    }
    let raw = rg_search(repo_root, &format!(r"\b{sym_name}\b"), None, max_refs + 6);
    if raw == "(no matches)" {
        return Vec::new();
    }
    let def_prefix = format!("{sym_file}:{sym_line}:");
    let mut out = Vec::new();
    for line in raw.lines() {
        let clean = line.strip_prefix("./").unwrap_or(line);
        if clean.starts_with(&def_prefix) {
            continue;
        }
        out.push(clean.to_owned());
        if out.len() >= max_refs {
            break;
        }
    }
    out
}

fn is_stop_word(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "into"
            | "where"
            | "what"
            | "when"
            | "how"
            | "does"
            | "that"
            | "this"
            | "call"
            | "calls"
            | "path"
            | "paths"
            | "between"
            | "function"
            | "struct"
            | "class"
            | "file"
            | "code"
    )
}

pub fn outline_file_ast(repo_root: &Path, rel_file: &str) -> OutlineReport {
    if let Some(parsed) = analyze_file_with_tree_sitter(repo_root, rel_file, None) {
        let symbols = parsed
            .symbols
            .iter()
            .map(|s| {
                let mut seen = HashSet::new();
                let mut callees = Vec::new();
                for c in &s.calls {
                    let fmt = match &c.qualifier {
                        Some(q) => format!("{q}.{}", c.callee),
                        None => c.callee.clone(),
                    };
                    if seen.insert(fmt.clone()) {
                        callees.push(fmt);
                        if callees.len() >= 25 {
                            break;
                        }
                    }
                }
                OutlinedSymbolEntry {
                    entry: ast_symbol_to_entry(s),
                    callees,
                }
            })
            .collect();
        OutlineReport {
            language: parsed.language,
            has_syntax_error: parsed.has_syntax_error,
            symbols,
        }
    } else {
        OutlineReport {
            language: Path::new(rel_file)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("unknown")
                .to_owned(),
            has_syntax_error: false,
            symbols: Vec::new(),
        }
    }
}

pub fn search_symbols_ast(
    start_dir: &Path,
    query: &str,
    file_filter: Option<&str>,
    limit: usize,
) -> (String, BTreeMap<String, usize>, Vec<SymbolEntry>) {
    let project_root = resolve_project_root(start_dir);
    let graph = build_project_ast_graph(&project_root, file_filter, 4000);
    let q = query.trim().to_ascii_lowercase();
    let terms: Vec<String> = q
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '|'))
        .map(str::trim)
        .filter(|t| t.len() >= 2)
        .map(str::to_owned)
        .collect();
    let cap = limit.max(1);

    let mut scored: Vec<(i32, &AstSymbol)> = Vec::new();
    for sym in &graph.symbols {
        let n_low = sym.name.to_ascii_lowercase();
        let q_low = sym.qualified_name.to_ascii_lowercase();
        let sig_low = sym.signature.to_ascii_lowercase();
        let mut score = if q.is_empty() {
            10
        } else if n_low == q || q_low == q {
            140
        } else if q_low.ends_with(&format!("::{q}")) || q_low.ends_with(&format!(".{q}")) {
            125
        } else if n_low.starts_with(&q) {
            90
        } else if n_low.contains(&q) || q_low.contains(&q) {
            65
        } else if sig_low.contains(&q) {
            30
        } else {
            0
        };

        for term in &terms {
            if &n_low == term {
                score = score.max(120);
            } else if n_low.starts_with(term) {
                score = score.max(85);
            } else if n_low.contains(term) || q_low.contains(term) {
                score += 35;
            } else if sig_low.contains(term) {
                score += 12;
            }
        }
        if score > 0 {
            if sym.kind == "hip_global" {
                score += 12;
            } else if sym.kind == "fn" || sym.kind == "method" {
                score += 6;
            }
            scored.push((score, sym));
        }
    }

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.file.cmp(&b.1.file))
            .then_with(|| a.1.line.cmp(&b.1.line))
    });

    let entries = scored
        .into_iter()
        .take(cap)
        .map(|(_, s)| ast_symbol_to_entry(s))
        .collect();
    (graph.project_root, graph.languages, entries)
}

pub fn bridge_hip_kernels(
    repo_root: &Path,
    query: &str,
    include_hsaco: bool,
    limit: usize,
) -> Vec<HipKernelBridgeEntry> {
    let ops_rel = "crates/airig-hip/src/ops.rs";
    let hip_rel = "crates/airig-hip/kernels/gfx1201_ops.hip";
    let ops_full = repo_root.join(ops_rel);
    let hip_full = repo_root.join(hip_rel);
    let (Ok(ops_raw), Ok(hip_raw)) = (fs::read_to_string(&ops_full), fs::read_to_string(&hip_full))
    else {
        return Vec::new();
    };

    let ops_lines: Vec<&str> = ops_raw.split('\n').collect();
    let hip_lines: Vec<&str> = hip_raw.split('\n').collect();

    let re_load = Regex::new(r#"([A-Za-z0-9_]+)\s*:\s*ctx\s*\.\s*function\(\s*"([^"]+)"\s*\)"#)
        .unwrap();
    let re_pub_fn = Regex::new(r"^\s*pub\s+fn\s+([A-Za-z0-9_]+)").unwrap();
    let re_self_fld = Regex::new(r"self\.([A-Za-z0-9_]+)").unwrap();
    let re_hip_glob = Regex::new(
        r#"extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z0-9_]+)\s*\("#,
    )
    .unwrap();

    let mut field_to_kernel: HashMap<String, (String, usize)> = HashMap::new();
    let mut kernel_to_field: HashMap<String, (String, usize)> = HashMap::new();

    for i in 0..ops_lines.len() {
        if let Some(c) = re_load.captures(ops_lines[i]) {
            field_to_kernel.insert(c[1].to_owned(), (c[2].to_owned(), i + 1));
            kernel_to_field.insert(c[2].to_owned(), (c[1].to_owned(), i + 1));
        } else if i + 1 < ops_lines.len() {
            let joined = format!("{} {}", ops_lines[i], ops_lines[i + 1]);
            if let Some(c) = re_load.captures(&joined) {
                field_to_kernel.insert(c[1].to_owned(), (c[2].to_owned(), i + 1));
                kernel_to_field.insert(c[2].to_owned(), (c[1].to_owned(), i + 1));
            }
        }
    }

    let mut field_to_wrappers: HashMap<String, Vec<OpsWrapperMethod>> = HashMap::new();
    let mut current_method: Option<OpsWrapperMethod> = None;
    for (i, &line) in ops_lines.iter().enumerate() {
        if let Some(c) = re_pub_fn.captures(line) {
            current_method = Some(OpsWrapperMethod {
                method: c[1].to_owned(),
                line: i + 1,
            });
        }
        if let Some(ref cm) = current_method {
            for c in re_self_fld.captures_iter(line) {
                let fld = &c[1];
                if field_to_kernel.contains_key(fld) {
                    let list = field_to_wrappers.entry(fld.to_owned()).or_default();
                    if !list.iter().any(|w| w.method == cm.method) {
                        list.push(cm.clone());
                    }
                }
            }
        }
    }

    let mut hip_defs: HashMap<String, HipDefLocation> = HashMap::new();
    for (i, &raw) in hip_lines.iter().enumerate() {
        let trimmed = raw.trim();
        if let Some(c) = re_hip_glob.captures(trimmed) {
            hip_defs.insert(
                c[1].to_owned(),
                HipDefLocation {
                    file: hip_rel.into(),
                    line: i + 1,
                    kind: "extern_c_global".into(),
                    signature: trimmed.chars().take(160).collect(),
                },
            );
            continue;
        }
        for k_name in kernel_to_field.keys() {
            if !hip_defs.contains_key(k_name) && trimmed.contains(k_name.as_str()) {
                hip_defs.insert(
                    k_name.clone(),
                    HipDefLocation {
                        file: hip_rel.into(),
                        line: i + 1,
                        kind: "macro_or_alias".into(),
                        signature: trimmed.chars().take(160).collect(),
                    },
                );
            }
        }
    }

    let mut hsaco_map: HashMap<String, HsacoKernelMetrics> = HashMap::new();
    if include_hsaco
        && let Ok(rep) = inspect_hsaco(InspectHsacoOptions::new(repo_root))
    {
        for km in rep.kernels {
            hsaco_map.insert(km.name.clone(), km);
        }
    }

    let q = query.trim().to_ascii_lowercase();
    let mut all_names: BTreeSet<String> = BTreeSet::new();
    all_names.extend(kernel_to_field.keys().cloned());
    all_names.extend(hip_defs.keys().cloned());
    all_names.extend(hsaco_map.keys().cloned());

    let mut matched = Vec::new();
    for k_name in all_names {
        let fld = kernel_to_field.get(&k_name).map(|(f, _)| f.as_str());
        let wrappers = fld
            .and_then(|f| field_to_wrappers.get(f))
            .cloned()
            .unwrap_or_default();
        let hay = format!(
            "{} {} {}",
            k_name,
            fld.unwrap_or(""),
            wrappers
                .iter()
                .map(|w| w.method.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        )
        .to_ascii_lowercase();
        if q.is_empty() || hay.contains(&q) {
            matched.push(k_name);
            if matched.len() >= limit.max(1) {
                break;
            }
        }
    }

    let model_dir = repo_root.join("crates/airig-models/src");
    let mut model_files: Vec<(String, String)> = Vec::new();
    if let Ok(rd) = fs::read_dir(&model_dir) {
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Some(fname) = p.file_name().and_then(|n| n.to_str())
                && let Ok(txt) = fs::read_to_string(&p)
            {
                model_files.push((format!("crates/airig-models/src/{fname}"), txt));
            }
        }
    }

    matched
        .into_iter()
        .map(|k_name| {
            let fld_info = kernel_to_field.get(&k_name);
            let wrappers = fld_info
                .and_then(|(f, _)| field_to_wrappers.get(f))
                .cloned()
                .unwrap_or_default();
            let mut call_sites = Vec::new();
            if !wrappers.is_empty() {
                let pat = format!(
                    r"\.(?:{})\s*\(",
                    wrappers
                        .iter()
                        .map(|w| regex::escape(&w.method))
                        .collect::<Vec<_>>()
                        .join("|")
                );
                if let Ok(re_call) = Regex::new(&pat) {
                    'outer: for (rel, content) in &model_files {
                        for (i, ln) in content.lines().enumerate() {
                            if re_call.is_match(ln) {
                                call_sites.push(RustCallSite {
                                    file: rel.clone(),
                                    line: i + 1,
                                    snippet: ln.trim().chars().take(140).collect(),
                                });
                                if call_sites.len() >= 12 {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
            HipKernelBridgeEntry {
                ops_field_name: fld_info.map(|(f, _)| f.clone()),
                ops_load_line: fld_info.map(|(_, l)| *l),
                ops_wrapper_methods: wrappers,
                hip_definition: hip_defs.get(&k_name).cloned(),
                rust_engine_call_sites: call_sites,
                hsaco: hsaco_map.get(&k_name).cloned(),
                hip_kernel_name: k_name,
            }
        })
        .collect()
}

pub fn explore_symbols_ast(
    start_dir: &Path,
    query: &str,
    file_filter: Option<&str>,
    max_symbols: Option<usize>,
    max_lines_per_symbol: Option<usize>,
) -> ExploreReport {
    let project_root = resolve_project_root(start_dir);
    let cap_syms = max_symbols.unwrap_or(5).clamp(1, 10);
    let cap_lines = max_lines_per_symbol.unwrap_or(42).clamp(14, 90);

    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            let tok = std::mem::take(&mut cur);
            if tok.len() >= 2 && !is_stop_word(&tok.to_ascii_lowercase()) {
                terms.push(tok);
            }
        }
    }
    if cur.len() >= 2 && !is_stop_word(&cur.to_ascii_lowercase()) {
        terms.push(cur);
    }

    let graph = build_project_ast_graph(&project_root, file_filter, 4000);
    let q = if terms.is_empty() {
        query.trim().to_ascii_lowercase()
    } else {
        terms.join(" ").to_ascii_lowercase()
    };

    let mut scored: Vec<(i32, &AstSymbol)> = Vec::new();
    for sym in &graph.symbols {
        let n_low = sym.name.to_ascii_lowercase();
        let q_low = sym.qualified_name.to_ascii_lowercase();
        let mut score = if n_low == q || q_low == q { 150 } else { 0 };
        for term in &terms {
            let t_low = term.to_ascii_lowercase();
            if n_low == t_low || q_low == t_low {
                score += 120;
            } else if q_low.ends_with(&format!("::{t_low}"))
                || q_low.ends_with(&format!(".{t_low}"))
            {
                score += 105;
            } else if n_low.starts_with(&t_low) {
                score += 70;
            } else if n_low.contains(&t_low) || q_low.contains(&t_low) {
                score += 40;
            }
        }
        if score > 0 {
            if sym.kind == "hip_global" {
                score += 12;
            } else if sym.kind == "fn" || sym.kind == "method" {
                score += 8;
            }
            scored.push((score, sym));
        }
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.file.cmp(&b.1.file))
            .then_with(|| a.1.line.cmp(&b.1.line))
    });

    let mut picked: Vec<&AstSymbol> = Vec::new();
    let mut seen_loc = HashSet::new();
    let mut seen_names: HashMap<&str, usize> = HashMap::new();
    for (_, sym) in scored {
        let loc = format!("{}:{}", sym.file, sym.line);
        if !seen_loc.insert(loc) {
            continue;
        }
        let cnt = seen_names.entry(sym.name.as_str()).or_insert(0);
        if *cnt >= 2 && picked.len() < cap_syms {
            continue;
        }
        *cnt += 1;
        picked.push(sym);
        if picked.len() >= cap_syms {
            break;
        }
    }

    let definitions: Vec<ExploredSymbolBlock> = picked
        .into_iter()
        .map(|sym| {
            let target_end = sym.end_line.min(sym.line + cap_lines - 1);
            let (s_ln, e_ln, snippet) =
                read_numbered_snippet(&project_root, &sym.file, sym.line, target_end);
            let ast_callers: Vec<ResolvedCallEdge> = graph
                .incoming
                .get(&sym.id)
                .map(|v| v.iter().take(10).cloned().collect())
                .unwrap_or_default();
            let ast_callees: Vec<ResolvedCallEdge> = graph
                .outgoing
                .get(&sym.id)
                .map(|v| v.iter().take(12).cloned().collect())
                .unwrap_or_default();
            let mut external_callees = Vec::new();
            if let Some(ext_raw) = graph.external_calls.get(&sym.id) {
                let mut seen = HashSet::new();
                for c in ext_raw {
                    let fmt = match &c.qualifier {
                        Some(qf) => format!("{qf}.{}", c.callee),
                        None => c.callee.clone(),
                    };
                    if seen.insert(fmt.clone()) {
                        external_callees.push(fmt);
                        if external_callees.len() >= 12 {
                            break;
                        }
                    }
                }
            }
            let caller_line_keys: HashSet<String> = ast_callers
                .iter()
                .map(|e| format!("{}:{}:", e.caller_file, e.call_line))
                .collect();
            let references: Vec<String> =
                find_symbol_references(&project_root, &sym.name, &sym.file, sym.line, 10)
                    .into_iter()
                    .filter(|r| !caller_line_keys.iter().any(|k| r.starts_with(k)))
                    .take(6)
                    .collect();

            ExploredSymbolBlock {
                symbol: ast_symbol_to_entry(sym),
                start_line: s_ln,
                end_line: e_ln,
                ast_end_line: Some(sym.end_line),
                snippet,
                ast_callers,
                ast_callees,
                external_callees,
                references,
            }
        })
        .collect();

    let mut hip_bridges = Vec::new();
    if project_root.join("crates/airig-hip/src/ops.rs").is_file() {
        for term in terms.iter().take(3) {
            for entry in bridge_hip_kernels(&project_root, term, true, 3) {
                if !hip_bridges
                    .iter()
                    .any(|x: &HipKernelBridgeEntry| x.hip_kernel_name == entry.hip_kernel_name)
                {
                    hip_bridges.push(entry);
                }
            }
            if hip_bridges.len() >= 4 {
                break;
            }
        }
        hip_bridges.truncate(4);
    }

    let fallback_matches = if definitions.is_empty() && !terms.is_empty() {
        Some(rg_search(&project_root, &terms[0], file_filter, 25))
    } else {
        None
    };

    ExploreReport {
        project_root: graph.project_root,
        engine: "tree-sitter-ast".into(),
        languages_indexed: graph.languages,
        query: query.to_owned(),
        terms,
        definitions,
        hip_bridges,
        fallback_matches,
    }
}

pub fn format_explore_report(rep: &ExploreReport) -> String {
    let lang_summary = rep
        .languages_indexed
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ");
    let hdr_langs = if lang_summary.is_empty() {
        String::new()
    } else {
        format!(" [{lang_summary}]")
    };
    let mut lines = vec![
        format!("# Code Intel AST Explore — {}{hdr_langs}", rep.project_root),
        format!("Query: {}", rep.query),
    ];

    if rep.definitions.is_empty() {
        lines.push(String::new());
        lines.push("No matching AST symbol definitions found.".into());
        if let Some(ref fb) = rep.fallback_matches {
            lines.push(String::new());
            lines.push("## Text Matches (`rg`)".into());
            lines.push(fb.clone());
        }
        return lines.join("\n");
    }

    for def in &rep.definitions {
        let q_name = def
            .symbol
            .qualified_name
            .as_deref()
            .unwrap_or(&def.symbol.name);
        let lang_tag = def
            .symbol
            .language
            .as_deref()
            .map(|l| format!(", {l}"))
            .unwrap_or_default();
        let trunc_note = match def.ast_end_line {
            Some(ae) if ae > def.end_line => format!(" (AST body ends at L{ae})"),
            _ => String::new(),
        };
        lines.push(String::new());
        lines.push(format!(
            "## [{}{lang_tag}] `{q_name}` — {}:{}-{}{trunc_note}",
            def.symbol.kind, def.symbol.file, def.start_line, def.end_line
        ));
        lines.push(def.snippet.clone());

        if !def.ast_callers.is_empty() {
            lines.push("AST Callers (enclosing functions):".into());
            for c in &def.ast_callers {
                lines.push(format!(
                    "  <- `{}` ({}:{}) [calls at L{}]",
                    c.caller_name, c.caller_file, c.caller_line, c.call_line
                ));
            }
        }
        if !def.ast_callees.is_empty() {
            lines.push("AST Callees (in-repo definitions):".into());
            for c in &def.ast_callees {
                lines.push(format!(
                    "  -> `{}` ({}:{}) [called at L{}]",
                    c.callee_name, c.callee_file, c.callee_line, c.call_line
                ));
            }
        }
        if !def.external_callees.is_empty() {
            lines.push(format!(
                "External Callees: {}",
                def.external_callees.join(", ")
            ));
        }
        if !def.references.is_empty() {
            lines.push("Other References:".into());
            for r in &def.references {
                lines.push(format!("  - {r}"));
            }
        }
    }

    if !rep.hip_bridges.is_empty() {
        lines.push(String::new());
        lines.push("## Rust <-> HIP <-> HSACO Bridges".into());
        if let Ok(j) = serde_json::to_string_pretty(&rep.hip_bridges) {
            lines.push(j);
        }
    }
    lines.join("\n")
}

#[derive(Debug, Clone, Default)]
pub struct CodeIntelParams {
    pub action: String,
    pub query: String,
    pub project_path: Option<PathBuf>,
    pub to_symbol: Option<String>,
    pub direction: Option<String>,
    pub depth: Option<usize>,
    pub lines: Option<String>,
    pub file_filter: Option<String>,
    pub max_symbols: Option<usize>,
}

fn parse_line_range(spec: Option<&str>) -> (Option<usize>, Option<usize>) {
    let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, None);
    };
    let nums: Vec<usize> = s
        .split(|c: char| !c.is_ascii_digit())
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<usize>().ok())
        .collect();
    match nums.as_slice() {
        [start] => (Some(*start), Some(*start + 60)),
        [start, end, ..] => (Some(*start), Some(*end)),
        [] => (None, None),
    }
}

pub fn run_code_intel_action(params: &CodeIntelParams) -> Result<String, String> {
    let raw_action = if params.action.trim().is_empty() {
        "explore"
    } else {
        params.action.trim()
    };
    let action = raw_action.replace('-', "_");
    let start_dir = params
        .project_path
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let project_root = resolve_project_root(&start_dir);
    let target = params.query.trim();

    match action.as_str() {
        "explore" => {
            let rep = explore_symbols_ast(
                &project_root,
                target,
                params.file_filter.as_deref(),
                params.max_symbols,
                None,
            );
            Ok(format_explore_report(&rep))
        }
        "call_graph" => {
            let dir = params.direction.as_deref().unwrap_or("both");
            let cg = query_project_call_graph(
                &project_root,
                target,
                params.to_symbol.as_deref(),
                params.depth.unwrap_or(2),
                dir,
                params.file_filter.as_deref(),
                params.max_symbols.unwrap_or(3),
            );
            Ok(format_call_graph_report(&cg))
        }
        "ast" => {
            let (s_line, e_line) = parse_line_range(params.lines.as_deref());
            inspect_file_ast_tree(
                &project_root,
                target,
                s_line,
                e_line,
                params.depth.unwrap_or(6),
                params.max_symbols.unwrap_or(250),
            )
        }
        "symbols" => {
            let (proj, languages, symbols) = search_symbols_ast(
                &project_root,
                target,
                params.file_filter.as_deref(),
                params.max_symbols.unwrap_or(40),
            );
            serde_json::to_string_pretty(&json!({
                "projectRoot": proj,
                "languages": languages,
                "count": symbols.len(),
                "symbols": symbols,
            }))
            .map_err(|e| e.to_string())
        }
        "outline" => {
            let out = outline_file_ast(&project_root, target);
            serde_json::to_string_pretty(&json!({
                "projectRoot": project_root.display().to_string(),
                "file": target,
                "language": out.language,
                "hasSyntaxError": out.has_syntax_error,
                "count": out.symbols.len(),
                "symbols": out.symbols,
            }))
            .map_err(|e| e.to_string())
        }
        "refs" | "rg_search" => Ok(rg_search(
            &project_root,
            target,
            params.file_filter.as_deref(),
            params.max_symbols.unwrap_or(50),
        )),
        "bridge_kernel" => {
            let bridges = bridge_hip_kernels(&project_root, target, true, 20);
            serde_json::to_string_pretty(&json!({
                "projectRoot": project_root.display().to_string(),
                "query": target,
                "count": bridges.len(),
                "bridges": bridges,
            }))
            .map_err(|e| e.to_string())
        }
        _ => Err(format!(
            "Unknown code-intel action '{raw_action}' (expected explore|call_graph|ast|symbols|outline|refs|bridge_kernel)"
        )),
    }
}

fn code_intel_mcp_tool_schema() -> Value {
    json!({
        "name": "code_intel",
        "description": "Universal Tree-sitter AST & static Call-Graph code intelligence across 33+ programming languages (Rust, C, C++, HIP, CUDA, TypeScript, TSX, JavaScript, Python, Go, Java, C#, Kotlin, Swift, Ruby, Zig, Lua, Bash, PHP, Elixir, Scala, Solidity, Dart, OCaml, Objective-C, Blood, etc.) with zero background daemons. Actions: `explore` (AST symbol definitions + upstream AST callers + downstream AST callees + cross-file refs), `call_graph` (multi-hop upstream/downstream call tree & shortest cross-file call path `A -> B`), `ast` (inspect raw Tree-sitter syntax tree & syntax errors of a file/line-range), `symbols` (search AST declarations), `outline` (file AST outline + callees), `refs` (fast ripgrep), `bridge_kernel` (AI-Rig Rust<->HIP<->HSACO bridge).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["explore", "call_graph", "ast", "symbols", "outline", "refs", "bridge_kernel"],
                    "description": "Operation to run (default: explore)."
                },
                "query": {
                    "type": "string",
                    "description": "Symbol names for `explore`/`symbols`, function name or `caller -> callee` for `call_graph`, relative file path for `ast`/`outline`, regex for `refs`, or HIP kernel name for `bridge_kernel`."
                },
                "projectPath": {
                    "type": "string",
                    "description": "Absolute path to the target repository or directory (defaults to current working directory)."
                },
                "toSymbol": {
                    "type": "string",
                    "description": "Optional destination symbol for `call_graph` shortest call-path search."
                },
                "direction": {
                    "type": "string",
                    "enum": ["both", "callers", "callees"],
                    "description": "Call-graph traversal direction for `call_graph` (default: both)."
                },
                "depth": {
                    "type": "number",
                    "description": "Traversal depth for `call_graph` (1..5, default 2) or max tree depth for `ast` (default 6)."
                },
                "lines": {
                    "type": "string",
                    "description": "Optional line range `start-end` (e.g. `100-180`) for `ast` inspection."
                },
                "fileFilter": {
                    "type": "string",
                    "description": "Optional file path substring (`explore`/`symbols`/`call_graph`) or glob (`refs`)."
                },
                "maxSymbols": {
                    "type": "number",
                    "description": "Optional cap on returned symbols (`explore` default 5, `symbols` default 40) or max AST nodes (`ast` default 250)."
                }
            },
            "required": ["query"]
        }
    })
}

fn handle_mcp_rpc(msg: &Value) -> Option<Value> {
    let id = msg.get("id").filter(|v| !v.is_null()).cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let pv = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("2024-11-05");
            id.map(|id_val| {
                json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "protocolVersion": pv,
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "code-intel", "version": "0.4.0" }
                    }
                })
            })
        }
        "notifications/initialized" | "notifications/cancelled" => None,
        "ping" => id.map(|id_val| json!({ "jsonrpc": "2.0", "id": id_val, "result": {} })),
        "tools/list" => id.map(|id_val| {
            json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": { "tools": [code_intel_mcp_tool_schema()] }
            })
        }),
        "tools/call" => {
            let id_val = id?;
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            if tool_name != "code_intel" {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "error": { "code": -32602, "message": format!("Unknown tool: {tool_name}") }
                }));
            }
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let ci_params = CodeIntelParams {
                action: args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("explore")
                    .to_owned(),
                query: args
                    .get("query")
                    .or_else(|| args.get("target"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                project_path: args
                    .get("projectPath")
                    .or_else(|| args.get("project_path"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from),
                to_symbol: args
                    .get("toSymbol")
                    .or_else(|| args.get("to_symbol"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                direction: args
                    .get("direction")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                depth: args.get("depth").and_then(Value::as_u64).map(|n| n as usize),
                lines: args.get("lines").and_then(Value::as_str).map(str::to_owned),
                file_filter: args
                    .get("fileFilter")
                    .or_else(|| args.get("file_filter"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                max_symbols: args
                    .get("maxSymbols")
                    .or_else(|| args.get("max_symbols"))
                    .and_then(Value::as_u64)
                    .map(|n| n as usize),
            };
            match run_code_intel_action(&ci_params) {
                Ok(text) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": false
                    }
                })),
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": format!("code_intel error: {err}") }],
                        "isError": true
                    }
                })),
            }
        }
        _ => id.map(|id_val| {
            json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            })
        }),
    }
}

pub fn run_mcp_stdio_server() -> i32 {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let stdout = io::stdout();
    let mut writer = stdout.lock();
    let mut use_content_length: Option<bool> = None;

    loop {
        let mut first_line = String::new();
        match reader.read_line(&mut first_line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = first_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_cl = match use_content_length {
            Some(v) => v,
            None => {
                let detected = trimmed
                    .to_ascii_lowercase()
                    .starts_with("content-length:");
                use_content_length = Some(detected);
                detected
            }
        };

        let body_str = if is_cl {
            let mut content_len: Option<usize> = None;
            let mut cur = trimmed.to_owned();
            loop {
                if let Some((k, v)) = cur.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().ok();
                }
                let mut next_hdr = String::new();
                if reader.read_line(&mut next_hdr).unwrap_or(0) == 0 {
                    return 0;
                }
                if next_hdr.trim().is_empty() {
                    break;
                }
                cur = next_hdr.trim().to_owned();
            }
            let Some(n_bytes) = content_len else {
                continue;
            };
            let mut buf = vec![0u8; n_bytes];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            String::from_utf8_lossy(&buf).into_owned()
        } else {
            trimmed.to_owned()
        };

        let Ok(msg) = serde_json::from_str::<Value>(&body_str) else {
            continue;
        };
        if let Some(resp) = handle_mcp_rpc(&msg)
            && let Ok(out_json) = serde_json::to_string(&resp)
        {
            if is_cl {
                let _ = write!(
                    writer,
                    "Content-Length: {}\r\n\r\n{}",
                    out_json.len(),
                    out_json
                );
            } else {
                let _ = writeln!(writer, "{out_json}");
            }
            let _ = writer.flush();
        }
    }
    0
}

fn get_flag_value(args: &[String], flag: &str) -> Option<String> {
    let pref = format!("{flag}=");
    for (i, a) in args.iter().enumerate() {
        if a == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        if let Some(rest) = a.strip_prefix(&pref) {
            return Some(rest.to_owned());
        }
    }
    None
}

fn strip_valued_flags(args: &[String], valued_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if valued_flags.contains(&a.as_str()) {
            i += 2;
            continue;
        }
        if valued_flags.iter().any(|f| a.starts_with(&format!("{f}="))) {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

pub fn run_code_intel_cli(args: &[String]) -> i32 {
    let Some(cmd) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: airig code-intel <explore|call-graph|ast|symbols|outline|refs|bridge-kernel|mcp|inspect-hsaco|search-knowledge> [args...]"
        );
        return 1;
    };
    let rest = &args[1..];

    match cmd {
        "mcp" | "serve" => run_mcp_stdio_server(),
        "inspect-hsaco" => {
            let filter = get_flag_value(rest, "--filter");
            let disasm = get_flag_value(rest, "--disasm");
            let fresh = rest.iter().any(|a| a == "--fresh");
            let project = get_flag_value(rest, "--project")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let repo_root = resolve_project_root(&project);
            match inspect_hsaco(InspectHsacoOptions {
                repo_root: &repo_root,
                hsaco_path: None,
                compile_fresh: fresh,
                filter: filter.as_deref(),
                disasm_kernel: disasm.as_deref(),
                max_lds_bytes: None,
                disasm_max_lines: None,
            }) {
                Ok(rep) => {
                    let summary = json!({
                        "hsacoPath": rep.hsaco_path,
                        "totalKernels": rep.total_kernels,
                        "maxLdsLimitBytes": rep.max_lds_limit_bytes,
                        "ldsViolationCount": rep.lds_violations.len(),
                        "spillViolationCount": rep.spill_violations.len(),
                        "ldsViolations": rep.lds_violations,
                        "spillViolations": rep.spill_violations,
                        "matchingKernels": rep.kernels.into_iter().take(40).collect::<Vec<_>>(),
                        "disasm": rep.disasm,
                    });
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&summary).unwrap_or_default()
                    );
                    0
                }
                Err(e) => {
                    eprintln!("inspect-hsaco error: {e}");
                    1
                }
            }
        }
        "search-knowledge" => {
            let project = get_flag_value(rest, "--project")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let repo_root = resolve_project_root(&project);
            let q = strip_valued_flags(rest, &["--project"]).join(" ");
            let res = search_rig_knowledge(&repo_root, &q, 6);
            println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
            0
        }
        "explore" | "call-graph" | "call_graph" | "ast" | "symbols" | "outline" | "refs"
        | "bridge-kernel" | "bridge_kernel" => {
            let valued = [
                "--project",
                "--file",
                "--glob",
                "--max",
                "--to",
                "--depth",
                "--direction",
                "--lines",
            ];
            let project_path = get_flag_value(rest, "--project").map(PathBuf::from);
            let file_filter =
                get_flag_value(rest, "--file").or_else(|| get_flag_value(rest, "--glob"));
            let max_symbols = get_flag_value(rest, "--max").and_then(|s| s.parse::<usize>().ok());
            let to_symbol = get_flag_value(rest, "--to");
            let depth = get_flag_value(rest, "--depth").and_then(|s| s.parse::<usize>().ok());
            let direction = get_flag_value(rest, "--direction");
            let lines = get_flag_value(rest, "--lines");
            let query = strip_valued_flags(rest, &valued).join(" ").trim().to_owned();

            match run_code_intel_action(&CodeIntelParams {
                action: cmd.to_owned(),
                query,
                project_path,
                to_symbol,
                direction,
                depth,
                lines,
                file_filter,
                max_symbols,
            }) {
                Ok(out) => {
                    println!("{out}");
                    0
                }
                Err(e) => {
                    eprintln!("code-intel error: {e}");
                    1
                }
            }
        }
        _ => {
            eprintln!(
                "Usage: airig code-intel <explore|call-graph|ast|symbols|outline|refs|bridge-kernel|mcp|inspect-hsaco|search-knowledge> <query_or_file> [--project <dir>] [--to <sym>] [--depth <N>] [--direction <both|callers|callees>] [--lines <start-end>] [--file <substr>] [--glob <glob>] [--max <N>]"
            );
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast_engine::normalize_hip_cuda_for_cpp_parser;

    #[test]
    fn test_hip_normalizer_and_ast_call_graph() {
        let tmp = std::env::temp_dir().join(format!("airig_intel_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(tmp.join(".git")).unwrap();

        let hip_src = r#"
extern "C" __global__ void __launch_bounds__(256, 4) my_hip_kernel(float* out, const float* x) {
    out[0] = x[0];
}
void launch_wrapper(float* out, const float* x) {
    my_hip_kernel<<<16, 256, 0, 0>>>(out, x);
}
"#;
        let norm = normalize_hip_cuda_for_cpp_parser(hip_src);
        assert_eq!(norm.lines().count(), hip_src.lines().count());

        fs::write(tmp.join("test.hip"), hip_src).unwrap();
        fs::write(
            tmp.join("lib.rs"),
            "pub fn helper(v: i32) -> i32 { v + 1 }\npub fn entry() -> i32 { helper(41) }\n",
        )
        .unwrap();

        let rep = explore_symbols_ast(&tmp, "helper my_hip_kernel", None, None, None);
        assert!(rep.definitions.len() >= 2);
        let cg = query_project_call_graph(&tmp, "entry -> helper", None, 2, "both", None, 3);
        assert!(cg.shortest_path.is_some());
        assert_eq!(cg.shortest_path.as_ref().unwrap().len(), 2);

        let hip_cg = query_project_call_graph(
            &tmp,
            "launch_wrapper -> my_hip_kernel",
            None,
            2,
            "both",
            None,
            3,
        );
        assert!(hip_cg.shortest_path.is_some());

        let ast_txt = inspect_file_ast_tree(&tmp, "lib.rs", Some(1), Some(2), 5, 100).unwrap();
        assert!(ast_txt.contains("function_item"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
