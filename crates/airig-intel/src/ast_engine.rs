use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;
use tree_sitter::{Language, Node, Parser};

pub type AstSymbolKind = String;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AstCallSite {
    pub callee: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualifier: Option<String>,
    pub line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_macro: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AstSymbol {
    pub id: String,
    pub name: String,
    pub qualified_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    pub kind: AstSymbolKind,
    pub language: String,
    pub file: String,
    pub line: usize,
    pub end_line: usize,
    pub signature: String,
    #[serde(default)]
    pub calls: Vec<AstCallSite>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedFileAst {
    pub mtime_ms: u64,
    pub size: u64,
    pub language: String,
    pub has_syntax_error: bool,
    pub symbols: Vec<AstSymbol>,
    pub module_calls: Vec<AstCallSite>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedCallEdge {
    pub caller_id: String,
    pub caller_name: String,
    pub caller_file: String,
    pub caller_line: usize,
    pub callee_id: String,
    pub callee_name: String,
    pub callee_file: String,
    pub callee_line: usize,
    pub call_line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualifier: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProjectAstGraph {
    pub project_root: String,
    pub file_count: usize,
    pub symbol_count: usize,
    pub languages: BTreeMap<String, usize>,
    pub symbols: Vec<AstSymbol>,
    pub symbol_by_id: HashMap<String, AstSymbol>,
    pub symbols_by_name: HashMap<String, Vec<AstSymbol>>,
    pub outgoing: HashMap<String, Vec<ResolvedCallEdge>>,
    pub incoming: HashMap<String, Vec<ResolvedCallEdge>>,
    pub external_calls: HashMap<String, Vec<AstCallSite>>,
}

#[derive(Debug, Clone)]
pub struct CallGraphTreeNode {
    pub symbol: AstSymbol,
    pub call_line: Option<usize>,
    pub cycle: bool,
    pub children: Vec<CallGraphTreeNode>,
}

#[derive(Debug, Clone)]
pub struct ShortestPathStep {
    pub symbol: AstSymbol,
    pub call_line_to_next: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CallGraphReport {
    pub project_root: String,
    pub focal_symbols: Vec<AstSymbol>,
    pub direction: String,
    pub depth: usize,
    pub callers_trees: Vec<CallGraphTreeNode>,
    pub callees_trees: Vec<CallGraphTreeNode>,
    pub external_callees: HashMap<String, Vec<String>>,
    pub shortest_path: Option<Vec<ShortestPathStep>>,
    pub to_symbol_query: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrammarKind {
    Rust,
    C,
    Cpp,
    TypeScript,
    Tsx,
    JavaScript,
    Python,
    Go,
    Bash,
    Json,
    Structural,
    MarkupData,
}

#[derive(Debug, Clone, Copy)]
struct ExtInfo {
    grammar: GrammarKind,
    display_lang: &'static str,
    in_callgraph: bool,
}

fn lookup_extension(ext_with_dot: &str) -> Option<ExtInfo> {
    let e = ext_with_dot.trim_start_matches('.').to_ascii_lowercase();
    let (grammar, display_lang, in_callgraph) = match e.as_str() {
        "rs" => (GrammarKind::Rust, "rust", true),
        "c" => (GrammarKind::C, "c", true),
        "h" | "hh" | "hpp" | "hxx" | "cc" | "cpp" | "cxx" | "ino" => {
            (GrammarKind::Cpp, "cpp", true)
        }
        "hip" | "hiph" => (GrammarKind::Cpp, "hip", true),
        "cu" | "cuh" => (GrammarKind::Cpp, "cuda", true),
        "ts" | "mts" | "cts" => (GrammarKind::TypeScript, "typescript", true),
        "tsx" => (GrammarKind::Tsx, "tsx", true),
        "jsx" => (GrammarKind::Tsx, "jsx", true),
        "js" | "mjs" | "cjs" => (GrammarKind::JavaScript, "javascript", true),
        "py" | "pyi" | "pyw" => (GrammarKind::Python, "python", true),
        "go" => (GrammarKind::Go, "go", true),
        "sh" | "bash" | "zsh" => (GrammarKind::Bash, "bash", true),
        "json" => (GrammarKind::Json, "json", false),
        "java" => (GrammarKind::Structural, "java", true),
        "cs" => (GrammarKind::Structural, "c_sharp", true),
        "kt" | "kts" => (GrammarKind::Structural, "kotlin", true),
        "swift" => (GrammarKind::Structural, "swift", true),
        "rb" | "rake" | "gemspec" => (GrammarKind::Structural, "ruby", true),
        "zig" => (GrammarKind::Structural, "zig", true),
        "lua" => (GrammarKind::Structural, "lua", true),
        "php" => (GrammarKind::Structural, "php", true),
        "ex" | "exs" => (GrammarKind::Structural, "elixir", true),
        "scala" | "sc" => (GrammarKind::Structural, "scala", true),
        "sol" => (GrammarKind::Structural, "solidity", true),
        "dart" => (GrammarKind::Structural, "dart", true),
        "m" | "mm" => (GrammarKind::Structural, "objc", true),
        "ml" | "mli" => (GrammarKind::Structural, "ocaml", true),
        "r" => (GrammarKind::Structural, "r", true),
        "res" | "resi" => (GrammarKind::Structural, "rescript", true),
        "el" => (GrammarKind::Structural, "elisp", true),
        "rdl" => (GrammarKind::Structural, "systemrdl", true),
        "tla" => (GrammarKind::Structural, "tlaplus", true),
        "blood" => (GrammarKind::Structural, "blood", true),
        "vue" => (GrammarKind::MarkupData, "vue", false),
        "toml" => (GrammarKind::MarkupData, "toml", false),
        "html" | "htm" => (GrammarKind::MarkupData, "html", false),
        "css" => (GrammarKind::MarkupData, "css", false),
        _ => return None,
    };
    Some(ExtInfo {
        grammar,
        display_lang,
        in_callgraph,
    })
}

fn tree_sitter_language(grammar: GrammarKind) -> Option<Language> {
    match grammar {
        GrammarKind::Rust => Some(Language::from(tree_sitter_rust::LANGUAGE)),
        GrammarKind::C => Some(Language::from(tree_sitter_c::LANGUAGE)),
        GrammarKind::Cpp => Some(Language::from(tree_sitter_cpp::LANGUAGE)),
        GrammarKind::TypeScript => {
            Some(Language::from(tree_sitter_typescript::LANGUAGE_TYPESCRIPT))
        }
        GrammarKind::Tsx => Some(Language::from(tree_sitter_typescript::LANGUAGE_TSX)),
        GrammarKind::JavaScript => Some(Language::from(tree_sitter_javascript::LANGUAGE)),
        GrammarKind::Python => Some(Language::from(tree_sitter_python::LANGUAGE)),
        GrammarKind::Go => Some(Language::from(tree_sitter_go::LANGUAGE)),
        GrammarKind::Bash => Some(Language::from(tree_sitter_bash::LANGUAGE)),
        GrammarKind::Json => Some(Language::from(tree_sitter_json::LANGUAGE)),
        GrammarKind::Structural | GrammarKind::MarkupData => None,
    }
}

/// Line-and-column-preserving normalizer for HIP/CUDA extensions so `tree-sitter-cpp`
/// builds clean ASTs for `__global__` / `__device__` / `__launch_bounds__` kernels
/// and parses `kernel<<<grid, block, shmem, stream>>>(args)` launches as `call_expression`.
pub fn normalize_hip_cuda_for_cpp_parser(source: &str) -> String {
    static RE_KW: OnceLock<Regex> = OnceLock::new();
    static RE_LB: OnceLock<Regex> = OnceLock::new();
    static RE_CHEV: OnceLock<Regex> = OnceLock::new();

    let re_kw = RE_KW.get_or_init(|| {
        Regex::new(r"\b(?:__global__|__device__|__host__|__forceinline__|__noinline__|__shared__|__constant__|__managed__|__restrict__|__restrict)\b").unwrap()
    });
    let re_lb = RE_LB.get_or_init(|| Regex::new(r"__launch_bounds__\s*\([^)]*\)").unwrap());
    let re_chev = RE_CHEV
        .get_or_init(|| Regex::new(r"([A-Za-z0-9_>])(\s*<<<[\s\S]*?>>>)(\s*\()").unwrap());

    let blank_preserving_newlines = |s: &str| -> String {
        s.chars()
            .map(|c| if c == '\n' { '\n' } else { ' ' })
            .collect()
    };

    let s1 = re_kw.replace_all(source, |caps: &regex::Captures<'_>| {
        " ".repeat(caps[0].len())
    });
    let s2 = re_lb.replace_all(&s1, |caps: &regex::Captures<'_>| {
        blank_preserving_newlines(&caps[0])
    });
    let s3 = re_chev.replace_all(&s2, |caps: &regex::Captures<'_>| {
        format!(
            "{}{}{}",
            &caps[1],
            blank_preserving_newlines(&caps[2]),
            &caps[3]
        )
    });
    s3.into_owned()
}

fn is_identifier_kind(k: &str) -> bool {
    matches!(
        k,
        "identifier"
            | "type_identifier"
            | "field_identifier"
            | "property_identifier"
            | "simple_identifier"
            | "constant"
            | "word"
            | "name"
            | "destructor_name"
            | "operator_name"
    )
}

fn container_node_kind(k: &str) -> Option<&'static str> {
    match k {
        "struct_item" | "struct_specifier" | "struct_declaration" => Some("struct"),
        "enum_item" | "enum_specifier" | "enum_declaration" => Some("enum"),
        "trait_item" | "trait_declaration" | "trait_definition" => Some("trait"),
        "interface_declaration" => Some("interface"),
        "impl_item" => Some("impl"),
        "class_declaration"
        | "class_definition"
        | "class_specifier"
        | "class"
        | "contract_declaration"
        | "object_definition"
        | "object_declaration" => Some("class"),
        "mod_item" | "module" | "module_definition" | "namespace_definition" => Some("mod"),
        "type_item" | "type_alias_declaration" | "type_spec" | "type_definition" => Some("type"),
        "const_item" | "static_item" => Some("const"),
        "preproc_def" | "preproc_function_def" => Some("hip_macro"),
        _ => None,
    }
}

fn is_callable_node_kind(k: &str) -> bool {
    matches!(
        k,
        "function_item"
            | "function_definition"
            | "function_declaration"
            | "generator_function_declaration"
            | "function_definition_statement"
            | "local_function_declaration"
            | "method_definition"
            | "method_declaration"
            | "constructor_declaration"
            | "method"
            | "singleton_method"
    )
}

fn is_call_expr_kind(k: &str) -> bool {
    matches!(
        k,
        "call_expression"
            | "call"
            | "method_invocation"
            | "invocation_expression"
            | "function_call_expression"
            | "member_call_expression"
            | "scoped_call_expression"
            | "macro_invocation"
            | "command"
    )
}

fn is_noisy_callee(name: &str) -> bool {
    matches!(
        name,
        "if" | "for"
            | "while"
            | "switch"
            | "return"
            | "sizeof"
            | "typeof"
            | "catch"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "Box"
            | "Vec"
            | "Arc"
            | "Mutex"
            | "String"
            | "Number"
            | "Boolean"
            | "Object"
            | "Array"
            | "Map"
            | "Set"
            | "Promise"
            | "Error"
            | "len"
            | "range"
            | "isinstance"
            | "str"
            | "int"
            | "float"
            | "list"
            | "dict"
            | "set"
            | "tuple"
            | "print"
            | "println"
            | "eprintln"
            | "format"
            | "write"
            | "writeln"
            | "vec"
            | "assert"
            | "assert_eq"
            | "debug_assert"
            | "echo"
    )
}

fn node_text<'a>(node: Node<'_>, src: &'a [u8]) -> &'a str {
    node.utf8_text(src).unwrap_or("")
}

fn named_children_vec<'tree>(node: Node<'tree>) -> Vec<Node<'tree>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).collect()
}

fn extract_rightmost_identifier(node: Node<'_>, src: &[u8]) -> Option<(String, Option<String>)> {
    if is_identifier_kind(node.kind()) {
        let txt = node_text(node, src).trim();
        if !txt.is_empty() {
            return Some((txt.to_owned(), None));
        }
        return None;
    }
    if node.kind() == "variable_name" {
        let children = named_children_vec(node);
        let inner = children.into_iter().find(|c| is_identifier_kind(c.kind()));
        let txt = node_text(inner.unwrap_or(node), src)
            .trim_start_matches('$')
            .trim();
        if !txt.is_empty() {
            return Some((txt.to_owned(), None));
        }
        return None;
    }

    let member_fields = [
        "field",
        "property",
        "attribute",
        "name",
        "member",
        "method",
        "right",
        "suffix",
    ];
    let object_fields = [
        "object",
        "argument",
        "operand",
        "expression",
        "scope",
        "path",
        "value",
        "target",
        "left",
        "table",
        "receiver",
    ];

    let mut right_node = None;
    for f in member_fields {
        if let Some(ch) = node.child_by_field_name(f) {
            right_node = Some(ch);
            break;
        }
    }
    let mut left_node = None;
    for f in object_fields {
        if let Some(ch) = node.child_by_field_name(f)
            && Some(ch.id()) != right_node.map(|r| r.id())
        {
            left_node = Some(ch);
            break;
        }
    }

    if let Some(rn) = right_node
        && let Some((rname, rqual)) = extract_rightmost_identifier(rn, src)
    {
        let q_txt = left_node.map(|l| node_text(l, src).trim());
        let clean_q = q_txt
            .filter(|q| !q.is_empty() && q.len() <= 48)
            .map(|q| q.trim_start_matches(['&', '*', '$']).to_owned())
            .filter(|q| !q.is_empty())
            .or(rqual);
        return Some((rname, clean_q));
    }

    let named = named_children_vec(node);
    for i in (0..named.len()).rev() {
        let child = named[i];
        if matches!(
            child.kind(),
            "arguments"
                | "argument_list"
                | "value_arguments"
                | "type_arguments"
                | "call_suffix"
                | "parameter_list"
                | "parameters"
                | "formal_parameters"
        ) {
            continue;
        }
        if let Some((sname, mut squal)) = extract_rightmost_identifier(child, src) {
            if squal.is_none() && i > 0 {
                let prev_txt = node_text(named[i - 1], src).trim();
                if !prev_txt.is_empty()
                    && prev_txt.len() <= 48
                    && prev_txt
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '$' | '@' | '.'))
                {
                    squal = Some(prev_txt.to_owned());
                }
            }
            return Some((sname, squal));
        }
    }
    None
}

fn extract_declarator_name(node: Node<'_>, src: &[u8]) -> Option<(String, Option<String>)> {
    if is_identifier_kind(node.kind()) {
        let txt = node_text(node, src).trim();
        return (!txt.is_empty()).then(|| (txt.to_owned(), None));
    }
    if matches!(
        node.kind(),
        "qualified_identifier" | "scoped_identifier" | "variable"
    ) {
        return extract_rightmost_identifier(node, src);
    }
    if let Some(decl) = node
        .child_by_field_name("declarator")
        .or_else(|| node.child_by_field_name("name"))
    {
        return extract_declarator_name(decl, src);
    }
    for c in named_children_vec(node) {
        if matches!(
            c.kind(),
            "parameter_list"
                | "parameters"
                | "compound_statement"
                | "type_qualifier"
                | "primitive_type"
        ) {
            continue;
        }
        if let Some(found) = extract_declarator_name(c, src) {
            return Some(found);
        }
    }
    None
}

fn extract_signature_line(orig_lines: &[&str], start_row: usize, end_row: usize) -> String {
    let mut chunks = Vec::new();
    let max_row = orig_lines
        .len()
        .saturating_sub(1)
        .min(end_row)
        .min(start_row + 4);
    for line in orig_lines.iter().take(max_row + 1).skip(start_row) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        chunks.push(t);
        if t.contains('{') || t.ends_with(':') || t.ends_with(';') {
            break;
        }
    }
    let joined = chunks
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let clean = match joined.find('{') {
        Some(idx) if idx > 0 => joined[..idx].trim(),
        _ => joined.as_str(),
    };
    clean.chars().take(180).collect()
}

fn is_valid_callee_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '!' | '?'))
}

fn extract_call_from_node(node: Node<'_>, src: &[u8]) -> Option<AstCallSite> {
    let line = node.start_position().row + 1;
    let k = node.kind();
    if k == "macro_invocation" {
        let mac = node
            .child_by_field_name("macro")
            .or_else(|| named_children_vec(node).into_iter().next())?;
        let (name, qualifier) = extract_rightmost_identifier(mac, src)?;
        if is_noisy_callee(&name) {
            return None;
        }
        return Some(AstCallSite {
            callee: name,
            qualifier,
            line,
            is_macro: Some(true),
        });
    }
    if k == "command" {
        let cmd_name = node
            .child_by_field_name("name")
            .or_else(|| named_children_vec(node).into_iter().next())?;
        let (name, _) = extract_rightmost_identifier(cmd_name, src)?;
        if is_noisy_callee(&name) || name.len() < 2 {
            return None;
        }
        return Some(AstCallSite {
            callee: name,
            qualifier: None,
            line,
            is_macro: None,
        });
    }
    if k == "method_invocation" {
        let name_node = node.child_by_field_name("name")?;
        let (name, _) = extract_rightmost_identifier(name_node, src)?;
        if is_noisy_callee(&name) {
            return None;
        }
        let qual = node
            .child_by_field_name("object")
            .map(|o| node_text(o, src).trim().to_owned())
            .filter(|q| !q.is_empty() && q.len() <= 48);
        return Some(AstCallSite {
            callee: name,
            qualifier: qual,
            line,
            is_macro: None,
        });
    }

    let fn_field = node
        .child_by_field_name("function")
        .or_else(|| node.child_by_field_name("target"))
        .or_else(|| named_children_vec(node).into_iter().next())?;
    let (name, qualifier) = extract_rightmost_identifier(fn_field, src)?;
    if name.is_empty() || is_noisy_callee(&name) || !is_valid_callee_ident(&name) {
        return None;
    }
    Some(AstCallSite {
        callee: name,
        qualifier,
        line,
        is_macro: None,
    })
}

fn is_nested_callable_boundary(node: Node<'_>) -> bool {
    if is_callable_node_kind(node.kind()) {
        return true;
    }
    if node.kind() == "variable_declarator"
        && let Some(val) = node.child_by_field_name("value")
        && matches!(
            val.kind(),
            "arrow_function" | "function_expression" | "function"
        )
    {
        return true;
    }
    false
}

fn collect_calls_in_subtree(root_node: Node<'_>, src: &[u8], is_root_callable: bool) -> Vec<AstCallSite> {
    let mut calls = Vec::new();
    let mut seen = HashSet::new();

    fn visit(
        n: Node<'_>,
        src: &[u8],
        is_root: bool,
        calls: &mut Vec<AstCallSite>,
        seen: &mut HashSet<String>,
    ) {
        if !is_root && is_nested_callable_boundary(n) {
            return;
        }
        if is_call_expr_kind(n.kind())
            && let Some(c) = extract_call_from_node(n, src)
        {
            let key = format!(
                "{}:{}:{}",
                c.line,
                c.qualifier.as_deref().unwrap_or(""),
                c.callee
            );
            if seen.insert(key) {
                calls.push(c);
            }
        }
        for child in named_children_vec(n) {
            visit(child, src, false, calls, seen);
        }
    }

    visit(root_node, src, is_root_callable, &mut calls, &mut seen);
    calls
}

#[allow(clippy::too_many_arguments)]
fn walk_tree_decls(
    node: Node<'_>,
    src: &[u8],
    orig_lines: &[&str],
    norm_rel: &str,
    grammar: GrammarKind,
    display_lang: &str,
    scope_stack: &[String],
    symbols: &mut Vec<AstSymbol>,
) {
    let n_type = node.kind();
    let start_row = node.start_position().row;
    let end_row = node.end_position().row.max(start_row);
    let cur_scope = scope_stack.last().cloned();

    if let Some(base_kind) = container_node_kind(n_type) {
        let sym_name = if n_type == "impl_item" {
            node.child_by_field_name("type")
                .map(|t| {
                    let raw = node_text(t, src);
                    raw.split('<').next().unwrap_or(raw).trim().to_owned()
                })
                .unwrap_or_default()
        } else if let Some(name_node) = node.child_by_field_name("name") {
            extract_rightmost_identifier(name_node, src)
                .map(|(n, _)| n)
                .unwrap_or_default()
        } else {
            named_children_vec(node)
                .into_iter()
                .find(|c| is_identifier_kind(c.kind()))
                .map(|c| node_text(c, src).trim().to_owned())
                .unwrap_or_default()
        };

        let forward_struct = n_type == "struct_specifier"
            && end_row == start_row
            && !node_text(node, src).contains('{');
        if !sym_name.is_empty() && !forward_struct {
            let q_name = match (&cur_scope, base_kind) {
                (Some(sc), k) if k != "impl" => format!("{sc}::{sym_name}"),
                _ => sym_name.clone(),
            };
            symbols.push(AstSymbol {
                id: format!("{norm_rel}:{}:{base_kind}:{q_name}", start_row + 1),
                name: sym_name.clone(),
                qualified_name: q_name,
                scope: cur_scope,
                kind: base_kind.to_owned(),
                language: display_lang.to_owned(),
                file: norm_rel.to_owned(),
                line: start_row + 1,
                end_line: end_row + 1,
                signature: extract_signature_line(orig_lines, start_row, end_row),
                calls: Vec::new(),
            });
            let pushes_scope = matches!(
                base_kind,
                "class" | "struct" | "impl" | "trait" | "interface" | "mod"
            );
            let mut next_stack = scope_stack.to_vec();
            if pushes_scope {
                next_stack.push(sym_name);
            }
            for child in named_children_vec(node) {
                walk_tree_decls(
                    child,
                    src,
                    orig_lines,
                    norm_rel,
                    grammar,
                    display_lang,
                    &next_stack,
                    symbols,
                );
            }
            return;
        }
    }

    let mut callable_name: Option<String> = None;
    let mut callable_scope = cur_scope;

    if is_callable_node_kind(n_type) {
        let decl_id = node
            .child_by_field_name("name")
            .and_then(|n| extract_declarator_name(n, src))
            .or_else(|| {
                node.child_by_field_name("declarator")
                    .and_then(|n| extract_declarator_name(n, src))
            })
            .or_else(|| {
                named_children_vec(node)
                    .into_iter()
                    .find(|c| is_identifier_kind(c.kind()))
                    .and_then(|c| extract_rightmost_identifier(c, src))
            });
        if let Some((nm, qual)) = decl_id {
            callable_name = Some(nm);
            if callable_scope.is_none() && qual.is_some() {
                callable_scope = qual;
            }
        }
    } else if n_type == "variable_declarator"
        && let Some(val) = node.child_by_field_name("value")
        && matches!(
            val.kind(),
            "arrow_function" | "function_expression" | "function"
        )
        && let Some(name_node) = node.child_by_field_name("name")
        && let Some((nm, _)) = extract_declarator_name(name_node, src)
    {
        callable_name = Some(nm);
    }

    if let Some(cname) = callable_name {
        let mut kind = if callable_scope.is_some() {
            "method"
        } else {
            "fn"
        };
        if grammar == GrammarKind::Cpp {
            let s_idx = start_row.saturating_sub(1);
            let e_idx = orig_lines.len().min(start_row + 3);
            let hdr = orig_lines[s_idx..e_idx].join(" ");
            if hdr.contains("__global__") {
                kind = "hip_global";
            } else if hdr.contains("__device__") {
                kind = "hip_device";
            }
        }
        let q_name = match &callable_scope {
            Some(sc) => format!("{sc}::{cname}"),
            None => cname.clone(),
        };
        let calls = collect_calls_in_subtree(node, src, true);
        symbols.push(AstSymbol {
            id: format!("{norm_rel}:{}:{q_name}", start_row + 1),
            name: cname.clone(),
            qualified_name: q_name,
            scope: callable_scope,
            kind: kind.to_owned(),
            language: display_lang.to_owned(),
            file: norm_rel.to_owned(),
            line: start_row + 1,
            end_line: end_row + 1,
            signature: extract_signature_line(orig_lines, start_row, end_row),
            calls,
        });
        let mut next_stack = scope_stack.to_vec();
        next_stack.push(cname);
        for child in named_children_vec(node) {
            walk_tree_decls(
                child,
                src,
                orig_lines,
                norm_rel,
                grammar,
                display_lang,
                &next_stack,
                symbols,
            );
        }
        return;
    }

    for child in named_children_vec(node) {
        walk_tree_decls(
            child,
            src,
            orig_lines,
            norm_rel,
            grammar,
            display_lang,
            scope_stack,
            symbols,
        );
    }
}

/// Fast brace-aware structural AST analyzer for secondary languages without an embedded C grammar.
fn analyze_structural_fallback(
    norm_rel: &str,
    display_lang: &str,
    source: &str,
    mtime_ms: u64,
    size: u64,
) -> CachedFileAst {
    static RE_DECL: OnceLock<Regex> = OnceLock::new();
    static RE_CALL: OnceLock<Regex> = OnceLock::new();

    let re_decl = RE_DECL.get_or_init(|| {
        Regex::new(r"^(?:pub\s+|public\s+|private\s+|protected\s+|internal\s+|static\s+|async\s+|override\s+|virtual\s+|inline\s+|export\s+)*(fn|fun|func|function|def|defp|class|struct|interface|trait|enum|contract|module|defmodule|object)\s+([A-Za-z_][A-Za-z0-9_.]*)").unwrap()
    });
    let re_call = RE_CALL.get_or_init(|| {
        Regex::new(r"(?:([A-Za-z_][A-Za-z0-9_]*)\s*(?:\.|::)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(")
            .unwrap()
    });

    let lines: Vec<&str> = source.split('\n').collect();
    let mut symbols = Vec::new();
    for (i, &raw) in lines.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            continue;
        }
        if let Some(caps) = re_decl.captures(trimmed) {
            let kw = &caps[1];
            let name = caps[2].to_owned();
            let kind = match kw {
                "class" | "contract" | "object" => "class",
                "struct" => "struct",
                "interface" => "interface",
                "trait" => "trait",
                "enum" => "enum",
                "module" | "defmodule" => "mod",
                _ => "fn",
            };
            // Estimate block end via brace balance
            let mut brace_depth = 0i32;
            let mut saw_brace = false;
            let mut end_idx = i;
            for (j, &ln) in lines.iter().enumerate().skip(i).take(400) {
                for b in ln.bytes() {
                    if b == b'{' {
                        brace_depth += 1;
                        saw_brace = true;
                    } else if b == b'}' {
                        brace_depth -= 1;
                    }
                }
                end_idx = j;
                if saw_brace && brace_depth <= 0 {
                    break;
                }
                if !saw_brace && j > i && ln.trim().is_empty() {
                    break;
                }
            }
            let mut calls = Vec::new();
            if kind == "fn" {
                let mut seen = HashSet::new();
                for (j, &ln) in lines.iter().enumerate().take(end_idx + 1).skip(i + 1) {
                    for cc in re_call.captures_iter(ln) {
                        let callee = &cc[2];
                        if callee == name || is_noisy_callee(callee) {
                            continue;
                        }
                        let qual = cc.get(1).map(|m| m.as_str().to_owned());
                        let key = format!("{}:{}:{callee}", j + 1, qual.as_deref().unwrap_or(""));
                        if seen.insert(key) {
                            calls.push(AstCallSite {
                                callee: callee.to_owned(),
                                qualifier: qual,
                                line: j + 1,
                                is_macro: None,
                            });
                        }
                    }
                }
            }
            symbols.push(AstSymbol {
                id: format!("{norm_rel}:{}:{name}", i + 1),
                name: name.clone(),
                qualified_name: name,
                scope: None,
                kind: kind.to_owned(),
                language: display_lang.to_owned(),
                file: norm_rel.to_owned(),
                line: i + 1,
                end_line: end_idx + 1,
                signature: trimmed.chars().take(160).collect(),
                calls,
            });
        }
    }

    CachedFileAst {
        mtime_ms,
        size,
        language: display_lang.to_owned(),
        has_syntax_error: false,
        symbols,
        module_calls: Vec::new(),
    }
}

pub fn analyze_file_with_tree_sitter(
    project_root: &Path,
    rel_file: &str,
    raw_source: Option<&str>,
) -> Option<CachedFileAst> {
    let rel_path = Path::new(rel_file);
    let ext = rel_path.extension()?.to_str()?;
    let info = lookup_extension(ext)?;

    let full_path = if rel_path.is_absolute() {
        rel_path.to_path_buf()
    } else {
        project_root.join(rel_path)
    };
    let norm_rel = full_path
        .strip_prefix(project_root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| rel_file.replace('\\', "/"));

    let (mtime_ms, size) = match fs::metadata(&full_path) {
        Ok(meta) => {
            if !meta.is_file() || meta.len() > 6 * 1024 * 1024 {
                return None;
            }
            let mt = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            (mt, meta.len())
        }
        Err(_) if raw_source.is_some() => (0, raw_source.unwrap_or("").len() as u64),
        Err(_) => return None,
    };

    let owned_src;
    let source = match raw_source {
        Some(s) => s,
        None => {
            owned_src = fs::read_to_string(&full_path).ok()?;
            &owned_src
        }
    };

    let Some(ts_lang) = tree_sitter_language(info.grammar) else {
        return Some(analyze_structural_fallback(
            &norm_rel,
            info.display_lang,
            source,
            mtime_ms,
            size,
        ));
    };

    let needs_hip_norm = info.grammar == GrammarKind::Cpp
        && (matches!(
            ext.to_ascii_lowercase().as_str(),
            "hip" | "hiph" | "cu" | "cuh"
        ) || source.contains("__global__")
            || source.contains("<<<"));
    let normalized;
    let parse_input = if needs_hip_norm {
        normalized = normalize_hip_cuda_for_cpp_parser(source);
        normalized.as_str()
    } else {
        source
    };

    let mut parser = Parser::new();
    parser.set_language(&ts_lang).ok()?;
    let tree = parser.parse(parse_input, None)?;
    let root = tree.root_node();
    let orig_lines: Vec<&str> = source.split('\n').collect();
    let src_bytes = parse_input.as_bytes();

    let mut symbols = Vec::new();
    let module_calls = if info.in_callgraph {
        walk_tree_decls(
            root,
            src_bytes,
            &orig_lines,
            &norm_rel,
            info.grammar,
            info.display_lang,
            &[],
            &mut symbols,
        );
        collect_calls_in_subtree(root, src_bytes, false)
    } else {
        Vec::new()
    };

    Some(CachedFileAst {
        mtime_ms,
        size,
        language: info.display_lang.to_owned(),
        has_syntax_error: root.has_error(),
        symbols,
        module_calls,
    })
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "target"
            | "node_modules"
            | ".git"
            | ".airig-lab"
            | ".codegraph"
            | "dist"
            | "build"
            | "out"
            | "__pycache__"
            | ".venv"
            | "venv"
            | ".next"
            | "coverage"
            | ".cache"
    )
}

fn walk_supported_files(root_dir: &Path, rel_base: &Path, out: &mut Vec<String>) {
    let Ok(rd) = fs::read_dir(root_dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for full in entries {
        let Some(name) = full.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_dir(name) {
            continue;
        }
        if full.is_dir() {
            walk_supported_files(&full, rel_base, out);
        } else if full.is_file()
            && let Some(ext) = full.extension().and_then(|e| e.to_str())
            && let Some(info) = lookup_extension(ext)
            && info.in_callgraph
            && let Ok(rel) = full.strip_prefix(rel_base)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct DiskAstCache {
    version: u32,
    project_root: String,
    files: HashMap<String, CachedFileAst>,
}

fn cache_file_path(project_root: &Path) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(project_root.to_string_lossy().as_bytes());
    let hex: String = hasher
        .finalize()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect();
    let dir = std::env::temp_dir().join("airig-code-intel-cache");
    let _ = fs::create_dir_all(&dir);
    dir.join(format!("ast-rs-v1-{hex}.json"))
}

pub fn is_callable_kind(kind: &str) -> bool {
    matches!(kind, "fn" | "method" | "hip_global" | "hip_device")
}

fn is_generic_method_name(name: &str) -> bool {
    matches!(
        name,
        "new"
            | "default"
            | "from"
            | "into"
            | "try_from"
            | "try_into"
            | "clone"
            | "push"
            | "push_str"
            | "pop"
            | "insert"
            | "remove"
            | "get"
            | "get_mut"
            | "set"
            | "len"
            | "is_empty"
            | "clear"
            | "iter"
            | "into_iter"
            | "collect"
            | "unwrap"
            | "expect"
            | "ok"
            | "err"
            | "map"
            | "map_err"
            | "and_then"
            | "unwrap_or"
            | "unwrap_or_default"
            | "parse"
            | "trim"
            | "split"
            | "join"
            | "contains"
            | "starts_with"
            | "ends_with"
            | "as_str"
            | "as_bytes"
            | "as_slice"
            | "to_string"
            | "to_owned"
            | "to_vec"
            | "read"
            | "write"
            | "flush"
            | "close"
            | "open"
            | "init"
            | "build"
    )
}

fn file_stem_lower(rel: &str) -> String {
    Path::new(rel)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn resolve_callee_target<'a>(
    caller: &AstSymbol,
    call: &AstCallSite,
    candidates: &'a [AstSymbol],
) -> Option<&'a AstSymbol> {
    let callables: Vec<&AstSymbol> = candidates
        .iter()
        .filter(|c| is_callable_kind(&c.kind))
        .collect();
    let pool: Vec<&AstSymbol> = if callables.is_empty() {
        candidates.iter().collect()
    } else {
        callables
    };
    if pool.is_empty() {
        return None;
    }

    let q_raw = call.qualifier.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let q_low = q_raw.map(str::to_ascii_lowercase);
    let is_self_qual = matches!(q_low.as_deref(), Some("this" | "self" | "super"));
    let is_upper_type_qual = q_raw.is_some_and(|q| {
        !is_self_qual
            && q.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && q.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    });
    let is_generic = is_generic_method_name(&call.callee);

    let working_pool: Vec<&AstSymbol> = if is_upper_type_qual || is_generic {
        let strict: Vec<&AstSymbol> = pool
            .iter()
            .copied()
            .filter(|cand| {
                if is_self_qual && caller.scope.is_some() && cand.scope == caller.scope {
                    return true;
                }
                let Some(ref ql) = q_low else {
                    return !is_generic && cand.file == caller.file;
                };
                if let Some(ref csc) = cand.scope {
                    let cs_low = csc.to_ascii_lowercase();
                    if &cs_low == ql || ql.ends_with(&format!("::{cs_low}")) {
                        return true;
                    }
                }
                let base = file_stem_lower(&cand.file);
                !is_upper_type_qual
                    && (ql == &base
                        || ql.ends_with(&format!("::{base}"))
                        || ql.ends_with(&format!(".{base}")))
            })
            .collect();
        if strict.is_empty() {
            return None;
        }
        if strict.len() == 1 {
            return Some(strict[0]);
        }
        strict
    } else if pool.len() == 1 {
        return Some(pool[0]);
    } else {
        pool
    };

    let caller_dir = Path::new(&caller.file).parent();
    let mut best = working_pool[0];
    let mut best_score = -999i32;

    for cand in working_pool {
        let mut score = 0i32;
        if cand.id == caller.id {
            score -= 5;
        }
        if cand.file == caller.file {
            score += 25;
        }
        if Path::new(&cand.file).parent() == caller_dir {
            score += 10;
        }
        if is_callable_kind(&cand.kind) {
            score += 20;
        }
        if let Some(ref ql) = q_low {
            if is_self_qual && caller.scope.is_some() && cand.scope == caller.scope {
                score += 60;
            } else if let Some(ref csc) = cand.scope {
                let cs_low = csc.to_ascii_lowercase();
                if &cs_low == ql {
                    score += 55;
                } else if ql.ends_with(&cs_low) {
                    score += 40;
                }
            } else {
                let base = file_stem_lower(&cand.file);
                if ql == &base
                    || ql.ends_with(&format!("::{base}"))
                    || ql.ends_with(&format!(".{base}"))
                {
                    score += 45;
                }
            }
        } else if caller.scope.is_some() && cand.scope == caller.scope && cand.file == caller.file {
            score += 20;
        }

        if score > best_score {
            best_score = score;
            best = cand;
        }
    }
    Some(best)
}

pub fn build_project_ast_graph(
    project_root: &Path,
    file_filter: Option<&str>,
    max_files: usize,
) -> ProjectAstGraph {
    let abs_root = fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    let abs_root_str = abs_root.display().to_string();
    let cache_path = cache_file_path(&abs_root);

    let mut disk_cache = fs::read_to_string(&cache_path)
        .ok()
        .and_then(|s| serde_json::from_str::<DiskAstCache>(&s).ok())
        .filter(|c| c.version == 1)
        .unwrap_or_else(|| DiskAstCache {
            version: 1,
            project_root: abs_root_str.clone(),
            files: HashMap::new(),
        });

    let mut all_files = Vec::new();
    walk_supported_files(&abs_root, &abs_root, &mut all_files);
    all_files.truncate(max_files.max(1));

    let mut next_files: HashMap<String, CachedFileAst> = HashMap::with_capacity(all_files.len());
    let mut cache_dirty = false;

    for rel in &all_files {
        let full = abs_root.join(rel);
        let Ok(meta) = fs::metadata(&full) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 6 * 1024 * 1024 {
            continue;
        }
        let mt = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        if let Some(prev) = disk_cache.files.remove(rel)
            && prev.mtime_ms == mt
            && prev.size == meta.len()
        {
            next_files.insert(rel.clone(), prev);
            continue;
        }

        if let Some(parsed) = analyze_file_with_tree_sitter(&abs_root, rel, None) {
            next_files.insert(rel.clone(), parsed);
            cache_dirty = true;
        }
    }

    if !disk_cache.files.is_empty() {
        cache_dirty = true;
    }
    if cache_dirty {
        let out_cache = DiskAstCache {
            version: 1,
            project_root: abs_root_str.clone(),
            files: next_files.clone(),
        };
        if let Ok(json_str) = serde_json::to_string(&out_cache) {
            let _ = fs::write(&cache_path, json_str);
        }
    }

    let mut symbols = Vec::new();
    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut symbol_by_id: HashMap<String, AstSymbol> = HashMap::new();
    let mut symbols_by_name: HashMap<String, Vec<AstSymbol>> = HashMap::new();

    let mut sorted_rels: Vec<&String> = next_files.keys().collect();
    sorted_rels.sort();

    for rel in sorted_rels {
        let file_ast = &next_files[rel];
        *languages.entry(file_ast.language.clone()).or_insert(0) += 1;
        for sym in &file_ast.symbols {
            symbols.push(sym.clone());
            symbol_by_id.insert(sym.id.clone(), sym.clone());
            symbols_by_name
                .entry(sym.name.clone())
                .or_default()
                .push(sym.clone());
        }
        if !file_ast.module_calls.is_empty() {
            let base = Path::new(rel)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(rel);
            let mod_sym = AstSymbol {
                id: format!("{rel}:1:<module>"),
                name: format!("<module:{base}>"),
                qualified_name: format!("<module:{rel}>"),
                scope: None,
                kind: "mod".into(),
                language: file_ast.language.clone(),
                file: rel.clone(),
                line: 1,
                end_line: 1,
                signature: format!("module {rel}"),
                calls: file_ast.module_calls.clone(),
            };
            symbol_by_id.insert(mod_sym.id.clone(), mod_sym);
        }
    }

    let mut outgoing: HashMap<String, Vec<ResolvedCallEdge>> = HashMap::new();
    let mut incoming: HashMap<String, Vec<ResolvedCallEdge>> = HashMap::new();
    let mut external_calls: HashMap<String, Vec<AstCallSite>> = HashMap::new();

    for caller in symbol_by_id.values() {
        if caller.calls.is_empty() {
            continue;
        }
        let mut out_edges = Vec::new();
        let mut ext_list = Vec::new();
        let mut seen_target_ids = HashSet::new();

        for call in &caller.calls {
            let Some(candidates) = symbols_by_name.get(&call.callee) else {
                ext_list.push(call.clone());
                continue;
            };
            let Some(target) = resolve_callee_target(caller, call, candidates) else {
                ext_list.push(call.clone());
                continue;
            };
            let edge_key = format!("{}@{}", target.id, call.line);
            if !seen_target_ids.insert(edge_key) {
                continue;
            }
            let edge = ResolvedCallEdge {
                caller_id: caller.id.clone(),
                caller_name: caller.qualified_name.clone(),
                caller_file: caller.file.clone(),
                caller_line: caller.line,
                callee_id: target.id.clone(),
                callee_name: target.qualified_name.clone(),
                callee_file: target.file.clone(),
                callee_line: target.line,
                call_line: call.line,
                qualifier: call.qualifier.clone(),
            };
            incoming
                .entry(target.id.clone())
                .or_default()
                .push(edge.clone());
            out_edges.push(edge);
        }

        if !out_edges.is_empty() {
            outgoing.insert(caller.id.clone(), out_edges);
        }
        if !ext_list.is_empty() {
            external_calls.insert(caller.id.clone(), ext_list);
        }
    }

    let f_filter = file_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let filtered_symbols: Vec<AstSymbol> = match f_filter {
        Some(ref ff) => symbols
            .into_iter()
            .filter(|s| s.file.to_ascii_lowercase().contains(ff))
            .collect(),
        None => symbols,
    };

    ProjectAstGraph {
        project_root: abs_root_str,
        file_count: next_files.len(),
        symbol_count: filtered_symbols.len(),
        languages,
        symbols: filtered_symbols,
        symbol_by_id,
        symbols_by_name,
        outgoing,
        incoming,
        external_calls,
    }
}

fn rank_matching_symbols(graph: &ProjectAstGraph, query: &str, prefer_callable: bool) -> Vec<AstSymbol> {
    let q = query.trim().to_ascii_lowercase();
    let mut scored: Vec<(i32, &AstSymbol)> = Vec::new();

    for sym in graph.symbol_by_id.values() {
        if sym.name.starts_with("<module:") {
            continue;
        }
        let n_low = sym.name.to_ascii_lowercase();
        let q_low = sym.qualified_name.to_ascii_lowercase();
        let mut score = if q_low == q || n_low == q {
            150
        } else if q_low.ends_with(&format!("::{q}")) || q_low.ends_with(&format!(".{q}")) {
            135
        } else if n_low.starts_with(&q) {
            90
        } else if n_low.contains(&q) || q_low.contains(&q) {
            60
        } else {
            0
        };
        if score > 0 {
            if prefer_callable && is_callable_kind(&sym.kind) {
                score += 20;
            }
            scored.push((score, sym));
        }
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.file.cmp(&b.1.file))
            .then_with(|| a.1.line.cmp(&b.1.line))
    });
    scored.into_iter().map(|(_, s)| s.clone()).collect()
}

fn build_call_tree(
    graph: &ProjectAstGraph,
    root_sym: &AstSymbol,
    callers_dir: bool,
    max_depth: usize,
    max_breadth: usize,
) -> CallGraphTreeNode {
    fn expand(
        graph: &ProjectAstGraph,
        sym: &AstSymbol,
        callers_dir: bool,
        depth_rem: usize,
        call_line: Option<usize>,
        ancestors: &HashSet<String>,
        max_breadth: usize,
    ) -> CallGraphTreeNode {
        if depth_rem == 0 {
            return CallGraphTreeNode {
                symbol: sym.clone(),
                call_line,
                cycle: false,
                children: Vec::new(),
            };
        }
        let edges = if callers_dir {
            graph.incoming.get(&sym.id)
        } else {
            graph.outgoing.get(&sym.id)
        };
        let mut unique_peers: Vec<(String, usize)> = Vec::new();
        let mut seen = HashSet::new();
        if let Some(list) = edges {
            for e in list {
                let peer_id = if callers_dir {
                    &e.caller_id
                } else {
                    &e.callee_id
                };
                if seen.insert(peer_id.clone()) {
                    unique_peers.push((peer_id.clone(), e.call_line));
                    if unique_peers.len() >= max_breadth {
                        break;
                    }
                }
            }
        }

        let mut children = Vec::new();
        for (peer_id, cline) in unique_peers {
            let Some(peer_sym) = graph.symbol_by_id.get(&peer_id) else {
                continue;
            };
            if ancestors.contains(&peer_id) {
                children.push(CallGraphTreeNode {
                    symbol: peer_sym.clone(),
                    call_line: Some(cline),
                    cycle: true,
                    children: Vec::new(),
                });
                continue;
            }
            let mut next_anc = ancestors.clone();
            next_anc.insert(peer_id);
            children.push(expand(
                graph,
                peer_sym,
                callers_dir,
                depth_rem - 1,
                Some(cline),
                &next_anc,
                max_breadth,
            ));
        }

        CallGraphTreeNode {
            symbol: sym.clone(),
            call_line,
            cycle: false,
            children,
        }
    }

    let mut anc = HashSet::new();
    anc.insert(root_sym.id.clone());
    expand(graph, root_sym, callers_dir, max_depth, None, &anc, max_breadth)
}

fn find_shortest_call_path(
    graph: &ProjectAstGraph,
    sources: &[AstSymbol],
    targets: &[AstSymbol],
) -> Option<Vec<ShortestPathStep>> {
    let target_ids: HashSet<&str> = targets.iter().map(|t| t.id.as_str()).collect();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut prev: HashMap<String, (String, usize)> = HashMap::new();

    for s in sources {
        if target_ids.contains(s.id.as_str()) {
            return Some(vec![ShortestPathStep {
                symbol: s.clone(),
                call_line_to_next: None,
            }]);
        }
        visited.insert(s.id.clone());
        queue.push_back(s.id.clone());
    }

    while let Some(cur_id) = queue.pop_front() {
        let Some(edges) = graph.outgoing.get(&cur_id) else {
            continue;
        };
        for edge in edges {
            let next_id = &edge.callee_id;
            if !visited.insert(next_id.clone()) {
                continue;
            }
            prev.insert(next_id.clone(), (cur_id.clone(), edge.call_line));
            if target_ids.contains(next_id.as_str()) {
                let mut chain = Vec::new();
                let mut walk_id = next_id.clone();
                let mut next_call_line = None;
                loop {
                    if let Some(sym) = graph.symbol_by_id.get(&walk_id) {
                        chain.push(ShortestPathStep {
                            symbol: sym.clone(),
                            call_line_to_next: next_call_line,
                        });
                    }
                    let Some((from_id, cline)) = prev.get(&walk_id) else {
                        break;
                    };
                    next_call_line = Some(*cline);
                    walk_id = from_id.clone();
                }
                chain.reverse();
                return Some(chain);
            }
            queue.push_back(next_id.clone());
        }
    }
    None
}

pub fn query_project_call_graph(
    project_root: &Path,
    query: &str,
    to_symbol: Option<&str>,
    depth: usize,
    direction: &str,
    file_filter: Option<&str>,
    max_roots: usize,
) -> CallGraphReport {
    let graph = build_project_ast_graph(project_root, file_filter, 4000);
    let mut from_query = query.trim().to_owned();
    let mut to_query = to_symbol
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if to_query.is_none() && from_query.contains("->") {
        let parts: Vec<String> = from_query
            .split("->")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if parts.len() == 2 {
            to_query = Some(parts[1].clone());
            from_query = parts[0].clone();
        }
    }

    let clamped_depth = depth.clamp(1, 5);
    let dir = match direction {
        "callers" | "callees" => direction,
        _ => "both",
    };
    let mut focal_symbols = rank_matching_symbols(&graph, &from_query, true);
    focal_symbols.truncate(max_roots.max(1));

    let callers_trees = if dir == "both" || dir == "callers" {
        focal_symbols
            .iter()
            .map(|s| build_call_tree(&graph, s, true, clamped_depth, 12))
            .collect()
    } else {
        Vec::new()
    };
    let callees_trees = if dir == "both" || dir == "callees" {
        focal_symbols
            .iter()
            .map(|s| build_call_tree(&graph, s, false, clamped_depth, 12))
            .collect()
    } else {
        Vec::new()
    };

    let mut external_callees = HashMap::new();
    for s in &focal_symbols {
        if let Some(ext) = graph.external_calls.get(&s.id) {
            let mut uniq = Vec::new();
            let mut seen = HashSet::new();
            for c in ext {
                let fmt = match &c.qualifier {
                    Some(q) => format!("{q}.{}", c.callee),
                    None => c.callee.clone(),
                };
                if seen.insert(fmt.clone()) {
                    uniq.push(fmt);
                    if uniq.len() >= 20 {
                        break;
                    }
                }
            }
            if !uniq.is_empty() {
                external_callees.insert(s.id.clone(), uniq);
            }
        }
    }

    let shortest_path = if let Some(ref tq) = to_query
        && !focal_symbols.is_empty()
    {
        let mut target_syms = rank_matching_symbols(&graph, tq, true);
        target_syms.truncate(6);
        if target_syms.is_empty() {
            None
        } else {
            find_shortest_call_path(&graph, &focal_symbols, &target_syms)
        }
    } else {
        None
    };

    CallGraphReport {
        project_root: graph.project_root,
        focal_symbols,
        direction: dir.to_owned(),
        depth: clamped_depth,
        callers_trees,
        callees_trees,
        external_callees,
        shortest_path,
        to_symbol_query: to_query,
    }
}

pub fn format_call_graph_report(rep: &CallGraphReport) -> String {
    let mut lines = vec![format!("# AST Call Graph — {}", rep.project_root)];
    if rep.focal_symbols.is_empty() {
        lines.push("No matching callable symbols found in AST index.".into());
        return lines.join("\n");
    }

    if let Some(ref to_q) = rep.to_symbol_query {
        lines.push(String::new());
        lines.push(format!(
            "## Shortest Call Path (`{}` -> `{to_q}`)",
            rep.focal_symbols[0].qualified_name
        ));
        match &rep.shortest_path {
            None => lines.push("  (no static AST call path found)".into()),
            Some(path) if path.is_empty() => {
                lines.push("  (no static AST call path found)".into());
            }
            Some(path) => {
                for (i, step) in path.iter().enumerate() {
                    let prefix = if i == 0 { "  START " } else { "     -> " };
                    let via = step
                        .call_line_to_next
                        .map(|l| format!("  [calls next at L{l}]"))
                        .unwrap_or_default();
                    lines.push(format!(
                        "{prefix}[{}] `{}` ({}:{}-{}){via}",
                        step.symbol.kind,
                        step.symbol.qualified_name,
                        step.symbol.file,
                        step.symbol.line,
                        step.symbol.end_line
                    ));
                }
            }
        }
    }

    fn render_tree(
        node: &CallGraphTreeNode,
        indent: &str,
        edge_label: &str,
        is_root: bool,
        lines: &mut Vec<String>,
    ) {
        let loc = format!("{}:{}", node.symbol.file, node.symbol.line);
        let call_info = if !is_root {
            node.call_line
                .map(|l| format!(" [{edge_label} L{l}]"))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let cyc = if node.cycle { " (cycle)" } else { "" };
        lines.push(format!(
            "{indent}- [{}] `{}` ({loc}){call_info}{cyc}",
            node.symbol.kind, node.symbol.qualified_name
        ));
        let child_indent = format!("{indent}  ");
        for ch in &node.children {
            render_tree(ch, &child_indent, edge_label, false, lines);
        }
    }

    if !rep.callers_trees.is_empty() {
        lines.push(String::new());
        lines.push(format!("## Upstream Callers (depth={})", rep.depth));
        for t in &rep.callers_trees {
            if t.children.is_empty() {
                lines.push(format!(
                    "- [{}] `{}` ({}:{}) — 0 in-repo AST callers",
                    t.symbol.kind, t.symbol.qualified_name, t.symbol.file, t.symbol.line
                ));
            } else {
                render_tree(t, "", "called at", true, &mut lines);
            }
        }
    }

    if !rep.callees_trees.is_empty() {
        lines.push(String::new());
        lines.push(format!("## Downstream Callees (depth={})", rep.depth));
        for t in &rep.callees_trees {
            if t.children.is_empty() {
                lines.push(format!(
                    "- [{}] `{}` ({}:{}) — 0 in-repo AST callees",
                    t.symbol.kind, t.symbol.qualified_name, t.symbol.file, t.symbol.line
                ));
            } else {
                render_tree(t, "", "calls at", true, &mut lines);
            }
            if let Some(ext) = rep.external_callees.get(&t.symbol.id)
                && !ext.is_empty()
            {
                lines.push(format!("  - External / stdlib calls: {}", ext.join(", ")));
            }
        }
    }

    lines.join("\n")
}

pub fn inspect_file_ast_tree(
    project_root: &Path,
    rel_file: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    max_depth: usize,
    max_nodes: usize,
) -> Result<String, String> {
    let rel_path = Path::new(rel_file);
    let full_path = if rel_path.is_absolute() {
        rel_path.to_path_buf()
    } else {
        project_root.join(rel_path)
    };
    let norm_rel = full_path
        .strip_prefix(project_root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| rel_file.replace('\\', "/"));

    if !full_path.is_file() {
        return Err(format!("File not found: {norm_rel}"));
    }
    let ext = full_path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| format!("File '{norm_rel}' has no extension"))?;
    let info = lookup_extension(ext)
        .ok_or_else(|| format!("Unsupported extension '.{ext}' for AST inspection"))?;

    let source =
        fs::read_to_string(&full_path).map_err(|e| format!("read {norm_rel}: {e}"))?;
    let s_line = start_line.unwrap_or(1).max(1);
    let e_line = end_line.unwrap_or(999_999).max(s_line);
    let clamped_depth = max_depth.clamp(1, 14);
    let clamped_nodes = max_nodes.clamp(20, 800);

    let Some(ts_lang) = tree_sitter_language(info.grammar) else {
        // Structural outline dump for non-embedded grammars
        let parsed = analyze_structural_fallback(
            &norm_rel,
            info.display_lang,
            &source,
            0,
            source.len() as u64,
        );
        let mut lines = vec![format!(
            "# Structural AST — {norm_rel} (language={}, symbols={})",
            info.display_lang,
            parsed.symbols.len()
        )];
        for sym in parsed
            .symbols
            .iter()
            .filter(|s| s.end_line >= s_line && s.line <= e_line)
            .take(clamped_nodes)
        {
            lines.push(format!(
                "  ({}) [L{}-L{}] \"{}\"",
                sym.kind, sym.line, sym.end_line, sym.signature
            ));
        }
        return Ok(lines.join("\n"));
    };

    let needs_hip_norm = info.grammar == GrammarKind::Cpp
        && (matches!(
            ext.to_ascii_lowercase().as_str(),
            "hip" | "hiph" | "cu" | "cuh"
        ) || source.contains("__global__")
            || source.contains("<<<"));
    let normalized;
    let parse_input = if needs_hip_norm {
        normalized = normalize_hip_cuda_for_cpp_parser(&source);
        normalized.as_str()
    } else {
        source.as_str()
    };

    let mut parser = Parser::new();
    parser
        .set_language(&ts_lang)
        .map_err(|e| format!("set_language failed: {e}"))?;
    let tree = parser
        .parse(parse_input, None)
        .ok_or_else(|| format!("Tree-sitter failed to parse {norm_rel}"))?;
    let root = tree.root_node();

    let mut lines = vec![format!(
        "# Tree-sitter AST — {norm_rel} (language={}, hasError={})",
        info.display_lang,
        root.has_error()
    )];
    if start_line.is_some() || end_line.is_some() {
        lines.push(format!(
            "Range filter: L{s_line}..L{e_line}, maxDepth={clamped_depth}"
        ));
    }

    let mut emitted = 0usize;
    let mut truncated = false;

    #[allow(clippy::too_many_arguments)]
    fn dump(
        node: Node<'_>,
        field_name: Option<&str>,
        depth: usize,
        source: &str,
        s_line: usize,
        e_line: usize,
        max_depth: usize,
        max_nodes: usize,
        emitted: &mut usize,
        truncated: &mut bool,
        lines: &mut Vec<String>,
    ) {
        if *truncated {
            return;
        }
        let n_start = node.start_position().row + 1;
        let n_end = node.end_position().row + 1;
        if n_end < s_line || n_start > e_line {
            return;
        }
        if *emitted >= max_nodes {
            *truncated = true;
            return;
        }
        *emitted += 1;

        let indent = "  ".repeat(depth);
        let field_prefix = field_name
            .map(|f| format!("{f}: "))
            .unwrap_or_default();
        let pos = format!(
            "[L{}:{}-L{}:{}]",
            n_start,
            node.start_position().column + 1,
            n_end,
            node.end_position().column + 1
        );

        let named = named_children_vec(node);
        let mut preview = String::new();
        if named.is_empty() || is_identifier_kind(node.kind()) {
            let sb = node.start_byte().min(source.len());
            let eb = node.end_byte().min(source.len());
            if sb < eb
                && let Some(slice) = source.get(sb..eb)
            {
                let clean: String = slice
                    .chars()
                    .take(64)
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !clean.is_empty() {
                    preview = format!(" \"{clean}\"");
                }
            }
        }
        let err_flag = if node.kind() == "ERROR" || node.is_missing() {
            " <!SYNTAX_ERROR>"
        } else {
            ""
        };
        lines.push(format!(
            "{indent}{field_prefix}({}) {pos}{preview}{err_flag}",
            node.kind()
        ));

        if depth >= max_depth {
            return;
        }
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let ch = cursor.node();
                if ch.is_named() {
                    dump(
                        ch,
                        cursor.field_name(),
                        depth + 1,
                        source,
                        s_line,
                        e_line,
                        max_depth,
                        max_nodes,
                        emitted,
                        truncated,
                        lines,
                    );
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
    }

    dump(
        root,
        None,
        0,
        &source,
        s_line,
        e_line,
        clamped_depth,
        clamped_nodes,
        &mut emitted,
        &mut truncated,
        &mut lines,
    );
    if truncated {
        lines.push(format!(
            "... (truncated at {clamped_nodes} AST nodes; narrow --lines or --depth for deeper subtree)"
        ));
    }
    Ok(lines.join("\n"))
}
