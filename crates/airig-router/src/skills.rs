use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub dir: PathBuf,
    pub skill_md: PathBuf,
}

#[derive(Debug, Deserialize)]
struct SkillFrontmatter {
    name: String,
    description: String,
    #[serde(default)]
    #[serde(rename = "disable-model-invocation")]
    disable_model_invocation: bool,
}

pub fn default_skill_roots() -> Vec<PathBuf> {
    default_skill_roots_for_cwd(None)
}

pub fn default_skill_roots_for_cwd(cwd: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(explicit) = std::env::var("AIRIG_SKILLS_DIR") {
        for part in explicit.split(':') {
            let p = PathBuf::from(part.trim());
            if !p.as_os_str().is_empty() && p.is_dir() {
                roots.push(p);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let home = PathBuf::from(home);
        for rel in [
            ".agents/skills",
            ".config/opencode/skills",
            ".claude/skills",
            ".pi/agent/skills",
        ] {
            let p = home.join(rel);
            if p.is_dir() {
                roots.push(p);
            }
        }
    }
    let start_dir = cwd
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok());
    if let Some(base) = start_dir {
        let mut cur = Some(base.as_path());
        while let Some(dir) = cur {
            for rel in [".agents/skills", ".opencode/skills", ".pi/skills"] {
                let p = dir.join(rel);
                if p.is_dir() {
                    roots.push(p);
                }
            }
            if dir.join(".git").exists() {
                break;
            }
            cur = dir.parent();
        }
    }
    roots.sort();
    roots.dedup();
    roots
}

pub fn discover_skills() -> Vec<SkillEntry> {
    discover_skills_for_cwd(None)
}

pub fn discover_skills_for_cwd(cwd: Option<&Path>) -> Vec<SkillEntry> {
    let roots = default_skill_roots_for_cwd(cwd);
    discover_skills_from_roots(&roots)
}

pub fn discover_skills_from_roots(roots: &[PathBuf]) -> Vec<SkillEntry> {
    let mut map: BTreeMap<String, SkillEntry> = BTreeMap::new();
    for root in roots {
        let mut found = Vec::new();
        scan_dir(root, 0, &mut found);
        for (dir, skill_md) in found {
            if let Some(entry) = parse_skill(&dir, &skill_md) {
                map.insert(entry.name.clone(), entry);
            }
        }
    }
    let mut entries: Vec<SkillEntry> = map.into_values().collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

fn scan_dir(dir: &Path, depth: usize, out: &mut Vec<(PathBuf, PathBuf)>) {
    if depth > 6 {
        return;
    }
    let skill_md = dir.join("SKILL.md");
    if skill_md.is_file() {
        out.push((dir.to_path_buf(), skill_md));
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "node_modules" {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            scan_dir(&path, depth + 1, out);
        }
    }
}

fn parse_skill(dir: &Path, skill_md: &Path) -> Option<SkillEntry> {
    let content = std::fs::read_to_string(skill_md).ok()?;
    let (yaml, _body) = split_frontmatter(&content)?;
    let fm: SkillFrontmatter = serde_yaml::from_str(yaml).ok()?;
    let name = fm.name.trim().to_owned();
    let description = fm.description.trim().to_owned();
    if !is_valid_skill_name(&name) || description.is_empty() || description.len() > 1024 {
        return None;
    }
    if fm.disable_model_invocation {
        return None;
    }
    Some(SkillEntry {
        name,
        description,
        dir: dir.to_path_buf(),
        skill_md: skill_md.to_path_buf(),
    })
}

fn split_frontmatter(content: &str) -> Option<(&str, &str)> {
    let mut lines = content.split_inclusive('\n');
    let first = lines.next()?;
    if first.trim_end_matches(['\r', '\n']).trim() != "---" {
        return None;
    }
    let mut offset = first.len();
    for line in content[offset..].split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.trim() == "---" {
            let body_start = offset + line.len();
            return Some((&content[first.len()..offset], &content[body_start..]));
        }
        offset += line.len();
    }
    None
}

pub fn is_valid_skill_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 {
        return false;
    }
    let bytes = name.as_bytes();
    if !matches!(bytes.first(), Some(b'a'..=b'z')) {
        return false;
    }
    if !matches!(bytes.last(), Some(b'a'..=b'z' | b'0'..=b'9')) {
        return false;
    }
    let mut prev_hyphen = false;
    for &b in bytes {
        if b == b'-' {
            if prev_hyphen {
                return false;
            }
            prev_hyphen = true;
        } else if b.is_ascii_lowercase() || b.is_ascii_digit() {
            prev_hyphen = false;
        } else {
            return false;
        }
    }
    true
}

pub fn available_skills_block() -> Option<String> {
    available_skills_block_for_cwd(None)
}

pub fn available_skills_block_for_cwd(cwd: Option<&Path>) -> Option<String> {
    let skills = discover_skills_for_cwd(cwd);
    if skills.is_empty() {
        return None;
    }
    let mut out = String::new();
    out.push_str(
        "The following Agent Skills are installed on this host. Each entry gives only the routing description. When a user request matches one, call the `skill` tool with {\"name\":\"<skill name>\"} (or `read` on its <location>) to read its full SKILL.md before acting. Supporting files inside the skill directory can be loaded by passing a relative path in the `file` parameter.\n\n<available_skills>\n",
    );
    for s in &skills {
        out.push_str("<skill>\n");
        out.push_str(&format!("<name>{}</name>\n", xml_escape(&s.name)));
        out.push_str(&format!(
            "<description>{}</description>\n",
            xml_escape(&s.description)
        ));
        out.push_str(&format!(
            "<location>{}</location>\n",
            xml_escape(&s.skill_md.display().to_string())
        ));
        out.push_str("</skill>\n");
    }
    out.push_str("</available_skills>");
    Some(out)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

pub fn load_skill_file(name: &str, file: Option<&str>) -> Result<(String, bool), String> {
    load_skill_file_for_cwd(name, file, None)
}

pub fn load_skill_file_for_cwd(
    name: &str,
    file: Option<&str>,
    cwd: Option<&Path>,
) -> Result<(String, bool), String> {
    let skills = discover_skills_for_cwd(cwd);
    let entry = skills
        .iter()
        .find(|s| s.name == name)
        .ok_or_else(|| format!("Unknown skill '{name}'"))?;
    load_skill_file_from_entry(entry, file)
}

fn load_skill_file_from_entry(entry: &SkillEntry, file: Option<&str>) -> Result<(String, bool), String> {
    let rel = file.unwrap_or("SKILL.md").trim();
    if rel.is_empty() {
        return Err("Skill file path cannot be empty".into());
        }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err("Skill file path must be relative".into());
        }
    for comp in rel_path.components() {
        if matches!(comp, std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)) {
            return Err("Skill file path must not contain '..' or absolute components".into());
        }
    }
    let canonical_dir = std::fs::canonicalize(&entry.dir)
        .map_err(|e| format!("canonicalize skill dir {}: {e}", entry.dir.display()))?;
    let candidate = entry.dir.join(rel_path);
    let canonical = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("resolve skill file '{rel}': {e}"))?;
    if !canonical.starts_with(&canonical_dir) {
        return Err("Skill file path escapes the skill directory".into());
    }
    let content = std::fs::read_to_string(&canonical)
        .map_err(|e| format!("read skill file {}: {e}", canonical.display()))?;
    let truncated = content.len() > 128 * 1024;
    let out = if truncated {
        let mut end = 128 * 1024;
        while end > 0 && !content.is_char_boundary(end) {
            end -= 1;
        }
        content[..end].to_owned()
    } else {
        content
    };
    Ok((out, truncated))
}

pub fn skill_tool_descriptor() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Skill name from <available_skills>."
            },
            "file": {
                "type": "string",
                "description": "Optional relative file path inside the skill directory (default 'SKILL.md')."
            }
        },
        "required": ["name"]
    })
}

pub fn skill_metadata(name: &str) -> Option<Value> {
    skill_metadata_for_cwd(name, None)
}

pub fn skill_metadata_for_cwd(name: &str, cwd: Option<&Path>) -> Option<Value> {
    let skills = discover_skills_for_cwd(cwd);
    let entry = skills.iter().find(|s| s.name == name)?;
    Some(json!({
        "skill": entry.name,
        "skill_dir": entry.dir.display().to_string(),
        "skill_md": entry.skill_md.display().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_skill_dir(tag: &str) -> PathBuf {
        let unique = format!(
            "airig-skills-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(format!("{unique}-{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn validates_skill_names() {
        assert!(is_valid_skill_name("web-browser-bot-bypass"));
        assert!(is_valid_skill_name("a"));
        assert!(is_valid_skill_name("a1-b2"));
        assert!(!is_valid_skill_name(""));
        assert!(!is_valid_skill_name("Upper"));
        assert!(!is_valid_skill_name("-leading"));
        assert!(!is_valid_skill_name("trailing-"));
        assert!(!is_valid_skill_name("double--hyphen"));
        assert!(!is_valid_skill_name("has_underscore"));
    }

    #[test]
    fn discovers_and_loads_skill_files_with_containment() {
        let root = temp_skill_dir("root");
        let skill_dir = root.join("demo-skill");
        std::fs::create_dir_all(skill_dir.join("references")).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: demo-skill\ndescription: Test skill for discovery. Use when testing.\n---\n\n# Demo\n",
        )
        .unwrap();
        std::fs::write(skill_dir.join("references").join("note.md"), "reference body").unwrap();
        let entries = discover_skills_from_roots(&[root.clone()]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "demo-skill");
        assert_eq!(entries[0].description, "Test skill for discovery. Use when testing.");
        let (content, truncated) = load_skill_file_from_entry(&entries[0], None).unwrap();
        assert!(content.contains("# Demo"));
        assert!(!truncated);
        let (ref_content, _) = load_skill_file_from_entry(&entries[0], Some("references/note.md")).unwrap();
        assert_eq!(ref_content, "reference body");
        assert!(load_skill_file_from_entry(&entries[0], Some("../escape.md")).is_err());
        assert!(load_skill_file_from_entry(&entries[0], Some("/etc/passwd")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn catalog_includes_repo_skill() {
        let catalog = available_skills_block().expect("catalog");
        assert!(catalog.contains("<available_skills>"));
        assert!(catalog.contains("web-browser-bot-bypass"));
        assert!(catalog.contains("Load bot-protected web pages"));
    }

    #[test]
    fn rejects_disable_model_invocation_skills() {
        let root = temp_skill_dir("hidden");
        let skill_dir = root.join("hidden-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: hidden-skill\ndescription: Hidden skill.\ndisable-model-invocation: true\n---\n\n# Hidden\n",
        )
        .unwrap();
        let entries = discover_skills_from_roots(&[root.clone()]);
        assert!(entries.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
