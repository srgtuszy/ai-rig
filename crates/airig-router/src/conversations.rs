use airig_gguf::resolve_cache_home;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_CONVERSATIONS: usize = 500;
const MAX_TITLE_CHARS: usize = 160;
const MAX_PREVIEW_CHARS: usize = 180;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConversationRecord {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub settings: Value,
    #[serde(default)]
    pub messages: Vec<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub session_id: String,
    pub pinned: bool,
    pub created_at: u64,
    pub updated_at: u64,
    pub message_count: usize,
    pub preview: String,
}

pub struct LocalConversationStore {
    dir: PathBuf,
    max_items: usize,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

fn extract_preview(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        let text = msg
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(t) = text {
            let collapsed = t.split_whitespace().collect::<Vec<_>>().join(" ");
            return truncate_chars(&collapsed, MAX_PREVIEW_CHARS);
        }
        if let Some(atts) = msg.get("attachments").and_then(Value::as_array)
            && !atts.is_empty()
        {
            let names: Vec<&str> = atts
                .iter()
                .filter_map(|a| a.get("filename").and_then(Value::as_str))
                .take(2)
                .collect();
            if !names.is_empty() {
                return truncate_chars(&format!("[Attachment: {}]", names.join(", ")), MAX_PREVIEW_CHARS);
            }
        }
    }
    String::new()
}

impl LocalConversationStore {
    pub fn from_env() -> Self {
        let dir = std::env::var("AIRIG_CONVERSATIONS_DIR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| resolve_cache_home().join("conversations"));
        let max_items = std::env::var("AIRIG_MAX_CONVERSATIONS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_CONVERSATIONS);
        let _ = std::fs::create_dir_all(&dir);
        Self { dir, max_items }
    }

    pub fn with_dir(dir: PathBuf, max_items: usize) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        Self {
            dir,
            max_items: max_items.max(1),
        }
    }

    pub fn sanitize_id(raw: &str) -> Option<&str> {
        let trimmed = raw.trim();
        if trimmed.len() < 3 || trimmed.len() > 80 {
            return None;
        }
        if !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return None;
        }
        Some(trimmed)
    }

    fn record_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    pub fn upsert(&self, mut record: ConversationRecord) -> Result<ConversationRecord, String> {
        let id = Self::sanitize_id(&record.id)
            .ok_or_else(|| format!("invalid conversation id '{}'", record.id))?
            .to_owned();
        record.id = id.clone();

        let now = unix_ms();
        if record.created_at == 0 {
            record.created_at = self
                .get(&id)
                .map(|existing| existing.created_at)
                .filter(|&ts| ts > 0)
                .unwrap_or(now);
        }
        if record.updated_at == 0 {
            record.updated_at = now;
        }
        if record.session_id.trim().is_empty() {
            record.session_id = format!("chat-{id}");
        }
        let clean_title = record.title.trim();
        record.title = if clean_title.is_empty() {
            "New Conversation".to_owned()
        } else {
            truncate_chars(clean_title, MAX_TITLE_CHARS)
        };

        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("create conversations dir: {e}"))?;
        let payload = serde_json::to_vec_pretty(&record)
            .map_err(|e| format!("serialize conversation: {e}"))?;
        let target = self.record_path(&id);
        let tmp = self.dir.join(format!(
            "{id}.json.tmp.{}.{}",
            std::process::id(),
            now
        ));
        std::fs::write(&tmp, &payload).map_err(|e| format!("write conversation: {e}"))?;
        std::fs::rename(&tmp, &target).map_err(|e| format!("commit conversation: {e}"))?;

        self.enforce_limit(Some(&id));
        Ok(record)
    }

    pub fn get(&self, id: &str) -> Option<ConversationRecord> {
        let clean = Self::sanitize_id(id)?;
        let raw = std::fs::read(self.record_path(clean)).ok()?;
        serde_json::from_slice(&raw).ok()
    }

    pub fn list(&self) -> Vec<ConversationSummary> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read(&p)
                && let Ok(rec) = serde_json::from_slice::<ConversationRecord>(&raw)
            {
                let preview = extract_preview(&rec.messages);
                out.push(ConversationSummary {
                    id: rec.id,
                    title: rec.title,
                    model: rec.model,
                    cwd: rec.cwd,
                    session_id: rec.session_id,
                    pinned: rec.pinned,
                    created_at: rec.created_at,
                    updated_at: rec.updated_at,
                    message_count: rec.messages.len(),
                    preview,
                });
            }
        }
        out.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        out
    }

    pub fn delete(&self, id: &str) -> Option<String> {
        let clean = Self::sanitize_id(id)?;
        let path = self.record_path(clean);
        if path.is_file() && std::fs::remove_file(&path).is_ok() {
            Some(clean.to_owned())
        } else {
            None
        }
    }

    pub fn clear(&self, include_pinned: bool) -> usize {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return 0;
        };
        let mut deleted = 0usize;
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if !include_pinned
                && let Ok(raw) = std::fs::read(&p)
                && let Ok(rec) = serde_json::from_slice::<ConversationRecord>(&raw)
                && rec.pinned
            {
                continue;
            }
            if std::fs::remove_file(&p).is_ok() {
                deleted += 1;
            }
        }
        deleted
    }

    fn enforce_limit(&self, keep_id: Option<&str>) {
        let list = self.list();
        if list.len() <= self.max_items {
            return;
        }
        let mut overflow = list.len() - self.max_items;
        // Evict oldest unpinned entries first, then oldest pinned entries if needed.
        for item in list.iter().rev() {
            if overflow == 0 {
                break;
            }
            if keep_id == Some(item.id.as_str()) {
                continue;
            }
            if std::fs::remove_file(self.record_path(&item.id)).is_ok() {
                overflow -= 1;
            }
        }
    }
}
