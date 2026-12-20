use crate::{IngestedSegment, MediaError, decode_image_bytes};
use calamine::{Data, Reader, open_workbook_auto_from_rs};
use quick_xml::Reader as XmlReader;
use quick_xml::events::Event;
use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::sync::Arc;
use zip::ZipArchive;

const MAX_INLINE_DOC_IMAGES: usize = 24;
const MAX_SHEET_ROWS: usize = 250;
const MAX_SHEET_COLS: usize = 32;

pub fn ingest_office_or_archive(
    bytes: &[u8],
    mime_lc: Option<&str>,
    ext_lc: Option<&str>,
    filename_hint: Option<&str>,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let title = filename_hint.unwrap_or("document");

    if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0])
        || matches!(ext_lc, Some("xlsx" | "xls" | "ods"))
        || mime_lc.is_some_and(|m| m.contains("spreadsheet") || m.contains("ms-excel"))
    {
        return ingest_spreadsheet(bytes, title);
    }

    let mut zip = ZipArchive::new(Cursor::new(bytes))
        .map_err(|e| MediaError::Document(format!("invalid archive {title}: {e}")))?;

    let has_word = zip.by_name("word/document.xml").is_ok();
    let has_ppt = zip.by_name("ppt/presentation.xml").is_ok();
    let has_xl = zip.by_name("xl/workbook.xml").is_ok();
    let has_odf = zip.by_name("content.xml").is_ok();
    let has_epub = zip.by_name("META-INF/container.xml").is_ok();

    if has_word || ext_lc == Some("docx") {
        ingest_docx(&mut zip, title)
    } else if has_ppt || ext_lc == Some("pptx") {
        ingest_pptx(&mut zip, title)
    } else if has_xl {
        drop(zip);
        ingest_spreadsheet(bytes, title)
    } else if has_odf {
        ingest_odf(&mut zip, title)
    } else if has_epub || ext_lc == Some("epub") {
        ingest_epub(&mut zip, title)
    } else {
        Err(MediaError::Unsupported(format!(
            "unrecognized ZIP container format in {title}"
        )))
    }
}

fn read_zip_entry_bytes(zip: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Option<Vec<u8>> {
    let f = zip.by_name(name).ok()?;
    let cap = (f.size() as usize).min(32 * 1024 * 1024);
    let mut buf = Vec::with_capacity(cap.min(256 * 1024));
    f.take(32 * 1024 * 1024).read_to_end(&mut buf).ok()?;
    Some(buf)
}

fn read_zip_entry_string(zip: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Option<String> {
    let bytes = read_zip_entry_bytes(zip, name)?;
    String::from_utf8(bytes).ok()
}

fn parse_ooxml_rels(xml: &str, base_dir: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e) | Event::Start(ref e)) => {
                if local_name(e.name().as_ref()) == b"Relationship" {
                    let mut id = None;
                    let mut target = None;
                    for a in e.attributes().flatten() {
                        match local_name(a.key.as_ref()) {
                            b"Id" => id = a.unescape_value().ok().map(|s| s.into_owned()),
                            b"Target" => target = a.unescape_value().ok().map(|s| s.into_owned()),
                            _ => {}
                        }
                    }
                    if let (Some(i), Some(t)) = (id, target) {
                        let resolved = resolve_zip_rel_path(base_dir, &t);
                        map.insert(i, resolved);
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    map
}

fn resolve_zip_rel_path(base_dir: &str, target: &str) -> String {
    if let Some(stripped) = target.strip_prefix('/') {
        return stripped.to_owned();
    }
    let mut parts: Vec<&str> = base_dir
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    for seg in target.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

#[inline]
fn local_name(qname: &[u8]) -> &[u8] {
    qname
        .iter()
        .rposition(|&b| b == b':')
        .map_or(qname, |idx| &qname[idx + 1..])
}

fn ingest_docx(
    zip: &mut ZipArchive<Cursor<&[u8]>>,
    title: &str,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let rels = read_zip_entry_string(zip, "word/_rels/document.xml.rels")
        .map(|x| parse_ooxml_rels(&x, "word"))
        .unwrap_or_default();
    let doc_xml = read_zip_entry_string(zip, "word/document.xml")
        .ok_or_else(|| MediaError::Document(format!("{title}: missing word/document.xml")))?;

    enum DocItem {
        Text(String),
        RelId(String),
    }

    let mut items: Vec<DocItem> = Vec::new();
    let mut cur_text = format!("[Document: {title}]\n");
    let mut in_table = false;
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_cell = String::new();
    let mut in_cell = false;

    let mut reader = XmlReader::from_str(&doc_xml);
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => match local_name(e.name().as_ref()) {
                b"tbl" => in_table = true,
                b"tr" if in_table => cur_row.clear(),
                b"tc" if in_table => {
                    in_cell = true;
                    cur_cell.clear();
                }
                b"blip" => {
                    for a in e.attributes().flatten() {
                        if local_name(a.key.as_ref()) == b"embed"
                            && let Ok(rid) = a.unescape_value()
                        {
                            if !cur_text.trim().is_empty() {
                                items.push(DocItem::Text(std::mem::take(&mut cur_text)));
                            }
                            items.push(DocItem::RelId(rid.into_owned()));
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Empty(ref e)) => match local_name(e.name().as_ref()) {
                b"tab" => {
                    if in_cell {
                        cur_cell.push('\t');
                    } else {
                        cur_text.push('\t');
                    }
                }
                b"br" | b"cr" => {
                    if in_cell {
                        cur_cell.push(' ');
                    } else {
                        cur_text.push('\n');
                    }
                }
                b"blip" => {
                    for a in e.attributes().flatten() {
                        if local_name(a.key.as_ref()) == b"embed"
                            && let Ok(rid) = a.unescape_value()
                        {
                            if !cur_text.trim().is_empty() {
                                items.push(DocItem::Text(std::mem::take(&mut cur_text)));
                            }
                            items.push(DocItem::RelId(rid.into_owned()));
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Text(ref t)) => {
                if let Ok(s) = t.unescape() {
                    if in_cell {
                        cur_cell.push_str(&s);
                    } else {
                        cur_text.push_str(&s);
                    }
                }
            }
            Ok(Event::End(ref e)) => match local_name(e.name().as_ref()) {
                b"p" => {
                    if in_cell {
                        if !cur_cell.ends_with(' ') && !cur_cell.is_empty() {
                            cur_cell.push(' ');
                        }
                    } else if !cur_text.ends_with('\n') {
                        cur_text.push('\n');
                    }
                }
                b"tc" if in_table => {
                    in_cell = false;
                    cur_row.push(cur_cell.trim().replace('|', "\\|"));
                }
                b"tr" if in_table && !cur_row.is_empty() => {
                    cur_text.push_str("| ");
                    cur_text.push_str(&cur_row.join(" | "));
                    cur_text.push_str(" |\n");
                }
                b"tbl" => {
                    in_table = false;
                    cur_text.push('\n');
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    if !cur_text.trim().is_empty() {
        items.push(DocItem::Text(cur_text));
    }

    let mut out = Vec::with_capacity(items.len());
    let mut img_count = 0usize;
    for item in items {
        match item {
            DocItem::Text(t) => out.push(IngestedSegment::Text(t)),
            DocItem::RelId(rid) => {
                if img_count < MAX_INLINE_DOC_IMAGES
                    && let Some(path) = rels.get(&rid)
                    && let Some(img_bytes) = read_zip_entry_bytes(zip, path)
                    && let Ok(img) = decode_image_bytes(&img_bytes, None)
                {
                    out.push(IngestedSegment::Image(Arc::new(img)));
                    img_count += 1;
                }
            }
        }
    }

    if out.is_empty() {
        out.push(IngestedSegment::Text(format!("[Document: {title}] (empty)")));
    }
    Ok(out)
}

fn ingest_pptx(
    zip: &mut ZipArchive<Cursor<&[u8]>>,
    title: &str,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let mut slide_names: Vec<String> = (0..zip.len())
        .filter_map(|i| zip.by_index(i).ok().map(|f| f.name().to_owned()))
        .filter(|n| n.starts_with("ppt/slides/slide") && n.ends_with(".xml"))
        .collect();
    slide_names.sort_by_key(|n| {
        n.trim_start_matches("ppt/slides/slide")
            .trim_end_matches(".xml")
            .parse::<usize>()
            .unwrap_or(usize::MAX)
    });

    let total = slide_names.len();
    let mut out = Vec::with_capacity(total * 2);
    let mut img_count = 0usize;

    for (idx, sname) in slide_names.iter().enumerate() {
        let slide_no = idx + 1;
        let rel_name = sname.replace("ppt/slides/", "ppt/slides/_rels/") + ".rels";
        let rels = read_zip_entry_string(zip, &rel_name)
            .map(|x| parse_ooxml_rels(&x, "ppt/slides"))
            .unwrap_or_default();
        let Some(xml) = read_zip_entry_string(zip, sname) else {
            continue;
        };

        let mut text = format!("[Presentation: {title} — Slide {slide_no}/{total}]\n");
        let mut rids = Vec::new();
        let mut reader = XmlReader::from_str(&xml);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(ref e) | Event::Empty(ref e)) => {
                    if local_name(e.name().as_ref()) == b"blip" {
                        for a in e.attributes().flatten() {
                            if local_name(a.key.as_ref()) == b"embed"
                                && let Ok(rid) = a.unescape_value()
                            {
                                rids.push(rid.into_owned());
                            }
                        }
                    }
                }
                Ok(Event::Text(ref t)) => {
                    if let Ok(s) = t.unescape() {
                        text.push_str(&s);
                    }
                }
                Ok(Event::End(ref e)) => {
                    if local_name(e.name().as_ref()) == b"p" && !text.ends_with('\n') {
                        text.push('\n');
                    }
                }
                Ok(Event::Eof) | Err(_) => break,
                _ => {}
            }
            buf.clear();
        }
        out.push(IngestedSegment::Text(text));
        for rid in rids {
            if img_count < MAX_INLINE_DOC_IMAGES
                && let Some(path) = rels.get(&rid)
                && let Some(ib) = read_zip_entry_bytes(zip, path)
                && let Ok(img) = decode_image_bytes(&ib, None)
            {
                out.push(IngestedSegment::Image(Arc::new(img)));
                img_count += 1;
            }
        }
    }

    if out.is_empty() {
        return Err(MediaError::Document(format!("{title}: no slides found")));
    }
    Ok(out)
}

fn ingest_odf(
    zip: &mut ZipArchive<Cursor<&[u8]>>,
    title: &str,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let xml = read_zip_entry_string(zip, "content.xml")
        .ok_or_else(|| MediaError::Document(format!("{title}: missing content.xml")))?;
    let mut text = format!("[Document: {title}]\n");
    let mut media_paths = Vec::new();
    let mut reader = XmlReader::from_str(&xml);
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e) | Event::Empty(ref e)) => {
                if local_name(e.name().as_ref()) == b"image" {
                    for a in e.attributes().flatten() {
                        if local_name(a.key.as_ref()) == b"href"
                            && let Ok(href) = a.unescape_value()
                        {
                            media_paths.push(href.into_owned());
                        }
                    }
                }
            }
            Ok(Event::Text(ref t)) => {
                if let Ok(s) = t.unescape() {
                    text.push_str(&s);
                }
            }
            Ok(Event::End(ref e)) => {
                if matches!(local_name(e.name().as_ref()), b"p" | b"h" | b"table-row")
                    && !text.ends_with('\n')
                {
                    text.push('\n');
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    let mut out = vec![IngestedSegment::Text(text)];
    for path in media_paths.into_iter().take(MAX_INLINE_DOC_IMAGES) {
        if let Some(ib) = read_zip_entry_bytes(zip, &path)
            && let Ok(img) = decode_image_bytes(&ib, None)
        {
            out.push(IngestedSegment::Image(Arc::new(img)));
        }
    }
    Ok(out)
}

fn ingest_epub(
    zip: &mut ZipArchive<Cursor<&[u8]>>,
    title: &str,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let mut html_entries: Vec<String> = (0..zip.len())
        .filter_map(|i| zip.by_index(i).ok().map(|f| f.name().to_owned()))
        .filter(|n| n.ends_with(".xhtml") || n.ends_with(".html") || n.ends_with(".htm"))
        .collect();
    html_entries.sort();

    let mut combined = format!("[EPUB: {title}]\n");
    for entry in html_entries {
        if let Some(raw) = read_zip_entry_string(zip, &entry) {
            let clean = extract_html_text(&raw);
            if !clean.trim().is_empty() {
                combined.push_str(&clean);
                combined.push_str("\n\n");
            }
        }
        if combined.len() >= 256 * 1024 {
            combined.push_str("...[EPUB truncated at 256 KiB]");
            break;
        }
    }
    Ok(vec![IngestedSegment::Text(combined)])
}

pub fn ingest_spreadsheet(bytes: &[u8], title: &str) -> Result<Vec<IngestedSegment>, MediaError> {
    let mut wb = open_workbook_auto_from_rs(Cursor::new(bytes))
        .map_err(|e| MediaError::Document(format!("spreadsheet {title}: {e}")))?;
    let names = wb.sheet_names();
    let mut out = format!("[Spreadsheet: {title} ({} sheet(s))]\n", names.len());

    for name in names {
        let Ok(range) = wb.worksheet_range(&name) else {
            continue;
        };
        let (rows, cols) = range.get_size();
        out.push_str(&format!("\n### Sheet: {name} ({rows}x{cols})\n"));
        if rows == 0 || cols == 0 {
            out.push_str("(empty sheet)\n");
            continue;
        }
        let show_cols = cols.min(MAX_SHEET_COLS);
        for (r_idx, row) in range.rows().take(MAX_SHEET_ROWS).enumerate() {
            out.push_str("| ");
            for c_idx in 0..show_cols {
                if c_idx > 0 {
                    out.push_str(" | ");
                }
                let cell_str = match row.get(c_idx) {
                    Some(Data::Empty) | None => String::new(),
                    Some(Data::String(s)) => s.trim().replace('|', "\\|").replace('\n', " "),
                    Some(other) => other.to_string().replace('|', "\\|"),
                };
                out.push_str(&cell_str);
            }
            out.push_str(" |\n");
            if r_idx == 0 {
                out.push('|');
                for _ in 0..show_cols {
                    out.push_str(" --- |");
                }
                out.push('\n');
            }
        }
        if rows > MAX_SHEET_ROWS {
            out.push_str(&format!(
                "...({} additional rows omitted)\n",
                rows - MAX_SHEET_ROWS
            ));
        }
    }
    Ok(vec![IngestedSegment::Text(out)])
}

pub fn format_delimited_table(text: &str, delim: u8, title: &str) -> String {
    let dchar = delim as char;
    let mut out = format!("[Table: {title}]\n");
    let mut total_rows = 0usize;
    for (idx, line) in text.lines().enumerate() {
        total_rows += 1;
        if idx >= MAX_SHEET_ROWS {
            continue;
        }
        let cols: Vec<String> = line
            .split(dchar)
            .take(MAX_SHEET_COLS)
            .map(|c| c.trim().trim_matches('"').replace('|', "\\|"))
            .collect();
        out.push_str("| ");
        out.push_str(&cols.join(" | "));
        out.push_str(" |\n");
        if idx == 0 {
            out.push('|');
            for _ in 0..cols.len().max(1) {
                out.push_str(" --- |");
            }
            out.push('\n');
        }
    }
    if total_rows > MAX_SHEET_ROWS {
        out.push_str(&format!(
            "...({} additional rows omitted)\n",
            total_rows - MAX_SHEET_ROWS
        ));
    }
    out
}

pub fn extract_html_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(64 * 1024));
    let mut in_tag = false;
    let mut tag_buf = String::with_capacity(32);
    let mut skip_depth = 0usize;

    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let t = tag_buf.trim().to_ascii_lowercase();
                let name = t.split_whitespace().next().unwrap_or("");
                if matches!(name, "script" | "style" | "noscript") && !t.ends_with('/') {
                    skip_depth += 1;
                } else if matches!(name, "/script" | "/style" | "/noscript") {
                    skip_depth = skip_depth.saturating_sub(1);
                } else if skip_depth == 0
                    && matches!(
                        name,
                        "p" | "/p" | "br" | "br/" | "div" | "/div" | "li" | "tr" | "/h1" | "/h2"
                            | "/h3" | "/h4"
                    )
                    && !out.ends_with('\n')
                {
                    out.push('\n');
                }
            } else if tag_buf.len() < 48 {
                tag_buf.push(ch);
            }
            continue;
        }
        if skip_depth == 0 {
            out.push(ch);
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
}

pub fn strip_rtf(rtf: &str) -> String {
    let mut out = String::with_capacity(rtf.len() / 2);
    let bytes = rtf.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'}' => i += 1,
            b'\\' => {
                i += 1;
                if i < bytes.len() && matches!(bytes[i], b'\\' | b'{' | b'}') {
                    out.push(bytes[i] as char);
                    i += 1;
                } else {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word = &rtf[start..i];
                    if matches!(word, "par" | "line") {
                        out.push('\n');
                    } else if word == "tab" {
                        out.push('\t');
                    }
                    if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    if i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                }
            }
            b'\r' | b'\n' => i += 1,
            b => {
                out.push(b as char);
                i += 1;
            }
        }
    }
    out
}
