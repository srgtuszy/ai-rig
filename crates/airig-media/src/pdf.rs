use crate::{IngestedSegment, MediaError, RgbImageU8};
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdfMode {
    /// Default: renders the first `max_visual_pages` selected pages via `hayro` AND anchors
    /// digital selectable text alongside each page, falling back to structured text beyond `max_visual_pages`.
    Hybrid,
    /// Pure visual VLM mode: rasterizes selected pages up to `max_visual_pages` with no text anchor.
    Vision,
    /// Pure fast digital text extraction via `lopdf` (auto-rasterizes a page only if it has 0 selectable glyphs).
    Text,
}

impl PdfMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hybrid" | "auto" => Some(Self::Hybrid),
            "vision" | "image" | "visual" => Some(Self::Vision),
            "text" | "fast" => Some(Self::Text),
            _ => None,
        }
    }
}

/// 1-indexed inclusive page range set (e.g. `"1-8,12,15-16"`).
#[derive(Clone, Debug, Default)]
pub struct PageRange {
    spans: Vec<(usize, usize)>,
}

impl PageRange {
    pub fn parse(spec: &str) -> Result<Self, MediaError> {
        let mut spans = Vec::new();
        for tok in spec.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Some((a, b)) = t.split_once('-') {
                let s: usize = a
                    .trim()
                    .parse()
                    .map_err(|_| MediaError::Pdf(format!("invalid page range '{t}'")))?;
                let e: usize = b
                    .trim()
                    .parse()
                    .map_err(|_| MediaError::Pdf(format!("invalid page range '{t}'")))?;
                if s == 0 || e < s {
                    return Err(MediaError::Pdf(format!(
                        "page numbers are 1-indexed and start <= end in '{t}'"
                    )));
                }
                spans.push((s, e));
            } else {
                let p: usize = t
                    .parse()
                    .map_err(|_| MediaError::Pdf(format!("invalid page number '{t}'")))?;
                if p == 0 {
                    return Err(MediaError::Pdf("page numbers are 1-indexed".into()));
                }
                spans.push((p, p));
            }
        }
        Ok(Self { spans })
    }

    pub fn contains(&self, page_1based: usize) -> bool {
        self.spans.is_empty()
            || self
                .spans
                .iter()
                .any(|&(s, e)| page_1based >= s && page_1based <= e)
    }
}

#[derive(Clone, Debug)]
pub struct PdfIngestOptions {
    pub mode: PdfMode,
    pub pages: Option<PageRange>,
    pub max_visual_pages: usize,
    pub dpi: f32,
}

impl Default for PdfIngestOptions {
    fn default() -> Self {
        Self {
            mode: PdfMode::Hybrid,
            pages: None,
            max_visual_pages: 16,
            dpi: 144.0,
        }
    }
}

pub fn ingest_pdf(
    bytes: &[u8],
    filename_hint: Option<&str>,
    opts: &PdfIngestOptions,
) -> Result<Vec<IngestedSegment>, MediaError> {
    let title = filename_hint.unwrap_or("document.pdf");
    let pdf_arc = Arc::new(bytes.to_vec());
    let hayro_pdf = Pdf::new(pdf_arc)
        .map_err(|e| MediaError::Pdf(format!("hayro failed to open {title}: {e:?}")))?;
    let pages = hayro_pdf.pages();
    let total_pages = pages.len();
    if total_pages == 0 {
        return Err(MediaError::Pdf(format!("{title} contains 0 pages")));
    }

    let lopdf_doc = lopdf::Document::load_mem(bytes).ok();
    let render_cache = RenderCache::new();
    let interp_settings = InterpreterSettings::default();
    let render_settings = RenderSettings::default();
    let base_scale = (opts.dpi.clamp(72.0, 300.0)) / 72.0;

    let mut out: Vec<IngestedSegment> = Vec::with_capacity(total_pages * 2);
    let mut visual_emitted = 0usize;

    for (idx, page) in pages.iter().enumerate() {
        let page_num = idx + 1;
        if let Some(ref pr) = opts.pages
            && !pr.contains(page_num)
        {
            continue;
        }

        let extracted_text = lopdf_doc
            .as_ref()
            .and_then(|d| d.extract_text(&[page_num as u32]).ok())
            .map(|s| normalize_pdf_text(&s))
            .unwrap_or_default();
        let has_meaningful_text = extracted_text.chars().filter(|c| !c.is_whitespace()).count() >= 12;

        let want_visual = match opts.mode {
            PdfMode::Hybrid | PdfMode::Vision => visual_emitted < opts.max_visual_pages,
            PdfMode::Text => !has_meaningful_text && visual_emitted < opts.max_visual_pages,
        };

        let mut header = format!("[PDF: {title} — Page {page_num}/{total_pages}]");
        if want_visual {
            let (pw, ph) = page.render_dimensions();
            let max_dim = pw.max(ph).max(1.0);
            let capped_scale = base_scale.min(1800.0 / max_dim).max(0.5);
            let pix_settings = PixmapSettings {
                x_scale: capped_scale,
                y_scale: capped_scale,
                bg_color: WHITE,
            };
            let pixmap = render(
                page,
                &render_cache,
                &interp_settings,
                &render_settings,
                &pix_settings,
            );
            let w = pixmap.width() as u32;
            let h = pixmap.height() as u32;
            if w > 0 && h > 0 {
                let raw = pixmap.data_as_u8_slice();
                let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
                for px in raw.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                }
                if let Ok(rgb_img) = RgbImageU8::from_rgb(w, h, rgb) {
                    out.push(IngestedSegment::Text(header.clone()));
                    out.push(IngestedSegment::Image(Arc::new(rgb_img)));
                    visual_emitted += 1;
                    if opts.mode == PdfMode::Hybrid && !extracted_text.is_empty() {
                        out.push(IngestedSegment::Text(format!(
                            "[Extracted text — Page {page_num}/{total_pages}]\n{extracted_text}"
                        )));
                    }
                    continue;
                }
            }
        }

        if !extracted_text.is_empty() {
            header.push('\n');
            header.push_str(&extracted_text);
            out.push(IngestedSegment::Text(header));
        } else {
            header.push_str("\n(blank or non-text page outside visual render cap)");
            out.push(IngestedSegment::Text(header));
        }
    }

    if out.is_empty() {
        return Err(MediaError::Pdf(format!(
            "no pages matched requested page filter in {title} (total pages: {total_pages})"
        )));
    }
    Ok(out)
}

fn normalize_pdf_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(32 * 1024));
    let mut blank_run = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(trimmed);
        }
        if out.len() >= 64 * 1024 {
            out.push_str("\n...[page text truncated at 64 KiB]");
            break;
        }
    }
    out
}
