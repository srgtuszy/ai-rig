use ahash::AHashMap;
use airig_hip::{DeviceBuffer, HipError, HipStream};
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

const SNAPSHOT_MAGIC: &[u8; 4] = b"AIRS";
const SNAPSHOT_VERSION_V1: u32 = 1;
const SNAPSHOT_VERSION_V2: u32 = 2;
const SNAPSHOT_HEADER_V1_LEN: usize = 80;
const SNAPSHOT_HEADER_V2_LEN: usize = 96;
const SNAPSHOT_MM_TRAILER_MAGIC: &[u8; 8] = b"AIRSMM01";
const SNAPSHOT_MM_SPAN_BYTES: usize = 56;

/// Lightweight metadata describing an injected multimodal visual token span inside a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSpanMeta {
    pub token_start: usize,
    pub token_len: usize,
    pub llm_h: u32,
    pub llm_w: u32,
    pub content_sha256: [u8; 32],
}

impl MediaSpanMeta {
    #[inline]
    pub fn token_end(&self) -> usize {
        self.token_start + self.token_len
    }

    /// Net M-RoPE position delta contributed by a 2D image (`T' = 1, H' = llm_h, W' = llm_w`).
    #[inline]
    pub fn mrope_delta(&self) -> i32 {
        let max_side = 1u32.max(self.llm_h).max(self.llm_w) as i32;
        max_side - (self.token_len as i32)
    }
}

/// Serialize optional multimodal span metadata (`AIRSMM01`) for `.airs` snapshots.
pub fn encode_media_spans_trailer(mrope_pos_delta: i32, spans: &[MediaSpanMeta], dst: &mut Vec<u8>) {
    if spans.is_empty() && mrope_pos_delta == 0 {
        return;
    }
    dst.reserve(16 + spans.len() * SNAPSHOT_MM_SPAN_BYTES);
    dst.extend_from_slice(SNAPSHOT_MM_TRAILER_MAGIC);
    dst.extend_from_slice(&mrope_pos_delta.to_le_bytes());
    dst.extend_from_slice(&(spans.len() as u32).to_le_bytes());
    for sp in spans {
        dst.extend_from_slice(&(sp.token_start as u64).to_le_bytes());
        dst.extend_from_slice(&(sp.token_len as u64).to_le_bytes());
        dst.extend_from_slice(&sp.llm_h.to_le_bytes());
        dst.extend_from_slice(&sp.llm_w.to_le_bytes());
        dst.extend_from_slice(&sp.content_sha256);
    }
}

/// Decode optional `AIRSMM01` trailer at the end of a snapshot buffer.
pub fn decode_media_spans_trailer(
    tail: &[u8],
) -> Result<(i32, Vec<MediaSpanMeta>), RadixKvError> {
    if tail.is_empty() {
        return Ok((0, Vec::new()));
    }
    if tail.len() < 16 || &tail[0..8] != SNAPSHOT_MM_TRAILER_MAGIC {
        return Err(RadixKvError::InvalidSnapshot(
            "unexpected trailing bytes or bad AIRSMM01 trailer".into(),
        ));
    }
    let delta = i32::from_le_bytes(tail[8..12].try_into().unwrap());
    let n_spans = u32::from_le_bytes(tail[12..16].try_into().unwrap()) as usize;
    let expected = 16usize
        .checked_add(n_spans.saturating_mul(SNAPSHOT_MM_SPAN_BYTES))
        .ok_or_else(|| RadixKvError::InvalidSnapshot("AIRSMM01 trailer overflow".into()))?;
    if tail.len() != expected {
        return Err(RadixKvError::InvalidSnapshot(format!(
            "AIRSMM01 trailer size mismatch: expected {expected}, got {}",
            tail.len()
        )));
    }
    let mut spans = Vec::with_capacity(n_spans);
    let mut cur = 16usize;
    for _ in 0..n_spans {
        let token_start = u64::from_le_bytes(tail[cur..cur + 8].try_into().unwrap()) as usize;
        let token_len = u64::from_le_bytes(tail[cur + 8..cur + 16].try_into().unwrap()) as usize;
        let llm_h = u32::from_le_bytes(tail[cur + 16..cur + 20].try_into().unwrap());
        let llm_w = u32::from_le_bytes(tail[cur + 20..cur + 24].try_into().unwrap());
        let mut content_sha256 = [0u8; 32];
        content_sha256.copy_from_slice(&tail[cur + 24..cur + 56]);
        spans.push(MediaSpanMeta {
            token_start,
            token_len,
            llm_h,
            llm_w,
            content_sha256,
        });
        cur += SNAPSHOT_MM_SPAN_BYTES;
    }
    Ok((delta, spans))
}

/// Compute exact 3D Interleaved M-RoPE `(t, h, w)` coordinates for an arbitrary token slice
/// `[start_pos .. start_pos + nt)` given sorted `spans`.
///
/// - When no token in `[start_pos .. start_pos + nt)` lies inside an image span, returns
///   `(false, pos_1d)` (`len == nt`) where `pos_t == pos_h == pos_w == pos_1d[i]`, allowing
///   callers to take the zero-overhead 1D RoPE fast path.
/// - When one or more tokens overlap an image span, returns `(true, pos_3d)` (`len == 3 * nt`)
///   with planar `[pos_t[0..nt], pos_h[0..nt], pos_w[0..nt]]`.
pub fn compute_qwen_mrope_positions(
    start_pos: usize,
    nt: usize,
    spans: &[MediaSpanMeta],
) -> (bool, Vec<i32>) {
    if spans.is_empty() {
        let pos_1d: Vec<i32> = (0..nt).map(|i| (start_pos + i) as i32).collect();
        return (false, pos_1d);
    }

    let end_pos = start_pos + nt;
    let overlaps_any = spans
        .iter()
        .any(|sp| sp.token_len > 0 && sp.token_start < end_pos && sp.token_end() > start_pos);

    if !overlaps_any {
        let mut pos_1d = Vec::with_capacity(nt);
        for i in 0..nt {
            let abs = start_pos + i;
            let delta: i32 = spans
                .iter()
                .filter(|sp| sp.token_end() <= abs)
                .map(MediaSpanMeta::mrope_delta)
                .sum();
            pos_1d.push((abs as i32) + delta);
        }
        return (false, pos_1d);
    }

    let mut pos_3d = vec![0i32; 3 * nt];
    for i in 0..nt {
        let abs = start_pos + i;
        let mut pre_delta = 0i32;
        let mut active_span: Option<&MediaSpanMeta> = None;
        for sp in spans {
            if sp.token_end() <= abs {
                pre_delta += sp.mrope_delta();
            } else if sp.token_start <= abs && abs < sp.token_end() {
                active_span = Some(sp);
                break;
            } else if sp.token_start > abs {
                break;
            }
        }
        if let Some(sp) = active_span {
            let img_base = (sp.token_start as i32) + pre_delta;
            let rel = abs - sp.token_start;
            let w = (sp.llm_w as usize).max(1);
            let r = (rel / w) as i32;
            let c = (rel % w) as i32;
            pos_3d[i] = img_base;
            pos_3d[nt + i] = img_base + r;
            pos_3d[2 * nt + i] = img_base + c;
        } else {
            let p = (abs as i32) + pre_delta;
            pos_3d[i] = p;
            pos_3d[nt + i] = p;
            pos_3d[2 * nt + i] = p;
        }
    }
    (true, pos_3d)
}

/// Mix any `MediaSpanMeta` overlapping `[block_tok_start .. block_tok_end)` into a Radix KV block hash.
/// Zero overhead when `spans.is_empty()` (preserving 100% existing text-only Radix KV hashes).
#[inline]
pub fn mix_media_spans_into_hash(
    mut hash: u64,
    block_tok_start: usize,
    block_tok_end: usize,
    spans: &[MediaSpanMeta],
) -> u64 {
    if spans.is_empty() {
        return hash;
    }
    for sp in spans {
        if sp.token_len == 0 || sp.token_end() <= block_tok_start || sp.token_start >= block_tok_end
        {
            continue;
        }
        let rel_s = block_tok_start.saturating_sub(sp.token_start) as u64;
        let rel_e = (block_tok_end.min(sp.token_end()) - sp.token_start) as u64;
        hash ^= 0x4d4d_5350_414e_5631u64 ^ rel_s.rotate_left(17) ^ rel_e.rotate_left(41);
        hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
        for chunk in sp.content_sha256.chunks_exact(8) {
            let w = u64::from_le_bytes(chunk.try_into().unwrap());
            hash ^= w;
            hash = hash.rotate_left(23).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        }
    }
    hash
}

#[derive(Debug, Error)]
pub enum RadixKvError {
    #[error("HIP runtime error: {0}")]
    Hip(#[from] HipError),
    #[error("I/O error on session snapshot: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid session snapshot: {0}")]
    InvalidSnapshot(String),
    #[error("Out of Paged FP8 KV pages (capacity={0})")]
    OutOfKvPages(usize),
    #[error("Out of GPU recurrent state slots (capacity={0})")]
    OutOfRecurrentSlots(usize),
    #[error("Session not found: {0}")]
    SessionNotFound(String),
}

pub struct LayerKvGpu {
    pub k_pages: DeviceBuffer<u8>,
    pub v_pages: DeviceBuffer<u8>,
    pub k_scales: DeviceBuffer<f32>,
    pub v_scales: DeviceBuffer<f32>,
    pub kpool_pages: DeviceBuffer<u16>,
    pub kp_bytes_per_page: usize,
    pub has_qsa: bool,
}

impl LayerKvGpu {
    pub fn alloc(num_pages: usize, page_size: usize, n_head_kv: usize, head_dim: usize) -> Result<Self, HipError> {
        Self::alloc_ext(num_pages, page_size, n_head_kv, head_dim, 0, 0, false)
    }

    pub fn alloc_ext(
        num_pages: usize,
        page_size: usize,
        n_head_kv: usize,
        head_dim: usize,
        kpool: usize,
        indexer_head_size: usize,
        has_qsa: bool,
    ) -> Result<Self, HipError> {
        let kv_elems = num_pages * page_size * n_head_kv * head_dim;
        let sc_elems = num_pages * page_size * n_head_kv;
        let kp_elems_per_page = if has_qsa && kpool > 0 && page_size > 0 && page_size % kpool == 0 {
            (page_size / kpool) * indexer_head_size
        } else {
            0
        };
        Ok(Self {
            k_pages: DeviceBuffer::alloc(kv_elems)?,
            v_pages: DeviceBuffer::alloc(kv_elems)?,
            k_scales: DeviceBuffer::alloc(sc_elems)?,
            v_scales: DeviceBuffer::alloc(sc_elems)?,
            kpool_pages: DeviceBuffer::alloc_or_empty(num_pages * kp_elems_per_page)?,
            kp_bytes_per_page: kp_elems_per_page * 2,
            has_qsa: kp_elems_per_page > 0,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.k_pages.byte_len()
            + self.v_pages.byte_len()
            + self.k_scales.byte_len()
            + self.v_scales.byte_len()
            + if self.has_qsa { self.kpool_pages.byte_len() } else { 0 }
    }
}

pub struct RecurrentSlot {
    /// Flattened GDN matrix states across all recurrent layers: `[n_recr_layers, h_v * s_v * s_v]`
    pub gdn_states: DeviceBuffer<f32>,
    /// Flattened SSM conv states: `[n_recr_layers, (d_conv - 1) * conv_channels]`
    pub conv_states: DeviceBuffer<f32>,
    /// Layer-1 PLE dilated causal conv history: `[ple_hist * hc_dim]`
    pub ple_state: DeviceBuffer<f32>,
    /// Last trunk pre-head `hc`-wide hidden state `[hc_dim]` (`10,240` floats) carried across MTP draft steps
    pub mtp_pending_h: DeviceBuffer<f32>,
    /// Incomplete QSA 4-token raw key tail across trunk + MTP full-attn layers: `[(n_attn_layers + 1), 3, indexer_head_size]`
    pub qsa_k_tail: DeviceBuffer<f32>,
    pub in_use: bool,
}

impl RecurrentSlot {
    pub fn alloc(
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
    ) -> Result<Self, HipError> {
        Self::alloc_ext(
            n_recr_layers,
            gdn_elems_per_layer,
            conv_elems_per_layer,
            ple_elems,
            0,
            0,
            false,
        )
    }

    pub fn alloc_ext(
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
        n_attn_layers: usize,
        indexer_head_size: usize,
        has_qsa: bool,
    ) -> Result<Self, HipError> {
        let hc_dim = (conv_elems_per_layer / 3).max(10240);
        let qsa_tail_elems = if has_qsa && indexer_head_size > 0 {
            (n_attn_layers + 1) * 3 * indexer_head_size
        } else {
            0
        };
        Ok(Self {
            gdn_states: DeviceBuffer::alloc(n_recr_layers * gdn_elems_per_layer)?,
            conv_states: DeviceBuffer::alloc(n_recr_layers * conv_elems_per_layer)?,
            ple_state: DeviceBuffer::alloc(ple_elems.max(16))?,
            mtp_pending_h: DeviceBuffer::alloc(hc_dim)?,
            qsa_k_tail: DeviceBuffer::alloc_or_empty(qsa_tail_elems)?,
            in_use: false,
        })
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        self.gdn_states.zero_async(stream)?;
        self.conv_states.zero_async(stream)?;
        self.ple_state.zero_async(stream)?;
        self.mtp_pending_h.zero_async(stream)?;
        self.qsa_k_tail.zero_async(stream)?;
        Ok(())
    }

    pub fn clone_from_slot(&mut self, src: &Self, stream: &HipStream) -> Result<(), HipError> {
        self.gdn_states.copy_from_device(&src.gdn_states, stream)?;
        self.conv_states.copy_from_device(&src.conv_states, stream)?;
        self.ple_state.copy_from_device(&src.ple_state, stream)?;
        self.mtp_pending_h.copy_from_device(&src.mtp_pending_h, stream)?;
        self.qsa_k_tail.copy_from_device(&src.qsa_k_tail, stream)?;
        Ok(())
    }

    pub fn byte_size(&self) -> usize {
        self.gdn_states.byte_len()
            + self.conv_states.byte_len()
            + self.ple_state.byte_len()
            + self.mtp_pending_h.byte_len()
            + self.qsa_k_tail.byte_len()
    }
}

pub struct RecurrentCheckpoint {
    pub token_len: usize,
    pub mtp_seq_len: usize,
    pub mrope_pos_delta: i32,
    pub media_spans: Vec<MediaSpanMeta>,
    pub gdn_states: Vec<f32>,
    pub conv_states: Vec<f32>,
    pub ple_state: Vec<f32>,
    pub mtp_pending_h: Vec<f32>,
    pub qsa_k_tail: Vec<f32>,
}

pub struct SessionState {
    pub session_id: String,
    pub tokens: Vec<u32>,
    pub kv_pages: Vec<i32>,
    pub mtp_kv_pages: Vec<i32>,
    pub mtp_seq_len: usize,
    pub recr_slot: usize,
    pub mrope_pos_delta: i32,
    pub media_spans: Vec<MediaSpanMeta>,
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct RadixKey {
    parent_hash: u64,
    page_tokens: [u32; 16],
}

fn fnv1a_step(prev: u64, toks: &[u32]) -> u64 {
    let mut h = prev ^ 0xcbf2_9ce4_8422_2325;
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub struct SwarmStatePool {
    pub num_pages: usize,
    pub page_size: usize,
    pub kpool: usize,
    pub indexer_head_size: usize,
    pub any_qsa: bool,
    pub n_attn_layers: usize,
    pub n_recr_layers: usize,
    pub gdn_elems_per_layer: usize,
    pub conv_elems_per_layer: usize,
    pub kv_layers: Vec<LayerKvGpu>,
    pub mtp_kv_layer: LayerKvGpu,
    pub recr_slots: Vec<RecurrentSlot>,
    page_refcounts: Vec<u32>,
    free_pages: Vec<i32>,
    mtp_page_refcounts: Vec<u32>,
    mtp_free_pages: Vec<i32>,
    radix_pages: AHashMap<RadixKey, i32>,
    sessions: AHashMap<String, SessionState>,
}

impl SwarmStatePool {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        num_pages: usize,
        page_size: usize,
        n_attn_layers: usize,
        n_head_kv: usize,
        head_dim: usize,
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
        num_recr_slots: usize,
    ) -> Result<Self, RadixKvError> {
        Self::alloc_with_qsa(
            num_pages,
            page_size,
            n_attn_layers,
            n_head_kv,
            head_dim,
            n_recr_layers,
            gdn_elems_per_layer,
            conv_elems_per_layer,
            ple_elems,
            num_recr_slots,
            0,
            0,
            &[],
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_with_qsa(
        num_pages: usize,
        page_size: usize,
        n_attn_layers: usize,
        n_head_kv: usize,
        head_dim: usize,
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
        num_recr_slots: usize,
        kpool: usize,
        indexer_head_size: usize,
        attn_has_qsa: &[bool],
        mtp_has_qsa: bool,
    ) -> Result<Self, RadixKvError> {
        let mut kv_layers = Vec::with_capacity(n_attn_layers);
        for i in 0..n_attn_layers {
            let has_qsa = attn_has_qsa.get(i).copied().unwrap_or(false);
            kv_layers.push(LayerKvGpu::alloc_ext(
                num_pages,
                page_size,
                n_head_kv,
                head_dim,
                kpool,
                indexer_head_size,
                has_qsa,
            )?);
        }
        let mtp_kv_layer = LayerKvGpu::alloc_ext(
            num_pages,
            page_size,
            n_head_kv,
            head_dim,
            kpool,
            indexer_head_size,
            mtp_has_qsa,
        )?;
        let any_qsa = mtp_kv_layer.has_qsa || kv_layers.iter().any(|l| l.has_qsa);
        let mut recr_slots = Vec::with_capacity(num_recr_slots);
        for _ in 0..num_recr_slots {
            recr_slots.push(RecurrentSlot::alloc_ext(
                n_recr_layers,
                gdn_elems_per_layer,
                conv_elems_per_layer,
                ple_elems,
                n_attn_layers,
                indexer_head_size,
                any_qsa,
            )?);
        }
        let free_pages = (0..num_pages as i32).rev().collect();
        let mtp_free_pages = (0..num_pages as i32).rev().collect();
        Ok(Self {
            num_pages,
            page_size,
            kpool: if any_qsa { kpool } else { 0 },
            indexer_head_size: if any_qsa { indexer_head_size } else { 0 },
            any_qsa,
            n_attn_layers,
            n_recr_layers,
            gdn_elems_per_layer,
            conv_elems_per_layer,
            kv_layers,
            mtp_kv_layer,
            recr_slots,
            page_refcounts: vec![0; num_pages],
            free_pages,
            mtp_page_refcounts: vec![0; num_pages],
            mtp_free_pages,
            radix_pages: AHashMap::new(),
            sessions: AHashMap::new(),
        })
    }

    pub fn total_vram_bytes(&self) -> usize {
        let kv: usize = self.kv_layers.iter().map(|l| l.byte_size()).sum();
        let rc: usize = self.recr_slots.iter().map(|r| r.byte_size()).sum();
        kv + self.mtp_kv_layer.byte_size() + rc
    }

    pub fn used_pages(&self) -> usize {
        self.num_pages - self.free_pages.len()
    }

    pub fn free_kv_pages(&self) -> usize {
        self.free_pages.len()
    }

    pub fn free_mtp_pages(&self) -> usize {
        self.mtp_free_pages.len()
    }

    pub fn min_free_pages(&self) -> usize {
        self.free_pages.len().min(self.mtp_free_pages.len())
    }

    pub fn free_recr_slots(&self) -> usize {
        self.recr_slots.iter().filter(|r| !r.in_use).count()
    }

    pub fn max_recr_slots(&self) -> usize {
        self.recr_slots.len()
    }

    pub fn active_sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn session_ids(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }

    pub fn get_session(&self, id: &str) -> Option<&SessionState> {
        self.sessions.get(id)
    }

    pub fn get_session_mut(&mut self, id: &str) -> Option<&mut SessionState> {
        self.sessions.get_mut(id)
    }

    fn alloc_page(&mut self) -> Result<i32, RadixKvError> {
        let p = self
            .free_pages
            .pop()
            .ok_or(RadixKvError::OutOfKvPages(self.num_pages))?;
        assert!(
            p >= 0 && (p as usize) < self.num_pages,
            "alloc_page invalid page_id {p} (num_pages={})",
            self.num_pages
        );
        debug_assert_eq!(self.page_refcounts[p as usize], 0);
        self.page_refcounts[p as usize] = 1;
        Ok(p)
    }

    fn release_page(&mut self, page_id: i32) {
        assert!(
            page_id >= 0 && (page_id as usize) < self.num_pages,
            "release_page invalid page_id {page_id} (num_pages={})",
            self.num_pages
        );
        let idx = page_id as usize;
        if self.page_refcounts[idx] > 0 {
            self.page_refcounts[idx] -= 1;
            if self.page_refcounts[idx] == 0 {
                self.free_pages.push(page_id);
            }
        }
    }

    fn alloc_mtp_page(&mut self) -> Result<i32, RadixKvError> {
        let p = self
            .mtp_free_pages
            .pop()
            .ok_or(RadixKvError::OutOfKvPages(self.num_pages))?;
        assert!(
            p >= 0 && (p as usize) < self.num_pages,
            "alloc_mtp_page invalid page_id {p} (num_pages={})",
            self.num_pages
        );
        debug_assert_eq!(self.mtp_page_refcounts[p as usize], 0);
        self.mtp_page_refcounts[p as usize] = 1;
        Ok(p)
    }

    fn release_mtp_page(&mut self, page_id: i32) {
        assert!(
            page_id >= 0 && (page_id as usize) < self.num_pages,
            "release_mtp_page invalid page_id {page_id} (num_pages={})",
            self.num_pages
        );
        let idx = page_id as usize;
        if self.mtp_page_refcounts[idx] > 0 {
            self.mtp_page_refcounts[idx] -= 1;
            if self.mtp_page_refcounts[idx] == 0 {
                self.mtp_free_pages.push(page_id);
            }
        }
    }

    fn acquire_recr_slot(&mut self) -> Result<usize, RadixKvError> {
        for (i, s) in self.recr_slots.iter_mut().enumerate() {
            if !s.in_use {
                s.in_use = true;
                return Ok(i);
            }
        }
        Err(RadixKvError::OutOfRecurrentSlots(self.recr_slots.len()))
    }

    pub fn create_session(&mut self, session_id: &str, stream: &HipStream) -> Result<&SessionState, RadixKvError> {
        if let Some(old) = self.sessions.remove(session_id) {
            for p in old.kv_pages {
                self.release_page(p);
            }
            for p in old.mtp_kv_pages {
                self.release_mtp_page(p);
            }
            self.recr_slots[old.recr_slot].in_use = false;
        }
        let slot = self.acquire_recr_slot()?;
        self.recr_slots[slot].zero_async(stream)?;
        stream.synchronize()?;
        self.sessions.insert(
            session_id.to_owned(),
            SessionState {
                session_id: session_id.to_owned(),
                tokens: Vec::new(),
                kv_pages: Vec::new(),
                mtp_kv_pages: Vec::new(),
                mtp_seq_len: 0,
                recr_slot: slot,
                mrope_pos_delta: 0,
                media_spans: Vec::new(),
            },
        );
        Ok(self.sessions.get(session_id).unwrap())
    }

    /// Register `MediaSpanMeta` entries for a multimodal prefill on `session_id` (keeping spans sorted
    /// by `token_start`) and refresh `mrope_pos_delta` for tokens already appended.
    pub fn append_media_spans(&mut self, session_id: &str, spans: &[MediaSpanMeta]) {
        if spans.is_empty() {
            return;
        }
        if let Some(s) = self.sessions.get_mut(session_id) {
            s.media_spans.extend_from_slice(spans);
            s.media_spans.sort_by_key(|sp| sp.token_start);
            let cur_len = s.tokens.len();
            s.mrope_pos_delta = s
                .media_spans
                .iter()
                .filter(|sp| sp.token_end() <= cur_len)
                .map(MediaSpanMeta::mrope_delta)
                .sum();
        }
    }

    /// Refresh `mrope_pos_delta` after prefill chunks finish appending tokens to `session_id`.
    pub fn refresh_mrope_pos_delta(&mut self, session_id: &str) {
        if let Some(s) = self.sessions.get_mut(session_id) {
            if s.media_spans.is_empty() {
                s.mrope_pos_delta = 0;
            } else {
                let cur_len = s.tokens.len();
                s.mrope_pos_delta = s
                    .media_spans
                    .iter()
                    .filter(|sp| sp.token_end() <= cur_len)
                    .map(MediaSpanMeta::mrope_delta)
                    .sum();
            }
        }
    }

    /// Ensure pages exist for writing `new_count` additional tokens, cloning shared CoW tail page if needed.
    /// Returns `(page_ids_for_new_tokens, page_offs_for_new_tokens, start_pos)`.
    pub fn prepare_append(
        &mut self,
        session_id: &str,
        new_tokens: &[u32],
        stream: &HipStream,
    ) -> Result<(Vec<i32>, Vec<i32>, usize), RadixKvError> {
        if !self.sessions.contains_key(session_id) {
            return Err(RadixKvError::SessionNotFound(session_id.to_owned()));
        }
        let cur_len = self.sessions[session_id].tokens.len();
        let tail_off = cur_len % self.page_size;

        // If last page is partially filled and shared (`refcount > 1`), CoW-copy its prefix bytes across all attn layers!
        if tail_off != 0 {
            let last_page = *self.sessions[session_id].kv_pages.last().unwrap();
            if self.page_refcounts[last_page as usize] > 1 {
                let fresh_page = self.alloc_page()?;
                self.copy_kv_page_device(last_page, fresh_page, stream)?;
                stream.synchronize()?;
                self.release_page(last_page);
                *self.sessions.get_mut(session_id).unwrap().kv_pages.last_mut().unwrap() = fresh_page;
            }
        }

        let mut pids = Vec::with_capacity(new_tokens.len());
        let mut poffs = Vec::with_capacity(new_tokens.len());
        for (i, &tok) in new_tokens.iter().enumerate() {
            let pos = cur_len + i;
            let page_idx = pos / self.page_size;
            let off = pos % self.page_size;
            if page_idx >= self.sessions[session_id].kv_pages.len() {
                let fresh = self.alloc_page()?;
                self.sessions.get_mut(session_id).unwrap().kv_pages.push(fresh);
            }
            let pid = self.sessions[session_id].kv_pages[page_idx];
            pids.push(pid);
            poffs.push(off as i32);
            self.sessions.get_mut(session_id).unwrap().tokens.push(tok);
        }
        Ok((pids, poffs, cur_len))
    }

    /// Truncate trailing rejected draft tokens and release any emptied KV tail pages.
    pub fn rollback_tail(&mut self, session_id: &str, drop_tokens: usize) {
        let page_size = self.page_size;
        let mut to_release = Vec::new();
        if let Some(s) = self.sessions.get_mut(session_id) {
            let new_len = s.tokens.len().saturating_sub(drop_tokens);
            s.tokens.truncate(new_len);
            s.media_spans.retain(|sp| sp.token_start < new_len);
            for sp in &mut s.media_spans {
                if sp.token_end() > new_len {
                    sp.token_len = new_len - sp.token_start;
                }
            }
            s.mrope_pos_delta = s
                .media_spans
                .iter()
                .filter(|sp| sp.token_end() <= new_len)
                .map(MediaSpanMeta::mrope_delta)
                .sum();
            let keep_pages = new_len.div_ceil(page_size);
            while s.kv_pages.len() > keep_pages {
                if let Some(pid) = s.kv_pages.pop() {
                    to_release.push(pid);
                }
            }
        }
        for pid in to_release {
            self.release_page(pid);
        }
    }

    /// Truncate MTP draft KV length to `target_len`, freeing any emptied MTP pages.
    pub fn truncate_mtp_kv(&mut self, session_id: &str, target_len: usize) {
        let page_size = self.page_size;
        let mut to_release = Vec::new();
        if let Some(s) = self.sessions.get_mut(session_id) {
            s.mtp_seq_len = s.mtp_seq_len.min(target_len);
            let keep_pages = s.mtp_seq_len.div_ceil(page_size);
            while s.mtp_kv_pages.len() > keep_pages {
                if let Some(pid) = s.mtp_kv_pages.pop() {
                    to_release.push(pid);
                }
            }
        }
        for pid in to_release {
            self.release_mtp_page(pid);
        }
    }

    /// Align a session's MTP KV cache length to `target_len`, truncating surplus trailing tokens/pages
    /// or padding missing pages if `mtp_seq_len < target_len` so `mtp_seq_len == target_len` holds.
    pub fn align_mtp_kv(
        &mut self,
        session_id: &str,
        target_len: usize,
        stream: &HipStream,
    ) -> Result<(), RadixKvError> {
        let cur_len = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?
            .mtp_seq_len;
        if cur_len > target_len {
            self.truncate_mtp_kv(session_id, target_len);
        } else if cur_len < target_len {
            let _ = self.prepare_mtp_append(session_id, target_len - cur_len, stream)?;
        }
        Ok(())
    }

    /// Prepare MTP KV pages for `count` new draft/catchup tokens with CoW tail page cloning.
    pub fn prepare_mtp_append(
        &mut self,
        session_id: &str,
        count: usize,
        stream: &HipStream,
    ) -> Result<(Vec<i32>, Vec<i32>, usize), RadixKvError> {
        if !self.sessions.contains_key(session_id) {
            return Err(RadixKvError::SessionNotFound(session_id.to_owned()));
        }
        let cur_len = self.sessions[session_id].mtp_seq_len;
        let tail_off = cur_len % self.page_size;
        if tail_off != 0 {
            let last_page = *self.sessions[session_id].mtp_kv_pages.last().unwrap();
            if self.mtp_page_refcounts[last_page as usize] > 1 {
                let fresh_page = self.alloc_mtp_page()?;
                Self::copy_pages_slice_device(
                    std::slice::from_ref(&self.mtp_kv_layer),
                    self.num_pages,
                    last_page,
                    fresh_page,
                    stream,
                )?;
                stream.synchronize()?;
                self.release_mtp_page(last_page);
                *self.sessions.get_mut(session_id).unwrap().mtp_kv_pages.last_mut().unwrap() = fresh_page;
            }
        }

        let mut pids = Vec::with_capacity(count);
        let mut poffs = Vec::with_capacity(count);
        for i in 0..count {
            let pos = cur_len + i;
            let page_idx = pos / self.page_size;
            let off = pos % self.page_size;
            if page_idx >= self.sessions[session_id].mtp_kv_pages.len() {
                let fresh = self.alloc_mtp_page()?;
                self.sessions.get_mut(session_id).unwrap().mtp_kv_pages.push(fresh);
            }
            let pid = self.sessions[session_id].mtp_kv_pages[page_idx];
            pids.push(pid);
            poffs.push(off as i32);
        }
        self.sessions.get_mut(session_id).unwrap().mtp_seq_len = cur_len + count;
        Ok((pids, poffs, cur_len))
    }

    fn copy_pages_slice_device(
        layers: &[LayerKvGpu],
        num_pages: usize,
        src_page: i32,
        dst_page: i32,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        assert!(
            src_page >= 0
                && dst_page >= 0
                && (src_page as usize) < num_pages
                && (dst_page as usize) < num_pages,
            "copy_pages_slice_device out-of-range page ({src_page} -> {dst_page}, num_pages={num_pages})"
        );
        let src_u = src_page as usize;
        let dst_u = dst_page as usize;
        for layer in layers {
            let kv_bytes_per_page = layer.k_pages.byte_len() / num_pages;
            let sc_bytes_per_page = layer.k_scales.byte_len() / num_pages;
            unsafe {
                airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                    (layer.k_pages.as_ptr() as *mut u8).add(dst_u * kv_bytes_per_page) as *mut _,
                    layer.k_pages.as_ptr().add(src_u * kv_bytes_per_page) as *const _,
                    kv_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                ))?;
                airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                    (layer.v_pages.as_ptr() as *mut u8).add(dst_u * kv_bytes_per_page) as *mut _,
                    layer.v_pages.as_ptr().add(src_u * kv_bytes_per_page) as *const _,
                    kv_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                ))?;
                airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                    (layer.k_scales.as_ptr() as *mut u8).add(dst_u * sc_bytes_per_page) as *mut _,
                    (layer.k_scales.as_ptr() as *const u8).add(src_u * sc_bytes_per_page) as *const _,
                    sc_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                ))?;
                airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                    (layer.v_scales.as_ptr() as *mut u8).add(dst_u * sc_bytes_per_page) as *mut _,
                    (layer.v_scales.as_ptr() as *const u8).add(src_u * sc_bytes_per_page) as *const _,
                    sc_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                ))?;
                if layer.kp_bytes_per_page > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.kpool_pages.as_ptr() as *mut u8).add(dst_u * layer.kp_bytes_per_page)
                            as *mut _,
                        (layer.kpool_pages.as_ptr() as *const u8)
                            .add(src_u * layer.kp_bytes_per_page) as *const _,
                        layer.kp_bytes_per_page,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
            }
        }
        Ok(())
    }

    fn copy_kv_page_device(&self, src_page: i32, dst_page: i32, stream: &HipStream) -> Result<(), HipError> {
        Self::copy_pages_slice_device(&self.kv_layers, self.num_pages, src_page, dst_page, stream)
    }

    /// True CoW Radix KV + GDN/PLE/MTP recurrent fork (`fork_session` < 1 ms). Return elapsed microseconds.
    pub fn fork_session(
        &mut self,
        parent_id: &str,
        child_id: &str,
        stream: &HipStream,
    ) -> Result<u64, RadixKvError> {
        let t0 = Instant::now();
        let _fork_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GatewaySched,
            "cow_fork",
            None,
        );
        let (
            parent_tokens,
            parent_pages,
            parent_mtp_pages,
            parent_mtp_len,
            parent_recr,
            parent_mrope_delta,
            parent_media_spans,
        ) = {
            let p = self
                .sessions
                .get(parent_id)
                .ok_or_else(|| RadixKvError::SessionNotFound(parent_id.to_owned()))?;
            (
                p.tokens.clone(),
                p.kv_pages.clone(),
                p.mtp_kv_pages.clone(),
                p.mtp_seq_len,
                p.recr_slot,
                p.mrope_pos_delta,
                p.media_spans.clone(),
            )
        };

        if let Some(old) = self.sessions.remove(child_id) {
            for p in old.kv_pages {
                self.release_page(p);
            }
            for p in old.mtp_kv_pages {
                self.release_mtp_page(p);
            }
            self.recr_slots[old.recr_slot].in_use = false;
        }

        let child_slot = self.acquire_recr_slot()?;
        // Safe simultaneous mutable + immutable index via split_at_mut
        if child_slot < parent_recr {
            let (lo, hi) = self.recr_slots.split_at_mut(parent_recr);
            lo[child_slot].clone_from_slot(&hi[0], stream)?;
        } else {
            let (lo, hi) = self.recr_slots.split_at_mut(child_slot);
            hi[0].clone_from_slot(&lo[parent_recr], stream)?;
        }
        stream.synchronize()?;

        for &pid in &parent_pages {
            self.page_refcounts[pid as usize] += 1;
        }
        for &pid in &parent_mtp_pages {
            self.mtp_page_refcounts[pid as usize] += 1;
        }

        // Record full 16-token prefix blocks in radix cache metadata for observability
        let mut h = 0u64;
        for (idx, chunk) in parent_tokens.chunks_exact(self.page_size).enumerate() {
            if let Some(&pid) = parent_pages.get(idx) {
                h = fnv1a_step(h, chunk);
                let mut arr = [0u32; 16];
                arr.copy_from_slice(&chunk[..16]);
                self.radix_pages.insert(
                    RadixKey {
                        parent_hash: h,
                        page_tokens: arr,
                    },
                    pid,
                );
            }
        }

        self.sessions.insert(
            child_id.to_owned(),
            SessionState {
                session_id: child_id.to_owned(),
                tokens: parent_tokens,
                kv_pages: parent_pages,
                mtp_kv_pages: parent_mtp_pages,
                mtp_seq_len: parent_mtp_len,
                recr_slot: child_slot,
                mrope_pos_delta: parent_mrope_delta,
                media_spans: parent_media_spans,
            },
        );
        Ok(t0.elapsed().as_micros() as u64)
    }

    pub fn release_session(&mut self, session_id: &str) {
        if let Some(s) = self.sessions.remove(session_id) {
            for p in s.kv_pages {
                self.release_page(p);
            }
            for p in s.mtp_kv_pages {
                self.release_mtp_page(p);
            }
            self.recr_slots[s.recr_slot].in_use = false;
        }
    }

    pub fn capture_checkpoint(
        &self,
        session_id: &str,
        stream: &HipStream,
    ) -> Result<RecurrentCheckpoint, RadixKvError> {
        let s = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?;
        let slot = &self.recr_slots[s.recr_slot];
        let mut gdn_states = vec![0.0f32; slot.gdn_states.len()];
        let mut conv_states = vec![0.0f32; slot.conv_states.len()];
        let mut ple_state = vec![0.0f32; slot.ple_state.len()];
        let mut mtp_pending_h = vec![0.0f32; slot.mtp_pending_h.len()];
        let mut qsa_k_tail = vec![0.0f32; slot.qsa_k_tail.len()];
        slot.gdn_states.copy_to_host(&mut gdn_states, stream)?;
        slot.conv_states.copy_to_host(&mut conv_states, stream)?;
        slot.ple_state.copy_to_host(&mut ple_state, stream)?;
        slot.mtp_pending_h.copy_to_host(&mut mtp_pending_h, stream)?;
        slot.qsa_k_tail.copy_to_host(&mut qsa_k_tail, stream)?;
        stream.synchronize()?;
        Ok(RecurrentCheckpoint {
            token_len: s.tokens.len(),
            mtp_seq_len: s.mtp_seq_len,
            mrope_pos_delta: s.mrope_pos_delta,
            media_spans: s.media_spans.clone(),
            gdn_states,
            conv_states,
            ple_state,
            mtp_pending_h,
            qsa_k_tail,
        })
    }

    pub fn restore_checkpoint(
        &mut self,
        session_id: &str,
        ckpt: &RecurrentCheckpoint,
        stream: &HipStream,
    ) -> Result<(), RadixKvError> {
        let cur_len = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?
            .tokens
            .len();
        if cur_len > ckpt.token_len {
            self.rollback_tail(session_id, cur_len - ckpt.token_len);
        }
        if let Some(s) = self.sessions.get_mut(session_id) {
            s.mrope_pos_delta = ckpt.mrope_pos_delta;
            s.media_spans = ckpt.media_spans.clone();
        }
        self.truncate_mtp_kv(session_id, ckpt.mtp_seq_len);
        let rslot = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?
            .recr_slot;
        let slot = &mut self.recr_slots[rslot];
        slot.gdn_states.copy_from_host(&ckpt.gdn_states, stream)?;
        slot.conv_states.copy_from_host(&ckpt.conv_states, stream)?;
        slot.ple_state.copy_from_host(&ckpt.ple_state, stream)?;
        slot.mtp_pending_h.copy_from_host(&ckpt.mtp_pending_h, stream)?;
        slot.qsa_k_tail.copy_from_host(&ckpt.qsa_k_tail, stream)?;
        stream.synchronize()?;
        Ok(())
    }

    fn qsa_layer_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (i, l) in self.kv_layers.iter().enumerate() {
            if l.has_qsa && i < 31 {
                mask |= 1u32 << i;
            }
        }
        if self.mtp_kv_layer.has_qsa {
            mask |= 1u32 << 31;
        }
        mask
    }

    fn max_kp_bytes_per_page(&self) -> usize {
        self.kv_layers
            .iter()
            .map(|l| l.kp_bytes_per_page)
            .max()
            .unwrap_or(0)
            .max(self.mtp_kv_layer.kp_bytes_per_page)
    }

    fn page_byte_strides(&self) -> (usize, usize) {
        if self.num_pages == 0 {
            return (0, 0);
        }
        let layer = self.kv_layers.first().unwrap_or(&self.mtp_kv_layer);
        (
            layer.k_pages.byte_len() / self.num_pages,
            layer.k_scales.byte_len() / self.num_pages,
        )
    }

    /// Persist a session's tokens, active FP8 KV + MTP KV (+ optional QSA `kpool_pages`), and GPU recurrent slot
    /// (`GDN` + `Conv1d` + `PLE` + `MTP h` + optional `qsa_k_tail`) atomically to NVMe (`AIRS` v1/v2 binary snapshot).
    pub fn save_session_to_file(
        &self,
        session_id: &str,
        path: &Path,
        stream: &HipStream,
    ) -> Result<usize, RadixKvError> {
        let s = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?;
        let slot = &self.recr_slots[s.recr_slot];
        let (kv_b, sc_b) = self.page_byte_strides();
        let base_page_bytes = 2 * kv_b + 2 * sc_b;
        let gdn_b = slot.gdn_states.byte_len();
        let conv_b = slot.conv_states.byte_len();
        let ple_b = slot.ple_state.byte_len();
        let mtp_h_b = slot.mtp_pending_h.byte_len();
        let qsa_tail_b = if self.any_qsa {
            slot.qsa_k_tail.byte_len()
        } else {
            0
        };

        let header_len = if self.any_qsa {
            SNAPSHOT_HEADER_V2_LEN
        } else {
            SNAPSHOT_HEADER_V1_LEN
        };
        let ver = if self.any_qsa {
            SNAPSHOT_VERSION_V2
        } else {
            SNAPSHOT_VERSION_V1
        };
        let tok_bytes = s.tokens.len() * 4;
        let kv_total_bytes: usize = self
            .kv_layers
            .iter()
            .map(|l| s.kv_pages.len() * (base_page_bytes + l.kp_bytes_per_page))
            .sum();
        let mtp_kv_total_bytes =
            s.mtp_kv_pages.len() * (base_page_bytes + self.mtp_kv_layer.kp_bytes_per_page);
        let recr_total_bytes = gdn_b + conv_b + ple_b + mtp_h_b + qsa_tail_b;
        let total_bytes =
            header_len + tok_bytes + kv_total_bytes + mtp_kv_total_bytes + recr_total_bytes;

        let mut buf = vec![0u8; total_bytes];
        buf[0..4].copy_from_slice(SNAPSHOT_MAGIC);
        buf[4..8].copy_from_slice(&ver.to_le_bytes());
        buf[8..12].copy_from_slice(&(self.page_size as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.n_attn_layers as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(kv_b as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(sc_b as u32).to_le_bytes());
        buf[24..32].copy_from_slice(&(gdn_b as u64).to_le_bytes());
        buf[32..40].copy_from_slice(&(conv_b as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(ple_b as u64).to_le_bytes());
        buf[48..56].copy_from_slice(&(mtp_h_b as u64).to_le_bytes());
        buf[56..64].copy_from_slice(&(s.tokens.len() as u64).to_le_bytes());
        buf[64..68].copy_from_slice(&(s.kv_pages.len() as u32).to_le_bytes());
        buf[68..72].copy_from_slice(&(s.mtp_kv_pages.len() as u32).to_le_bytes());
        buf[72..80].copy_from_slice(&(s.mtp_seq_len as u64).to_le_bytes());
        if self.any_qsa {
            buf[80..88].copy_from_slice(&(qsa_tail_b as u64).to_le_bytes());
            buf[88..92].copy_from_slice(&self.qsa_layer_mask().to_le_bytes());
            buf[92..96].copy_from_slice(&(self.max_kp_bytes_per_page() as u32).to_le_bytes());
        }

        let mut cur = header_len;
        for &tok in &s.tokens {
            buf[cur..cur + 4].copy_from_slice(&tok.to_le_bytes());
            cur += 4;
        }

        let copy_layer_page_d2h =
            |layer: &LayerKvGpu, page_id: i32, dst: &mut [u8]| -> Result<(), HipError> {
                let pid = page_id as usize;
                let kp_b = layer.kp_bytes_per_page;
                unsafe {
                    if kv_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dst.as_mut_ptr() as *mut _,
                            layer.k_pages.as_ptr().add(pid * kv_b) as *const _,
                            kv_b,
                            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            stream.handle,
                        ))?;
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dst.as_mut_ptr().add(kv_b) as *mut _,
                            layer.v_pages.as_ptr().add(pid * kv_b) as *const _,
                            kv_b,
                            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            stream.handle,
                        ))?;
                    }
                    if sc_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dst.as_mut_ptr().add(2 * kv_b) as *mut _,
                            (layer.k_scales.as_ptr() as *const u8).add(pid * sc_b) as *const _,
                            sc_b,
                            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            stream.handle,
                        ))?;
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dst.as_mut_ptr().add(2 * kv_b + sc_b) as *mut _,
                            (layer.v_scales.as_ptr() as *const u8).add(pid * sc_b) as *const _,
                            sc_b,
                            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            stream.handle,
                        ))?;
                    }
                    if kp_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dst.as_mut_ptr().add(2 * kv_b + 2 * sc_b) as *mut _,
                            (layer.kpool_pages.as_ptr() as *const u8).add(pid * kp_b) as *const _,
                            kp_b,
                            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                            stream.handle,
                        ))?;
                    }
                }
                Ok(())
            };

        for layer in &self.kv_layers {
            let l_page_bytes = base_page_bytes + layer.kp_bytes_per_page;
            for &pid in &s.kv_pages {
                copy_layer_page_d2h(layer, pid, &mut buf[cur..cur + l_page_bytes])?;
                cur += l_page_bytes;
            }
        }
        let mtp_page_bytes = base_page_bytes + self.mtp_kv_layer.kp_bytes_per_page;
        for &pid in &s.mtp_kv_pages {
            copy_layer_page_d2h(&self.mtp_kv_layer, pid, &mut buf[cur..cur + mtp_page_bytes])?;
            cur += mtp_page_bytes;
        }

        for (dev_ptr, len) in [
            (slot.gdn_states.as_ptr() as *const u8, gdn_b),
            (slot.conv_states.as_ptr() as *const u8, conv_b),
            (slot.ple_state.as_ptr() as *const u8, ple_b),
            (slot.mtp_pending_h.as_ptr() as *const u8, mtp_h_b),
            (slot.qsa_k_tail.as_ptr() as *const u8, qsa_tail_b),
        ] {
            if len > 0 {
                unsafe {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        buf.as_mut_ptr().add(cur) as *mut _,
                        dev_ptr as *const _,
                        len,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.handle,
                    ))?;
                }
                cur += len;
            }
        }
        debug_assert_eq!(cur, total_bytes);
        stream.synchronize()?;
        encode_media_spans_trailer(s.mrope_pos_delta, &s.media_spans, &mut buf);
        let written_bytes = buf.len();

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension(format!("airs.tmp.{}", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp_path)?;
            f.write_all(&buf)?;
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(RadixKvError::Io(e));
        }
        Ok(written_bytes)
    }

    /// Restore a session from an NVMe `.airs` snapshot into `session_id`, allocating fresh KV/MTP pages
    /// and a recurrent slot and uploading all tensors in a single coalesced `stream.synchronize()`.
    pub fn load_session_from_file(
        &mut self,
        session_id: &str,
        path: &Path,
        stream: &HipStream,
    ) -> Result<usize, RadixKvError> {
        let buf = std::fs::read(path)?;
        if buf.len() < SNAPSHOT_HEADER_V1_LEN || &buf[0..4] != SNAPSHOT_MAGIC {
            return Err(RadixKvError::InvalidSnapshot("bad magic or truncated header".into()));
        }
        let ver = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let expected_ver = if self.any_qsa {
            SNAPSHOT_VERSION_V2
        } else {
            SNAPSHOT_VERSION_V1
        };
        if ver != expected_ver {
            return Err(RadixKvError::InvalidSnapshot(format!(
                "unsupported version {ver} (expected {expected_ver})"
            )));
        }
        let header_len = if ver == SNAPSHOT_VERSION_V2 {
            SNAPSHOT_HEADER_V2_LEN
        } else {
            SNAPSHOT_HEADER_V1_LEN
        };
        if buf.len() < header_len {
            return Err(RadixKvError::InvalidSnapshot("truncated v2 header".into()));
        }
        let snap_page_size = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let snap_attn_layers = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let snap_kv_b = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
        let snap_sc_b = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
        let snap_gdn_b = u64::from_le_bytes(buf[24..32].try_into().unwrap()) as usize;
        let snap_conv_b = u64::from_le_bytes(buf[32..40].try_into().unwrap()) as usize;
        let snap_ple_b = u64::from_le_bytes(buf[40..48].try_into().unwrap()) as usize;
        let snap_mtp_h_b = u64::from_le_bytes(buf[48..56].try_into().unwrap()) as usize;
        let n_tokens = u64::from_le_bytes(buf[56..64].try_into().unwrap()) as usize;
        let n_kv_pages = u32::from_le_bytes(buf[64..68].try_into().unwrap()) as usize;
        let n_mtp_pages = u32::from_le_bytes(buf[68..72].try_into().unwrap()) as usize;
        let mtp_seq_len = u64::from_le_bytes(buf[72..80].try_into().unwrap()) as usize;
        let (snap_qsa_tail_b, snap_qsa_mask, snap_kp_b) = if ver == SNAPSHOT_VERSION_V2 {
            (
                u64::from_le_bytes(buf[80..88].try_into().unwrap()) as usize,
                u32::from_le_bytes(buf[88..92].try_into().unwrap()),
                u32::from_le_bytes(buf[92..96].try_into().unwrap()) as usize,
            )
        } else {
            (0, 0, 0)
        };

        let (kv_b, sc_b) = self.page_byte_strides();
        let Some(proto_slot) = self.recr_slots.first() else {
            return Err(RadixKvError::OutOfRecurrentSlots(0));
        };
        let exp_qsa_tail_b = if self.any_qsa {
            proto_slot.qsa_k_tail.byte_len()
        } else {
            0
        };
        if snap_page_size != self.page_size
            || snap_attn_layers != self.n_attn_layers
            || snap_kv_b != kv_b
            || snap_sc_b != sc_b
            || snap_gdn_b != proto_slot.gdn_states.byte_len()
            || snap_conv_b != proto_slot.conv_states.byte_len()
            || snap_ple_b != proto_slot.ple_state.byte_len()
            || snap_mtp_h_b != proto_slot.mtp_pending_h.byte_len()
            || snap_qsa_tail_b != exp_qsa_tail_b
            || n_kv_pages < n_tokens.div_ceil(self.page_size)
            || n_mtp_pages < mtp_seq_len.div_ceil(self.page_size)
            || (self.any_qsa
                && (snap_qsa_mask != self.qsa_layer_mask()
                    || snap_kp_b != self.max_kp_bytes_per_page()))
        {
            return Err(RadixKvError::InvalidSnapshot("model/pool geometry mismatch".into()));
        }

        let base_page_bytes = 2 * kv_b + 2 * sc_b;
        let kv_total_bytes: usize = self
            .kv_layers
            .iter()
            .map(|l| n_kv_pages.saturating_mul(base_page_bytes + l.kp_bytes_per_page))
            .sum();
        let mtp_page_bytes = base_page_bytes + self.mtp_kv_layer.kp_bytes_per_page;
        let expected_len = header_len
            .checked_add(n_tokens.saturating_mul(4))
            .and_then(|x| x.checked_add(kv_total_bytes))
            .and_then(|x| x.checked_add(n_mtp_pages.saturating_mul(mtp_page_bytes)))
            .and_then(|x| {
                x.checked_add(
                    snap_gdn_b + snap_conv_b + snap_ple_b + snap_mtp_h_b + snap_qsa_tail_b,
                )
            })
            .ok_or_else(|| RadixKvError::InvalidSnapshot("size overflow".into()))?;
        if buf.len() < expected_len {
            return Err(RadixKvError::InvalidSnapshot(format!(
                "byte length mismatch: expected at least {expected_len}, got {}",
                buf.len()
            )));
        }
        let (restored_mrope_delta, restored_media_spans) =
            decode_media_spans_trailer(&buf[expected_len..])?;

        if let Some(old) = self.sessions.remove(session_id) {
            for p in old.kv_pages {
                self.release_page(p);
            }
            for p in old.mtp_kv_pages {
                self.release_mtp_page(p);
            }
            self.recr_slots[old.recr_slot].in_use = false;
        }

        if self.free_pages.len() < n_kv_pages || self.mtp_free_pages.len() < n_mtp_pages {
            return Err(RadixKvError::OutOfKvPages(self.num_pages));
        }
        if !self.recr_slots.iter().any(|r| !r.in_use) {
            return Err(RadixKvError::OutOfRecurrentSlots(self.recr_slots.len()));
        }

        let mut kv_pages = Vec::with_capacity(n_kv_pages);
        for _ in 0..n_kv_pages {
            kv_pages.push(self.alloc_page()?);
        }
        let mut mtp_kv_pages = Vec::with_capacity(n_mtp_pages);
        for _ in 0..n_mtp_pages {
            mtp_kv_pages.push(self.alloc_mtp_page()?);
        }
        let recr_slot = self.acquire_recr_slot()?;

        let mut cur = header_len;
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()));
            cur += 4;
        }

        let copy_layer_page_h2d =
            |layer: &LayerKvGpu, page_id: i32, src: &[u8]| -> Result<(), HipError> {
                let pid = page_id as usize;
                let kp_b = layer.kp_bytes_per_page;
                unsafe {
                    if kv_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            (layer.k_pages.as_ptr() as *mut u8).add(pid * kv_b) as *mut _,
                            src.as_ptr() as *const _,
                            kv_b,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            (layer.v_pages.as_ptr() as *mut u8).add(pid * kv_b) as *mut _,
                            src.as_ptr().add(kv_b) as *const _,
                            kv_b,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                    }
                    if sc_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            (layer.k_scales.as_ptr() as *mut u8).add(pid * sc_b) as *mut _,
                            src.as_ptr().add(2 * kv_b) as *const _,
                            sc_b,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            (layer.v_scales.as_ptr() as *mut u8).add(pid * sc_b) as *mut _,
                            src.as_ptr().add(2 * kv_b + sc_b) as *const _,
                            sc_b,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                    }
                    if kp_b > 0 {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            (layer.kpool_pages.as_ptr() as *mut u8).add(pid * kp_b) as *mut _,
                            src.as_ptr().add(2 * kv_b + 2 * sc_b) as *const _,
                            kp_b,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                    }
                }
                Ok(())
            };

        let upload_res = (|| -> Result<(), HipError> {
            for layer in &self.kv_layers {
                let l_page_bytes = base_page_bytes + layer.kp_bytes_per_page;
                for &pid in &kv_pages {
                    copy_layer_page_h2d(layer, pid, &buf[cur..cur + l_page_bytes])?;
                    cur += l_page_bytes;
                }
            }
            for &pid in &mtp_kv_pages {
                copy_layer_page_h2d(&self.mtp_kv_layer, pid, &buf[cur..cur + mtp_page_bytes])?;
                cur += mtp_page_bytes;
            }
            let slot = &mut self.recr_slots[recr_slot];
            for (dev_ptr, len) in [
                (slot.gdn_states.as_mut_ptr() as *mut u8, snap_gdn_b),
                (slot.conv_states.as_mut_ptr() as *mut u8, snap_conv_b),
                (slot.ple_state.as_mut_ptr() as *mut u8, snap_ple_b),
                (slot.mtp_pending_h.as_mut_ptr() as *mut u8, snap_mtp_h_b),
                (slot.qsa_k_tail.as_mut_ptr() as *mut u8, snap_qsa_tail_b),
            ] {
                if len > 0 {
                    unsafe {
                        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                            dev_ptr as *mut _,
                            buf.as_ptr().add(cur) as *const _,
                            len,
                            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                            stream.handle,
                        ))?;
                    }
                    cur += len;
                }
            }
            stream.synchronize()
        })();

        if let Err(e) = upload_res {
            for p in kv_pages {
                self.release_page(p);
            }
            for p in mtp_kv_pages {
                self.release_mtp_page(p);
            }
            self.recr_slots[recr_slot].in_use = false;
            return Err(RadixKvError::Hip(e));
        }

        if self.page_size == 16 {
            let mut h = 0u64;
            for (idx, chunk) in tokens.chunks_exact(16).enumerate() {
                if let Some(&pid) = kv_pages.get(idx) {
                    h = fnv1a_step(h, chunk);
                    let mut arr = [0u32; 16];
                    arr.copy_from_slice(&chunk[..16]);
                    self.radix_pages.insert(
                        RadixKey {
                            parent_hash: h,
                            page_tokens: arr,
                        },
                        pid,
                    );
                }
            }
        }

        let restored_len = tokens.len();
        self.sessions.insert(
            session_id.to_owned(),
            SessionState {
                session_id: session_id.to_owned(),
                tokens,
                kv_pages,
                mtp_kv_pages,
                mtp_seq_len,
                recr_slot,
                mrope_pos_delta: restored_mrope_delta,
                media_spans: restored_media_spans,
            },
        );
        Ok(restored_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_mrope_3d_positions_and_airs_trailer_roundtrip() {
        // Span 0: 3x2 grid (6 tokens) at token_start=3 -> max(3,2)=3, mrope_delta = 3 - 6 = -3
        let sp0 = MediaSpanMeta {
            token_start: 3,
            token_len: 6,
            llm_h: 2,
            llm_w: 3,
            content_sha256: [0xAA; 32],
        };
        assert_eq!(sp0.mrope_delta(), -3);

        // 1. Pre-image chunk [0..3) -> pure 1D [0, 1, 2]
        let (is_3d_pre, pos_pre) = compute_qwen_mrope_positions(0, 3, &[sp0.clone()]);
        assert!(!is_3d_pre);
        assert_eq!(pos_pre, vec![0, 1, 2]);

        // 2. Chunk [2..11) straddling text[2] + image[3..9) + text[9..11)
        let (is_3d_mid, pos_mid) = compute_qwen_mrope_positions(2, 9, &[sp0.clone()]);
        assert!(is_3d_mid);
        let nt = 9;
        let t_ax = &pos_mid[0..nt];
        let h_ax = &pos_mid[nt..2 * nt];
        let w_ax = &pos_mid[2 * nt..3 * nt];
        // abs=2 (text before image): (2, 2, 2)
        assert_eq!([t_ax[0], h_ax[0], w_ax[0]], [2, 2, 2]);
        // abs=3..9 (2 rows x 3 cols anchored at img_base=3)
        assert_eq!([t_ax[1], h_ax[1], w_ax[1]], [3, 3, 3]); // r=0, c=0
        assert_eq!([t_ax[3], h_ax[3], w_ax[3]], [3, 3, 5]); // r=0, c=2
        assert_eq!([t_ax[4], h_ax[4], w_ax[4]], [3, 4, 3]); // r=1, c=0
        assert_eq!([t_ax[6], h_ax[6], w_ax[6]], [3, 4, 5]); // r=1, c=2
        // abs=9, 10 (text after image): abs + delta(-3) = 6, 7!
        assert_eq!([t_ax[7], h_ax[7], w_ax[7]], [6, 6, 6]);
        assert_eq!([t_ax[8], h_ax[8], w_ax[8]], [7, 7, 7]);

        // 3. Pure post-image decode token at abs=11 -> 1D [8]
        let (is_3d_post, pos_post) = compute_qwen_mrope_positions(11, 1, &[sp0.clone()]);
        assert!(!is_3d_post);
        assert_eq!(pos_post, vec![8]);

        // 4. AIRSMM01 trailer roundtrip & legacy empty tail backward compatibility
        assert_eq!(decode_media_spans_trailer(&[]).unwrap(), (0, Vec::new()));
        let mut trailer = Vec::new();
        encode_media_spans_trailer(-3, &[sp0.clone()], &mut trailer);
        assert!(!trailer.is_empty());
        let (dec_delta, dec_spans) = decode_media_spans_trailer(&trailer).expect("decode trailer");
        assert_eq!(dec_delta, -3);
        assert_eq!(dec_spans, vec![sp0.clone()]);

        // 5. Radix hash mixing: no-op on empty spans, distinct on different content_sha256
        let base_h = 0x1234_5678_9abc_def0u64;
        assert_eq!(mix_media_spans_into_hash(base_h, 0, 128, &[]), base_h);
        let sp_alt = MediaSpanMeta {
            content_sha256: [0xBB; 32],
            ..sp0.clone()
        };
        let h0 = mix_media_spans_into_hash(base_h, 0, 128, &[sp0]);
        let h1 = mix_media_spans_into_hash(base_h, 0, 128, &[sp_alt]);
        assert_ne!(h0, base_h);
        assert_ne!(h0, h1);
    }
}
