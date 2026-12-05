use ahash::AHashMap;
use airig_hip::{DeviceBuffer, HipError, HipStream};
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

const SNAPSHOT_MAGIC: &[u8; 4] = b"AIRS";
const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_HEADER_LEN: usize = 80;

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
}

impl LayerKvGpu {
    pub fn alloc(num_pages: usize, page_size: usize, n_head_kv: usize, head_dim: usize) -> Result<Self, HipError> {
        let kv_elems = num_pages * page_size * n_head_kv * head_dim;
        let sc_elems = num_pages * page_size * n_head_kv;
        Ok(Self {
            k_pages: DeviceBuffer::alloc(kv_elems)?,
            v_pages: DeviceBuffer::alloc(kv_elems)?,
            k_scales: DeviceBuffer::alloc(sc_elems)?,
            v_scales: DeviceBuffer::alloc(sc_elems)?,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.k_pages.byte_len() + self.v_pages.byte_len() + self.k_scales.byte_len() + self.v_scales.byte_len()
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
    pub in_use: bool,
}

impl RecurrentSlot {
    pub fn alloc(
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
    ) -> Result<Self, HipError> {
        let hc_dim = (conv_elems_per_layer / 3).max(10240);
        Ok(Self {
            gdn_states: DeviceBuffer::alloc(n_recr_layers * gdn_elems_per_layer)?,
            conv_states: DeviceBuffer::alloc(n_recr_layers * conv_elems_per_layer)?,
            ple_state: DeviceBuffer::alloc(ple_elems.max(16))?,
            mtp_pending_h: DeviceBuffer::alloc(hc_dim)?,
            in_use: false,
        })
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        self.gdn_states.zero_async(stream)?;
        self.conv_states.zero_async(stream)?;
        self.ple_state.zero_async(stream)?;
        self.mtp_pending_h.zero_async(stream)?;
        Ok(())
    }

    pub fn clone_from_slot(&mut self, src: &Self, stream: &HipStream) -> Result<(), HipError> {
        self.gdn_states.copy_from_device(&src.gdn_states, stream)?;
        self.conv_states.copy_from_device(&src.conv_states, stream)?;
        self.ple_state.copy_from_device(&src.ple_state, stream)?;
        self.mtp_pending_h.copy_from_device(&src.mtp_pending_h, stream)?;
        Ok(())
    }

    pub fn byte_size(&self) -> usize {
        self.gdn_states.byte_len()
            + self.conv_states.byte_len()
            + self.ple_state.byte_len()
            + self.mtp_pending_h.byte_len()
    }
}

pub struct SessionState {
    pub session_id: String,
    pub tokens: Vec<u32>,
    pub kv_pages: Vec<i32>,
    pub mtp_kv_pages: Vec<i32>,
    pub mtp_seq_len: usize,
    pub recr_slot: usize,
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
        let mut kv_layers = Vec::with_capacity(n_attn_layers);
        for _ in 0..n_attn_layers {
            kv_layers.push(LayerKvGpu::alloc(num_pages, page_size, n_head_kv, head_dim)?);
        }
        let mtp_kv_layer = LayerKvGpu::alloc(num_pages, page_size, n_head_kv, head_dim)?;
        let mut recr_slots = Vec::with_capacity(num_recr_slots);
        for _ in 0..num_recr_slots {
            recr_slots.push(RecurrentSlot::alloc(
                n_recr_layers,
                gdn_elems_per_layer,
                conv_elems_per_layer,
                ple_elems,
            )?);
        }
        let free_pages = (0..num_pages as i32).rev().collect();
        let mtp_free_pages = (0..num_pages as i32).rev().collect();
        Ok(Self {
            num_pages,
            page_size,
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
        self.page_refcounts[p as usize] = 1;
        Ok(p)
    }

    fn release_page(&mut self, page_id: i32) {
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
        self.mtp_page_refcounts[p as usize] = 1;
        Ok(p)
    }

    fn release_mtp_page(&mut self, page_id: i32) {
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
            },
        );
        Ok(self.sessions.get(session_id).unwrap())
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
        let src_u = src_page as usize;
        let dst_u = dst_page as usize;
        for layer in layers {
            let kv_bytes_per_page = layer.k_pages.byte_len() / num_pages;
            let sc_bytes_per_page = layer.k_scales.byte_len() / num_pages;
            unsafe {
                airig_hip::ffi::hipMemcpyAsync(
                    (layer.k_pages.as_ptr() as *mut u8).add(dst_u * kv_bytes_per_page) as *mut _,
                    layer.k_pages.as_ptr().add(src_u * kv_bytes_per_page) as *const _,
                    kv_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                );
                airig_hip::ffi::hipMemcpyAsync(
                    (layer.v_pages.as_ptr() as *mut u8).add(dst_u * kv_bytes_per_page) as *mut _,
                    layer.v_pages.as_ptr().add(src_u * kv_bytes_per_page) as *const _,
                    kv_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                );
                airig_hip::ffi::hipMemcpyAsync(
                    (layer.k_scales.as_ptr() as *mut u8).add(dst_u * sc_bytes_per_page) as *mut _,
                    (layer.k_scales.as_ptr() as *const u8).add(src_u * sc_bytes_per_page) as *const _,
                    sc_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                );
                airig_hip::ffi::hipMemcpyAsync(
                    (layer.v_scales.as_ptr() as *mut u8).add(dst_u * sc_bytes_per_page) as *mut _,
                    (layer.v_scales.as_ptr() as *const u8).add(src_u * sc_bytes_per_page) as *const _,
                    sc_bytes_per_page,
                    airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.handle,
                );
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
        let (parent_tokens, parent_pages, parent_mtp_pages, parent_mtp_len, parent_recr) = {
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

    /// Persist a session's tokens, active FP8 KV + MTP KV pages, and GPU recurrent slot (`GDN` + `Conv1d` + `PLE` + `MTP h`)
    /// atomically to NVMe (`AIRS` v1 binary snapshot) using a single coalesced `stream.synchronize()`.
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
        let per_page_bytes = 2 * kv_b + 2 * sc_b;
        let gdn_b = slot.gdn_states.byte_len();
        let conv_b = slot.conv_states.byte_len();
        let ple_b = slot.ple_state.byte_len();
        let mtp_h_b = slot.mtp_pending_h.byte_len();

        let tok_bytes = s.tokens.len() * 4;
        let kv_total_bytes = s.kv_pages.len() * self.n_attn_layers * per_page_bytes;
        let mtp_kv_total_bytes = s.mtp_kv_pages.len() * per_page_bytes;
        let recr_total_bytes = gdn_b + conv_b + ple_b + mtp_h_b;
        let total_bytes =
            SNAPSHOT_HEADER_LEN + tok_bytes + kv_total_bytes + mtp_kv_total_bytes + recr_total_bytes;

        let mut buf = vec![0u8; total_bytes];
        buf[0..4].copy_from_slice(SNAPSHOT_MAGIC);
        buf[4..8].copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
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

        let mut cur = SNAPSHOT_HEADER_LEN;
        for &tok in &s.tokens {
            buf[cur..cur + 4].copy_from_slice(&tok.to_le_bytes());
            cur += 4;
        }

        let copy_layer_page_d2h = |layer: &LayerKvGpu, page_id: i32, dst: &mut [u8]| -> Result<(), HipError> {
            let pid = page_id as usize;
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
            }
            Ok(())
        };

        for layer in &self.kv_layers {
            for &pid in &s.kv_pages {
                copy_layer_page_d2h(layer, pid, &mut buf[cur..cur + per_page_bytes])?;
                cur += per_page_bytes;
            }
        }
        for &pid in &s.mtp_kv_pages {
            copy_layer_page_d2h(&self.mtp_kv_layer, pid, &mut buf[cur..cur + per_page_bytes])?;
            cur += per_page_bytes;
        }

        for (dev_ptr, len) in [
            (slot.gdn_states.as_ptr() as *const u8, gdn_b),
            (slot.conv_states.as_ptr() as *const u8, conv_b),
            (slot.ple_state.as_ptr() as *const u8, ple_b),
            (slot.mtp_pending_h.as_ptr() as *const u8, mtp_h_b),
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
        Ok(total_bytes)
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
        if buf.len() < SNAPSHOT_HEADER_LEN || &buf[0..4] != SNAPSHOT_MAGIC {
            return Err(RadixKvError::InvalidSnapshot("bad magic or truncated header".into()));
        }
        let ver = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if ver != SNAPSHOT_VERSION {
            return Err(RadixKvError::InvalidSnapshot(format!("unsupported version {ver}")));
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

        let (kv_b, sc_b) = self.page_byte_strides();
        let Some(proto_slot) = self.recr_slots.first() else {
            return Err(RadixKvError::OutOfRecurrentSlots(0));
        };
        if snap_page_size != self.page_size
            || snap_attn_layers != self.n_attn_layers
            || snap_kv_b != kv_b
            || snap_sc_b != sc_b
            || snap_gdn_b != proto_slot.gdn_states.byte_len()
            || snap_conv_b != proto_slot.conv_states.byte_len()
            || snap_ple_b != proto_slot.ple_state.byte_len()
            || snap_mtp_h_b != proto_slot.mtp_pending_h.byte_len()
        {
            return Err(RadixKvError::InvalidSnapshot("model/pool geometry mismatch".into()));
        }

        let per_page_bytes = 2 * kv_b + 2 * sc_b;
        let expected_len = SNAPSHOT_HEADER_LEN
            .checked_add(n_tokens.saturating_mul(4))
            .and_then(|x| x.checked_add(n_kv_pages.saturating_mul(self.n_attn_layers).saturating_mul(per_page_bytes)))
            .and_then(|x| x.checked_add(n_mtp_pages.saturating_mul(per_page_bytes)))
            .and_then(|x| x.checked_add(snap_gdn_b + snap_conv_b + snap_ple_b + snap_mtp_h_b))
            .ok_or_else(|| RadixKvError::InvalidSnapshot("size overflow".into()))?;
        if buf.len() != expected_len {
            return Err(RadixKvError::InvalidSnapshot(format!(
                "byte length mismatch: expected {expected_len}, got {}",
                buf.len()
            )));
        }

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

        let mut cur = SNAPSHOT_HEADER_LEN;
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()));
            cur += 4;
        }

        let copy_layer_page_h2d = |layer: &LayerKvGpu, page_id: i32, src: &[u8]| -> Result<(), HipError> {
            let pid = page_id as usize;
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
            }
            Ok(())
        };

        let upload_res = (|| -> Result<(), HipError> {
            for layer in &self.kv_layers {
                for &pid in &kv_pages {
                    copy_layer_page_h2d(layer, pid, &buf[cur..cur + per_page_bytes])?;
                    cur += per_page_bytes;
                }
            }
            for &pid in &mtp_kv_pages {
                copy_layer_page_h2d(&self.mtp_kv_layer, pid, &buf[cur..cur + per_page_bytes])?;
                cur += per_page_bytes;
            }
            let slot = &mut self.recr_slots[recr_slot];
            for (dev_ptr, len) in [
                (slot.gdn_states.as_mut_ptr() as *mut u8, snap_gdn_b),
                (slot.conv_states.as_mut_ptr() as *mut u8, snap_conv_b),
                (slot.ple_state.as_mut_ptr() as *mut u8, snap_ple_b),
                (slot.mtp_pending_h.as_mut_ptr() as *mut u8, snap_mtp_h_b),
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
            },
        );
        Ok(restored_len)
    }
}
