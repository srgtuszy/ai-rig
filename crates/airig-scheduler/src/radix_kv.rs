use ahash::AHashMap;
use airig_hip::{DeviceBuffer, HipError, HipStream};
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RadixKvError {
    #[error("HIP runtime error: {0}")]
    Hip(#[from] HipError),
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
}
