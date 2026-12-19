use crate::radix_kv::RadixKvError;
use ahash::AHashMap;
use airig_hip::{DeviceBuffer, HipError, HipStream};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const SNAPSHOT_MAGIC: &[u8; 4] = b"AIRS";
const SNAPSHOT_VERSION: u32 = 2;
const SNAPSHOT_HEADER_LEN: usize = 96;

pub struct LayerMlaGpu {
    pub c_pages: DeviceBuffer<u8>,
    pub c_scales: DeviceBuffer<f32>,
    pub k_pe_pages: DeviceBuffer<u16>,
    pub kpool_pages: DeviceBuffer<u16>,
    pub kpe_bytes_per_page: usize,
    pub kp_bytes_per_page: usize,
}

impl LayerMlaGpu {
    pub fn alloc(
        num_pages: usize,
        page_size: usize,
        kpool: usize,
        kv_lora_rank: usize,
        rope_dim_count: usize,
        indexer_head_size: usize,
        has_indexer: bool,
    ) -> Result<Self, HipError> {
        assert!(page_size > 0 && kpool > 0 && page_size % kpool == 0);
        let pools_per_page = page_size / kpool;
        let kpe_elems_per_page = page_size * rope_dim_count;
        let kp_elems_per_page = if has_indexer {
            pools_per_page * indexer_head_size
        } else {
            0
        };
        Ok(Self {
            c_pages: DeviceBuffer::alloc((num_pages * page_size * kv_lora_rank).max(16))?,
            c_scales: DeviceBuffer::alloc((num_pages * page_size).max(16))?,
            k_pe_pages: DeviceBuffer::alloc((num_pages * kpe_elems_per_page).max(16))?,
            kpool_pages: DeviceBuffer::alloc((num_pages * kp_elems_per_page).max(16))?,
            kpe_bytes_per_page: kpe_elems_per_page * 2,
            kp_bytes_per_page: kp_elems_per_page * 2,
        })
    }

    #[inline]
    pub fn page_byte_strides(&self, num_pages: usize) -> (usize, usize, usize, usize) {
        if num_pages == 0 {
            return (0, 0, 0, 0);
        }
        (
            self.c_pages.byte_len() / num_pages,
            self.c_scales.byte_len() / num_pages,
            self.kpe_bytes_per_page,
            self.kp_bytes_per_page,
        )
    }

    pub fn byte_size(&self) -> usize {
        self.c_pages.byte_len()
            + self.c_scales.byte_len()
            + self.k_pe_pages.byte_len()
            + self.kpool_pages.byte_len()
    }
}

pub struct KdaRecurrentSlot {
    /// BF16 KDA matrix states across all KDA layers: `[n_kda_layers, n_head * d_head * d_head]`.
    pub kda_states: DeviceBuffer<u16>,
    /// Q/K/V causal conv1d histories across all KDA layers: `[n_kda_layers, 3 * (d_conv - 1) * d_inner]`.
    pub conv_states: DeviceBuffer<f32>,
    /// Incomplete `kpool` key tail tokens across trunk+MTP MLA layers: `[(n_mla_layers + 1), kpool - 1, indexer_head_size]`.
    pub kpool_tail_ik: DeviceBuffer<f32>,
    /// Incomplete `kpool` gate tail tokens across trunk+MTP MLA layers: `[(n_mla_layers + 1), kpool - 1, indexer_head_size]`.
    pub kpool_tail_ig: DeviceBuffer<f32>,
    /// Last trunk post-norm hidden state `[n_embd]` carried for MTP draft steps.
    pub mtp_pending_h: DeviceBuffer<f32>,
    pub in_use: bool,
}

impl KdaRecurrentSlot {
    pub fn alloc(
        n_kda_layers: usize,
        kda_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        n_mla_layers: usize,
        kpool: usize,
        indexer_head_size: usize,
        n_embd: usize,
    ) -> Result<Self, HipError> {
        let tail_elems = (n_mla_layers + 1) * kpool.saturating_sub(1).max(1) * indexer_head_size;
        Ok(Self {
            kda_states: DeviceBuffer::alloc((n_kda_layers * kda_elems_per_layer).max(16))?,
            conv_states: DeviceBuffer::alloc((n_kda_layers * conv_elems_per_layer).max(16))?,
            kpool_tail_ik: DeviceBuffer::alloc(tail_elems.max(16))?,
            kpool_tail_ig: DeviceBuffer::alloc(tail_elems.max(16))?,
            mtp_pending_h: DeviceBuffer::alloc(n_embd.max(16))?,
            in_use: false,
        })
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        self.kda_states.zero_async(stream)?;
        self.conv_states.zero_async(stream)?;
        self.kpool_tail_ik.zero_async(stream)?;
        self.kpool_tail_ig.zero_async(stream)?;
        self.mtp_pending_h.zero_async(stream)?;
        Ok(())
    }

    pub fn clone_from_slot(&mut self, src: &Self, stream: &HipStream) -> Result<(), HipError> {
        self.kda_states.copy_from_device(&src.kda_states, stream)?;
        self.conv_states.copy_from_device(&src.conv_states, stream)?;
        self.kpool_tail_ik.copy_from_device(&src.kpool_tail_ik, stream)?;
        self.kpool_tail_ig.copy_from_device(&src.kpool_tail_ig, stream)?;
        self.mtp_pending_h.copy_from_device(&src.mtp_pending_h, stream)?;
        Ok(())
    }

    pub fn byte_size(&self) -> usize {
        self.kda_states.byte_len()
            + self.conv_states.byte_len()
            + self.kpool_tail_ik.byte_len()
            + self.kpool_tail_ig.byte_len()
            + self.mtp_pending_h.byte_len()
    }
}

pub struct MlaRecurrentCheckpoint {
    pub token_len: usize,
    pub mtp_seq_len: usize,
    pub kda_states: Vec<u16>,
    pub conv_states: Vec<f32>,
    pub kpool_tail_ik: Vec<f32>,
    pub kpool_tail_ig: Vec<f32>,
    pub mtp_pending_h: Vec<f32>,
}

pub struct MlaSessionState {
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

pub struct MlaSwarmStatePool {
    pub num_pages: usize,
    pub page_size: usize,
    pub kpool: usize,
    pub n_mla_layers: usize,
    pub kv_lora_rank: usize,
    pub rope_dim_count: usize,
    pub indexer_head_size: usize,
    pub n_kda_layers: usize,
    pub kda_elems_per_layer: usize,
    pub conv_elems_per_layer: usize,
    pub n_embd: usize,
    pub mla_layers: Vec<LayerMlaGpu>,
    pub mtp_mla_layer: LayerMlaGpu,
    pub recr_slots: Vec<KdaRecurrentSlot>,
    page_refcounts: Vec<u32>,
    free_pages: Vec<i32>,
    mtp_page_refcounts: Vec<u32>,
    mtp_free_pages: Vec<i32>,
    radix_pages: AHashMap<RadixKey, i32>,
    sessions: AHashMap<String, MlaSessionState>,
}

impl MlaSwarmStatePool {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        num_pages: usize,
        page_size: usize,
        kpool: usize,
        n_mla_layers: usize,
        kv_lora_rank: usize,
        indexer_head_size: usize,
        n_kda_layers: usize,
        kda_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        n_embd: usize,
        num_recr_slots: usize,
    ) -> Result<Self, RadixKvError> {
        Self::alloc_ext(
            num_pages,
            page_size,
            kpool,
            n_mla_layers,
            kv_lora_rank,
            0,
            indexer_head_size,
            &vec![true; n_mla_layers],
            true,
            n_kda_layers,
            kda_elems_per_layer,
            conv_elems_per_layer,
            n_embd,
            num_recr_slots,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_ext(
        num_pages: usize,
        page_size: usize,
        kpool: usize,
        n_mla_layers: usize,
        kv_lora_rank: usize,
        rope_dim_count: usize,
        indexer_head_size: usize,
        mla_has_indexer: &[bool],
        mtp_has_indexer: bool,
        n_kda_layers: usize,
        kda_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        n_embd: usize,
        num_recr_slots: usize,
    ) -> Result<Self, RadixKvError> {
        let mut mla_layers = Vec::with_capacity(n_mla_layers);
        for i in 0..n_mla_layers {
            let has_idx = mla_has_indexer.get(i).copied().unwrap_or(true);
            mla_layers.push(LayerMlaGpu::alloc(
                num_pages,
                page_size,
                kpool,
                kv_lora_rank,
                rope_dim_count,
                indexer_head_size,
                has_idx,
            )?);
        }
        let mtp_mla_layer = LayerMlaGpu::alloc(
            num_pages,
            page_size,
            kpool,
            kv_lora_rank,
            rope_dim_count,
            indexer_head_size,
            mtp_has_indexer,
        )?;
        let mut recr_slots = Vec::with_capacity(num_recr_slots);
        for _ in 0..num_recr_slots {
            recr_slots.push(KdaRecurrentSlot::alloc(
                n_kda_layers,
                kda_elems_per_layer,
                conv_elems_per_layer,
                n_mla_layers,
                kpool,
                indexer_head_size,
                n_embd,
            )?);
        }
        let free_pages = (0..num_pages as i32).rev().collect();
        let mtp_free_pages = (0..num_pages as i32).rev().collect();
        Ok(Self {
            num_pages,
            page_size,
            kpool,
            n_mla_layers,
            kv_lora_rank,
            rope_dim_count,
            indexer_head_size,
            n_kda_layers,
            kda_elems_per_layer,
            conv_elems_per_layer,
            n_embd,
            mla_layers,
            mtp_mla_layer,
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
        let mla: usize = self.mla_layers.iter().map(|l| l.byte_size()).sum();
        let rc: usize = self.recr_slots.iter().map(|r| r.byte_size()).sum();
        mla + self.mtp_mla_layer.byte_size() + rc
    }

    pub fn used_pages(&self) -> usize {
        self.num_pages - self.free_pages.len()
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

    pub fn get_session(&self, id: &str) -> Option<&MlaSessionState> {
        self.sessions.get(id)
    }

    pub fn get_session_mut(&mut self, id: &str) -> Option<&mut MlaSessionState> {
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

    pub fn create_session(&mut self, session_id: &str, stream: &HipStream) -> Result<&MlaSessionState, RadixKvError> {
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
            MlaSessionState {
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

    fn copy_mla_pages_slice_device(
        layers: &[LayerMlaGpu],
        num_pages: usize,
        src_page: i32,
        dst_page: i32,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        let src_u = src_page as usize;
        let dst_u = dst_page as usize;
        for layer in layers {
            let (c_bytes, sc_bytes, kpe_bytes, kp_bytes) = layer.page_byte_strides(num_pages);
            unsafe {
                if c_bytes > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.c_pages.as_ptr() as *mut u8).add(dst_u * c_bytes) as *mut _,
                        layer.c_pages.as_ptr().add(src_u * c_bytes) as *const _,
                        c_bytes,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
                if sc_bytes > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.c_scales.as_ptr() as *mut u8).add(dst_u * sc_bytes) as *mut _,
                        (layer.c_scales.as_ptr() as *const u8).add(src_u * sc_bytes) as *const _,
                        sc_bytes,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
                if kpe_bytes > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.k_pe_pages.as_ptr() as *mut u8).add(dst_u * kpe_bytes) as *mut _,
                        (layer.k_pe_pages.as_ptr() as *const u8).add(src_u * kpe_bytes) as *const _,
                        kpe_bytes,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
                if kp_bytes > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.kpool_pages.as_ptr() as *mut u8).add(dst_u * kp_bytes) as *mut _,
                        (layer.kpool_pages.as_ptr() as *const u8).add(src_u * kp_bytes) as *const _,
                        kp_bytes,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
            }
        }
        Ok(())
    }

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

        if tail_off != 0 {
            let last_page = *self.sessions[session_id].kv_pages.last().unwrap();
            if self.page_refcounts[last_page as usize] > 1 {
                let fresh_page = self.alloc_page()?;
                Self::copy_mla_pages_slice_device(
                    &self.mla_layers,
                    self.num_pages,
                    last_page,
                    fresh_page,
                    stream,
                )?;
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
                Self::copy_mla_pages_slice_device(
                    std::slice::from_ref(&self.mtp_mla_layer),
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

        if self.page_size == 16 {
            let mut h = 0u64;
            for (idx, chunk) in parent_tokens.chunks_exact(16).enumerate() {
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
        }

        self.sessions.insert(
            child_id.to_owned(),
            MlaSessionState {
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

    pub fn capture_checkpoint(
        &self,
        session_id: &str,
        stream: &HipStream,
    ) -> Result<MlaRecurrentCheckpoint, RadixKvError> {
        let s = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?;
        let slot = &self.recr_slots[s.recr_slot];
        let mut kda_states = vec![0u16; slot.kda_states.len()];
        let mut conv_states = vec![0.0f32; slot.conv_states.len()];
        let mut kpool_tail_ik = vec![0.0f32; slot.kpool_tail_ik.len()];
        let mut kpool_tail_ig = vec![0.0f32; slot.kpool_tail_ig.len()];
        let mut mtp_pending_h = vec![0.0f32; slot.mtp_pending_h.len()];
        slot.kda_states.copy_to_host(&mut kda_states, stream)?;
        slot.conv_states.copy_to_host(&mut conv_states, stream)?;
        slot.kpool_tail_ik.copy_to_host(&mut kpool_tail_ik, stream)?;
        slot.kpool_tail_ig.copy_to_host(&mut kpool_tail_ig, stream)?;
        slot.mtp_pending_h.copy_to_host(&mut mtp_pending_h, stream)?;
        stream.synchronize()?;
        Ok(MlaRecurrentCheckpoint {
            token_len: s.tokens.len(),
            mtp_seq_len: s.mtp_seq_len,
            kda_states,
            conv_states,
            kpool_tail_ik,
            kpool_tail_ig,
            mtp_pending_h,
        })
    }

    pub fn restore_checkpoint(
        &mut self,
        session_id: &str,
        ckpt: &MlaRecurrentCheckpoint,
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
        self.truncate_mtp_kv(session_id, ckpt.mtp_seq_len);
        let rslot = self
            .sessions
            .get(session_id)
            .ok_or_else(|| RadixKvError::SessionNotFound(session_id.to_owned()))?
            .recr_slot;
        let slot = &mut self.recr_slots[rslot];
        slot.kda_states.copy_from_host(&ckpt.kda_states, stream)?;
        slot.conv_states.copy_from_host(&ckpt.conv_states, stream)?;
        slot.kpool_tail_ik.copy_from_host(&ckpt.kpool_tail_ik, stream)?;
        slot.kpool_tail_ig.copy_from_host(&ckpt.kpool_tail_ig, stream)?;
        slot.mtp_pending_h.copy_from_host(&ckpt.mtp_pending_h, stream)?;
        stream.synchronize()?;
        Ok(())
    }

    fn page_byte_strides(&self) -> (usize, usize, usize, usize) {
        if self.num_pages == 0 {
            return (0, 0, 0, 0);
        }
        let layer = self.mla_layers.first().unwrap_or(&self.mtp_mla_layer);
        layer.page_byte_strides(self.num_pages)
    }

    /// Persist tokens, paged FP8 MLA + RoPE/Indexer pages, and KDA recurrent slot to NVMe (`AIRS` v2).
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
        let (c_b, sc_b, kpe_b, kp_b) = self.page_byte_strides();

        let kda_b = slot.kda_states.byte_len();
        let conv_b = slot.conv_states.byte_len();
        let tail_ik_b = slot.kpool_tail_ik.byte_len();
        let tail_ig_b = slot.kpool_tail_ig.byte_len();
        let mtp_h_b = slot.mtp_pending_h.byte_len();

        let tok_bytes = s.tokens.len() * 4;
        let kv_total_bytes: usize = self
            .mla_layers
            .iter()
            .map(|l| {
                let (lc, lsc, lkpe, lkp) = l.page_byte_strides(self.num_pages);
                s.kv_pages.len() * (lc + lsc + lkpe + lkp)
            })
            .sum();
        let mtp_per_page = {
            let (lc, lsc, lkpe, lkp) = self.mtp_mla_layer.page_byte_strides(self.num_pages);
            lc + lsc + lkpe + lkp
        };
        let mtp_kv_total_bytes = s.mtp_kv_pages.len() * mtp_per_page;
        let recr_total_bytes = kda_b + conv_b + tail_ik_b + tail_ig_b + mtp_h_b;
        let total_bytes =
            SNAPSHOT_HEADER_LEN + tok_bytes + kv_total_bytes + mtp_kv_total_bytes + recr_total_bytes;

        let mut buf = vec![0u8; total_bytes];
        buf[0..4].copy_from_slice(SNAPSHOT_MAGIC);
        buf[4..8].copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&(self.page_size as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.kpool as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(self.n_mla_layers as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(self.kv_lora_rank as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(self.indexer_head_size as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(c_b as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(sc_b as u32).to_le_bytes());
        buf[36..40].copy_from_slice(&(kp_b as u32).to_le_bytes());
        buf[40..48].copy_from_slice(&(kda_b as u64).to_le_bytes());
        buf[48..56].copy_from_slice(&(conv_b as u64).to_le_bytes());
        buf[56..60].copy_from_slice(&(tail_ik_b as u32).to_le_bytes());
        buf[60..64].copy_from_slice(&(tail_ig_b as u32).to_le_bytes());
        buf[64..68].copy_from_slice(&(mtp_h_b as u32).to_le_bytes());
        buf[68..72].copy_from_slice(&(s.kv_pages.len() as u32).to_le_bytes());
        buf[72..76].copy_from_slice(&(s.mtp_kv_pages.len() as u32).to_le_bytes());
        buf[76..80].copy_from_slice(&(kpe_b as u32).to_le_bytes());
        buf[80..88].copy_from_slice(&(s.tokens.len() as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&(s.mtp_seq_len as u64).to_le_bytes());

        let mut cur = SNAPSHOT_HEADER_LEN;
        for &tok in &s.tokens {
            buf[cur..cur + 4].copy_from_slice(&tok.to_le_bytes());
            cur += 4;
        }

        let copy_layer_page_d2h = |layer: &LayerMlaGpu, page_id: i32, dst: &mut [u8]| -> Result<(), HipError> {
            let pid = page_id as usize;
            let (lc, lsc, lkpe, lkp) = layer.page_byte_strides(self.num_pages);
            let mut off = 0usize;
            unsafe {
                if lc > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        dst.as_mut_ptr().add(off) as *mut _,
                        layer.c_pages.as_ptr().add(pid * lc) as *const _,
                        lc,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.handle,
                    ))?;
                    off += lc;
                }
                if lsc > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        dst.as_mut_ptr().add(off) as *mut _,
                        (layer.c_scales.as_ptr() as *const u8).add(pid * lsc) as *const _,
                        lsc,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.handle,
                    ))?;
                    off += lsc;
                }
                if lkpe > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        dst.as_mut_ptr().add(off) as *mut _,
                        (layer.k_pe_pages.as_ptr() as *const u8).add(pid * lkpe) as *const _,
                        lkpe,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.handle,
                    ))?;
                    off += lkpe;
                }
                if lkp > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        dst.as_mut_ptr().add(off) as *mut _,
                        (layer.kpool_pages.as_ptr() as *const u8).add(pid * lkp) as *const _,
                        lkp,
                        airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                        stream.handle,
                    ))?;
                }
            }
            Ok(())
        };

        for layer in &self.mla_layers {
            let (lc, lsc, lkpe, lkp) = layer.page_byte_strides(self.num_pages);
            let lp_b = lc + lsc + lkpe + lkp;
            for &pid in &s.kv_pages {
                copy_layer_page_d2h(layer, pid, &mut buf[cur..cur + lp_b])?;
                cur += lp_b;
            }
        }
        for &pid in &s.mtp_kv_pages {
            copy_layer_page_d2h(&self.mtp_mla_layer, pid, &mut buf[cur..cur + mtp_per_page])?;
            cur += mtp_per_page;
        }

        for (dev_ptr, len) in [
            (slot.kda_states.as_ptr() as *const u8, kda_b),
            (slot.conv_states.as_ptr() as *const u8, conv_b),
            (slot.kpool_tail_ik.as_ptr() as *const u8, tail_ik_b),
            (slot.kpool_tail_ig.as_ptr() as *const u8, tail_ig_b),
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

    /// Restore a session from an NVMe `.airs` v2 snapshot into `session_id`.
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
        let snap_kpool = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let snap_mla_layers = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
        let snap_kv_lora = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
        let snap_idx_head = u32::from_le_bytes(buf[24..28].try_into().unwrap()) as usize;
        let snap_c_b = u32::from_le_bytes(buf[28..32].try_into().unwrap()) as usize;
        let snap_sc_b = u32::from_le_bytes(buf[32..36].try_into().unwrap()) as usize;
        let snap_kp_b = u32::from_le_bytes(buf[36..40].try_into().unwrap()) as usize;
        let snap_kda_b = u64::from_le_bytes(buf[40..48].try_into().unwrap()) as usize;
        let snap_conv_b = u64::from_le_bytes(buf[48..56].try_into().unwrap()) as usize;
        let snap_tail_ik_b = u32::from_le_bytes(buf[56..60].try_into().unwrap()) as usize;
        let snap_tail_ig_b = u32::from_le_bytes(buf[60..64].try_into().unwrap()) as usize;
        let snap_mtp_h_b = u32::from_le_bytes(buf[64..68].try_into().unwrap()) as usize;
        let n_kv_pages = u32::from_le_bytes(buf[68..72].try_into().unwrap()) as usize;
        let n_mtp_pages = u32::from_le_bytes(buf[72..76].try_into().unwrap()) as usize;
        let snap_kpe_b = u32::from_le_bytes(buf[76..80].try_into().unwrap()) as usize;
        let n_tokens = u64::from_le_bytes(buf[80..88].try_into().unwrap()) as usize;
        let mtp_seq_len = u64::from_le_bytes(buf[88..96].try_into().unwrap()) as usize;

        let (c_b, sc_b, kpe_b, kp_b) = self.page_byte_strides();
        let Some(proto_slot) = self.recr_slots.first() else {
            return Err(RadixKvError::OutOfRecurrentSlots(0));
        };
        if snap_page_size != self.page_size
            || snap_kpool != self.kpool
            || snap_mla_layers != self.n_mla_layers
            || snap_kv_lora != self.kv_lora_rank
            || snap_idx_head != self.indexer_head_size
            || snap_c_b != c_b
            || snap_sc_b != sc_b
            || snap_kpe_b != kpe_b
            || snap_kp_b != kp_b
            || snap_kda_b != proto_slot.kda_states.byte_len()
            || snap_conv_b != proto_slot.conv_states.byte_len()
            || snap_tail_ik_b != proto_slot.kpool_tail_ik.byte_len()
            || snap_tail_ig_b != proto_slot.kpool_tail_ig.byte_len()
            || snap_mtp_h_b != proto_slot.mtp_pending_h.byte_len()
        {
            return Err(RadixKvError::InvalidSnapshot("model/pool geometry mismatch".into()));
        }

        let kv_expected_bytes: usize = self
            .mla_layers
            .iter()
            .map(|l| {
                let (lc, lsc, lkpe, lkp) = l.page_byte_strides(self.num_pages);
                n_kv_pages.saturating_mul(lc + lsc + lkpe + lkp)
            })
            .sum();
        let mtp_per_page = {
            let (lc, lsc, lkpe, lkp) = self.mtp_mla_layer.page_byte_strides(self.num_pages);
            lc + lsc + lkpe + lkp
        };
        let expected_len = SNAPSHOT_HEADER_LEN
            .checked_add(n_tokens.saturating_mul(4))
            .and_then(|x| x.checked_add(kv_expected_bytes))
            .and_then(|x| x.checked_add(n_mtp_pages.saturating_mul(mtp_per_page)))
            .and_then(|x| x.checked_add(snap_kda_b + snap_conv_b + snap_tail_ik_b + snap_tail_ig_b + snap_mtp_h_b))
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

        let copy_layer_page_h2d = |layer: &LayerMlaGpu, page_id: i32, src: &[u8]| -> Result<(), HipError> {
            let pid = page_id as usize;
            let (lc, lsc, lkpe, lkp) = layer.page_byte_strides(self.num_pages);
            let mut off = 0usize;
            unsafe {
                if lc > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.c_pages.as_ptr() as *mut u8).add(pid * lc) as *mut _,
                        src.as_ptr().add(off) as *const _,
                        lc,
                        airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.handle,
                    ))?;
                    off += lc;
                }
                if lsc > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.c_scales.as_ptr() as *mut u8).add(pid * lsc) as *mut _,
                        src.as_ptr().add(off) as *const _,
                        lsc,
                        airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.handle,
                    ))?;
                    off += lsc;
                }
                if lkpe > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.k_pe_pages.as_ptr() as *mut u8).add(pid * lkpe) as *mut _,
                        src.as_ptr().add(off) as *const _,
                        lkpe,
                        airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.handle,
                    ))?;
                    off += lkpe;
                }
                if lkp > 0 {
                    airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
                        (layer.kpool_pages.as_ptr() as *mut u8).add(pid * lkp) as *mut _,
                        src.as_ptr().add(off) as *const _,
                        lkp,
                        airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                        stream.handle,
                    ))?;
                }
            }
            Ok(())
        };

        let upload_res = (|| -> Result<(), HipError> {
            for layer in &self.mla_layers {
                let (lc, lsc, lkpe, lkp) = layer.page_byte_strides(self.num_pages);
                let lp_b = lc + lsc + lkpe + lkp;
                for &pid in &kv_pages {
                    copy_layer_page_h2d(layer, pid, &buf[cur..cur + lp_b])?;
                    cur += lp_b;
                }
            }
            for &pid in &mtp_kv_pages {
                copy_layer_page_h2d(&self.mtp_mla_layer, pid, &buf[cur..cur + mtp_per_page])?;
                cur += mtp_per_page;
            }
            let slot = &mut self.recr_slots[recr_slot];
            for (dev_ptr, len) in [
                (slot.kda_states.as_mut_ptr() as *mut u8, snap_kda_b),
                (slot.conv_states.as_mut_ptr() as *mut u8, snap_conv_b),
                (slot.kpool_tail_ik.as_mut_ptr() as *mut u8, snap_tail_ik_b),
                (slot.kpool_tail_ig.as_mut_ptr() as *mut u8, snap_tail_ig_b),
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
            MlaSessionState {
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
