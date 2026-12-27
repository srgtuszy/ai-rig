use crate::common::{HybridTensor, ModelError, ReapLayerProfile, ScreenedLmHead, build_think_token_mask};
use crate::lora::{GpuLoraPair, GpuLoraRegistry, LayerLoraSlots};
use crate::qwen4exp::{
    BatchPrefillReq, EngineConfig, EngineStats, GenerationStats, SamplingParams, SwarmStepItem,
    SwarmStepOutput, next_u01, sample_from_logits, sample_or_verify_topk,
    verify_or_sample_from_logits,
};
use crate::spec_verify::{
    COUPLED_TOPK_MAX, NgramCopyDrafter, OnlineTrustTracker, TopKDist, verify_chain_traversal,
};
use crate::vision::{
    EncodedImageEmbeddings, PromptMediaSpan, StreamedVisionEncoder, VisionScratchPools,
    overwrite_chunk_media_spans,
};
use airig_cpu::{
    ColdExpertAosRef, ExpertRankEntry, PinnedPool, PleGatherer, compute_engram_indices,
    copy_bytes_nt, is_expert_slices_resident, load_expert_rank_table_header,
    moe_ffn_cpu_missed_aos_clamped, moe_ffn_cpu_missed_aos_clamped_async_cold,
    moe_ffn_cpu_missed_ext_clamped, moe_ffn_cpu_sparse_compact_with_host_clamped,
    save_expert_rank_table,
};
use airig_gguf::{
    BpeTokenizer, DSparkHyperParams, DeepSeekV41HyperParams, GgufModelSet, MetaValue,
    MmprojHyperParams, QuantType, TensorRef, discover_mmproj_for_shards,
};
use airig_grammar::{CompiledGrammar, VocabBytes};
use airig_hip::{
    DeviceBuffer, HipContext, HipError, HipEvent, HipKernels, HipStream, HostRegisteredRegion,
    PinnedHostBuffer,
};
use airig_scheduler::{
    MediaSpanMeta, decode_media_spans_trailer, encode_media_spans_trailer,
    mix_media_spans_into_hash,
};
use serde::{Deserialize, Serialize};
use std::alloc::Layout;
use std::collections::HashMap;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

const N_EMBD: usize = 5120;
const DSV41_IMAGE_TOKEN_ID: i32 = 129_264;
const HC_COUNT: usize = 4;
const HC_FLAT_DIM: usize = N_EMBD * HC_COUNT;
const SWA_WINDOW: usize = 128;
const SWA_RING_CAP: usize = 256;
const SWA_RING_MASK: i32 = (SWA_RING_CAP - 1) as i32;
const COMP_DIM: usize = 512;
const IDX_DIM: usize = 128;
const IDX_HEADS: usize = 32;
const IDX_TOP_K: usize = 512;
const KV_SRC_COUNT: usize = 4; // layers [2, 8, 14, 20]
const COMP_REM_COUNT: usize = 3; // layers [2, 8, 14] with ratio = 2
const RADIX_BLOCK_TOKENS: usize = 128;
const RADIX_RKV_HDR_BYTES: usize = 576;
const RADIX_SWA_HDR_BYTES: usize = 64;
const RADIX_RKV_PAYLOAD_BYTES: usize =
    3 * (64 * COMP_DIM + 64 * 4 + 64 * IDX_DIM + 64 * 4) + (128 * COMP_DIM + 128 * 4 + 128 * IDX_DIM + 128 * 4);
const RADIX_RKV_FILE_BYTES: usize = RADIX_RKV_HDR_BYTES + RADIX_RKV_PAYLOAD_BYTES;
const RADIX_MAX_KV_BLOCKS: usize = 262_144;
const CPU_MOE_MAX_T: usize = 64;
const REGIME_B_MAX_T: usize = 16;
const IDX_QUERY_TILE: usize = 64;
const DIRECT_IO_S0_WORKERS: usize = 6;
const DIRECT_IO_S1_WORKERS: usize = 2;
const DIRECT_IO_BUF_BYTES: usize = 4 * 1024 * 1024;
const COLD_MOE_SLOTS: usize = 2;
const COLD_HOST_SLOTS: usize = 3;
const COLD_MOE_SLOT_BYTES: usize = 80 * 1024 * 1024;
const REGIME_B_HDR_RING: usize = 4;
const REGIME_B_MAX_PCI_EXPS: usize = 8;
const DEFAULT_HOST_REGISTER_WARM_GIB: usize = 0;
const SIDECAR_HOT_SKIP_RANKS: usize = 5600;
const SIDECAR_MAGIC: &[u8; 8] = b"ARIGCS01";
const MAX_SPEC_K: usize = 5;
const MAX_VERIFY_K: usize = REGIME_B_MAX_T - 1;
const DSPARK_TARGET_TAPS: usize = 3;
const DSPARK_GPU_EXPERTS_PER_LAYER: usize = 128;
const STAGING_BYTES: usize = 192 * 1024 * 1024;

#[inline]
fn f32_to_bf16_bits_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

pub struct Dsv41CalibTapOut {
    pub n_seqs: usize,
    pub seq_len: usize,
    pub tap_start_layer: usize,
    pub top_k_logits: usize,
    pub engram_cols_dim: usize,
    pub token_ids: Vec<i32>,
    pub engram_in_l1: Vec<u16>,
    pub engram_in_l14: Vec<u16>,
    pub comp_kv_20_fp8: Vec<u8>,
    pub comp_kv_20_scale: Vec<f32>,
    pub idx_k_20_fp8: Vec<u8>,
    pub idx_k_20_scale: Vec<f32>,
    pub hc_pre_ffn_35: Vec<f32>,
    pub x_hc_36: Vec<u16>,
    pub dspark_taps: [Vec<u16>; 3],
    pub topk_ids: Vec<i32>,
    pub topk_logprobs: Vec<f32>,
    pub parity_top1_matches: usize,
    pub parity_checked: usize,
    pub parity_max_logprob_diff: f32,
}

struct Aligned4kBuf {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for Aligned4kBuf {}

impl Aligned4kBuf {
    fn new(cap: usize) -> Self {
        let len = cap.max(4096).next_multiple_of(4096);
        let layout = Layout::from_size_align(len, 4096).expect("valid 4K aligned layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, len, layout }
    }

    fn new_prefaulted_thp(cap: usize, pool: &PinnedPool) -> Self {
        const HUGE_ALIGN: usize = 2 * 1024 * 1024;
        let len = cap.max(HUGE_ALIGN).next_multiple_of(HUGE_ALIGN);
        let layout = Layout::from_size_align(len, HUGE_ALIGN).expect("valid 2M aligned layout");
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            let _ = libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
        }
        let n_workers = (pool.num_workers() + 1).max(1);
        let total_pages = len / 4096;
        let pages_per_worker = total_pages.div_ceil(n_workers);
        let base_addr = ptr as usize;
        pool.dispatch(n_workers, |wi| {
            let p_start = wi * pages_per_worker;
            let p_end = (p_start + pages_per_worker).min(total_pages);
            for p in p_start..p_end {
                unsafe {
                    std::ptr::write_volatile((base_addr + p * 4096) as *mut u8, 0);
                }
            }
        });
        Self { ptr, len, layout }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Aligned4kBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct Dsv41ShardIo {
    direct_file: Option<std::fs::File>,
    normal_file: std::fs::File,
    file_len: usize,
}

impl Dsv41ShardIo {
    fn open_shards(gguf: &GgufModelSet) -> Result<Vec<Self>, ModelError> {
        let mut out = Vec::with_capacity(gguf.shards.len());
        for sh in &gguf.shards {
            let file_len = sh.file().metadata()?.len() as usize;
            let normal_file = sh.file().try_clone()?;
            let direct_file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(sh.path())
                .ok();
            out.push(Self {
                direct_file,
                normal_file,
                file_len,
            });
        }
        Ok(out)
    }

    fn open_path(path: &Path) -> std::io::Result<Self> {
        let normal_file = std::fs::File::open(path)?;
        let file_len = normal_file.metadata()?.len() as usize;
        if file_len > 0 {
            unsafe {
                let _ = libc::posix_fadvise(
                    normal_file.as_raw_fd(),
                    0,
                    file_len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        let direct_file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .ok();
        Ok(Self {
            direct_file,
            normal_file,
            file_len,
        })
    }

    fn read_no_cache(
        &self,
        abs_off: usize,
        dst: &mut [u8],
        buf4k: &mut Aligned4kBuf,
    ) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if (abs_off & 4095) == 0
            && (dst.len() & 4095) == 0
            && ((dst.as_ptr() as usize) & 4095) == 0
            && let Some(ref dfd) = self.direct_file
            && abs_off.saturating_add(dst.len()) <= self.file_len
            && dfd.read_exact_at(dst, abs_off as u64).is_ok()
        {
            return Ok(());
        }
        let aligned_start = abs_off & !4095usize;
        let raw_end = abs_off + dst.len();
        let aligned_end = (raw_end + 4095usize) & !4095usize;
        if let Some(ref dfd) = self.direct_file
            && aligned_end <= self.file_len
        {
            let mut cur_aligned = aligned_start;
            let mut dst_off = 0usize;
            while dst_off < dst.len() {
                let io_len = (aligned_end - cur_aligned).min(buf4k.len());
                dfd.read_exact_at(&mut buf4k.as_mut_slice()[..io_len], cur_aligned as u64)?;
                let skip = if dst_off == 0 {
                    abs_off - aligned_start
                } else {
                    0
                };
                let take = (io_len - skip).min(dst.len() - dst_off);
                dst[dst_off..dst_off + take].copy_from_slice(&buf4k.as_slice()[skip..skip + take]);
                dst_off += take;
                cur_aligned += io_len;
            }
            return Ok(());
        }

        self.normal_file.read_exact_at(dst, abs_off as u64)?;
        let advise_start = abs_off.saturating_add(4095) & !4095usize;
        let advise_end = raw_end.min(self.file_len) & !4095usize;
        if advise_end > advise_start {
            unsafe {
                let _ = libc::posix_fadvise(
                    self.normal_file.as_raw_fd(),
                    advise_start as libc::off_t,
                    (advise_end - advise_start) as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(())
    }

    fn drop_page_cache_range(&self, base_ptr: usize, abs_off: usize, len: usize) {
        const PAGE_SIZE: usize = 4096;
        let end = abs_off.saturating_add(len).min(self.file_len);
        let aligned_start = abs_off.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let aligned_end = end & !(PAGE_SIZE - 1);
        if aligned_end <= aligned_start {
            return;
        }
        let aligned_len = aligned_end - aligned_start;
        let delta = aligned_start - abs_off;
        unsafe {
            let _ = libc::madvise(
                (base_ptr + delta) as *mut libc::c_void,
                aligned_len,
                libc::MADV_DONTNEED,
            );
            let _ = libc::posix_fadvise(
                self.normal_file.as_raw_fd(),
                aligned_start as libc::off_t,
                aligned_len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
}

#[derive(Clone, Copy)]
enum DirectReadSource {
    GgufShard(usize),
    SidecarStripe(u8),
}

#[derive(Clone, Copy)]
struct DirectReadJob {
    source: DirectReadSource,
    abs_off: usize,
    dst_addr: usize,
    len: usize,
}

const ZERO_DIRECT_READ_JOB: DirectReadJob = DirectReadJob {
    source: DirectReadSource::SidecarStripe(0),
    abs_off: 0,
    dst_addr: 0,
    len: 0,
};

struct DirectIoState {
    epoch: u64,
    jobs: Vec<DirectReadJob>,
    jobs_ptr: usize,
    jobs_len: usize,
    done_workers: usize,
    in_flight: bool,
    err: Option<String>,
    shutdown: bool,
}

struct DirectIoReaders {
    shards: Vec<Dsv41ShardIo>,
    sidecar_stripes: OnceLock<[Option<Dsv41ShardIo>; 2]>,
}

impl DirectIoReaders {
    #[inline]
    fn resolve(&self, src: DirectReadSource) -> Option<&Dsv41ShardIo> {
        match src {
            DirectReadSource::GgufShard(sidx) => self.shards.get(sidx),
            DirectReadSource::SidecarStripe(stripe) => self
                .sidecar_stripes
                .get()
                .and_then(|s| s[(stripe & 1) as usize].as_ref()),
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_uring_dio {
    use super::*;
    use std::sync::atomic::AtomicU32;

    const IORING_OP_READ_FIXED: u8 = 4;
    const IORING_OP_READ: u8 = 22;
    const IOSQE_FIXED_FILE: u8 = 1 << 0;
    const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
    const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
    const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
    const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
    const IORING_REGISTER_BUFFERS: libc::c_uint = 0;
    const IORING_UNREGISTER_BUFFERS: libc::c_uint = 1;
    const IORING_REGISTER_FILES: libc::c_uint = 2;
    const IORING_UNREGISTER_FILES: libc::c_uint = 3;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;
    const URING_ENTRIES: u32 = 512;
    const URING_SPLIT_BYTES: usize = 1024 * 1024; // 1 MiB per SQE saturates 8-ch PCIe 4.0 NVMe even for 1 expert
    const URING_FIXED_BUF_SLICE_BYTES: usize = 512 * 1024 * 1024; // <= 1 GiB Linux SZ_1G iovec limit

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        file_index: i32,
        addr3: u64,
        pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);
    const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
    const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);

    #[derive(Clone, Copy)]
    struct SubmittedChunk {
        source: DirectReadSource,
        abs_off: usize,
        dst_addr: usize,
        len: usize,
    }

    #[derive(Clone, Copy)]
    struct FixedBufRange {
        start: usize,
        end: usize,
        buf_index: u16,
    }

    pub(super) struct IoUringDirectRing {
        owner_tid: std::thread::ThreadId,
        ring_fd: i32,
        sq_ptr: *mut u8,
        sq_mmap_len: usize,
        cq_ptr: *mut u8,
        cq_mmap_len: usize,
        single_mmap: bool,
        sqes_ptr: *mut IoUringSqe,
        sqes_mmap_len: usize,
        sq_head: *const AtomicU32,
        sq_tail: *const AtomicU32,
        sq_mask: u32,
        sq_entries: u32,
        sq_array: *mut u32,
        cq_head: *const AtomicU32,
        cq_tail: *const AtomicU32,
        cq_mask: u32,
        cqes_ptr: *const IoUringCqe,
        in_flight: Vec<SubmittedChunk>,
        c0_scratch: Vec<(i32, bool, SubmittedChunk)>,
        c1_scratch: Vec<(i32, bool, SubmittedChunk)>,
        reg_gen: u64,
        files_registered: bool,
        shard_fixed_idx: Vec<i32>,
        sidecar_fixed_idx: [i32; 2],
        fixed_bufs: Vec<FixedBufRange>,
        fallback_buf4k: Aligned4kBuf,
    }

    unsafe impl Send for IoUringDirectRing {}

    impl IoUringDirectRing {
        #[inline]
        pub(super) fn matches_current_thread(&self) -> bool {
            self.owner_tid == std::thread::current().id()
        }

        #[inline]
        pub(super) fn is_idle(&self) -> bool {
            self.in_flight.is_empty()
        }

        pub(super) fn try_new() -> Option<Self> {
            if std::env::var("AIRIG_DISABLE_IO_URING").ok().as_deref() == Some("1") {
                return None;
            }
            let owner_tid = std::thread::current().id();
            // Prefer Linux 6.1+/7.0 SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN so NVMe MSI-X
            // completions never interrupt Zen 4 AVX-512 compute with async task_work IPIs.
            let flag_tiers = [
                IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN,
                IORING_SETUP_COOP_TASKRUN,
                0,
            ];
            let mut params = IoUringParams::default();
            let mut fd = -1i32;
            for &fl in &flag_tiers {
                params = IoUringParams {
                    flags: fl,
                    ..IoUringParams::default()
                };
                fd = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_setup,
                        URING_ENTRIES as libc::c_uint,
                        &mut params as *mut IoUringParams,
                    )
                } as i32;
                if fd >= 0 {
                    break;
                }
            }
            if fd < 0 || params.sq_entries == 0 || params.cq_entries == 0 {
                return None;
            }

            let sq_sz = (params.sq_off.array as usize)
                + (params.sq_entries as usize) * std::mem::size_of::<u32>();
            let cq_sz = (params.cq_off.cqes as usize)
                + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_mmap_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };

            let sq_raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    sq_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_raw == libc::MAP_FAILED {
                unsafe {
                    let _ = libc::close(fd);
                }
                return None;
            }
            let sq_ptr = sq_raw as *mut u8;

            let (cq_ptr, cq_mmap_len) = if single_mmap {
                (sq_ptr, 0usize)
            } else {
                let cq_raw = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        cq_sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if cq_raw == libc::MAP_FAILED {
                    unsafe {
                        let _ = libc::munmap(sq_raw, sq_mmap_len);
                        let _ = libc::close(fd);
                    }
                    return None;
                }
                (cq_raw as *mut u8, cq_sz)
            };

            let sqes_mmap_len =
                (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
            let sqes_raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    sqes_mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == libc::MAP_FAILED {
                unsafe {
                    if !single_mmap {
                        let _ = libc::munmap(cq_ptr as *mut libc::c_void, cq_mmap_len);
                    }
                    let _ = libc::munmap(sq_raw, sq_mmap_len);
                    let _ = libc::close(fd);
                }
                return None;
            }

            unsafe {
                let sq_mask = *(sq_ptr.add(params.sq_off.ring_mask as usize) as *const u32);
                let cq_mask = *(cq_ptr.add(params.cq_off.ring_mask as usize) as *const u32);
                let cap = params.sq_entries as usize;
                Some(Self {
                    owner_tid,
                    ring_fd: fd,
                    sq_ptr,
                    sq_mmap_len,
                    cq_ptr,
                    cq_mmap_len,
                    single_mmap,
                    sqes_ptr: sqes_raw as *mut IoUringSqe,
                    sqes_mmap_len,
                    sq_head: sq_ptr.add(params.sq_off.head as usize) as *const AtomicU32,
                    sq_tail: sq_ptr.add(params.sq_off.tail as usize) as *const AtomicU32,
                    sq_mask,
                    sq_entries: params.sq_entries,
                    sq_array: sq_ptr.add(params.sq_off.array as usize) as *mut u32,
                    cq_head: cq_ptr.add(params.cq_off.head as usize) as *const AtomicU32,
                    cq_tail: cq_ptr.add(params.cq_off.tail as usize) as *const AtomicU32,
                    cq_mask,
                    cqes_ptr: cq_ptr.add(params.cq_off.cqes as usize) as *const IoUringCqe,
                    in_flight: Vec::with_capacity(cap),
                    c0_scratch: Vec::with_capacity(cap),
                    c1_scratch: Vec::with_capacity(cap),
                    reg_gen: 0,
                    files_registered: false,
                    shard_fixed_idx: Vec::new(),
                    sidecar_fixed_idx: [-1; 2],
                    fixed_bufs: Vec::new(),
                    fallback_buf4k: Aligned4kBuf::new(URING_SPLIT_BYTES),
                })
            }
        }

        pub(super) fn sync_registrations(
            &mut self,
            target_gen: u64,
            readers: &DirectIoReaders,
            arenas: &[(usize, usize)],
        ) {
            if self.reg_gen == target_gen {
                return;
            }
            self.reg_gen = target_gen;

            // 1. Register open O_DIRECT shard + sidecar fds (`IOSQE_FIXED_FILE`) to skip per-SQE fget/fput.
            if self.files_registered {
                unsafe {
                    let _ = libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_UNREGISTER_FILES,
                        std::ptr::null::<libc::c_void>(),
                        0 as libc::c_uint,
                    );
                }
                self.files_registered = false;
            }
            self.shard_fixed_idx.clear();
            self.sidecar_fixed_idx = [-1; 2];
            let mut raw_fds: Vec<i32> = Vec::with_capacity(readers.shards.len() + 2);
            for s in &readers.shards {
                if let Some(ref f) = s.direct_file {
                    let idx = raw_fds.len() as i32;
                    raw_fds.push(f.as_raw_fd());
                    self.shard_fixed_idx.push(idx);
                } else {
                    self.shard_fixed_idx.push(-1);
                }
            }
            if let Some(stripes) = readers.sidecar_stripes.get() {
                for (si, opt_s) in stripes.iter().enumerate() {
                    if let Some(s) = opt_s
                        && let Some(ref f) = s.direct_file
                    {
                        let idx = raw_fds.len() as i32;
                        raw_fds.push(f.as_raw_fd());
                        self.sidecar_fixed_idx[si] = idx;
                    }
                }
            }
            if !raw_fds.is_empty() {
                let ret = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_REGISTER_FILES,
                        raw_fds.as_ptr(),
                        raw_fds.len() as libc::c_uint,
                    )
                };
                if ret == 0 {
                    self.files_registered = true;
                } else {
                    self.shard_fixed_idx.fill(-1);
                    self.sidecar_fixed_idx = [-1; 2];
                }
            }

            // 2. Register pinned host/GTT memory arenas (`IORING_OP_READ_FIXED`) in <= 512 MiB 4K-aligned iovecs
            //    to skip per-SQE pin_user_pages page-table walks when supported by the backing VMA.
            if !self.fixed_bufs.is_empty() {
                unsafe {
                    let _ = libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_UNREGISTER_BUFFERS,
                        std::ptr::null::<libc::c_void>(),
                        0 as libc::c_uint,
                    );
                }
                self.fixed_bufs.clear();
            }
            let mut iovs: Vec<libc::iovec> = Vec::new();
            let mut ranges: Vec<FixedBufRange> = Vec::new();
            for &(base, len) in arenas {
                if len < 4096 {
                    continue;
                }
                let aligned_start = (base + 4095) & !4095usize;
                let end = (base + len) & !4095usize;
                if end <= aligned_start {
                    continue;
                }
                let mut cur = aligned_start;
                while cur < end && iovs.len() < 512 {
                    let next_512m = ((cur / URING_FIXED_BUF_SLICE_BYTES) + 1)
                        * URING_FIXED_BUF_SLICE_BYTES;
                    let slice_end = next_512m.min(end);
                    let slen = slice_end - cur;
                    if slen >= 4096 {
                        let bidx = iovs.len() as u16;
                        iovs.push(libc::iovec {
                            iov_base: cur as *mut libc::c_void,
                            iov_len: slen,
                        });
                        ranges.push(FixedBufRange {
                            start: cur,
                            end: slice_end,
                            buf_index: bidx,
                        });
                    }
                    cur = slice_end;
                }
            }
            if !iovs.is_empty() {
                let ret = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_REGISTER_BUFFERS,
                        iovs.as_ptr(),
                        iovs.len() as libc::c_uint,
                    )
                };
                if ret == 0 {
                    self.fixed_bufs = ranges;
                }
            }
        }

        #[inline]
        fn resolve_fd(&self, readers: &DirectIoReaders, src: DirectReadSource) -> (i32, bool) {
            if self.files_registered {
                let fidx = match src {
                    DirectReadSource::GgufShard(sidx) => {
                        self.shard_fixed_idx.get(sidx).copied().unwrap_or(-1)
                    }
                    DirectReadSource::SidecarStripe(stripe) => {
                        self.sidecar_fixed_idx[(stripe & 1) as usize]
                    }
                };
                if fidx >= 0 {
                    return (fidx, true);
                }
            }
            let fd = readers
                .resolve(src)
                .and_then(|s| s.direct_file.as_ref())
                .map_or(-1, |f| f.as_raw_fd());
            (fd, false)
        }

        #[inline]
        fn find_fixed_buf(&self, addr: usize, len: usize) -> Option<u16> {
            let end = addr.checked_add(len)?;
            for fb in &self.fixed_bufs {
                if addr >= fb.start && end <= fb.end {
                    return Some(fb.buf_index);
                }
            }
            None
        }

        pub(super) fn try_submit_batch(
            &mut self,
            readers: &DirectIoReaders,
            q0_jobs: &[DirectReadJob],
            q1_jobs: &[DirectReadJob],
        ) -> Result<bool, ModelError> {
            self.try_submit_or_append_batch(readers, q0_jobs, q1_jobs, false)
        }

        pub(super) fn try_append_batch(
            &mut self,
            readers: &DirectIoReaders,
            q0_jobs: &[DirectReadJob],
            q1_jobs: &[DirectReadJob],
        ) -> Result<bool, ModelError> {
            self.try_submit_or_append_batch(readers, q0_jobs, q1_jobs, true)
        }

        fn try_submit_or_append_batch(
            &mut self,
            readers: &DirectIoReaders,
            q0_jobs: &[DirectReadJob],
            q1_jobs: &[DirectReadJob],
            append: bool,
        ) -> Result<bool, ModelError> {
            if !append && !self.in_flight.is_empty() {
                self.wait_batch(readers)?;
            }
            if q0_jobs.is_empty() && q1_jobs.is_empty() {
                return Ok(true);
            }

            // Count required 1 MiB sub-SQEs and verify 4K alignment + O_DIRECT fd availability.
            let mut total_chunks = 0usize;
            for job in q0_jobs.iter().chain(q1_jobs.iter()) {
                if job.len == 0 {
                    continue;
                }
                if ((job.abs_off | job.dst_addr | job.len) & 4095) != 0 {
                    return Ok(false);
                }
                let Some(sio) = readers.resolve(job.source) else {
                    return Ok(false);
                };
                if sio.direct_file.is_none() || job.abs_off.saturating_add(job.len) > sio.file_len {
                    return Ok(false);
                }
                total_chunks += job.len.div_ceil(URING_SPLIT_BYTES);
            }
            if total_chunks == 0 {
                return Ok(true);
            }
            let prev_len = if append { self.in_flight.len() } else { 0 };
            let cq_cap = (self.cq_mask as usize).saturating_add(1);
            if prev_len.saturating_add(total_chunks) > (self.sq_entries as usize).min(cq_cap) {
                return Ok(false);
            }

            // Expand q0 and q1 into pre-allocated scratch without per-layer heap allocation.
            self.c0_scratch.clear();
            for job in q0_jobs {
                if job.len == 0 {
                    continue;
                }
                let (fd, is_fixed_fd) = self.resolve_fd(readers, job.source);
                if fd < 0 {
                    return Ok(false);
                }
                let mut off = 0usize;
                while off < job.len {
                    let clen = (job.len - off).min(URING_SPLIT_BYTES);
                    self.c0_scratch.push((
                        fd,
                        is_fixed_fd,
                        SubmittedChunk {
                            source: job.source,
                            abs_off: job.abs_off + off,
                            dst_addr: job.dst_addr + off,
                            len: clen,
                        },
                    ));
                    off += clen;
                }
            }
            self.c1_scratch.clear();
            for job in q1_jobs {
                if job.len == 0 {
                    continue;
                }
                let (fd, is_fixed_fd) = self.resolve_fd(readers, job.source);
                if fd < 0 {
                    return Ok(false);
                }
                let mut off = 0usize;
                while off < job.len {
                    let clen = (job.len - off).min(URING_SPLIT_BYTES);
                    self.c1_scratch.push((
                        fd,
                        is_fixed_fd,
                        SubmittedChunk {
                            source: job.source,
                            abs_off: job.abs_off + off,
                            dst_addr: job.dst_addr + off,
                            len: clen,
                        },
                    ));
                    off += clen;
                }
            }

            let head = unsafe { (*self.sq_head).load(Ordering::Acquire) };
            let mut tail = unsafe { (*self.sq_tail).load(Ordering::Relaxed) };
            if (self.sq_entries - tail.wrapping_sub(head)) < total_chunks as u32 {
                return Ok(false);
            }

            if !append {
                self.in_flight.clear();
            }
            let c0_len = self.c0_scratch.len();
            let c1_len = self.c1_scratch.len();
            let mut i0 = 0usize;
            let mut i1 = 0usize;
            while i0 < c0_len || i1 < c1_len {
                // Match 5:1 stripe bandwidth ratio when interleaving dual-NVMe SQEs.
                for _ in 0..5 {
                    if i0 < c0_len {
                        let (fd, is_fixed_fd, ch) = self.c0_scratch[i0];
                        i0 += 1;
                        self.push_sqe(&mut tail, fd, is_fixed_fd, ch);
                    }
                }
                if i1 < c1_len {
                    let (fd, is_fixed_fd, ch) = self.c1_scratch[i1];
                    i1 += 1;
                    self.push_sqe(&mut tail, fd, is_fixed_fd, ch);
                }
            }

            unsafe {
                (*self.sq_tail).store(tail, Ordering::Release);
            }
            let to_submit = (self.in_flight.len() - prev_len) as u32;
            let mut submitted = 0u32;
            while submitted < to_submit {
                let ret = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_enter,
                        self.ring_fd,
                        (to_submit - submitted) as libc::c_uint,
                        0 as libc::c_uint,
                        0 as libc::c_uint,
                        std::ptr::null::<libc::sigset_t>(),
                        0usize,
                    )
                };
                if ret < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    let _ = self.reap_n(readers, prev_len + submitted as usize);
                    for idx in (prev_len + submitted as usize)..self.in_flight.len() {
                        let ch = self.in_flight[idx];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ch.dst_addr as *mut u8, ch.len)
                        };
                        readers
                            .resolve(ch.source)
                            .ok_or_else(|| {
                                ModelError::Io(std::io::Error::other("missing reader"))
                            })?
                            .read_no_cache(ch.abs_off, dst, &mut self.fallback_buf4k)?;
                    }
                    self.in_flight.clear();
                    unsafe {
                        let cur_h = (*self.sq_head).load(Ordering::Acquire);
                        (*self.sq_tail).store(cur_h, Ordering::Release);
                    }
                    return Ok(true);
                }
                if ret == 0 {
                    break;
                }
                submitted += ret as u32;
            }
            if submitted < to_submit {
                self.reap_n(readers, prev_len + submitted as usize)?;
                for idx in (prev_len + submitted as usize)..self.in_flight.len() {
                    let ch = self.in_flight[idx];
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut(ch.dst_addr as *mut u8, ch.len) };
                    readers
                        .resolve(ch.source)
                        .ok_or_else(|| ModelError::Io(std::io::Error::other("missing reader")))?
                        .read_no_cache(ch.abs_off, dst, &mut self.fallback_buf4k)?;
                }
                self.in_flight.clear();
                unsafe {
                    let cur_h = (*self.sq_head).load(Ordering::Acquire);
                    (*self.sq_tail).store(cur_h, Ordering::Release);
                }
            }
            Ok(true)
        }

        #[inline]
        fn push_sqe(&mut self, tail: &mut u32, fd: i32, is_fixed_fd: bool, ch: SubmittedChunk) {
            let uid = self.in_flight.len() as u64;
            let slot = (*tail & self.sq_mask) as usize;
            let (opcode, buf_index) = if let Some(bidx) = self.find_fixed_buf(ch.dst_addr, ch.len) {
                (IORING_OP_READ_FIXED, bidx)
            } else {
                (IORING_OP_READ, 0)
            };
            let flags = if is_fixed_fd { IOSQE_FIXED_FILE } else { 0 };
            unsafe {
                let sqe = self.sqes_ptr.add(slot);
                *sqe = IoUringSqe {
                    opcode,
                    flags,
                    fd,
                    off: ch.abs_off as u64,
                    addr: ch.dst_addr as u64,
                    len: ch.len as u32,
                    user_data: uid,
                    buf_index,
                    ..IoUringSqe::default()
                };
                *self.sq_array.add(slot) = slot as u32;
            }
            self.in_flight.push(ch);
            *tail = tail.wrapping_add(1);
        }

        fn reap_n(&mut self, readers: &DirectIoReaders, want: usize) -> Result<(), ModelError> {
            let mut reaped = 0usize;
            let mut first_err: Option<std::io::Error> = None;
            while reaped < want {
                let mut cq_h = unsafe { (*self.cq_head).load(Ordering::Relaxed) };
                let cq_t = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
                if cq_h == cq_t {
                    let need = (want - reaped) as libc::c_uint;
                    let ret = unsafe {
                        libc::syscall(
                            libc::SYS_io_uring_enter,
                            self.ring_fd,
                            0 as libc::c_uint,
                            need,
                            IORING_ENTER_GETEVENTS,
                            std::ptr::null::<libc::sigset_t>(),
                            0usize,
                        )
                    };
                    if ret < 0 {
                        let e = std::io::Error::last_os_error();
                        if e.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        break;
                    }
                    continue;
                }
                while cq_h != cq_t && reaped < want {
                    let cqe = unsafe { *self.cqes_ptr.add((cq_h & self.cq_mask) as usize) };
                    cq_h = cq_h.wrapping_add(1);
                    reaped += 1;
                    let idx = cqe.user_data as usize;
                    if let Some(&ch) = self.in_flight.get(idx) {
                        if cqe.res < 0 || (cqe.res as usize) < ch.len {
                            let done = cqe.res.max(0) as usize;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (ch.dst_addr + done) as *mut u8,
                                    ch.len - done,
                                )
                            };
                            if let Some(sio) = readers.resolve(ch.source) {
                                if let Err(e) = sio.read_no_cache(
                                    ch.abs_off + done,
                                    dst,
                                    &mut self.fallback_buf4k,
                                ) && first_err.is_none()
                                {
                                    first_err = Some(e);
                                }
                            } else if first_err.is_none() {
                                first_err =
                                    Some(std::io::Error::other("missing reader on CQE fallback"));
                            }
                        }
                    }
                }
                unsafe {
                    (*self.cq_head).store(cq_h, Ordering::Release);
                }
            }
            if let Some(e) = first_err {
                return Err(ModelError::Io(e));
            }
            Ok(())
        }

        pub(super) fn wait_batch(&mut self, readers: &DirectIoReaders) -> Result<(), ModelError> {
            let want = self.in_flight.len();
            if want == 0 {
                return Ok(());
            }
            let res = self.reap_n(readers, want);
            self.in_flight.clear();
            res
        }
    }

    impl Drop for IoUringDirectRing {
        fn drop(&mut self) {
            unsafe {
                if !self.fixed_bufs.is_empty() {
                    let _ = libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_UNREGISTER_BUFFERS,
                        std::ptr::null::<libc::c_void>(),
                        0 as libc::c_uint,
                    );
                }
                if self.files_registered {
                    let _ = libc::syscall(
                        libc::SYS_io_uring_register,
                        self.ring_fd,
                        IORING_UNREGISTER_FILES,
                        std::ptr::null::<libc::c_void>(),
                        0 as libc::c_uint,
                    );
                }
                let _ = libc::munmap(self.sqes_ptr as *mut libc::c_void, self.sqes_mmap_len);
                if !self.single_mmap && self.cq_mmap_len > 0 {
                    let _ = libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_mmap_len);
                }
                let _ = libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_mmap_len);
                let _ = libc::close(self.ring_fd);
            }
        }
    }
}

struct DirectIoQueueShared {
    readers: Arc<DirectIoReaders>,
    n_workers: usize,
    mu: Mutex<DirectIoState>,
    cv_work: Condvar,
    cv_done: Condvar,
    next_idx: AtomicUsize,
}

struct DirectIoQueue {
    shared: Arc<DirectIoQueueShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl DirectIoQueue {
    fn new(
        name_prefix: &str,
        n_workers: usize,
        readers: Arc<DirectIoReaders>,
    ) -> Result<Self, ModelError> {
        let shared = Arc::new(DirectIoQueueShared {
            readers,
            n_workers,
            mu: Mutex::new(DirectIoState {
                epoch: 0,
                jobs: Vec::new(),
                jobs_ptr: 0,
                jobs_len: 0,
                done_workers: n_workers,
                in_flight: false,
                err: None,
                shutdown: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            next_idx: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let sh = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("{name_prefix}-{wi}"))
                .spawn(move || {
                    let mut buf4k = Aligned4kBuf::new(DIRECT_IO_BUF_BYTES);
                    let mut seen_epoch = 0u64;
                    loop {
                        let (cur_epoch, jobs_ptr, jobs_len) = {
                            let mut st = sh.mu.lock().unwrap();
                            while !st.shutdown && st.epoch == seen_epoch {
                                st = sh.cv_work.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            (st.epoch, st.jobs_ptr, st.jobs_len)
                        };
                        seen_epoch = cur_epoch;
                        let mut first_err: Option<String> = None;
                        let ptr = jobs_ptr as *const DirectReadJob;
                        loop {
                            let idx = sh.next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_len {
                                break;
                            }
                            if first_err.is_some() {
                                continue;
                            }
                            let job = unsafe { *ptr.add(idx) };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, job.len)
                            };
                            let res = match job.source {
                                DirectReadSource::GgufShard(sidx) => sh.readers.shards[sidx]
                                    .read_no_cache(job.abs_off, dst, &mut buf4k),
                                DirectReadSource::SidecarStripe(stripe) => {
                                    if let Some(stripes) = sh.readers.sidecar_stripes.get()
                                        && let Some(ref sio) = stripes[(stripe & 1) as usize]
                                    {
                                        sio.read_no_cache(job.abs_off, dst, &mut buf4k)
                                    } else {
                                        Err(std::io::Error::other("Missing sidecar stripe reader"))
                                    }
                                }
                            };
                            if let Err(e) = res {
                                first_err = Some(e.to_string());
                            }
                        }
                        let mut st = sh.mu.lock().unwrap();
                        if let Some(msg) = first_err
                            && st.err.is_none()
                        {
                            st.err = Some(msg);
                        }
                        st.done_workers += 1;
                        if st.done_workers >= sh.n_workers {
                            sh.cv_done.notify_one();
                        }
                    }
                })?;
            workers.push(h);
        }
        Ok(Self { shared, workers })
    }

    fn start_batch(&self, jobs: Vec<DirectReadJob>) -> Result<(), ModelError> {
        let mut st = self.shared.mu.lock().unwrap();
        while st.in_flight && st.done_workers < self.workers.len() {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        st.in_flight = false;
        st.jobs.clear();
        if jobs.is_empty() {
            return Ok(());
        }
        st.jobs = jobs;
        st.jobs_ptr = st.jobs.as_ptr() as usize;
        st.jobs_len = st.jobs.len();
        self.shared.next_idx.store(0, Ordering::Relaxed);
        st.done_workers = 0;
        st.in_flight = true;
        st.err = None;
        st.epoch += 1;
        self.shared.cv_work.notify_all();
        Ok(())
    }

    fn wait_batch(&self) -> Result<(), ModelError> {
        let mut st = self.shared.mu.lock().unwrap();
        if !st.in_flight {
            return Ok(());
        }
        while st.done_workers < self.workers.len() {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        st.in_flight = false;
        st.jobs_ptr = 0;
        st.jobs_len = 0;
        st.jobs.clear();
        if let Some(msg) = st.err.take() {
            return Err(ModelError::Io(std::io::Error::other(msg)));
        }
        Ok(())
    }
}

impl Drop for DirectIoQueue {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            while st.in_flight && st.done_workers < self.workers.len() {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            st.in_flight = false;
            st.shutdown = true;
            self.shared.cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

struct Dsv41DirectIoPool {
    readers: Arc<DirectIoReaders>,
    #[cfg(target_os = "linux")]
    uring_disabled: bool,
    #[cfg(target_os = "linux")]
    uring: Mutex<Option<linux_uring_dio::IoUringDirectRing>>,
    #[cfg(target_os = "linux")]
    pinned_arenas: Mutex<Vec<(usize, usize)>>,
    #[cfg(target_os = "linux")]
    reg_gen: std::sync::atomic::AtomicU64,
    fallback_in_flight: std::sync::atomic::AtomicBool,
    q0: DirectIoQueue,
    q1: DirectIoQueue,
}

impl Dsv41DirectIoPool {
    fn new(gguf: &GgufModelSet) -> Result<Self, ModelError> {
        let shards = Dsv41ShardIo::open_shards(gguf)?;
        let readers = Arc::new(DirectIoReaders {
            shards,
            sidecar_stripes: OnceLock::new(),
        });
        #[cfg(target_os = "linux")]
        let uring_disabled =
            std::env::var("AIRIG_DISABLE_IO_URING").ok().as_deref() == Some("1")
                || linux_uring_dio::IoUringDirectRing::try_new().is_none();
        let q0 = DirectIoQueue::new(
            "airig-dio-s0",
            DIRECT_IO_S0_WORKERS,
            Arc::clone(&readers),
        )?;
        let q1 = DirectIoQueue::new(
            "airig-dio-s1",
            DIRECT_IO_S1_WORKERS,
            Arc::clone(&readers),
        )?;
        Ok(Self {
            readers,
            #[cfg(target_os = "linux")]
            uring_disabled,
            #[cfg(target_os = "linux")]
            uring: Mutex::new(None),
            #[cfg(target_os = "linux")]
            pinned_arenas: Mutex::new(Vec::new()),
            #[cfg(target_os = "linux")]
            reg_gen: std::sync::atomic::AtomicU64::new(1),
            fallback_in_flight: std::sync::atomic::AtomicBool::new(false),
            q0,
            q1,
        })
    }

    fn io_backend_label(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        if !self.uring_disabled {
            return "io_uring+O_DIRECT";
        }
        "pread+O_DIRECT"
    }

    fn attach_sidecar(&self, s0: Dsv41ShardIo, s1: Option<Dsv41ShardIo>) {
        let _ = self.readers.sidecar_stripes.set([Some(s0), s1]);
        #[cfg(target_os = "linux")]
        self.reg_gen.fetch_add(1, Ordering::AcqRel);
    }

    fn register_pinned_arena(&self, base_addr: usize, byte_len: usize) {
        #[cfg(target_os = "linux")]
        if byte_len >= 4096 {
            let mut arenas = self.pinned_arenas.lock().unwrap();
            if !arenas.iter().any(|&(b, l)| b == base_addr && l == byte_len) {
                arenas.push((base_addr, byte_len));
                self.reg_gen.fetch_add(1, Ordering::AcqRel);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (base_addr, byte_len);
    }

    #[cfg(target_os = "linux")]
    fn try_submit_uring_slices(
        &self,
        q0_jobs: &[DirectReadJob],
        q1_jobs: &[DirectReadJob],
    ) -> Result<bool, ModelError> {
        if self.uring_disabled {
            return Ok(false);
        }
        let mut guard = self.uring.lock().unwrap();
        let need_rebind = match guard.as_ref() {
            None => true,
            Some(r) => !r.matches_current_thread() && r.is_idle(),
        };
        if need_rebind {
            *guard = linux_uring_dio::IoUringDirectRing::try_new();
        }
        let Some(ring) = guard.as_mut() else {
            return Ok(false);
        };
        if !ring.matches_current_thread() {
            return Ok(false);
        }
        let cur_gen = self.reg_gen.load(Ordering::Acquire);
        let arenas = self.pinned_arenas.lock().unwrap();
        ring.sync_registrations(cur_gen, &self.readers, &arenas);
        drop(arenas);
        ring.try_submit_batch(&self.readers, q0_jobs, q1_jobs)
    }

    #[cfg(target_os = "linux")]
    fn try_append_uring_slices(
        &self,
        q0_jobs: &[DirectReadJob],
        q1_jobs: &[DirectReadJob],
    ) -> Result<bool, ModelError> {
        if self.uring_disabled || self.fallback_in_flight.load(Ordering::Acquire) {
            return Ok(false);
        }
        let mut guard = self.uring.lock().unwrap();
        let Some(ring) = guard.as_mut() else {
            return Ok(false);
        };
        if !ring.matches_current_thread() {
            return Ok(false);
        }
        let cur_gen = self.reg_gen.load(Ordering::Acquire);
        let arenas = self.pinned_arenas.lock().unwrap();
        ring.sync_registrations(cur_gen, &self.readers, &arenas);
        drop(arenas);
        ring.try_append_batch(&self.readers, q0_jobs, q1_jobs)
    }

    #[cfg(not(target_os = "linux"))]
    fn try_append_uring_slices(
        &self,
        _q0_jobs: &[DirectReadJob],
        _q1_jobs: &[DirectReadJob],
    ) -> Result<bool, ModelError> {
        Ok(false)
    }

    fn start_batch_slices(
        &self,
        q0_jobs: &[DirectReadJob],
        q1_jobs: &[DirectReadJob],
    ) -> Result<(), ModelError> {
        #[cfg(target_os = "linux")]
        if self.try_submit_uring_slices(q0_jobs, q1_jobs)? {
            return Ok(());
        }
        self.fallback_in_flight.store(true, Ordering::Release);
        self.q0.start_batch(q0_jobs.to_vec())?;
        self.q1.start_batch(q1_jobs.to_vec())?;
        Ok(())
    }

    fn start_batch(
        &self,
        q0_jobs: Vec<DirectReadJob>,
        q1_jobs: Vec<DirectReadJob>,
    ) -> Result<(), ModelError> {
        #[cfg(target_os = "linux")]
        if self.try_submit_uring_slices(&q0_jobs, &q1_jobs)? {
            return Ok(());
        }
        self.fallback_in_flight.store(true, Ordering::Release);
        self.q0.start_batch(q0_jobs)?;
        self.q1.start_batch(q1_jobs)?;
        Ok(())
    }

    fn wait_batch(&self) -> Result<(), ModelError> {
        #[cfg(target_os = "linux")]
        let u_res = if !self.uring_disabled {
            if let Some(ring) = self.uring.lock().unwrap().as_mut() {
                ring.wait_batch(&self.readers)
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        if self.fallback_in_flight.swap(false, Ordering::AcqRel) {
            let r0 = self.q0.wait_batch();
            let r1 = self.q1.wait_batch();
            #[cfg(target_os = "linux")]
            u_res?;
            r0?;
            r1?;
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        u_res?;
        Ok(())
    }

    fn drop_expert_page_cache(
        &self,
        cpu_moe: &Dsv41CpuMoeRef,
        ex: usize,
        g_eb: usize,
        u_eb: usize,
        d_eb: usize,
    ) {
        if let Some(s) = self.readers.shards.get(cpu_moe.gate_shard as usize) {
            s.drop_page_cache_range(
                cpu_moe.gate_ptr + ex * g_eb,
                cpu_moe.gate_abs_off + ex * g_eb,
                g_eb,
            );
        }
        if let Some(s) = self.readers.shards.get(cpu_moe.up_shard as usize) {
            s.drop_page_cache_range(
                cpu_moe.up_ptr + ex * u_eb,
                cpu_moe.up_abs_off + ex * u_eb,
                u_eb,
            );
        }
        if let Some(s) = self.readers.shards.get(cpu_moe.down_shard as usize) {
            s.drop_page_cache_range(
                cpu_moe.down_ptr + ex * d_eb,
                cpu_moe.down_abs_off + ex * d_eb,
                d_eb,
            );
        }
    }
}

struct Dsv41Tensor {
    buf: DeviceBuffer<u8>,
    qt: QuantType,
    ne0: usize,
    ne1: usize,
}

impl Dsv41Tensor {
    fn upload_staged(
        tref: &TensorRef<'_>,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let nbytes = tref.desc.byte_len;
        let mut buf = DeviceBuffer::<u8>::alloc(nbytes)?;
        let stg_cap = staging.as_slice().len();
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        let mut off = 0usize;
        while off < nbytes {
            let chunk = (nbytes - off).min(stg_cap);
            file.read_exact_at(&mut staging.as_mut_slice()[..chunk], (base_off + off) as u64)?;
            buf.copy_chunk_from_host(off, &staging.as_slice()[..chunk], stream)?;
            stream.synchronize()?;
            off += chunk;
        }
        tref.advise_dontneed();
        Ok(Self {
            buf,
            qt: tref.desc.quant,
            ne0: tref.desc.ne0(),
            ne1: tref.desc.ne1(),
        })
    }

    /// Upload the leading `nbytes` of a tensor into VRAM without dropping remaining mmap pages from Linux cache.
    fn upload_slice_staged(
        tref: &TensorRef<'_>,
        ne1: usize,
        nbytes: usize,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        assert!(nbytes <= tref.desc.byte_len);
        let mut buf = DeviceBuffer::<u8>::alloc(nbytes)?;
        let stg_cap = staging.as_slice().len();
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        let mut off = 0usize;
        while off < nbytes {
            let chunk = (nbytes - off).min(stg_cap);
            file.read_exact_at(&mut staging.as_mut_slice()[..chunk], (base_off + off) as u64)?;
            buf.copy_chunk_from_host(off, &staging.as_slice()[..chunk], stream)?;
            stream.synchronize()?;
            off += chunk;
        }
        Ok(Self {
            buf,
            qt: tref.desc.quant,
            ne0: tref.desc.ne0(),
            ne1,
        })
    }

    #[inline]
    fn as_u8_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    #[inline]
    fn as_f32_ptr(&self) -> *const f32 {
        self.buf.as_ptr() as *const f32
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

fn upload_split_cols_3(
    tref: &TensorRef<'_>,
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<[Dsv41Tensor; 3], ModelError> {
    let ne0 = tref.desc.ne0();
    let ne1 = tref.desc.ne1();
    assert_eq!(ne0 % 3, 0, "dspark.fc ne0={ne0} not divisible by 3");
    let part_ne0 = ne0 / 3;
    let qt = tref.desc.quant;
    let full_rb = qt.row_bytes(ne0);
    let part_rb = qt.row_bytes(part_ne0);
    assert_eq!(full_rb, 3 * part_rb);

    let part_bytes = ne1 * part_rb;
    let mut b0 = DeviceBuffer::<u8>::alloc(part_bytes)?;
    let mut b1 = DeviceBuffer::<u8>::alloc(part_bytes)?;
    let mut b2 = DeviceBuffer::<u8>::alloc(part_bytes)?;

    let stg_cap = staging.as_slice().len();
    let max_rows = (stg_cap / (2 * full_rb)).max(1).min(ne1);
    let file = tref.shard.file();
    let base_off = tref.desc.abs_offset;
    let mut r0 = 0usize;
    while r0 < ne1 {
        let rows = (ne1 - r0).min(max_rows);
        let src_bytes = rows * full_rb;
        let dst_bytes = rows * part_rb;
        let s_mut = staging.as_mut_slice();
        file.read_exact_at(&mut s_mut[..src_bytes], (base_off + r0 * full_rb) as u64)?;
        let (src_part, dst_part) = s_mut.split_at_mut(src_bytes);
        let (d0, rem) = dst_part.split_at_mut(dst_bytes);
        let (d1, d2) = rem.split_at_mut(dst_bytes);
        for r in 0..rows {
            let row = &src_part[r * full_rb..(r + 1) * full_rb];
            d0[r * part_rb..(r + 1) * part_rb].copy_from_slice(&row[..part_rb]);
            d1[r * part_rb..(r + 1) * part_rb].copy_from_slice(&row[part_rb..2 * part_rb]);
            d2[r * part_rb..(r + 1) * part_rb].copy_from_slice(&row[2 * part_rb..]);
        }
        b0.copy_chunk_from_host(r0 * part_rb, &d0[..dst_bytes], stream)?;
        b1.copy_chunk_from_host(r0 * part_rb, &d1[..dst_bytes], stream)?;
        b2.copy_chunk_from_host(r0 * part_rb, &d2[..dst_bytes], stream)?;
        stream.synchronize()?;
        r0 += rows;
    }
    tref.advise_dontneed();
    Ok([
        Dsv41Tensor { buf: b0, qt, ne0: part_ne0, ne1 },
        Dsv41Tensor { buf: b1, qt, ne0: part_ne0, ne1 },
        Dsv41Tensor { buf: b2, qt, ne0: part_ne0, ne1 },
    ])
}

#[derive(Clone, Copy)]
struct Dsv41CpuMoeRef {
    qt_gate: QuantType,
    qt_up: QuantType,
    qt_down: QuantType,
    gate_ptr: usize,
    gate_len: usize,
    up_ptr: usize,
    up_len: usize,
    down_ptr: usize,
    down_len: usize,
    gate_shard: u16,
    up_shard: u16,
    down_shard: u16,
    gate_abs_off: usize,
    up_abs_off: usize,
    down_abs_off: usize,
    gate_reg: (usize, usize),
    up_reg: (usize, usize),
    down_reg: (usize, usize),
    ddr_warm_bits: [u64; 8],
}

impl Dsv41CpuMoeRef {
    fn from_trefs(g: &TensorRef<'_>, u: &TensorRef<'_>, d: &TensorRef<'_>) -> Self {
        let gb = g.as_bytes();
        let ub = u.as_bytes();
        let db = d.as_bytes();
        Self {
            qt_gate: g.desc.quant,
            qt_up: u.desc.quant,
            qt_down: d.desc.quant,
            gate_ptr: gb.as_ptr() as usize,
            gate_len: gb.len(),
            up_ptr: ub.as_ptr() as usize,
            up_len: ub.len(),
            down_ptr: db.as_ptr() as usize,
            down_len: db.len(),
            gate_shard: g.shard_idx as u16,
            up_shard: u.shard_idx as u16,
            down_shard: d.shard_idx as u16,
            gate_abs_off: g.desc.abs_offset,
            up_abs_off: u.desc.abs_offset,
            down_abs_off: d.desc.abs_offset,
            gate_reg: (0, 0),
            up_reg: (0, 0),
            down_reg: (0, 0),
            ddr_warm_bits: [0u64; 8],
        }
    }

    #[inline]
    fn is_expert_host_registered(&self, ex: usize, g_eb: usize, u_eb: usize, d_eb: usize) -> bool {
        let g0 = self.gate_ptr + ex * g_eb;
        let u0 = self.up_ptr + ex * u_eb;
        let d0 = self.down_ptr + ex * d_eb;
        g0 >= self.gate_reg.0
            && g0 + g_eb <= self.gate_reg.1
            && u0 >= self.up_reg.0
            && u0 + u_eb <= self.up_reg.1
            && d0 >= self.down_reg.0
            && d0 + d_eb <= self.down_reg.1
    }

    #[inline]
    fn is_ddr_warm(&self, ex: usize) -> bool {
        let w = ex >> 6;
        w < self.ddr_warm_bits.len() && ((self.ddr_warm_bits[w] >> (ex & 63)) & 1) != 0
    }

    #[inline]
    fn set_ddr_warm(&mut self, ex: usize) {
        let w = ex >> 6;
        if w < self.ddr_warm_bits.len() {
            self.ddr_warm_bits[w] |= 1u64 << (ex & 63);
        }
    }

    #[inline]
    fn gate_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.gate_ptr as *const u8, self.gate_len) }
    }

    #[inline]
    fn up_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.up_ptr as *const u8, self.up_len) }
    }

    #[inline]
    fn down_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.down_ptr as *const u8, self.down_len) }
    }
}

#[inline]
fn dsv41_crf_decay(dt: u32) -> f32 {
    static LUT: OnceLock<[f32; 1025]> = OnceLock::new();
    let tbl = LUT.get_or_init(|| {
        let mut a = [0.0f32; 1025];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = 2.0f32.powf(-(i as f32) / 128.0);
        }
        a
    });
    if (dt as usize) < tbl.len() {
        tbl[dt as usize]
    } else if dt >= 4096 {
        0.0
    } else {
        2.0f32.powf(-(dt as f32) / 128.0)
    }
}

/// High-byte bank tags in `Dsv41GpuMoeWeights::combined_e2s` (`>= 0` for all VRAM-resident slots):
/// - `bank == 0`: dynamic Bank B (`gpu_moe`, `0..n_slots`)
/// - `bank == 1`: pinned Native `MXFP4` Bank A (`gpu_moe_hot`, `DSV41_HOT_BANK_TAG | slot`)
/// - `bank == 2`: dynamic KV-to-Bank-B lent pool (`gpu_moe_lent`, `DSV41_LENT_BANK_TAG | slot`)
const DSV41_BANK_SHIFT: u32 = 24;
const DSV41_HOT_BANK_TAG: i32 = 1 << DSV41_BANK_SHIFT;
const DSV41_LENT_BANK_TAG: i32 = 2 << DSV41_BANK_SHIFT;

#[inline]
const fn dsv41_comb_is_hot(comb: i32) -> bool {
    comb >= 0 && (comb >> DSV41_BANK_SHIFT) == 1
}

#[inline]
const fn dsv41_comb_is_lent(comb: i32) -> bool {
    comb >= 0 && (comb >> DSV41_BANK_SHIFT) == 2
}

#[inline]
const fn dsv41_comb_is_bank_b(comb: i32) -> bool {
    comb >= 0 && (comb >> DSV41_BANK_SHIFT) == 0
}

/// Opt-in Deterministic Tiered Prefetch-Steered Routing (`PSR`, `arXiv:2610.34721`) configuration
/// for `DeepSeekV41Engine` decode (`is_decode == true`, `0`-ULP exact routing during prefill & default).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dsv41PsrConfig {
    enabled: bool,
    use_probe: bool,
    hw_prefetch: bool,
    lambda_host: f32,
    lambda_vram: f32,
    draft_slope: f32,
    cold_min_p_ratio: f32,
    cold_skip_w: f32,
    nvme_budget: usize,
    pci_budget: usize,
    protect_top_j: usize,
    protect_rows: usize,
}

impl Dsv41PsrConfig {
    const fn disabled() -> Self {
        Self {
            enabled: false,
            use_probe: false,
            hw_prefetch: false,
            lambda_host: 0.0,
            lambda_vram: 0.0,
            draft_slope: 0.0,
            cold_min_p_ratio: 0.0,
            cold_skip_w: 0.0,
            nvme_budget: 0,
            pci_budget: 0,
            protect_top_j: 0,
            protect_rows: 0,
        }
    }

    fn from_vars<F>(mut get_var: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let raw_mode = get_var("AIRIG_DSV41_PSR")
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let parse_f32 = |v: Option<String>, lo: f32, hi: f32| -> Option<f32> {
            v.and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .map(|x| x.clamp(lo, hi))
        };
        let parse_usize = |v: Option<String>, hi: usize| -> Option<usize> {
            v.and_then(|s| s.trim().parse::<usize>().ok())
                .map(|x| x.min(hi))
        };

        let ov_host = parse_f32(get_var("AIRIG_PSR_HOST_LAMBDA"), 0.0, 2.0);
        let ov_vram = parse_f32(get_var("AIRIG_PSR_VRAM_LAMBDA"), 0.0, 2.0);
        let ov_slope = parse_f32(get_var("AIRIG_PSR_DRAFT_SLOPE"), 0.0, 1.5);
        let ov_cold_p = parse_f32(get_var("AIRIG_PSR_COLD_MIN_P"), 0.0, 0.95);
        let ov_nvme_bgt = parse_usize(get_var("AIRIG_PSR_NVME_BUDGET"), 2);
        let ov_pci_bgt = parse_usize(get_var("AIRIG_PSR_PCI_BUDGET"), 2);
        let ov_top_j = parse_usize(get_var("AIRIG_PSR_PROTECT_TOP_J"), 8);
        let ov_rows = parse_usize(get_var("AIRIG_PSR_PROTECT_ROWS"), 16);
        let ov_probe = get_var("AIRIG_PSR_PREFETCH").map(|s| {
            let t = s.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        });
        let ov_hw_prefetch = get_var("AIRIG_PSR_HW_PREFETCH").map(|s| {
            let t = s.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        });

        let mut cfg = match raw_mode.as_deref() {
            Some("0" | "off" | "false" | "exact" | "none") => return Self::disabled(),
            Some("nvme") => Self {
                enabled: true,
                use_probe: false,
                hw_prefetch: false,
                lambda_host: 0.26,
                lambda_vram: 0.26,
                draft_slope: 0.20,
                cold_min_p_ratio: 0.34,
                cold_skip_w: 0.0,
                nvme_budget: 0,
                pci_budget: 2,
                protect_top_j: 1,
                protect_rows: 2,
            },
            Some("1" | "on" | "true" | "balanced") => Self {
                enabled: true,
                use_probe: false,
                hw_prefetch: false,
                lambda_host: 0.30,
                lambda_vram: 0.40,
                draft_slope: 0.22,
                cold_min_p_ratio: 0.38,
                cold_skip_w: 0.0,
                nvme_budget: 0,
                pci_budget: 2,
                protect_top_j: 1,
                protect_rows: 2,
            },
            Some("fast") => Self {
                enabled: true,
                use_probe: false,
                hw_prefetch: false,
                lambda_host: 0.42,
                lambda_vram: 0.56,
                draft_slope: 0.28,
                cold_min_p_ratio: 0.48,
                cold_skip_w: 0.0,
                nvme_budget: 0,
                pci_budget: 2,
                protect_top_j: 1,
                protect_rows: 1,
            },
            Some("turbo") => Self {
                enabled: true,
                use_probe: false,
                hw_prefetch: false,
                lambda_host: 0.55,
                lambda_vram: 0.72,
                draft_slope: 0.28,
                cold_min_p_ratio: 0.60,
                cold_skip_w: 0.0,
                nvme_budget: 0,
                pci_budget: 2,
                protect_top_j: 0,
                protect_rows: 0,
            },
            Some("psr" | "prefetch") => Self {
                enabled: true,
                use_probe: true,
                hw_prefetch: true,
                lambda_host: 0.30,
                lambda_vram: 0.40,
                draft_slope: 0.22,
                cold_min_p_ratio: 0.36,
                cold_skip_w: 0.0,
                nvme_budget: 1,
                pci_budget: 2,
                protect_top_j: 1,
                protect_rows: 2,
            },
            Some(num_str) => {
                if let Ok(v) = num_str.parse::<f32>()
                    && v.is_finite()
                    && v > 0.0
                {
                    let lh = v.clamp(0.0, 2.0);
                    Self {
                        enabled: true,
                        use_probe: false,
                        hw_prefetch: false,
                        lambda_host: lh,
                        lambda_vram: (lh * 1.30).clamp(lh, 2.0),
                        draft_slope: 0.20,
                        cold_min_p_ratio: 0.34,
                        cold_skip_w: 0.0,
                        nvme_budget: 0,
                        pci_budget: 2,
                        protect_top_j: 1,
                        protect_rows: 2,
                    }
                } else {
                    Self::disabled()
                }
            }
            None => {
                let any_lambda = ov_host.unwrap_or(0.0) > 0.0
                    || ov_vram.unwrap_or(0.0) > 0.0
                    || ov_cold_p.unwrap_or(0.0) > 0.0;
                if any_lambda {
                    let lh = ov_host.or(ov_vram).unwrap_or(0.0);
                    Self {
                        enabled: true,
                        use_probe: false,
                        hw_prefetch: false,
                        lambda_host: lh,
                        lambda_vram: ov_vram.unwrap_or(lh),
                        draft_slope: 0.20,
                        cold_min_p_ratio: 0.0,
                        cold_skip_w: 0.0,
                        nvme_budget: 0,
                        pci_budget: 2,
                        protect_top_j: 1,
                        protect_rows: 2,
                    }
                } else {
                    return Self::disabled();
                }
            }
        };

        if !cfg.enabled {
            return Self::disabled();
        }
        if let Some(v) = ov_host {
            cfg.lambda_host = v;
            if ov_vram.is_none() && cfg.lambda_vram < v {
                cfg.lambda_vram = v;
            }
        }
        if let Some(v) = ov_vram {
            cfg.lambda_vram = v;
        }
        if let Some(v) = ov_slope {
            cfg.draft_slope = v;
        }
        if let Some(v) = ov_cold_p {
            cfg.cold_min_p_ratio = v;
        }
        if let Some(v) = ov_nvme_bgt {
            cfg.nvme_budget = v;
        }
        if let Some(v) = ov_pci_bgt {
            cfg.pci_budget = v;
        }
        if let Some(v) = ov_top_j {
            cfg.protect_top_j = v;
        }
        if let Some(v) = ov_rows {
            cfg.protect_rows = v;
        }
        if let Some(v) = ov_probe {
            cfg.use_probe = v;
        }
        if let Some(v) = ov_hw_prefetch {
            cfg.hw_prefetch = v;
        }
        cfg.cold_skip_w = dsv41_nvme_tail_skip_w();
        if cfg.lambda_host <= 0.0 && cfg.lambda_vram <= 0.0 && cfg.cold_min_p_ratio <= 0.0 {
            Self::disabled()
        } else {
            cfg
        }
    }

    fn from_env() -> Self {
        Self::from_vars(|k| std::env::var(k).ok())
    }
}

struct Dsv41GpuMoeLentBank {
    /// Raw borrowed VRAM pointers inside `Dsv41SessionSlot` (`comp_kv_fp8` / `idx_k_fp8` upper tail).
    /// Owned by `Dsv41SessionPool` — never freed by `Dsv41GpuMoeLentBank`.
    gate_ptr: *mut u8,
    up_ptr: *mut u8,
    down_ptr: *mut u8,
    qt_gate: QuantType,
    qt_up: QuantType,
    qt_down: QuantType,
    exp_to_slot: DeviceBuffer<i32>,
    exp_to_slot_host: Vec<i32>,
    initial_exps: Vec<usize>,
    n_slots: usize,
    active: bool,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    down_exp_stride: usize,
}

// SAFETY: `Dsv41GpuMoeLentBank` raw pointers alias VRAM buffers owned by `self.state_pool` inside
// the single-owner `DeepSeekV41Engine` on the engine worker thread, guarded by `kv_lent_watermark`.
unsafe impl Send for Dsv41GpuMoeLentBank {}
unsafe impl Sync for Dsv41GpuMoeLentBank {}

struct Dsv41GpuMoeHotBank {
    gate: Dsv41Tensor,
    up: Dsv41Tensor,
    down: Dsv41Tensor,
    exp_to_slot: DeviceBuffer<i32>,
    exp_to_slot_host: Vec<i32>,
    n_slots: usize,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    down_exp_stride: usize,
}

impl Dsv41GpuMoeHotBank {
    fn vram_byte_len(&self) -> usize {
        self.gate.byte_len()
            + self.up.byte_len()
            + self.down.byte_len()
            + self.exp_to_slot.byte_len()
    }
}

struct Dsv41GpuMoeWeights {
    gate: Dsv41Tensor,
    up: Dsv41Tensor,
    down: Dsv41Tensor,
    exp_to_slot: DeviceBuffer<i32>,
    exp_to_slot_host: Vec<i32>,
    combined_e2s: DeviceBuffer<i32>,
    combined_e2s_host: Vec<i32>,
    host_res_bits_dev: DeviceBuffer<u64>,
    host_res_bits_cached: [u64; 8],
    slot_to_exp: Vec<u16>,
    slot_ref: Vec<u8>,
    slot_stamp: Vec<u32>,
    exp_crf: Vec<f32>,
    exp_last_step: Vec<u32>,
    crf_clock: u32,
    decode_steps: u64,
    cur_stamp: u32,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    down_exp_stride: usize,
    promo_done_ev: Option<HipEvent>,
    promo_pending: std::sync::atomic::AtomicBool,
}

impl Dsv41GpuMoeWeights {
    #[inline]
    fn wait_promo_on(&self, stream: &HipStream) -> Result<(), ModelError> {
        if self.promo_pending.swap(false, Ordering::AcqRel)
            && let Some(ref ev) = self.promo_done_ev
        {
            stream.wait_event(ev)?;
        }
        Ok(())
    }
    #[inline]
    fn advance_crf_clock(&mut self) -> u32 {
        let next = self.crf_clock.wrapping_add(1);
        if next == 0 {
            self.exp_last_step.fill(0);
            self.crf_clock = 1;
            1
        } else {
            self.crf_clock = next;
            next
        }
    }

    #[inline]
    fn decayed_crf(&self, ex: usize) -> f32 {
        let last = self.exp_last_step.get(ex).copied().unwrap_or(0);
        let dt = self.crf_clock.saturating_sub(last);
        self.exp_crf.get(ex).copied().unwrap_or(0.0) * dsv41_crf_decay(dt)
    }

    #[inline]
    fn touch_crf(&mut self, ex: usize, tok_hits: u8) -> f32 {
        let decayed = self.decayed_crf(ex);
        let inc = 1.0 + 0.25 * (tok_hits.saturating_sub(1) as f32);
        let updated = decayed + inc;
        if ex < self.exp_crf.len() {
            self.exp_crf[ex] = updated;
            self.exp_last_step[ex] = self.crf_clock;
        }
        updated
    }

    /// 8-class `ClassLRU` (`CRF` half-life = 128 steps, retained across evictions):
    /// selects up to `count` non-protected resident slots maximizing `age / 2^class`,
    /// returning `(slot_idx, victim_decayed_crf)` ordered coldest victim first.
    fn peek_victims_crf(&self, count: usize, protect_stamp: Option<u32>) -> Vec<(usize, f32)> {
        let n_slots = self.slot_to_exp.len();
        if n_slots == 0 || count == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(f32, f32, usize)> = Vec::with_capacity(n_slots);
        for idx in 0..n_slots {
            if self.slot_ref[idx] == 255 || protect_stamp.is_some_and(|st| self.slot_stamp[idx] == st) {
                continue;
            }
            let res_ex = self.slot_to_exp[idx] as usize;
            let rcrf = self.decayed_crf(res_ex);
            let cls = if rcrf <= 1.0 {
                0u32
            } else {
                (rcrf.log2() as u32).min(7)
            };
            let last = self.exp_last_step.get(res_ex).copied().unwrap_or(0);
            let age = self.crf_clock.saturating_sub(last).max(1) as f32;
            let evict_score = age / ((1u32 << cls) as f32);
            cands.push((evict_score, rcrf, idx));
        }
        cands.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        cands
            .into_iter()
            .take(count)
            .map(|(_, rcrf, idx)| (idx, rcrf))
            .collect()
    }

    fn alloc_victims(&mut self, count: usize, protect_stamp: Option<u32>) -> Vec<usize> {
        self.peek_victims_crf(count, protect_stamp)
            .into_iter()
            .map(|(idx, _)| idx)
            .collect()
    }

    fn vram_byte_len(&self) -> usize {
        self.gate.byte_len()
            + self.up.byte_len()
            + self.down.byte_len()
            + self.exp_to_slot.byte_len()
            + self.combined_e2s.byte_len()
            + self.host_res_bits_dev.byte_len()
    }
}

#[derive(Clone, Copy)]
struct SidecarEntry {
    stripe: u8,
    off_4k: u32,
    len_4k: u32,
}

impl SidecarEntry {
    const NONE: Self = Self {
        stripe: 0xFF,
        off_4k: 0,
        len_4k: 0,
    };

    #[inline]
    fn is_present(self) -> bool {
        self.stripe <= 1 && self.len_4k > 0
    }

    #[inline]
    fn abs_off_bytes(self) -> usize {
        (self.off_4k as usize) * 4096
    }
}

struct Dsv41ColdSidecar {
    n_expert: usize,
    entries: Vec<SidecarEntry>,
    dual_stripe: bool,
}

impl Dsv41ColdSidecar {
    #[inline]
    fn get(&self, il: usize, ex: usize) -> SidecarEntry {
        self.entries
            .get(il * self.n_expert + ex)
            .copied()
            .unwrap_or(SidecarEntry::NONE)
    }
}

struct Dsv41LayerLookahead {
    cpu_moe: Dsv41CpuMoeRef,
    exps: Vec<usize>,
}

struct Dsv41ColdLookahead {
    layer: usize,
    hslot: usize,
    exps: Vec<usize>,
    layout: Dsv41ColdMoeChunkLayout,
    warm_items: Vec<(usize, usize)>,
}

enum Dsv41TailBacking {
    /// Driver-owned ROCm GTT pinned memory (`hipHostMalloc`): zero-copy SDMA on `h2d_stream`,
    /// 4 KiB-aligned for `io_uring` `O_DIRECT`, and **zero** KFD `userptr` MMU-notifier overhead.
    PinnedGtt {
        _buf: PinnedHostBuffer<u8>,
        aligned_addr: usize,
        len: usize,
    },
    AnonThp(Aligned4kBuf),
}

impl Dsv41TailBacking {
    fn alloc_prefaulted(total_bytes: usize, pool: &PinnedPool) -> (Self, bool) {
        let len = total_bytes.max(4096).next_multiple_of(4096);
        if let Ok(mut pbuf) = PinnedHostBuffer::<u8>::alloc(len + 4096) {
            let raw = pbuf.as_mut_ptr() as usize;
            let aligned = (raw + 4095) & !4095usize;
            let n_workers = (pool.num_workers() + 1).max(1);
            let total_pages = len / 4096;
            let pages_per_worker = total_pages.div_ceil(n_workers);
            pool.dispatch(n_workers, |wi| {
                let p_start = wi * pages_per_worker;
                let p_end = (p_start + pages_per_worker).min(total_pages);
                for p in p_start..p_end {
                    unsafe {
                        std::ptr::write_volatile((aligned + p * 4096) as *mut u8, 0);
                    }
                }
            });
            (
                Self::PinnedGtt {
                    _buf: pbuf,
                    aligned_addr: aligned,
                    len,
                },
                true,
            )
        } else {
            (
                Self::AnonThp(Aligned4kBuf::new_prefaulted_thp(len, pool)),
                false,
            )
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::PinnedGtt { len, .. } => *len,
            Self::AnonThp(b) => b.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::PinnedGtt {
                aligned_addr, len, ..
            } => unsafe { std::slice::from_raw_parts(*aligned_addr as *const u8, *len) },
            Self::AnonThp(b) => b.as_slice(),
        }
    }
}

struct Dsv41DecodeTailCache {
    is_gtt_pinned: bool,
    buf: Dsv41TailBacking,
    n_layer: usize,
    n_expert: usize,
    slots_per_layer: usize,
    layer_byte_off: Vec<usize>,
    layer_stride: Vec<usize>,
    key_to_slot: Vec<i32>,
    slot_exp: Vec<i32>,
    slot_ref: Vec<u8>,
    slot_stamp: Vec<u32>,
    cur_stamp: Vec<u32>,
    clock_hand: Vec<usize>,
    exp_to_cold: Vec<i32>,
    res_bits: Vec<[u64; 8]>,
}

impl Dsv41DecodeTailCache {
    fn alloc(
        n_layer: usize,
        n_expert: usize,
        layer_exp_bytes: &[(usize, usize, usize, usize)],
        slots_per_layer: usize,
        pool: &PinnedPool,
    ) -> Self {
        let mut layer_byte_off = Vec::with_capacity(n_layer);
        let mut layer_stride = Vec::with_capacity(n_layer);
        let mut total_bytes = 0usize;
        for il in 0..n_layer {
            let stride = layer_exp_bytes
                .get(il)
                .map_or(4096, |x| x.3)
                .max(4096)
                .next_multiple_of(4096);
            layer_byte_off.push(total_bytes);
            layer_stride.push(stride);
            total_bytes += slots_per_layer * stride;
        }
        let total_slots = n_layer * slots_per_layer;
        let (buf, is_gtt_pinned) = Dsv41TailBacking::alloc_prefaulted(total_bytes, pool);
        Self {
            is_gtt_pinned,
            buf,
            n_layer,
            n_expert,
            slots_per_layer,
            layer_byte_off,
            layer_stride,
            key_to_slot: vec![-1i32; n_layer * n_expert],
            slot_exp: vec![-1i32; total_slots],
            slot_ref: vec![0u8; total_slots],
            slot_stamp: vec![0u32; total_slots],
            cur_stamp: vec![0u32; n_layer],
            clock_hand: vec![0usize; n_layer],
            exp_to_cold: vec![-1i32; n_expert],
            res_bits: vec![[0u64; 8]; n_layer],
        }
    }

    #[inline]
    fn is_host_registered(&self) -> bool {
        self.is_gtt_pinned
    }

    #[inline]
    fn total_slots(&self) -> usize {
        self.n_layer * self.slots_per_layer
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn next_stamp(&mut self, il: usize) -> u32 {
        let next = self.cur_stamp[il].wrapping_add(1);
        if next == 0 {
            let base = il * self.slots_per_layer;
            self.slot_stamp[base..base + self.slots_per_layer].fill(0);
            self.cur_stamp[il] = 1;
            1
        } else {
            self.cur_stamp[il] = next;
            next
        }
    }

    #[inline]
    fn lookup_and_touch(
        &mut self,
        il: usize,
        ex: usize,
        stamp: u32,
        high_val: bool,
    ) -> Option<usize> {
        let key = il * self.n_expert + ex;
        let local_slot = *self.key_to_slot.get(key)?;
        if local_slot >= 0 {
            let s = local_slot as usize;
            let g = il * self.slots_per_layer + s;
            self.slot_stamp[g] = stamp;
            let inc = if high_val { 2 } else { 1 };
            self.slot_ref[g] = (self.slot_ref[g] + inc).min(4);
            Some(s)
        } else {
            None
        }
    }

    #[inline]
    fn mark_stamp(&mut self, il: usize, local_slot: usize, stamp: u32) {
        let g = il * self.slots_per_layer + local_slot;
        self.slot_stamp[g] = stamp;
    }

    #[inline]
    fn peek_slot(&self, il: usize, ex: usize) -> Option<usize> {
        let key = il * self.n_expert + ex;
        let local_slot = *self.key_to_slot.get(key)?;
        (local_slot >= 0).then_some(local_slot as usize)
    }

    #[inline]
    fn evict_local_slot(&mut self, il: usize, local_slot: usize) -> usize {
        let g = il * self.slots_per_layer + local_slot;
        let old_ex = self.slot_exp[g];
        if old_ex >= 0 && (old_ex as usize) < self.n_expert {
            let oex = old_ex as usize;
            self.key_to_slot[il * self.n_expert + oex] = -1;
            if (oex >> 6) < 8 {
                self.res_bits[il][oex >> 6] &= !(1u64 << (oex & 63));
            }
        }
        self.slot_exp[g] = -1;
        local_slot
    }

    fn alloc_victim(&mut self, il: usize, protect_stamp: u32) -> usize {
        let spl = self.slots_per_layer;
        if spl == 0 {
            return 0;
        }
        let base = il * spl;

        // 1. Empty slot first
        for k in 0..spl {
            let s = (self.clock_hand[il] + k) % spl;
            if self.slot_exp[base + s] < 0 {
                self.clock_hand[il] = (s + 1) % spl;
                return s;
            }
        }

        // 2. Bounded-window bimodal clock scan
        let win = (spl / 4).clamp(4, 8);
        let mut best: Option<(u8, usize)> = None;
        for _ in 0..win {
            let s = self.clock_hand[il];
            self.clock_hand[il] = (s + 1) % spl;
            let g = base + s;
            if self.slot_stamp[g] == protect_stamp {
                continue;
            }
            let rf = self.slot_ref[g];
            if rf == 0 {
                return self.evict_local_slot(il, s);
            }
            self.slot_ref[g] = rf - 1;
            if best.is_none_or(|(b_rf, _)| rf < b_rf) {
                best = Some((rf, s));
            }
        }
        if let Some((_, s)) = best {
            return self.evict_local_slot(il, s);
        }

        // 3. Fallback if all `win` slots had `protect_stamp`
        let mut fb: Option<(u8, usize)> = None;
        for k in 0..spl {
            let s = (self.clock_hand[il] + k) % spl;
            let g = base + s;
            if self.slot_stamp[g] != protect_stamp {
                let rf = self.slot_ref[g];
                if fb.is_none_or(|(b_rf, _)| rf < b_rf) {
                    fb = Some((rf, s));
                    if rf == 0 {
                        break;
                    }
                }
            }
        }
        let victim = fb.map_or(0, |(_, s)| s);
        self.clock_hand[il] = (victim + 1) % spl;
        self.evict_local_slot(il, victim)
    }

    #[inline]
    fn commit_slot(&mut self, il: usize, local_slot: usize, ex: usize, stamp: u32, high_val: bool) {
        let g = il * self.slots_per_layer + local_slot;
        self.key_to_slot[il * self.n_expert + ex] = local_slot as i32;
        if (ex >> 6) < 8 {
            self.res_bits[il][ex >> 6] |= 1u64 << (ex & 63);
        }
        self.slot_exp[g] = ex as i32;
        self.slot_ref[g] = if high_val { 1 } else { 0 };
        self.slot_stamp[g] = stamp;
    }

    #[inline]
    fn slot_addr(&self, il: usize, local_slot: usize) -> usize {
        self.buf.as_slice().as_ptr() as usize
            + self.layer_byte_off[il]
            + local_slot * self.layer_stride[il]
    }

    #[inline]
    fn layer_slice(&self, il: usize) -> &[u8] {
        let off = self.layer_byte_off[il];
        let len = self.slots_per_layer * self.layer_stride[il];
        &self.buf.as_slice()[off..off + len]
    }
}

struct Dsv41ColdMoeGpu {
    bufs: Vec<DeviceBuffer<u8>>,
    _staging: PinnedHostBuffer<u8>,
    staging_aligned_base: usize,
    h2d_stream: HipStream,
    h2d_gu_ev: Vec<HipEvent>,
    h2d_ev: Vec<HipEvent>,
    comp_ev: Vec<HipEvent>,
    promo_war_ev: Vec<HipEvent>,
    slot_used: [bool; COLD_MOE_SLOTS],
    hslot_h2d_ev: Vec<HipEvent>,
    hslot_used: [bool; COLD_HOST_SLOTS],
    rb_e2s_host: PinnedHostBuffer<i32>,
    rb_gm_e2s_host: PinnedHostBuffer<i32>,
    rb_comb_e2s_host: PinnedHostBuffer<i32>,
    rb_hdr_ev: [HipEvent; REGIME_B_HDR_RING],
    rb_gm_ev: [HipEvent; REGIME_B_HDR_RING],
    rb_hdr_used: [bool; REGIME_B_HDR_RING],
    rb_gm_used: [bool; REGIME_B_HDR_RING],
    rb_ring_cursor: usize,
    packer_pool: PinnedPool,
    direct_io: Dsv41DirectIoPool,
    sidecar: Option<Dsv41ColdSidecar>,
    tail_cache: Option<Dsv41DecodeTailCache>,
    cold_lookahead: Vec<Option<Dsv41LayerLookahead>>,
    lookahead: Option<Dsv41ColdLookahead>,
    probe_prefetched: u64,
    probe_hit_inflight: u64,
    probe_delta_missed: u64,
    probe_pci_prestreamed: u64,
    probe_pci_used: u64,
    slot_cap_bytes: usize,
    hdr_bytes: usize,
}

impl Dsv41ColdMoeGpu {
    fn alloc(n_experts: usize, gguf: &GgufModelSet) -> Result<Self, ModelError> {
        let hdr_bytes = (n_experts * std::mem::size_of::<i32>()).next_multiple_of(4096);
        let slot_cap_bytes = COLD_MOE_SLOT_BYTES;
        let mut bufs = Vec::with_capacity(COLD_MOE_SLOTS);
        let mut h2d_gu_ev = Vec::with_capacity(COLD_MOE_SLOTS);
        let mut h2d_ev = Vec::with_capacity(COLD_MOE_SLOTS);
        let mut comp_ev = Vec::with_capacity(COLD_MOE_SLOTS);
        let mut promo_war_ev = Vec::with_capacity(COLD_MOE_SLOTS);
        for _ in 0..COLD_MOE_SLOTS {
            bufs.push(DeviceBuffer::<u8>::alloc(slot_cap_bytes)?);
            h2d_gu_ev.push(HipEvent::new_disable_timing()?);
            h2d_ev.push(HipEvent::new_disable_timing()?);
            comp_ev.push(HipEvent::new_disable_timing()?);
            promo_war_ev.push(HipEvent::new_disable_timing()?);
        }
        let mut hslot_h2d_ev = Vec::with_capacity(COLD_HOST_SLOTS);
        for _ in 0..COLD_HOST_SLOTS {
            hslot_h2d_ev.push(HipEvent::new_disable_timing()?);
        }
        let rb_e2s_host = PinnedHostBuffer::<i32>::alloc(REGIME_B_HDR_RING * n_experts.max(512))?;
        let rb_gm_e2s_host = PinnedHostBuffer::<i32>::alloc(REGIME_B_HDR_RING * n_experts.max(512))?;
        let rb_comb_e2s_host = PinnedHostBuffer::<i32>::alloc(REGIME_B_HDR_RING * n_experts.max(512))?;
        let rb_hdr_ev = [
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
        ];
        let rb_gm_ev = [
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
            HipEvent::new_disable_timing()?,
        ];
        let staging = PinnedHostBuffer::<u8>::alloc(COLD_HOST_SLOTS * slot_cap_bytes + 4096)?;
        let staging_aligned_base = (staging.as_slice().as_ptr() as usize + 4095) & !4095usize;
        let h2d_stream = HipStream::new_non_blocking()?;
        let packer_pool = PinnedPool::new(&[14, 15]);
        let direct_io = Dsv41DirectIoPool::new(gguf)?;
        direct_io.register_pinned_arena(
            staging.as_slice().as_ptr() as usize,
            staging.as_slice().len(),
        );
        Ok(Self {
            bufs,
            _staging: staging,
            staging_aligned_base,
            h2d_stream,
            h2d_gu_ev,
            h2d_ev,
            comp_ev,
            promo_war_ev,
            slot_used: [false; COLD_MOE_SLOTS],
            hslot_h2d_ev,
            hslot_used: [false; COLD_HOST_SLOTS],
            rb_e2s_host,
            rb_gm_e2s_host,
            rb_comb_e2s_host,
            rb_hdr_ev,
            rb_gm_ev,
            rb_hdr_used: [false; REGIME_B_HDR_RING],
            rb_gm_used: [false; REGIME_B_HDR_RING],
            rb_ring_cursor: 0,
            packer_pool,
            direct_io,
            sidecar: None,
            tail_cache: None,
            cold_lookahead: Vec::new(),
            lookahead: None,
            probe_prefetched: 0,
            probe_hit_inflight: 0,
            probe_delta_missed: 0,
            probe_pci_prestreamed: 0,
            probe_pci_used: 0,
            slot_cap_bytes,
            hdr_bytes,
        })
    }

    #[inline]
    fn hslot_base_addr(&self, hslot: usize) -> usize {
        self.staging_aligned_base + hslot * self.slot_cap_bytes
    }

    fn vram_byte_len(&self) -> usize {
        self.bufs.iter().map(|b| b.byte_len()).sum()
    }

    fn drain_lookahead(&mut self) -> Result<(), ModelError> {
        if let Some(_la) = self.lookahead.take() {
            self.direct_io.wait_batch()?;
        }
        Ok(())
    }

    fn sync_h2d(&mut self) -> Result<(), ModelError> {
        for slot in 0..COLD_MOE_SLOTS {
            if self.slot_used[slot] {
                self.h2d_ev[slot].synchronize()?;
            }
        }
        for hslot in 0..COLD_HOST_SLOTS {
            if self.hslot_used[hslot] {
                self.hslot_h2d_ev[hslot].synchronize()?;
            }
        }
        for r in 0..REGIME_B_HDR_RING {
            if self.rb_hdr_used[r] {
                self.rb_hdr_ev[r].synchronize()?;
                self.rb_hdr_used[r] = false;
            }
            if self.rb_gm_used[r] {
                self.rb_gm_ev[r].synchronize()?;
                self.rb_gm_used[r] = false;
            }
        }
        Ok(())
    }
}

impl Drop for Dsv41ColdMoeGpu {
    fn drop(&mut self) {
        if std::env::var("AIRIG_DEBUG_ROUTER_PREFETCH").ok().as_deref() == Some("1")
            && (self.probe_prefetched > 0
                || self.probe_delta_missed > 0
                || self.probe_pci_prestreamed > 0)
        {
            let tot_needed = self.probe_hit_inflight + self.probe_delta_missed;
            let recall = if tot_needed > 0 {
                100.0 * (self.probe_hit_inflight as f64) / (tot_needed as f64)
            } else {
                100.0
            };
            let precision = if self.probe_prefetched > 0 {
                100.0 * (self.probe_hit_inflight as f64) / (self.probe_prefetched as f64)
            } else {
                100.0
            };
            let pci_prec = if self.probe_pci_prestreamed > 0 {
                100.0 * (self.probe_pci_used as f64) / (self.probe_pci_prestreamed as f64)
            } else {
                100.0
            };
            eprintln!(
                "DeepSeekV41 P2 Pre-Attn Router Prefetch: nvme_pref={} nvme_used={} nvme_delta={} (nvme_recall={:.1}%, nvme_prec={:.1}%), pcie_pre={} pcie_used={} (pcie_prec={:.1}%)",
                self.probe_prefetched,
                self.probe_hit_inflight,
                self.probe_delta_missed,
                recall,
                precision,
                self.probe_pci_prestreamed,
                self.probe_pci_used,
                pci_prec,
            );
        }
    }
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn path_dev_and_avail_bytes(path: &Path) -> Option<(u64, u64)> {
    let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let mut svfs: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::stat(c_path.as_ptr(), &mut st) } != 0 {
        return None;
    }
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut svfs) } != 0 {
        return None;
    }
    let avail = (svfs.f_bavail as u64).saturating_mul(svfs.f_frsize as u64);
    Some((st.st_dev as u64, avail))
}

fn compute_cold_sidecar_fingerprint(
    gguf: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    layer_exp_bytes: &[(usize, usize, usize, usize)],
    rank_table: &[ExpertRankEntry],
    hot_skip_ranks: usize,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    fnv1a_update(&mut h, b"AIRIG_DSV41_COLD_SIDECAR_V1");
    fnv1a_update(&mut h, &(hp.n_layer as u64).to_le_bytes());
    fnv1a_update(&mut h, &(hp.n_expert as u64).to_le_bytes());
    fnv1a_update(&mut h, &(hp.n_ff_exp as u64).to_le_bytes());
    fnv1a_update(&mut h, &(N_EMBD as u64).to_le_bytes());
    fnv1a_update(&mut h, &(hot_skip_ranks as u64).to_le_bytes());
    for sh in &gguf.shards {
        let canon = std::fs::canonicalize(sh.path()).unwrap_or_else(|_| sh.path().to_path_buf());
        fnv1a_update(&mut h, canon.as_os_str().as_encoded_bytes());
        if let Ok(md) = sh.file().metadata() {
            fnv1a_update(&mut h, &md.len().to_le_bytes());
            if let Ok(mtime) = md.modified()
                && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
            {
                fnv1a_update(&mut h, &dur.as_secs().to_le_bytes());
                fnv1a_update(&mut h, &dur.subsec_nanos().to_le_bytes());
            }
        }
    }
    for &(g_eb, u_eb, d_eb, tot) in layer_exp_bytes {
        fnv1a_update(&mut h, &(g_eb as u64).to_le_bytes());
        fnv1a_update(&mut h, &(u_eb as u64).to_le_bytes());
        fnv1a_update(&mut h, &(d_eb as u64).to_le_bytes());
        fnv1a_update(&mut h, &(tot.max(1).next_multiple_of(4096) as u64).to_le_bytes());
    }
    for &ExpertRankEntry { layer, expert } in rank_table {
        fnv1a_update(&mut h, &layer.to_le_bytes());
        fnv1a_update(&mut h, &expert.to_le_bytes());
    }
    h
}

fn try_load_cold_sidecar(
    idx_path: &Path,
    s0_path: &Path,
    s1_path: &Path,
    expected_fp: u64,
    n_layer: usize,
    n_expert: usize,
) -> Option<(Dsv41ColdSidecar, Dsv41ShardIo, Option<Dsv41ShardIo>)> {
    let data = std::fs::read(idx_path).ok()?;
    let n_total = n_layer * n_expert;
    if data.len() != 32 + n_total * 12 {
        return None;
    }
    if &data[0..8] != SIDECAR_MAGIC {
        return None;
    }
    let fp = u64::from_le_bytes(data[8..16].try_into().ok()?);
    let nl = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let ne = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
    if fp != expected_fp || nl != n_layer || ne != n_expert {
        return None;
    }
    let s0_bytes = u64::from_le_bytes(data[24..32].try_into().ok()?);
    let s0_meta = std::fs::metadata(s0_path).ok()?;
    if s0_meta.len() != s0_bytes {
        return None;
    }

    let mut entries = Vec::with_capacity(n_total);
    let mut s1_max_end = 0u64;
    let mut dual_stripe = false;
    for i in 0..n_total {
        let base = 32 + i * 12;
        let stripe = data[base];
        let off_4k = u32::from_le_bytes(data[base + 4..base + 8].try_into().ok()?);
        let len_4k = u32::from_le_bytes(data[base + 8..base + 12].try_into().ok()?);
        if stripe == 1 && len_4k > 0 {
            dual_stripe = true;
            let end_b = ((off_4k as u64) + (len_4k as u64)) * 4096;
            s1_max_end = s1_max_end.max(end_b);
        }
        entries.push(SidecarEntry {
            stripe,
            off_4k,
            len_4k,
        });
    }

    let s1_io = if dual_stripe {
        let s1_meta = std::fs::metadata(s1_path).ok()?;
        if s1_meta.len() != s1_max_end {
            return None;
        }
        Some(Dsv41ShardIo::open_path(s1_path).ok()?)
    } else {
        None
    };
    let s0_io = Dsv41ShardIo::open_path(s0_path).ok()?;
    Some((
        Dsv41ColdSidecar {
            n_expert,
            entries,
            dual_stripe,
        },
        s0_io,
        s1_io,
    ))
}

#[allow(clippy::too_many_arguments)]
fn write_cold_sidecar_stripe_exps(
    il: usize,
    stripe_id: u8,
    exps: &[usize],
    cpu_moe: &Dsv41CpuMoeRef,
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    raw_tot: usize,
    exp_bytes_4k: usize,
    direct_io: &Dsv41DirectIoPool,
    staging: &mut PinnedHostBuffer<u8>,
    out_file: &mut std::fs::File,
    cur_off: &mut u64,
    last_sync_off: &mut u64,
    n_expert: usize,
    entries: &mut [SidecarEntry],
) -> Result<(), ModelError> {
    if exps.is_empty() {
        return Ok(());
    }
    let pad_bytes = exp_bytes_4k - raw_tot;
    let stg_raw_ptr = staging.as_mut_slice().as_mut_ptr() as usize;
    let stg_aligned = (stg_raw_ptr + 4095) & !4095usize;
    let usable_bytes = staging.as_slice().len().saturating_sub(stg_aligned - stg_raw_ptr);
    let batch_cap = (usable_bytes / exp_bytes_4k).clamp(1, 16);

    for chunk in exps.chunks(batch_cap) {
        let mut jobs = Vec::with_capacity(chunk.len() * 3);
        for (i, &ex) in chunk.iter().enumerate() {
            let dst_addr = stg_aligned + i * exp_bytes_4k;
            jobs.push(DirectReadJob {
                source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
                abs_off: cpu_moe.gate_abs_off + ex * g_eb,
                dst_addr,
                len: g_eb,
            });
            jobs.push(DirectReadJob {
                source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
                abs_off: cpu_moe.up_abs_off + ex * u_eb,
                dst_addr: dst_addr + g_eb,
                len: u_eb,
            });
            jobs.push(DirectReadJob {
                source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
                abs_off: cpu_moe.down_abs_off + ex * d_eb,
                dst_addr: dst_addr + g_eb + u_eb,
                len: d_eb,
            });
        }
        direct_io.start_batch(jobs, Vec::new())?;
        direct_io.wait_batch()?;

        if pad_bytes > 0 {
            for i in 0..chunk.len() {
                let tail_ptr = (stg_aligned + i * exp_bytes_4k + raw_tot) as *mut u8;
                unsafe { std::ptr::write_bytes(tail_ptr, 0, pad_bytes) };
            }
        }
        for &ex in chunk {
            entries[il * n_expert + ex] = SidecarEntry {
                stripe: stripe_id,
                off_4k: (*cur_off / 4096) as u32,
                len_4k: (exp_bytes_4k / 4096) as u32,
            };
            *cur_off += exp_bytes_4k as u64;
        }
        let total_w = chunk.len() * exp_bytes_4k;
        let write_slice = unsafe { std::slice::from_raw_parts(stg_aligned as *const u8, total_w) };
        out_file.write_all(write_slice)?;
        if *cur_off - *last_sync_off >= (32u64 << 20) {
            out_file.sync_data()?;
            let adv_len = (*cur_off - *last_sync_off) & !4095u64;
            if adv_len > 0 {
                unsafe {
                    let _ = libc::posix_fadvise(
                        out_file.as_raw_fd(),
                        *last_sync_off as libc::off_t,
                        adv_len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
                *last_sync_off += adv_len;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_or_load_cold_sidecar(
    gguf: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    layers: &[Dsv41TrunkLayer],
    layer_exp_bytes: &[(usize, usize, usize, usize)],
    rank_table: &[ExpertRankEntry],
    hot_skip_ranks: usize,
    direct_io: &Dsv41DirectIoPool,
    staging: &mut PinnedHostBuffer<u8>,
) -> Result<Option<(Dsv41ColdSidecar, Dsv41ShardIo, Option<Dsv41ShardIo>)>, ModelError> {
    if std::env::var("AIRIG_DISABLE_COLD_SIDECAR").ok().as_deref() == Some("1") {
        return Ok(None);
    }
    let dir0 = if let Ok(custom) = std::env::var("AIRIG_CACHE_DIR")
        && !custom.trim().is_empty()
    {
        PathBuf::from(custom.trim())
    } else if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        PathBuf::from(home).join(".cache").join("ai-rig")
    } else {
        return Ok(None);
    };
    if std::fs::create_dir_all(&dir0).is_err() {
        return Ok(None);
    }
    let uid = unsafe { libc::geteuid() };
    let dir1 = PathBuf::from(format!("/var/tmp/ai-rig-{uid}"));
    let _ = std::fs::create_dir_all(&dir1);

    for cand_skip in [hot_skip_ranks, SIDECAR_HOT_SKIP_RANKS] {
        let cand_fp =
            compute_cold_sidecar_fingerprint(gguf, hp, layer_exp_bytes, rank_table, cand_skip);
        let c_idx = dir0.join(format!("dsv41_cold_v1_{cand_fp:016x}.idx"));
        let c_s0 = dir0.join(format!("dsv41_cold_v1_{cand_fp:016x}_s0.bin"));
        let c_s1 = dir1.join(format!("dsv41_cold_v1_{cand_fp:016x}_s1.bin"));
        if let Some((sc, s0_io, s1_io)) =
            try_load_cold_sidecar(&c_idx, &c_s0, &c_s1, cand_fp, hp.n_layer, hp.n_expert)
        {
            let s0_gb = (std::fs::metadata(&c_s0).map(|m| m.len()).unwrap_or(0) as f64)
                / (1024.0 * 1024.0 * 1024.0);
            let s1_gb = if sc.dual_stripe {
                (std::fs::metadata(&c_s1).map(|m| m.len()).unwrap_or(0) as f64)
                    / (1024.0 * 1024.0 * 1024.0)
            } else {
                0.0
            };
            eprintln!(
                "DeepSeekV41 Cold Sidecar: loaded cache idx={} (dual_5_1={}, s0={:.2} GiB, s1={:.2} GiB, skip_ranks={})",
                c_idx.display(),
                sc.dual_stripe,
                s0_gb,
                s1_gb,
                cand_skip
            );
            return Ok(Some((sc, s0_io, s1_io)));
        }
        if cand_skip == SIDECAR_HOT_SKIP_RANKS {
            break;
        }
    }

    let fp = compute_cold_sidecar_fingerprint(gguf, hp, layer_exp_bytes, rank_table, hot_skip_ranks);
    let idx_path = dir0.join(format!("dsv41_cold_v1_{fp:016x}.idx"));
    let s0_path = dir0.join(format!("dsv41_cold_v1_{fp:016x}_s0.bin"));
    let s1_path = dir1.join(format!("dsv41_cold_v1_{fp:016x}_s1.bin"));

    let mut is_hot = vec![vec![false; hp.n_expert]; hp.n_layer];
    for &ExpertRankEntry { layer, expert } in rank_table.iter().take(hot_skip_ranks) {
        let il = layer as usize;
        let ex = expert as usize;
        if il < hp.n_layer && ex < hp.n_expert {
            is_hot[il][ex] = true;
        }
    }

    let mut need_s0_dual = 0u64;
    let mut need_s1_dual = 0u64;
    let mut need_total = 0u64;
    for il in 0..hp.n_layer {
        let exp_bytes_4k = (layer_exp_bytes[il].3).max(1).next_multiple_of(4096) as u64;
        let mut ord = 0usize;
        for ex in 0..hp.n_expert {
            if !is_hot[il][ex] {
                need_total += exp_bytes_4k;
                if ord % 6 == 5 {
                    need_s1_dual += exp_bytes_4k;
                } else {
                    need_s0_dual += exp_bytes_4k;
                }
                ord += 1;
            }
        }
    }
    if need_total == 0 {
        return Ok(None);
    }

    let Some((dev0, avail0)) = path_dev_and_avail_bytes(&dir0) else {
        return Ok(None);
    };
    let dual_stripe = if let Some((dev1, avail1)) = path_dev_and_avail_bytes(&dir1)
        && dev1 != dev0
        && avail1 >= need_s1_dual + (8u64 << 30)
        && avail0 >= need_s0_dual + (16u64 << 30)
    {
        true
    } else if avail0 >= need_total + (16u64 << 30) {
        false
    } else {
        eprintln!(
            "DeepSeekV41 Cold Sidecar: skipping build (insufficient free disk: avail0={:.1} GiB, need={:.1} GiB)",
            (avail0 as f64) / (1024.0 * 1024.0 * 1024.0),
            (need_total as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        return Ok(None);
    };

    eprintln!(
        "DeepSeekV41 Cold Sidecar: building {} cache ({:.2} GiB total: s0={:.2} GiB at {}, s1={:.2} GiB at {})...",
        if dual_stripe { "dual-NVMe 5:1" } else { "single-NVMe" },
        (need_total as f64) / (1024.0 * 1024.0 * 1024.0),
        ((if dual_stripe { need_s0_dual } else { need_total }) as f64) / (1024.0 * 1024.0 * 1024.0),
        s0_path.display(),
        ((if dual_stripe { need_s1_dual } else { 0 }) as f64) / (1024.0 * 1024.0 * 1024.0),
        s1_path.display(),
    );
    let t0 = Instant::now();

    let s0_tmp = dir0.join(format!("dsv41_cold_v1_{fp:016x}_s0.bin.tmp"));
    let s1_tmp = dir1.join(format!("dsv41_cold_v1_{fp:016x}_s1.bin.tmp"));
    let idx_tmp = dir0.join(format!("dsv41_cold_v1_{fp:016x}.idx.tmp"));
    let mut entries = vec![SidecarEntry::NONE; hp.n_layer * hp.n_expert];

    let build_res: Result<u64, ModelError> = (|| {
        let mut s0_file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&s0_tmp)?;
        let mut s1_file = if dual_stripe {
            Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&s1_tmp)?,
            )
        } else {
            None
        };

        let mut s0_off = 0u64;
        let mut s1_off = 0u64;
        let mut s0_sync = 0u64;
        let mut s1_sync = 0u64;

        for il in 0..hp.n_layer {
            let (g_eb, u_eb, d_eb, raw_tot) = layer_exp_bytes[il];
            let exp_bytes_4k = raw_tot.max(1).next_multiple_of(4096);
            let cpu_moe = layers[il].cpu_moe;
            let mut s0_exps = Vec::new();
            let mut s1_exps = Vec::new();
            let mut ord = 0usize;
            for ex in 0..hp.n_expert {
                if !is_hot[il][ex] {
                    if dual_stripe && (ord % 6 == 5) {
                        s1_exps.push(ex);
                    } else {
                        s0_exps.push(ex);
                    }
                    ord += 1;
                }
            }
            write_cold_sidecar_stripe_exps(
                il,
                0,
                &s0_exps,
                &cpu_moe,
                g_eb,
                u_eb,
                d_eb,
                raw_tot,
                exp_bytes_4k,
                direct_io,
                staging,
                &mut s0_file,
                &mut s0_off,
                &mut s0_sync,
                hp.n_expert,
                &mut entries,
            )?;
            if let Some(ref mut f1) = s1_file {
                write_cold_sidecar_stripe_exps(
                    il,
                    1,
                    &s1_exps,
                    &cpu_moe,
                    g_eb,
                    u_eb,
                    d_eb,
                    raw_tot,
                    exp_bytes_4k,
                    direct_io,
                    staging,
                    f1,
                    &mut s1_off,
                    &mut s1_sync,
                    hp.n_expert,
                    &mut entries,
                )?;
            }
        }

        s0_file.sync_all()?;
        if s0_off > 0 {
            unsafe {
                let _ = libc::posix_fadvise(
                    s0_file.as_raw_fd(),
                    0,
                    s0_off as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        drop(s0_file);

        if let Some(f1) = s1_file {
            f1.sync_all()?;
            if s1_off > 0 {
                unsafe {
                    let _ = libc::posix_fadvise(
                        f1.as_raw_fd(),
                        0,
                        s1_off as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }

        std::fs::rename(&s0_tmp, &s0_path)?;
        if dual_stripe {
            std::fs::rename(&s1_tmp, &s1_path)?;
        }

        let n_total = hp.n_layer * hp.n_expert;
        let mut idx_bytes = Vec::with_capacity(32 + n_total * 12);
        idx_bytes.extend_from_slice(SIDECAR_MAGIC);
        idx_bytes.extend_from_slice(&fp.to_le_bytes());
        idx_bytes.extend_from_slice(&(hp.n_layer as u32).to_le_bytes());
        idx_bytes.extend_from_slice(&(hp.n_expert as u32).to_le_bytes());
        idx_bytes.extend_from_slice(&s0_off.to_le_bytes());
        for &e in &entries {
            idx_bytes.push(e.stripe);
            idx_bytes.extend_from_slice(&[0u8; 3]);
            idx_bytes.extend_from_slice(&e.off_4k.to_le_bytes());
            idx_bytes.extend_from_slice(&e.len_4k.to_le_bytes());
        }
        {
            let mut idx_f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&idx_tmp)?;
            idx_f.write_all(&idx_bytes)?;
            idx_f.sync_all()?;
        }
        std::fs::rename(&idx_tmp, &idx_path)?;
        Ok(s0_off + s1_off)
    })();

    match build_res {
        Ok(written) => {
            let secs = t0.elapsed().as_secs_f64().max(1e-3);
            let s0_io = Dsv41ShardIo::open_path(&s0_path)?;
            let s1_io = if dual_stripe {
                Some(Dsv41ShardIo::open_path(&s1_path)?)
            } else {
                None
            };
            eprintln!(
                "DeepSeekV41 Cold Sidecar: ready in {:.2} s ({:.2} GiB @ {:.2} GB/s)",
                secs,
                (written as f64) / (1024.0 * 1024.0 * 1024.0),
                (written as f64) / 1e9 / secs,
            );
            Ok(Some((
                Dsv41ColdSidecar {
                    n_expert: hp.n_expert,
                    entries,
                    dual_stripe,
                },
                s0_io,
                s1_io,
            )))
        }
        Err(e) => {
            let _ = std::fs::remove_file(&s0_tmp);
            let _ = std::fs::remove_file(&s1_tmp);
            let _ = std::fs::remove_file(&idx_tmp);
            Err(e)
        }
    }
}

struct Dsv41KvProducerWeights {
    comp_kv: Dsv41Tensor,
    comp_norm: Dsv41Tensor,
    comp_gate: Option<Dsv41Tensor>,
    idx_attn_k: Dsv41Tensor,
    idx_k_norm: Dsv41Tensor,
    kv_idx: usize,
    ratio: usize,
}

struct Dsv41IndexerQueryWeights {
    attn_q_b: Dsv41Tensor,
    proj: Dsv41Tensor,
}

struct Dsv41EngramWeights {
    gate: Dsv41Tensor,
    kv: Dsv41Tensor,
    ple_idx: usize,
}

struct Dsv41TrunkLayer {
    hc_attn_fn: Dsv41Tensor,
    hc_attn_scale: Dsv41Tensor,
    hc_attn_base: Dsv41Tensor,
    attn_norm: Dsv41Tensor,
    q_a: Dsv41Tensor,
    q_a_norm: Dsv41Tensor,
    q_b: Dsv41Tensor,
    kv: Dsv41Tensor,
    kv_a_norm: Dsv41Tensor,
    sinks: Dsv41Tensor,
    output_a: Dsv41Tensor,
    output_b: Dsv41Tensor,
    kv_prod: Option<Dsv41KvProducerWeights>,
    idx_query: Option<Dsv41IndexerQueryWeights>,
    engram: Option<Dsv41EngramWeights>,
    hc_ffn_fn: Dsv41Tensor,
    hc_ffn_scale: Dsv41Tensor,
    hc_ffn_base: Dsv41Tensor,
    ffn_norm: Dsv41Tensor,
    gate_inp: Dsv41Tensor,
    exp_probs_b: Dsv41Tensor,
    exp_probs_b_vl: Option<Dsv41Tensor>,
    gate_shexp: Dsv41Tensor,
    up_shexp: Dsv41Tensor,
    down_shexp: Dsv41Tensor,
    gpu_moe_hot: Option<Dsv41GpuMoeHotBank>,
    gpu_moe_lent: Option<Dsv41GpuMoeLentBank>,
    gpu_moe: Option<Dsv41GpuMoeWeights>,
    cpu_moe: Dsv41CpuMoeRef,
}

impl Dsv41TrunkLayer {
    fn attn_dense_bytes(&self) -> u64 {
        let mut b = self.hc_attn_fn.byte_len()
            + self.q_a.byte_len()
            + self.q_b.byte_len()
            + self.kv.byte_len()
            + self.output_a.byte_len()
            + self.output_b.byte_len();
        if let Some(ref kp) = self.kv_prod {
            b += kp.comp_kv.byte_len() + kp.idx_attn_k.byte_len();
            if let Some(ref cg) = kp.comp_gate {
                b += cg.byte_len();
            }
        }
        if let Some(ref iq) = self.idx_query {
            b += iq.attn_q_b.byte_len() + iq.proj.byte_len();
        }
        if let Some(ref eg) = self.engram {
            b += eg.kv.byte_len();
        }
        b as u64
    }

    fn shexp_and_router_bytes(&self) -> u64 {
        (self.hc_ffn_fn.byte_len()
            + self.gate_inp.byte_len()
            + self.gate_shexp.byte_len()
            + self.up_shexp.byte_len()
            + self.down_shexp.byte_len()) as u64
    }
}

struct DSparkLayer {
    hc_attn_fn: Dsv41Tensor,
    hc_attn_scale: Dsv41Tensor,
    hc_attn_base: Dsv41Tensor,
    attn_norm: Dsv41Tensor,
    q_a: Dsv41Tensor,
    q_a_norm: Dsv41Tensor,
    q_b: Dsv41Tensor,
    kv: Dsv41Tensor,
    kv_a_norm: Dsv41Tensor,
    sinks: Dsv41Tensor,
    output_a: Dsv41Tensor,
    output_b: Dsv41Tensor,
    hc_ffn_fn: Dsv41Tensor,
    hc_ffn_scale: Dsv41Tensor,
    hc_ffn_base: Dsv41Tensor,
    ffn_norm: Dsv41Tensor,
    gate_inp: Dsv41Tensor,
    exp_probs_b: Dsv41Tensor,
    gate_shexp: Dsv41Tensor,
    up_shexp: Dsv41Tensor,
    down_shexp: Dsv41Tensor,
    moe_gate: Dsv41Tensor,
    moe_up: Dsv41Tensor,
    moe_down: Dsv41Tensor,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    down_exp_stride: usize,
    exp_to_slot: DeviceBuffer<i32>,
    exp_to_slot_host: Vec<i32>,
    gpu_slots: usize,
    cpu_moe: Dsv41CpuMoeRef,
}

struct DSparkDraftEngine {
    _gguf: Box<GgufModelSet>,
    dhp: DSparkHyperParams,
    fc_parts: [Dsv41Tensor; DSPARK_TARGET_TAPS],
    enc_output_norm: Dsv41Tensor,
    output_norm: Dsv41Tensor,
    markov_w1: Dsv41Tensor,
    markov_w2: Dsv41Tensor,
    conf_proj: Option<Dsv41Tensor>,
    layers: Vec<DSparkLayer>,
    d_draft_tokens: DeviceBuffer<i32>,
    d_draft_pos: DeviceBuffer<i32>,
    h_draft_tokens: PinnedHostBuffer<i32>,
    h_draft_pos: PinnedHostBuffer<i32>,
    d_draft_argmax: DeviceBuffer<i32>,
    h_draft_argmax: PinnedHostBuffer<i32>,
    h_draft_id_prob: PinnedHostBuffer<u32>,
    d_draft_topk_ids: DeviceBuffer<i32>,
    d_draft_topk_vals: DeviceBuffer<f32>,
    h_draft_topk_ids: PinnedHostBuffer<i32>,
    h_draft_topk_vals: PinnedHostBuffer<f32>,
    d_draft_conf: DeviceBuffer<f32>,
    h_draft_conf: PinnedHostBuffer<f32>,
    oasd_enabled: bool,
    oasd_min_p: f32,
    trust: OnlineTrustTracker,
    d_inj_pos: DeviceBuffer<i32>,
    h_inj_pos: PinnedHostBuffer<i32>,
    d_inj_acc: DeviceBuffer<f32>,
    d_inj_tmp: DeviceBuffer<f32>,
    d_inj_norm: DeviceBuffer<f32>,
    d_kv_inj_tmp: DeviceBuffer<f32>,
    d_kv_blk: DeviceBuffer<u16>,
    vram_bytes: usize,
    host_warm_bytes: usize,
}

impl DSparkDraftEngine {
    fn estimate_draft_work(&self, n_steps: usize, vocab_size: usize) -> (u64, u64) {
        let steps = n_steps.max(1) as u64;
        // `fc_parts` and `markov` run once per draft call; block-diffusion / batched forward passes
        // stream dense weights once per pass while active MoE experts scale up to `gpu_slots`.
        let mut total_bytes = (self.markov_w1.byte_len() + self.markov_w2.byte_len()) as u64;
        for fc in &self.fc_parts {
            total_bytes += fc.byte_len() as u64;
        }
        let top_k = self.dhp.n_expert_used.max(1) as u64;
        let mut per_tok_flops = 0u64;
        for l in &self.layers {
            let dense_b = (l.hc_attn_fn.byte_len()
                + l.q_a.byte_len()
                + l.q_b.byte_len()
                + l.kv.byte_len()
                + l.output_a.byte_len()
                + l.output_b.byte_len()
                + l.hc_ffn_fn.byte_len()
                + l.gate_inp.byte_len()
                + l.gate_shexp.byte_len()
                + l.up_shexp.byte_len()
                + l.down_shexp.byte_len()) as u64;
            let exp_b = (l.gate_exp_stride + l.up_exp_stride + l.down_exp_stride) as u64;
            let est_uniq_exps = (steps * top_k).min(l.gpu_slots.max(1) as u64);
            total_bytes += dense_b + est_uniq_exps * exp_b;
            let n_embd = N_EMBD as u64;
            let n_ff = self.dhp.n_ff_exp as u64;
            per_tok_flops += 2
                * (n_embd * (self.dhp.q_lora_rank as u64 + COMP_DIM as u64)
                    + (self.dhp.n_head as u64) * (COMP_DIM as u64) * (self.dhp.q_lora_rank as u64)
                    + (self.dhp.n_head as u64) * (COMP_DIM as u64) * n_embd
                    + n_embd * (self.dhp.n_expert as u64)
                    + (1 + top_k) * 3 * n_embd * n_ff);
        }
        // Screened 2-bit LM head reads the 2-bit table once across the drafted block + Top-512 rescore
        let head_b = ((vocab_size * N_EMBD) / 4 + 512 * N_EMBD) as u64;
        let head_f = 2 * (vocab_size as u64 + 512) * (N_EMBD as u64);
        (
            total_bytes + head_b,
            steps.saturating_mul(per_tok_flops + head_f),
        )
    }
}

enum Dsv41KvBuf<T: Copy> {
    Device(DeviceBuffer<T>),
    HostPinned(PinnedHostBuffer<T>),
}

impl<T: Copy> Dsv41KvBuf<T> {
    fn alloc(len: usize, use_host_pinned: bool) -> Result<Self, HipError> {
        if use_host_pinned {
            Ok(Self::HostPinned(PinnedHostBuffer::alloc(len)?))
        } else {
            Ok(Self::Device(DeviceBuffer::alloc(len)?))
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const T {
        match self {
            Self::Device(b) => b.as_ptr(),
            Self::HostPinned(b) => b.as_ptr(),
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T {
        match self {
            Self::Device(b) => b.as_mut_ptr(),
            Self::HostPinned(b) => b.as_mut_ptr(),
        }
    }

    #[inline]
    fn vram_byte_len(&self) -> usize {
        match self {
            Self::Device(b) => b.byte_len(),
            Self::HostPinned(_) => 0,
        }
    }

    #[inline]
    fn host_pinned_byte_len(&self) -> usize {
        match self {
            Self::Device(_) => 0,
            Self::HostPinned(b) => b.as_slice().len() * std::mem::size_of::<T>(),
        }
    }

    fn copy_slice_to_host(
        &self,
        src_off: usize,
        dst: &mut [T],
        stream: &HipStream,
    ) -> Result<(), HipError> {
        match self {
            Self::Device(b) => b.copy_slice_to_host(src_off, dst, stream),
            Self::HostPinned(b) => {
                stream.synchronize()?;
                dst.copy_from_slice(&b.as_slice()[src_off..src_off + dst.len()]);
                Ok(())
            }
        }
    }

    fn copy_chunk_from_host(
        &mut self,
        dst_off: usize,
        src: &[T],
        stream: &HipStream,
    ) -> Result<(), HipError> {
        match self {
            Self::Device(b) => b.copy_chunk_from_host(dst_off, src, stream),
            Self::HostPinned(b) => {
                stream.synchronize()?;
                b.as_mut_slice()[dst_off..dst_off + src.len()].copy_from_slice(src);
                Ok(())
            }
        }
    }

    fn copy_prefix_from(
        &mut self,
        src: &Self,
        elems: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if elems == 0 {
            return Ok(());
        }
        match (self, src) {
            (Self::Device(d), Self::Device(s)) => d.copy_slice_from_device(0, s, 0, elems, stream),
            (Self::HostPinned(d), Self::HostPinned(s)) => {
                stream.synchronize()?;
                d.as_mut_slice()[..elems].copy_from_slice(&s.as_slice()[..elems]);
                Ok(())
            }
            (Self::Device(d), Self::HostPinned(s)) => {
                stream.synchronize()?;
                d.copy_chunk_from_host(0, &s.as_slice()[..elems], stream)
            }
            (Self::HostPinned(d), Self::Device(s)) => {
                s.copy_slice_to_host(0, &mut d.as_mut_slice()[..elems], stream)?;
                stream.synchronize()
            }
        }
    }
}

#[inline]
fn dsv41_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn radix_chain_hash_128(prev_hash: u64, block_idx: usize, tokens: &[u32]) -> u64 {
    let mut h = dsv41_mix64(prev_hash ^ (block_idx as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
    for &t in tokens {
        h ^= (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.rotate_left(13).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    dsv41_mix64(h)
}

struct Dsv41RadixRestoredPools {
    n_blocks: usize,
    comp_kv_fp8: [Vec<u8>; KV_SRC_COUNT],
    comp_kv_scale: [Vec<f32>; KV_SRC_COUNT],
    idx_k_fp8: [Vec<u8>; KV_SRC_COUNT],
    idx_k_scale: [Vec<f32>; KV_SRC_COUNT],
    raw_kv: Vec<u16>,
    dspark_kv_inj: Vec<u16>,
    has_dspark: bool,
}

struct Dsv41SlabSwaCapture {
    hashes: Vec<u64>,
    raw_kvs: Vec<Vec<u16>>,
    end_positions: Vec<usize>,
}

struct Dsv41DiskRadixKvCache {
    dir: PathBuf,
    enabled: bool,
    disk_cap_bytes: usize,
}

impl Dsv41DiskRadixKvCache {
    fn from_env() -> Self {
        let disabled = std::env::var("AIRIG_DISABLE_RADIX_KV_DISK").ok().as_deref() == Some("1");
        let dir = if let Ok(raw) = std::env::var("AIRIG_RADIX_KV_DIR")
            && !raw.trim().is_empty()
        {
            PathBuf::from(raw.trim())
        } else if let Ok(xc) = std::env::var("XDG_CACHE_HOME")
            && !xc.trim().is_empty()
        {
            PathBuf::from(xc.trim()).join("ai-rig/dsv41_radix_kv_v1")
        } else if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            PathBuf::from(home.trim()).join(".cache/ai-rig/dsv41_radix_kv_v1")
        } else {
            PathBuf::from("/tmp/ai-rig-dsv41-radix-kv-v1")
        };
        let cap_gb = std::env::var("AIRIG_RADIX_KV_DISK_GB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(24);
        let disk_cap_bytes = cap_gb.saturating_mul(1024 * 1024 * 1024);
        if !disabled {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self {
            dir,
            enabled: !disabled,
            disk_cap_bytes,
        }
    }

    #[inline]
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    fn bucket_dir(&self, hash: u64) -> PathBuf {
        self.dir.join(format!("{:02x}", (hash >> 56) as u8))
    }

    #[inline]
    fn rkv_path(&self, hash: u64) -> PathBuf {
        self.bucket_dir(hash).join(format!("blk_{hash:016x}.rkv"))
    }

    #[inline]
    fn swa_path(&self, hash: u64) -> PathBuf {
        self.bucket_dir(hash).join(format!("swa_{hash:016x}.swa"))
    }

    #[inline]
    fn has_rkv(&self, hash: u64) -> bool {
        self.enabled && self.rkv_path(hash).is_file()
    }

    #[inline]
    fn has_swa(&self, hash: u64) -> bool {
        self.enabled && self.swa_path(hash).is_file()
    }

    fn verify_rkv_header(
        path: &Path,
        model_fp: u64,
        prev_hash: u64,
        this_hash: u64,
        block_idx: usize,
        tokens: &[u32],
    ) -> bool {
        let Ok(file) = std::fs::File::open(path) else {
            return false;
        };
        let Ok(meta) = file.metadata() else {
            return false;
        };
        if meta.len() as usize != RADIX_RKV_FILE_BYTES {
            return false;
        }
        let mut hdr = [0u8; RADIX_RKV_HDR_BYTES];
        if file.read_exact_at(&mut hdr, 0).is_err() {
            return false;
        }
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        Self::parse_rkv_header(&hdr, model_fp, prev_hash, this_hash, block_idx, tokens)
    }

    #[inline]
    fn parse_rkv_header(
        hdr: &[u8],
        model_fp: u64,
        prev_hash: u64,
        this_hash: u64,
        block_idx: usize,
        tokens: &[u32],
    ) -> bool {
        if hdr.len() < RADIX_RKV_HDR_BYTES || tokens.len() != RADIX_BLOCK_TOKENS {
            return false;
        }
        if &hdr[0..8] != b"ARIGRKV1" {
            return false;
        }
        if u64::from_le_bytes(hdr[8..16].try_into().unwrap()) != model_fp
            || u64::from_le_bytes(hdr[16..24].try_into().unwrap()) != prev_hash
            || u64::from_le_bytes(hdr[24..32].try_into().unwrap()) != this_hash
            || u64::from_le_bytes(hdr[32..40].try_into().unwrap()) != block_idx as u64
        {
            return false;
        }
        for (i, &t) in tokens.iter().enumerate() {
            let off = 40 + i * 4;
            if u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap()) != t {
                return false;
            }
        }
        true
    }

    fn probe_swa_header(
        &self,
        hash: u64,
        model_fp: u64,
        end_pos: usize,
        n_layer: usize,
        n_dspark_layer: usize,
    ) -> Option<bool> {
        let p = self.swa_path(hash);
        let file = std::fs::File::open(&p).ok()?;
        let mut hdr = [0u8; RADIX_SWA_HDR_BYTES];
        if file.read_exact_at(&mut hdr, 0).is_err() {
            return None;
        }
        if &hdr[0..8] != b"ARIGSWA1"
            || u64::from_le_bytes(hdr[8..16].try_into().unwrap()) != model_fp
            || u64::from_le_bytes(hdr[16..24].try_into().unwrap()) != hash
            || u64::from_le_bytes(hdr[24..32].try_into().unwrap()) != end_pos as u64
            || u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize != n_layer
        {
            return None;
        }
        let file_ndsp = u32::from_le_bytes(hdr[36..40].try_into().unwrap()) as usize;
        let has_dspark = u32::from_le_bytes(hdr[40..44].try_into().unwrap()) != 0;
        let expected_raw_bytes = n_layer * RADIX_BLOCK_TOKENS * COMP_DIM * 2;
        let expected_dsp_bytes = if has_dspark {
            if file_ndsp != n_dspark_layer {
                return None;
            }
            n_dspark_layer * RADIX_BLOCK_TOKENS * COMP_DIM * 2
        } else {
            0
        };
        let meta = file.metadata().ok()?;
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        if meta.len() as usize != RADIX_SWA_HDR_BYTES + expected_raw_bytes + expected_dsp_bytes {
            return None;
        }
        Some(has_dspark)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_best_prefix(
        &self,
        model_fp: u64,
        seed_hash: u64,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpanMeta],
        n_layer: usize,
        n_dspark_layer: usize,
        has_dspark_engine: bool,
        cpu_pool: &PinnedPool,
    ) -> Option<Dsv41RadixRestoredPools> {
        if !self.enabled || prompt_tokens.len() <= RADIX_BLOCK_TOKENS {
            return None;
        }
        let max_b = ((prompt_tokens.len() - 1) / RADIX_BLOCK_TOKENS).min(RADIX_MAX_KV_BLOCKS);
        let mut chain = Vec::with_capacity(max_b);
        let mut prev_h = seed_hash;
        for b in 0..max_b {
            let b_start = b * RADIX_BLOCK_TOKENS;
            let b_end = b_start + RADIX_BLOCK_TOKENS;
            let toks = &prompt_tokens[b_start..b_end];
            let this_h = mix_media_spans_into_hash(
                radix_chain_hash_128(prev_h, b, toks),
                b_start,
                b_end,
                media_spans,
            );
            let p = self.rkv_path(this_h);
            if !Self::verify_rkv_header(&p, model_fp, prev_h, this_h, b, toks) {
                break;
            }
            chain.push((prev_h, this_h));
            prev_h = this_h;
        }
        if chain.is_empty() {
            return None;
        }

        let mut hit_blocks = 0usize;
        let mut hit_has_dspark = false;
        let mut hit_hash = 0u64;
        for b_cnt in (1..=chain.len()).rev() {
            let h_end = chain[b_cnt - 1].1;
            let p_end = b_cnt * RADIX_BLOCK_TOKENS;
            if let Some(has_dsp) =
                self.probe_swa_header(h_end, model_fp, p_end, n_layer, n_dspark_layer)
                && (has_dsp || !has_dspark_engine || (prompt_tokens.len() - p_end) >= RADIX_BLOCK_TOKENS)
            {
                hit_blocks = b_cnt;
                hit_has_dspark = has_dsp;
                hit_hash = h_end;
                break;
            }
        }
        if hit_blocks == 0 {
            return None;
        }

        // Read SWA anchor
        let swa_p = self.swa_path(hit_hash);
        let swa_bytes = std::fs::read(&swa_p).ok()?;
        if let Ok(f) = std::fs::File::open(&swa_p) {
            unsafe {
                let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        let raw_elems = n_layer * RADIX_BLOCK_TOKENS * COMP_DIM;
        let raw_bytes = raw_elems * 2;
        let dsp_elems = if hit_has_dspark {
            n_dspark_layer * RADIX_BLOCK_TOKENS * COMP_DIM
        } else {
            0
        };
        let dsp_bytes = dsp_elems * 2;
        if swa_bytes.len() != RADIX_SWA_HDR_BYTES + raw_bytes + dsp_bytes {
            return None;
        }
        let mut raw_kv = vec![0u16; raw_elems];
        unsafe {
            std::ptr::copy_nonoverlapping(
                swa_bytes[RADIX_SWA_HDR_BYTES..].as_ptr(),
                raw_kv.as_mut_ptr() as *mut u8,
                raw_bytes,
            );
        }
        let mut dspark_kv_inj = vec![0u16; dsp_elems];
        if dsp_elems > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    swa_bytes[RADIX_SWA_HDR_BYTES + raw_bytes..].as_ptr(),
                    dspark_kv_inj.as_mut_ptr() as *mut u8,
                    dsp_bytes,
                );
            }
        }

        // Allocate contiguous per-pool buffers and read `.rkv` blocks in parallel
        let mut comp_kv_fp8: [Vec<u8>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0u8; hit_blocks * cnt * COMP_DIM]
        });
        let mut comp_kv_scale: [Vec<f32>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0.0f32; hit_blocks * cnt]
        });
        let mut idx_k_fp8: [Vec<u8>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0u8; hit_blocks * cnt * IDX_DIM]
        });
        let mut idx_k_scale: [Vec<f32>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0.0f32; hit_blocks * cnt]
        });

        let c_addrs: [usize; KV_SRC_COUNT] =
            std::array::from_fn(|ki| comp_kv_fp8[ki].as_mut_ptr() as usize);
        let cs_addrs: [usize; KV_SRC_COUNT] =
            std::array::from_fn(|ki| comp_kv_scale[ki].as_mut_ptr() as usize);
        let i_addrs: [usize; KV_SRC_COUNT] =
            std::array::from_fn(|ki| idx_k_fp8[ki].as_mut_ptr() as usize);
        let is_addrs: [usize; KV_SRC_COUNT] =
            std::array::from_fn(|ki| idx_k_scale[ki].as_mut_ptr() as usize);
        let err_flag = AtomicUsize::new(0);

        cpu_pool.dispatch(hit_blocks, |bi| {
            let (prev_h, this_h) = chain[bi];
            let p = self.rkv_path(this_h);
            let Ok(buf) = std::fs::read(&p) else {
                err_flag.store(1, Ordering::Relaxed);
                return;
            };
            if let Ok(f) = std::fs::File::open(&p) {
                unsafe {
                    let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
            let toks = &prompt_tokens[bi * RADIX_BLOCK_TOKENS..(bi + 1) * RADIX_BLOCK_TOKENS];
            if buf.len() != RADIX_RKV_FILE_BYTES
                || !Self::parse_rkv_header(&buf[..RADIX_RKV_HDR_BYTES], model_fp, prev_h, this_h, bi, toks)
            {
                err_flag.store(1, Ordering::Relaxed);
                return;
            }
            let mut pos = RADIX_RKV_HDR_BYTES;
            for ki in 0..KV_SRC_COUNT {
                let cnt = if ki < 3 { 64 } else { 128 };
                let c_bytes = cnt * COMP_DIM;
                let s_bytes = cnt * 4;
                let i_bytes = cnt * IDX_DIM;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf[pos..].as_ptr(),
                        (c_addrs[ki] as *mut u8).add(bi * c_bytes),
                        c_bytes,
                    );
                    pos += c_bytes;
                    std::ptr::copy_nonoverlapping(
                        buf[pos..].as_ptr(),
                        ((cs_addrs[ki] as *mut f32).add(bi * cnt)) as *mut u8,
                        s_bytes,
                    );
                    pos += s_bytes;
                    std::ptr::copy_nonoverlapping(
                        buf[pos..].as_ptr(),
                        (i_addrs[ki] as *mut u8).add(bi * i_bytes),
                        i_bytes,
                    );
                    pos += i_bytes;
                    std::ptr::copy_nonoverlapping(
                        buf[pos..].as_ptr(),
                        ((is_addrs[ki] as *mut f32).add(bi * cnt)) as *mut u8,
                        s_bytes,
                    );
                    pos += s_bytes;
                }
            }
        });
        if err_flag.load(Ordering::Relaxed) != 0 {
            return None;
        }
        Some(Dsv41RadixRestoredPools {
            n_blocks: hit_blocks,
            comp_kv_fp8,
            comp_kv_scale,
            idx_k_fp8,
            idx_k_scale,
            raw_kv,
            dspark_kv_inj,
            has_dspark: hit_has_dspark,
        })
    }

    fn write_file_atomic_dontneed(path: &Path, bytes: &[u8]) -> Result<(), ModelError> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let pid = std::process::id();
        let tmp = path.with_extension(format!("tmp.{pid}"));
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(bytes)?;
            unsafe {
                let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn save_rkv_blocks(
        &self,
        model_fp: u64,
        chain: &[(u64, u64)],
        prompt_tokens: &[u32],
        start_block: usize,
        slot: &Dsv41SessionSlot,
        stream: &HipStream,
        cpu_pool: &PinnedPool,
    ) -> Result<(), ModelError> {
        if !self.enabled || start_block >= chain.len() {
            return Ok(());
        }
        let mut min_miss = usize::MAX;
        let mut max_miss = 0usize;
        for (bi, &(_, this_h)) in chain.iter().enumerate().skip(start_block) {
            if !self.has_rkv(this_h) {
                min_miss = min_miss.min(bi);
                max_miss = max_miss.max(bi);
            }
        }
        if min_miss == usize::MAX {
            return Ok(());
        }
        let n_span = max_miss + 1 - min_miss;
        let mut comp_kv_fp8: [Vec<u8>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0u8; n_span * cnt * COMP_DIM]
        });
        let mut comp_kv_scale: [Vec<f32>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0.0f32; n_span * cnt]
        });
        let mut idx_k_fp8: [Vec<u8>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0u8; n_span * cnt * IDX_DIM]
        });
        let mut idx_k_scale: [Vec<f32>; KV_SRC_COUNT] = std::array::from_fn(|ki| {
            let cnt = if ki < 3 { 64 } else { 128 };
            vec![0.0f32; n_span * cnt]
        });
        for ki in 0..KV_SRC_COUNT {
            let cnt = if ki < 3 { 64 } else { 128 };
            slot.comp_kv_fp8[ki].copy_slice_to_host(
                min_miss * cnt * COMP_DIM,
                &mut comp_kv_fp8[ki],
                stream,
            )?;
            slot.comp_kv_scale[ki].copy_slice_to_host(
                min_miss * cnt,
                &mut comp_kv_scale[ki],
                stream,
            )?;
            slot.idx_k_fp8[ki].copy_slice_to_host(
                min_miss * cnt * IDX_DIM,
                &mut idx_k_fp8[ki],
                stream,
            )?;
            slot.idx_k_scale[ki].copy_slice_to_host(
                min_miss * cnt,
                &mut idx_k_scale[ki],
                stream,
            )?;
        }
        stream.synchronize()?;

        cpu_pool.dispatch(n_span, |idx| {
            let bi = min_miss + idx;
            let (prev_h, this_h) = chain[bi];
            if self.has_rkv(this_h) {
                return;
            }
            let toks = &prompt_tokens[bi * RADIX_BLOCK_TOKENS..(bi + 1) * RADIX_BLOCK_TOKENS];
            let mut out = vec![0u8; RADIX_RKV_FILE_BYTES];
            out[0..8].copy_from_slice(b"ARIGRKV1");
            out[8..16].copy_from_slice(&model_fp.to_le_bytes());
            out[16..24].copy_from_slice(&prev_h.to_le_bytes());
            out[24..32].copy_from_slice(&this_h.to_le_bytes());
            out[32..40].copy_from_slice(&(bi as u64).to_le_bytes());
            for (i, &t) in toks.iter().enumerate() {
                let off = 40 + i * 4;
                out[off..off + 4].copy_from_slice(&t.to_le_bytes());
            }
            let mut pos = RADIX_RKV_HDR_BYTES;
            for ki in 0..KV_SRC_COUNT {
                let cnt = if ki < 3 { 64 } else { 128 };
                let c_bytes = cnt * COMP_DIM;
                let s_bytes = cnt * 4;
                let i_bytes = cnt * IDX_DIM;
                out[pos..pos + c_bytes]
                    .copy_from_slice(&comp_kv_fp8[ki][idx * c_bytes..(idx + 1) * c_bytes]);
                pos += c_bytes;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        comp_kv_scale[ki][idx * cnt..].as_ptr() as *const u8,
                        out[pos..].as_mut_ptr(),
                        s_bytes,
                    );
                }
                pos += s_bytes;
                out[pos..pos + i_bytes]
                    .copy_from_slice(&idx_k_fp8[ki][idx * i_bytes..(idx + 1) * i_bytes]);
                pos += i_bytes;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        idx_k_scale[ki][idx * cnt..].as_ptr() as *const u8,
                        out[pos..].as_mut_ptr(),
                        s_bytes,
                    );
                }
                pos += s_bytes;
            }
            let _ = Self::write_file_atomic_dontneed(&self.rkv_path(this_h), &out);
        });
        Ok(())
    }

    fn save_swa_anchor(
        &self,
        model_fp: u64,
        hash: u64,
        end_pos: usize,
        n_layer: usize,
        n_dspark_layer: usize,
        raw_kv: &[u16],
        dspark_kv_inj: Option<&[u16]>,
    ) {
        if !self.enabled || end_pos == 0 {
            return;
        }
        let path = self.swa_path(hash);
        let raw_bytes = raw_kv.len() * 2;
        let dsp_bytes = dspark_kv_inj.map_or(0, |d| d.len() * 2);
        let mut out = vec![0u8; RADIX_SWA_HDR_BYTES + raw_bytes + dsp_bytes];
        out[0..8].copy_from_slice(b"ARIGSWA1");
        out[8..16].copy_from_slice(&model_fp.to_le_bytes());
        out[16..24].copy_from_slice(&hash.to_le_bytes());
        out[24..32].copy_from_slice(&(end_pos as u64).to_le_bytes());
        out[32..36].copy_from_slice(&(n_layer as u32).to_le_bytes());
        out[36..40].copy_from_slice(&(n_dspark_layer as u32).to_le_bytes());
        out[40..44].copy_from_slice(&(u32::from(dspark_kv_inj.is_some())).to_le_bytes());
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw_kv.as_ptr() as *const u8,
                out[RADIX_SWA_HDR_BYTES..].as_mut_ptr(),
                raw_bytes,
            );
            if let Some(dsp) = dspark_kv_inj
                && dsp_bytes > 0
            {
                std::ptr::copy_nonoverlapping(
                    dsp.as_ptr() as *const u8,
                    out[RADIX_SWA_HDR_BYTES + raw_bytes..].as_mut_ptr(),
                    dsp_bytes,
                );
            }
        }
        let _ = Self::write_file_atomic_dontneed(&path, &out);
    }

    fn trim_to_cap(&self) {
        if !self.enabled || self.disk_cap_bytes == 0 {
            return;
        }
        let Ok(top_rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut total = 0u64;
        let mut entries: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
        for b_ent in top_rd.flatten() {
            let bp = b_ent.path();
            if !bp.is_dir() {
                continue;
            }
            let Ok(rd) = std::fs::read_dir(&bp) else {
                continue;
            };
            for f_ent in rd.flatten() {
                let fp = f_ent.path();
                if let Ok(m) = f_ent.metadata()
                    && m.is_file()
                {
                    let len = m.len();
                    total += len;
                    let mt = m.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                    entries.push((mt, len, fp));
                }
            }
        }
        let cap = self.disk_cap_bytes as u64;
        if total <= cap {
            return;
        }
        entries.sort_by_key(|x| x.0);
        let target = (cap * 9) / 10;
        for (_, len, fp) in entries {
            if total <= target {
                break;
            }
            if std::fs::remove_file(&fp).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

struct Dsv41SessionSlot {
    raw_kv: Vec<DeviceBuffer<u16>>,      // [n_layer] x [SWA_RING_CAP * COMP_DIM]
    comp_kv_fp8: Vec<Dsv41KvBuf<u8>>,    // [KV_SRC_COUNT] x [cap * COMP_DIM]
    comp_kv_scale: Vec<Dsv41KvBuf<f32>>, // [KV_SRC_COUNT] x [cap]
    idx_k_fp8: Vec<DeviceBuffer<u8>>,    // [KV_SRC_COUNT] x [cap * IDX_DIM]
    idx_k_scale: Vec<DeviceBuffer<f32>>, // [KV_SRC_COUNT] x [cap]
    comp_caps: [usize; KV_SRC_COUNT],    // [max_ctx / 2, max_ctx / 2, max_ctx / 2, max_ctx]
    comp_rem_ckv: Vec<DeviceBuffer<f32>>,   // [COMP_REM_COUNT] x [COMP_DIM]
    comp_rem_cgate: Vec<DeviceBuffer<f32>>, // [COMP_REM_COUNT] x [COMP_DIM]
    dspark_kv_inj: Vec<DeviceBuffer<u16>>,  // [n_dspark_layers] x [SWA_RING_CAP * COMP_DIM]
}

impl Dsv41SessionSlot {
    fn alloc(
        n_layer: usize,
        n_dspark_layer: usize,
        max_ctx: usize,
        comp_kv_uva: bool,
    ) -> Result<Self, HipError> {
        let mut raw_kv = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            raw_kv.push(DeviceBuffer::<u16>::alloc(SWA_RING_CAP * COMP_DIM)?);
        }
        let c_r2 = (max_ctx / 2).max(64);
        let c_r1 = max_ctx.max(64);
        let comp_caps = [c_r2, c_r2, c_r2, c_r1];
        let mut comp_kv_fp8 = Vec::with_capacity(KV_SRC_COUNT);
        let mut comp_kv_scale = Vec::with_capacity(KV_SRC_COUNT);
        let mut idx_k_fp8 = Vec::with_capacity(KV_SRC_COUNT);
        let mut idx_k_scale = Vec::with_capacity(KV_SRC_COUNT);
        for &cap in &comp_caps {
            comp_kv_fp8.push(Dsv41KvBuf::<u8>::alloc(cap * COMP_DIM, comp_kv_uva)?);
            comp_kv_scale.push(Dsv41KvBuf::<f32>::alloc(cap, comp_kv_uva)?);
            idx_k_fp8.push(DeviceBuffer::<u8>::alloc(cap * IDX_DIM)?);
            idx_k_scale.push(DeviceBuffer::<f32>::alloc(cap)?);
        }
        let mut comp_rem_ckv = Vec::with_capacity(COMP_REM_COUNT);
        let mut comp_rem_cgate = Vec::with_capacity(COMP_REM_COUNT);
        for _ in 0..COMP_REM_COUNT {
            comp_rem_ckv.push(DeviceBuffer::<f32>::alloc(COMP_DIM)?);
            comp_rem_cgate.push(DeviceBuffer::<f32>::alloc(COMP_DIM)?);
        }
        let mut dspark_kv_inj = Vec::with_capacity(n_dspark_layer);
        for _ in 0..n_dspark_layer {
            dspark_kv_inj.push(DeviceBuffer::<u16>::alloc(SWA_RING_CAP * COMP_DIM)?);
        }
        Ok(Self {
            raw_kv,
            comp_kv_fp8,
            comp_kv_scale,
            idx_k_fp8,
            idx_k_scale,
            comp_caps,
            comp_rem_ckv,
            comp_rem_cgate,
            dspark_kv_inj,
        })
    }

    fn vram_byte_len(&self) -> usize {
        self.raw_kv.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.comp_kv_fp8.iter().map(|b| b.vram_byte_len()).sum::<usize>()
            + self.comp_kv_scale.iter().map(|b| b.vram_byte_len()).sum::<usize>()
            + self.idx_k_fp8.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.idx_k_scale.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.comp_rem_ckv.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.comp_rem_cgate.iter().map(|b| b.byte_len()).sum::<usize>()
            + self.dspark_kv_inj.iter().map(|b| b.byte_len()).sum::<usize>()
    }

    fn host_pinned_byte_len(&self) -> usize {
        self.comp_kv_fp8
            .iter()
            .map(|b| b.host_pinned_byte_len())
            .sum::<usize>()
            + self
                .comp_kv_scale
                .iter()
                .map(|b| b.host_pinned_byte_len())
                .sum::<usize>()
    }

    fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        for b in &mut self.comp_rem_ckv {
            b.zero_async(stream)?;
        }
        for b in &mut self.comp_rem_cgate {
            b.zero_async(stream)?;
        }
        for b in &mut self.raw_kv {
            b.zero_async(stream)?;
        }
        for b in &mut self.dspark_kv_inj {
            b.zero_async(stream)?;
        }
        Ok(())
    }

    fn copy_used_from(
        &mut self,
        src: &Self,
        seq_len: usize,
        inj_len: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        for (d, s) in self.raw_kv.iter_mut().zip(src.raw_kv.iter()) {
            d.copy_from_device(s, stream)?;
        }
        for ki in 0..KV_SRC_COUNT {
            let ratio = if ki < 3 { 2 } else { 1 };
            let n_blocks = (seq_len / ratio).min(self.comp_caps[ki]);
            if n_blocks > 0 {
                self.comp_kv_fp8[ki].copy_prefix_from(
                    &src.comp_kv_fp8[ki],
                    n_blocks * COMP_DIM,
                    stream,
                )?;
                self.comp_kv_scale[ki].copy_prefix_from(
                    &src.comp_kv_scale[ki],
                    n_blocks,
                    stream,
                )?;
                self.idx_k_fp8[ki].copy_slice_from_device(
                    0,
                    &src.idx_k_fp8[ki],
                    0,
                    n_blocks * IDX_DIM,
                    stream,
                )?;
                self.idx_k_scale[ki].copy_slice_from_device(
                    0,
                    &src.idx_k_scale[ki],
                    0,
                    n_blocks,
                    stream,
                )?;
            }
        }
        for (d, s) in self.comp_rem_ckv.iter_mut().zip(src.comp_rem_ckv.iter()) {
            d.copy_from_device(s, stream)?;
        }
        for (d, s) in self.comp_rem_cgate.iter_mut().zip(src.comp_rem_cgate.iter()) {
            d.copy_from_device(s, stream)?;
        }
        let _ = inj_len;
        for (d, s) in self.dspark_kv_inj.iter_mut().zip(src.dspark_kv_inj.iter()) {
            d.copy_from_device(s, stream)?;
        }
        Ok(())
    }
}

struct Dsv41SessionState {
    recr_slot: usize,
    tokens: Vec<u32>,
    dspark_inj_len: usize,
    media_spans: Vec<MediaSpanMeta>,
    ngram: NgramCopyDrafter,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DeepSeekV41Checkpoint {
    tokens: Vec<u32>,
    dspark_inj_len: usize,
    raw_kv: Vec<Vec<u16>>,
    comp_kv_fp8: Vec<Vec<u8>>,
    comp_kv_scale: Vec<Vec<f32>>,
    idx_k_fp8: Vec<Vec<u8>>,
    idx_k_scale: Vec<Vec<f32>>,
    comp_rem_ckv: Vec<Vec<f32>>,
    comp_rem_cgate: Vec<Vec<f32>>,
    dspark_kv_inj: Vec<Vec<u16>>,
    #[serde(default)]
    media_spans_trailer: Vec<u8>,
}

struct Dsv41SessionPool {
    max_ctx: usize,
    kv_vram_bytes: usize,
    host_pinned_bytes: usize,
    slots: Vec<Dsv41SessionSlot>,
    slot_owner: Vec<Option<String>>,
    sessions: HashMap<String, Dsv41SessionState>,
    verify_rem_ckv_snap: Vec<DeviceBuffer<f32>>,
    verify_rem_cgate_snap: Vec<DeviceBuffer<f32>>,
}

impl Dsv41SessionPool {
    fn alloc(
        recr_slots: usize,
        n_layer: usize,
        n_dspark_layer: usize,
        max_ctx: usize,
        comp_kv_uva: bool,
    ) -> Result<Self, HipError> {
        let mut slots = Vec::with_capacity(recr_slots);
        let mut kv_vram_bytes = 0usize;
        let mut host_pinned_bytes = 0usize;
        for _ in 0..recr_slots {
            let s = Dsv41SessionSlot::alloc(n_layer, n_dspark_layer, max_ctx, comp_kv_uva)?;
            kv_vram_bytes += s.vram_byte_len();
            host_pinned_bytes += s.host_pinned_byte_len();
            slots.push(s);
        }
        let snap_elems = COMP_REM_COUNT * (MAX_VERIFY_K + 2) * COMP_DIM;
        let mut verify_rem_ckv_snap = Vec::with_capacity(recr_slots);
        let mut verify_rem_cgate_snap = Vec::with_capacity(recr_slots);
        for _ in 0..recr_slots {
            let b0 = DeviceBuffer::<f32>::alloc(snap_elems)?;
            let b1 = DeviceBuffer::<f32>::alloc(snap_elems)?;
            kv_vram_bytes += b0.byte_len() + b1.byte_len();
            verify_rem_ckv_snap.push(b0);
            verify_rem_cgate_snap.push(b1);
        }
        Ok(Self {
            max_ctx,
            kv_vram_bytes,
            host_pinned_bytes,
            slots,
            slot_owner: vec![None; recr_slots],
            sessions: HashMap::new(),
            verify_rem_ckv_snap,
            verify_rem_cgate_snap,
        })
    }

    #[inline]
    fn get_session(&self, id: &str) -> Option<&Dsv41SessionState> {
        self.sessions.get(id)
    }

    #[inline]
    fn active_sessions(&self) -> usize {
        self.sessions.len()
    }

    #[inline]
    fn free_recr_slots(&self) -> usize {
        self.slot_owner.iter().filter(|o| o.is_none()).count()
    }

    #[inline]
    fn session_ids(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }

    fn alloc_free_slot(&self) -> Result<usize, ModelError> {
        self.slot_owner
            .iter()
            .position(|o| o.is_none())
            .ok_or_else(|| {
                ModelError::Format(format!(
                    "No free DeepSeek-V4.1 session slots (max {})",
                    self.slots.len()
                ))
            })
    }

    fn create_session(&mut self, session_id: &str, stream: &HipStream) -> Result<usize, ModelError> {
        let slot_idx = if let Some(s) = self.sessions.get_mut(session_id) {
            s.tokens.clear();
            s.dspark_inj_len = 0;
            s.media_spans.clear();
            s.ngram.clear();
            s.recr_slot
        } else {
            let idx = self.alloc_free_slot()?;
            self.slot_owner[idx] = Some(session_id.to_owned());
            self.sessions.insert(
                session_id.to_owned(),
                Dsv41SessionState {
                    recr_slot: idx,
                    tokens: Vec::new(),
                    dspark_inj_len: 0,
                    media_spans: Vec::new(),
                    ngram: NgramCopyDrafter::new(),
                },
            );
            idx
        };
        self.slots[slot_idx].zero_async(stream)?;
        Ok(slot_idx)
    }

    fn append_media_spans(&mut self, session_id: &str, spans: &[MediaSpanMeta]) {
        if spans.is_empty() {
            return;
        }
        if let Some(s) = self.sessions.get_mut(session_id) {
            s.media_spans.extend_from_slice(spans);
            s.media_spans.sort_by_key(|sp| sp.token_start);
        }
    }

    fn release_session(&mut self, session_id: &str) {
        if let Some(st) = self.sessions.remove(session_id)
            && st.recr_slot < self.slot_owner.len()
        {
            self.slot_owner[st.recr_slot] = None;
        }
    }

    fn fork_session(
        &mut self,
        parent_id: &str,
        child_id: &str,
        stream: &HipStream,
    ) -> Result<u64, ModelError> {
        let t0 = Instant::now();
        let (p_slot, p_tokens, p_inj, p_spans) = {
            let p = self
                .sessions
                .get(parent_id)
                .ok_or_else(|| ModelError::Format(format!("Session not found: {parent_id}")))?;
            (
                p.recr_slot,
                p.tokens.clone(),
                p.dspark_inj_len,
                p.media_spans.clone(),
            )
        };
        let c_slot = if let Some(c) = self.sessions.get_mut(child_id) {
            c.tokens = p_tokens.clone();
            c.dspark_inj_len = p_inj;
            c.media_spans = p_spans;
            c.ngram.clear();
            c.recr_slot
        } else {
            let idx = self.alloc_free_slot()?;
            self.slot_owner[idx] = Some(child_id.to_owned());
            self.sessions.insert(
                child_id.to_owned(),
                Dsv41SessionState {
                    recr_slot: idx,
                    tokens: p_tokens.clone(),
                    dspark_inj_len: p_inj,
                    media_spans: p_spans,
                    ngram: NgramCopyDrafter::new(),
                },
            );
            idx
        };
        if p_slot != c_slot {
            // Split mutable borrow cleanly across distinct slot indices
            let (left, right) = if p_slot < c_slot {
                let (l, r) = self.slots.split_at_mut(c_slot);
                (&l[p_slot], &mut r[0])
            } else {
                let (l, r) = self.slots.split_at_mut(p_slot);
                (&r[0], &mut l[c_slot])
            };
            right.copy_used_from(left, p_tokens.len(), p_inj, stream)?;
        }
        stream.synchronize()?;
        Ok(t0.elapsed().as_micros() as u64)
    }

    fn capture_checkpoint(
        &self,
        session_id: &str,
        stream: &HipStream,
    ) -> Result<DeepSeekV41Checkpoint, ModelError> {
        let st = self
            .sessions
            .get(session_id)
            .ok_or_else(|| ModelError::Format(format!("Session not found: {session_id}")))?;
        let slot = &self.slots[st.recr_slot];
        let mut raw_kv = Vec::with_capacity(slot.raw_kv.len());
        for b in &slot.raw_kv {
            let mut v = vec![0u16; b.len()];
            b.copy_to_host(&mut v, stream)?;
            raw_kv.push(v);
        }
        let mut comp_kv_fp8 = Vec::with_capacity(KV_SRC_COUNT);
        let mut comp_kv_scale = Vec::with_capacity(KV_SRC_COUNT);
        let mut idx_k_fp8 = Vec::with_capacity(KV_SRC_COUNT);
        let mut idx_k_scale = Vec::with_capacity(KV_SRC_COUNT);
        for ki in 0..KV_SRC_COUNT {
            let ratio = if ki < 3 { 2 } else { 1 };
            let n_blocks = (st.tokens.len() / ratio).min(slot.comp_caps[ki]);
            let mut cv = vec![0u8; n_blocks * COMP_DIM];
            let mut cs = vec![0.0f32; n_blocks];
            let mut kv = vec![0u8; n_blocks * IDX_DIM];
            let mut ks = vec![0.0f32; n_blocks];
            if n_blocks > 0 {
                slot.comp_kv_fp8[ki].copy_slice_to_host(0, &mut cv, stream)?;
                slot.comp_kv_scale[ki].copy_slice_to_host(0, &mut cs, stream)?;
                slot.idx_k_fp8[ki].copy_slice_to_host(0, &mut kv, stream)?;
                slot.idx_k_scale[ki].copy_slice_to_host(0, &mut ks, stream)?;
            }
            comp_kv_fp8.push(cv);
            comp_kv_scale.push(cs);
            idx_k_fp8.push(kv);
            idx_k_scale.push(ks);
        }
        let mut comp_rem_ckv = Vec::with_capacity(COMP_REM_COUNT);
        let mut comp_rem_cgate = Vec::with_capacity(COMP_REM_COUNT);
        for ri in 0..COMP_REM_COUNT {
            let mut rc = vec![0.0f32; COMP_DIM];
            let mut rg = vec![0.0f32; COMP_DIM];
            slot.comp_rem_ckv[ri].copy_to_host(&mut rc, stream)?;
            slot.comp_rem_cgate[ri].copy_to_host(&mut rg, stream)?;
            comp_rem_ckv.push(rc);
            comp_rem_cgate.push(rg);
        }
        let mut dspark_kv_inj = Vec::with_capacity(slot.dspark_kv_inj.len());
        for b in &slot.dspark_kv_inj {
            let mut v = vec![0u16; b.len()];
            b.copy_to_host(&mut v, stream)?;
            dspark_kv_inj.push(v);
        }
        stream.synchronize()?;
        let mut media_spans_trailer = Vec::new();
        encode_media_spans_trailer(0, &st.media_spans, &mut media_spans_trailer);
        Ok(DeepSeekV41Checkpoint {
            tokens: st.tokens.clone(),
            dspark_inj_len: st.dspark_inj_len,
            raw_kv,
            comp_kv_fp8,
            comp_kv_scale,
            idx_k_fp8,
            idx_k_scale,
            comp_rem_ckv,
            comp_rem_cgate,
            dspark_kv_inj,
            media_spans_trailer,
        })
    }

    fn restore_checkpoint(
        &mut self,
        session_id: &str,
        ckpt: &DeepSeekV41Checkpoint,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        let (_, restored_spans) = decode_media_spans_trailer(&ckpt.media_spans_trailer)
            .map_err(|e| ModelError::Format(e.to_string()))?;
        let slot_idx = if let Some(s) = self.sessions.get_mut(session_id) {
            s.tokens = ckpt.tokens.clone();
            s.dspark_inj_len = ckpt.dspark_inj_len;
            s.media_spans = restored_spans;
            s.ngram.clear();
            s.recr_slot
        } else {
            let idx = self.alloc_free_slot()?;
            self.slot_owner[idx] = Some(session_id.to_owned());
            self.sessions.insert(
                session_id.to_owned(),
                Dsv41SessionState {
                    recr_slot: idx,
                    tokens: ckpt.tokens.clone(),
                    dspark_inj_len: ckpt.dspark_inj_len,
                    media_spans: restored_spans,
                    ngram: NgramCopyDrafter::new(),
                },
            );
            idx
        };
        let slot = &mut self.slots[slot_idx];
        for (b, v) in slot.raw_kv.iter_mut().zip(ckpt.raw_kv.iter()) {
            b.copy_chunk_from_host(0, v, stream)?;
        }
        for ki in 0..KV_SRC_COUNT {
            if let Some(cv) = ckpt.comp_kv_fp8.get(ki)
                && !cv.is_empty()
            {
                slot.comp_kv_fp8[ki].copy_chunk_from_host(0, cv, stream)?;
            }
            if let Some(cs) = ckpt.comp_kv_scale.get(ki)
                && !cs.is_empty()
            {
                slot.comp_kv_scale[ki].copy_chunk_from_host(0, cs, stream)?;
            }
            if let Some(kv) = ckpt.idx_k_fp8.get(ki)
                && !kv.is_empty()
            {
                slot.idx_k_fp8[ki].copy_chunk_from_host(0, kv, stream)?;
            }
            if let Some(ks) = ckpt.idx_k_scale.get(ki)
                && !ks.is_empty()
            {
                slot.idx_k_scale[ki].copy_chunk_from_host(0, ks, stream)?;
            }
        }
        for ri in 0..COMP_REM_COUNT {
            if let Some(rc) = ckpt.comp_rem_ckv.get(ri) {
                slot.comp_rem_ckv[ri].copy_chunk_from_host(0, rc, stream)?;
            }
            if let Some(rg) = ckpt.comp_rem_cgate.get(ri) {
                slot.comp_rem_cgate[ri].copy_chunk_from_host(0, rg, stream)?;
            }
        }
        for (b, v) in slot.dspark_kv_inj.iter_mut().zip(ckpt.dspark_kv_inj.iter()) {
            b.copy_chunk_from_host(0, v, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    fn restore_from_radix_pools(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        pools: &Dsv41RadixRestoredPools,
        stream: &HipStream,
    ) -> Result<usize, ModelError> {
        let p_end = pools.n_blocks * RADIX_BLOCK_TOKENS;
        let slot_idx = self.create_session(session_id, stream)?;
        let slot = &mut self.slots[slot_idx];
        for ki in 0..KV_SRC_COUNT {
            if !pools.comp_kv_fp8[ki].is_empty() {
                slot.comp_kv_fp8[ki].copy_chunk_from_host(0, &pools.comp_kv_fp8[ki], stream)?;
            }
            if !pools.comp_kv_scale[ki].is_empty() {
                slot.comp_kv_scale[ki].copy_chunk_from_host(
                    0,
                    &pools.comp_kv_scale[ki],
                    stream,
                )?;
            }
            if !pools.idx_k_fp8[ki].is_empty() {
                slot.idx_k_fp8[ki].copy_chunk_from_host(0, &pools.idx_k_fp8[ki], stream)?;
            }
            if !pools.idx_k_scale[ki].is_empty() {
                slot.idx_k_scale[ki].copy_chunk_from_host(0, &pools.idx_k_scale[ki], stream)?;
            }
        }
        let ring_half_row = (p_end - RADIX_BLOCK_TOKENS) & (SWA_RING_CAP - 1);
        let row_elems = RADIX_BLOCK_TOKENS * COMP_DIM;
        for (il, b) in slot.raw_kv.iter_mut().enumerate() {
            b.copy_chunk_from_host(
                ring_half_row * COMP_DIM,
                &pools.raw_kv[il * row_elems..(il + 1) * row_elems],
                stream,
            )?;
        }
        if pools.has_dspark && !pools.dspark_kv_inj.is_empty() {
            for (dl, b) in slot.dspark_kv_inj.iter_mut().enumerate() {
                b.copy_chunk_from_host(
                    ring_half_row * COMP_DIM,
                    &pools.dspark_kv_inj[dl * row_elems..(dl + 1) * row_elems],
                    stream,
                )?;
            }
        }
        if let Some(st) = self.sessions.get_mut(session_id) {
            st.tokens.clear();
            st.tokens.extend_from_slice(&prompt_tokens[..p_end]);
            st.dspark_inj_len = if pools.has_dspark { p_end } else { 0 };
        }
        stream.synchronize()?;
        Ok(p_end)
    }

    fn save_session_to_file(
        &self,
        session_id: &str,
        path: &Path,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        let ckpt = self.capture_checkpoint(session_id, stream)?;
        let mut bytes: Vec<u8> = Vec::with_capacity(16 * 1024 * 1024);
        bytes.extend_from_slice(b"DSV41AIR");
        let write_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let write_u8_vec = |buf: &mut Vec<u8>, v: &[u8]| {
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v);
        };
        let write_u16_vec = |buf: &mut Vec<u8>, v: &[u16]| {
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            let raw = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
            };
            buf.extend_from_slice(raw);
        };
        let write_f32_vec = |buf: &mut Vec<u8>, v: &[f32]| {
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            let raw = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
            };
            buf.extend_from_slice(raw);
        };

        write_u64(&mut bytes, 2); // version 2: FP8 comp_kv + idx_k with per-row scales
        write_u64(&mut bytes, ckpt.tokens.len() as u64);
        write_u64(&mut bytes, ckpt.dspark_inj_len as u64);
        for &tok in &ckpt.tokens {
            bytes.extend_from_slice(&tok.to_le_bytes());
        }
        write_u64(&mut bytes, ckpt.raw_kv.len() as u64);
        for v in &ckpt.raw_kv {
            write_u16_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.comp_kv_fp8.len() as u64);
        for v in &ckpt.comp_kv_fp8 {
            write_u8_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.comp_kv_scale.len() as u64);
        for v in &ckpt.comp_kv_scale {
            write_f32_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.idx_k_fp8.len() as u64);
        for v in &ckpt.idx_k_fp8 {
            write_u8_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.idx_k_scale.len() as u64);
        for v in &ckpt.idx_k_scale {
            write_f32_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.comp_rem_ckv.len() as u64);
        for v in &ckpt.comp_rem_ckv {
            write_f32_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.comp_rem_cgate.len() as u64);
        for v in &ckpt.comp_rem_cgate {
            write_f32_vec(&mut bytes, v);
        }
        write_u64(&mut bytes, ckpt.dspark_kv_inj.len() as u64);
        for v in &ckpt.dspark_kv_inj {
            write_u16_vec(&mut bytes, v);
        }
        if !ckpt.media_spans_trailer.is_empty() {
            bytes.extend_from_slice(&ckpt.media_spans_trailer);
        }

        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("airs.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_session_from_file(
        &mut self,
        session_id: &str,
        path: &Path,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        let data = std::fs::read(path)?;
        if data.len() < 32 || &data[0..8] != b"DSV41AIR" {
            return Err(ModelError::Format(format!(
                "Invalid DeepSeek-V4.1 checkpoint header: {}",
                path.display()
            )));
        }
        let mut pos = 8usize;
        let read_u64 = |pos: &mut usize| -> Result<u64, ModelError> {
            if *pos + 8 > data.len() {
                return Err(ModelError::Format("truncated .airs file".to_owned()));
            }
            let v = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(v)
        };
        let read_u8_vec = |pos: &mut usize| -> Result<Vec<u8>, ModelError> {
            let n = read_u64(pos)? as usize;
            if *pos + n > data.len() {
                return Err(ModelError::Format("truncated .airs u8 vec".to_owned()));
            }
            let out = data[*pos..*pos + n].to_vec();
            *pos += n;
            Ok(out)
        };
        let read_u16_vec = |pos: &mut usize| -> Result<Vec<u16>, ModelError> {
            let n = read_u64(pos)? as usize;
            let nb = n * 2;
            if *pos + nb > data.len() {
                return Err(ModelError::Format("truncated .airs u16 vec".to_owned()));
            }
            let mut out = vec![0u16; n];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data[*pos..].as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    nb,
                );
            }
            *pos += nb;
            Ok(out)
        };
        let read_f32_vec = |pos: &mut usize| -> Result<Vec<f32>, ModelError> {
            let n = read_u64(pos)? as usize;
            let nb = n * 4;
            if *pos + nb > data.len() {
                return Err(ModelError::Format("truncated .airs f32 vec".to_owned()));
            }
            let mut out = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data[*pos..].as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    nb,
                );
            }
            *pos += nb;
            Ok(out)
        };

        let ver = read_u64(&mut pos)?;
        if ver != 2 {
            return Err(ModelError::Format(format!("Unsupported .airs version {ver}")));
        }
        let n_tok = read_u64(&mut pos)? as usize;
        let dspark_inj_len = read_u64(&mut pos)? as usize;
        if pos + n_tok * 4 > data.len() {
            return Err(ModelError::Format("truncated .airs tokens".to_owned()));
        }
        let mut tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            tokens.push(u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let n_raw = read_u64(&mut pos)? as usize;
        let mut raw_kv = Vec::with_capacity(n_raw);
        for _ in 0..n_raw {
            raw_kv.push(read_u16_vec(&mut pos)?);
        }
        let n_comp = read_u64(&mut pos)? as usize;
        let mut comp_kv_fp8 = Vec::with_capacity(n_comp);
        for _ in 0..n_comp {
            comp_kv_fp8.push(read_u8_vec(&mut pos)?);
        }
        let n_cs = read_u64(&mut pos)? as usize;
        let mut comp_kv_scale = Vec::with_capacity(n_cs);
        for _ in 0..n_cs {
            comp_kv_scale.push(read_f32_vec(&mut pos)?);
        }
        let n_idx = read_u64(&mut pos)? as usize;
        let mut idx_k_fp8 = Vec::with_capacity(n_idx);
        for _ in 0..n_idx {
            idx_k_fp8.push(read_u8_vec(&mut pos)?);
        }
        let n_is = read_u64(&mut pos)? as usize;
        let mut idx_k_scale = Vec::with_capacity(n_is);
        for _ in 0..n_is {
            idx_k_scale.push(read_f32_vec(&mut pos)?);
        }
        let n_rc = read_u64(&mut pos)? as usize;
        let mut comp_rem_ckv = Vec::with_capacity(n_rc);
        for _ in 0..n_rc {
            comp_rem_ckv.push(read_f32_vec(&mut pos)?);
        }
        let n_rg = read_u64(&mut pos)? as usize;
        let mut comp_rem_cgate = Vec::with_capacity(n_rg);
        for _ in 0..n_rg {
            comp_rem_cgate.push(read_f32_vec(&mut pos)?);
        }
        let n_inj = read_u64(&mut pos)? as usize;
        let mut dspark_kv_inj = Vec::with_capacity(n_inj);
        for _ in 0..n_inj {
            dspark_kv_inj.push(read_u16_vec(&mut pos)?);
        }
        let media_spans_trailer = if pos < data.len() {
            let _ = decode_media_spans_trailer(&data[pos..])
                .map_err(|e| ModelError::Format(e.to_string()))?;
            data[pos..].to_vec()
        } else {
            Vec::new()
        };
        let ckpt = DeepSeekV41Checkpoint {
            tokens,
            dspark_inj_len,
            raw_kv,
            comp_kv_fp8,
            comp_kv_scale,
            idx_k_fp8,
            idx_k_scale,
            comp_rem_ckv,
            comp_rem_cgate,
            dspark_kv_inj,
            media_spans_trailer,
        };
        self.restore_checkpoint(session_id, &ckpt, stream)
    }
}

struct Dsv41Scratch {
    max_t: usize,
    max_out_logits: usize,
    token_ids: DeviceBuffer<i32>,
    pos_ids: DeviceBuffer<i32>,
    x_hc_a: DeviceBuffer<f32>,
    x_hc_b: DeviceBuffer<f32>,
    x_hc_norm: DeviceBuffer<f32>,
    hc_mixes: DeviceBuffer<f32>,
    hc_pre_attn: DeviceBuffer<f32>,
    hc_pre_ffn: DeviceBuffer<f32>,
    hc_post: DeviceBuffer<f32>,
    hc_comb: DeviceBuffer<f32>,
    cur_norm: DeviceBuffer<f32>,
    engram_in: DeviceBuffer<f32>,
    engram_proj: DeviceBuffer<f32>,
    q_a_buf: DeviceBuffer<f32>,
    q_a_norm: DeviceBuffer<f32>,
    q_buf: DeviceBuffer<f32>,
    kv_buf: DeviceBuffer<f32>,
    kv_norm: DeviceBuffer<f32>,
    raw_kv_batch: DeviceBuffer<u16>,
    ckv_buf: DeviceBuffer<f32>,
    cgate_buf: DeviceBuffer<f32>,
    comp_latent: DeviceBuffer<f32>,
    idx_k_tmp: DeviceBuffer<f32>,
    idx_q_buf: DeviceBuffer<f32>,
    idx_w_buf: DeviceBuffer<f32>,
    idx_pos_tmp: DeviceBuffer<i32>,
    idx_scores: DeviceBuffer<f32>,
    idx_cand_scores: DeviceBuffer<f32>,
    idx_cand_mask: DeviceBuffer<u8>,
    idx_sel: DeviceBuffer<i32>,
    idx_score_stride: usize,
    idx_q_tile: usize,
    attn_raw: DeviceBuffer<f32>,
    attn_mid: DeviceBuffer<f32>,
    sub_out: DeviceBuffer<f32>,
    router_logits: DeviceBuffer<f32>,
    top_idx: DeviceBuffer<i32>,
    top_wts: DeviceBuffer<f32>,
    probe_top_idx: DeviceBuffer<i32>,
    probe_top_wts: DeviceBuffer<f32>,
    act_slots: DeviceBuffer<i32>,
    bkt_offs: DeviceBuffer<i32>,
    bkt_assigns: DeviceBuffer<i32>,
    d_n_act: DeviceBuffer<i32>,
    d_miss: DeviceBuffer<i32>,
    work0: DeviceBuffer<f32>,
    work1: DeviceBuffer<f32>,
    moe_out_tmp: DeviceBuffer<f32>,
    dspark_tap: [DeviceBuffer<f32>; DSPARK_TARGET_TAPS],
    logits: DeviceBuffer<f32>,
    argmax_out: DeviceBuffer<i32>,
    d_topk_ids: DeviceBuffer<i32>,
    d_topk_vals: DeviceBuffer<f32>,
    d_pen_ids: DeviceBuffer<u32>,
    d_pen_cnts: DeviceBuffer<u32>,
    h_cur: PinnedHostBuffer<f32>,
    h_cpu_moe: [PinnedHostBuffer<f32>; 2],
    h_sparse_toks: [PinnedHostBuffer<i32>; 2],
    h_sparse_out: [PinnedHostBuffer<f32>; 2],
    h_moe_xfer: PinnedHostBuffer<u32>,
    h_moe_seq: PinnedHostBuffer<u32>,
    moe_seq_counter: u32,
    use_coherent_mailbox: bool,
    h_top_idx: PinnedHostBuffer<i32>,
    h_top_wts: PinnedHostBuffer<f32>,
    h_probe_xfer: PinnedHostBuffer<u32>,
    h_argmax: PinnedHostBuffer<i32>,
    h_topk_ids: PinnedHostBuffer<i32>,
    h_topk_vals: PinnedHostBuffer<f32>,
    h_logits: PinnedHostBuffer<f32>,
    h_pen_ids: PinnedHostBuffer<u32>,
    h_pen_cnts: PinnedHostBuffer<u32>,
    h_token_ids: PinnedHostBuffer<i32>,
    h_pos_ids: PinnedHostBuffer<i32>,
    h_idx_pos_tmp: PinnedHostBuffer<i32>,
    h_engram_in: [PinnedHostBuffer<f32>; 2],
    vram_bytes: usize,
}

impl Dsv41Scratch {
    fn alloc(hp: &DeepSeekV41HyperParams, max_t: usize, max_ctx: usize, vocab_size: usize) -> Result<Self, ModelError> {
        let max_out_logits = 32usize;
        let idx_score_stride = max_ctx.max(64).next_multiple_of(16);
        let cand_src_ratio = hp
            .index_cand_source_layer
            .and_then(|c| hp.compress_ratios.get(c).copied())
            .unwrap_or(1)
            .max(1);
        let idx_cand_stride = (max_ctx / cand_src_ratio)
            .div_ceil(hp.index_cand_block_size.max(1))
            .max(64)
            .next_multiple_of(16);
        let topk_cap = max_t * hp.n_expert_used;
        let probe_topk_cap = (REGIME_B_MAX_T * hp.n_expert_used).max(1);
        let work0_elems = (max_t * hp.n_head * hp.head_dim_safe()).max(max_t * 2 * hp.n_expert_used * hp.n_ff_exp);
        let work1_elems = (max_t * hp.n_head * hp.head_dim_safe()).max(max_t * (2 * hp.n_ff_exp + N_EMBD));
        let topk_max_k = airig_hip::ops::TOPK_LOGITS_MAX_K;

        let token_ids = DeviceBuffer::alloc(max_t)?;
        let pos_ids = DeviceBuffer::alloc(max_t)?;
        let x_hc_a = DeviceBuffer::alloc(max_t * HC_FLAT_DIM)?;
        let x_hc_b = DeviceBuffer::alloc(max_t * HC_FLAT_DIM)?;
        let x_hc_norm = DeviceBuffer::alloc(max_t * HC_FLAT_DIM)?;
        let hc_mixes = DeviceBuffer::alloc(max_t * 24)?;
        let hc_pre_attn = DeviceBuffer::alloc(max_t * HC_COUNT)?;
        let hc_pre_ffn = DeviceBuffer::alloc(max_t * HC_COUNT)?;
        let hc_post = DeviceBuffer::alloc(max_t * HC_COUNT)?;
        let hc_comb = DeviceBuffer::alloc(max_t * 16)?;
        let cur_norm = DeviceBuffer::alloc(max_t * N_EMBD)?;
        let engram_in_elems = (max_t * hp.ple_cols_per_layer().max(1) * hp.ple_head_dim).max(1);
        let engram_in = DeviceBuffer::alloc(engram_in_elems)?;
        let engram_proj = DeviceBuffer::alloc(max_t * (HC_COUNT + 1) * N_EMBD)?;
        let q_a_buf = DeviceBuffer::alloc(max_t * hp.q_lora_rank)?;
        let q_a_norm = DeviceBuffer::alloc(max_t * hp.q_lora_rank)?;
        let q_buf = DeviceBuffer::alloc(max_t * hp.n_head * COMP_DIM)?;
        let kv_buf = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let kv_norm = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let raw_kv_batch = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let ckv_buf = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let cgate_buf = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let comp_latent = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let idx_k_tmp = DeviceBuffer::alloc(max_t * IDX_DIM)?;
        let idx_q_buf = DeviceBuffer::alloc(max_t * IDX_HEADS * IDX_DIM)?;
        let idx_w_buf = DeviceBuffer::alloc(max_t * IDX_HEADS)?;
        let idx_pos_tmp = DeviceBuffer::alloc(max_t)?;
        let max_tile_by_mem =
            ((32 * 1024 * 1024) / (idx_score_stride * 4).max(1)).clamp(8, IDX_QUERY_TILE);
        let idx_q_tile = max_tile_by_mem.min(max_t);
        let idx_scores = DeviceBuffer::alloc(idx_q_tile * idx_score_stride)?;
        let idx_cand_scores = DeviceBuffer::alloc(idx_q_tile * idx_cand_stride)?;
        let idx_cand_mask = DeviceBuffer::alloc(max_t * idx_cand_stride)?;
        let idx_sel = DeviceBuffer::alloc(max_t * IDX_TOP_K)?;
        let attn_raw = DeviceBuffer::alloc(max_t * hp.n_head * COMP_DIM)?;
        let attn_mid = DeviceBuffer::alloc(max_t * hp.attn_out_groups * hp.attn_out_lora_rank)?;
        let sub_out = DeviceBuffer::alloc(max_t * N_EMBD)?;
        let router_logits = DeviceBuffer::alloc(max_t * hp.n_expert)?;
        let top_idx = DeviceBuffer::alloc(topk_cap)?;
        let top_wts = DeviceBuffer::alloc(topk_cap)?;
        let probe_top_idx = DeviceBuffer::alloc(probe_topk_cap)?;
        let probe_top_wts = DeviceBuffer::alloc(probe_topk_cap)?;
        let act_slots = DeviceBuffer::alloc(hp.n_expert + 1)?;
        let bkt_offs = DeviceBuffer::alloc(hp.n_expert + 1)?;
        let bkt_assigns = DeviceBuffer::alloc(topk_cap)?;
        let d_n_act = DeviceBuffer::alloc(1)?;
        let d_miss = DeviceBuffer::alloc(1)?;
        let work0 = DeviceBuffer::alloc(work0_elems)?;
        let work1 = DeviceBuffer::alloc(work1_elems)?;
        let moe_out_tmp = DeviceBuffer::alloc(CPU_MOE_MAX_T * hp.n_expert_used * N_EMBD)?;
        let dspark_tap = [
            DeviceBuffer::alloc(max_t * N_EMBD)?,
            DeviceBuffer::alloc(max_t * N_EMBD)?,
            DeviceBuffer::alloc(max_t * N_EMBD)?,
        ];
        let logits = DeviceBuffer::alloc(max_out_logits * vocab_size)?;
        let argmax_out = DeviceBuffer::alloc(max_out_logits)?;
        let d_topk_ids = DeviceBuffer::alloc(max_out_logits * topk_max_k)?;
        let d_topk_vals = DeviceBuffer::alloc(max_out_logits * topk_max_k)?;
        let d_pen_ids = DeviceBuffer::alloc(max_out_logits * 1024)?;
        let d_pen_cnts = DeviceBuffer::alloc(max_out_logits * 1024)?;

        let vram_bytes = token_ids.byte_len()
            + pos_ids.byte_len()
            + x_hc_a.byte_len()
            + x_hc_b.byte_len()
            + x_hc_norm.byte_len()
            + hc_mixes.byte_len()
            + hc_pre_attn.byte_len()
            + hc_pre_ffn.byte_len()
            + hc_post.byte_len()
            + hc_comb.byte_len()
            + cur_norm.byte_len()
            + engram_in.byte_len()
            + engram_proj.byte_len()
            + q_a_buf.byte_len()
            + q_a_norm.byte_len()
            + q_buf.byte_len()
            + kv_buf.byte_len()
            + kv_norm.byte_len()
            + raw_kv_batch.byte_len()
            + ckv_buf.byte_len()
            + cgate_buf.byte_len()
            + comp_latent.byte_len()
            + idx_k_tmp.byte_len()
            + idx_q_buf.byte_len()
            + idx_w_buf.byte_len()
            + idx_pos_tmp.byte_len()
            + idx_scores.byte_len()
            + idx_cand_scores.byte_len()
            + idx_cand_mask.byte_len()
            + idx_sel.byte_len()
            + attn_raw.byte_len()
            + attn_mid.byte_len()
            + sub_out.byte_len()
            + router_logits.byte_len()
            + top_idx.byte_len()
            + top_wts.byte_len()
            + probe_top_idx.byte_len()
            + probe_top_wts.byte_len()
            + act_slots.byte_len()
            + bkt_offs.byte_len()
            + bkt_assigns.byte_len()
            + d_n_act.byte_len()
            + d_miss.byte_len()
            + work0.byte_len()
            + work1.byte_len()
            + moe_out_tmp.byte_len()
            + dspark_tap.iter().map(|b| b.byte_len()).sum::<usize>()
            + logits.byte_len()
            + argmax_out.byte_len()
            + d_topk_ids.byte_len()
            + d_topk_vals.byte_len()
            + d_pen_ids.byte_len()
            + d_pen_cnts.byte_len();

        let force_event_sync = std::env::var("AIRIG_DSV41_EVENT_SYNC")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mut use_coherent_mailbox = !force_event_sync;
        let h_cur = match if use_coherent_mailbox {
            PinnedHostBuffer::alloc_coherent(max_t * N_EMBD)
        } else {
            PinnedHostBuffer::alloc(max_t * N_EMBD)
        } {
            Ok(b) => b,
            Err(_) => {
                use_coherent_mailbox = false;
                PinnedHostBuffer::alloc(max_t * N_EMBD)?
            }
        };
        let h_moe_xfer = match if use_coherent_mailbox {
            PinnedHostBuffer::alloc_coherent(1 + 2 * topk_cap)
        } else {
            PinnedHostBuffer::alloc(1 + 2 * topk_cap)
        } {
            Ok(b) => b,
            Err(_) => {
                use_coherent_mailbox = false;
                PinnedHostBuffer::alloc(1 + 2 * topk_cap)?
            }
        };
        let mut h_moe_seq = match if use_coherent_mailbox {
            PinnedHostBuffer::alloc_coherent(4)
        } else {
            PinnedHostBuffer::alloc(4)
        } {
            Ok(b) => b,
            Err(_) => {
                use_coherent_mailbox = false;
                PinnedHostBuffer::alloc(4)?
            }
        };
        h_moe_seq.as_mut_slice().fill(0);
        Ok(Self {
            max_t,
            max_out_logits,
            token_ids,
            pos_ids,
            x_hc_a,
            x_hc_b,
            x_hc_norm,
            hc_mixes,
            hc_pre_attn,
            hc_pre_ffn,
            hc_post,
            hc_comb,
            cur_norm,
            engram_in,
            engram_proj,
            q_a_buf,
            q_a_norm,
            q_buf,
            kv_buf,
            kv_norm,
            raw_kv_batch,
            ckv_buf,
            cgate_buf,
            comp_latent,
            idx_k_tmp,
            idx_q_buf,
            idx_w_buf,
            idx_pos_tmp,
            idx_scores,
            idx_cand_scores,
            idx_cand_mask,
            idx_sel,
            idx_score_stride,
            idx_q_tile,
            attn_raw,
            attn_mid,
            sub_out,
            router_logits,
            top_idx,
            top_wts,
            probe_top_idx,
            probe_top_wts,
            act_slots,
            bkt_offs,
            bkt_assigns,
            d_n_act,
            d_miss,
            work0,
            work1,
            moe_out_tmp,
            dspark_tap,
            logits,
            argmax_out,
            d_topk_ids,
            d_topk_vals,
            d_pen_ids,
            d_pen_cnts,
            h_cur,
            h_cpu_moe: [
                PinnedHostBuffer::alloc(CPU_MOE_MAX_T * N_EMBD)?,
                PinnedHostBuffer::alloc(CPU_MOE_MAX_T * N_EMBD)?,
            ],
            h_sparse_toks: [
                PinnedHostBuffer::alloc(max_t)?,
                PinnedHostBuffer::alloc(max_t)?,
            ],
            h_sparse_out: [
                PinnedHostBuffer::alloc(max_t * N_EMBD)?,
                PinnedHostBuffer::alloc(max_t * N_EMBD)?,
            ],
            h_moe_xfer,
            h_moe_seq,
            moe_seq_counter: 0,
            use_coherent_mailbox,
            h_top_idx: PinnedHostBuffer::alloc(topk_cap)?,
            h_top_wts: PinnedHostBuffer::alloc(topk_cap)?,
            h_probe_xfer: PinnedHostBuffer::alloc(1 + 2 * probe_topk_cap)?,
            h_argmax: PinnedHostBuffer::alloc(max_out_logits)?,
            h_topk_ids: PinnedHostBuffer::alloc(max_out_logits * topk_max_k)?,
            h_topk_vals: PinnedHostBuffer::alloc(max_out_logits * topk_max_k)?,
            h_logits: PinnedHostBuffer::alloc(max_out_logits * vocab_size)?,
            h_pen_ids: PinnedHostBuffer::alloc(max_out_logits * 1024)?,
            h_pen_cnts: PinnedHostBuffer::alloc(max_out_logits * 1024)?,
            h_token_ids: PinnedHostBuffer::alloc(max_t.max(1))?,
            h_pos_ids: PinnedHostBuffer::alloc(max_t.max(1))?,
            h_idx_pos_tmp: PinnedHostBuffer::alloc((KV_SRC_COUNT * max_t).max(16))?,
            h_engram_in: [
                PinnedHostBuffer::alloc(engram_in_elems)?,
                PinnedHostBuffer::alloc(engram_in_elems)?,
            ],
            vram_bytes,
        })
    }

    /// Wait for GPU router/metadata coherent PCIe write (`h_moe_seq == expected_seq`) in user space
    /// without ROCclr event-sync ioctl/mutex overhead, falling back to `d2h_ev.synchronize()` after 2 ms.
    #[inline]
    fn wait_moe_xfer_ready(
        &self,
        expected_seq: u32,
        d2h_ev: &HipEvent,
    ) -> Result<(), airig_hip::HipError> {
        use std::sync::atomic::{AtomicU32, Ordering};
        let seq_atomic = unsafe { &*(self.h_moe_seq.as_ptr() as *const AtomicU32) };
        if seq_atomic.load(Ordering::Acquire) == expected_seq {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            if seq_atomic.load(Ordering::Acquire) == expected_seq {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if (spins & 0x3FF) == 0 {
                if t0.elapsed() >= std::time::Duration::from_millis(2) {
                    break;
                }
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        d2h_ev.synchronize()
    }
}

trait Dsv41HpExt {
    fn head_dim_safe(&self) -> usize;
    fn layer_rope_params(&self, il: usize) -> (f32, f32, i32, f32, f32);
}

impl Dsv41HpExt for DeepSeekV41HyperParams {
    #[inline]
    fn head_dim_safe(&self) -> usize {
        self.key_length.max(self.value_length).max(COMP_DIM)
    }

    #[inline]
    fn layer_rope_params(&self, il: usize) -> (f32, f32, i32, f32, f32) {
        if self.compress_ratios.get(il).copied().unwrap_or(0) == 0 {
            (
                self.rope_freq_base,
                1.0,
                self.rope_yarn_orig_ctx as i32,
                self.rope_yarn_beta_fast,
                self.rope_yarn_beta_slow,
            )
        } else {
            (
                self.rope_freq_base_compress,
                self.rope_yarn_scale,
                self.rope_yarn_orig_ctx as i32,
                self.rope_yarn_beta_fast,
                self.rope_yarn_beta_slow,
            )
        }
    }
}

#[derive(Clone, Copy)]
enum HeadOutMode {
    Greedy,
    TopK(usize),
    FullLogits,
}

impl HeadOutMode {
    fn for_single(vocab_size: usize, temperature: f32, top_k: usize, has_grammar: bool) -> Self {
        if has_grammar {
            Self::FullLogits
        } else if temperature <= 0.0 {
            Self::Greedy
        } else {
            let eff_k = if top_k == 0 {
                airig_hip::ops::TOPK_LOGITS_MAX_K.min(vocab_size)
            } else {
                top_k.min(vocab_size)
            };
            if eff_k <= airig_hip::ops::TOPK_LOGITS_MAX_K {
                Self::TopK(eff_k)
            } else {
                Self::FullLogits
            }
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::FullLogits, _) | (_, Self::FullLogits) => Self::FullLogits,
            (Self::TopK(a), Self::TopK(b)) => Self::TopK(a.max(b)),
            (Self::TopK(a), Self::Greedy) | (Self::Greedy, Self::TopK(a)) => Self::TopK(a),
            (Self::Greedy, Self::Greedy) => Self::Greedy,
        }
    }
}

struct Dsv41CalibStats {
    counts: Vec<[u64; 512]>,
    weights: Vec<[f64; 512]>,
    think_weights: Vec<[f64; 512]>,
    think_mask: Vec<bool>,
}

struct BatchSlice {
    session_id: String,
    row_off: usize,
    nt: usize,
    start_pos: usize,
    recr_slot: usize,
}

struct Dsv41SlabWorkspace {
    cap_tokens: usize,
    cap_chunks: usize,
    x_hc: PinnedHostBuffer<u16>,
    pre_ffn: PinnedHostBuffer<f32>,
    ffn_post: PinnedHostBuffer<f32>,
    ffn_comb: PinnedHostBuffer<f32>,
    cur_norm: PinnedHostBuffer<f32>,
    sub_out: PinnedHostBuffer<u16>,
    top_idx: PinnedHostBuffer<i32>,
    top_wts: PinnedHostBuffer<f32>,
    idx_sel: PinnedHostBuffer<i32>,
    dspark_tap: [PinnedHostBuffer<f32>; DSPARK_TARGET_TAPS],
    sparse_toks: Vec<i32>,
    sparse_out: Vec<f32>,
    cand_mask: Vec<Vec<u8>>,
    sparse_h2d_ev: [HipEvent; 2],
}

impl Dsv41SlabWorkspace {
    fn alloc(cap_tokens: usize, cap_chunks: usize, top_k: usize) -> Result<Self, ModelError> {
        let tap_cap = SWA_RING_CAP * N_EMBD;
        Ok(Self {
            cap_tokens,
            cap_chunks,
            x_hc: PinnedHostBuffer::alloc(cap_tokens * HC_FLAT_DIM)?,
            pre_ffn: PinnedHostBuffer::alloc(cap_tokens * HC_COUNT)?,
            ffn_post: PinnedHostBuffer::alloc(cap_tokens * HC_COUNT)?,
            ffn_comb: PinnedHostBuffer::alloc(cap_tokens * 16)?,
            cur_norm: PinnedHostBuffer::alloc(cap_tokens * N_EMBD)?,
            sub_out: PinnedHostBuffer::alloc(cap_tokens * N_EMBD)?,
            top_idx: PinnedHostBuffer::alloc(cap_tokens * top_k)?,
            top_wts: PinnedHostBuffer::alloc(cap_tokens * top_k)?,
            idx_sel: PinnedHostBuffer::alloc(cap_tokens * IDX_TOP_K)?,
            dspark_tap: [
                PinnedHostBuffer::alloc(tap_cap)?,
                PinnedHostBuffer::alloc(tap_cap)?,
                PinnedHostBuffer::alloc(tap_cap)?,
            ],
            sparse_toks: vec![0i32; 512],
            sparse_out: vec![0.0f32; 512 * N_EMBD],
            cand_mask: (0..cap_chunks).map(|_| Vec::new()).collect(),
            sparse_h2d_ev: [
                HipEvent::new_disable_timing()?,
                HipEvent::new_disable_timing()?,
            ],
        })
    }
}

#[inline]
fn dsv41_stage_overlap_enabled() -> bool {
    static VAL: OnceLock<bool> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("AIRIG_STAGE_OVERLAP")
            .ok()
            .map(|s| {
                let t = s.trim();
                !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
            })
            .unwrap_or(true)
    })
}

#[inline]
fn dsv41_stage_threads() -> usize {
    static VAL: OnceLock<usize> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("AIRIG_STAGE_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    })
}

struct AsyncStageShared {
    epoch: AtomicUsize,
    done_epoch: AtomicUsize,
    job_ptr: AtomicUsize,
    job_meta: AtomicUsize,
    shutdown: std::sync::atomic::AtomicBool,
    parked: std::sync::atomic::AtomicBool,
    park_lock: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
}

/// Persistent lock-free spin-then-park background runner pinned to SMT Core 8 (Core 0's sibling)
/// so Regime B DDR5->pinned NT staging + `h2d_stream` + GPU PCIe MoE submission overlaps
/// concurrently with 8-core Zen 4 AVX-512 MoE evaluation and `io_uring` cold NVMe I/O.
struct AsyncStageRunner {
    shared: Arc<AsyncStageShared>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl AsyncStageRunner {
    fn new(pin_cpu: usize) -> Self {
        let shared = Arc::new(AsyncStageShared {
            epoch: AtomicUsize::new(0),
            done_epoch: AtomicUsize::new(0),
            job_ptr: AtomicUsize::new(0),
            job_meta: AtomicUsize::new(0),
            shutdown: std::sync::atomic::AtomicBool::new(false),
            parked: std::sync::atomic::AtomicBool::new(false),
            park_lock: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
        });
        let s = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(format!("airig-stage-{pin_cpu}"))
            .spawn(move || {
                #[cfg(target_os = "linux")]
                unsafe {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    libc::CPU_ZERO(&mut set);
                    libc::CPU_SET(pin_cpu, &mut set);
                    let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                }
                const SPIN_ITERS: usize = 20_000_000;
                let mut seen = 0usize;
                loop {
                    let mut spins = 0usize;
                    let mut cur = s.epoch.load(Ordering::Acquire);
                    while cur == seen && !s.shutdown.load(Ordering::Acquire) {
                        if spins < SPIN_ITERS {
                            std::hint::spin_loop();
                            spins += 1;
                            cur = s.epoch.load(Ordering::Acquire);
                        } else {
                            let guard = s.park_lock.lock().unwrap();
                            s.parked.store(true, Ordering::SeqCst);
                            cur = s.epoch.load(Ordering::SeqCst);
                            if cur == seen && !s.shutdown.load(Ordering::SeqCst) {
                                let _guard = s.cv.wait(guard).unwrap();
                            }
                            s.parked.store(false, Ordering::Relaxed);
                            cur = s.epoch.load(Ordering::Acquire);
                            spins = 0;
                        }
                    }
                    if s.shutdown.load(Ordering::Acquire) && cur == seen {
                        break;
                    }
                    seen = cur;
                    let ptr = s.job_ptr.load(Ordering::Relaxed);
                    let meta = s.job_meta.load(Ordering::Relaxed);
                    if ptr != 0 {
                        let job: &mut (dyn FnMut() + Send) =
                            unsafe { std::mem::transmute((ptr, meta)) };
                        job();
                    }
                    s.done_epoch.store(seen, Ordering::Release);
                }
            })
            .expect("spawn airig-stage worker");
        Self {
            shared,
            handle: Some(handle),
        }
    }

    fn run_scoped<B, F, R>(&self, bg_job: B, fg_job: F) -> R
    where
        B: FnOnce() + Send,
        F: FnOnce() -> R,
    {
        let mut bg_opt = Some(bg_job);
        let mut bg_fn = move || {
            if let Some(f) = bg_opt.take() {
                f();
            }
        };
        let dyn_ref: &mut (dyn FnMut() + Send) = &mut bg_fn;
        let (ptr, meta): (usize, usize) = unsafe { std::mem::transmute(dyn_ref) };
        self.shared.job_ptr.store(ptr, Ordering::Relaxed);
        self.shared.job_meta.store(meta, Ordering::Relaxed);
        let target_epoch = self.shared.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        if self.shared.parked.load(Ordering::SeqCst) {
            let _g = self.shared.park_lock.lock().unwrap();
            self.shared.cv.notify_one();
        }
        struct JoinGuard<'a> {
            shared: &'a AsyncStageShared,
            target_epoch: usize,
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                while self.shared.done_epoch.load(Ordering::Acquire) < self.target_epoch {
                    std::hint::spin_loop();
                }
                self.shared.job_ptr.store(0, Ordering::Relaxed);
                self.shared.job_meta.store(0, Ordering::Relaxed);
            }
        }
        let _guard = JoinGuard {
            shared: &self.shared,
            target_epoch,
        };
        fg_job()
    }
}

impl Drop for AsyncStageRunner {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.park_lock.lock().unwrap();
            self.shared.cv.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct Dsv41GpuTraceRing {
    ev_anchor: HipEvent,
    ev_dspark_start: HipEvent,
    ev_dspark_end: HipEvent,
    ev_layer_start: Vec<HipEvent>,
    ev_attn_end: Vec<HipEvent>,
    ev_moe_res_end: Vec<HipEvent>,
    ev_moe_pci_start: Vec<HipEvent>,
    ev_moe_pci_gu_end: Vec<HipEvent>,
    ev_moe_pci_dn_start: Vec<HipEvent>,
    ev_moe_pci_end: Vec<HipEvent>,
    ev_moe_gpu_end: Vec<HipEvent>,
    ev_head_end: HipEvent,
    has_moe_res: Vec<bool>,
    has_moe_pci: Vec<bool>,
    has_moe_pci_split: Vec<bool>,
    dspark_bytes: u64,
    dspark_flops: u64,
    attn_bytes: Vec<u64>,
    attn_flops: Vec<u64>,
    moe_res_bytes: Vec<u64>,
    moe_res_flops: Vec<u64>,
    moe_pci_gu_bytes: Vec<u64>,
    moe_pci_gu_flops: Vec<u64>,
    moe_pci_bytes: Vec<u64>,
    moe_pci_flops: Vec<u64>,
    head_bytes: u64,
    head_flops: u64,
    armed: bool,
    has_dspark: bool,
    has_layers: bool,
    has_head: bool,
    cpu_anchor_ns: u64,
}

impl Dsv41GpuTraceRing {
    fn new(n_layer: usize) -> Result<Self, HipError> {
        let mut ev_layer_start = Vec::with_capacity(n_layer);
        let mut ev_attn_end = Vec::with_capacity(n_layer);
        let mut ev_moe_res_end = Vec::with_capacity(n_layer);
        let mut ev_moe_pci_start = Vec::with_capacity(n_layer);
        let mut ev_moe_pci_gu_end = Vec::with_capacity(n_layer);
        let mut ev_moe_pci_dn_start = Vec::with_capacity(n_layer);
        let mut ev_moe_pci_end = Vec::with_capacity(n_layer);
        let mut ev_moe_gpu_end = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            ev_layer_start.push(HipEvent::new()?);
            ev_attn_end.push(HipEvent::new()?);
            ev_moe_res_end.push(HipEvent::new()?);
            ev_moe_pci_start.push(HipEvent::new()?);
            ev_moe_pci_gu_end.push(HipEvent::new()?);
            ev_moe_pci_dn_start.push(HipEvent::new()?);
            ev_moe_pci_end.push(HipEvent::new()?);
            ev_moe_gpu_end.push(HipEvent::new()?);
        }
        Ok(Self {
            ev_anchor: HipEvent::new()?,
            ev_dspark_start: HipEvent::new()?,
            ev_dspark_end: HipEvent::new()?,
            ev_layer_start,
            ev_attn_end,
            ev_moe_res_end,
            ev_moe_pci_start,
            ev_moe_pci_gu_end,
            ev_moe_pci_dn_start,
            ev_moe_pci_end,
            ev_moe_gpu_end,
            ev_head_end: HipEvent::new()?,
            has_moe_res: vec![false; n_layer],
            has_moe_pci: vec![false; n_layer],
            has_moe_pci_split: vec![false; n_layer],
            dspark_bytes: 0,
            dspark_flops: 0,
            attn_bytes: vec![0; n_layer],
            attn_flops: vec![0; n_layer],
            moe_res_bytes: vec![0; n_layer],
            moe_res_flops: vec![0; n_layer],
            moe_pci_gu_bytes: vec![0; n_layer],
            moe_pci_gu_flops: vec![0; n_layer],
            moe_pci_bytes: vec![0; n_layer],
            moe_pci_flops: vec![0; n_layer],
            head_bytes: 0,
            head_flops: 0,
            armed: false,
            has_dspark: false,
            has_layers: false,
            has_head: false,
            cpu_anchor_ns: 0,
        })
    }

    #[inline]
    fn arm(&mut self, stream: &HipStream) -> Result<(), HipError> {
        self.cpu_anchor_ns = airig_trace::mono_now_ns();
        self.ev_anchor.record(stream)?;
        self.armed = true;
        self.has_dspark = false;
        self.has_layers = false;
        self.has_head = false;
        self.has_moe_res.fill(false);
        self.has_moe_pci.fill(false);
        self.has_moe_pci_split.fill(false);
        self.dspark_bytes = 0;
        self.dspark_flops = 0;
        self.attn_bytes.fill(0);
        self.attn_flops.fill(0);
        self.moe_res_bytes.fill(0);
        self.moe_res_flops.fill(0);
        self.moe_pci_gu_bytes.fill(0);
        self.moe_pci_gu_flops.fill(0);
        self.moe_pci_bytes.fill(0);
        self.moe_pci_flops.fill(0);
        self.head_bytes = 0;
        self.head_flops = 0;
        Ok(())
    }

    fn harvest(&mut self) {
        self.harvest_with_anchor(None, 0);
    }

    fn harvest_with_anchor(&mut self, ext_anchor: Option<&HipEvent>, ext_base_ns: u64) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let anchor_ev = ext_anchor.unwrap_or(&self.ev_anchor);
        let base_ns = if ext_anchor.is_some() {
            ext_base_ns
        } else {
            self.cpu_anchor_ns
        };
        let to_abs = |ev: &HipEvent| -> Option<u64> {
            let ms = HipEvent::elapsed_ms(anchor_ev, ev).ok()?;
            if ms.is_finite() && ms >= 0.0 {
                Some(base_ns.saturating_add((ms as f64 * 1_000_000.0) as u64))
            } else {
                Some(base_ns)
            }
        };

        if self.has_dspark
            && let (Some(s), Some(e)) = (
                to_abs(&self.ev_dspark_start),
                to_abs(&self.ev_dspark_end),
            )
        {
            airig_trace::record_span_abs_flops(
                airig_trace::TraceLane::GpuCompute,
                "dspark_draft",
                s,
                e,
                None,
                self.dspark_bytes,
                self.dspark_flops,
                1,
            );
        }

        let mut last_moe_end = base_ns;
        if self.has_layers {
            for il in 0..self.ev_layer_start.len() {
                if let (Some(ls), Some(ae), Some(me)) = (
                    to_abs(&self.ev_layer_start[il]),
                    to_abs(&self.ev_attn_end[il]),
                    to_abs(&self.ev_moe_gpu_end[il]),
                ) {
                    airig_trace::record_span_abs_flops(
                        airig_trace::TraceLane::GpuCompute,
                        "mla_swa_indexer_attn",
                        ls,
                        ae,
                        Some(il as u16),
                        self.attn_bytes[il],
                        self.attn_flops[il],
                        1,
                    );
                    if self.has_moe_res[il]
                        && let Some(re) = to_abs(&self.ev_moe_res_end[il])
                    {
                        airig_trace::record_span_abs_flops(
                            airig_trace::TraceLane::GpuCompute,
                            "moe_gpu_resident_shexp",
                            ae,
                            re,
                            Some(il as u16),
                            self.moe_res_bytes[il],
                            self.moe_res_flops[il],
                            1,
                        );
                        if self.has_moe_pci[il] {
                            if self.has_moe_pci_split[il]
                                && let (Some(ps), Some(ge), Some(ds), Some(pe)) = (
                                    to_abs(&self.ev_moe_pci_start[il]),
                                    to_abs(&self.ev_moe_pci_gu_end[il]),
                                    to_abs(&self.ev_moe_pci_dn_start[il]),
                                    to_abs(&self.ev_moe_pci_end[il]),
                                )
                            {
                                let gu_b = self.moe_pci_gu_bytes[il];
                                let gu_f = self.moe_pci_gu_flops[il];
                                let dn_b = self.moe_pci_bytes[il].saturating_sub(gu_b);
                                let dn_f = self.moe_pci_flops[il].saturating_sub(gu_f);
                                airig_trace::record_span_abs_flops(
                                    airig_trace::TraceLane::GpuCompute,
                                    "moe_gpu_pcie_gu",
                                    ps,
                                    ge,
                                    Some(il as u16),
                                    gu_b,
                                    gu_f,
                                    1,
                                );
                                airig_trace::record_span_abs_flops(
                                    airig_trace::TraceLane::GpuCompute,
                                    "moe_gpu_pcie_dn",
                                    ds,
                                    pe,
                                    Some(il as u16),
                                    dn_b,
                                    dn_f,
                                    1,
                                );
                            } else if let (Some(ps), Some(pe)) = (
                                to_abs(&self.ev_moe_pci_start[il]),
                                to_abs(&self.ev_moe_pci_end[il]),
                            ) {
                                airig_trace::record_span_abs_flops(
                                    airig_trace::TraceLane::GpuCompute,
                                    "moe_gpu_pcie_compute",
                                    ps,
                                    pe,
                                    Some(il as u16),
                                    self.moe_pci_bytes[il],
                                    self.moe_pci_flops[il],
                                    1,
                                );
                            }
                        }
                    } else if self.moe_res_bytes[il] > 0 {
                        airig_trace::record_span_abs_flops(
                            airig_trace::TraceLane::GpuCompute,
                            "moe_gpu_banks_shexp",
                            ae,
                            me,
                            Some(il as u16),
                            self.moe_res_bytes[il],
                            self.moe_res_flops[il],
                            1,
                        );
                    }
                    last_moe_end = me;
                }
            }
        }

        if self.has_head
            && let Some(he) = to_abs(&self.ev_head_end)
            && he > last_moe_end
        {
            airig_trace::record_span_abs_flops(
                airig_trace::TraceLane::GpuCompute,
                "lm_head_screen_rescore",
                last_moe_end,
                he,
                None,
                self.head_bytes,
                self.head_flops,
                1,
            );
        }
    }
}

pub struct DeepSeekV41Engine {
    ple_gatherer: Option<Arc<PleGatherer>>,
    engram_prefetch_tx: Option<SyncSender<Vec<u32>>>,
    pub hp: DeepSeekV41HyperParams,
    pub vocab_size: usize,
    pub tokenizer: BpeTokenizer,
    pub vocab_bytes: VocabBytes,
    pub cpu_pool: Arc<PinnedPool>,
    stage_runner: AsyncStageRunner,
    pub hip: Arc<HipContext>,
    pub stream: HipStream,
    d2h_ev: HipEvent,
    probe_ev: HipEvent,
    trace_ring: Dsv41GpuTraceRing,
    trace_ring_b: Dsv41GpuTraceRing,
    router_prefetch_enabled: bool,
    psr_cfg: Dsv41PsrConfig,
    kernels: HipKernels,
    state_pool: Dsv41SessionPool,
    staging: PinnedHostBuffer<u8>,
    scratch: Dsv41Scratch,
    cold_moe: Dsv41ColdMoeGpu,
    _warm_host_regs: Vec<HostRegisteredRegion>,
    slab_ws: Option<Box<Dsv41SlabWorkspace>>,
    radix_cache: Dsv41DiskRadixKvCache,
    base_model_radix_fp: u64,
    last_radix_disk_hit_tokens: usize,
    tok_embd: HybridTensor,
    output_norm: Dsv41Tensor,
    output: HybridTensor,
    screened_head: Option<ScreenedLmHead>,
    layers: Vec<Dsv41TrunkLayer>,
    dspark: Option<DSparkDraftEngine>,
    vision: Option<StreamedVisionEncoder>,
    active_prefill_spans: Vec<(usize, Arc<EncodedImageEmbeddings>)>,
    all_cpu_e2s: Vec<i32>,
    max_chunk_tokens: usize,
    spec_k_default: usize,
    spec_min_p: f32,
    kv_lent_watermark: usize,
    kv_lending_active: bool,
    kv_lent_experts_cap: usize,
    kv_lent_bytes: usize,
    stats: EngineStats,
    pub lora: GpuLoraRegistry,
    identity_vocab: Vec<u32>,
    calib_stats: Option<Box<Dsv41CalibStats>>,
    _gguf: Box<GgufModelSet>,
    _tier_gguf: Option<Box<GgufModelSet>>,
    _engram_gguf: Option<Box<GgufModelSet>>,
}

impl DSparkDraftEngine {
    fn load(
        path: &Path,
        trunk_hp: &DeepSeekV41HyperParams,
        max_t: usize,
        cpu_pool: &PinnedPool,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let gguf = Box::new(GgufModelSet::open(&[path.to_path_buf()])?);
        let dhp = DSparkHyperParams::from_gguf(&gguf, trunk_hp)?;
        let fc_ref = gguf.req_tensor("fc.weight")?;
        let fc_parts = upload_split_cols_3(&fc_ref, staging, stream)?;
        let enc_output_norm =
            Dsv41Tensor::upload_staged(&gguf.req_tensor("enc.output_norm.weight")?, staging, stream)?;
        let output_norm =
            Dsv41Tensor::upload_staged(&gguf.req_tensor("output_norm.weight")?, staging, stream)?;
        let markov_w1 =
            Dsv41Tensor::upload_staged(&gguf.req_tensor("markov_w1.weight")?, staging, stream)?;
        let markov_w2 =
            Dsv41Tensor::upload_staged(&gguf.req_tensor("markov_w2.weight")?, staging, stream)?;
        let conf_proj = if let Some(cr) = gguf.tensor("conf_proj.weight") {
            Some(Dsv41Tensor::upload_staged(&cr, staging, stream)?)
        } else {
            None
        };

        let mut vram_bytes = fc_parts.iter().map(|t| t.byte_len()).sum::<usize>()
            + enc_output_norm.byte_len()
            + output_norm.byte_len()
            + markov_w1.byte_len()
            + markov_w2.byte_len()
            + conf_proj.as_ref().map_or(0, |t| t.byte_len());

        let k_gpu_slots = DSPARK_GPU_EXPERTS_PER_LAYER.min(dhp.n_expert);
        let mut dspark_cold_ranges: Vec<(usize, usize)> = Vec::new();
        let mut layers = Vec::with_capacity(dhp.n_layer);
        for dl in 0..dhp.n_layer {
            let p = format!("blk.{dl}");
            let hc_attn_fn = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_fn.weight"))?, staging, stream)?;
            let hc_attn_scale = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_scale.weight"))?, staging, stream)?;
            let hc_attn_base = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_base.weight"))?, staging, stream)?;
            let attn_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_norm.weight"))?, staging, stream)?;
            let q_a = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a.weight"))?, staging, stream)?;
            let q_a_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a_norm.weight"))?, staging, stream)?;
            let q_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_b.weight"))?, staging, stream)?;
            let kv = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv.weight"))?, staging, stream)?;
            let kv_a_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv_a_norm.weight"))?, staging, stream)?;
            let sinks = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_sinks.weight"))?, staging, stream)?;
            let output_a = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output_a.weight"))?, staging, stream)?;
            let output_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output_b.weight"))?, staging, stream)?;
            let hc_ffn_fn = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_fn.weight"))?, staging, stream)?;
            let hc_ffn_scale = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_scale.weight"))?, staging, stream)?;
            let hc_ffn_base = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_base.weight"))?, staging, stream)?;
            let ffn_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_norm.weight"))?, staging, stream)?;
            let gate_inp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_inp.weight"))?, staging, stream)?;
            let exp_probs_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.exp_probs_b.bias"))?, staging, stream)?;
            let gate_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_shexp.weight"))?, staging, stream)?;
            let up_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_shexp.weight"))?, staging, stream)?;
            let down_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_shexp.weight"))?, staging, stream)?;

            let g_ref = gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
            let u_ref = gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?;
            let d_ref = gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?;
            let gate_exp_stride = dhp.n_ff_exp * g_ref.desc.quant.row_bytes(N_EMBD);
            let up_exp_stride = dhp.n_ff_exp * u_ref.desc.quant.row_bytes(N_EMBD);
            let down_exp_stride = N_EMBD * d_ref.desc.quant.row_bytes(dhp.n_ff_exp);
            let cpu_moe = Dsv41CpuMoeRef::from_trefs(&g_ref, &u_ref, &d_ref);
            let moe_gate = Dsv41Tensor::upload_slice_staged(
                &g_ref,
                dhp.n_ff_exp * k_gpu_slots,
                k_gpu_slots * gate_exp_stride,
                staging,
                stream,
            )?;
            let moe_up = Dsv41Tensor::upload_slice_staged(
                &u_ref,
                dhp.n_ff_exp * k_gpu_slots,
                k_gpu_slots * up_exp_stride,
                staging,
                stream,
            )?;
            let moe_down = Dsv41Tensor::upload_slice_staged(
                &d_ref,
                N_EMBD * k_gpu_slots,
                k_gpu_slots * down_exp_stride,
                staging,
                stream,
            )?;
            if k_gpu_slots < dhp.n_expert {
                // Free VRAM-resident slice from page cache and record cold slice for DDR5 warm-up.
                g_ref.shard.advise_dontneed_range(g_ref.desc.abs_offset, k_gpu_slots * gate_exp_stride);
                u_ref.shard.advise_dontneed_range(u_ref.desc.abs_offset, k_gpu_slots * up_exp_stride);
                d_ref.shard.advise_dontneed_range(d_ref.desc.abs_offset, k_gpu_slots * down_exp_stride);
                dspark_cold_ranges.push((
                    cpu_moe.gate_ptr + k_gpu_slots * gate_exp_stride,
                    (dhp.n_expert - k_gpu_slots) * gate_exp_stride,
                ));
                dspark_cold_ranges.push((
                    cpu_moe.up_ptr + k_gpu_slots * up_exp_stride,
                    (dhp.n_expert - k_gpu_slots) * up_exp_stride,
                ));
                dspark_cold_ranges.push((
                    cpu_moe.down_ptr + k_gpu_slots * down_exp_stride,
                    (dhp.n_expert - k_gpu_slots) * down_exp_stride,
                ));
            } else {
                g_ref.advise_dontneed();
                u_ref.advise_dontneed();
                d_ref.advise_dontneed();
            }

            let mut exp_to_slot_host = vec![-1i32; dhp.n_expert];
            for (slot_idx, slot) in exp_to_slot_host[..k_gpu_slots].iter_mut().enumerate() {
                *slot = slot_idx as i32;
            }
            let mut exp_to_slot = DeviceBuffer::<i32>::alloc(dhp.n_expert)?;
            exp_to_slot.copy_chunk_from_host(0, &exp_to_slot_host, stream)?;
            stream.synchronize()?;

            vram_bytes += hc_attn_fn.byte_len()
                + hc_attn_scale.byte_len()
                + hc_attn_base.byte_len()
                + attn_norm.byte_len()
                + q_a.byte_len()
                + q_a_norm.byte_len()
                + q_b.byte_len()
                + kv.byte_len()
                + kv_a_norm.byte_len()
                + sinks.byte_len()
                + output_a.byte_len()
                + output_b.byte_len()
                + hc_ffn_fn.byte_len()
                + hc_ffn_scale.byte_len()
                + hc_ffn_base.byte_len()
                + ffn_norm.byte_len()
                + gate_inp.byte_len()
                + exp_probs_b.byte_len()
                + gate_shexp.byte_len()
                + up_shexp.byte_len()
                + down_shexp.byte_len()
                + moe_gate.byte_len()
                + moe_up.byte_len()
                + moe_down.byte_len()
                + exp_to_slot.byte_len();

            layers.push(DSparkLayer {
                hc_attn_fn,
                hc_attn_scale,
                hc_attn_base,
                attn_norm,
                q_a,
                q_a_norm,
                q_b,
                kv,
                kv_a_norm,
                sinks,
                output_a,
                output_b,
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm,
                gate_inp,
                exp_probs_b,
                gate_shexp,
                up_shexp,
                down_shexp,
                moe_gate,
                moe_up,
                moe_down,
                gate_exp_stride,
                up_exp_stride,
                down_exp_stride,
                exp_to_slot,
                exp_to_slot_host,
                gpu_slots: k_gpu_slots,
                cpu_moe,
            });
        }

        let mut host_warm_bytes = 0usize;
        if dspark_cold_ranges.is_empty() {
            for sh in &gguf.shards {
                sh.advise_dontneed_all();
            }
        } else if read_mem_total_bytes() >= 48usize * 1024 * 1024 * 1024 {
            host_warm_bytes = dspark_cold_ranges.iter().map(|&(_, len)| len).sum();
            dspark_cold_ranges.sort_unstable_by_key(|&(ptr, _)| ptr);
            let w_addr = dspark_cold_ranges.as_ptr() as usize;
            let n_w = dspark_cold_ranges.len();
            let n_workers = (cpu_pool.num_workers() + 1).min(n_w);
            let chunk_sz = n_w.div_ceil(n_workers);
            cpu_pool.dispatch(n_workers, |wi| {
                let start = wi * chunk_sz;
                let end = (start + chunk_sz).min(n_w);
                for idx in start..end {
                    let (ptr_addr, len) = unsafe { *(w_addr as *const (usize, usize)).add(idx) };
                    let p = ptr_addr as *const u8;
                    let mut off = 0usize;
                    while off < len {
                        let b = unsafe { std::ptr::read_volatile(p.add(off)) };
                        std::hint::black_box(b);
                        off += 4096;
                    }
                    if len > 0 {
                        let b = unsafe { std::ptr::read_volatile(p.add(len - 1)) };
                        std::hint::black_box(b);
                    }
                }
            });
        }

        let bsz = dhp.block_size.max(5);
        // Support fused multi-stream drafting (`b_cnt * bsz <= 12`, e.g. 2x5=10 tokens on mt12).
        let draft_cap = (bsz * 3).max(15);
        let d_draft_tokens = DeviceBuffer::alloc(draft_cap)?;
        let d_draft_pos = DeviceBuffer::alloc(draft_cap)?;
        let h_draft_tokens = PinnedHostBuffer::alloc(draft_cap)?;
        let h_draft_pos = PinnedHostBuffer::alloc(draft_cap)?;
        let d_draft_argmax = DeviceBuffer::alloc(draft_cap)?;
        let h_draft_argmax = PinnedHostBuffer::alloc(draft_cap)?;
        let h_draft_id_prob = PinnedHostBuffer::alloc(2 * draft_cap)?;
        let d_draft_topk_ids = DeviceBuffer::alloc(COUPLED_TOPK_MAX)?;
        let d_draft_topk_vals = DeviceBuffer::alloc(COUPLED_TOPK_MAX)?;
        let h_draft_topk_ids = PinnedHostBuffer::alloc(COUPLED_TOPK_MAX)?;
        let h_draft_topk_vals = PinnedHostBuffer::alloc(COUPLED_TOPK_MAX)?;
        let d_draft_conf = DeviceBuffer::alloc(draft_cap)?;
        let h_draft_conf = PinnedHostBuffer::alloc(draft_cap)?;
        let oasd_enabled =
            std::env::var("AIRIG_DISABLE_OASD").ok().as_deref() != Some("1");
        let oasd_min_p = std::env::var("AIRIG_OASD_MIN_P")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.22);
        let d_inj_pos = DeviceBuffer::alloc(max_t)?;
        let h_inj_pos = PinnedHostBuffer::alloc(max_t.max(8))?;
        let d_inj_acc = DeviceBuffer::alloc(max_t * N_EMBD)?;
        let d_inj_tmp = DeviceBuffer::alloc(max_t * N_EMBD)?;
        let d_inj_norm = DeviceBuffer::alloc(max_t * N_EMBD)?;
        let d_kv_inj_tmp = DeviceBuffer::alloc(max_t * COMP_DIM)?;
        let d_kv_blk = DeviceBuffer::alloc(draft_cap * COMP_DIM)?;
        vram_bytes += d_draft_tokens.byte_len()
            + d_draft_pos.byte_len()
            + d_draft_argmax.byte_len()
            + d_draft_conf.byte_len()
            + d_inj_pos.byte_len()
            + d_inj_acc.byte_len()
            + d_inj_tmp.byte_len()
            + d_inj_norm.byte_len()
            + d_kv_inj_tmp.byte_len()
            + d_kv_blk.byte_len();

        Ok(Self {
            _gguf: gguf,
            dhp,
            fc_parts,
            enc_output_norm,
            output_norm,
            markov_w1,
            markov_w2,
            conf_proj,
            layers,
            d_draft_tokens,
            d_draft_pos,
            h_draft_tokens,
            h_draft_pos,
            d_draft_argmax,
            h_draft_argmax,
            h_draft_id_prob,
            d_draft_topk_ids,
            d_draft_topk_vals,
            h_draft_topk_ids,
            h_draft_topk_vals,
            d_draft_conf,
            h_draft_conf,
            oasd_enabled,
            oasd_min_p,
            trust: OnlineTrustTracker::from_env(0.12),
            d_inj_pos,
            h_inj_pos,
            d_inj_acc,
            d_inj_tmp,
            d_inj_norm,
            d_kv_inj_tmp,
            d_kv_blk,
            vram_bytes,
            host_warm_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn inject_target_features(
        &mut self,
        k: &HipKernels,
        stream: &HipStream,
        tap_row_off: usize,
        n_inj: usize,
        start_pos: usize,
        recr_slot: usize,
        dspark_tap: &[DeviceBuffer<f32>; DSPARK_TARGET_TAPS],
        pool: &mut Dsv41SessionPool,
    ) -> Result<(), ModelError> {
        if n_inj == 0 {
            return Ok(());
        }
        let h_off = if tap_row_off + n_inj <= self.h_inj_pos.as_slice().len() {
            tap_row_off
        } else {
            stream.synchronize()?;
            0
        };
        {
            let h_pos = &mut self.h_inj_pos.as_mut_slice()[h_off..h_off + n_inj];
            for (i, dst) in h_pos.iter_mut().enumerate() {
                *dst = (start_pos + i) as i32;
            }
        }
        self.d_inj_pos
            .copy_chunk_from_host(0, &self.h_inj_pos.as_slice()[h_off..h_off + n_inj], stream)?;

        let p0 = unsafe { dspark_tap[0].as_ptr().add(tap_row_off * N_EMBD) };
        let p1 = unsafe { dspark_tap[1].as_ptr().add(tap_row_off * N_EMBD) };
        let p2 = unsafe { dspark_tap[2].as_ptr().add(tap_row_off * N_EMBD) };
        k.gemm_quant(
            stream,
            self.fc_parts[0].as_u8_ptr(),
            p0,
            self.d_inj_acc.as_mut_ptr(),
            N_EMBD as i32,
            N_EMBD as i32,
            self.fc_parts[0].qt,
            n_inj as u32,
        )?;
        for (pi, src_ptr) in [(1, p1), (2, p2)] {
            k.gemm_quant(
                stream,
                self.fc_parts[pi].as_u8_ptr(),
                src_ptr,
                self.d_inj_tmp.as_mut_ptr(),
                N_EMBD as i32,
                N_EMBD as i32,
                self.fc_parts[pi].qt,
                n_inj as u32,
            )?;
            k.add(
                stream,
                self.d_inj_acc.as_ptr(),
                self.d_inj_tmp.as_ptr(),
                self.d_inj_acc.as_mut_ptr(),
                (n_inj * N_EMBD) as i32,
            )?;
        }

        k.rmsnorm_grouped(
            stream,
            self.d_inj_acc.as_ptr(),
            self.enc_output_norm.as_f32_ptr(),
            self.d_inj_norm.as_mut_ptr(),
            n_inj as u32,
            N_EMBD as i32,
            1,
            self.dhp.rms_norm_eps,
        )?;

        let slot = &mut pool.slots[recr_slot];
        for (dl, layer) in self.layers.iter().enumerate() {
            k.gemm_quant(
                stream,
                layer.kv.as_u8_ptr(),
                self.d_inj_norm.as_ptr(),
                self.d_inj_tmp.as_mut_ptr(),
                COMP_DIM as i32,
                N_EMBD as i32,
                layer.kv.qt,
                n_inj as u32,
            )?;
            k.rmsnorm_grouped(
                stream,
                self.d_inj_tmp.as_ptr(),
                layer.kv_a_norm.as_f32_ptr(),
                self.d_kv_inj_tmp.as_mut_ptr(),
                n_inj as u32,
                COMP_DIM as i32,
                1,
                self.dhp.rms_norm_eps,
            )?;
            k.dsv41_rope_tail(
                stream,
                self.d_kv_inj_tmp.as_mut_ptr(),
                self.d_inj_pos.as_ptr(),
                1,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                false,
                n_inj as i32,
            )?;
            k.dsv41_store_kv_fp16(
                stream,
                self.d_kv_inj_tmp.as_ptr(),
                slot.dspark_kv_inj[dl].as_mut_ptr(),
                start_pos as i32,
                COMP_DIM as i32,
                SWA_RING_MASK,
                n_inj as i32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_tokens(
        &mut self,
        session_id: &str,
        anchor_tok: u32,
        anchor_pos: usize,
        k_budget: usize,
        spec_min_p: f32,
        offload_trunk: bool,
        sampling: Option<&SamplingParams>,
        tok_embd: &HybridTensor,
        output: &HybridTensor,
        mut screened_head: Option<&mut ScreenedLmHead>,
        vocab_size: usize,
        tokenizer: &BpeTokenizer,
        cpu_pool: &PinnedPool,
        pool: &Dsv41SessionPool,
        scratch: &mut Dsv41Scratch,
        k: &HipKernels,
        d2h_ev: &HipEvent,
        stream: &HipStream,
    ) -> Result<(Vec<u32>, Option<Vec<TopKDist>>, Vec<f32>), ModelError> {
        let bsz = self.dhp.block_size.max(5);
        let k_req = k_budget.min(bsz);
        if k_req == 0 {
            return Ok((Vec::new(), None, Vec::new()));
        }
        let recr_slot = pool
            .get_session(session_id)
            .ok_or_else(|| ModelError::Format(format!("Session not found: {session_id}")))?
            .recr_slot;
        let slot = &pool.slots[recr_slot];

        {
            let noise_i = self.dhp.noise_token_id as i32;
            let h_toks = &mut self.h_draft_tokens.as_mut_slice()[..bsz];
            let h_pos = &mut self.h_draft_pos.as_mut_slice()[..bsz];
            h_toks.fill(noise_i);
            h_toks[0] = anchor_tok as i32;
            for i in 0..bsz {
                h_pos[i] = (anchor_pos + i) as i32;
            }
        }
        self.d_draft_tokens
            .copy_chunk_from_host(0, &self.h_draft_tokens.as_slice()[..bsz], stream)?;
        self.d_draft_pos
            .copy_chunk_from_host(0, &self.h_draft_pos.as_slice()[..bsz], stream)?;

        let nt_i = bsz as i32;
        let nt_u = bsz as u32;
        let n_embd_i = N_EMBD as i32;

        k.embed_gather(
            stream,
            tok_embd.as_u8_ptr(),
            self.d_draft_tokens.as_ptr(),
            scratch.cur_norm.as_mut_ptr(),
            n_embd_i,
            tok_embd.qt,
            nt_i,
        )?;
        k.repeat_hc(
            stream,
            scratch.cur_norm.as_ptr(),
            scratch.x_hc_a.as_mut_ptr(),
            n_embd_i,
            HC_COUNT as i32,
            nt_i,
        )?;

        let mut use_a = true;
        let mut has_prev = false;
        let kq_scale = (COMP_DIM as f32).sqrt().recip();

        for (dl, layer) in self.layers.iter().enumerate() {
            let (cur_hc, next_hc) = if use_a {
                (scratch.x_hc_a.as_ptr(), scratch.x_hc_b.as_mut_ptr())
            } else {
                (scratch.x_hc_b.as_ptr(), scratch.x_hc_a.as_mut_ptr())
            };
            if dl == 0 {
                k.rmsnorm_noweight(
                    stream,
                    cur_hc,
                    scratch.x_hc_norm.as_mut_ptr(),
                    nt_i,
                    HC_FLAT_DIM as i32,
                    self.dhp.rms_norm_eps,
                )?;
            }
            gemm_f32_exact(
                k,
                stream,
                &layer.hc_attn_fn,
                scratch.x_hc_norm.as_ptr(),
                scratch.hc_mixes.as_mut_ptr(),
                24,
                HC_FLAT_DIM as i32,
                nt_u,
            )?;
            k.dsv41_hc_sinkhorn(
                stream,
                scratch.hc_mixes.as_ptr(),
                layer.hc_attn_scale.as_f32_ptr(),
                layer.hc_attn_base.as_f32_ptr(),
                scratch.hc_pre_attn.as_mut_ptr(),
                scratch.hc_post.as_mut_ptr(),
                scratch.hc_comb.as_mut_ptr(),
                self.dhp.hc_eps,
                self.dhp.hc_sinkhorn_iters as i32,
                nt_i,
            )?;
            let pre_prev = if has_prev {
                scratch.hc_pre_ffn.as_ptr()
            } else {
                std::ptr::null()
            };
            k.dsv41_hc_apply_pre(
                stream,
                cur_hc,
                pre_prev,
                layer.attn_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;

            // Attention (fuse q_a + kv reading cur_norm once when nt <= 12)
            if nt_u <= 12 && layer.q_a.qt == layer.kv.qt {
                k.gemm_quant_dual(
                    stream,
                    layer.q_a.as_u8_ptr(),
                    scratch.q_a_buf.as_mut_ptr(),
                    self.dhp.q_lora_rank as i32,
                    layer.q_a.qt,
                    layer.kv.as_u8_ptr(),
                    scratch.kv_buf.as_mut_ptr(),
                    COMP_DIM as i32,
                    layer.kv.qt,
                    scratch.cur_norm.as_ptr(),
                    n_embd_i,
                    nt_u,
                )?;
            } else {
                k.gemm_quant(
                    stream,
                    layer.q_a.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.q_a_buf.as_mut_ptr(),
                    self.dhp.q_lora_rank as i32,
                    n_embd_i,
                    layer.q_a.qt,
                    nt_u,
                )?;
                k.gemm_quant(
                    stream,
                    layer.kv.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.kv_buf.as_mut_ptr(),
                    COMP_DIM as i32,
                    n_embd_i,
                    layer.kv.qt,
                    nt_u,
                )?;
            }
            k.rmsnorm_grouped(
                stream,
                scratch.q_a_buf.as_ptr(),
                layer.q_a_norm.as_f32_ptr(),
                scratch.q_a_norm.as_mut_ptr(),
                nt_u,
                self.dhp.q_lora_rank as i32,
                1,
                self.dhp.rms_norm_eps,
            )?;
            k.gemm_quant(
                stream,
                layer.q_b.as_u8_ptr(),
                scratch.q_a_norm.as_ptr(),
                scratch.q_buf.as_mut_ptr(),
                (self.dhp.n_head * COMP_DIM) as i32,
                self.dhp.q_lora_rank as i32,
                layer.q_b.qt,
                nt_u,
            )?;
            k.dsv41_rope_tail(
                stream,
                scratch.q_buf.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                self.dhp.n_head as i32,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                false,
                nt_i,
            )?;

            k.rmsnorm_grouped(
                stream,
                scratch.kv_buf.as_ptr(),
                layer.kv_a_norm.as_f32_ptr(),
                scratch.kv_norm.as_mut_ptr(),
                nt_u,
                COMP_DIM as i32,
                1,
                self.dhp.rms_norm_eps,
            )?;
            k.dsv41_rope_tail(
                stream,
                scratch.kv_norm.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                1,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                false,
                nt_i,
            )?;
            k.dsv41_store_kv_fp16(
                stream,
                scratch.kv_norm.as_ptr(),
                self.d_kv_blk.as_mut_ptr(),
                0,
                COMP_DIM as i32,
                0,
                nt_i,
            )?;

            k.dsv41_mla_attn_512(
                stream,
                scratch.q_buf.as_ptr(),
                slot.dspark_kv_inj[dl].as_ptr(),
                self.d_kv_blk.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                layer.sinks.as_f32_ptr(),
                scratch.attn_raw.as_mut_ptr(),
                self.dhp.n_head as i32,
                SWA_RING_CAP as i32,
                anchor_pos as i32,
                self.dhp.sliding_window as i32,
                0,
                0,
                kq_scale,
                true,
                nt_i,
            )?;
            k.dsv41_rope_tail(
                stream,
                scratch.attn_raw.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                self.dhp.n_head as i32,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                true,
                nt_i,
            )?;
            let oa_in_dim = (self.dhp.n_head / self.dhp.attn_out_groups) * COMP_DIM;
            let rb_oa = layer.output_a.qt.row_bytes(oa_in_dim);
            let hs_oa = self.dhp.attn_out_lora_rank * rb_oa;
            k.batched_head_gemm_quant(
                stream,
                layer.output_a.as_u8_ptr(),
                scratch.attn_raw.as_ptr(),
                scratch.attn_mid.as_mut_ptr(),
                nt_i,
                self.dhp.attn_out_groups as i32,
                self.dhp.attn_out_lora_rank as i32,
                oa_in_dim as i32,
                hs_oa,
                rb_oa,
                layer.output_a.qt,
            )?;
            k.gemm_quant(
                stream,
                layer.output_b.as_u8_ptr(),
                scratch.attn_mid.as_ptr(),
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                (self.dhp.attn_out_groups * self.dhp.attn_out_lora_rank) as i32,
                layer.output_b.qt,
                nt_u,
            )?;
            k.mhc_post_combine_rmsnorm_noweight(
                stream,
                scratch.sub_out.as_ptr(),
                cur_hc,
                scratch.hc_post.as_ptr(),
                scratch.hc_comb.as_ptr(),
                next_hc,
                scratch.x_hc_norm.as_mut_ptr(),
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;
            use_a = !use_a;

            // FFN (`x_hc_norm` was fused into `mhc_post_combine_rmsnorm_noweight` above)
            let (cur_hc, next_hc) = if use_a {
                (scratch.x_hc_a.as_ptr(), scratch.x_hc_b.as_mut_ptr())
            } else {
                (scratch.x_hc_b.as_ptr(), scratch.x_hc_a.as_mut_ptr())
            };
            gemm_f32_exact(
                k,
                stream,
                &layer.hc_ffn_fn,
                scratch.x_hc_norm.as_ptr(),
                scratch.hc_mixes.as_mut_ptr(),
                24,
                HC_FLAT_DIM as i32,
                nt_u,
            )?;
            k.dsv41_hc_sinkhorn(
                stream,
                scratch.hc_mixes.as_ptr(),
                layer.hc_ffn_scale.as_f32_ptr(),
                layer.hc_ffn_base.as_f32_ptr(),
                scratch.hc_pre_ffn.as_mut_ptr(),
                scratch.hc_post.as_mut_ptr(),
                scratch.hc_comb.as_mut_ptr(),
                self.dhp.hc_eps,
                self.dhp.hc_sinkhorn_iters as i32,
                nt_i,
            )?;
            let topk_len = bsz * self.dhp.n_expert_used;
            let cur_len = bsz * N_EMBD;
            let all_gpu = layer.gpu_slots >= self.dhp.n_expert;
            let can_fuse_dspark =
                bsz <= 16 && self.dhp.n_expert <= 512 && self.dhp.n_expert_used <= 16;
            let host_cur_ptr = if !all_gpu && can_fuse_dspark {
                scratch.h_cur.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            k.dsv41_hc_apply_pre_dual(
                stream,
                cur_hc,
                scratch.hc_pre_attn.as_ptr(),
                layer.ffn_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                host_cur_ptr,
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;

            // 100%-GPU MoE (`128` MXFP4 experts, `top_k = 3`, `sqrtsoftplus`) + shared expert
            gemm_f32_exact(
                k,
                stream,
                &layer.gate_inp,
                scratch.cur_norm.as_ptr(),
                scratch.router_logits.as_mut_ptr(),
                self.dhp.n_expert as i32,
                n_embd_i,
                nt_u,
            )?;
            if can_fuse_dspark {
                let out_u32 = if all_gpu {
                    std::ptr::null_mut()
                } else {
                    scratch.h_moe_xfer.as_mut_ptr()
                };
                k.moe_topk_sqrtsoftplus_buckets_pack(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    layer.exp_to_slot.as_ptr(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    out_u32,
                    self.dhp.n_expert as i32,
                    self.dhp.n_expert_used as i32,
                    self.dhp.expert_weights_norm,
                    self.dhp.expert_weights_scale,
                    nt_i,
                )?;
                if !all_gpu {
                    d2h_ev.record(stream)?;
                }
            } else {
                k.moe_topk_sqrtsoftplus_bias(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    nt_i,
                    self.dhp.n_expert as i32,
                    self.dhp.n_expert_used as i32,
                    self.dhp.expert_weights_norm,
                    self.dhp.expert_weights_scale,
                )?;
                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    layer.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    self.dhp.n_expert as i32,
                )?;
                if !all_gpu {
                    scratch.cur_norm.copy_slice_to_host(
                        0,
                        &mut scratch.h_cur.as_mut_slice()[..cur_len],
                        stream,
                    )?;
                    k.moe_pack_meta_d2h(
                        stream,
                        scratch.d_miss.as_ptr(),
                        scratch.top_idx.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.h_moe_xfer.as_mut_ptr(),
                        topk_len as i32,
                    )?;
                    d2h_ev.record(stream)?;
                }
            }
            let max_buckets = layer.gpu_slots.min(topk_len).max(1) as u32;
            let clamp_exp = *self.dhp.swiglu_clamp_exp.get(dl).unwrap_or(&10.0);
            let clamp_sh = *self.dhp.swiglu_clamp_shexp.get(dl).unwrap_or(&10.0);
            k.moe_gate_up_bucketed_clamped(
                stream,
                layer.moe_gate.as_u8_ptr(),
                layer.gate_exp_stride,
                layer.moe_up.as_u8_ptr(),
                layer.up_exp_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                scratch.cur_norm.as_ptr(),
                scratch.work0.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_ff_exp as i32,
                self.dhp.n_expert_used as i32,
                layer.moe_gate.qt,
                layer.moe_up.qt,
                max_buckets,
                i32::MAX,
                clamp_exp,
            )?;
            k.moe_down_bucketed_write(
                stream,
                layer.moe_down.as_u8_ptr(),
                layer.down_exp_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                scratch.top_wts.as_ptr(),
                scratch.work0.as_ptr(),
                scratch.moe_out_tmp.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_ff_exp as i32,
                layer.moe_down.qt,
                max_buckets,
            )?;
            k.moe_reduce_topk(
                stream,
                scratch.moe_out_tmp.as_ptr(),
                scratch.top_idx.as_ptr(),
                layer.exp_to_slot.as_ptr(),
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_expert_used as i32,
                nt_u,
            )?;
            let sh_g = scratch.work1.as_mut_ptr();
            let sh_u = unsafe { sh_g.add(bsz * self.dhp.n_ff_exp) };
            let sh_o = unsafe { sh_u.add(bsz * self.dhp.n_ff_exp) };
            run_clamped_shexp_add(
                k,
                stream,
                &layer.gate_shexp,
                &layer.up_shexp,
                &layer.down_shexp,
                &scratch.cur_norm,
                sh_g,
                sh_u,
                sh_o,
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                nt_i,
                clamp_sh,
                None,
            )?;
            if !all_gpu {
                d2h_ev.synchronize()?;
                let h_u32 = scratch.h_moe_xfer.as_slice();
                let miss_count = (h_u32[0] as i32).max(0) as usize;
                if miss_count > 0 {
                    let h_top_idx = unsafe {
                        std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                    };
                    let h_top_wts = unsafe {
                        std::slice::from_raw_parts(
                            h_u32[1 + topk_len..].as_ptr() as *const f32,
                            topk_len,
                        )
                    };
                    let n_eval = moe_ffn_cpu_missed_ext_clamped(
                        &scratch.h_cur.as_slice()[..cur_len],
                        h_top_idx,
                        h_top_wts,
                        &layer.exp_to_slot_host,
                        bsz,
                        self.dhp.n_expert_used,
                        layer.cpu_moe.qt_gate,
                        layer.cpu_moe.gate_slice(),
                        layer.cpu_moe.qt_up,
                        layer.cpu_moe.up_slice(),
                        layer.cpu_moe.qt_down,
                        layer.cpu_moe.down_slice(),
                        N_EMBD,
                        self.dhp.n_ff_exp,
                        cpu_pool,
                        &mut scratch.h_cpu_moe[dl & 1].as_mut_slice()[..cur_len],
                        None,
                        None,
                        clamp_exp,
                    );
                    if n_eval > 0 {
                        k.add(
                            stream,
                            scratch.sub_out.as_ptr(),
                            scratch.h_cpu_moe[dl & 1].as_ptr(),
                            scratch.sub_out.as_mut_ptr(),
                            cur_len as i32,
                        )?;
                    }
                }
            }
            if dl + 1 < self.layers.len() {
                k.mhc_post_combine_rmsnorm_noweight(
                    stream,
                    scratch.sub_out.as_ptr(),
                    cur_hc,
                    scratch.hc_post.as_ptr(),
                    scratch.hc_comb.as_ptr(),
                    next_hc,
                    scratch.x_hc_norm.as_mut_ptr(),
                    n_embd_i,
                    self.dhp.rms_norm_eps,
                    nt_i,
                )?;
            } else {
                k.mhc_post_combine(
                    stream,
                    scratch.sub_out.as_ptr(),
                    cur_hc,
                    scratch.hc_post.as_ptr(),
                    scratch.hc_comb.as_ptr(),
                    next_hc,
                    n_embd_i,
                    nt_i,
                )?;
            }
            use_a = !use_a;
            has_prev = true;
        }

        // With `dflash.sample_from_anchor = 1`, slot `0..k_req` predicts draft tokens `[d_1..=d_{k_req}]`.
        let final_hc = if use_a {
            scratch.x_hc_a.as_ptr()
        } else {
            scratch.x_hc_b.as_ptr()
        };
        let slot_off = usize::from(!self.dhp.sample_from_anchor);
        let x_hc_slice = unsafe { final_hc.add(slot_off * HC_FLAT_DIM) };
        let pre_slice = unsafe { scratch.hc_pre_ffn.as_ptr().add(slot_off * HC_COUNT) };
        let draft_out_cnt = k_req.min(bsz.saturating_sub(slot_off));
        if draft_out_cnt == 0 {
            return Ok((Vec::new(), None, Vec::new()));
        }
        k.dsv41_hc_apply_pre(
            stream,
            x_hc_slice,
            pre_slice,
            self.output_norm.as_f32_ptr(),
            scratch.cur_norm.as_mut_ptr(),
            n_embd_i,
            self.dhp.rms_norm_eps,
            draft_out_cnt as i32,
        )?;

        // Coupled Top-K Stochastic Drafting (`temp > 0`): sample `d_s ~ Q_s` from exact top-K
        // rescored logits (with Markov bigram conditioned on coupled `d_{s-1}`) and return `Q_0..Q_{k-1}`
        // for exact bottom-up Block / Traversal Verification (`arXiv 2505.12398`).
        let has_conf_proj = self.conf_proj.is_some() && spec_min_p > 0.0;
        if let Some(sp) = sampling.filter(|s| s.temperature > 0.0)
            && !has_conf_proj
            && let Some(sh) = screened_head.as_deref_mut()
            && draft_out_cnt <= airig_hip::ops::HEAD_SCREEN_MAX_NT
        {
            let x_base = scratch.cur_norm.as_ptr();
            sh.screen(k, stream, x_base, scratch.logits.as_mut_ptr(), draft_out_cnt)?;
            let rb = output.qt.row_bytes(N_EMBD);
            let w1_ptr = self.markov_w1.as_u8_ptr();
            let w2_ptr = self.markov_w2.as_u8_ptr();
            let mrank_i = self.dhp.markov_rank as i32;
            let k_top = if sp.top_k == 0 {
                COUPLED_TOPK_MAX
            } else {
                sp.top_k.min(COUPLED_TOPK_MAX)
            };
            let oasd_active = offload_trunk && self.oasd_enabled && self.oasd_min_p > 0.0;
            let mut drafts = Vec::with_capacity(draft_out_cnt);
            let mut dists = Vec::with_capacity(draft_out_cnt);
            let mut draft_probs = Vec::with_capacity(draft_out_cnt);
            let mut prev_tok = anchor_tok;
            let mut cum_prob = 1.0f32;
            let mut cum_surv = 1.0f32;

            for s in 0..draft_out_cnt {
                let logits_s = unsafe { scratch.logits.as_mut_ptr().add(s * vocab_size) };
                let x_s = unsafe { x_base.add(s * N_EMBD) };
                let hot_s = unsafe {
                    sh.d_hot_rows
                        .as_mut_ptr()
                        .add(s * airig_hip::ops::HEAD_SCREEN_CANDIDATES)
                };
                let res_s = unsafe {
                    sh.d_rescored
                        .as_mut_ptr()
                        .add(s * airig_hip::ops::HEAD_SCREEN_CANDIDATES)
                };
                k.dsv41_markov_add_bf16(
                    stream,
                    w1_ptr,
                    w2_ptr,
                    std::ptr::null(),
                    prev_tok as i32,
                    logits_s,
                    vocab_size as i32,
                    mrank_i,
                )?;
                k.head_pick_top4x128(stream, logits_s, hot_s, vocab_size as i32, 1)?;
                k.head_rescore_rows(
                    stream,
                    output.as_u8_ptr(),
                    x_s,
                    hot_s,
                    res_s,
                    std::ptr::null_mut(),
                    w1_ptr,
                    w2_ptr,
                    std::ptr::null(),
                    prev_tok as i32,
                    vocab_size as i32,
                    N_EMBD as i32,
                    rb,
                    output.qt,
                    mrank_i,
                    1,
                )?;
                k.head_topk_512(
                    stream,
                    hot_s,
                    res_s,
                    std::ptr::null(),
                    self.d_draft_topk_ids.as_mut_ptr(),
                    self.d_draft_topk_vals.as_mut_ptr(),
                    vocab_size as i32,
                    k_top as i32,
                    1,
                )?;
                self.d_draft_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.h_draft_topk_ids.as_mut_slice()[..k_top],
                    stream,
                )?;
                self.d_draft_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.h_draft_topk_vals.as_mut_slice()[..k_top],
                    stream,
                )?;
                stream.synchronize()?;

                let q_dist = TopKDist::from_topk_logits(
                    &self.h_draft_topk_ids.as_slice()[..k_top],
                    &self.h_draft_topk_vals.as_slice()[..k_top],
                    sp,
                    tokenizer.eos_token_id,
                );
                let p_top1 = q_dist.top1_prob();
                cum_prob *= p_top1;
                let (trust_ok, next_surv) = self.trust.check_step(s, p_top1, cum_surv);
                cum_surv = next_surv;
                if oasd_active && s >= 1 {
                    let (step_thr, cum_thr) = if s >= 4 {
                        (0.48f32.max(self.oasd_min_p), 0.28f32.max(self.oasd_min_p * 0.65))
                    } else {
                        (self.oasd_min_p, self.oasd_min_p * 0.65)
                    };
                    if p_top1 < step_thr || cum_prob < cum_thr || !trust_ok {
                        let pruned = (k_req.saturating_sub(s)) as u64;
                        airig_trace::with_active_collector(|c| {
                            c.speculative.drafts_pruned_oasd =
                                c.speculative.drafts_pruned_oasd.saturating_add(pruned);
                        });
                        break;
                    }
                }
                let (d_tok, _) = q_dist.sample(next_u01());
                if tokenizer.is_eos(d_tok) {
                    break;
                }
                drafts.push(d_tok);
                dists.push(q_dist);
                draft_probs.push(p_top1);
                prev_tok = d_tok;
            }
            if drafts.len() >= 5 {
                airig_trace::with_active_collector(|c| {
                    c.speculative.d5_unlocked = c.speculative.d5_unlocked.saturating_add(1);
                });
            }
            return Ok((drafts, Some(dists), draft_probs));
        }

        let mut used_id_prob = false;
        if let Some(sh) = screened_head
            && draft_out_cnt <= airig_hip::ops::HEAD_SCREEN_MAX_NT
        {
            used_id_prob = true;
            let x_base = scratch.cur_norm.as_ptr();
            sh.screen(k, stream, x_base, scratch.logits.as_mut_ptr(), draft_out_cnt)?;
            let rb = output.qt.row_bytes(N_EMBD);
            let w1_ptr = self.markov_w1.as_u8_ptr();
            let w2_ptr = self.markov_w2.as_u8_ptr();
            let mrank_i = self.dhp.markov_rank as i32;
            for s in 0..draft_out_cnt {
                let (d_prev_ptr, prev_imm) = if s == 0 {
                    (std::ptr::null(), anchor_tok as i32)
                } else {
                    (unsafe { self.d_draft_argmax.as_ptr().add(s - 1) }, 0i32)
                };
                let logits_s = unsafe { scratch.logits.as_mut_ptr().add(s * vocab_size) };
                let x_s = unsafe { x_base.add(s * N_EMBD) };
                let hot_s = unsafe { sh.d_hot_rows.as_mut_ptr().add(s * airig_hip::ops::HEAD_SCREEN_CANDIDATES) };
                let res_s = unsafe { sh.d_rescored.as_mut_ptr().add(s * airig_hip::ops::HEAD_SCREEN_CANDIDATES) };
                k.dsv41_markov_add_bf16(
                    stream,
                    w1_ptr,
                    w2_ptr,
                    d_prev_ptr,
                    prev_imm,
                    logits_s,
                    vocab_size as i32,
                    mrank_i,
                )?;
                k.head_pick_top4x128(stream, logits_s, hot_s, vocab_size as i32, 1)?;
                k.head_rescore_rows(
                    stream,
                    output.as_u8_ptr(),
                    x_s,
                    hot_s,
                    res_s,
                    std::ptr::null_mut(),
                    w1_ptr,
                    w2_ptr,
                    d_prev_ptr,
                    prev_imm,
                    vocab_size as i32,
                    N_EMBD as i32,
                    rb,
                    output.qt,
                    mrank_i,
                    1,
                )?;
                k.head_argmax_512(
                    stream,
                    hot_s,
                    res_s,
                    std::ptr::null(),
                    unsafe { self.d_draft_argmax.as_mut_ptr().add(s) },
                    unsafe { self.h_draft_id_prob.as_mut_ptr().add(2 * s) },
                    vocab_size as i32,
                    1,
                )?;
                if spec_min_p > 0.0
                    && let Some(ref cp) = self.conf_proj
                {
                    k.dsv41_dspark_conf(
                        stream,
                        x_s,
                        w1_ptr,
                        d_prev_ptr,
                        prev_imm,
                        cp.as_f32_ptr(),
                        unsafe { self.d_draft_conf.as_mut_ptr().add(s) },
                        n_embd_i,
                        mrank_i,
                        vocab_size as i32,
                    )?;
                }
            }
        } else {
            k.gemm_quant(
                stream,
                output.as_u8_ptr(),
                scratch.cur_norm.as_ptr(),
                scratch.logits.as_mut_ptr(),
                output.ne1 as i32,
                output.ne0 as i32,
                output.qt,
                draft_out_cnt as u32,
            )?;

            for s in 0..draft_out_cnt {
                let (d_prev_ptr, prev_imm) = if s == 0 {
                    (std::ptr::null(), anchor_tok as i32)
                } else {
                    (unsafe { self.d_draft_argmax.as_ptr().add(s - 1) }, 0i32)
                };
                k.dsv41_markov_add_bf16(
                    stream,
                    self.markov_w1.as_u8_ptr(),
                    self.markov_w2.as_u8_ptr(),
                    d_prev_ptr,
                    prev_imm,
                    unsafe { scratch.logits.as_mut_ptr().add(s * vocab_size) },
                    vocab_size as i32,
                    self.dhp.markov_rank as i32,
                )?;
                if spec_min_p > 0.0
                    && let Some(ref cp) = self.conf_proj
                {
                    k.dsv41_dspark_conf(
                        stream,
                        unsafe { scratch.cur_norm.as_ptr().add(s * N_EMBD) },
                        self.markov_w1.as_u8_ptr(),
                        d_prev_ptr,
                        prev_imm,
                        cp.as_f32_ptr(),
                        unsafe { self.d_draft_conf.as_mut_ptr().add(s) },
                        n_embd_i,
                        self.dhp.markov_rank as i32,
                        vocab_size as i32,
                    )?;
                }
                k.argmax_batch(
                    stream,
                    unsafe { scratch.logits.as_ptr().add(s * vocab_size) },
                    unsafe { self.d_draft_argmax.as_mut_ptr().add(s) },
                    vocab_size as i32,
                    1,
                )?;
            }
        }

        if !used_id_prob {
            self.d_draft_argmax.copy_slice_to_host(
                0,
                &mut self.h_draft_argmax.as_mut_slice()[..draft_out_cnt],
                stream,
            )?;
        }
        let use_conf = self.conf_proj.is_some() && spec_min_p > 0.0;
        if use_conf {
            self.d_draft_conf.copy_slice_to_host(
                0,
                &mut self.h_draft_conf.as_mut_slice()[..draft_out_cnt],
                stream,
            )?;
        }
        stream.synchronize()?;

        let mut drafts = Vec::with_capacity(draft_out_cnt);
        let mut draft_probs = Vec::with_capacity(draft_out_cnt);
        let argmax_sl = &self.h_draft_argmax.as_slice()[..draft_out_cnt];
        let id_prob_sl = &self.h_draft_id_prob.as_slice()[..2 * draft_out_cnt];
        let conf_sl = &self.h_draft_conf.as_slice()[..draft_out_cnt];
        let oasd_active =
            used_id_prob && !use_conf && offload_trunk && self.oasd_enabled && self.oasd_min_p > 0.0;
        let mut cum_prob = 1.0f32;
        let mut cum_surv = 1.0f32;
        for s in 0..draft_out_cnt {
            if use_conf && conf_sl[s] < spec_min_p {
                break;
            }
            let (tok, p_top1) = if used_id_prob {
                let p_top1 = f32::from_bits(id_prob_sl[2 * s + 1]);
                cum_prob *= p_top1;
                let (trust_ok, next_surv) = self.trust.check_step(s, p_top1, cum_surv);
                cum_surv = next_surv;
                if oasd_active && s >= 1 {
                    let (step_thr, cum_thr) = if s >= 4 {
                        // 5th block-diffusion slot (`d_5`, already computed for free by `DSpark` `block_size=5`):
                        // emit only when genuinely high-confidence so uncertain steps add 0 extra MoE lookups.
                        (0.48f32.max(self.oasd_min_p), 0.28f32.max(self.oasd_min_p * 0.65))
                    } else {
                        (self.oasd_min_p, self.oasd_min_p * 0.65)
                    };
                    if p_top1 < step_thr || cum_prob < cum_thr || !trust_ok {
                        let pruned = (k_req.saturating_sub(s)) as u64;
                        airig_trace::with_active_collector(|c| {
                            c.speculative.drafts_pruned_oasd =
                                c.speculative.drafts_pruned_oasd.saturating_add(pruned);
                        });
                        break;
                    }
                }
                (id_prob_sl[2 * s], p_top1)
            } else {
                (argmax_sl[s].max(0) as u32, 0.5)
            };
            if tokenizer.is_eos(tok) {
                break;
            }
            drafts.push(tok);
            draft_probs.push(p_top1);
        }
        if drafts.len() >= 5 {
            airig_trace::with_active_collector(|c| {
                c.speculative.d5_unlocked = c.speculative.d5_unlocked.saturating_add(1);
            });
        }
        Ok((drafts, None, draft_probs))
    }

    /// Fused multi-stream greedy DSpark drafting (`b_cnt >= 2`, `b_cnt * bsz <= 12`):
    /// reads DSpark's `2.7 GiB` weights and `250 MB` 2-bit `ScreenedLmHead` ONCE across all
    /// concurrent decode streams while executing per-slice MLA attention on each stream's
    /// own injected KV ring (`0`-ULP identical to sequential `draft_tokens`).
    #[allow(clippy::too_many_arguments)]
    fn draft_tokens_batch(
        &mut self,
        batch: &[(&str, u32, usize, usize)], // (session_id, anchor_tok, anchor_pos, k_budget)
        spec_min_p: f32,
        offload_trunk: bool,
        tok_embd: &HybridTensor,
        output: &HybridTensor,
        mut screened_head: Option<&mut ScreenedLmHead>,
        vocab_size: usize,
        tokenizer: &BpeTokenizer,
        cpu_pool: &PinnedPool,
        pool: &Dsv41SessionPool,
        scratch: &mut Dsv41Scratch,
        k: &HipKernels,
        d2h_ev: &HipEvent,
        stream: &HipStream,
    ) -> Result<Vec<(Vec<u32>, Option<Vec<TopKDist>>, Vec<f32>)>, ModelError> {
        let b_cnt = batch.len();
        let bsz = self.dhp.block_size.max(5);
        let total_nt = b_cnt * bsz;
        if b_cnt == 0 || total_nt > self.d_draft_tokens.len() {
            return Ok(vec![(Vec::new(), None, Vec::new()); b_cnt]);
        }

        let mut recr_slots = Vec::with_capacity(b_cnt);
        for &(session_id, _, _, _) in batch {
            let recr_slot = pool
                .get_session(session_id)
                .ok_or_else(|| ModelError::Format(format!("Session not found: {session_id}")))?
                .recr_slot;
            recr_slots.push(recr_slot);
        }

        {
            let noise_i = self.dhp.noise_token_id as i32;
            let h_toks = &mut self.h_draft_tokens.as_mut_slice()[..total_nt];
            let h_pos = &mut self.h_draft_pos.as_mut_slice()[..total_nt];
            h_toks.fill(noise_i);
            for (bi, &(_, anchor_tok, anchor_pos, _)) in batch.iter().enumerate() {
                let base = bi * bsz;
                h_toks[base] = anchor_tok as i32;
                for i in 0..bsz {
                    h_pos[base + i] = (anchor_pos + i) as i32;
                }
            }
        }
        self.d_draft_tokens
            .copy_chunk_from_host(0, &self.h_draft_tokens.as_slice()[..total_nt], stream)?;
        self.d_draft_pos
            .copy_chunk_from_host(0, &self.h_draft_pos.as_slice()[..total_nt], stream)?;

        let nt_i = total_nt as i32;
        let nt_u = total_nt as u32;
        let n_embd_i = N_EMBD as i32;

        k.embed_gather(
            stream,
            tok_embd.as_u8_ptr(),
            self.d_draft_tokens.as_ptr(),
            scratch.cur_norm.as_mut_ptr(),
            n_embd_i,
            tok_embd.qt,
            nt_i,
        )?;
        k.repeat_hc(
            stream,
            scratch.cur_norm.as_ptr(),
            scratch.x_hc_a.as_mut_ptr(),
            n_embd_i,
            HC_COUNT as i32,
            nt_i,
        )?;

        let mut use_a = true;
        let mut has_prev = false;
        let kq_scale = (COMP_DIM as f32).sqrt().recip();

        for (dl, layer) in self.layers.iter().enumerate() {
            let (cur_hc, next_hc) = if use_a {
                (scratch.x_hc_a.as_ptr(), scratch.x_hc_b.as_mut_ptr())
            } else {
                (scratch.x_hc_b.as_ptr(), scratch.x_hc_a.as_mut_ptr())
            };
            if dl == 0 {
                k.rmsnorm_noweight(
                    stream,
                    cur_hc,
                    scratch.x_hc_norm.as_mut_ptr(),
                    nt_i,
                    HC_FLAT_DIM as i32,
                    self.dhp.rms_norm_eps,
                )?;
            }
            gemm_f32_exact(
                k,
                stream,
                &layer.hc_attn_fn,
                scratch.x_hc_norm.as_ptr(),
                scratch.hc_mixes.as_mut_ptr(),
                24,
                HC_FLAT_DIM as i32,
                nt_u,
            )?;
            k.dsv41_hc_sinkhorn(
                stream,
                scratch.hc_mixes.as_ptr(),
                layer.hc_attn_scale.as_f32_ptr(),
                layer.hc_attn_base.as_f32_ptr(),
                scratch.hc_pre_attn.as_mut_ptr(),
                scratch.hc_post.as_mut_ptr(),
                scratch.hc_comb.as_mut_ptr(),
                self.dhp.hc_eps,
                self.dhp.hc_sinkhorn_iters as i32,
                nt_i,
            )?;
            let pre_prev = if has_prev {
                scratch.hc_pre_ffn.as_ptr()
            } else {
                std::ptr::null()
            };
            k.dsv41_hc_apply_pre(
                stream,
                cur_hc,
                pre_prev,
                layer.attn_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;

            if nt_u <= 12 && layer.q_a.qt == layer.kv.qt {
                k.gemm_quant_dual(
                    stream,
                    layer.q_a.as_u8_ptr(),
                    scratch.q_a_buf.as_mut_ptr(),
                    self.dhp.q_lora_rank as i32,
                    layer.q_a.qt,
                    layer.kv.as_u8_ptr(),
                    scratch.kv_buf.as_mut_ptr(),
                    COMP_DIM as i32,
                    layer.kv.qt,
                    scratch.cur_norm.as_ptr(),
                    n_embd_i,
                    nt_u,
                )?;
            } else {
                k.gemm_quant(
                    stream,
                    layer.q_a.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.q_a_buf.as_mut_ptr(),
                    self.dhp.q_lora_rank as i32,
                    n_embd_i,
                    layer.q_a.qt,
                    nt_u,
                )?;
                k.gemm_quant(
                    stream,
                    layer.kv.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.kv_buf.as_mut_ptr(),
                    COMP_DIM as i32,
                    n_embd_i,
                    layer.kv.qt,
                    nt_u,
                )?;
            }
            k.rmsnorm_grouped(
                stream,
                scratch.q_a_buf.as_ptr(),
                layer.q_a_norm.as_f32_ptr(),
                scratch.q_a_norm.as_mut_ptr(),
                nt_u,
                self.dhp.q_lora_rank as i32,
                1,
                self.dhp.rms_norm_eps,
            )?;
            k.gemm_quant(
                stream,
                layer.q_b.as_u8_ptr(),
                scratch.q_a_norm.as_ptr(),
                scratch.q_buf.as_mut_ptr(),
                (self.dhp.n_head * COMP_DIM) as i32,
                self.dhp.q_lora_rank as i32,
                layer.q_b.qt,
                nt_u,
            )?;
            k.dsv41_rope_tail(
                stream,
                scratch.q_buf.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                self.dhp.n_head as i32,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                false,
                nt_i,
            )?;

            k.rmsnorm_grouped(
                stream,
                scratch.kv_buf.as_ptr(),
                layer.kv_a_norm.as_f32_ptr(),
                scratch.kv_norm.as_mut_ptr(),
                nt_u,
                COMP_DIM as i32,
                1,
                self.dhp.rms_norm_eps,
            )?;
            k.dsv41_rope_tail(
                stream,
                scratch.kv_norm.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                1,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                false,
                nt_i,
            )?;
            k.dsv41_store_kv_fp16(
                stream,
                scratch.kv_norm.as_ptr(),
                self.d_kv_blk.as_mut_ptr(),
                0,
                COMP_DIM as i32,
                0,
                nt_i,
            )?;

            for bi in 0..b_cnt {
                let row_off = bi * bsz;
                let anchor_pos = batch[bi].2;
                let slot = &pool.slots[recr_slots[bi]];
                let q_ptr = unsafe { scratch.q_buf.as_ptr().add(row_off * self.dhp.n_head * COMP_DIM) };
                let kv_blk_ptr = unsafe { self.d_kv_blk.as_ptr().add(row_off * COMP_DIM) };
                let attn_ptr =
                    unsafe { scratch.attn_raw.as_mut_ptr().add(row_off * self.dhp.n_head * COMP_DIM) };
                k.dsv41_mla_attn_512(
                    stream,
                    q_ptr,
                    slot.dspark_kv_inj[dl].as_ptr(),
                    kv_blk_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    layer.sinks.as_f32_ptr(),
                    attn_ptr,
                    self.dhp.n_head as i32,
                    SWA_RING_CAP as i32,
                    anchor_pos as i32,
                    self.dhp.sliding_window as i32,
                    0,
                    0,
                    kq_scale,
                    true,
                    bsz as i32,
                )?;
            }
            k.dsv41_rope_tail(
                stream,
                scratch.attn_raw.as_mut_ptr(),
                self.d_draft_pos.as_ptr(),
                self.dhp.n_head as i32,
                COMP_DIM as i32,
                self.dhp.rope_dim as i32,
                self.dhp.rope_freq_base,
                1.0,
                65536,
                32.0,
                1.0,
                true,
                nt_i,
            )?;
            let oa_in_dim = (self.dhp.n_head / self.dhp.attn_out_groups) * COMP_DIM;
            let rb_oa = layer.output_a.qt.row_bytes(oa_in_dim);
            let hs_oa = self.dhp.attn_out_lora_rank * rb_oa;
            k.batched_head_gemm_quant(
                stream,
                layer.output_a.as_u8_ptr(),
                scratch.attn_raw.as_ptr(),
                scratch.attn_mid.as_mut_ptr(),
                nt_i,
                self.dhp.attn_out_groups as i32,
                self.dhp.attn_out_lora_rank as i32,
                oa_in_dim as i32,
                hs_oa,
                rb_oa,
                layer.output_a.qt,
            )?;
            k.gemm_quant(
                stream,
                layer.output_b.as_u8_ptr(),
                scratch.attn_mid.as_ptr(),
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                (self.dhp.attn_out_groups * self.dhp.attn_out_lora_rank) as i32,
                layer.output_b.qt,
                nt_u,
            )?;
            k.mhc_post_combine_rmsnorm_noweight(
                stream,
                scratch.sub_out.as_ptr(),
                cur_hc,
                scratch.hc_post.as_ptr(),
                scratch.hc_comb.as_ptr(),
                next_hc,
                scratch.x_hc_norm.as_mut_ptr(),
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;
            use_a = !use_a;

            let (cur_hc, next_hc) = if use_a {
                (scratch.x_hc_a.as_ptr(), scratch.x_hc_b.as_mut_ptr())
            } else {
                (scratch.x_hc_b.as_ptr(), scratch.x_hc_a.as_mut_ptr())
            };
            gemm_f32_exact(
                k,
                stream,
                &layer.hc_ffn_fn,
                scratch.x_hc_norm.as_ptr(),
                scratch.hc_mixes.as_mut_ptr(),
                24,
                HC_FLAT_DIM as i32,
                nt_u,
            )?;
            k.dsv41_hc_sinkhorn(
                stream,
                scratch.hc_mixes.as_ptr(),
                layer.hc_ffn_scale.as_f32_ptr(),
                layer.hc_ffn_base.as_f32_ptr(),
                scratch.hc_pre_ffn.as_mut_ptr(),
                scratch.hc_post.as_mut_ptr(),
                scratch.hc_comb.as_mut_ptr(),
                self.dhp.hc_eps,
                self.dhp.hc_sinkhorn_iters as i32,
                nt_i,
            )?;
            let topk_len = total_nt * self.dhp.n_expert_used;
            let cur_len = total_nt * N_EMBD;
            let all_gpu = layer.gpu_slots >= self.dhp.n_expert;
            let can_fuse_dspark =
                total_nt <= 16 && self.dhp.n_expert <= 512 && self.dhp.n_expert_used <= 16;
            let host_cur_ptr = if !all_gpu && can_fuse_dspark {
                scratch.h_cur.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            k.dsv41_hc_apply_pre_dual(
                stream,
                cur_hc,
                scratch.hc_pre_attn.as_ptr(),
                layer.ffn_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                host_cur_ptr,
                n_embd_i,
                self.dhp.rms_norm_eps,
                nt_i,
            )?;
            gemm_f32_exact(
                k,
                stream,
                &layer.gate_inp,
                scratch.cur_norm.as_ptr(),
                scratch.router_logits.as_mut_ptr(),
                self.dhp.n_expert as i32,
                n_embd_i,
                nt_u,
            )?;
            if can_fuse_dspark {
                let out_u32 = if all_gpu {
                    std::ptr::null_mut()
                } else {
                    scratch.h_moe_xfer.as_mut_ptr()
                };
                k.moe_topk_sqrtsoftplus_buckets_pack(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    layer.exp_to_slot.as_ptr(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    out_u32,
                    self.dhp.n_expert as i32,
                    self.dhp.n_expert_used as i32,
                    self.dhp.expert_weights_norm,
                    self.dhp.expert_weights_scale,
                    nt_i,
                )?;
                if !all_gpu {
                    d2h_ev.record(stream)?;
                }
            } else {
                k.moe_topk_sqrtsoftplus_bias(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    nt_i,
                    self.dhp.n_expert as i32,
                    self.dhp.n_expert_used as i32,
                    self.dhp.expert_weights_norm,
                    self.dhp.expert_weights_scale,
                )?;
                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    layer.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    self.dhp.n_expert as i32,
                )?;
                if !all_gpu {
                    scratch.cur_norm.copy_slice_to_host(
                        0,
                        &mut scratch.h_cur.as_mut_slice()[..cur_len],
                        stream,
                    )?;
                    k.moe_pack_meta_d2h(
                        stream,
                        scratch.d_miss.as_ptr(),
                        scratch.top_idx.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.h_moe_xfer.as_mut_ptr(),
                        topk_len as i32,
                    )?;
                    d2h_ev.record(stream)?;
                }
            }
            let max_buckets = layer.gpu_slots.min(topk_len).max(1) as u32;
            let clamp_exp = *self.dhp.swiglu_clamp_exp.get(dl).unwrap_or(&10.0);
            let clamp_sh = *self.dhp.swiglu_clamp_shexp.get(dl).unwrap_or(&10.0);
            k.moe_gate_up_bucketed_clamped(
                stream,
                layer.moe_gate.as_u8_ptr(),
                layer.gate_exp_stride,
                layer.moe_up.as_u8_ptr(),
                layer.up_exp_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                scratch.cur_norm.as_ptr(),
                scratch.work0.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_ff_exp as i32,
                self.dhp.n_expert_used as i32,
                layer.moe_gate.qt,
                layer.moe_up.qt,
                max_buckets,
                i32::MAX,
                clamp_exp,
            )?;
            k.moe_down_bucketed_write(
                stream,
                layer.moe_down.as_u8_ptr(),
                layer.down_exp_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                scratch.top_wts.as_ptr(),
                scratch.work0.as_ptr(),
                scratch.moe_out_tmp.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_ff_exp as i32,
                layer.moe_down.qt,
                max_buckets,
            )?;
            k.moe_reduce_topk(
                stream,
                scratch.moe_out_tmp.as_ptr(),
                scratch.top_idx.as_ptr(),
                layer.exp_to_slot.as_ptr(),
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                self.dhp.n_expert_used as i32,
                nt_u,
            )?;
            let sh_g = scratch.work1.as_mut_ptr();
            let sh_u = unsafe { sh_g.add(total_nt * self.dhp.n_ff_exp) };
            let sh_o = unsafe { sh_u.add(total_nt * self.dhp.n_ff_exp) };
            run_clamped_shexp_add(
                k,
                stream,
                &layer.gate_shexp,
                &layer.up_shexp,
                &layer.down_shexp,
                &scratch.cur_norm,
                sh_g,
                sh_u,
                sh_o,
                scratch.sub_out.as_mut_ptr(),
                n_embd_i,
                nt_i,
                clamp_sh,
                None,
            )?;
            if !all_gpu {
                d2h_ev.synchronize()?;
                let h_u32 = scratch.h_moe_xfer.as_slice();
                let miss_count = (h_u32[0] as i32).max(0) as usize;
                if miss_count > 0 {
                    let h_top_idx = unsafe {
                        std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                    };
                    let h_top_wts = unsafe {
                        std::slice::from_raw_parts(
                            h_u32[1 + topk_len..].as_ptr() as *const f32,
                            topk_len,
                        )
                    };
                    let n_eval = moe_ffn_cpu_missed_ext_clamped(
                        &scratch.h_cur.as_slice()[..cur_len],
                        h_top_idx,
                        h_top_wts,
                        &layer.exp_to_slot_host,
                        total_nt,
                        self.dhp.n_expert_used,
                        layer.cpu_moe.qt_gate,
                        layer.cpu_moe.gate_slice(),
                        layer.cpu_moe.qt_up,
                        layer.cpu_moe.up_slice(),
                        layer.cpu_moe.qt_down,
                        layer.cpu_moe.down_slice(),
                        N_EMBD,
                        self.dhp.n_ff_exp,
                        cpu_pool,
                        &mut scratch.h_cpu_moe[dl & 1].as_mut_slice()[..cur_len],
                        None,
                        None,
                        clamp_exp,
                    );
                    if n_eval > 0 {
                        k.add(
                            stream,
                            scratch.sub_out.as_ptr(),
                            scratch.h_cpu_moe[dl & 1].as_ptr(),
                            scratch.sub_out.as_mut_ptr(),
                            cur_len as i32,
                        )?;
                    }
                }
            }
            if dl + 1 < self.layers.len() {
                k.mhc_post_combine_rmsnorm_noweight(
                    stream,
                    scratch.sub_out.as_ptr(),
                    cur_hc,
                    scratch.hc_post.as_ptr(),
                    scratch.hc_comb.as_ptr(),
                    next_hc,
                    scratch.x_hc_norm.as_mut_ptr(),
                    n_embd_i,
                    self.dhp.rms_norm_eps,
                    nt_i,
                )?;
            } else {
                k.mhc_post_combine(
                    stream,
                    scratch.sub_out.as_ptr(),
                    cur_hc,
                    scratch.hc_post.as_ptr(),
                    scratch.hc_comb.as_ptr(),
                    next_hc,
                    n_embd_i,
                    nt_i,
                )?;
            }
            use_a = !use_a;
            has_prev = true;
        }

        let final_hc = if use_a {
            scratch.x_hc_a.as_ptr()
        } else {
            scratch.x_hc_b.as_ptr()
        };
        let slot_off = usize::from(!self.dhp.sample_from_anchor);
        let mut out_offs = Vec::with_capacity(b_cnt);
        let mut out_cnts = Vec::with_capacity(b_cnt);
        let mut total_out = 0usize;
        for &(_, _, _, k_budget) in batch {
            let k_req = k_budget.min(bsz);
            let d_cnt = k_req.min(bsz.saturating_sub(slot_off));
            out_offs.push(total_out);
            out_cnts.push(d_cnt);
            total_out += d_cnt;
        }
        if total_out == 0 {
            return Ok(vec![(Vec::new(), None, Vec::new()); b_cnt]);
        }

        if slot_off == 0 && out_cnts.iter().all(|&c| c == bsz) {
            k.dsv41_hc_apply_pre(
                stream,
                final_hc,
                scratch.hc_pre_ffn.as_ptr(),
                self.output_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                n_embd_i,
                self.dhp.rms_norm_eps,
                total_out as i32,
            )?;
        } else {
            for bi in 0..b_cnt {
                let d_cnt = out_cnts[bi];
                if d_cnt == 0 {
                    continue;
                }
                let src_row = bi * bsz + slot_off;
                let x_hc_slice = unsafe { final_hc.add(src_row * HC_FLAT_DIM) };
                let pre_slice = unsafe { scratch.hc_pre_ffn.as_ptr().add(src_row * HC_COUNT) };
                let dst_norm = unsafe { scratch.cur_norm.as_mut_ptr().add(out_offs[bi] * N_EMBD) };
                k.dsv41_hc_apply_pre(
                    stream,
                    x_hc_slice,
                    pre_slice,
                    self.output_norm.as_f32_ptr(),
                    dst_norm,
                    n_embd_i,
                    self.dhp.rms_norm_eps,
                    d_cnt as i32,
                )?;
            }
        }

        let mut used_id_prob = false;
        if let Some(sh) = screened_head.as_deref_mut()
            && total_out <= airig_hip::ops::HEAD_SCREEN_MAX_NT
        {
            used_id_prob = true;
            let x_base = scratch.cur_norm.as_ptr();
            sh.screen(k, stream, x_base, scratch.logits.as_mut_ptr(), total_out)?;
            let rb = output.qt.row_bytes(N_EMBD);
            let w1_ptr = self.markov_w1.as_u8_ptr();
            let w2_ptr = self.markov_w2.as_u8_ptr();
            let mrank_i = self.dhp.markov_rank as i32;
            for bi in 0..b_cnt {
                let base_o = out_offs[bi];
                let d_cnt = out_cnts[bi];
                let anchor_tok = batch[bi].1;
                for s in 0..d_cnt {
                    let row = base_o + s;
                    let (d_prev_ptr, prev_imm) = if s == 0 {
                        (std::ptr::null(), anchor_tok as i32)
                    } else {
                        (unsafe { self.d_draft_argmax.as_ptr().add(row - 1) }, 0i32)
                    };
                    let logits_s = unsafe { scratch.logits.as_mut_ptr().add(row * vocab_size) };
                    let x_s = unsafe { x_base.add(row * N_EMBD) };
                    let hot_s = unsafe {
                        sh.d_hot_rows
                            .as_mut_ptr()
                            .add(row * airig_hip::ops::HEAD_SCREEN_CANDIDATES)
                    };
                    let res_s = unsafe {
                        sh.d_rescored
                            .as_mut_ptr()
                            .add(row * airig_hip::ops::HEAD_SCREEN_CANDIDATES)
                    };
                    k.dsv41_markov_add_bf16(
                        stream,
                        w1_ptr,
                        w2_ptr,
                        d_prev_ptr,
                        prev_imm,
                        logits_s,
                        vocab_size as i32,
                        mrank_i,
                    )?;
                    k.head_pick_top4x128(stream, logits_s, hot_s, vocab_size as i32, 1)?;
                    k.head_rescore_rows(
                        stream,
                        output.as_u8_ptr(),
                        x_s,
                        hot_s,
                        res_s,
                        std::ptr::null_mut(),
                        w1_ptr,
                        w2_ptr,
                        d_prev_ptr,
                        prev_imm,
                        vocab_size as i32,
                        N_EMBD as i32,
                        rb,
                        output.qt,
                        mrank_i,
                        1,
                    )?;
                    k.head_argmax_512(
                        stream,
                        hot_s,
                        res_s,
                        std::ptr::null(),
                        unsafe { self.d_draft_argmax.as_mut_ptr().add(row) },
                        unsafe { self.h_draft_id_prob.as_mut_ptr().add(2 * row) },
                        vocab_size as i32,
                        1,
                    )?;
                    if spec_min_p > 0.0
                        && let Some(ref cp) = self.conf_proj
                    {
                        k.dsv41_dspark_conf(
                            stream,
                            x_s,
                            w1_ptr,
                            d_prev_ptr,
                            prev_imm,
                            cp.as_f32_ptr(),
                            unsafe { self.d_draft_conf.as_mut_ptr().add(row) },
                            n_embd_i,
                            mrank_i,
                            vocab_size as i32,
                        )?;
                    }
                }
            }
        } else {
            k.gemm_quant(
                stream,
                output.as_u8_ptr(),
                scratch.cur_norm.as_ptr(),
                scratch.logits.as_mut_ptr(),
                output.ne1 as i32,
                output.ne0 as i32,
                output.qt,
                total_out as u32,
            )?;
            for bi in 0..b_cnt {
                let base_o = out_offs[bi];
                let d_cnt = out_cnts[bi];
                let anchor_tok = batch[bi].1;
                for s in 0..d_cnt {
                    let row = base_o + s;
                    let (d_prev_ptr, prev_imm) = if s == 0 {
                        (std::ptr::null(), anchor_tok as i32)
                    } else {
                        (unsafe { self.d_draft_argmax.as_ptr().add(row - 1) }, 0i32)
                    };
                    k.dsv41_markov_add_bf16(
                        stream,
                        self.markov_w1.as_u8_ptr(),
                        self.markov_w2.as_u8_ptr(),
                        d_prev_ptr,
                        prev_imm,
                        unsafe { scratch.logits.as_mut_ptr().add(row * vocab_size) },
                        vocab_size as i32,
                        self.dhp.markov_rank as i32,
                    )?;
                    if spec_min_p > 0.0
                        && let Some(ref cp) = self.conf_proj
                    {
                        k.dsv41_dspark_conf(
                            stream,
                            unsafe { scratch.cur_norm.as_ptr().add(row * N_EMBD) },
                            self.markov_w1.as_u8_ptr(),
                            d_prev_ptr,
                            prev_imm,
                            cp.as_f32_ptr(),
                            unsafe { self.d_draft_conf.as_mut_ptr().add(row) },
                            n_embd_i,
                            self.dhp.markov_rank as i32,
                            vocab_size as i32,
                        )?;
                    }
                    k.argmax_batch(
                        stream,
                        unsafe { scratch.logits.as_ptr().add(row * vocab_size) },
                        unsafe { self.d_draft_argmax.as_mut_ptr().add(row) },
                        vocab_size as i32,
                        1,
                    )?;
                }
            }
        }

        if !used_id_prob {
            self.d_draft_argmax.copy_slice_to_host(
                0,
                &mut self.h_draft_argmax.as_mut_slice()[..total_out],
                stream,
            )?;
        }
        let use_conf = self.conf_proj.is_some() && spec_min_p > 0.0;
        if use_conf {
            self.d_draft_conf.copy_slice_to_host(
                0,
                &mut self.h_draft_conf.as_mut_slice()[..total_out],
                stream,
            )?;
        }
        stream.synchronize()?;

        let argmax_sl = &self.h_draft_argmax.as_slice()[..total_out];
        let id_prob_sl = &self.h_draft_id_prob.as_slice()[..2 * total_out];
        let conf_sl = &self.h_draft_conf.as_slice()[..total_out];
        let oasd_active =
            used_id_prob && !use_conf && offload_trunk && self.oasd_enabled && self.oasd_min_p > 0.0;
        let mut results = Vec::with_capacity(b_cnt);

        for bi in 0..b_cnt {
            let base_o = out_offs[bi];
            let d_cnt = out_cnts[bi];
            let k_req = batch[bi].3.min(bsz);
            let mut drafts = Vec::with_capacity(d_cnt);
            let mut draft_probs = Vec::with_capacity(d_cnt);
            let mut cum_prob = 1.0f32;
            let mut cum_surv = 1.0f32;
            for s in 0..d_cnt {
                let row = base_o + s;
                if use_conf && conf_sl[row] < spec_min_p {
                    break;
                }
                let (tok, p_top1) = if used_id_prob {
                    let p_top1 = f32::from_bits(id_prob_sl[2 * row + 1]);
                    cum_prob *= p_top1;
                    let (trust_ok, next_surv) = self.trust.check_step(s, p_top1, cum_surv);
                    cum_surv = next_surv;
                    if oasd_active && s >= 1 {
                        let (step_thr, cum_thr) = if s >= 4 {
                            (
                                0.48f32.max(self.oasd_min_p),
                                0.28f32.max(self.oasd_min_p * 0.65),
                            )
                        } else {
                            (self.oasd_min_p, self.oasd_min_p * 0.65)
                        };
                        if p_top1 < step_thr || cum_prob < cum_thr || !trust_ok {
                            let pruned = (k_req.saturating_sub(s)) as u64;
                            airig_trace::with_active_collector(|c| {
                                c.speculative.drafts_pruned_oasd =
                                    c.speculative.drafts_pruned_oasd.saturating_add(pruned);
                            });
                            break;
                        }
                    }
                    (id_prob_sl[2 * row], p_top1)
                } else {
                    (argmax_sl[row].max(0) as u32, 0.5)
                };
                if tokenizer.is_eos(tok) {
                    break;
                }
                drafts.push(tok);
                draft_probs.push(p_top1);
            }
            if drafts.len() >= 5 {
                airig_trace::with_active_collector(|c| {
                    c.speculative.d5_unlocked = c.speculative.d5_unlocked.saturating_add(1);
                });
            }
            results.push((drafts, None, draft_probs));
        }

        Ok(results)
    }
}

impl DeepSeekV41Engine {
    pub fn default_spec_k(&self) -> usize {
        if self.dspark.is_some() {
            self.spec_k_default
        } else {
            0
        }
    }

    pub fn set_default_spec_k(&mut self, k: usize) {
        self.spec_k_default = k;
    }

    pub fn default_spec_min_p(&self) -> f32 {
        self.spec_min_p
    }

    pub fn set_default_spec_min_p(&mut self, min_p: f32) {
        self.spec_min_p = min_p;
    }

    pub fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    pub fn stats(&self) -> EngineStats {
        let free_vram_mb = self
            .hip
            .info()
            .map(|i| i.free_vram_bytes / (1024 * 1024))
            .unwrap_or(self.stats.free_vram_mb);
        let mut s = self.stats_cached();
        s.free_vram_mb = free_vram_mb;
        s
    }

    pub fn stats_cached(&self) -> EngineStats {
        let mut s = self.stats.clone();
        s.moe_hit_rate = if s.moe_lookups > 0 {
            s.moe_hits as f64 / s.moe_lookups as f64
        } else {
            1.0
        };
        s.draft_accept_rate = if s.drafts_proposed > 0 {
            s.drafts_accepted as f64 / s.drafts_proposed as f64
        } else {
            0.0
        };
        if let Some(ref v) = self.vision {
            let (hits, misses) = v.cache_stats();
            s.vision_cache_hits = hits;
            s.vision_cache_misses = misses;
        }
        s
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    #[inline]
    pub fn vision_hparams(&self) -> Option<&MmprojHyperParams> {
        self.vision.as_ref().map(|v| &v.hp)
    }

    #[inline]
    pub fn session_media_spans(&self, id: &str) -> &[MediaSpanMeta] {
        self.state_pool
            .get_session(id)
            .map_or(&[], |s| s.media_spans.as_slice())
    }

    pub fn encode_vision_image(
        &mut self,
        img: &airig_media::RgbImageU8,
    ) -> Result<Arc<EncodedImageEmbeddings>, ModelError> {
        let Some(ref vis) = self.vision else {
            return Err(ModelError::Format(
                "Vision mmproj is not loaded for DeepSeek-V4.1".into(),
            ));
        };
        self.hip.bind_thread()?;
        let pools = VisionScratchPools {
            pools: vec![
                (
                    self.scratch.q_buf.as_mut_ptr() as *mut u8,
                    self.scratch.q_buf.byte_len(),
                ),
                (
                    self.scratch.attn_raw.as_mut_ptr() as *mut u8,
                    self.scratch.attn_raw.byte_len(),
                ),
                (
                    self.scratch.work0.as_mut_ptr() as *mut u8,
                    self.scratch.work0.byte_len(),
                ),
                (
                    self.scratch.work1.as_mut_ptr() as *mut u8,
                    self.scratch.work1.byte_len(),
                ),
                (
                    self.scratch.engram_proj.as_mut_ptr() as *mut u8,
                    self.scratch.engram_proj.byte_len(),
                ),
                (
                    self.scratch.x_hc_a.as_mut_ptr() as *mut u8,
                    self.scratch.x_hc_a.byte_len(),
                ),
                (
                    self.scratch.x_hc_b.as_mut_ptr() as *mut u8,
                    self.scratch.x_hc_b.byte_len(),
                ),
                (
                    self.scratch.x_hc_norm.as_mut_ptr() as *mut u8,
                    self.scratch.x_hc_norm.byte_len(),
                ),
            ],
        };
        vis.encode_image(img, &pools, &self.kernels, &self.stream)
    }

    pub fn quant_attestation(&self) -> airig_trace::QuantIntegrityAttestation {
        let mut bank_a = 0usize;
        let mut bank_b = 0usize;
        for l in &self.layers {
            if let Some(ref hb) = l.gpu_moe_hot
                && hb.gate.qt == QuantType::MXFP4
            {
                bank_a += hb.n_slots;
            }
            if let Some(ref gm) = l.gpu_moe {
                bank_b += gm.slot_to_exp.len();
            }
            if let Some(ref lb) = l.gpu_moe_lent
                && lb.active
            {
                bank_b += lb.n_slots;
            }
        }
        let dense_q8_intact = self
            .layers
            .first()
            .is_some_and(|l| l.q_b.qt == QuantType::Q8_0)
            || self.stats.dense_vram_mb >= 7000;
        let free_vram_mb = self
            .hip
            .info()
            .map(|i| i.free_vram_bytes / (1024 * 1024))
            .unwrap_or(self.stats.free_vram_mb);
        airig_trace::QuantIntegrityAttestation {
            arch: "deepseek41".to_owned(),
            dense_vram_mb: self.stats.dense_vram_mb,
            dense_q8_intact,
            bank_a_mxfp4_experts: bank_a,
            bank_b_gpu_experts: bank_b,
            total_moe_experts: self.stats.moe_total_experts,
            screened_head_top512: self.screened_head.is_some(),
            free_vram_mb,
            vm_swap_kb: airig_trace::sysfs::read_self_vm_swap_kb(),
        }
    }

    pub fn load(mut cfg: EngineConfig) -> Result<Self, ModelError> {
        let gguf = Box::new(GgufModelSet::open(&cfg.model_shards)?);
        let hp = DeepSeekV41HyperParams::from_gguf(&gguf)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
        let vocab_bytes = VocabBytes::from_tokenizer(&tokenizer);
        let cpu_pool = Arc::new(PinnedPool::default_ryzen7700());
        cfg.vram_safety_margin_mb = cfg.vram_safety_margin_mb.max(640);

        let engram_path = discover_engram_path(&cfg);
        let (engram_gguf, ple_gatherer) = if gguf.tensor("per_layer_token_embd.weight").is_some() {
            (None, Some(Arc::new(PleGatherer::from_dsv41_gguf(&gguf, &hp)?)))
        } else if let Some(ep) = engram_path {
            let eg = Box::new(GgufModelSet::open(&[ep])?);
            let ple = Arc::new(PleGatherer::from_dsv41_gguf(&eg, &hp)?);
            (Some(eg), Some(ple))
        } else {
            (None, None)
        };
        let engram_prefetch_tx = if let Some(ref ple_arc) = ple_gatherer {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u32>>(8);
            let ple_bg = Arc::clone(ple_arc);
            std::thread::Builder::new()
                .name("airig-engram-prefetch".to_owned())
                .spawn(move || {
                    while let Ok(indices) = rx.recv() {
                        ple_bg.prefetch_rows_serial(&indices);
                    }
                })
                .ok()
                .map(|_| tx)
        } else {
            None
        };

        let hip = HipContext::init(cfg.device_id)?;
        let stream = HipStream::new_non_blocking()?;
        let d2h_ev = HipEvent::new_disable_timing()?;
        let probe_ev = HipEvent::new_disable_timing()?;
        let psr_cfg = Dsv41PsrConfig::from_env();
        let router_prefetch_enabled = std::env::var("AIRIG_ROUTER_PREFETCH")
            .ok()
            .as_deref()
            == Some("1")
            || (psr_cfg.enabled && psr_cfg.use_probe);
        if psr_cfg.enabled {
            eprintln!(
                "DeepSeekV41 Deterministic Tiered PSR enabled: lambda_host={:.3}, lambda_vram={:.3}, draft_slope={:.3}, cold_min_p={:.3}, nvme_budget={}, pci_budget={}, protect_top_j={} (rows={}), use_probe={}",
                psr_cfg.lambda_host,
                psr_cfg.lambda_vram,
                psr_cfg.draft_slope,
                psr_cfg.cold_min_p_ratio,
                psr_cfg.nvme_budget,
                psr_cfg.pci_budget,
                psr_cfg.protect_top_j,
                psr_cfg.protect_rows,
                psr_cfg.use_probe,
            );
        }
        let kernels = HipKernels::load(hip.clone())?;
        let dev_info = hip.info()?;
        let mut staging = PinnedHostBuffer::<u8>::alloc(STAGING_BYTES)?;

        let mut tok_embd = HybridTensor::load_host_pinned(&gguf.req_tensor("token_embd.weight")?)?;
        let output_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor("output_norm.weight")?, &mut staging, &stream)?;
        let mut output = HybridTensor::load_host_pinned(&gguf.req_tensor("output.weight")?)?;
        let screened_head = ScreenedLmHead::build(&kernels, &stream, &output)?;
        let vocab_size = tok_embd.ne1;
        let mut dense_bytes = tok_embd.vram_byte_len()
            + output_norm.byte_len()
            + output.vram_byte_len()
            + screened_head.as_ref().map_or(0, |s| s.vram_byte_len());

        let total_trunk_bytes: u64 = gguf
            .shards
            .iter()
            .flat_map(|s| &s.tensors)
            .map(|t| t.byte_len as u64)
            .sum();
        let is_heavy_path1 = total_trunk_bytes >= 200u64 * 1024 * 1024 * 1024;

        let dspark_path = if cfg.enable_mtp && cfg.spec_k > 0 {
            discover_dspark_path(&cfg, is_heavy_path1)
        } else {
            None
        };
        let max_chunk_tokens = cfg.max_chunk_tokens.clamp(64, 1024);
        let dspark = if let Some(dp) = dspark_path {
            Some(DSparkDraftEngine::load(&dp, &hp, max_chunk_tokens, &cpu_pool, &mut staging, &stream)?)
        } else {
            None
        };
        let dspark_vram = dspark.as_ref().map_or(0, |d| d.vram_bytes);
        let n_dspark_layers = dspark.as_ref().map_or(0, |d| d.dhp.n_layer);

        let tier_gguf = discover_harex_tail_gguf(&cfg, &gguf, &hp, is_heavy_path1);
        let has_harex_tier = tier_gguf.is_some();

        let recr_slots = cfg.recr_slots.clamp(1, 6);
        let max_ctx = (cfg.kv_pages * cfg.page_size).clamp(2048, 1_048_576);
        let comp_kv_uva = match std::env::var("AIRIG_DSV41_COMP_KV_UVA").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => {
                recr_slots.saturating_mul(max_ctx) > 262_144
                    || (is_heavy_path1 && !has_harex_tier && recr_slots.saturating_mul(max_ctx) > 65_536)
            }
        };
        let mut state_pool =
            Dsv41SessionPool::alloc(recr_slots, hp.n_layer, n_dspark_layers, max_ctx, comp_kv_uva)?;
        let scratch = Dsv41Scratch::alloc(&hp, max_chunk_tokens, max_ctx, vocab_size)?;
        let moe_tail_gguf: &GgufModelSet = tier_gguf.as_deref().unwrap_or(&gguf);
        let mut cold_moe = Dsv41ColdMoeGpu::alloc(hp.n_expert, moe_tail_gguf)?;

        // Upload Trunk dense layer tensors from primary `gguf` and collect MoE references
        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut layer_exp_bytes = Vec::with_capacity(hp.n_layer);
        let mut hot_layer_exp_bytes = Vec::with_capacity(hp.n_layer);
        let mut hot_cpu_moes = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let p = format!("blk.{il}");
            let hc_attn_fn = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_fn.weight"))?, &mut staging, &stream)?;
            let hc_attn_scale = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_scale.weight"))?, &mut staging, &stream)?;
            let hc_attn_base = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_base.weight"))?, &mut staging, &stream)?;
            let attn_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_norm.weight"))?, &mut staging, &stream)?;
            let q_a = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a.weight"))?, &mut staging, &stream)?;
            let q_a_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a_norm.weight"))?, &mut staging, &stream)?;
            let q_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_b.weight"))?, &mut staging, &stream)?;
            let kv = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv.weight"))?, &mut staging, &stream)?;
            let kv_a_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv_a_norm.weight"))?, &mut staging, &stream)?;
            let sinks = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_sinks.weight"))?, &mut staging, &stream)?;
            let output_a = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output_a.weight"))?, &mut staging, &stream)?;
            let output_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output_b.weight"))?, &mut staging, &stream)?;

            dense_bytes += hc_attn_fn.byte_len()
                + hc_attn_scale.byte_len()
                + hc_attn_base.byte_len()
                + attn_norm.byte_len()
                + q_a.byte_len()
                + q_a_norm.byte_len()
                + q_b.byte_len()
                + kv.byte_len()
                + kv_a_norm.byte_len()
                + sinks.byte_len()
                + output_a.byte_len()
                + output_b.byte_len();

            let kv_prod = if let Some(kv_idx) = hp.kv_source_layers.iter().position(|&l| l == il) {
                let comp_kv = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_compressor_kv.weight"))?, &mut staging, &stream)?;
                let comp_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_compressor_norm.weight"))?, &mut staging, &stream)?;
                let ratio = hp.compress_ratios.get(il).copied().unwrap_or(1);
                let comp_gate = if ratio == 2 {
                    Some(Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_compressor_gate.weight"))?, &mut staging, &stream)?)
                } else {
                    None
                };
                let idx_attn_k = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.attn_k.weight"))?, &mut staging, &stream)?;
                let idx_k_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.k_norm.weight"))?, &mut staging, &stream)?;
                dense_bytes += comp_kv.byte_len()
                    + comp_norm.byte_len()
                    + comp_gate.as_ref().map_or(0, |t| t.byte_len())
                    + idx_attn_k.byte_len()
                    + idx_k_norm.byte_len();
                Some(Dsv41KvProducerWeights {
                    comp_kv,
                    comp_norm,
                    comp_gate,
                    idx_attn_k,
                    idx_k_norm,
                    kv_idx,
                    ratio,
                })
            } else {
                None
            };

            let idx_query = if hp.is_index_producer(il) {
                let attn_q_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.attn_q_b.weight"))?, &mut staging, &stream)?;
                let proj = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.proj.weight"))?, &mut staging, &stream)?;
                dense_bytes += attn_q_b.byte_len() + proj.byte_len();
                Some(Dsv41IndexerQueryWeights { attn_q_b, proj })
            } else {
                None
            };

            let engram = if let Some(ple_idx) = hp.ple_layer_idx(il) {
                let gate = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.engram_gate.weight"))?, &mut staging, &stream)?;
                let kv = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.engram_kv.weight"))?, &mut staging, &stream)?;
                dense_bytes += gate.byte_len() + kv.byte_len();
                Some(Dsv41EngramWeights { gate, kv, ple_idx })
            } else {
                None
            };

            let hc_ffn_fn = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_fn.weight"))?, &mut staging, &stream)?;
            let hc_ffn_scale = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_scale.weight"))?, &mut staging, &stream)?;
            let hc_ffn_base = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_base.weight"))?, &mut staging, &stream)?;
            let ffn_norm = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_norm.weight"))?, &mut staging, &stream)?;
            let gate_inp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_inp.weight"))?, &mut staging, &stream)?;
            let exp_probs_b = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.exp_probs_b.bias"))?, &mut staging, &stream)?;
            let exp_probs_b_vl = if let Ok(tr) = gguf.req_tensor(&format!("{p}.exp_probs_b_vl.bias")) {
                let t = Dsv41Tensor::upload_staged(&tr, &mut staging, &stream)?;
                dense_bytes += t.byte_len();
                Some(t)
            } else {
                None
            };
            let gate_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_shexp.weight"))?, &mut staging, &stream)?;
            let up_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_shexp.weight"))?, &mut staging, &stream)?;
            let down_shexp = Dsv41Tensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_shexp.weight"))?, &mut staging, &stream)?;

            dense_bytes += hc_ffn_fn.byte_len()
                + hc_ffn_scale.byte_len()
                + hc_ffn_base.byte_len()
                + ffn_norm.byte_len()
                + gate_inp.byte_len()
                + exp_probs_b.byte_len()
                + gate_shexp.byte_len()
                + up_shexp.byte_len()
                + down_shexp.byte_len();

            // Do NOT call advise_dontneed on active tail routed experts — warm experts run from RAM page cache!
            let g_ref = moe_tail_gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
            let u_ref = moe_tail_gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?;
            let d_ref = moe_tail_gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?;
            let g_eb = hp.n_ff_exp * g_ref.desc.quant.row_bytes(N_EMBD);
            let u_eb = hp.n_ff_exp * u_ref.desc.quant.row_bytes(N_EMBD);
            let d_eb = N_EMBD * d_ref.desc.quant.row_bytes(hp.n_ff_exp);
            layer_exp_bytes.push((g_eb, u_eb, d_eb, g_eb + u_eb + d_eb));
            let cpu_moe = Dsv41CpuMoeRef::from_trefs(&g_ref, &u_ref, &d_ref);

            if has_harex_tier {
                let hg_ref = gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let hu_ref = gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let hd_ref = gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?;
                let hg_eb = hp.n_ff_exp * hg_ref.desc.quant.row_bytes(N_EMBD);
                let hu_eb = hp.n_ff_exp * hu_ref.desc.quant.row_bytes(N_EMBD);
                let hd_eb = N_EMBD * hd_ref.desc.quant.row_bytes(hp.n_ff_exp);
                hot_layer_exp_bytes.push((hg_eb, hu_eb, hd_eb, hg_eb + hu_eb + hd_eb));
                hot_cpu_moes.push(Some(Dsv41CpuMoeRef::from_trefs(&hg_ref, &hu_ref, &hd_ref)));
            } else if let (Some(hg_ref), Some(hu_ref), Some(hd_ref)) = (
                gguf.tensor(&format!("{p}.ffn_gate_exps_hot.weight")),
                gguf.tensor(&format!("{p}.ffn_up_exps_hot.weight")),
                gguf.tensor(&format!("{p}.ffn_down_exps_hot.weight")),
            ) {
                let hg_eb = hp.n_ff_exp * hg_ref.desc.quant.row_bytes(N_EMBD);
                let hu_eb = hp.n_ff_exp * hu_ref.desc.quant.row_bytes(N_EMBD);
                let hd_eb = N_EMBD * hd_ref.desc.quant.row_bytes(hp.n_ff_exp);
                hot_layer_exp_bytes.push((hg_eb, hu_eb, hd_eb, hg_eb + hu_eb + hd_eb));
                hot_cpu_moes.push(Some(Dsv41CpuMoeRef::from_trefs(&hg_ref, &hu_ref, &hd_ref)));
            } else {
                hot_layer_exp_bytes.push((0, 0, 0, 0));
                hot_cpu_moes.push(None);
            }

            layers.push(Dsv41TrunkLayer {
                hc_attn_fn,
                hc_attn_scale,
                hc_attn_base,
                attn_norm,
                q_a,
                q_a_norm,
                q_b,
                kv,
                kv_a_norm,
                sinks,
                output_a,
                output_b,
                kv_prod,
                idx_query,
                engram,
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm,
                gate_inp,
                exp_probs_b,
                exp_probs_b_vl,
                gate_shexp,
                up_shexp,
                down_shexp,
                gpu_moe_hot: None,
                gpu_moe_lent: None,
                gpu_moe: None,
                cpu_moe,
            });
        }

        // AREX Global + Floor GPU Trunk MoE Placement inside remaining free VRAM
        let rank_table = load_dsv41_rank_table(&cfg, &gguf, &hp);
        let free_now = hip.info()?.free_vram_bytes;
        let safety_bytes = cfg.vram_safety_margin_mb * 1024 * 1024;
        let max_moe_layers = cfg.max_gpu_moe_layers.unwrap_or(hp.n_layer).min(hp.n_layer);
        let mut budget = free_now.saturating_sub(safety_bytes);
        let mut hot_selected_exps: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
        let mut selected_exps: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
        let mut selected_flags: Vec<Vec<bool>> = vec![vec![false; hp.n_expert]; hp.n_layer];
        let any_hot_bank = hot_cpu_moes.iter().any(|x| x.is_some());

        if max_moe_layers > 0 && budget > 64 * 1024 * 1024 {
            let overhead_per_layer = (hp.n_expert * 12) + 24576;
            budget = budget.saturating_sub(max_moe_layers * overhead_per_layer);

            if any_hot_bank {
                let harex_hot_cap = std::env::var("AIRIG_HAREX_MXFP4_EXPERTS")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(380);
                let hot_vram_cap = (budget * 38) / 100;
                let mut hot_vram_used = 0usize;
                let mut hot_cnt = 0usize;

                // Bank A (`H-AREX` Pinned Native `MXFP4` Core): floor of `4` super-hot experts/layer first
                for il in 0..max_moe_layers {
                    let Some(ref hcm) = hot_cpu_moes[il] else {
                        continue;
                    };
                    let hot_exp_b = hot_layer_exp_bytes[il].3;
                    let max_hot_in_tensor = if hot_layer_exp_bytes[il].0 > 0 {
                        hcm.gate_len / hot_layer_exp_bytes[il].0
                    } else {
                        0
                    };
                    if hot_exp_b == 0 || max_hot_in_tensor == 0 {
                        continue;
                    }
                    for &ExpertRankEntry { layer, expert } in &rank_table {
                        let ex = expert as usize;
                        if layer as usize == il
                            && ex < hp.n_expert
                            && ex < max_hot_in_tensor
                            && !selected_flags[il][ex]
                            && hot_selected_exps[il].len() < 4
                            && hot_cnt < harex_hot_cap
                            && hot_vram_used + hot_exp_b <= hot_vram_cap
                            && budget >= hot_exp_b
                        {
                            selected_flags[il][ex] = true;
                            hot_selected_exps[il].push(ex);
                            hot_vram_used += hot_exp_b;
                            budget -= hot_exp_b;
                            hot_cnt += 1;
                        }
                    }
                }
                // Bank A global greedy AREX top-rank fill up to `harex_hot_cap`
                for &ExpertRankEntry { layer, expert } in &rank_table {
                    if hot_cnt >= harex_hot_cap {
                        break;
                    }
                    let il = layer as usize;
                    let ex = expert as usize;
                    if il < max_moe_layers
                        && ex < hp.n_expert
                        && !selected_flags[il][ex]
                        && let Some(ref hcm) = hot_cpu_moes[il]
                    {
                        let hot_exp_b = hot_layer_exp_bytes[il].3;
                        let max_hot_in_tensor = if hot_layer_exp_bytes[il].0 > 0 {
                            hcm.gate_len / hot_layer_exp_bytes[il].0
                        } else {
                            0
                        };
                        if hot_exp_b > 0
                            && ex < max_hot_in_tensor
                            && hot_vram_used + hot_exp_b <= hot_vram_cap
                            && budget >= hot_exp_b
                        {
                            selected_flags[il][ex] = true;
                            hot_selected_exps[il].push(ex);
                            hot_vram_used += hot_exp_b;
                            budget -= hot_exp_b;
                            hot_cnt += 1;
                        }
                    }
                }
            }

            // Guarantee floor of `8` Bank B dynamic `ClassLRU` slots per MoE layer
            for il in 0..max_moe_layers {
                let exp_b = layer_exp_bytes[il].3;
                for &ExpertRankEntry { layer, expert } in &rank_table {
                    if layer as usize == il
                        && (expert as usize) < hp.n_expert
                        && !selected_flags[il][expert as usize]
                        && selected_exps[il].len() < 8
                        && budget >= exp_b
                    {
                        selected_flags[il][expert as usize] = true;
                        selected_exps[il].push(expert as usize);
                        budget -= exp_b;
                    }
                }
            }
            // Global greedy AREX fill across remaining VRAM
            for &ExpertRankEntry { layer, expert } in &rank_table {
                let il = layer as usize;
                let ex = expert as usize;
                if il < max_moe_layers && ex < hp.n_expert && !selected_flags[il][ex] {
                    let exp_b = layer_exp_bytes[il].3;
                    if budget >= exp_b {
                        selected_flags[il][ex] = true;
                        selected_exps[il].push(ex);
                        budget -= exp_b;
                    }
                }
            }
        }

        let mut moe_gpu_layers = 0usize;
        let mut moe_gpu_experts = 0usize;
        let mut moe_hot_mxfp4_experts = 0usize;
        let mut moe_vram_bytes = 0usize;
        let mut ddr_used = 0usize;

        for il in 0..hp.n_layer {
            let hsel = &hot_selected_exps[il];
            if !hsel.is_empty()
                && let Some(hcm) = hot_cpu_moes[il]
            {
                let (hg_eb, hu_eb, hd_eb, hot_total) = hot_layer_exp_bytes[il];
                let hk_slots = hsel.len();
                let mut hg_buf = DeviceBuffer::<u8>::alloc(hk_slots * hg_eb)?;
                let mut hu_buf = DeviceBuffer::<u8>::alloc(hk_slots * hu_eb)?;
                let mut hd_buf = DeviceBuffer::<u8>::alloc(hk_slots * hd_eb)?;
                let mut hot_e2s_host = vec![-1i32; hp.n_expert];
                let hg_slice = hcm.gate_slice();
                let hu_slice = hcm.up_slice();
                let hd_slice = hcm.down_slice();
                let cap = (staging.as_slice().len() / hot_total.max(1)).max(1);
                let mut next_slot = 0usize;

                for (ci, chunk) in hsel.chunks(cap).enumerate() {
                    if ci > 0 {
                        stream.synchronize()?;
                    }
                    let stg_addr = staging.as_mut_slice().as_mut_ptr() as usize;
                    let hg_addr = hg_slice.as_ptr() as usize;
                    let hu_addr = hu_slice.as_ptr() as usize;
                    let hd_addr = hd_slice.as_ptr() as usize;
                    cpu_pool.dispatch(chunk.len(), |i| {
                        let ex = chunk[i];
                        let dst = (stg_addr + i * hot_total) as *mut u8;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (hg_addr as *const u8).add(ex * hg_eb),
                                dst,
                                hg_eb,
                            );
                            std::ptr::copy_nonoverlapping(
                                (hu_addr as *const u8).add(ex * hu_eb),
                                dst.add(hg_eb),
                                hu_eb,
                            );
                            std::ptr::copy_nonoverlapping(
                                (hd_addr as *const u8).add(ex * hd_eb),
                                dst.add(hg_eb + hu_eb),
                                hd_eb,
                            );
                        }
                    });
                    let stg = staging.as_slice();
                    for (i, &ex) in chunk.iter().enumerate() {
                        let slot = next_slot;
                        next_slot += 1;
                        hot_e2s_host[ex] = slot as i32;
                        let base = i * hot_total;
                        hg_buf.copy_chunk_from_host(slot * hg_eb, &stg[base..base + hg_eb], &stream)?;
                        hu_buf.copy_chunk_from_host(
                            slot * hu_eb,
                            &stg[base + hg_eb..base + hg_eb + hu_eb],
                            &stream,
                        )?;
                        hd_buf.copy_chunk_from_host(
                            slot * hd_eb,
                            &stg[base + hg_eb + hu_eb..base + hot_total],
                            &stream,
                        )?;
                    }
                }
                let mut hot_e2s = DeviceBuffer::<i32>::alloc(hp.n_expert)?;
                hot_e2s.copy_chunk_from_host(0, &hot_e2s_host, &stream)?;
                stream.synchronize()?;

                // Release primary `MXFP4` mmap page-cache pages immediately so Bank A adds 0 DDR5 bytes (`VmSwap = 0`)!
                let p = format!("blk.{il}");
                if has_harex_tier {
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_gate_exps.weight")) {
                        t.advise_dontneed();
                    }
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_up_exps.weight")) {
                        t.advise_dontneed();
                    }
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_down_exps.weight")) {
                        t.advise_dontneed();
                    }
                } else {
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_gate_exps_hot.weight")) {
                        t.advise_dontneed();
                    }
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_up_exps_hot.weight")) {
                        t.advise_dontneed();
                    }
                    if let Some(t) = gguf.tensor(&format!("{p}.ffn_down_exps_hot.weight")) {
                        t.advise_dontneed();
                    }
                }
                let (tg_eb, tu_eb, td_eb, _) = layer_exp_bytes[il];
                let tcm = layers[il].cpu_moe;
                for &ex in hsel {
                    cold_moe
                        .direct_io
                        .drop_expert_page_cache(&tcm, ex, tg_eb, tu_eb, td_eb);
                }

                let hb = Dsv41GpuMoeHotBank {
                    gate: Dsv41Tensor {
                        buf: hg_buf,
                        qt: hcm.qt_gate,
                        ne0: N_EMBD,
                        ne1: hp.n_ff_exp * hk_slots,
                    },
                    up: Dsv41Tensor {
                        buf: hu_buf,
                        qt: hcm.qt_up,
                        ne0: N_EMBD,
                        ne1: hp.n_ff_exp * hk_slots,
                    },
                    down: Dsv41Tensor {
                        buf: hd_buf,
                        qt: hcm.qt_down,
                        ne0: hp.n_ff_exp,
                        ne1: N_EMBD * hk_slots,
                    },
                    exp_to_slot: hot_e2s,
                    exp_to_slot_host: hot_e2s_host,
                    n_slots: hk_slots,
                    gate_exp_stride: hg_eb,
                    up_exp_stride: hu_eb,
                    down_exp_stride: hd_eb,
                };
                moe_hot_mxfp4_experts += hk_slots;
                moe_gpu_experts += hk_slots;
                moe_vram_bytes += hb.vram_byte_len();
                layers[il].gpu_moe_hot = Some(hb);
            }
        }

        for (il, sel) in selected_exps.iter().enumerate() {
            let has_hot = layers[il].gpu_moe_hot.is_some();
            if sel.is_empty() && !has_hot {
                continue;
            }
            moe_gpu_layers += 1;
            moe_gpu_experts += sel.len();
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let k_slots = sel.len();
            let alloc_slots = k_slots.max(1);
            let mut g_buf = DeviceBuffer::<u8>::alloc(alloc_slots * g_eb)?;
            let mut u_buf = DeviceBuffer::<u8>::alloc(alloc_slots * u_eb)?;
            let mut d_buf = DeviceBuffer::<u8>::alloc(alloc_slots * d_eb)?;
            let mut exp_to_slot_host = vec![-1i32; hp.n_expert];
            let mut combined_e2s_host = vec![-1i32; hp.n_expert];
            if let Some(ref hb) = layers[il].gpu_moe_hot {
                for (ex, &hs) in hb.exp_to_slot_host.iter().enumerate() {
                    if hs >= 0 {
                        combined_e2s_host[ex] = DSV41_HOT_BANK_TAG | hs;
                    }
                }
            }
            let mut slot_to_exp = Vec::with_capacity(k_slots);
            let mut slot_ref = vec![1u8; k_slots];
            let mut exp_crf = vec![0.0f32; hp.n_expert];
            // Keep exact host page-cache accounting (`host_backed_start`) so `ddr_used`,
            // `hot_skip_ranks`, and sidecar fingerprints stay bit-identical, while unfreezing
            // ~85% of GPU slots (`frozen_cap`) under `ClassLRU` (`CRF` half-life = 128).
            let host_backed_start = (k_slots * 3) / 4;
            let frozen_cap = if has_hot {
                2.min(k_slots / 2)
            } else {
                (k_slots / 6).clamp(1, 8).min(k_slots / 2)
            };
            let cpu_moe = layers[il].cpu_moe;
            let g_slice = cpu_moe.gate_slice();
            let u_slice = cpu_moe.up_slice();
            let d_slice = cpu_moe.down_slice();
            let exp_total = g_eb + u_eb + d_eb;
            let cap = (staging.as_slice().len() / exp_total).max(1);

            for (ci, chunk) in sel.chunks(cap).enumerate() {
                if ci > 0 {
                    stream.synchronize()?;
                }
                let stg_addr = staging.as_mut_slice().as_mut_ptr() as usize;
                let g_addr = g_slice.as_ptr() as usize;
                let u_addr = u_slice.as_ptr() as usize;
                let d_addr = d_slice.as_ptr() as usize;
                cpu_pool.dispatch(chunk.len(), |i| {
                    let ex = chunk[i];
                    let dst = (stg_addr + i * exp_total) as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping((g_addr as *const u8).add(ex * g_eb), dst, g_eb);
                        std::ptr::copy_nonoverlapping((u_addr as *const u8).add(ex * u_eb), dst.add(g_eb), u_eb);
                        std::ptr::copy_nonoverlapping((d_addr as *const u8).add(ex * d_eb), dst.add(g_eb + u_eb), d_eb);
                    }
                });
                let stg = staging.as_slice();
                for (i, &ex) in chunk.iter().enumerate() {
                    let slot = slot_to_exp.len();
                    if slot < frozen_cap {
                        slot_ref[slot] = 255;
                    }
                    let rank_frac = 1.0 - (slot as f32) / (k_slots.max(1) as f32);
                    if ex < exp_crf.len() {
                        exp_crf[ex] = 0.85 + 1.15 * rank_frac;
                    }
                    exp_to_slot_host[ex] = slot as i32;
                    combined_e2s_host[ex] = slot as i32;
                    slot_to_exp.push(ex as u16);
                    let base = i * exp_total;
                    g_buf.copy_chunk_from_host(slot * g_eb, &stg[base..base + g_eb], &stream)?;
                    u_buf.copy_chunk_from_host(slot * u_eb, &stg[base + g_eb..base + g_eb + u_eb], &stream)?;
                    d_buf.copy_chunk_from_host(slot * d_eb, &stg[base + g_eb + u_eb..base + exp_total], &stream)?;
                }
            }
            let mut exp_to_slot = DeviceBuffer::<i32>::alloc(hp.n_expert)?;
            exp_to_slot.copy_chunk_from_host(0, &exp_to_slot_host, &stream)?;
            let mut combined_e2s = DeviceBuffer::<i32>::alloc(hp.n_expert)?;
            combined_e2s.copy_chunk_from_host(0, &combined_e2s_host, &stream)?;
            let host_res_bits_dev = DeviceBuffer::<u64>::alloc(8)?;
            stream.synchronize()?;

            let mut swappable_exps = Vec::new();
            for (slot_idx, &exp_u16) in slot_to_exp.iter().enumerate() {
                let ex = exp_u16 as usize;
                if slot_idx < host_backed_start {
                    cold_moe.direct_io.drop_expert_page_cache(&cpu_moe, ex, g_eb, u_eb, d_eb);
                } else {
                    swappable_exps.push(ex);
                    ddr_used += layer_exp_bytes[il].3;
                }
            }

            let gm = Dsv41GpuMoeWeights {
                gate: Dsv41Tensor { buf: g_buf, qt: cpu_moe.qt_gate, ne0: N_EMBD, ne1: hp.n_ff_exp * alloc_slots },
                up: Dsv41Tensor { buf: u_buf, qt: cpu_moe.qt_up, ne0: N_EMBD, ne1: hp.n_ff_exp * alloc_slots },
                down: Dsv41Tensor { buf: d_buf, qt: cpu_moe.qt_down, ne0: hp.n_ff_exp, ne1: N_EMBD * alloc_slots },
                exp_to_slot,
                exp_to_slot_host,
                combined_e2s,
                combined_e2s_host,
                host_res_bits_dev,
                host_res_bits_cached: [u64::MAX; 8],
                slot_to_exp,
                slot_ref,
                slot_stamp: vec![0u32; k_slots],
                exp_crf,
                exp_last_step: vec![0u32; hp.n_expert],
                crf_clock: 0,
                decode_steps: 0,
                cur_stamp: 0,
                gate_exp_stride: g_eb,
                up_exp_stride: u_eb,
                down_exp_stride: d_eb,
                promo_done_ev: Some(HipEvent::new_disable_timing()?),
                promo_pending: std::sync::atomic::AtomicBool::new(false),
            };
            moe_vram_bytes += gm.vram_byte_len();
            layers[il].gpu_moe = Some(gm);
            for ex in swappable_exps {
                layers[il].cpu_moe.set_ddr_warm(ex);
            }
        }

        // Dynamic KV -> Bank B VRAM Lending (`comp_kv_fp8` + `idx_k_fp8` upper 75% unused tail
        // when all active sessions stay <= `kv_lent_watermark = max_ctx / 4`).
        // Zero extra `hipMalloc`/`hipFree` and zero sidecar/page-cache mutation: lent experts keep
        // their DDR5/GTT/NVMe backing so reclaiming above `kv_lent_watermark` is instant (< 0.2 ms).
        let kv_lent_watermark = if !comp_kv_uva
            && max_ctx >= 32_768
            && std::env::var("AIRIG_DISABLE_KV_LENDING").ok().as_deref() != Some("1")
        {
            max_ctx / 4
        } else {
            0
        };
        let mut kv_lent_experts_cap = 0usize;
        let mut kv_lent_bytes = 0usize;
        if kv_lent_watermark > 0 && moe_gpu_experts < hp.n_layer * hp.n_expert {
            // Collect lendable device tail regions `(base_ptr, avail_bytes)` from `[cap/4 .. cap)`.
            let mut regions: Vec<(*mut u8, usize)> = Vec::new();
            for slot in &mut state_pool.slots {
                for ki in 0..KV_SRC_COUNT {
                    let cap = slot.comp_caps[ki];
                    let keep_rows = (cap / 4).max(64);
                    if keep_rows < cap {
                        let c_off = (keep_rows * COMP_DIM).next_multiple_of(256);
                        let c_tot = cap * COMP_DIM;
                        if c_tot > c_off + 256
                            && let Dsv41KvBuf::Device(ref mut db) = slot.comp_kv_fp8[ki]
                        {
                            regions.push((
                                unsafe { db.as_mut_ptr().add(c_off) },
                                c_tot - c_off,
                            ));
                        }
                        let i_off = (keep_rows * IDX_DIM).next_multiple_of(256);
                        let i_tot = cap * IDX_DIM;
                        if i_tot > i_off + 256 {
                            regions.push((
                                unsafe { slot.idx_k_fp8[ki].as_mut_ptr().add(i_off) },
                                i_tot - i_off,
                            ));
                        }
                    }
                }
            }
            // Sort largest regions first (first-fit-decreasing minimizes fragmentation).
            regions.sort_unstable_by(|a, b| b.1.cmp(&a.1));

            let mut lent_exps_by_layer: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
            let mut total_avail: usize = regions.iter().map(|r| r.1).sum();
            let mut lent_selected = selected_flags.clone();
            for &ExpertRankEntry { layer, expert } in &rank_table {
                let il = layer as usize;
                let ex = expert as usize;
                if il < max_moe_layers
                    && ex < hp.n_expert
                    && !lent_selected[il][ex]
                    && layers[il].gpu_moe.is_some()
                {
                    let exp_b = layer_exp_bytes[il].3;
                    if exp_b > 0 && total_avail >= exp_b + 512 {
                        lent_selected[il][ex] = true;
                        lent_exps_by_layer[il].push(ex);
                        total_avail = total_avail.saturating_sub(exp_b);
                    }
                }
            }

            // Pack each layer's lent experts contiguously `[gate | up | down]` into a single region.
            let mut layer_order: Vec<usize> = (0..hp.n_layer)
                .filter(|&il| !lent_exps_by_layer[il].is_empty())
                .collect();
            layer_order.sort_unstable_by(|&a, &b| {
                (lent_exps_by_layer[b].len() * layer_exp_bytes[b].3)
                    .cmp(&(lent_exps_by_layer[a].len() * layer_exp_bytes[a].3))
            });
            let mut region_cursors = vec![0usize; regions.len()];

            for il in layer_order {
                let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
                let exp_total = g_eb + u_eb + d_eb;
                if exp_total == 0 {
                    continue;
                }
                let mut want = lent_exps_by_layer[il].len();
                let mut placed: Option<(usize, usize)> = None;
                while want > 0 {
                    let g_sz = (want * g_eb).next_multiple_of(256);
                    let u_sz = (want * u_eb).next_multiple_of(256);
                    let d_sz = (want * d_eb).next_multiple_of(256);
                    let need = g_sz + u_sz + d_sz;
                    if let Some((ri, _)) = regions
                        .iter()
                        .enumerate()
                        .find(|&(ri, &(_, cap_b))| cap_b.saturating_sub(region_cursors[ri]) >= need)
                    {
                        placed = Some((ri, want));
                        break;
                    }
                    want -= 1;
                }
                let Some((ri, n_slots)) = placed else {
                    continue;
                };
                let chosen = &lent_exps_by_layer[il][..n_slots];
                let g_sz = (n_slots * g_eb).next_multiple_of(256);
                let u_sz = (n_slots * u_eb).next_multiple_of(256);
                let d_sz = (n_slots * d_eb).next_multiple_of(256);
                let need = g_sz + u_sz + d_sz;
                let off = region_cursors[ri];
                region_cursors[ri] += need;

                let base = unsafe { regions[ri].0.add(off) };
                let gate_ptr = base;
                let up_ptr = unsafe { base.add(g_sz) };
                let down_ptr = unsafe { base.add(g_sz + u_sz) };

                let cpu_moe = layers[il].cpu_moe;
                let g_slice = cpu_moe.gate_slice();
                let u_slice = cpu_moe.up_slice();
                let d_slice = cpu_moe.down_slice();
                let cap = (staging.as_slice().len() / exp_total).max(1);
                let mut lent_e2s_host = vec![-1i32; hp.n_expert];

                let mut slot_i = 0usize;
                for (ci, chunk) in chosen.chunks(cap).enumerate() {
                    if ci > 0 {
                        stream.synchronize()?;
                    }
                    let stg_addr = staging.as_mut_slice().as_mut_ptr() as usize;
                    let g_addr = g_slice.as_ptr() as usize;
                    let u_addr = u_slice.as_ptr() as usize;
                    let d_addr = d_slice.as_ptr() as usize;
                    cpu_pool.dispatch(chunk.len(), |i| {
                        let ex = chunk[i];
                        let dst = (stg_addr + i * exp_total) as *mut u8;
                        unsafe {
                            std::ptr::copy_nonoverlapping((g_addr as *const u8).add(ex * g_eb), dst, g_eb);
                            std::ptr::copy_nonoverlapping((u_addr as *const u8).add(ex * u_eb), dst.add(g_eb), u_eb);
                            std::ptr::copy_nonoverlapping((d_addr as *const u8).add(ex * d_eb), dst.add(g_eb + u_eb), d_eb);
                        }
                    });
                    let stg = staging.as_slice();
                    for (i, &ex) in chunk.iter().enumerate() {
                        let sbase = i * exp_total;
                        unsafe {
                            stream.copy_htod_raw(gate_ptr.add(slot_i * g_eb), &stg[sbase..sbase + g_eb])?;
                            stream.copy_htod_raw(up_ptr.add(slot_i * u_eb), &stg[sbase + g_eb..sbase + g_eb + u_eb])?;
                            stream.copy_htod_raw(
                                down_ptr.add(slot_i * d_eb),
                                &stg[sbase + g_eb + u_eb..sbase + exp_total],
                            )?;
                        }
                        lent_e2s_host[ex] = slot_i as i32;
                        if let Some(ref mut gm) = layers[il].gpu_moe {
                            gm.combined_e2s_host[ex] = DSV41_LENT_BANK_TAG | (slot_i as i32);
                        }
                        slot_i += 1;
                    }
                }
                let mut lent_e2s = DeviceBuffer::<i32>::alloc(hp.n_expert)?;
                lent_e2s.copy_chunk_from_host(0, &lent_e2s_host, &stream)?;
                if let Some(ref mut gm) = layers[il].gpu_moe {
                    gm.combined_e2s.copy_chunk_from_host(0, &gm.combined_e2s_host, &stream)?;
                }
                stream.synchronize()?;

                layers[il].gpu_moe_lent = Some(Dsv41GpuMoeLentBank {
                    gate_ptr,
                    up_ptr,
                    down_ptr,
                    qt_gate: cpu_moe.qt_gate,
                    qt_up: cpu_moe.qt_up,
                    qt_down: cpu_moe.qt_down,
                    exp_to_slot: lent_e2s,
                    exp_to_slot_host: lent_e2s_host,
                    initial_exps: chosen.to_vec(),
                    n_slots,
                    active: true,
                    gate_exp_stride: g_eb,
                    up_exp_stride: u_eb,
                    down_exp_stride: d_eb,
                });
                kv_lent_experts_cap += n_slots;
                kv_lent_bytes += need;
                moe_gpu_experts += n_slots;
            }
            if kv_lent_experts_cap > 0 {
                eprintln!(
                    "DeepSeekV41 KV->Bank B lender: +{} dynamic VRAM experts ({:.1} MiB borrowed from >{}K unused KV tail, watermark={}K)",
                    kv_lent_experts_cap,
                    kv_lent_bytes as f64 / (1024.0 * 1024.0),
                    kv_lent_watermark / 1024,
                    kv_lent_watermark / 1024,
                );
            }
        }
        let kv_lending_active = kv_lent_experts_cap > 0;

        if moe_gpu_experts == hp.n_layer * hp.n_expert {
            let free_post_moe = hip.info()?.free_vram_bytes;
            let mut rem = free_post_moe.saturating_sub(safety_bytes);
            if rem >= output.byte_len() + (64 << 20) {
                let p = output.promote_to_device(&stream)?;
                dense_bytes += p;
                rem = rem.saturating_sub(p);
            }
            if rem >= tok_embd.byte_len() + (64 << 20) {
                let p = tok_embd.promote_to_device(&stream)?;
                dense_bytes += p;
            }
        }

        // Allocate DDR5 Decode Tail Cache (per-layer exact-stride pre-faulted THP AoS slots for lock-free O_DIRECT reads),
        // bounded to ~10 GiB so 4-bit MXFP4/IQ4_XS Path 1 models stay strictly inside 64 GiB DDR5 (`VmSwap = 0`).
        let mem_total_bytes = read_mem_total_bytes();
        let per_slot_all_layers: usize = layer_exp_bytes
            .iter()
            .map(|x| x.3.max(4096).next_multiple_of(4096))
            .sum();
        let tail_slots_per_layer = if mem_total_bytes >= 56usize * 1024 * 1024 * 1024 {
            let (tail_gib_cap, max_spl) = if has_harex_tier || !is_heavy_path1 {
                (13usize, 36usize)
            } else {
                (10usize, 26usize)
            };
            ((tail_gib_cap * 1024 * 1024 * 1024) / per_slot_all_layers.max(1)).clamp(8, max_spl)
        } else if mem_total_bytes >= 32usize * 1024 * 1024 * 1024 {
            ((4usize * 1024 * 1024 * 1024) / per_slot_all_layers.max(1)).clamp(4, 12)
        } else {
            0usize
        };
        let tail_cache_bytes = if tail_slots_per_layer > 0 {
            let tc = Dsv41DecodeTailCache::alloc(
                hp.n_layer,
                hp.n_expert,
                &layer_exp_bytes,
                tail_slots_per_layer,
                &cpu_pool,
            );
            let bytes = tc.byte_len();
            cold_moe
                .direct_io
                .register_pinned_arena(tc.buf.as_slice().as_ptr() as usize, bytes);
            cold_moe.tail_cache = Some(tc);
            bytes
        } else {
            0
        };
        let dspark_host_bytes = dspark.as_ref().map_or(0, |d| d.host_warm_bytes);
        let host_pinned_weight_bytes =
            tok_embd.host_pinned_byte_len() + output.host_pinned_byte_len();
        let is_dual_bank_harex = has_harex_tier || any_hot_bank;
        let reserve_bytes =
            if is_dual_bank_harex && mem_total_bytes >= 58usize * 1024 * 1024 * 1024 {
                (10usize * 1024 + 512) * 1024 * 1024 // 10.50 GiB reserve keeps 1,440 zero-copy GTT slots AND GPU+DDR5 >= 5,600 (VmSwap = 0)
            } else {
                (13usize * 1024 + 256) * 1024 * 1024 // 13.25 GiB OS + ROCm GTT + Engram VFS + free-RAM cushion
            };
        let max_host_pool_gib =
            if is_dual_bank_harex && mem_total_bytes >= 58usize * 1024 * 1024 * 1024 {
                52usize
            } else {
                49usize
            };
        let ddr_budget = mem_total_bytes
            .saturating_sub(reserve_bytes)
            .min(max_host_pool_gib * 1024 * 1024 * 1024)
            .saturating_sub(dspark_host_bytes)
            .saturating_sub(tail_cache_bytes)
            .saturating_sub(host_pinned_weight_bytes)
            .saturating_sub(state_pool.host_pinned_bytes);
        let mut warm_ranges: Vec<(usize, usize)> = Vec::new();
        let mut ddr_warm_count = 0usize;
        let mut contiguous_hot_ranks = 0usize;
        let mut broke_contiguous = false;
        for &ExpertRankEntry { layer, expert } in &rank_table {
            let il = layer as usize;
            let ex = expert as usize;
            if il >= hp.n_layer || ex >= hp.n_expert {
                broke_contiguous = true;
                continue;
            }
            if selected_flags[il][ex] || layers[il].cpu_moe.is_ddr_warm(ex) {
                if !broke_contiguous {
                    contiguous_hot_ranks += 1;
                }
                continue;
            }
            let (g_eb, u_eb, d_eb, exp_b) = layer_exp_bytes[il];
            let cpu_moe = layers[il].cpu_moe;
            if ddr_used + exp_b <= ddr_budget {
                ddr_used += exp_b;
                ddr_warm_count += 1;
                layers[il].cpu_moe.set_ddr_warm(ex);
                let g_base = cpu_moe.gate_slice().as_ptr() as usize;
                let u_base = cpu_moe.up_slice().as_ptr() as usize;
                let d_base = cpu_moe.down_slice().as_ptr() as usize;
                warm_ranges.push((g_base + ex * g_eb, g_eb));
                warm_ranges.push((u_base + ex * u_eb, u_eb));
                warm_ranges.push((d_base + ex * d_eb, d_eb));
                if !broke_contiguous {
                    contiguous_hot_ranks += 1;
                }
            } else {
                broke_contiguous = true;
            }
        }
        let hot_skip_ranks = contiguous_hot_ranks.min(SIDECAR_HOT_SKIP_RANKS);
        for layer in &mut layers {
            if let Some(ref mut gm) = layer.gpu_moe
                && gm.host_res_bits_dev.len() >= 8
            {
                gm.host_res_bits_dev
                    .copy_chunk_from_host(0, &layer.cpu_moe.ddr_warm_bits, &stream)?;
                gm.host_res_bits_cached = layer.cpu_moe.ddr_warm_bits;
            }
        }
        stream.synchronize()?;
        if let Some((sc, s0_io, s1_io)) = build_or_load_cold_sidecar(
            moe_tail_gguf,
            &hp,
            &layers,
            &layer_exp_bytes,
            &rank_table,
            hot_skip_ranks,
            &cold_moe.direct_io,
            &mut staging,
        )? {
            cold_moe.direct_io.attach_sidecar(s0_io, s1_io);
            cold_moe.sidecar = Some(sc);
        }

        if !warm_ranges.is_empty() {
            warm_ranges.sort_unstable_by_key(|&(ptr, _)| ptr);
            let w_addr = warm_ranges.as_ptr() as usize;
            let n_w = warm_ranges.len();
            let n_workers = (cpu_pool.num_workers() + 1).min(n_w);
            let chunk_sz = n_w.div_ceil(n_workers);
            cpu_pool.dispatch(n_workers, |wi| {
                let start = wi * chunk_sz;
                let end = (start + chunk_sz).min(n_w);
                for idx in start..end {
                    let (ptr_addr, len) = unsafe { *(w_addr as *const (usize, usize)).add(idx) };
                    let p = ptr_addr as *const u8;
                    let mut off = 0usize;
                    while off < len {
                        let b = unsafe { std::ptr::read_volatile(p.add(off)) };
                        std::hint::black_box(b);
                        off += 4096;
                    }
                    if len > 0 {
                        let b = unsafe { std::ptr::read_volatile(p.add(len - 1)) };
                        std::hint::black_box(b);
                    }
                }
            });
        }
        // Register a bounded contiguous slice of DDR5-warm experts per layer with ROCm SDMA
        // (`hipHostRegisterReadOnly`) so Regime B `h2d_stream` pulls directly off the cIOD DDR5 UMCs
        // with zero CPU staging bounce, while leaving >30 GiB of RAM elastic (`VmSwap = 0`).
        let warm_reg_gib_cap = std::env::var("AIRIG_HOST_REGISTER_GB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(if mem_total_bytes >= 56usize * 1024 * 1024 * 1024 {
                DEFAULT_HOST_REGISTER_WARM_GIB
            } else {
                0
            });
        let warm_reg_budget_bytes = warm_reg_gib_cap * 1024 * 1024 * 1024;
        let per_layer_reg_budget = if hp.n_layer > 0 {
            warm_reg_budget_bytes / hp.n_layer
        } else {
            0
        };
        let mut warm_host_regs: Vec<HostRegisteredRegion> = Vec::new();
        let mut warm_reg_bytes_total = 0usize;
        if per_layer_reg_budget > 0 {
            for il in 0..hp.n_layer {
                let (g_eb, u_eb, d_eb, exp_b) = layer_exp_bytes[il];
                if exp_b == 0 {
                    continue;
                }
                let max_exps = (per_layer_reg_budget / exp_b).max(1);
                // Prefer non-VRAM DDR5-warm experts first (`!selected_flags[il][ex]`), since those
                // are the hottest misses immediately below VRAM.
                let mut run_start: Option<usize> = None;
                let mut run_end = 0usize;
                for ex in 0..hp.n_expert {
                    if !selected_flags[il][ex] && layers[il].cpu_moe.is_ddr_warm(ex) {
                        if run_start.is_none() {
                            run_start = Some(ex);
                            run_end = ex + 1;
                        } else if ex == run_end && (run_end - run_start.unwrap()) < max_exps {
                            run_end = ex + 1;
                        } else {
                            break;
                        }
                    } else if run_start.is_some() {
                        break;
                    }
                }
                let Some(ex0) = run_start else {
                    continue;
                };
                let cnt = run_end - ex0;
                if cnt < 2 {
                    continue;
                }
                let cm = &mut layers[il].cpu_moe;
                let g_reg = unsafe {
                    HostRegisteredRegion::try_register_ro_4k_inward(
                        cm.gate_ptr + ex0 * g_eb,
                        cnt * g_eb,
                    )
                };
                let u_reg = unsafe {
                    HostRegisteredRegion::try_register_ro_4k_inward(
                        cm.up_ptr + ex0 * u_eb,
                        cnt * u_eb,
                    )
                };
                let d_reg = unsafe {
                    HostRegisteredRegion::try_register_ro_4k_inward(
                        cm.down_ptr + ex0 * d_eb,
                        cnt * d_eb,
                    )
                };
                if let (Some(gr), Some(ur), Some(dr)) = (g_reg, u_reg, d_reg) {
                    cm.gate_reg = gr.addr_range();
                    cm.up_reg = ur.addr_range();
                    cm.down_reg = dr.addr_range();
                    warm_reg_bytes_total += gr.byte_len() + ur.byte_len() + dr.byte_len();
                    warm_host_regs.push(gr);
                    warm_host_regs.push(ur);
                    warm_host_regs.push(dr);
                } else {
                    // KFD rejected RO file-backed mmap registration; stop probing remaining layers.
                    break;
                }
            }
        }
        for il in 0..hp.n_layer {
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let cpu_moe = layers[il].cpu_moe;
            let g_base = cpu_moe.gate_slice().as_ptr() as usize;
            let u_base = cpu_moe.up_slice().as_ptr() as usize;
            let d_base = cpu_moe.down_slice().as_ptr() as usize;
            for ex in 0..hp.n_expert {
                if !selected_flags[il][ex] && !layers[il].cpu_moe.is_ddr_warm(ex) {
                    cold_moe
                        .direct_io
                        .drop_expert_page_cache(&cpu_moe, ex, g_eb, u_eb, d_eb);
                    advise_dontneed_interior_4k(g_base + ex * g_eb, g_eb);
                    advise_dontneed_interior_4k(u_base + ex * u_eb, u_eb);
                    advise_dontneed_interior_4k(d_base + ex * d_eb, d_eb);
                }
            }
        }
        let mut cold_lookahead_exps = vec![Vec::new(); hp.n_layer];
        for &ExpertRankEntry { layer, expert } in &rank_table {
            let il = layer as usize;
            let ex = expert as usize;
            if il < hp.n_layer
                && ex < hp.n_expert
                && !selected_flags[il][ex]
                && !layers[il].cpu_moe.is_ddr_warm(ex)
                && cold_lookahead_exps[il].len() < 16
            {
                cold_lookahead_exps[il].push(ex);
            }
        }
        let mut cold_lookahead = Vec::with_capacity(hp.n_layer);
        for (il, mut list) in cold_lookahead_exps.into_iter().enumerate() {
            if list.is_empty() {
                cold_lookahead.push(None);
                continue;
            }
            if let Some(ref sc) = cold_moe.sidecar {
                list.sort_unstable_by_key(|&ex| {
                    let e = sc.get(il, ex);
                    (e.stripe, e.off_4k, ex)
                });
            }
            cold_lookahead.push(Some(Dsv41LayerLookahead {
                cpu_moe: layers[il].cpu_moe,
                exps: list,
            }));
        }
        cold_moe.cold_lookahead = cold_lookahead;

        let radix_cache = Dsv41DiskRadixKvCache::from_env();
        let mut fp_hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix_bytes = |bs: &[u8]| {
            for &b in bs {
                fp_hash ^= b as u64;
                fp_hash = fp_hash.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix_bytes(b"DSV41_RADIX_KV_FP8_V1");
        mix_bytes(&(hp.n_layer as u64).to_le_bytes());
        mix_bytes(&(hp.n_expert as u64).to_le_bytes());
        mix_bytes(&(vocab_size as u64).to_le_bytes());
        mix_bytes(&(n_dspark_layers as u64).to_le_bytes());
        for &kl in &hp.kv_source_layers {
            mix_bytes(&(kl as u64).to_le_bytes());
        }
        for sh in &gguf.shards {
            let s_len = sh.file().metadata().map(|m| m.len()).unwrap_or(0);
            mix_bytes(&s_len.to_le_bytes());
            mix_bytes(sh.path().to_string_lossy().as_bytes());
        }
        if let Some(ref tg) = tier_gguf {
            mix_bytes(&(moe_hot_mxfp4_experts as u64).to_le_bytes());
            for sh in &tg.shards {
                let s_len = sh.file().metadata().map(|m| m.len()).unwrap_or(0);
                mix_bytes(&s_len.to_le_bytes());
                mix_bytes(sh.path().to_string_lossy().as_bytes());
            }
        }
        if let Some(ref eg) = engram_gguf {
            for sh in &eg.shards {
                let s_len = sh.file().metadata().map(|m| m.len()).unwrap_or(0);
                mix_bytes(&s_len.to_le_bytes());
                mix_bytes(sh.path().to_string_lossy().as_bytes());
            }
        }
        let base_model_radix_fp = dsv41_mix64(fp_hash);

        let tail_reg_bytes = cold_moe
            .tail_cache
            .as_ref()
            .filter(|t| t.is_host_registered())
            .map_or(0, |t| t.byte_len());
        if moe_hot_mxfp4_experts > 0 {
            eprintln!(
                "DeepSeekV41 H-AREX Dual-Bank GPU MoE: {} pinned Native MXFP4 super-hot experts + {} dynamic ClassLRU fast-tier slots = {} / {} GPU experts",
                moe_hot_mxfp4_experts,
                moe_gpu_experts.saturating_sub(moe_hot_mxfp4_experts),
                moe_gpu_experts,
                hp.n_layer * hp.n_expert,
            );
        }
        eprintln!(
            "DeepSeekV41 DDR5 cache: {:.2} GiB warm ({} warm CPU experts + swappable GPU slots, dspark={:.2} GiB, tail_lru={} slots/{:.2} GiB, hreg={:.2}+{:.2} GiB, dio={} ({} workers), sidecar={}, max_chunk={}, max_ctx={}, kv_mode={}, radix_disk={})",
            (ddr_used as f64) / (1024.0 * 1024.0 * 1024.0),
            ddr_warm_count,
            (dspark_host_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            cold_moe.tail_cache.as_ref().map_or(0, |t| t.total_slots()),
            (tail_cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (tail_reg_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (warm_reg_bytes_total as f64) / (1024.0 * 1024.0 * 1024.0),
            cold_moe.direct_io.io_backend_label(),
            DIRECT_IO_S0_WORKERS + DIRECT_IO_S1_WORKERS,
            cold_moe.sidecar.as_ref().map_or("off", |s| if s.dual_stripe { "dual_5_1" } else { "single_s0" }),
            max_chunk_tokens,
            max_ctx,
            if comp_kv_uva { "uva_fp8" } else { "vram_fp8" },
            if radix_cache.is_enabled() { "on" } else { "off" },
        );

        let resolved_mmproj = if cfg.enable_vision {
            cfg.mmproj_path
                .clone()
                .or_else(|| discover_mmproj_for_shards(&cfg.model_shards, hp.n_embd))
        } else {
            None
        };
        let drop_mmproj_cache = total_trunk_bytes >= 100u64 * 1024 * 1024 * 1024;
        let vision = if let Some(ref mp) = resolved_mmproj {
            match StreamedVisionEncoder::open(mp, hp.n_embd, drop_mmproj_cache) {
                Ok(enc) => {
                    eprintln!(
                        "DeepSeekV41 vision enabled: {} (projector={:?}, {} layers, proj_dim={}, drop_page_cache={})",
                        mp.display(),
                        enc.hp.projector_type,
                        enc.hp.n_layer,
                        enc.hp.projection_dim,
                        drop_mmproj_cache,
                    );
                    Some(enc)
                }
                Err(e) => {
                    if cfg.mmproj_path.is_some() {
                        return Err(e);
                    }
                    eprintln!("DeepSeekV41 vision mmproj skipped ({}): {e}", mp.display());
                    None
                }
            }
        } else {
            None
        };
        let mmproj_name = vision.as_ref().and_then(|v| {
            v.path()
                .file_name()
                .and_then(|n| n.to_str())
                .map(ToOwned::to_owned)
        });

        let mut lora = GpuLoraRegistry::new(4);
        if let Some(ref ap) = cfg.adapter_path {
            let key = ap
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("startup");
            lora.load_and_activate(key, ap, hp.n_layer, &stream)?;
        }

        let after_info = hip.info()?;
        let stats = EngineStats {
            device_name: dev_info.name,
            total_vram_mb: after_info.total_vram_bytes / (1024 * 1024),
            free_vram_mb: after_info.free_vram_bytes / (1024 * 1024),
            dense_vram_mb: dense_bytes / (1024 * 1024),
            mtp_vram_mb: dspark_vram / (1024 * 1024),
            moe_gpu_layers,
            moe_total_layers: hp.n_layer,
            moe_gpu_experts,
            moe_total_experts: hp.n_layer * hp.n_expert,
            moe_vram_mb: moe_vram_bytes / (1024 * 1024),
            kv_state_vram_mb: (state_pool.kv_vram_bytes + scratch.vram_bytes + cold_moe.vram_byte_len())
                / (1024 * 1024),
            mtp_enabled: dspark.is_some(),
            qsa_enabled: true,
            moe_lookups: 0,
            moe_hits: 0,
            moe_hit_rate: 1.0,
            drafts_proposed: 0,
            drafts_accepted: 0,
            draft_accept_rate: 0.0,
            vision_enabled: vision.is_some(),
            mmproj_name,
            vision_cache_hits: 0,
            vision_cache_misses: 0,
        };

        let trace_ring = Dsv41GpuTraceRing::new(hp.n_layer)?;
        let trace_ring_b = Dsv41GpuTraceRing::new(hp.n_layer)?;
        let stage_runner = AsyncStageRunner::new(8);
        let identity_vocab = (0..vocab_size as u32).collect();
        Ok(Self {
            ple_gatherer,
            engram_prefetch_tx,
            hp,
            vocab_size,
            tokenizer,
            vocab_bytes,
            cpu_pool,
            stage_runner,
            hip,
            stream,
            d2h_ev,
            probe_ev,
            trace_ring,
            trace_ring_b,
            router_prefetch_enabled,
            psr_cfg,
            kernels,
            state_pool,
            staging,
            scratch,
            cold_moe,
            _warm_host_regs: warm_host_regs,
            slab_ws: None,
            radix_cache,
            base_model_radix_fp,
            last_radix_disk_hit_tokens: 0,
            tok_embd,
            output_norm,
            output,
            screened_head,
            layers,
            dspark,
            vision,
            active_prefill_spans: Vec::new(),
            all_cpu_e2s: vec![-1i32; 512],
            max_chunk_tokens,
            spec_k_default: cfg.spec_k.min(MAX_SPEC_K),
            spec_min_p: cfg.spec_min_p,
            kv_lent_watermark,
            kv_lending_active,
            kv_lent_experts_cap,
            kv_lent_bytes,
            stats,
            lora,
            identity_vocab,
            calib_stats: None,
            _gguf: gguf,
            _tier_gguf: tier_gguf,
            _engram_gguf: engram_gguf,
        })
    }

    /// Reclaim all KV-lent Bank B VRAM experts instantaneously if any session is about to write
    /// past `kv_lent_watermark` (`max_ctx / 4`). Zero `hipMalloc`/`hipFree`; lent experts remain
    /// backed by DDR5/GTT/NVMe so execution falls back seamlessly with `< 0.2 ms` reclaim latency.
    fn ensure_kv_lending_for_len(&mut self, needed_len: usize) -> Result<(), ModelError> {
        if !self.kv_lending_active || self.kv_lent_watermark == 0 || needed_len <= self.kv_lent_watermark {
            return Ok(());
        }
        self.cold_moe.h2d_stream.synchronize()?;
        self.stream.synchronize()?;
        let mut reclaimed = 0usize;
        for layer in &mut self.layers {
            if let Some(ref mut lb) = layer.gpu_moe_lent
                && lb.active
            {
                lb.active = false;
                lb.exp_to_slot_host.fill(-1);
                lb.exp_to_slot
                    .copy_chunk_from_host(0, &lb.exp_to_slot_host, &self.stream)?;
                if let Some(ref mut gm) = layer.gpu_moe {
                    gm.wait_promo_on(&self.stream)?;
                    for slot in &mut gm.combined_e2s_host {
                        if dsv41_comb_is_lent(*slot) {
                            *slot = -1;
                        }
                    }
                    gm.combined_e2s
                        .copy_chunk_from_host(0, &gm.combined_e2s_host, &self.stream)?;
                }
                reclaimed += lb.n_slots;
            }
        }
        self.stream.synchronize()?;
        self.kv_lending_active = false;
        self.stats.moe_gpu_experts = self.stats.moe_gpu_experts.saturating_sub(reclaimed);
        eprintln!(
            "DeepSeekV41 KV->Bank B lender: reclaimed {} lent VRAM experts ({:.1} MiB) for context {} > watermark {}",
            reclaimed,
            self.kv_lent_bytes as f64 / (1024.0 * 1024.0),
            needed_len,
            self.kv_lent_watermark,
        );
        Ok(())
    }

    /// Re-arm KV->Bank B lending once all live sessions are back within `kv_lent_watermark`.
    fn rearm_kv_lending_if_safe(&mut self) {
        if self.kv_lending_active || self.kv_lent_experts_cap == 0 || self.kv_lent_watermark == 0 {
            return;
        }
        let max_live = self
            .state_pool
            .sessions
            .values()
            .map(|s| s.tokens.len())
            .max()
            .unwrap_or(0);
        if max_live > self.kv_lent_watermark {
            return;
        }
        let mut restored = 0usize;
        for layer in &mut self.layers {
            let Some(ref mut lb) = layer.gpu_moe_lent else {
                continue;
            };
            let Some(ref mut gm) = layer.gpu_moe else {
                continue;
            };
            let _ = gm.wait_promo_on(&self.stream);
            let g_eb = lb.gate_exp_stride;
            let u_eb = lb.up_exp_stride;
            let d_eb = lb.down_exp_stride;
            let g_slice = layer.cpu_moe.gate_slice();
            let u_slice = layer.cpu_moe.up_slice();
            let d_slice = layer.cpu_moe.down_slice();
            lb.exp_to_slot_host.fill(-1);
            let mut slot_i = 0usize;
            let mut ok = true;
            for &ex in &lb.initial_exps {
                if gm.combined_e2s_host[ex] >= 0 || slot_i >= lb.n_slots {
                    continue;
                }
                let res = unsafe {
                    self.stream
                        .copy_htod_raw(
                            lb.gate_ptr.add(slot_i * g_eb),
                            &g_slice[ex * g_eb..(ex + 1) * g_eb],
                        )
                        .and_then(|_| {
                            self.stream.copy_htod_raw(
                                lb.up_ptr.add(slot_i * u_eb),
                                &u_slice[ex * u_eb..(ex + 1) * u_eb],
                            )
                        })
                        .and_then(|_| {
                            self.stream.copy_htod_raw(
                                lb.down_ptr.add(slot_i * d_eb),
                                &d_slice[ex * d_eb..(ex + 1) * d_eb],
                            )
                        })
                };
                if res.is_err() {
                    ok = false;
                    break;
                }
                lb.exp_to_slot_host[ex] = slot_i as i32;
                gm.combined_e2s_host[ex] = DSV41_LENT_BANK_TAG | (slot_i as i32);
                slot_i += 1;
            }
            if ok && slot_i > 0 {
                let _ = lb
                    .exp_to_slot
                    .copy_chunk_from_host(0, &lb.exp_to_slot_host, &self.stream);
                let _ = gm
                    .combined_e2s
                    .copy_chunk_from_host(0, &gm.combined_e2s_host, &self.stream);
                lb.active = true;
                restored += slot_i;
            }
        }
        if restored > 0 {
            let _ = self.stream.synchronize();
            self.kv_lending_active = true;
            self.stats.moe_gpu_experts += restored;
        }
    }

    fn forward_trunk_slices(
        &mut self,
        slices: &[BatchSlice],
        all_tokens: &[u32],
        all_pos: &[i32],
        snap_rem_verify: bool,
        is_decode: bool,
    ) -> Result<(), ModelError> {
        let nt = all_tokens.len();
        if nt == 0 || slices.is_empty() {
            return Ok(());
        }
        let max_end_pos = slices
            .iter()
            .map(|s| s.start_pos + s.nt)
            .max()
            .unwrap_or(0);
        self.ensure_kv_lending_for_len(max_end_pos)?;
        assert!(nt <= self.scratch.max_t);
        if is_decode
            && slices.len() == 2
            && self.calib_stats.is_none()
            && self.hp.n_expert <= 512
            && self.hp.n_expert_used <= 16
            && slices[0].nt <= 8
            && slices[1].nt <= 8
            && nt <= REGIME_B_MAX_T
            && self.scratch.use_coherent_mailbox
            && dsv41_pingpong_enabled()
            && self.layers.iter().all(|l| l.gpu_moe.is_some())
        {
            return self.forward_trunk_pingpong_2(slices, all_tokens, all_pos, snap_rem_verify);
        }
        let nt_i = nt as i32;
        let nt_u = nt as u32;
        let n_embd_i = N_EMBD as i32;
        let k = &self.kernels;
        let stream = &self.stream;

        {
            let h_tok = &mut self.scratch.h_token_ids.as_mut_slice()[..nt];
            for (dst, &t) in h_tok.iter_mut().zip(all_tokens.iter()) {
                *dst = t as i32;
            }
            let h_pos = &mut self.scratch.h_pos_ids.as_mut_slice()[..nt];
            h_pos.copy_from_slice(all_pos);
        }
        self.scratch
            .token_ids
            .copy_chunk_from_host(0, &self.scratch.h_token_ids.as_slice()[..nt], stream)?;
        self.scratch
            .pos_ids
            .copy_chunk_from_host(0, &self.scratch.h_pos_ids.as_slice()[..nt], stream)?;

        k.embed_gather(
            stream,
            self.tok_embd.as_u8_ptr(),
            self.scratch.token_ids.as_ptr(),
            self.scratch.cur_norm.as_mut_ptr(),
            n_embd_i,
            self.tok_embd.qt,
            nt_i,
        )?;
        let chunk_has_vl = !is_decode
            && !self.active_prefill_spans.is_empty()
            && slices.iter().any(|sl| {
                let sl_end = sl.start_pos + sl.nt;
                self.active_prefill_spans.iter().any(|(sp_start, enc)| {
                    let sp_end = *sp_start + enc.n_tokens;
                    sp_end > sl.start_pos && *sp_start < sl_end
                })
            });
        if !is_decode && !self.active_prefill_spans.is_empty() {
            let abs_refs: Vec<(usize, &EncodedImageEmbeddings)> = self
                .active_prefill_spans
                .iter()
                .map(|(off, arc)| (*off, arc.as_ref()))
                .collect();
            for sl in slices {
                overwrite_chunk_media_spans(
                    k,
                    stream,
                    unsafe { self.scratch.cur_norm.as_mut_ptr().add(sl.row_off * N_EMBD) },
                    unsafe {
                        (self.scratch.x_hc_b.as_mut_ptr() as *mut u16).add(sl.row_off * N_EMBD)
                    },
                    sl.start_pos,
                    sl.nt,
                    N_EMBD,
                    &abs_refs,
                )?;
            }
        }
        k.repeat_hc(
            stream,
            self.scratch.cur_norm.as_ptr(),
            self.scratch.x_hc_a.as_mut_ptr(),
            n_embd_i,
            HC_COUNT as i32,
            nt_i,
        )?;

        let mut use_a = true;
        let mut has_prev = false;
        let kq_scale = (COMP_DIM as f32).sqrt().recip();
        let cand_top_k = self.hp.index_cand_top_k_blocks;
        let top_k_idx = self.hp.index_top_k;
        let has_dspark = self.dspark.is_some();

        if let Some(ref tx) = self.engram_prefetch_tx {
            for &ple_layer in &self.hp.ple_layers {
                if let Some(ple_idx) = self.hp.ple_layer_idx(ple_layer) {
                    let mut pref_idxs = Vec::new();
                    for sl in slices {
                        if let Some(sess) = self.state_pool.get_session(&sl.session_id) {
                            let sub_toks = &all_tokens[sl.row_off..sl.row_off + sl.nt];
                            let hist = &sess.tokens[..sl.start_pos];
                            pref_idxs.extend_from_slice(&compute_engram_indices(
                                &self.hp, ple_idx, sub_toks, hist,
                            ));
                        }
                    }
                    if !pref_idxs.is_empty() {
                        let _ = tx.try_send(pref_idxs);
                    }
                }
            }
        }

        let gpu_layer_trace = airig_trace::layer_trace_enabled();
        if gpu_layer_trace && !self.trace_ring.armed {
            self.trace_ring.arm(stream)?;
        }

        let mut x_hc_norm_ready = false;
        for il in 0..self.hp.n_layer {
            airig_trace::set_current_step_and_layer(None, Some(il as u16));
            let (freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow) =
                self.hp.layer_rope_params(il);
            let clamp_exp = *self.hp.swiglu_clamp_exp.get(il).unwrap_or(&10.0);
            let clamp_sh = *self.hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0);

            // Engram injection BEFORE layer norm when enabled
            if let (Some(engram), Some(ple)) = (&self.layers[il].engram, &self.ple_gatherer) {
                let cols_dim = self.hp.ple_cols_per_layer() * self.hp.ple_head_dim;
                let eng_slot = engram.ple_idx & 1;
                {
                    let _eg_sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::HostCore0,
                        "engram_gather",
                        Some(il as u16),
                    );
                    let dst_all = &mut self.scratch.h_engram_in[eng_slot].as_mut_slice()[..nt * cols_dim];
                    for sl in slices {
                        let sess = self.state_pool.get_session(&sl.session_id).unwrap();
                        let sub_toks = &all_tokens[sl.row_off..sl.row_off + sl.nt];
                        let hist = &sess.tokens[..sl.start_pos];
                        let dst_sl = &mut dst_all[sl.row_off * cols_dim..(sl.row_off + sl.nt) * cols_dim];
                        ple.gather_token_engram_f32_into(&self.hp, engram.ple_idx, sub_toks, hist, &self.cpu_pool, dst_sl);
                    }
                }
                if gpu_layer_trace && self.trace_ring.armed {
                    self.trace_ring.ev_layer_start[il].record(stream)?;
                }
                self.scratch.engram_in.copy_chunk_from_host(
                    0,
                    &self.scratch.h_engram_in[eng_slot].as_slice()[..nt * cols_dim],
                    stream,
                )?;
                k.gemm_quant(
                    stream,
                    engram.kv.as_u8_ptr(),
                    self.scratch.engram_in.as_ptr(),
                    self.scratch.engram_proj.as_mut_ptr(),
                    ((HC_COUNT + 1) * N_EMBD) as i32,
                    cols_dim as i32,
                    engram.kv.qt,
                    nt_u,
                )?;
                let cur_hc_mut = if use_a {
                    self.scratch.x_hc_a.as_mut_ptr()
                } else {
                    self.scratch.x_hc_b.as_mut_ptr()
                };
                k.dsv41_engram_inject(
                    stream,
                    cur_hc_mut,
                    self.scratch.engram_proj.as_ptr(),
                    engram.gate.as_f32_ptr(),
                    n_embd_i,
                    self.hp.rms_norm_eps,
                    nt_i,
                )?;
                x_hc_norm_ready = false;
            } else if gpu_layer_trace && self.trace_ring.armed {
                self.trace_ring.ev_layer_start[il].record(stream)?;
            }

            // DSpark target hidden-state taps on layers [37, 38, 39]
            if has_dspark
                && let Some(tap_idx) = self
                    .dspark
                    .as_ref()
                    .and_then(|d| d.dhp.target_layers.iter().position(|&tl| tl == il))
                && tap_idx < DSPARK_TARGET_TAPS
            {
                let cur_hc = if use_a {
                    self.scratch.x_hc_a.as_ptr()
                } else {
                    self.scratch.x_hc_b.as_ptr()
                };
                k.mhc_mean_4(
                    stream,
                    cur_hc,
                    self.scratch.dspark_tap[tap_idx].as_mut_ptr(),
                    n_embd_i,
                    nt_i,
                )?;
            }

            // Lagged mHC Pre-Attn
            let mut row_local_pos_packed = 0u64;
            if slices.len() > 1 && nt <= 16 {
                for sl in slices {
                    for j in 0..sl.nt {
                        let flat = sl.row_off + j;
                        if flat < 16 {
                            row_local_pos_packed |= ((j.min(14) + 1) as u64) << (flat * 4);
                        }
                    }
                }
            }
            let total_gpu_moe_il = self.layers[il]
                .gpu_moe_hot
                .as_ref()
                .map_or(0, |h| h.n_slots)
                + self.layers[il]
                    .gpu_moe
                    .as_ref()
                    .map_or(0, |g| g.slot_to_exp.len());
            let probe_active = (self.router_prefetch_enabled
                || (self.psr_cfg.enabled && self.psr_cfg.hw_prefetch && is_decode))
                && !chunk_has_vl
                && (!self.psr_cfg.enabled || is_decode)
                && nt <= REGIME_B_MAX_T
                && self.calib_stats.is_none()
                && self.layers[il].gpu_moe.is_some()
                && total_gpu_moe_il < self.hp.n_expert;
            let probe_use_psr = probe_active
                && self.psr_cfg.enabled
                && is_decode
                && self.hp.n_expert <= 512
                && self.hp.n_expert_used <= 16;
            if probe_use_psr {
                let mut host_bits = self.layers[il].cpu_moe.ddr_warm_bits;
                if let Some(ref tc) = self.cold_moe.tail_cache
                    && il < tc.res_bits.len()
                {
                    for (dst, &src) in host_bits.iter_mut().zip(tc.res_bits[il].iter()) {
                        *dst |= src;
                    }
                }
                if let Some(ref mut gm) = self.layers[il].gpu_moe
                    && gm.host_res_bits_dev.len() >= 8
                    && host_bits != gm.host_res_bits_cached
                {
                    gm.host_res_bits_dev
                        .copy_chunk_from_host(0, &host_bits, stream)?;
                    gm.host_res_bits_cached = host_bits;
                }
            }
            {
                let (cur_hc, next_hc) = if use_a {
                    (self.scratch.x_hc_a.as_ptr(), self.scratch.x_hc_b.as_mut_ptr())
                } else {
                    (self.scratch.x_hc_b.as_ptr(), self.scratch.x_hc_a.as_mut_ptr())
                };
                let layer = &self.layers[il];
                if !x_hc_norm_ready {
                    k.rmsnorm_noweight(
                        stream,
                        cur_hc,
                        self.scratch.x_hc_norm.as_mut_ptr(),
                        nt_i,
                        HC_FLAT_DIM as i32,
                        self.hp.rms_norm_eps,
                    )?;
                }
                gemm_f32_exact(
                    k,
                    stream,
                    &layer.hc_attn_fn,
                    self.scratch.x_hc_norm.as_ptr(),
                    self.scratch.hc_mixes.as_mut_ptr(),
                    24,
                    HC_FLAT_DIM as i32,
                    nt_u,
                )?;
                k.dsv41_hc_sinkhorn(
                    stream,
                    self.scratch.hc_mixes.as_ptr(),
                    layer.hc_attn_scale.as_f32_ptr(),
                    layer.hc_attn_base.as_f32_ptr(),
                    self.scratch.hc_pre_attn.as_mut_ptr(),
                    self.scratch.hc_post.as_mut_ptr(),
                    self.scratch.hc_comb.as_mut_ptr(),
                    self.hp.hc_eps,
                    self.hp.hc_sinkhorn_iters as i32,
                    nt_i,
                )?;
                if probe_active {
                    let n_exp_i = self.hp.n_expert as i32;
                    let top_k_i = self.hp.n_expert_used as i32;
                    let topk_len = nt * self.hp.n_expert_used;
                    k.dsv41_hc_apply_pre(
                        stream,
                        cur_hc,
                        self.scratch.hc_pre_attn.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.scratch.cur_norm.as_mut_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_i,
                    )?;
                    gemm_f32_exact(
                        k,
                        stream,
                        &layer.gate_inp,
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.router_logits.as_mut_ptr(),
                        n_exp_i,
                        n_embd_i,
                        nt_u,
                    )?;
                    if self.hp.n_expert <= 512
                        && self.hp.n_expert_used <= 16
                        && let Some(ref gm) = layer.gpu_moe
                    {
                        gm.wait_promo_on(stream)?;
                        if probe_use_psr && gm.host_res_bits_dev.len() >= 8 {
                            // Predict the exact PSR-steered expert set before Attention so `P2a`
                            // (dual-NVMe `io_uring`) and `P2b` (PCIe `h2d_stream`) overlap the
                            // full Attention window with >90% precision without changing routing.
                            k.moe_topk_sqrtsoftplus_psr_buckets_pack_seq(
                                stream,
                                self.scratch.router_logits.as_ptr(),
                                layer.exp_probs_b.as_f32_ptr(),
                                gm.combined_e2s.as_ptr(),
                                gm.combined_e2s.as_ptr(),
                                gm.host_res_bits_dev.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                self.scratch.probe_top_idx.as_mut_ptr(),
                                self.scratch.probe_top_wts.as_mut_ptr(),
                                self.scratch.act_slots.as_mut_ptr(),
                                self.scratch.bkt_offs.as_mut_ptr(),
                                self.scratch.bkt_assigns.as_mut_ptr(),
                                self.scratch.d_n_act.as_mut_ptr(),
                                self.scratch.d_miss.as_mut_ptr(),
                                self.scratch.h_probe_xfer.as_mut_ptr(),
                                std::ptr::null_mut(),
                                0u32,
                                n_exp_i,
                                top_k_i,
                                self.hp.expert_weights_norm,
                                self.hp.expert_weights_scale,
                                nt_i,
                                self.psr_cfg.lambda_host,
                                self.psr_cfg.lambda_vram,
                                self.psr_cfg.draft_slope,
                                self.psr_cfg.cold_min_p_ratio,
                                self.psr_cfg.cold_skip_w,
                                self.psr_cfg.nvme_budget as i32,
                                self.psr_cfg.pci_budget as i32,
                                self.psr_cfg.protect_top_j as i32,
                                self.psr_cfg.protect_rows as i32,
                                row_local_pos_packed,
                            )?;
                        } else {
                            k.moe_topk_sqrtsoftplus_buckets_pack(
                                stream,
                                self.scratch.router_logits.as_ptr(),
                                layer.exp_probs_b.as_f32_ptr(),
                                gm.exp_to_slot.as_ptr(),
                                self.scratch.probe_top_idx.as_mut_ptr(),
                                self.scratch.probe_top_wts.as_mut_ptr(),
                                self.scratch.act_slots.as_mut_ptr(),
                                self.scratch.bkt_offs.as_mut_ptr(),
                                self.scratch.bkt_assigns.as_mut_ptr(),
                                self.scratch.d_n_act.as_mut_ptr(),
                                self.scratch.d_miss.as_mut_ptr(),
                                self.scratch.h_probe_xfer.as_mut_ptr(),
                                n_exp_i,
                                top_k_i,
                                self.hp.expert_weights_norm,
                                self.hp.expert_weights_scale,
                                nt_i,
                            )?;
                        }
                    } else {
                        k.moe_topk_sqrtsoftplus_bias(
                            stream,
                            self.scratch.router_logits.as_ptr(),
                            layer.exp_probs_b.as_f32_ptr(),
                            self.scratch.probe_top_idx.as_mut_ptr(),
                            self.scratch.probe_top_wts.as_mut_ptr(),
                            nt_i,
                            n_exp_i,
                            top_k_i,
                            self.hp.expert_weights_norm,
                            self.hp.expert_weights_scale,
                        )?;
                        k.moe_pack_meta_d2h(
                            stream,
                            self.scratch.d_miss.as_ptr(),
                            self.scratch.probe_top_idx.as_ptr(),
                            self.scratch.probe_top_wts.as_ptr(),
                            self.scratch.h_probe_xfer.as_mut_ptr(),
                            topk_len as i32,
                        )?;
                    }
                    self.probe_ev.record(stream)?;
                }
                let pre_prev = if has_prev {
                    self.scratch.hc_pre_ffn.as_ptr()
                } else {
                    std::ptr::null()
                };
                k.dsv41_hc_apply_pre(
                    stream,
                    cur_hc,
                    pre_prev,
                    layer.attn_norm.as_f32_ptr(),
                    self.scratch.cur_norm.as_mut_ptr(),
                    n_embd_i,
                    self.hp.rms_norm_eps,
                    nt_i,
                )?;

                // Batched Q & KV projections + tail-64 RoPE (fuse q_a + kv reading cur_norm once when nt <= 12)
                if nt <= 12 && layer.q_a.qt == layer.kv.qt {
                    k.gemm_quant_dual(
                        stream,
                        layer.q_a.as_u8_ptr(),
                        self.scratch.q_a_buf.as_mut_ptr(),
                        self.hp.q_lora_rank as i32,
                        layer.q_a.qt,
                        layer.kv.as_u8_ptr(),
                        self.scratch.kv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        layer.kv.qt,
                        self.scratch.cur_norm.as_ptr(),
                        n_embd_i,
                        nt_u,
                    )?;
                } else {
                    k.gemm_quant(
                        stream,
                        layer.q_a.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.q_a_buf.as_mut_ptr(),
                        self.hp.q_lora_rank as i32,
                        n_embd_i,
                        layer.q_a.qt,
                        nt_u,
                    )?;
                    k.gemm_quant(
                        stream,
                        layer.kv.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.kv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        n_embd_i,
                        layer.kv.qt,
                        nt_u,
                    )?;
                }
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.q_a_buf.as_ptr(),
                    layer.q_a_norm.as_f32_ptr(),
                    self.scratch.q_a_norm.as_mut_ptr(),
                    nt_u,
                    self.hp.q_lora_rank as i32,
                    1,
                    self.hp.rms_norm_eps,
                )?;
                k.gemm_quant(
                    stream,
                    layer.q_b.as_u8_ptr(),
                    self.scratch.q_a_norm.as_ptr(),
                    self.scratch.q_buf.as_mut_ptr(),
                    (self.hp.n_head * COMP_DIM) as i32,
                    self.hp.q_lora_rank as i32,
                    layer.q_b.qt,
                    nt_u,
                )?;
                k.dsv41_rope_tail(
                    stream,
                    self.scratch.q_buf.as_mut_ptr(),
                    self.scratch.pos_ids.as_ptr(),
                    self.hp.n_head as i32,
                    COMP_DIM as i32,
                    self.hp.rope_dim as i32,
                    freq_base,
                    yarn_scale,
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                    false,
                    nt_i,
                )?;

                k.dsv41_rmsnorm_rope_store_kv_fp16(
                    stream,
                    self.scratch.kv_buf.as_ptr(),
                    layer.kv_a_norm.as_f32_ptr(),
                    self.scratch.pos_ids.as_ptr(),
                    self.scratch.kv_norm.as_mut_ptr(),
                    self.scratch.raw_kv_batch.as_mut_ptr(),
                    self.hp.rope_dim as i32,
                    freq_base,
                    yarn_scale,
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                    self.hp.rms_norm_eps,
                    nt_i,
                )?;

                // Batched KV compression projection when `il` is a kv_source_layer
                if let Some(ref kv_prod) = layer.kv_prod {
                    k.gemm_quant(
                        stream,
                        kv_prod.comp_kv.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.ckv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        n_embd_i,
                        kv_prod.comp_kv.qt,
                        nt_u,
                    )?;
                    if let Some(ref cgate) = kv_prod.comp_gate {
                        k.gemm_quant(
                            stream,
                            cgate.as_u8_ptr(),
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.cgate_buf.as_mut_ptr(),
                            COMP_DIM as i32,
                            n_embd_i,
                            cgate.qt,
                            nt_u,
                        )?;
                    }
                    for sl in slices {
                        let rslot = sl.recr_slot;
                        let slot = &mut self.state_pool.slots[rslot];
                        let kv_idx = kv_prod.kv_idx;
                        let new_end = sl.start_pos + sl.nt;
                        if kv_prod.ratio == 2 {
                            if snap_rem_verify && kv_idx < COMP_REM_COUNT {
                                let stride_b = (MAX_VERIFY_K + 2) * COMP_DIM;
                                unsafe {
                                    hip_copy_d2d_f32(
                                        self.state_pool.verify_rem_ckv_snap[rslot]
                                            .as_mut_ptr()
                                            .add(kv_idx * stride_b),
                                        slot.comp_rem_ckv[kv_idx].as_ptr(),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                    hip_copy_d2d_f32(
                                        self.state_pool.verify_rem_cgate_snap[rslot]
                                            .as_mut_ptr()
                                            .add(kv_idx * stride_b),
                                        slot.comp_rem_cgate[kv_idx].as_ptr(),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                    let save_rows = sl.nt.min(MAX_VERIFY_K + 1);
                                    hip_copy_d2d_f32(
                                        self.state_pool.verify_rem_ckv_snap[rslot]
                                            .as_mut_ptr()
                                            .add(kv_idx * stride_b + COMP_DIM),
                                        self.scratch.ckv_buf.as_ptr().add(sl.row_off * COMP_DIM),
                                        save_rows * COMP_DIM,
                                        stream,
                                    )?;
                                    hip_copy_d2d_f32(
                                        self.state_pool.verify_rem_cgate_snap[rslot]
                                            .as_mut_ptr()
                                            .add(kv_idx * stride_b + COMP_DIM),
                                        self.scratch.cgate_buf.as_ptr().add(sl.row_off * COMP_DIM),
                                        save_rows * COMP_DIM,
                                        stream,
                                    )?;
                                }
                            }
                            let old_blocks = sl.start_pos / 2;
                            let new_total = new_end / 2;
                            let n_new_blocks = new_total.saturating_sub(old_blocks);
                            if n_new_blocks > 0 {
                                k.dsv41_compressor_pool_r2_fp8(
                                    stream,
                                    unsafe { self.scratch.ckv_buf.as_ptr().add(sl.row_off * COMP_DIM) },
                                    unsafe { self.scratch.cgate_buf.as_ptr().add(sl.row_off * COMP_DIM) },
                                    kv_prod.comp_norm.as_f32_ptr(),
                                    slot.comp_rem_ckv[kv_idx].as_ptr(),
                                    slot.comp_rem_cgate[kv_idx].as_ptr(),
                                    self.scratch.comp_latent.as_mut_ptr(),
                                    slot.comp_kv_fp8[kv_idx].as_mut_ptr(),
                                    slot.comp_kv_scale[kv_idx].as_mut_ptr(),
                                    COMP_DIM as i32,
                                    sl.start_pos as i32,
                                    self.hp.rope_dim as i32,
                                    freq_base,
                                    yarn_scale,
                                    orig_ctx,
                                    beta_fast,
                                    beta_slow,
                                    self.hp.rms_norm_eps,
                                    n_new_blocks as i32,
                                )?;
                                let pos_base = kv_idx * self.scratch.max_t + sl.row_off;
                                {
                                    let h_blk = &mut self.scratch.h_idx_pos_tmp.as_mut_slice()
                                        [pos_base..pos_base + n_new_blocks];
                                    for (j, dst) in h_blk.iter_mut().enumerate() {
                                        *dst = ((old_blocks + j) * 2) as i32;
                                    }
                                }
                                self.scratch.idx_pos_tmp.copy_chunk_from_host(
                                    0,
                                    &self.scratch.h_idx_pos_tmp.as_slice()
                                        [pos_base..pos_base + n_new_blocks],
                                    stream,
                                )?;
                                k.gemm_quant(
                                    stream,
                                    kv_prod.idx_attn_k.as_u8_ptr(),
                                    self.scratch.comp_latent.as_ptr(),
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    IDX_DIM as i32,
                                    COMP_DIM as i32,
                                    kv_prod.idx_attn_k.qt,
                                    n_new_blocks as u32,
                                )?;
                                k.rmsnorm_grouped(
                                    stream,
                                    self.scratch.idx_k_tmp.as_ptr(),
                                    kv_prod.idx_k_norm.as_f32_ptr(),
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    n_new_blocks as u32,
                                    IDX_DIM as i32,
                                    1,
                                    self.hp.rms_norm_eps,
                                )?;
                                k.dsv41_rope_tail(
                                    stream,
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    self.scratch.idx_pos_tmp.as_ptr(),
                                    1,
                                    IDX_DIM as i32,
                                    self.hp.rope_dim as i32,
                                    freq_base,
                                    yarn_scale,
                                    orig_ctx,
                                    beta_fast,
                                    beta_slow,
                                    false,
                                    n_new_blocks as i32,
                                )?;
                                k.dsv41_store_kv_fp8(
                                    stream,
                                    self.scratch.idx_k_tmp.as_ptr(),
                                    slot.idx_k_fp8[kv_idx].as_mut_ptr(),
                                    slot.idx_k_scale[kv_idx].as_mut_ptr(),
                                    old_blocks as i32,
                                    IDX_DIM as i32,
                                    n_new_blocks as i32,
                                )?;
                            }
                            if (new_end & 1) == 1 {
                                unsafe {
                                    hip_copy_d2d_f32(
                                        slot.comp_rem_ckv[kv_idx].as_mut_ptr(),
                                        self.scratch.ckv_buf.as_ptr().add((sl.row_off + sl.nt - 1) * COMP_DIM),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                    hip_copy_d2d_f32(
                                        slot.comp_rem_cgate[kv_idx].as_mut_ptr(),
                                        self.scratch.cgate_buf.as_ptr().add((sl.row_off + sl.nt - 1) * COMP_DIM),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                }
                            }
                        } else {
                            // `ratio == 1` (Layer 20): norm -> `comp_latent`, store RoPE'd `comp_kv`, compute `idx_k`
                            k.rmsnorm_grouped(
                                stream,
                                unsafe { self.scratch.ckv_buf.as_ptr().add(sl.row_off * COMP_DIM) },
                                kv_prod.comp_norm.as_f32_ptr(),
                                self.scratch.comp_latent.as_mut_ptr(),
                                sl.nt as u32,
                                COMP_DIM as i32,
                                1,
                                self.hp.rms_norm_eps,
                            )?;
                            // `idx_k` from un-RoPE'd `comp_latent`
                            k.gemm_quant(
                                stream,
                                kv_prod.idx_attn_k.as_u8_ptr(),
                                self.scratch.comp_latent.as_ptr(),
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                IDX_DIM as i32,
                                COMP_DIM as i32,
                                kv_prod.idx_attn_k.qt,
                                sl.nt as u32,
                            )?;
                            k.rmsnorm_grouped(
                                stream,
                                self.scratch.idx_k_tmp.as_ptr(),
                                kv_prod.idx_k_norm.as_f32_ptr(),
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                sl.nt as u32,
                                IDX_DIM as i32,
                                1,
                                self.hp.rms_norm_eps,
                            )?;
                            k.dsv41_rope_tail(
                                stream,
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                unsafe { self.scratch.pos_ids.as_ptr().add(sl.row_off) },
                                1,
                                IDX_DIM as i32,
                                self.hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                false,
                                sl.nt as i32,
                            )?;
                            k.dsv41_store_kv_fp8(
                                stream,
                                self.scratch.idx_k_tmp.as_ptr(),
                                slot.idx_k_fp8[kv_idx].as_mut_ptr(),
                                slot.idx_k_scale[kv_idx].as_mut_ptr(),
                                sl.start_pos as i32,
                                IDX_DIM as i32,
                                sl.nt as i32,
                            )?;
                            // Now RoPE `comp_latent` in place and store `comp_kv`
                            k.dsv41_rope_tail(
                                stream,
                                self.scratch.comp_latent.as_mut_ptr(),
                                unsafe { self.scratch.pos_ids.as_ptr().add(sl.row_off) },
                                1,
                                COMP_DIM as i32,
                                self.hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                false,
                                sl.nt as i32,
                            )?;
                            k.dsv41_store_kv_fp8(
                                stream,
                                self.scratch.comp_latent.as_ptr(),
                                slot.comp_kv_fp8[kv_idx].as_mut_ptr(),
                                slot.comp_kv_scale[kv_idx].as_mut_ptr(),
                                sl.start_pos as i32,
                                COMP_DIM as i32,
                                sl.nt as i32,
                            )?;
                        }
                    }
                }

                // Lightning Indexer query + scoring + top-k when `il` is in `index_source_layers`
                let layer_ratio = self.hp.compress_ratios[il];
                let max_end_pos = slices.iter().map(|s| s.start_pos + s.nt).max().unwrap_or(0);
                let any_need_indexer = layer_ratio > 0
                    && max_end_pos.saturating_sub(1) >= SWA_WINDOW
                    && (max_end_pos / layer_ratio) > 0;
                if let Some(ref idx_q) = layer.idx_query
                    && any_need_indexer
                {
                    k.gemm_quant(
                        stream,
                        idx_q.attn_q_b.as_u8_ptr(),
                        self.scratch.q_a_norm.as_ptr(),
                        self.scratch.idx_q_buf.as_mut_ptr(),
                        (IDX_HEADS * IDX_DIM) as i32,
                        self.hp.q_lora_rank as i32,
                        idx_q.attn_q_b.qt,
                        nt_u,
                    )?;
                    k.dsv41_rope_tail(
                        stream,
                        self.scratch.idx_q_buf.as_mut_ptr(),
                        self.scratch.pos_ids.as_ptr(),
                        IDX_HEADS as i32,
                        IDX_DIM as i32,
                        self.hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        false,
                        nt_i,
                    )?;
                    k.gemm_quant(
                        stream,
                        idx_q.proj.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.idx_w_buf.as_mut_ptr(),
                        IDX_HEADS as i32,
                        n_embd_i,
                        idx_q.proj.qt,
                        nt_u,
                    )?;
                    let kv_src_layer = self.hp.kv_src_of_layer[il];
                    let kv_idx = self
                        .hp
                        .kv_source_layers
                        .iter()
                        .position(|&l| l == kv_src_layer)
                        .unwrap_or(0);
                    let cand_bs = self.hp.index_cand_block_size.max(1);
                    let mut cand_off_acc = 0usize;
                    let is_cand_src = self.hp.index_cand_source_layer == Some(il);
                    let use_cand_mask =
                        self.hp.index_cand_source_layer.is_some_and(|c| il > c);
                    let cand_src_ratio = self
                        .hp
                        .index_cand_source_layer
                        .and_then(|c| self.hp.compress_ratios.get(c).copied())
                        .unwrap_or(1)
                        .max(1);
                    let w_scale = ((IDX_HEADS * IDX_DIM) as f32).sqrt().recip();
                    for sl in slices {
                        let n_comp = (sl.start_pos + sl.nt) / layer_ratio;
                        if sl.start_pos + sl.nt <= SWA_WINDOW || n_comp == 0 {
                            continue;
                        }
                        let slot = &self.state_pool.slots[sl.recr_slot];
                        let n_comp_cand_src = (sl.start_pos + sl.nt) / cand_src_ratio;
                        let n_cand_blocks = n_comp_cand_src.div_ceil(cand_bs).max(1);
                        let need_cand = (is_cand_src || use_cand_mask) && n_cand_blocks > cand_top_k;
                        let slice_cand_base = cand_off_acc;
                        if need_cand {
                            cand_off_acc += sl.nt * n_cand_blocks;
                        }
                        let mut q0 = 0usize;
                        while q0 < sl.nt {
                            let q_nt = (sl.nt - q0).min(self.scratch.idx_q_tile);
                            let row_base = sl.row_off + q0;
                            let scores_ptr = self.scratch.idx_scores.as_mut_ptr();
                            let cand_mask_ptr = if use_cand_mask && n_cand_blocks > cand_top_k {
                                unsafe {
                                    self.scratch
                                        .idx_cand_mask
                                        .as_ptr()
                                        .add(slice_cand_base + q0 * n_cand_blocks)
                                }
                            } else {
                                std::ptr::null()
                            };
                            k.dsv41_indexer_score_fp8(
                                stream,
                                unsafe { self.scratch.idx_q_buf.as_ptr().add(row_base * IDX_HEADS * IDX_DIM) },
                                unsafe { self.scratch.idx_w_buf.as_ptr().add(row_base * IDX_HEADS) },
                                slot.idx_k_fp8[kv_idx].as_ptr(),
                                slot.idx_k_scale[kv_idx].as_ptr(),
                                cand_mask_ptr,
                                unsafe { self.scratch.pos_ids.as_ptr().add(row_base) },
                                scores_ptr,
                                self.scratch.idx_score_stride as i32,
                                n_comp as i32,
                                IDX_HEADS as i32,
                                layer_ratio as i32,
                                SWA_WINDOW as i32,
                                cand_bs as i32,
                                n_cand_blocks as i32,
                                w_scale,
                                q_nt as i32,
                            )?;
                            if is_cand_src && n_cand_blocks > cand_top_k {
                                let cand_scores_ptr = self.scratch.idx_cand_scores.as_mut_ptr();
                                let cand_mask_mut = unsafe {
                                    self.scratch
                                        .idx_cand_mask
                                        .as_mut_ptr()
                                        .add(slice_cand_base + q0 * n_cand_blocks)
                                };
                                k.dsv41_indexer_cand_pool(
                                    stream,
                                    scores_ptr,
                                    cand_scores_ptr,
                                    self.scratch.idx_score_stride as i32,
                                    n_comp as i32,
                                    n_cand_blocks as i32,
                                    cand_bs as i32,
                                    q_nt as i32,
                                )?;
                                k.dsv41_radix_topk(
                                    stream,
                                    cand_scores_ptr,
                                    std::ptr::null_mut(),
                                    cand_mask_mut,
                                    n_cand_blocks as i32,
                                    n_cand_blocks as i32,
                                    cand_top_k as i32,
                                    q_nt as i32,
                                    -1e20,
                                )?;
                            }
                            k.dsv41_radix_topk(
                                stream,
                                scores_ptr,
                                unsafe { self.scratch.idx_sel.as_mut_ptr().add(row_base * IDX_TOP_K) },
                                std::ptr::null_mut(),
                                self.scratch.idx_score_stride as i32,
                                n_comp as i32,
                                top_k_idx as i32,
                                q_nt as i32,
                                -1e20,
                            )?;
                            q0 += q_nt;
                        }
                    }
                }

                // Per-slice MLA-512 attention and raw KV ring commit
                let kv_src_layer = self.hp.kv_src_of_layer[il];
                let kv_src_idx = self
                    .hp
                    .kv_source_layers
                    .iter()
                    .position(|&l| l == kv_src_layer)
                    .unwrap_or(0);
                static USE_MLA_SPLITK: OnceLock<bool> = OnceLock::new();
                let allow_splitk = *USE_MLA_SPLITK.get_or_init(|| {
                    std::env::var("AIRIG_DISABLE_MLA_SPLITK")
                        .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                        .unwrap_or(true)
                });
                for sl in slices {
                    let slot = &mut self.state_pool.slots[sl.recr_slot];
                    let n_comp = if layer_ratio > 0 {
                        (sl.start_pos + sl.nt) / layer_ratio
                    } else {
                        0
                    };
                    let use_comp = layer_ratio > 0
                        && (sl.start_pos + sl.nt) > SWA_WINDOW
                        && n_comp > 0;
                    let (comp_kv_ptr, comp_sc_ptr, sel_ptr, max_sel, comp_cap) = if use_comp {
                        (
                            slot.comp_kv_fp8[kv_src_idx].as_ptr(),
                            slot.comp_kv_scale[kv_src_idx].as_ptr(),
                            unsafe { self.scratch.idx_sel.as_ptr().add(sl.row_off * IDX_TOP_K) },
                            top_k_idx as i32,
                            n_comp as i32,
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 0)
                    };
                    let n_splits: usize = if allow_splitk
                        && self.hp.n_head >= 16
                        && sl.nt <= 8
                        && (use_comp || sl.start_pos >= 64)
                    {
                        match sl.nt {
                            1 => 8,
                            2..=6 => 4,
                            _ => 2,
                        }
                    } else {
                        0
                    };
                    let need_part_o = n_splits * sl.nt * self.hp.n_head * COMP_DIM;
                    let need_part_ml = n_splits * sl.nt * self.hp.n_head * 2;
                    let sl_attn_raw = unsafe {
                        self.scratch
                            .attn_raw
                            .as_mut_ptr()
                            .add(sl.row_off * self.hp.n_head * COMP_DIM)
                    };
                    let sl_pos_ids = unsafe { self.scratch.pos_ids.as_ptr().add(sl.row_off) };
                    if n_splits >= 2
                        && need_part_o + need_part_ml <= self.scratch.moe_out_tmp.len()
                    {
                        let part_o_ptr = self.scratch.moe_out_tmp.as_mut_ptr();
                        let part_ml_ptr = unsafe { part_o_ptr.add(need_part_o) };
                        k.dsv41_mla_attn_512_fp8_splitk(
                            stream,
                            unsafe {
                                self.scratch
                                    .q_buf
                                    .as_ptr()
                                    .add(sl.row_off * self.hp.n_head * COMP_DIM)
                            },
                            slot.raw_kv[il].as_ptr(),
                            unsafe { self.scratch.raw_kv_batch.as_ptr().add(sl.row_off * COMP_DIM) },
                            comp_kv_ptr,
                            comp_sc_ptr,
                            sel_ptr,
                            layer.sinks.as_f32_ptr(),
                            part_o_ptr,
                            part_ml_ptr,
                            sl_attn_raw,
                            self.hp.n_head as i32,
                            SWA_RING_CAP as i32,
                            sl.start_pos as i32,
                            SWA_WINDOW as i32,
                            max_sel,
                            comp_cap,
                            kq_scale,
                            false,
                            sl.nt as i32,
                            n_splits as i32,
                            sl_pos_ids,
                            self.hp.rope_dim as i32,
                            freq_base,
                            yarn_scale,
                            orig_ctx,
                            beta_fast,
                            beta_slow,
                        )?;
                    } else {
                        k.dsv41_mla_attn_512_fp8(
                            stream,
                            unsafe {
                                self.scratch
                                    .q_buf
                                    .as_ptr()
                                    .add(sl.row_off * self.hp.n_head * COMP_DIM)
                            },
                            slot.raw_kv[il].as_ptr(),
                            unsafe { self.scratch.raw_kv_batch.as_ptr().add(sl.row_off * COMP_DIM) },
                            comp_kv_ptr,
                            comp_sc_ptr,
                            sel_ptr,
                            layer.sinks.as_f32_ptr(),
                            sl_attn_raw,
                            self.hp.n_head as i32,
                            SWA_RING_CAP as i32,
                            sl.start_pos as i32,
                            SWA_WINDOW as i32,
                            max_sel,
                            comp_cap,
                            kq_scale,
                            false,
                            sl.nt as i32,
                        )?;
                        k.dsv41_rope_tail(
                            stream,
                            sl_attn_raw,
                            sl_pos_ids,
                            self.hp.n_head as i32,
                            COMP_DIM as i32,
                            self.hp.rope_dim as i32,
                            freq_base,
                            yarn_scale,
                            orig_ctx,
                            beta_fast,
                            beta_slow,
                            true,
                            sl.nt as i32,
                        )?;
                    }
                    k.dsv41_store_kv_fp16(
                        stream,
                        unsafe { self.scratch.kv_norm.as_ptr().add(sl.row_off * COMP_DIM) },
                        slot.raw_kv[il].as_mut_ptr(),
                        sl.start_pos as i32,
                        COMP_DIM as i32,
                        SWA_RING_MASK,
                        sl.nt as i32,
                    )?;
                }
                let oa_in_dim = (self.hp.n_head / self.hp.attn_out_groups) * COMP_DIM;
                let rb_oa = layer.output_a.qt.row_bytes(oa_in_dim);
                let hs_oa = self.hp.attn_out_lora_rank * rb_oa;
                k.batched_head_gemm_quant(
                    stream,
                    layer.output_a.as_u8_ptr(),
                    self.scratch.attn_raw.as_ptr(),
                    self.scratch.attn_mid.as_mut_ptr(),
                    nt_i,
                    self.hp.attn_out_groups as i32,
                    self.hp.attn_out_lora_rank as i32,
                    oa_in_dim as i32,
                    hs_oa,
                    rb_oa,
                    layer.output_a.qt,
                )?;
                let layer_lora = self.lora.active().and_then(|a| a.layers.get(il));
                k.gemm_quant(
                    stream,
                    layer.output_b.as_u8_ptr(),
                    self.scratch.attn_mid.as_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    n_embd_i,
                    (self.hp.attn_out_groups * self.hp.attn_out_lora_rank) as i32,
                    layer.output_b.qt,
                    nt_u,
                )?;
                if let Some(lp) = layer_lora.and_then(|s| s.attn_out.as_ref()) {
                    lp.apply(
                        k,
                        stream,
                        self.scratch.attn_mid.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        nt_i,
                    )?;
                }
                k.mhc_post_combine_rmsnorm_noweight(
                    stream,
                    self.scratch.sub_out.as_ptr(),
                    cur_hc,
                    self.scratch.hc_post.as_ptr(),
                    self.scratch.hc_comb.as_ptr(),
                    next_hc,
                    self.scratch.x_hc_norm.as_mut_ptr(),
                    n_embd_i,
                    self.hp.rms_norm_eps,
                    nt_i,
                )?;
            }
            use_a = !use_a;

            // Lagged mHC Pre-FFN (`x_hc_norm` fused above) + Clamped Hybrid MoE (`384`, `top_k = 6`) + Clamped Shared Expert
            {
                let (cur_hc, next_hc) = if use_a {
                    (self.scratch.x_hc_a.as_ptr(), self.scratch.x_hc_b.as_mut_ptr())
                } else {
                    (self.scratch.x_hc_b.as_ptr(), self.scratch.x_hc_a.as_mut_ptr())
                };
                let need_h_cur_d2h = nt <= REGIME_B_MAX_T
                    || self.layers[il].gpu_moe.is_none()
                    || total_gpu_moe_il < self.hp.n_expert
                    || self.calib_stats.is_some();
                let dual_write_h_cur = need_h_cur_d2h && nt <= 256;
                if gpu_layer_trace && self.trace_ring.armed {
                    self.trace_ring.ev_attn_end[il].record(stream)?;
                    let mut kv_bytes = 0u64;
                    let mut attn_qk_flops = 0u64;
                    let n_h = self.hp.n_head as u64;
                    let cd = COMP_DIM as u64;
                    for sl in slices {
                        let ctx_len = (sl.start_pos + sl.nt) as u64;
                        let swa_k = ctx_len.min(SWA_WINDOW as u64);
                        let mla_k = ctx_len.min(self.hp.index_top_k as u64);
                        kv_bytes += swa_k * cd * 2 + mla_k * (cd + 4);
                        attn_qk_flops += 4 * (sl.nt as u64) * n_h * (swa_k + mla_k) * cd;
                    }
                    self.trace_ring.attn_bytes[il] = self.layers[il].attn_dense_bytes() + kv_bytes;
                    let n_e = N_EMBD as u64;
                    let qr = self.hp.q_lora_rank as u64;
                    let oa_r = (self.hp.attn_out_groups * self.hp.attn_out_lora_rank) as u64;
                    let dense_f = 2
                        * (nt as u64)
                        * (n_e * (qr + cd)
                            + qr * n_h * cd
                            + (n_h * cd) * (self.hp.attn_out_lora_rank as u64)
                            + oa_r * n_e);
                    self.trace_ring.attn_flops[il] = dense_f + attn_qk_flops;
                }
                {
                    let layer = &self.layers[il];
                    gemm_f32_exact(
                        k,
                        stream,
                        &layer.hc_ffn_fn,
                        self.scratch.x_hc_norm.as_ptr(),
                        self.scratch.hc_mixes.as_mut_ptr(),
                        24,
                        HC_FLAT_DIM as i32,
                        nt_u,
                    )?;
                    k.dsv41_hc_sinkhorn(
                        stream,
                        self.scratch.hc_mixes.as_ptr(),
                        layer.hc_ffn_scale.as_f32_ptr(),
                        layer.hc_ffn_base.as_f32_ptr(),
                        self.scratch.hc_pre_ffn.as_mut_ptr(),
                        self.scratch.hc_post.as_mut_ptr(),
                        self.scratch.hc_comb.as_mut_ptr(),
                        self.hp.hc_eps,
                        self.hp.hc_sinkhorn_iters as i32,
                        nt_i,
                    )?;
                    let host_cur_ptr = if dual_write_h_cur {
                        self.scratch.h_cur.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    k.dsv41_hc_apply_pre_dual(
                        stream,
                        cur_hc,
                        self.scratch.hc_pre_attn.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.scratch.cur_norm.as_mut_ptr(),
                        host_cur_ptr,
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_i,
                    )?;
                }

                if need_h_cur_d2h && !dual_write_h_cur {
                    self.scratch.cur_norm.copy_slice_to_host(
                        0,
                        &mut self.scratch.h_cur.as_mut_slice()[..nt * N_EMBD],
                        stream,
                    )?;
                }

                let active_lora = self.lora.active_arc();
                let layer_lora = active_lora.as_deref().and_then(|a| a.layers.get(il));
                let mut trace_ring_opt = (gpu_layer_trace && self.trace_ring.armed)
                    .then_some(&mut self.trace_ring);
                Self::run_hybrid_moe_layer(
                    k,
                    stream,
                    &self.d2h_ev,
                    probe_active.then_some(&self.probe_ev),
                    trace_ring_opt.as_deref_mut(),
                    il,
                    &mut self.layers[il],
                    &mut self.cold_moe,
                    &mut self.staging,
                    &mut self.scratch,
                    &self.cpu_pool,
                    &self.stage_runner,
                    &self.all_cpu_e2s,
                    &self.hp,
                    nt,
                    need_h_cur_d2h,
                    &mut self.stats.moe_lookups,
                    &mut self.stats.moe_hits,
                    self.calib_stats.as_deref_mut(),
                    is_decode,
                    chunk_has_vl,
                    &self.psr_cfg,
                    row_local_pos_packed,
                    clamp_exp,
                    clamp_sh,
                    layer_lora,
                )?;
                if let Some(lp) = layer_lora.and_then(|s| s.ffn_res.as_ref()) {
                    lp.apply(
                        k,
                        stream,
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        nt_i,
                    )?;
                }
                if gpu_layer_trace && self.trace_ring.armed {
                    self.trace_ring.ev_moe_gpu_end[il].record(stream)?;
                }

                let next_needs_norm = il + 1 < self.hp.n_layer
                    && !(self.layers[il + 1].engram.is_some() && self.ple_gatherer.is_some());
                if next_needs_norm {
                    k.mhc_post_combine_rmsnorm_noweight(
                        stream,
                        self.scratch.sub_out.as_ptr(),
                        cur_hc,
                        self.scratch.hc_post.as_ptr(),
                        self.scratch.hc_comb.as_ptr(),
                        next_hc,
                        self.scratch.x_hc_norm.as_mut_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_i,
                    )?;
                    x_hc_norm_ready = true;
                } else {
                    k.mhc_post_combine(
                        stream,
                        self.scratch.sub_out.as_ptr(),
                        cur_hc,
                        self.scratch.hc_post.as_ptr(),
                        self.scratch.hc_comb.as_ptr(),
                        next_hc,
                        n_embd_i,
                        nt_i,
                    )?;
                    x_hc_norm_ready = false;
                }
            }
            use_a = !use_a;
            has_prev = true;
        }
        if gpu_layer_trace && self.trace_ring.armed {
            self.trace_ring.has_layers = true;
        }
        airig_trace::set_current_step_and_layer(None, None);

        // Collapse final 4-stream hidden state with lagged `hc_pre_ffn` + `output_norm` into `work0`
        let final_hc = if use_a {
            self.scratch.x_hc_a.as_ptr()
        } else {
            self.scratch.x_hc_b.as_ptr()
        };
        let pre_fin = if has_prev {
            self.scratch.hc_pre_ffn.as_ptr()
        } else {
            std::ptr::null()
        };
        k.dsv41_hc_apply_pre(
            stream,
            final_hc,
            pre_fin,
            self.output_norm.as_f32_ptr(),
            self.scratch.work0.as_mut_ptr(),
            n_embd_i,
            self.hp.rms_norm_eps,
            nt_i,
        )?;
        self.cold_moe.drain_lookahead()?;
        Ok(())
    }

    /// True staggered `A/B` half-layer ping-pong trunk for 2 concurrent decode requests.
    ///
    /// Overlaps GPU Attention + Resident MoE + ShExp of microbatch `B` with 8-core Zen 4 AVX-512
    /// + `io_uring` NVMe miss evaluation of microbatch `A` (and vice versa), achieving up to
    /// `~2.0 ms` of GPU overlap window per microbatch with zero extra VRAM allocation.
    fn forward_trunk_pingpong_2(
        &mut self,
        slices: &[BatchSlice],
        all_tokens: &[u32],
        all_pos: &[i32],
        snap_rem_verify: bool,
    ) -> Result<(), ModelError> {
        struct PingPongBgJob {
            il: usize,
            mb: usize,
            nt: usize,
            row_off: usize,
            n_topk: usize,
            top_idx: [i32; 128],
            top_wts: [f32; 128],
            e2s: [i32; 512],
            clamp_exp: f32,
        }
        struct PingPongRouteOut {
            bg_job: Option<PingPongBgJob>,
            pci_exps: [(usize, Option<usize>, bool, Option<usize>); REGIME_B_MAX_PCI_EXPS],
            n_pci: usize,
            tok_hits: [u8; 512],
            stamp: u32,
            clamp_exp: f32,
        }

        let nt = all_tokens.len();
        let nt_i = nt as i32;
        let n_embd_i = N_EMBD as i32;
        let n_ff_i = self.hp.n_ff_exp as i32;
        let n_exp_i = self.hp.n_expert as i32;
        let n_exp_u = self.hp.n_expert.min(512);
        let top_k_u = self.hp.n_expert_used;
        let top_k_i = top_k_u as i32;
        let n_layer = self.hp.n_layer;
        let kq_scale = (COMP_DIM as f32).sqrt().recip();
        let cand_top_k = self.hp.index_cand_top_k_blocks;
        let top_k_idx = self.hp.index_top_k;
        let has_dspark = self.dspark.is_some();
        let dspark_target_layers: Vec<usize> = self
            .dspark
            .as_ref()
            .map(|d| d.dhp.target_layers.clone())
            .unwrap_or_default();

        self.cold_moe.drain_lookahead()?;

        // Upload token & position IDs + embed + repeat_hc for both slices together.
        {
            let h_tok = &mut self.scratch.h_token_ids.as_mut_slice()[..nt];
            for (dst, &t) in h_tok.iter_mut().zip(all_tokens.iter()) {
                *dst = t as i32;
            }
            let h_pos = &mut self.scratch.h_pos_ids.as_mut_slice()[..nt];
            h_pos.copy_from_slice(all_pos);
        }
        self.scratch.token_ids.copy_chunk_from_host(
            0,
            &self.scratch.h_token_ids.as_slice()[..nt],
            &self.stream,
        )?;
        self.scratch.pos_ids.copy_chunk_from_host(
            0,
            &self.scratch.h_pos_ids.as_slice()[..nt],
            &self.stream,
        )?;
        self.kernels.embed_gather(
            &self.stream,
            self.tok_embd.as_u8_ptr(),
            self.scratch.token_ids.as_ptr(),
            self.scratch.cur_norm.as_mut_ptr(),
            n_embd_i,
            self.tok_embd.qt,
            nt_i,
        )?;
        self.kernels.repeat_hc(
            &self.stream,
            self.scratch.cur_norm.as_ptr(),
            self.scratch.x_hc_a.as_mut_ptr(),
            n_embd_i,
            HC_COUNT as i32,
            nt_i,
        )?;

        // Pre-gather Engram rows for both PLE layers BEFORE spawning the background worker so
        // `cpu_pool` is uncontended during Engram gather and during the staggered pipeline.
        let has_ple = self.ple_gatherer.is_some();
        let ple_cols_dim = self.hp.ple_cols_per_layer() * self.hp.ple_head_dim;
        if let Some(ref ple) = self.ple_gatherer {
            for il in 0..n_layer {
                if let Some(ref engram) = self.layers[il].engram {
                    let eng_slot = engram.ple_idx & 1;
                    let _eg_sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::HostCore0,
                        "engram_gather",
                        Some(il as u16),
                    );
                    let dst_all =
                        &mut self.scratch.h_engram_in[eng_slot].as_mut_slice()[..nt * ple_cols_dim];
                    for sl in slices {
                        let sess = self.state_pool.get_session(&sl.session_id).unwrap();
                        let sub_toks = &all_tokens[sl.row_off..sl.row_off + sl.nt];
                        let hist = &sess.tokens[..sl.start_pos];
                        let dst_sl = &mut dst_all
                            [sl.row_off * ple_cols_dim..(sl.row_off + sl.nt) * ple_cols_dim];
                        ple.gather_token_engram_f32_into(
                            &self.hp,
                            engram.ple_idx,
                            sub_toks,
                            hist,
                            &self.cpu_pool,
                            dst_sl,
                        );
                    }
                }
            }
        }

        // Snapshot tail-cache residency bits (for PSR) and `Dsv41CpuMoeRef` (`Copy`) per layer
        // before handing exclusive `&mut self.cold_moe` to the scoped background worker thread.
        let tail_res_bits_snap: Vec<[u64; 8]> = (0..n_layer)
            .map(|il| {
                self.cold_moe
                    .tail_cache
                    .as_ref()
                    .and_then(|tc| tc.res_bits.get(il).copied())
                    .unwrap_or([0u64; 8])
            })
            .collect();
        let cpu_moes_snap: Vec<Dsv41CpuMoeRef> = self.layers.iter().map(|l| l.cpu_moe).collect();

        let gpu_layer_trace = airig_trace::layer_trace_enabled();
        if gpu_layer_trace {
            if !self.trace_ring.armed {
                self.trace_ring.arm(&self.stream)?;
            }
            self.trace_ring_b.arm(&self.stream)?;
        }

        static USE_MLA_SPLITK: OnceLock<bool> = OnceLock::new();
        let allow_splitk = *USE_MLA_SPLITK.get_or_init(|| {
            std::env::var("AIRIG_DISABLE_MLA_SPLITK")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true)
        });

        let cand_bs = self.hp.index_cand_block_size.max(1);
        let cand_src_ratio = self
            .hp
            .index_cand_source_layer
            .and_then(|c| self.hp.compress_ratios.get(c).copied())
            .unwrap_or(1)
            .max(1);
        let n_cand_blocks_0 = ((slices[0].start_pos + slices[0].nt) / cand_src_ratio)
            .div_ceil(cand_bs)
            .max(1);
        let slice_cand_bases: [usize; 2] = [0, slices[0].nt * n_cand_blocks_0];

        let h_cur_ptr_addr = self.scratch.h_cur.as_ptr() as usize;
        let h_cpu_moe_addrs: [usize; 2] = [
            self.scratch.h_cpu_moe[0].as_mut_ptr() as usize,
            self.scratch.h_cpu_moe[1].as_mut_ptr() as usize,
        ];
        let active_lora = self.lora.active_arc();

        // Split borrows cleanly so the scoped background thread owns `&mut cold_moe` + `&cpu_pool`
        // while the main thread drives GPU submission & router waits with zero mutex overhead.
        let k = &self.kernels;
        let stream = &self.stream;
        let d2h_ev = &self.d2h_ev;
        let hp = &self.hp;
        let psr_cfg = &self.psr_cfg;
        let layers = &mut self.layers;
        let state_pool = &mut self.state_pool;
        let scratch = &mut self.scratch;
        let Dsv41ColdMoeGpu {
            bufs: pci_bufs,
            staging_aligned_base: pci_staging_aligned_base,
            slot_cap_bytes: pci_slot_cap_bytes,
            hdr_bytes: pci_hdr_bytes,
            h2d_stream: pci_h2d_stream,
            h2d_gu_ev: pci_h2d_gu_ev,
            h2d_ev: pci_h2d_ev,
            comp_ev: pci_comp_ev,
            promo_war_ev: pci_promo_war_ev,
            slot_used: pci_slot_used,
            hslot_h2d_ev: pci_hslot_h2d_ev,
            hslot_used: pci_hslot_used,
            rb_e2s_host: pci_rb_e2s_host,
            rb_gm_e2s_host: pci_rb_gm_e2s_host,
            rb_comb_e2s_host: pci_rb_comb_e2s_host,
            rb_hdr_ev: pci_rb_hdr_ev,
            rb_gm_ev: pci_rb_gm_ev,
            rb_hdr_used: pci_rb_hdr_used,
            rb_gm_used: pci_rb_gm_used,
            rb_ring_cursor: pci_rb_ring_cursor,
            packer_pool: pci_packer_pool,
            direct_io: bg_direct_io,
            sidecar: bg_sidecar,
            tail_cache: bg_tail_cache,
            ..
        } = &mut self.cold_moe;
        let pci_slot_cap_val = *pci_slot_cap_bytes;
        let pci_hdr_bytes_val = *pci_hdr_bytes;
        let mut pci_ctx = PciStageCtx {
            bufs: pci_bufs,
            staging_aligned_base: *pci_staging_aligned_base,
            slot_cap_bytes: pci_slot_cap_val,
            hdr_bytes: pci_hdr_bytes_val,
            h2d_stream: pci_h2d_stream,
            h2d_gu_ev: pci_h2d_gu_ev,
            h2d_ev: pci_h2d_ev,
            comp_ev: pci_comp_ev,
            promo_war_ev: pci_promo_war_ev,
            slot_used: pci_slot_used,
            hslot_h2d_ev: pci_hslot_h2d_ev,
            hslot_used: pci_hslot_used,
            rb_e2s_host: pci_rb_e2s_host,
            rb_gm_e2s_host: pci_rb_gm_e2s_host,
            rb_comb_e2s_host: pci_rb_comb_e2s_host,
            rb_hdr_ev: pci_rb_hdr_ev,
            rb_gm_ev: pci_rb_gm_ev,
            rb_hdr_used: pci_rb_hdr_used,
            rb_gm_used: pci_rb_gm_used,
            rb_ring_cursor: pci_rb_ring_cursor,
            tail_layer_base_addr: 0,
            tail_layer_stride: 0,
            slot_idx: 0,
        };
        let cpu_pool = &self.cpu_pool;
        let trace_ring_a = &mut self.trace_ring;
        let trace_ring_b = &mut self.trace_ring_b;
        let stat_lookups = &mut self.stats.moe_lookups;
        let stat_hits = &mut self.stats.moe_hits;

        let mut use_a = [true, true];
        let mut has_prev = [false, false];
        let mut x_hc_norm_ready = [false, false];

        let record_bg_spans = |il: usize, res: &PingPongBgEvalResult| {
            if !gpu_layer_trace {
                return;
            }
            if res.nvme_t1 > res.nvme_t0 && res.nvme_bytes > 0 {
                airig_trace::record_span_abs(
                    airig_trace::TraceLane::NvmeIo,
                    "nvme_io_uring_cold_read",
                    res.nvme_t0,
                    res.nvme_t1,
                    Some(il as u16),
                    res.nvme_bytes,
                    res.n_eval as u32,
                );
            }
            if res.cpu_t1 > res.cpu_t0 && res.n_eval > 0 {
                let cpu_flops =
                    2 * (res.n_eval as u64) * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
                airig_trace::record_span_abs_flops(
                    airig_trace::TraceLane::CpuAvx512,
                    "cpu_moe_pingpong_bg",
                    res.cpu_t0,
                    res.cpu_t1,
                    Some(il as u16),
                    res.cpu_bytes,
                    cpu_flops,
                    res.n_eval as u32,
                );
            }
        };

        // Enqueues Attention + Pre-FFN + Router + Resident Multi-Bank MoE + ShExp for one microbatch,
        // waits on its coherent `h_moe_seq` router completion, updates CRF/stats, selects PCIe
        // DDR5-warm offloads + ClassLRU promotions, and returns `PingPongRouteOut`.
        let enqueue_and_route_mb = |il: usize,
                                    mb: usize,
                                    layers: &mut [Dsv41TrunkLayer],
                                    state_pool: &mut Dsv41SessionPool,
                                    scratch: &mut Dsv41Scratch,
                                    tr: &mut Dsv41GpuTraceRing,
                                    stat_lookups: &mut u64,
                                    stat_hits: &mut u64,
                                    use_a: &mut [bool; 2],
                                    has_prev: &[bool; 2],
                                    x_hc_norm_ready: &mut [bool; 2]|
         -> Result<PingPongRouteOut, ModelError> {
            let sl = &slices[mb];
            let nt_mb = sl.nt;
            let nt_mb_i = nt_mb as i32;
            let nt_mb_u = nt_mb as u32;
            let row_off = sl.row_off;
            let topk_len = nt_mb * top_k_u;
            let (freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow) = hp.layer_rope_params(il);
            let clamp_exp = *hp.swiglu_clamp_exp.get(il).unwrap_or(&10.0);
            let clamp_sh = *hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0);
            let layer_lora = active_lora.as_deref().and_then(|a| a.layers.get(il));

            if gpu_layer_trace && tr.armed {
                tr.ev_layer_start[il].record(stream)?;
            }

            // Engram injection (host rows already pre-gathered before scope)
            if has_ple && let Some(ref engram) = layers[il].engram {
                let eng_slot = engram.ple_idx & 1;
                let src_base = row_off * ple_cols_dim;
                scratch.engram_in.copy_chunk_from_host(
                    0,
                    &scratch.h_engram_in[eng_slot].as_slice()
                        [src_base..src_base + nt_mb * ple_cols_dim],
                    stream,
                )?;
                k.gemm_quant(
                    stream,
                    engram.kv.as_u8_ptr(),
                    scratch.engram_in.as_ptr(),
                    scratch.engram_proj.as_mut_ptr(),
                    ((HC_COUNT + 1) * N_EMBD) as i32,
                    ple_cols_dim as i32,
                    engram.kv.qt,
                    nt_mb_u,
                )?;
                let cur_hc_mut = unsafe {
                    if use_a[mb] {
                        scratch.x_hc_a.as_mut_ptr().add(row_off * HC_FLAT_DIM)
                    } else {
                        scratch.x_hc_b.as_mut_ptr().add(row_off * HC_FLAT_DIM)
                    }
                };
                k.dsv41_engram_inject(
                    stream,
                    cur_hc_mut,
                    scratch.engram_proj.as_ptr(),
                    engram.gate.as_f32_ptr(),
                    n_embd_i,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;
                x_hc_norm_ready[mb] = false;
            }

            // DSpark target hidden-state taps on layers [37, 38, 39]
            if has_dspark
                && let Some(tap_idx) = dspark_target_layers.iter().position(|&tl| tl == il)
                && tap_idx < DSPARK_TARGET_TAPS
            {
                let cur_hc = unsafe {
                    if use_a[mb] {
                        scratch.x_hc_a.as_ptr().add(row_off * HC_FLAT_DIM)
                    } else {
                        scratch.x_hc_b.as_ptr().add(row_off * HC_FLAT_DIM)
                    }
                };
                k.mhc_mean_4(
                    stream,
                    cur_hc,
                    unsafe { scratch.dspark_tap[tap_idx].as_mut_ptr().add(row_off * N_EMBD) },
                    n_embd_i,
                    nt_mb_i,
                )?;
            }

            let pos_ids_mb = unsafe { scratch.pos_ids.as_ptr().add(row_off) };
            let x_hc_norm_mb = unsafe { scratch.x_hc_norm.as_mut_ptr().add(row_off * HC_FLAT_DIM) };
            let hc_pre_attn_mb = unsafe { scratch.hc_pre_attn.as_mut_ptr().add(row_off * HC_COUNT) };
            let hc_pre_ffn_mb = unsafe { scratch.hc_pre_ffn.as_mut_ptr().add(row_off * HC_COUNT) };
            let hc_post_mb = unsafe { scratch.hc_post.as_mut_ptr().add(row_off * HC_COUNT) };
            let hc_comb_mb = unsafe { scratch.hc_comb.as_mut_ptr().add(row_off * 16) };
            let sub_out_mb = unsafe { scratch.sub_out.as_mut_ptr().add(row_off * N_EMBD) };

            // Lagged mHC Pre-Attn + MLA-512 Attention
            {
                let (cur_hc, next_hc) = unsafe {
                    if use_a[mb] {
                        (
                            scratch.x_hc_a.as_ptr().add(row_off * HC_FLAT_DIM),
                            scratch.x_hc_b.as_mut_ptr().add(row_off * HC_FLAT_DIM),
                        )
                    } else {
                        (
                            scratch.x_hc_b.as_ptr().add(row_off * HC_FLAT_DIM),
                            scratch.x_hc_a.as_mut_ptr().add(row_off * HC_FLAT_DIM),
                        )
                    }
                };
                let layer = &layers[il];
                if !x_hc_norm_ready[mb] {
                    k.rmsnorm_noweight(
                        stream,
                        cur_hc,
                        x_hc_norm_mb,
                        nt_mb_i,
                        HC_FLAT_DIM as i32,
                        hp.rms_norm_eps,
                    )?;
                }
                gemm_f32_exact(
                    k,
                    stream,
                    &layer.hc_attn_fn,
                    x_hc_norm_mb as *const f32,
                    scratch.hc_mixes.as_mut_ptr(),
                    24,
                    HC_FLAT_DIM as i32,
                    nt_mb_u,
                )?;
                k.dsv41_hc_sinkhorn(
                    stream,
                    scratch.hc_mixes.as_ptr(),
                    layer.hc_attn_scale.as_f32_ptr(),
                    layer.hc_attn_base.as_f32_ptr(),
                    hc_pre_attn_mb,
                    hc_post_mb,
                    hc_comb_mb,
                    hp.hc_eps,
                    hp.hc_sinkhorn_iters as i32,
                    nt_mb_i,
                )?;
                let pre_prev = if has_prev[mb] {
                    hc_pre_ffn_mb as *const f32
                } else {
                    std::ptr::null()
                };
                k.dsv41_hc_apply_pre(
                    stream,
                    cur_hc,
                    pre_prev,
                    layer.attn_norm.as_f32_ptr(),
                    scratch.cur_norm.as_mut_ptr(),
                    n_embd_i,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;

                if layer.q_a.qt == layer.kv.qt {
                    k.gemm_quant_dual(
                        stream,
                        layer.q_a.as_u8_ptr(),
                        scratch.q_a_buf.as_mut_ptr(),
                        hp.q_lora_rank as i32,
                        layer.q_a.qt,
                        layer.kv.as_u8_ptr(),
                        scratch.kv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        layer.kv.qt,
                        scratch.cur_norm.as_ptr(),
                        n_embd_i,
                        nt_mb_u,
                    )?;
                } else {
                    k.gemm_quant(
                        stream,
                        layer.q_a.as_u8_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.q_a_buf.as_mut_ptr(),
                        hp.q_lora_rank as i32,
                        n_embd_i,
                        layer.q_a.qt,
                        nt_mb_u,
                    )?;
                    k.gemm_quant(
                        stream,
                        layer.kv.as_u8_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.kv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        n_embd_i,
                        layer.kv.qt,
                        nt_mb_u,
                    )?;
                }
                k.rmsnorm_grouped(
                    stream,
                    scratch.q_a_buf.as_ptr(),
                    layer.q_a_norm.as_f32_ptr(),
                    scratch.q_a_norm.as_mut_ptr(),
                    nt_mb_u,
                    hp.q_lora_rank as i32,
                    1,
                    hp.rms_norm_eps,
                )?;
                k.gemm_quant(
                    stream,
                    layer.q_b.as_u8_ptr(),
                    scratch.q_a_norm.as_ptr(),
                    scratch.q_buf.as_mut_ptr(),
                    (hp.n_head * COMP_DIM) as i32,
                    hp.q_lora_rank as i32,
                    layer.q_b.qt,
                    nt_mb_u,
                )?;
                k.dsv41_rope_tail(
                    stream,
                    scratch.q_buf.as_mut_ptr(),
                    pos_ids_mb,
                    hp.n_head as i32,
                    COMP_DIM as i32,
                    hp.rope_dim as i32,
                    freq_base,
                    yarn_scale,
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                    false,
                    nt_mb_i,
                )?;
                k.dsv41_rmsnorm_rope_store_kv_fp16(
                    stream,
                    scratch.kv_buf.as_ptr(),
                    layer.kv_a_norm.as_f32_ptr(),
                    pos_ids_mb,
                    scratch.kv_norm.as_mut_ptr(),
                    scratch.raw_kv_batch.as_mut_ptr(),
                    hp.rope_dim as i32,
                    freq_base,
                    yarn_scale,
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;

                if let Some(ref kv_prod) = layer.kv_prod {
                    k.gemm_quant(
                        stream,
                        kv_prod.comp_kv.as_u8_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.ckv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        n_embd_i,
                        kv_prod.comp_kv.qt,
                        nt_mb_u,
                    )?;
                    if let Some(ref cgate) = kv_prod.comp_gate {
                        k.gemm_quant(
                            stream,
                            cgate.as_u8_ptr(),
                            scratch.cur_norm.as_ptr(),
                            scratch.cgate_buf.as_mut_ptr(),
                            COMP_DIM as i32,
                            n_embd_i,
                            cgate.qt,
                            nt_mb_u,
                        )?;
                    }
                    let rslot = sl.recr_slot;
                    let slot = &mut state_pool.slots[rslot];
                    let kv_idx = kv_prod.kv_idx;
                    let new_end = sl.start_pos + nt_mb;
                    if kv_prod.ratio == 2 {
                        if snap_rem_verify && kv_idx < COMP_REM_COUNT {
                            let stride_b = (MAX_VERIFY_K + 2) * COMP_DIM;
                            unsafe {
                                hip_copy_d2d_f32(
                                    state_pool.verify_rem_ckv_snap[rslot]
                                        .as_mut_ptr()
                                        .add(kv_idx * stride_b),
                                    slot.comp_rem_ckv[kv_idx].as_ptr(),
                                    COMP_DIM,
                                    stream,
                                )?;
                                hip_copy_d2d_f32(
                                    state_pool.verify_rem_cgate_snap[rslot]
                                        .as_mut_ptr()
                                        .add(kv_idx * stride_b),
                                    slot.comp_rem_cgate[kv_idx].as_ptr(),
                                    COMP_DIM,
                                    stream,
                                )?;
                                let save_rows = nt_mb.min(MAX_VERIFY_K + 1);
                                hip_copy_d2d_f32(
                                    state_pool.verify_rem_ckv_snap[rslot]
                                        .as_mut_ptr()
                                        .add(kv_idx * stride_b + COMP_DIM),
                                    scratch.ckv_buf.as_ptr(),
                                    save_rows * COMP_DIM,
                                    stream,
                                )?;
                                hip_copy_d2d_f32(
                                    state_pool.verify_rem_cgate_snap[rslot]
                                        .as_mut_ptr()
                                        .add(kv_idx * stride_b + COMP_DIM),
                                    scratch.cgate_buf.as_ptr(),
                                    save_rows * COMP_DIM,
                                    stream,
                                )?;
                            }
                        }
                        let old_blocks = sl.start_pos / 2;
                        let new_total = new_end / 2;
                        let n_new_blocks = new_total.saturating_sub(old_blocks);
                        if n_new_blocks > 0 {
                            k.dsv41_compressor_pool_r2_fp8(
                                stream,
                                scratch.ckv_buf.as_ptr(),
                                scratch.cgate_buf.as_ptr(),
                                kv_prod.comp_norm.as_f32_ptr(),
                                slot.comp_rem_ckv[kv_idx].as_ptr(),
                                slot.comp_rem_cgate[kv_idx].as_ptr(),
                                scratch.comp_latent.as_mut_ptr(),
                                slot.comp_kv_fp8[kv_idx].as_mut_ptr(),
                                slot.comp_kv_scale[kv_idx].as_mut_ptr(),
                                COMP_DIM as i32,
                                sl.start_pos as i32,
                                hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                hp.rms_norm_eps,
                                n_new_blocks as i32,
                            )?;
                            let pos_base = kv_idx * scratch.max_t + row_off;
                            {
                                let h_blk = &mut scratch.h_idx_pos_tmp.as_mut_slice()
                                    [pos_base..pos_base + n_new_blocks];
                                for (j, dst) in h_blk.iter_mut().enumerate() {
                                    *dst = ((old_blocks + j) * 2) as i32;
                                }
                            }
                            scratch.idx_pos_tmp.copy_chunk_from_host(
                                0,
                                &scratch.h_idx_pos_tmp.as_slice()
                                    [pos_base..pos_base + n_new_blocks],
                                stream,
                            )?;
                            k.gemm_quant(
                                stream,
                                kv_prod.idx_attn_k.as_u8_ptr(),
                                scratch.comp_latent.as_ptr(),
                                scratch.idx_k_tmp.as_mut_ptr(),
                                IDX_DIM as i32,
                                COMP_DIM as i32,
                                kv_prod.idx_attn_k.qt,
                                n_new_blocks as u32,
                            )?;
                            k.rmsnorm_grouped(
                                stream,
                                scratch.idx_k_tmp.as_ptr(),
                                kv_prod.idx_k_norm.as_f32_ptr(),
                                scratch.idx_k_tmp.as_mut_ptr(),
                                n_new_blocks as u32,
                                IDX_DIM as i32,
                                1,
                                hp.rms_norm_eps,
                            )?;
                            k.dsv41_rope_tail(
                                stream,
                                scratch.idx_k_tmp.as_mut_ptr(),
                                scratch.idx_pos_tmp.as_ptr(),
                                1,
                                IDX_DIM as i32,
                                hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                false,
                                n_new_blocks as i32,
                            )?;
                            k.dsv41_store_kv_fp8(
                                stream,
                                scratch.idx_k_tmp.as_ptr(),
                                slot.idx_k_fp8[kv_idx].as_mut_ptr(),
                                slot.idx_k_scale[kv_idx].as_mut_ptr(),
                                old_blocks as i32,
                                IDX_DIM as i32,
                                n_new_blocks as i32,
                            )?;
                        }
                        if (new_end & 1) == 1 {
                            unsafe {
                                hip_copy_d2d_f32(
                                    slot.comp_rem_ckv[kv_idx].as_mut_ptr(),
                                    scratch.ckv_buf.as_ptr().add((nt_mb - 1) * COMP_DIM),
                                    COMP_DIM,
                                    stream,
                                )?;
                                hip_copy_d2d_f32(
                                    slot.comp_rem_cgate[kv_idx].as_mut_ptr(),
                                    scratch.cgate_buf.as_ptr().add((nt_mb - 1) * COMP_DIM),
                                    COMP_DIM,
                                    stream,
                                )?;
                            }
                        }
                    } else {
                        k.rmsnorm_grouped(
                            stream,
                            scratch.ckv_buf.as_ptr(),
                            kv_prod.comp_norm.as_f32_ptr(),
                            scratch.comp_latent.as_mut_ptr(),
                            nt_mb_u,
                            COMP_DIM as i32,
                            1,
                            hp.rms_norm_eps,
                        )?;
                        k.gemm_quant(
                            stream,
                            kv_prod.idx_attn_k.as_u8_ptr(),
                            scratch.comp_latent.as_ptr(),
                            scratch.idx_k_tmp.as_mut_ptr(),
                            IDX_DIM as i32,
                            COMP_DIM as i32,
                            kv_prod.idx_attn_k.qt,
                            nt_mb_u,
                        )?;
                        k.rmsnorm_grouped(
                            stream,
                            scratch.idx_k_tmp.as_ptr(),
                            kv_prod.idx_k_norm.as_f32_ptr(),
                            scratch.idx_k_tmp.as_mut_ptr(),
                            nt_mb_u,
                            IDX_DIM as i32,
                            1,
                            hp.rms_norm_eps,
                        )?;
                        k.dsv41_rope_tail(
                            stream,
                            scratch.idx_k_tmp.as_mut_ptr(),
                            pos_ids_mb,
                            1,
                            IDX_DIM as i32,
                            hp.rope_dim as i32,
                            freq_base,
                            yarn_scale,
                            orig_ctx,
                            beta_fast,
                            beta_slow,
                            false,
                            nt_mb_i,
                        )?;
                        k.dsv41_store_kv_fp8(
                            stream,
                            scratch.idx_k_tmp.as_ptr(),
                            slot.idx_k_fp8[kv_idx].as_mut_ptr(),
                            slot.idx_k_scale[kv_idx].as_mut_ptr(),
                            sl.start_pos as i32,
                            IDX_DIM as i32,
                            nt_mb_i,
                        )?;
                        k.dsv41_rope_tail(
                            stream,
                            scratch.comp_latent.as_mut_ptr(),
                            pos_ids_mb,
                            1,
                            COMP_DIM as i32,
                            hp.rope_dim as i32,
                            freq_base,
                            yarn_scale,
                            orig_ctx,
                            beta_fast,
                            beta_slow,
                            false,
                            nt_mb_i,
                        )?;
                        k.dsv41_store_kv_fp8(
                            stream,
                            scratch.comp_latent.as_ptr(),
                            slot.comp_kv_fp8[kv_idx].as_mut_ptr(),
                            slot.comp_kv_scale[kv_idx].as_mut_ptr(),
                            sl.start_pos as i32,
                            COMP_DIM as i32,
                            nt_mb_i,
                        )?;
                    }
                }

                // Lightning Indexer query + scoring + top-k for this slice
                let layer_ratio = hp.compress_ratios[il];
                let n_comp = if layer_ratio > 0 {
                    (sl.start_pos + nt_mb) / layer_ratio
                } else {
                    0
                };
                if let Some(ref idx_q) = layer.idx_query
                    && layer_ratio > 0
                    && (sl.start_pos + nt_mb) > SWA_WINDOW
                    && n_comp > 0
                {
                    k.gemm_quant(
                        stream,
                        idx_q.attn_q_b.as_u8_ptr(),
                        scratch.q_a_norm.as_ptr(),
                        scratch.idx_q_buf.as_mut_ptr(),
                        (IDX_HEADS * IDX_DIM) as i32,
                        hp.q_lora_rank as i32,
                        idx_q.attn_q_b.qt,
                        nt_mb_u,
                    )?;
                    k.dsv41_rope_tail(
                        stream,
                        scratch.idx_q_buf.as_mut_ptr(),
                        pos_ids_mb,
                        IDX_HEADS as i32,
                        IDX_DIM as i32,
                        hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        false,
                        nt_mb_i,
                    )?;
                    k.gemm_quant(
                        stream,
                        idx_q.proj.as_u8_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.idx_w_buf.as_mut_ptr(),
                        IDX_HEADS as i32,
                        n_embd_i,
                        idx_q.proj.qt,
                        nt_mb_u,
                    )?;
                    let kv_src_layer = hp.kv_src_of_layer[il];
                    let kv_idx = hp
                        .kv_source_layers
                        .iter()
                        .position(|&l| l == kv_src_layer)
                        .unwrap_or(0);
                    let is_cand_src = hp.index_cand_source_layer == Some(il);
                    let use_cand_mask = hp.index_cand_source_layer.is_some_and(|c| il > c);
                    let w_scale = ((IDX_HEADS * IDX_DIM) as f32).sqrt().recip();
                    let slot = &state_pool.slots[sl.recr_slot];
                    let n_comp_cand_src = (sl.start_pos + nt_mb) / cand_src_ratio;
                    let n_cand_blocks = n_comp_cand_src.div_ceil(cand_bs).max(1);
                    let slice_cand_base = slice_cand_bases[mb];
                    let scores_ptr = scratch.idx_scores.as_mut_ptr();
                    let cand_mask_ptr = if use_cand_mask && n_cand_blocks > cand_top_k {
                        unsafe { scratch.idx_cand_mask.as_ptr().add(slice_cand_base) }
                    } else {
                        std::ptr::null()
                    };
                    k.dsv41_indexer_score_fp8(
                        stream,
                        scratch.idx_q_buf.as_ptr(),
                        scratch.idx_w_buf.as_ptr(),
                        slot.idx_k_fp8[kv_idx].as_ptr(),
                        slot.idx_k_scale[kv_idx].as_ptr(),
                        cand_mask_ptr,
                        pos_ids_mb,
                        scores_ptr,
                        scratch.idx_score_stride as i32,
                        n_comp as i32,
                        IDX_HEADS as i32,
                        layer_ratio as i32,
                        SWA_WINDOW as i32,
                        cand_bs as i32,
                        n_cand_blocks as i32,
                        w_scale,
                        nt_mb_i,
                    )?;
                    if is_cand_src && n_cand_blocks > cand_top_k {
                        let cand_scores_ptr = scratch.idx_cand_scores.as_mut_ptr();
                        let cand_mask_mut =
                            unsafe { scratch.idx_cand_mask.as_mut_ptr().add(slice_cand_base) };
                        k.dsv41_indexer_cand_pool(
                            stream,
                            scores_ptr,
                            cand_scores_ptr,
                            scratch.idx_score_stride as i32,
                            n_comp as i32,
                            n_cand_blocks as i32,
                            cand_bs as i32,
                            nt_mb_i,
                        )?;
                        k.dsv41_radix_topk(
                            stream,
                            cand_scores_ptr,
                            std::ptr::null_mut(),
                            cand_mask_mut,
                            n_cand_blocks as i32,
                            n_cand_blocks as i32,
                            cand_top_k as i32,
                            nt_mb_i,
                            -1e20,
                        )?;
                    }
                    k.dsv41_radix_topk(
                        stream,
                        scores_ptr,
                        unsafe { scratch.idx_sel.as_mut_ptr().add(row_off * IDX_TOP_K) },
                        std::ptr::null_mut(),
                        scratch.idx_score_stride as i32,
                        n_comp as i32,
                        top_k_idx as i32,
                        nt_mb_i,
                        -1e20,
                    )?;
                }

                // MLA-512 attention + raw KV ring commit
                let kv_src_layer = hp.kv_src_of_layer[il];
                let kv_src_idx = hp
                    .kv_source_layers
                    .iter()
                    .position(|&l| l == kv_src_layer)
                    .unwrap_or(0);
                let slot = &mut state_pool.slots[sl.recr_slot];
                let use_comp = layer_ratio > 0 && (sl.start_pos + nt_mb) > SWA_WINDOW && n_comp > 0;
                let (comp_kv_ptr, comp_sc_ptr, sel_ptr, max_sel, comp_cap) = if use_comp {
                    (
                        slot.comp_kv_fp8[kv_src_idx].as_ptr(),
                        slot.comp_kv_scale[kv_src_idx].as_ptr(),
                        unsafe { scratch.idx_sel.as_ptr().add(row_off * IDX_TOP_K) },
                        top_k_idx as i32,
                        n_comp as i32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 0)
                };
                let n_splits: usize =
                    if allow_splitk && hp.n_head >= 16 && (use_comp || sl.start_pos >= 64) {
                        match nt_mb {
                            1 => 8,
                            2..=5 => 4,
                            _ => 2,
                        }
                    } else {
                        0
                    };
                let need_part_o = n_splits * nt_mb * hp.n_head * COMP_DIM;
                let need_part_ml = n_splits * nt_mb * hp.n_head * 2;
                if n_splits >= 2 && need_part_o + need_part_ml <= scratch.moe_out_tmp.len() {
                    let part_o_ptr = scratch.moe_out_tmp.as_mut_ptr();
                    let part_ml_ptr = unsafe { part_o_ptr.add(need_part_o) };
                    k.dsv41_mla_attn_512_fp8_splitk(
                        stream,
                        scratch.q_buf.as_ptr(),
                        slot.raw_kv[il].as_ptr(),
                        scratch.raw_kv_batch.as_ptr(),
                        comp_kv_ptr,
                        comp_sc_ptr,
                        sel_ptr,
                        layer.sinks.as_f32_ptr(),
                        part_o_ptr,
                        part_ml_ptr,
                        scratch.attn_raw.as_mut_ptr(),
                        hp.n_head as i32,
                        SWA_RING_CAP as i32,
                        sl.start_pos as i32,
                        SWA_WINDOW as i32,
                        max_sel,
                        comp_cap,
                        kq_scale,
                        false,
                        nt_mb_i,
                        n_splits as i32,
                        pos_ids_mb,
                        hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                    )?;
                } else {
                    k.dsv41_mla_attn_512_fp8(
                        stream,
                        scratch.q_buf.as_ptr(),
                        slot.raw_kv[il].as_ptr(),
                        scratch.raw_kv_batch.as_ptr(),
                        comp_kv_ptr,
                        comp_sc_ptr,
                        sel_ptr,
                        layer.sinks.as_f32_ptr(),
                        scratch.attn_raw.as_mut_ptr(),
                        hp.n_head as i32,
                        SWA_RING_CAP as i32,
                        sl.start_pos as i32,
                        SWA_WINDOW as i32,
                        max_sel,
                        comp_cap,
                        kq_scale,
                        false,
                        nt_mb_i,
                    )?;
                    k.dsv41_rope_tail(
                        stream,
                        scratch.attn_raw.as_mut_ptr(),
                        pos_ids_mb,
                        hp.n_head as i32,
                        COMP_DIM as i32,
                        hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        true,
                        nt_mb_i,
                    )?;
                }
                k.dsv41_store_kv_fp16(
                    stream,
                    scratch.kv_norm.as_ptr(),
                    slot.raw_kv[il].as_mut_ptr(),
                    sl.start_pos as i32,
                    COMP_DIM as i32,
                    SWA_RING_MASK,
                    nt_mb_i,
                )?;

                let oa_in_dim = (hp.n_head / hp.attn_out_groups) * COMP_DIM;
                let rb_oa = layer.output_a.qt.row_bytes(oa_in_dim);
                let hs_oa = hp.attn_out_lora_rank * rb_oa;
                k.batched_head_gemm_quant(
                    stream,
                    layer.output_a.as_u8_ptr(),
                    scratch.attn_raw.as_ptr(),
                    scratch.attn_mid.as_mut_ptr(),
                    nt_mb_i,
                    hp.attn_out_groups as i32,
                    hp.attn_out_lora_rank as i32,
                    oa_in_dim as i32,
                    hs_oa,
                    rb_oa,
                    layer.output_a.qt,
                )?;
                k.gemm_quant(
                    stream,
                    layer.output_b.as_u8_ptr(),
                    scratch.attn_mid.as_ptr(),
                    sub_out_mb,
                    n_embd_i,
                    (hp.attn_out_groups * hp.attn_out_lora_rank) as i32,
                    layer.output_b.qt,
                    nt_mb_u,
                )?;
                if let Some(lp) = layer_lora.and_then(|s| s.attn_out.as_ref()) {
                    lp.apply(k, stream, scratch.attn_mid.as_ptr(), sub_out_mb, nt_mb_i)?;
                }
                k.mhc_post_combine_rmsnorm_noweight(
                    stream,
                    sub_out_mb as *const f32,
                    cur_hc,
                    hc_post_mb as *const f32,
                    hc_comb_mb as *const f32,
                    next_hc,
                    x_hc_norm_mb,
                    n_embd_i,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;
            }
            use_a[mb] = !use_a[mb];

            // Record Attention end telemetry
            if gpu_layer_trace && tr.armed {
                tr.ev_attn_end[il].record(stream)?;
                let n_h = hp.n_head as u64;
                let cd = COMP_DIM as u64;
                let ctx_len = (sl.start_pos + nt_mb) as u64;
                let swa_k = ctx_len.min(SWA_WINDOW as u64);
                let mla_k = ctx_len.min(hp.index_top_k as u64);
                let kv_bytes = swa_k * cd * 2 + mla_k * (cd + 4);
                let attn_qk_flops = 4 * (nt_mb as u64) * n_h * (swa_k + mla_k) * cd;
                tr.attn_bytes[il] = layers[il].attn_dense_bytes() + kv_bytes;
                let n_e = N_EMBD as u64;
                let qr = hp.q_lora_rank as u64;
                let oa_r = (hp.attn_out_groups * hp.attn_out_lora_rank) as u64;
                let dense_f = 2
                    * (nt_mb as u64)
                    * (n_e * (qr + cd)
                        + qr * n_h * cd
                        + (n_h * cd) * (hp.attn_out_lora_rank as u64)
                        + oa_r * n_e);
                tr.attn_flops[il] = dense_f + attn_qk_flops;
            }

            // Lagged mHC Pre-FFN + dual-write `cur_norm` -> `h_cur[row_off]`
            {
                let cur_hc = unsafe {
                    if use_a[mb] {
                        scratch.x_hc_a.as_ptr().add(row_off * HC_FLAT_DIM)
                    } else {
                        scratch.x_hc_b.as_ptr().add(row_off * HC_FLAT_DIM)
                    }
                };
                let layer = &layers[il];
                gemm_f32_exact(
                    k,
                    stream,
                    &layer.hc_ffn_fn,
                    x_hc_norm_mb as *const f32,
                    scratch.hc_mixes.as_mut_ptr(),
                    24,
                    HC_FLAT_DIM as i32,
                    nt_mb_u,
                )?;
                k.dsv41_hc_sinkhorn(
                    stream,
                    scratch.hc_mixes.as_ptr(),
                    layer.hc_ffn_scale.as_f32_ptr(),
                    layer.hc_ffn_base.as_f32_ptr(),
                    hc_pre_ffn_mb,
                    hc_post_mb,
                    hc_comb_mb,
                    hp.hc_eps,
                    hp.hc_sinkhorn_iters as i32,
                    nt_mb_i,
                )?;
                k.dsv41_hc_apply_pre_dual(
                    stream,
                    cur_hc,
                    hc_pre_attn_mb as *const f32,
                    layer.ffn_norm.as_f32_ptr(),
                    scratch.cur_norm.as_mut_ptr(),
                    unsafe { scratch.h_cur.as_mut_ptr().add(row_off * N_EMBD) },
                    n_embd_i,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;
            }

            // Router + PSR/Top-K + coherent `h_moe_seq` signal + Resident Multi-Bank MoE + ShExp
            let layer = &mut layers[il];
            let cpu_moe_il = layer.cpu_moe;
            let shexp_router_bytes = layer.shexp_and_router_bytes();
            let hot_slots = layer.gpu_moe_hot.as_ref().map_or(0, |h| h.n_slots);
            let hot_exp_bytes = layer
                .gpu_moe_hot
                .as_ref()
                .map_or(0u64, |h| (h.gate_exp_stride + h.up_exp_stride + h.down_exp_stride) as u64);
            let lent_slots = layer
                .gpu_moe_lent
                .as_ref()
                .filter(|l| l.active)
                .map_or(0, |l| l.n_slots);
            let hot_qt_ok = layer.gpu_moe_hot.as_ref().is_none_or(|hb| {
                hb.n_slots == 0
                    || (hb.gate.qt == QuantType::MXFP4
                        && hb.up.qt == QuantType::MXFP4
                        && hb.down.qt == QuantType::MXFP4)
            });

            gemm_f32_exact(
                k,
                stream,
                &layer.gate_inp,
                scratch.cur_norm.as_ptr(),
                scratch.router_logits.as_mut_ptr(),
                n_exp_i,
                n_embd_i,
                nt_mb_u,
            )?;
            if let Some(lp) = layer_lora.and_then(|s| s.router.as_ref()) {
                lp.apply(
                    k,
                    stream,
                    scratch.cur_norm.as_ptr(),
                    scratch.router_logits.as_mut_ptr(),
                    nt_mb_i,
                )?;
            }

            let gm = layer.gpu_moe.as_mut().unwrap();
            gm.wait_promo_on(stream)?;
            let all_gpu = (hot_slots + gm.slot_to_exp.len()) >= hp.n_expert;
            let use_psr = psr_cfg.enabled && !all_gpu;
            let lent_qt_ok = layer.gpu_moe_lent.as_ref().is_none_or(|lb| {
                !lb.active
                    || lb.n_slots == 0
                    || (lb.qt_gate == gm.gate.qt
                        && lb.qt_up == gm.up.qt
                        && lb.qt_down == gm.down.qt
                        && lb.gate_exp_stride == gm.gate_exp_stride
                        && lb.up_exp_stride == gm.up_exp_stride
                        && lb.down_exp_stride == gm.down_exp_stride)
            });
            let use_multibank = (hot_slots > 0 || lent_slots > 0)
                && hot_qt_ok
                && lent_qt_ok
                && HipKernels::supports_moe_multibank_gu(
                    gm.gate.qt,
                    gm.up.qt,
                    QuantType::MXFP4,
                    QuantType::MXFP4,
                    n_embd_i,
                )
                && HipKernels::supports_moe_multibank_down(gm.down.qt, QuantType::MXFP4, n_ff_i);
            let bkt_e2s_ptr = if use_multibank {
                gm.combined_e2s.as_ptr()
            } else {
                gm.exp_to_slot.as_ptr()
            };

            scratch.moe_seq_counter = scratch.moe_seq_counter.wrapping_add(1).max(1);
            let exp_seq = scratch.moe_seq_counter;
            if use_psr && gm.host_res_bits_dev.len() >= 8 {
                let mut host_bits = cpu_moe_il.ddr_warm_bits;
                for (dst, &src) in host_bits.iter_mut().zip(tail_res_bits_snap[il].iter()) {
                    *dst |= src;
                }
                if host_bits != gm.host_res_bits_cached {
                    gm.host_res_bits_dev
                        .copy_chunk_from_host(0, &host_bits, stream)?;
                    gm.host_res_bits_cached = host_bits;
                }
                k.moe_topk_sqrtsoftplus_psr_buckets_pack_seq(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    bkt_e2s_ptr,
                    gm.combined_e2s.as_ptr(),
                    gm.host_res_bits_dev.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    scratch.h_moe_xfer.as_mut_ptr(),
                    scratch.h_moe_seq.as_mut_ptr(),
                    exp_seq,
                    n_exp_i,
                    top_k_i,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                    nt_mb_i,
                    psr_cfg.lambda_host,
                    psr_cfg.lambda_vram,
                    psr_cfg.draft_slope,
                    psr_cfg.cold_min_p_ratio,
                    psr_cfg.cold_skip_w,
                    psr_cfg.nvme_budget as i32,
                    psr_cfg.pci_budget as i32,
                    psr_cfg.protect_top_j as i32,
                    psr_cfg.protect_rows as i32,
                    0u64,
                )?;
            } else {
                k.moe_topk_sqrtsoftplus_buckets_pack_seq(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    bkt_e2s_ptr,
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    scratch.h_moe_xfer.as_mut_ptr(),
                    scratch.h_moe_seq.as_mut_ptr(),
                    exp_seq,
                    n_exp_i,
                    top_k_i,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                    nt_mb_i,
                )?;
            }
            d2h_ev.record(stream)?;

            if use_multibank {
                let mb_max_buckets = (gm.slot_to_exp.len() + hot_slots + lent_slots)
                    .min(topk_len)
                    .max(1) as u32;
                let (wg_hot, gs_hot, wu_hot, us_hot, wd_hot, ds_hot) =
                    if let Some(ref hb) = layer.gpu_moe_hot
                        && hb.n_slots > 0
                    {
                        (
                            hb.gate.as_u8_ptr(),
                            hb.gate_exp_stride,
                            hb.up.as_u8_ptr(),
                            hb.up_exp_stride,
                            hb.down.as_u8_ptr(),
                            hb.down_exp_stride,
                        )
                    } else {
                        (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0)
                    };
                let (wg_lent, wu_lent, wd_lent) =
                    if let Some(ref lb) = layer.gpu_moe_lent
                        && lb.active
                        && lb.n_slots > 0
                    {
                        (
                            lb.gate_ptr as *const u8,
                            lb.up_ptr as *const u8,
                            lb.down_ptr as *const u8,
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null())
                    };
                k.moe_gate_up_bucketed_multibank_clamped(
                    stream,
                    gm.gate.as_u8_ptr(),
                    gm.gate_exp_stride,
                    gm.up.as_u8_ptr(),
                    gm.up_exp_stride,
                    gm.gate.qt,
                    wg_hot,
                    gs_hot,
                    wu_hot,
                    us_hot,
                    wg_lent,
                    wu_lent,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.work0.as_mut_ptr(),
                    n_embd_i,
                    n_ff_i,
                    top_k_i,
                    mb_max_buckets,
                    i32::MAX,
                    clamp_exp,
                    nt_mb > 6,
                )?;
                k.moe_down_bucketed_write_multibank(
                    stream,
                    gm.down.as_u8_ptr(),
                    gm.down_exp_stride,
                    gm.down.qt,
                    wd_hot,
                    ds_hot,
                    wd_lent,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.top_wts.as_ptr(),
                    scratch.work0.as_ptr(),
                    scratch.moe_out_tmp.as_mut_ptr(),
                    n_embd_i,
                    n_ff_i,
                    mb_max_buckets,
                    nt_mb > 6,
                )?;
            } else {
                let max_buckets = gm.slot_to_exp.len().min(topk_len).max(1) as u32;
                if !gm.slot_to_exp.is_empty() {
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        top_k_i,
                        gm.gate.qt,
                        gm.up.qt,
                        max_buckets,
                        i32::MAX,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_write(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.moe_out_tmp.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        gm.down.qt,
                        max_buckets,
                    )?;
                }
                if let Some(ref hb) = layer.gpu_moe_hot
                    && hb.n_slots > 0
                {
                    let hot_max_bkt = hb.n_slots.min(topk_len).max(1) as u32;
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        hb.exp_to_slot.as_ptr(),
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        topk_len as i32,
                        n_exp_i,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        hb.gate.as_u8_ptr(),
                        hb.gate_exp_stride,
                        hb.up.as_u8_ptr(),
                        hb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        top_k_i,
                        hb.gate.qt,
                        hb.up.qt,
                        hot_max_bkt,
                        i32::MAX,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_write(
                        stream,
                        hb.down.as_u8_ptr(),
                        hb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.moe_out_tmp.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        hb.down.qt,
                        hot_max_bkt,
                    )?;
                }
                if let Some(ref lb) = layer.gpu_moe_lent
                    && lb.active
                    && lb.n_slots > 0
                {
                    let lent_max_bkt = lb.n_slots.min(topk_len).max(1) as u32;
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        lb.exp_to_slot.as_ptr(),
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        topk_len as i32,
                        n_exp_i,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        lb.gate_ptr as *const u8,
                        lb.gate_exp_stride,
                        lb.up_ptr as *const u8,
                        lb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        top_k_i,
                        lb.qt_gate,
                        lb.qt_up,
                        lent_max_bkt,
                        i32::MAX,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_write(
                        stream,
                        lb.down_ptr as *const u8,
                        lb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.moe_out_tmp.as_mut_ptr(),
                        n_embd_i,
                        n_ff_i,
                        lb.qt_down,
                        lent_max_bkt,
                    )?;
                }
            }

            k.moe_reduce_topk(
                stream,
                scratch.moe_out_tmp.as_ptr(),
                scratch.top_idx.as_ptr(),
                gm.combined_e2s.as_ptr(),
                sub_out_mb,
                n_embd_i,
                top_k_i,
                nt_mb_u,
            )?;

            let shexp_g = scratch.work1.as_mut_ptr();
            let shexp_u = unsafe { shexp_g.add(nt_mb * hp.n_ff_exp) };
            let shexp_o = unsafe { shexp_u.add(nt_mb * hp.n_ff_exp) };
            run_clamped_shexp_add(
                k,
                stream,
                &layer.gate_shexp,
                &layer.up_shexp,
                &layer.down_shexp,
                &scratch.cur_norm,
                shexp_g,
                shexp_u,
                shexp_o,
                sub_out_mb,
                n_embd_i,
                nt_mb_i,
                clamp_sh,
                layer_lora.and_then(|s| s.ffn_down.as_ref()),
            )?;
            if let Some(lp) = layer_lora.and_then(|s| s.ffn_res.as_ref()) {
                lp.apply(k, stream, scratch.cur_norm.as_ptr(), sub_out_mb, nt_mb_i)?;
            }

            let gm_exp_bytes =
                (gm.gate_exp_stride + gm.up_exp_stride + gm.down_exp_stride) as u64;
            if gpu_layer_trace && tr.armed {
                tr.ev_moe_res_end[il].record(stream)?;
                tr.has_moe_res[il] = true;
                tr.moe_res_bytes[il] = shexp_router_bytes;
                tr.moe_res_flops[il] = 2
                    * (nt_mb as u64)
                    * ((N_EMBD as u64) * (hp.n_expert as u64)
                        + 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64));
            }

            // Wait for coherent router `h_moe_seq` while GPU continues executing `ResMoE + ShExp`!
            {
                let _sync_sp = airig_trace::SpanGuard::enter(
                    airig_trace::TraceLane::HostCore0,
                    "d2h_sync_stall",
                    Some(il as u16),
                );
                scratch.wait_moe_xfer_ready(exp_seq, d2h_ev)?;
            }

            gm.cur_stamp += 1;
            let stamp = gm.cur_stamp;
            gm.advance_crf_clock();
            let mut tok_hits = [0u8; 512];
            let mut unique_active = [0usize; 512];
            let mut n_unique_active = 0usize;
            let mut true_miss_count = 0usize;
            let mut bank_a_hits = 0u64;
            let mut bank_b_hits = 0u64;
            let mut job_top_idx = [0i32; 128];
            let mut job_top_wts = [0.0f32; 128];
            {
                let h_u32 = scratch.h_moe_xfer.as_slice();
                let h_top_idx = unsafe {
                    std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                };
                let h_top_wts = unsafe {
                    std::slice::from_raw_parts(
                        h_u32[1 + topk_len..].as_ptr() as *const f32,
                        topk_len,
                    )
                };
                job_top_idx[..topk_len].copy_from_slice(h_top_idx);
                job_top_wts[..topk_len].copy_from_slice(h_top_wts);
                for &ex_i in h_top_idx {
                    if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                        let ex = ex_i as usize;
                        let comb_slot = gm.combined_e2s_host[ex];
                        if comb_slot < 0 {
                            true_miss_count += 1;
                        } else if dsv41_comb_is_hot(comb_slot) {
                            bank_a_hits += 1;
                        } else {
                            bank_b_hits += 1;
                        }
                        if tok_hits[ex] == 0 && n_unique_active < unique_active.len() {
                            unique_active[n_unique_active] = ex;
                            n_unique_active += 1;
                        }
                        tok_hits[ex] = tok_hits[ex].saturating_add(1);
                    }
                }
            }
            for &ex in &unique_active[..n_unique_active] {
                let comb = gm.combined_e2s_host[ex];
                if !dsv41_comb_is_hot(comb) && !dsv41_comb_is_lent(comb) {
                    gm.touch_crf(ex, tok_hits[ex]);
                }
                let slot = gm.exp_to_slot_host[ex];
                if slot >= 0 {
                    gm.slot_stamp[slot as usize] = stamp;
                }
            }
            *stat_lookups += topk_len as u64;
            *stat_hits += topk_len.saturating_sub(true_miss_count) as u64;

            if gpu_layer_trace && tr.armed {
                let mut uniq_bank_a = 0u64;
                let mut uniq_bank_b = 0u64;
                for &ex in &unique_active[..n_unique_active] {
                    let comb = gm.combined_e2s_host[ex];
                    if dsv41_comb_is_hot(comb) {
                        uniq_bank_a += 1;
                    } else if comb >= 0 {
                        uniq_bank_b += 1;
                    }
                }
                let res_hits = bank_a_hits + bank_b_hits;
                tr.moe_res_bytes[il] += uniq_bank_a * hot_exp_bytes + uniq_bank_b * gm_exp_bytes;
                tr.moe_res_flops[il] +=
                    2 * res_hits * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
            }
            airig_trace::with_active_collector(|c| {
                if il < c.layers.len() {
                    c.layers[il].vram_bank_a_hits += bank_a_hits;
                    c.layers[il].vram_bank_b_hits += bank_b_hits;
                }
            });

            let mut pci_exps =
                [(0usize, None::<usize>, false, None::<usize>); REGIME_B_MAX_PCI_EXPS];
            let mut n_pci = 0usize;
            let bg_job = if true_miss_count > 0 {
                let mut e2s_copy = [-1i32; 512];
                e2s_copy[..n_exp_u].copy_from_slice(&gm.combined_e2s_host[..n_exp_u]);

                // Partition missed experts between main-thread PCIe Gen5 H2D offload (+ ClassLRU
                // Bank B promotion) and background 8-core Zen 4 AVX-512 + `io_uring` NVMe.
                let g_eb = gm.gate_exp_stride;
                let u_eb = gm.up_exp_stride;
                let d_eb = gm.down_exp_stride;
                let raw_eb = g_eb + u_eb + d_eb;
                let g_slice = cpu_moe_il.gate_slice();
                let u_slice = cpu_moe_il.up_slice();
                let d_slice = cpu_moe_il.down_slice();
                let mut ddr_cands = [(0usize, false); 512];
                let mut n_ddr = 0usize;
                let mut n_other_miss = 0usize;
                for &ex in &unique_active[..n_unique_active] {
                    if gm.combined_e2s_host[ex] >= 0 {
                        continue;
                    }
                    if cpu_moe_il.is_ddr_warm(ex)
                        && is_expert_slices_resident(g_slice, u_slice, d_slice, ex, g_eb, u_eb, d_eb)
                    {
                        if n_ddr < ddr_cands.len() {
                            let zc = cpu_moe_il.is_expert_host_registered(ex, g_eb, u_eb, d_eb);
                            ddr_cands[n_ddr] = (ex, zc);
                            n_ddr += 1;
                        }
                    } else {
                        n_other_miss += 1;
                    }
                }

                let max_fit = if dsv41_pingpong_pci_enabled() {
                    (pci_slot_cap_val.saturating_sub(pci_hdr_bytes_val) / raw_eb.max(1))
                        .min(REGIME_B_MAX_PCI_EXPS)
                } else {
                    0
                };
                let mut picked_mask = [0u64; 8];

                if gm.slot_to_exp.len() >= 8 && n_ddr > 0 && max_fit > 0 {
                    gm.decode_steps += 1;
                    let warmup = gm.decode_steps <= 64;
                    let min_crf: f32 = if warmup { 1.15 } else { 1.55 };
                    let max_promo: usize = if warmup || n_ddr >= 3 { 2 } else { 1 }.min(max_fit);
                    let mut promo_cands = [(0.0f32, 0usize, false); 512];
                    let mut n_promo = 0usize;
                    for &(ex, zc) in &ddr_cands[..n_ddr] {
                        let crf = gm.exp_crf[ex];
                        if crf >= min_crf && n_promo < promo_cands.len() {
                            promo_cands[n_promo] = (crf, ex, zc);
                            n_promo += 1;
                        }
                    }
                    if n_promo > 0 {
                        promo_cands[..n_promo].sort_unstable_by(|a, b| {
                            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                        });
                        let victims = gm.peek_victims_crf(max_promo.min(n_promo), Some(stamp));
                        for (&(cand_crf, ex, zc), (victim_slot, victim_crf)) in
                            promo_cands[..n_promo].iter().zip(victims.into_iter())
                        {
                            if cand_crf > victim_crf * 1.03 && n_pci < max_fit {
                                picked_mask[ex >> 6] |= 1u64 << (ex & 63);
                                pci_exps[n_pci] = (ex, None, zc, Some(victim_slot));
                                n_pci += 1;
                            }
                        }
                    }
                }

                if n_ddr > n_pci && n_pci < max_fit {
                    let mut rem_ddr = [(0usize, false); 512];
                    let mut n_rem = 0usize;
                    for &(ex, zc) in &ddr_cands[..n_ddr] {
                        if ((picked_mask[ex >> 6] >> (ex & 63)) & 1) == 0 {
                            rem_ddr[n_rem] = (ex, zc);
                            n_rem += 1;
                        }
                    }
                    rem_ddr[..n_rem].sort_unstable_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| tok_hits[b.0].cmp(&tok_hits[a.0]))
                            .then_with(|| gm.exp_crf[b.0].total_cmp(&gm.exp_crf[a.0]))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let raw_kb = (raw_eb >> 10).max(1);
                    let nt_eff = nt_mb.clamp(1, 6);
                    let ddr_cpu_us = (raw_kb * (36 + 2 * nt_eff)) / 1024;
                    let other_cpu_us = n_other_miss * ((raw_kb * 70) / 1024);
                    let pci_dma_us = (raw_kb * 41) / 1024;
                    let stage_us = (raw_kb * 16) / 1024;
                    let mut cur_staged = pci_exps[..n_pci].iter().filter(|x| !x.2).count();
                    let mut rem_count = n_rem;
                    let half_makespan = |b: usize, staged: usize, r_ddr: usize| -> usize {
                        let t_gpu = 1360
                            + (b * pci_dma_us + (staged * stage_us) / 2).saturating_sub(780)
                            + b * 85;
                        let t_cpu = r_ddr * ddr_cpu_us + other_cpu_us;
                        t_gpu.max(t_cpu)
                    };
                    for &(ex, zc) in &rem_ddr[..n_rem] {
                        if n_pci >= max_fit {
                            break;
                        }
                        let cur_m = half_makespan(n_pci, cur_staged, rem_count);
                        let next_staged = cur_staged + usize::from(!zc);
                        let next_m = half_makespan(n_pci + 1, next_staged, rem_count - 1);
                        if next_m + 20 < cur_m {
                            picked_mask[ex >> 6] |= 1u64 << (ex & 63);
                            pci_exps[n_pci] = (ex, None, zc, None);
                            n_pci += 1;
                            cur_staged = next_staged;
                            rem_count -= 1;
                        } else {
                            break;
                        }
                    }
                }

                for &(ex, _, _, _) in &pci_exps[..n_pci] {
                    if ex < n_exp_u {
                        e2s_copy[ex] = 0;
                    }
                }
                let rem_cpu_misses = (n_ddr - n_pci) + n_other_miss;
                if rem_cpu_misses > 0 {
                    Some(PingPongBgJob {
                        il,
                        mb,
                        nt: nt_mb,
                        row_off,
                        n_topk: topk_len,
                        top_idx: job_top_idx,
                        top_wts: job_top_wts,
                        e2s: e2s_copy,
                        clamp_exp,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            Ok(PingPongRouteOut {
                bg_job,
                pci_exps,
                n_pci,
                tok_hits,
                stamp,
                clamp_exp,
            })
        };

        let run_pci_offload = |il: usize,
                               mb: usize,
                               route: &PingPongRouteOut,
                               layers: &mut [Dsv41TrunkLayer],
                               scratch: &mut Dsv41Scratch,
                               pci_ctx: &mut PciStageCtx<'_>,
                               tr: &mut Dsv41GpuTraceRing|
         -> Result<(), ModelError> {
            if route.n_pci == 0 {
                return Ok(());
            }
            let sl = &slices[mb];
            let layer = &mut layers[il];
            let cpu_moe_il = layer.cpu_moe;
            let gm = layer.gpu_moe.as_mut().unwrap();
            let raw_eb = gm.gate_exp_stride + gm.up_exp_stride + gm.down_exp_stride;
            let pci_slice = &route.pci_exps[..route.n_pci];
            if airig_trace::trace_enabled() {
                let mut ddr_p = 0u64;
                let mut promos = 0u64;
                for &(ex, _, _, vic) in pci_slice {
                    ddr_p += route.tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64;
                    if vic.is_some() {
                        promos += 1;
                    }
                }
                airig_trace::with_active_collector(|c| {
                    if il < c.layers.len() {
                        c.layers[il].ddr5_pcie_hits += ddr_p;
                        c.layers[il].classlru_promotions += promos;
                    }
                });
            }
            pci_ctx.slot_idx = il * 2 + mb;
            let mut gpu_sc = PciGpuScratch {
                top_idx: &scratch.top_idx,
                top_wts: &scratch.top_wts,
                cur_norm: &scratch.cur_norm,
                act_slots: &mut scratch.act_slots,
                bkt_offs: &mut scratch.bkt_offs,
                bkt_assigns: &mut scratch.bkt_assigns,
                d_n_act: &mut scratch.d_n_act,
                d_miss: &mut scratch.d_miss,
                work0: &mut scratch.work0,
                work1: &mut scratch.work1,
                moe_out_tmp: &mut scratch.moe_out_tmp,
                sub_out: &mut scratch.sub_out,
                sub_out_off: sl.row_off * N_EMBD,
            };
            let tr_opt = (gpu_layer_trace && tr.armed).then_some(tr);
            let (pci_t0, enq_ns) = enqueue_regime_b_pci_and_compute_pipelined(
                k,
                stream,
                tr_opt,
                il,
                gm,
                pci_ctx,
                &cpu_moe_il,
                pci_packer_pool,
                1,
                &mut gpu_sc,
                hp,
                pci_slice,
                &route.tok_hits,
                sl.nt,
                route.stamp,
                route.clamp_exp,
            )?;
            if airig_trace::trace_enabled() {
                let p_bytes_total = (route.n_pci * raw_eb) as u64;
                let est_dma_ns = enq_ns.max(((p_bytes_total as f64) / 24.7) as u64);
                airig_trace::record_span_abs(
                    airig_trace::TraceLane::PcieSdma,
                    "regime_b_pcie_h2d",
                    pci_t0,
                    pci_t0.saturating_add(est_dma_ns),
                    Some(il as u16),
                    p_bytes_total,
                    route.n_pci as u32,
                );
            }
            Ok(())
        };

        let enqueue_finish_mb = |il: usize,
                                 mb: usize,
                                 n_eval: usize,
                                 scratch: &mut Dsv41Scratch,
                                 layers: &[Dsv41TrunkLayer],
                                 tr: &mut Dsv41GpuTraceRing,
                                 use_a: &mut [bool; 2],
                                 has_prev: &mut [bool; 2],
                                 x_hc_norm_ready: &mut [bool; 2]|
         -> Result<(), ModelError> {
            let sl = &slices[mb];
            let nt_mb = sl.nt;
            let nt_mb_i = nt_mb as i32;
            let row_off = sl.row_off;
            let cur_len = nt_mb * N_EMBD;
            let sub_out_mb = unsafe { scratch.sub_out.as_mut_ptr().add(row_off * N_EMBD) };
            let hc_post_mb = unsafe { scratch.hc_post.as_ptr().add(row_off * HC_COUNT) };
            let hc_comb_mb = unsafe { scratch.hc_comb.as_ptr().add(row_off * 16) };
            let x_hc_norm_mb =
                unsafe { scratch.x_hc_norm.as_mut_ptr().add(row_off * HC_FLAT_DIM) };
            let (cur_hc, next_hc) = unsafe {
                if use_a[mb] {
                    (
                        scratch.x_hc_a.as_ptr().add(row_off * HC_FLAT_DIM),
                        scratch.x_hc_b.as_mut_ptr().add(row_off * HC_FLAT_DIM),
                    )
                } else {
                    (
                        scratch.x_hc_b.as_ptr().add(row_off * HC_FLAT_DIM),
                        scratch.x_hc_a.as_mut_ptr().add(row_off * HC_FLAT_DIM),
                    )
                }
            };
            if n_eval > 0 {
                k.add(
                    stream,
                    sub_out_mb as *const f32,
                    scratch.h_cpu_moe[mb].as_ptr(),
                    sub_out_mb,
                    cur_len as i32,
                )?;
            }
            if gpu_layer_trace && tr.armed {
                tr.ev_moe_gpu_end[il].record(stream)?;
            }
            let next_needs_norm =
                il + 1 < n_layer && !(layers[il + 1].engram.is_some() && has_ple);
            if next_needs_norm {
                k.mhc_post_combine_rmsnorm_noweight(
                    stream,
                    sub_out_mb as *const f32,
                    cur_hc,
                    hc_post_mb,
                    hc_comb_mb,
                    next_hc,
                    x_hc_norm_mb,
                    n_embd_i,
                    hp.rms_norm_eps,
                    nt_mb_i,
                )?;
                x_hc_norm_ready[mb] = true;
            } else {
                k.mhc_post_combine(
                    stream,
                    sub_out_mb as *const f32,
                    cur_hc,
                    hc_post_mb,
                    hc_comb_mb,
                    next_hc,
                    n_embd_i,
                    nt_mb_i,
                )?;
                x_hc_norm_ready[mb] = false;
            }
            use_a[mb] = !use_a[mb];
            has_prev[mb] = true;
            Ok(())
        };

        let pipe_res: Result<(), ModelError> = std::thread::scope(|scope| {
            let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<PingPongBgJob>(1);
            let (res_tx, res_rx) =
                std::sync::mpsc::sync_channel::<Result<PingPongBgEvalResult, ModelError>>(1);
            let cpu_moes_ref = &cpu_moes_snap;

            let sidecar_ref = bg_sidecar.as_ref();
            scope.spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let cur_len = job.nt * N_EMBD;
                    let h_cur_slice = unsafe {
                        std::slice::from_raw_parts(
                            (h_cur_ptr_addr as *const f32).add(job.row_off * N_EMBD),
                            cur_len,
                        )
                    };
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            h_cpu_moe_addrs[job.mb] as *mut f32,
                            cur_len,
                        )
                    };
                    let res = eval_regime_b_missed_with_tail_cache_traced(
                        job.il,
                        bg_tail_cache,
                        bg_direct_io,
                        sidecar_ref,
                        &cpu_moes_ref[job.il],
                        cpu_pool,
                        hp,
                        h_cur_slice,
                        &job.top_idx[..job.n_topk],
                        &job.top_wts[..job.n_topk],
                        &job.e2s[..n_exp_u],
                        job.nt,
                        out_slice,
                        job.clamp_exp,
                    );
                    if res_tx.send(res).is_err() {
                        break;
                    }
                }
            });

            // Prologue: Enqueue A.L0, dispatch bg(A, 0) FIRST (0 us CPU delay), then run A.L0 PCIe offload.
            airig_trace::set_current_step_and_layer(None, Some(0));
            let mut a0_route = enqueue_and_route_mb(
                0,
                0,
                layers,
                state_pool,
                scratch,
                trace_ring_a,
                stat_lookups,
                stat_hits,
                &mut use_a,
                &has_prev,
                &mut x_hc_norm_ready,
            )?;
            let mut pending_a = if let Some(job) = a0_route.bg_job.take() {
                let _ = job_tx.send(job);
                true
            } else {
                false
            };
            run_pci_offload(0, 0, &a0_route, layers, scratch, &mut pci_ctx, trace_ring_a)?;

            for il in 0..n_layer {
                airig_trace::set_current_step_and_layer(None, Some(il as u16));
                // 1. GPU runs B.L{il} while CPU+NVMe run bg(A, il).
                let mut b_route = enqueue_and_route_mb(
                    il,
                    1,
                    layers,
                    state_pool,
                    scratch,
                    trace_ring_b,
                    stat_lookups,
                    stat_hits,
                    &mut use_a,
                    &has_prev,
                    &mut x_hc_norm_ready,
                )?;

                // 2. Zero-delay dispatch: if bg(A, il) is already done, send bg(B, il) BEFORE
                //    running B.L{il} PCIe offload; otherwise run B.L{il} PCIe offload concurrently
                //    with the tail of bg(A, il) and then join bg(A, il) + send bg(B, il).
                let (a_n_eval, pending_b) = if !pending_a {
                    let pb = if let Some(job) = b_route.bg_job.take() {
                        let _ = job_tx.send(job);
                        true
                    } else {
                        false
                    };
                    run_pci_offload(
                        il,
                        1,
                        &b_route,
                        layers,
                        scratch,
                        &mut pci_ctx,
                        trace_ring_b,
                    )?;
                    (0, pb)
                } else {
                    match res_rx.try_recv() {
                        Ok(res_r) => {
                            let res = res_r?;
                            record_bg_spans(il, &res);
                            let pb = if let Some(job) = b_route.bg_job.take() {
                                let _ = job_tx.send(job);
                                true
                            } else {
                                false
                            };
                            run_pci_offload(
                                il,
                                1,
                                &b_route,
                                layers,
                                scratch,
                                &mut pci_ctx,
                                trace_ring_b,
                            )?;
                            (res.n_eval, pb)
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => {
                            run_pci_offload(
                                il,
                                1,
                                &b_route,
                                layers,
                                scratch,
                                &mut pci_ctx,
                                trace_ring_b,
                            )?;
                            let res = res_rx.recv().map_err(|_| {
                                ModelError::Format("pingpong bg thread dropped".into())
                            })??;
                            record_bg_spans(il, &res);
                            let pb = if let Some(job) = b_route.bg_job.take() {
                                let _ = job_tx.send(job);
                                true
                            } else {
                                false
                            };
                            (res.n_eval, pb)
                        }
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            return Err(ModelError::Format("pingpong bg thread dropped".into()));
                        }
                    }
                };

                // 3. Finish A.L{il} on GPU.
                enqueue_finish_mb(
                    il,
                    0,
                    a_n_eval,
                    scratch,
                    layers,
                    trace_ring_a,
                    &mut use_a,
                    &mut has_prev,
                    &mut x_hc_norm_ready,
                )?;

                if il + 1 < n_layer {
                    airig_trace::set_current_step_and_layer(None, Some((il + 1) as u16));
                    // 4. GPU runs A.L{il+1} while CPU+NVMe run bg(B, il).
                    let mut a_next_route = enqueue_and_route_mb(
                        il + 1,
                        0,
                        layers,
                        state_pool,
                        scratch,
                        trace_ring_a,
                        stat_lookups,
                        stat_hits,
                        &mut use_a,
                        &has_prev,
                        &mut x_hc_norm_ready,
                    )?;

                    // 5. Zero-delay dispatch for bg(A, il+1) + A.L{il+1} PCIe offload.
                    let b_n_eval = if !pending_b {
                        pending_a = if let Some(job) = a_next_route.bg_job.take() {
                            let _ = job_tx.send(job);
                            true
                        } else {
                            false
                        };
                        run_pci_offload(
                            il + 1,
                            0,
                            &a_next_route,
                            layers,
                            scratch,
                            &mut pci_ctx,
                            trace_ring_a,
                        )?;
                        0
                    } else {
                        match res_rx.try_recv() {
                            Ok(res_r) => {
                                let res = res_r?;
                                record_bg_spans(il, &res);
                                pending_a = if let Some(job) = a_next_route.bg_job.take() {
                                    let _ = job_tx.send(job);
                                    true
                                } else {
                                    false
                                };
                                run_pci_offload(
                                    il + 1,
                                    0,
                                    &a_next_route,
                                    layers,
                                    scratch,
                                    &mut pci_ctx,
                                    trace_ring_a,
                                )?;
                                res.n_eval
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                run_pci_offload(
                                    il + 1,
                                    0,
                                    &a_next_route,
                                    layers,
                                    scratch,
                                    &mut pci_ctx,
                                    trace_ring_a,
                                )?;
                                let res = res_rx.recv().map_err(|_| {
                                    ModelError::Format("pingpong bg thread dropped".into())
                                })??;
                                record_bg_spans(il, &res);
                                pending_a = if let Some(job) = a_next_route.bg_job.take() {
                                    let _ = job_tx.send(job);
                                    true
                                } else {
                                    false
                                };
                                res.n_eval
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                return Err(ModelError::Format("pingpong bg thread dropped".into()));
                            }
                        }
                    };

                    // 6. Finish B.L{il} on GPU.
                    enqueue_finish_mb(
                        il,
                        1,
                        b_n_eval,
                        scratch,
                        layers,
                        trace_ring_b,
                        &mut use_a,
                        &mut has_prev,
                        &mut x_hc_norm_ready,
                    )?;
                } else {
                    // Final layer: join bg(B, n_layer-1) and finish B.L{n_layer-1}.
                    let b_n_eval = if pending_b {
                        let res = res_rx
                            .recv()
                            .map_err(|_| ModelError::Format("pingpong bg thread dropped".into()))??;
                        record_bg_spans(il, &res);
                        res.n_eval
                    } else {
                        0
                    };
                    enqueue_finish_mb(
                        il,
                        1,
                        b_n_eval,
                        scratch,
                        layers,
                        trace_ring_b,
                        &mut use_a,
                        &mut has_prev,
                        &mut x_hc_norm_ready,
                    )?;
                }
            }

            drop(job_tx);
            Ok(())
        });
        pipe_res?;

        if gpu_layer_trace {
            if self.trace_ring.armed {
                self.trace_ring.has_layers = true;
            }
            if self.trace_ring_b.armed {
                self.trace_ring_b.has_layers = true;
            }
        }
        airig_trace::set_current_step_and_layer(None, None);

        // Both microbatches finish with `use_a = true` and `has_prev = true`; collapse both together.
        let final_hc = if use_a[0] {
            self.scratch.x_hc_a.as_ptr()
        } else {
            self.scratch.x_hc_b.as_ptr()
        };
        let pre_fin = if has_prev[0] {
            self.scratch.hc_pre_ffn.as_ptr()
        } else {
            std::ptr::null()
        };
        self.kernels.dsv41_hc_apply_pre(
            &self.stream,
            final_hc,
            pre_fin,
            self.output_norm.as_f32_ptr(),
            self.scratch.work0.as_mut_ptr(),
            n_embd_i,
            self.hp.rms_norm_eps,
            nt_i,
        )?;
        if gpu_layer_trace && self.trace_ring.armed && n_layer > 0 {
            self.trace_ring.ev_moe_gpu_end[n_layer - 1].record(&self.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_moe_layer(
        k: &HipKernels,
        stream: &HipStream,
        d2h_ev: &HipEvent,
        probe_ev: Option<&HipEvent>,
        mut trace_ring: Option<&mut Dsv41GpuTraceRing>,
        il: usize,
        layer: &mut Dsv41TrunkLayer,
        cold_moe: &mut Dsv41ColdMoeGpu,
        staging: &mut PinnedHostBuffer<u8>,
        scratch: &mut Dsv41Scratch,
        cpu_pool: &PinnedPool,
        stage_runner: &AsyncStageRunner,
        all_cpu_e2s: &[i32],
        hp: &DeepSeekV41HyperParams,
        nt: usize,
        cur_d2h_avail: bool,
        stat_lookups: &mut u64,
        stat_hits: &mut u64,
        mut calib: Option<&mut Dsv41CalibStats>,
        is_decode: bool,
        has_vl_tokens: bool,
        psr_cfg: &Dsv41PsrConfig,
        row_local_pos_packed: u64,
        clamp_exp: f32,
        clamp_sh: f32,
        layer_lora: Option<&LayerLoraSlots>,
    ) -> Result<(), ModelError> {
        let nt_u = nt as u32;
        let nt_i = nt as i32;
        let n_embd = N_EMBD as i32;
        let n_ff = hp.n_ff_exp as i32;
        let top_k = hp.n_expert_used as i32;
        let n_exp = hp.n_expert as i32;
        let n_exp_u = hp.n_expert.min(512);
        let cur_len = nt * N_EMBD;
        let topk_len = nt * hp.n_expert_used;
        let small_cpu_path = nt <= REGIME_B_MAX_T;
        let cpu_moe = layer.cpu_moe;

        gemm_f32_exact(
            k,
            stream,
            &layer.gate_inp,
            scratch.cur_norm.as_ptr(),
            scratch.router_logits.as_mut_ptr(),
            n_exp,
            n_embd,
            nt_u,
        )?;
        if let Some(lp) = layer_lora.and_then(|s| s.router.as_ref()) {
            lp.apply(
                k,
                stream,
                scratch.cur_norm.as_ptr(),
                scratch.router_logits.as_mut_ptr(),
                nt_i,
            )?;
        }
        let use_vl_bias = has_vl_tokens && layer.exp_probs_b_vl.is_some();
        let can_fuse_regime_b = small_cpu_path
            && !use_vl_bias
            && layer.gpu_moe.is_some()
            && hp.n_expert <= 512
            && hp.n_expert_used <= 16;
        if !can_fuse_regime_b {
            if let Some(ref b_vl) = layer.exp_probs_b_vl.as_ref().filter(|_| has_vl_tokens) {
                k.moe_topk_sqrtsoftplus_bias_vl(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    b_vl.as_f32_ptr(),
                    scratch.token_ids.as_ptr(),
                    DSV41_IMAGE_TOKEN_ID,
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    nt_i,
                    n_exp,
                    top_k,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                )?;
            } else {
                k.moe_topk_sqrtsoftplus_bias(
                    stream,
                    scratch.router_logits.as_ptr(),
                    layer.exp_probs_b.as_f32_ptr(),
                    scratch.top_idx.as_mut_ptr(),
                    scratch.top_wts.as_mut_ptr(),
                    nt_i,
                    n_exp,
                    top_k,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                )?;
            }
        }

        let hot_slots = layer.gpu_moe_hot.as_ref().map_or(0, |h| h.n_slots);
        let shexp_router_bytes = layer.shexp_and_router_bytes();
        let hot_exp_bytes = layer
            .gpu_moe_hot
            .as_ref()
            .map_or(0u64, |h| (h.gate_exp_stride + h.up_exp_stride + h.down_exp_stride) as u64);
        if let Some(gm) = layer.gpu_moe.as_mut() {
            gm.wait_promo_on(stream)?;
            let max_buckets = gm.slot_to_exp.len().min(topk_len).max(1) as u32;
            let all_gpu = (hot_slots + gm.slot_to_exp.len()) >= hp.n_expert && calib.is_none();

            if small_cpu_path {
                cold_moe.drain_lookahead()?;
                let use_psr = psr_cfg.enabled && is_decode && !all_gpu && calib.is_none();
                let lent_slots = layer
                    .gpu_moe_lent
                    .as_ref()
                    .filter(|l| l.active)
                    .map_or(0, |l| l.n_slots);
                let hot_qt_ok = layer.gpu_moe_hot.as_ref().is_none_or(|hb| {
                    hb.n_slots == 0
                        || (hb.gate.qt == QuantType::MXFP4
                            && hb.up.qt == QuantType::MXFP4
                            && hb.down.qt == QuantType::MXFP4)
                });
                let lent_qt_ok = layer.gpu_moe_lent.as_ref().is_none_or(|lb| {
                    !lb.active
                        || lb.n_slots == 0
                        || (lb.qt_gate == gm.gate.qt
                            && lb.qt_up == gm.up.qt
                            && lb.qt_down == gm.down.qt
                            && lb.gate_exp_stride == gm.gate_exp_stride
                            && lb.up_exp_stride == gm.up_exp_stride
                            && lb.down_exp_stride == gm.down_exp_stride)
                });
                let use_multibank = (hot_slots > 0 || lent_slots > 0)
                    && hot_qt_ok
                    && lent_qt_ok
                    && HipKernels::supports_moe_multibank_gu(
                        gm.gate.qt,
                        gm.up.qt,
                        QuantType::MXFP4,
                        QuantType::MXFP4,
                        n_embd,
                    )
                    && HipKernels::supports_moe_multibank_down(
                        gm.down.qt,
                        QuantType::MXFP4,
                        n_ff,
                    );
                let bkt_e2s_ptr = if use_multibank {
                    gm.combined_e2s.as_ptr()
                } else {
                    gm.exp_to_slot.as_ptr()
                };
                let mut expected_moe_seq: Option<u32> = None;
                if can_fuse_regime_b {
                    let out_u32 = if all_gpu {
                        std::ptr::null_mut()
                    } else {
                        scratch.h_moe_xfer.as_mut_ptr()
                    };
                    let (host_seq_ptr, host_seq_val) = if !all_gpu && scratch.use_coherent_mailbox {
                        scratch.moe_seq_counter = scratch.moe_seq_counter.wrapping_add(1).max(1);
                        let sv = scratch.moe_seq_counter;
                        expected_moe_seq = Some(sv);
                        (scratch.h_moe_seq.as_mut_ptr(), sv)
                    } else {
                        (std::ptr::null_mut(), 0u32)
                    };
                    if use_psr && gm.host_res_bits_dev.len() >= 8 {
                        let mut host_bits = cpu_moe.ddr_warm_bits;
                        if let Some(ref tc) = cold_moe.tail_cache
                            && il < tc.res_bits.len()
                        {
                            for (dst, &src) in host_bits.iter_mut().zip(tc.res_bits[il].iter()) {
                                *dst |= src;
                            }
                        }
                        if host_bits != gm.host_res_bits_cached {
                            gm.host_res_bits_dev
                                .copy_chunk_from_host(0, &host_bits, stream)?;
                            gm.host_res_bits_cached = host_bits;
                        }
                        let (p_idx_ptr, p_wts_ptr) = if probe_ev.is_some() && psr_cfg.use_probe {
                            (
                                scratch.probe_top_idx.as_ptr(),
                                scratch.probe_top_wts.as_ptr(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null())
                        };
                        k.moe_topk_sqrtsoftplus_psr_buckets_pack_seq(
                            stream,
                            scratch.router_logits.as_ptr(),
                            layer.exp_probs_b.as_f32_ptr(),
                            bkt_e2s_ptr,
                            gm.combined_e2s.as_ptr(),
                            gm.host_res_bits_dev.as_ptr(),
                            p_idx_ptr,
                            p_wts_ptr,
                            scratch.top_idx.as_mut_ptr(),
                            scratch.top_wts.as_mut_ptr(),
                            scratch.act_slots.as_mut_ptr(),
                            scratch.bkt_offs.as_mut_ptr(),
                            scratch.bkt_assigns.as_mut_ptr(),
                            scratch.d_n_act.as_mut_ptr(),
                            scratch.d_miss.as_mut_ptr(),
                            out_u32,
                            host_seq_ptr,
                            host_seq_val,
                            n_exp,
                            top_k,
                            hp.expert_weights_norm,
                            hp.expert_weights_scale,
                            nt_i,
                            psr_cfg.lambda_host,
                            psr_cfg.lambda_vram,
                            psr_cfg.draft_slope,
                            psr_cfg.cold_min_p_ratio,
                            psr_cfg.cold_skip_w,
                            psr_cfg.nvme_budget as i32,
                            psr_cfg.pci_budget as i32,
                            psr_cfg.protect_top_j as i32,
                            psr_cfg.protect_rows as i32,
                            row_local_pos_packed,
                        )?;
                    } else {
                        k.moe_topk_sqrtsoftplus_buckets_pack_seq(
                            stream,
                            scratch.router_logits.as_ptr(),
                            layer.exp_probs_b.as_f32_ptr(),
                            bkt_e2s_ptr,
                            scratch.top_idx.as_mut_ptr(),
                            scratch.top_wts.as_mut_ptr(),
                            scratch.act_slots.as_mut_ptr(),
                            scratch.bkt_offs.as_mut_ptr(),
                            scratch.bkt_assigns.as_mut_ptr(),
                            scratch.d_n_act.as_mut_ptr(),
                            scratch.d_miss.as_mut_ptr(),
                            out_u32,
                            host_seq_ptr,
                            host_seq_val,
                            n_exp,
                            top_k,
                            hp.expert_weights_norm,
                            hp.expert_weights_scale,
                            nt_i,
                        )?;
                    }
                    if !all_gpu {
                        d2h_ev.record(stream)?;
                    }
                } else {
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        bkt_e2s_ptr,
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        topk_len as i32,
                        n_exp,
                    )?;
                    if !all_gpu {
                        k.moe_pack_meta_d2h(
                            stream,
                            scratch.d_miss.as_ptr(),
                            scratch.top_idx.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.h_moe_xfer.as_mut_ptr(),
                            topk_len as i32,
                        )?;
                        d2h_ev.record(stream)?;
                    }
                }

                if use_multibank {
                    let mb_max_buckets = (gm.slot_to_exp.len() + hot_slots + lent_slots)
                        .min(topk_len)
                        .max(1) as u32;
                    let (wg_hot, gs_hot, wu_hot, us_hot, wd_hot, ds_hot) =
                        if let Some(ref hb) = layer.gpu_moe_hot
                            && hb.n_slots > 0
                        {
                            (
                                hb.gate.as_u8_ptr(),
                                hb.gate_exp_stride,
                                hb.up.as_u8_ptr(),
                                hb.up_exp_stride,
                                hb.down.as_u8_ptr(),
                                hb.down_exp_stride,
                            )
                        } else {
                            (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0)
                        };
                    let (wg_lent, wu_lent, wd_lent) =
                        if let Some(ref lb) = layer.gpu_moe_lent
                            && lb.active
                            && lb.n_slots > 0
                        {
                            (
                                lb.gate_ptr as *const u8,
                                lb.up_ptr as *const u8,
                                lb.down_ptr as *const u8,
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null(), std::ptr::null())
                        };
                    k.moe_gate_up_bucketed_multibank_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        gm.gate.qt,
                        wg_hot,
                        gs_hot,
                        wu_hot,
                        us_hot,
                        wg_lent,
                        wu_lent,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        mb_max_buckets,
                        i32::MAX,
                        clamp_exp,
                        nt > 6,
                    )?;
                    k.moe_down_bucketed_write_multibank(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        gm.down.qt,
                        wd_hot,
                        ds_hot,
                        wd_lent,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.moe_out_tmp.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        mb_max_buckets,
                        nt > 6,
                    )?;
                } else {
                    if !gm.slot_to_exp.is_empty() {
                        k.moe_gate_up_bucketed_clamped(
                            stream,
                            gm.gate.as_u8_ptr(),
                            gm.gate_exp_stride,
                            gm.up.as_u8_ptr(),
                            gm.up_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.cur_norm.as_ptr(),
                            scratch.work0.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            gm.gate.qt,
                            gm.up.qt,
                            max_buckets,
                            i32::MAX,
                            clamp_exp,
                        )?;
                        k.moe_down_bucketed_write(
                            stream,
                            gm.down.as_u8_ptr(),
                            gm.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.work0.as_ptr(),
                            scratch.moe_out_tmp.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            gm.down.qt,
                            max_buckets,
                        )?;
                    }

                    if let Some(ref hb) = layer.gpu_moe_hot
                        && hb.n_slots > 0
                    {
                        let hot_max_bkt = hb.n_slots.min(topk_len).max(1) as u32;
                        k.moe_build_buckets(
                            stream,
                            scratch.top_idx.as_ptr(),
                            hb.exp_to_slot.as_ptr(),
                            scratch.act_slots.as_mut_ptr(),
                            scratch.bkt_offs.as_mut_ptr(),
                            scratch.bkt_assigns.as_mut_ptr(),
                            scratch.d_n_act.as_mut_ptr(),
                            scratch.d_miss.as_mut_ptr(),
                            topk_len as i32,
                            n_exp,
                        )?;
                        k.moe_gate_up_bucketed_clamped(
                            stream,
                            hb.gate.as_u8_ptr(),
                            hb.gate_exp_stride,
                            hb.up.as_u8_ptr(),
                            hb.up_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.cur_norm.as_ptr(),
                            scratch.work0.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            hb.gate.qt,
                            hb.up.qt,
                            hot_max_bkt,
                            i32::MAX,
                            clamp_exp,
                        )?;
                        k.moe_down_bucketed_write(
                            stream,
                            hb.down.as_u8_ptr(),
                            hb.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.work0.as_ptr(),
                            scratch.moe_out_tmp.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            hb.down.qt,
                            hot_max_bkt,
                        )?;
                    }

                    if let Some(ref lb) = layer.gpu_moe_lent
                        && lb.active
                        && lb.n_slots > 0
                    {
                        let lent_max_bkt = lb.n_slots.min(topk_len).max(1) as u32;
                        k.moe_build_buckets(
                            stream,
                            scratch.top_idx.as_ptr(),
                            lb.exp_to_slot.as_ptr(),
                            scratch.act_slots.as_mut_ptr(),
                            scratch.bkt_offs.as_mut_ptr(),
                            scratch.bkt_assigns.as_mut_ptr(),
                            scratch.d_n_act.as_mut_ptr(),
                            scratch.d_miss.as_mut_ptr(),
                            topk_len as i32,
                            n_exp,
                        )?;
                        k.moe_gate_up_bucketed_clamped(
                            stream,
                            lb.gate_ptr as *const u8,
                            lb.gate_exp_stride,
                            lb.up_ptr as *const u8,
                            lb.up_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.cur_norm.as_ptr(),
                            scratch.work0.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            lb.qt_gate,
                            lb.qt_up,
                            lent_max_bkt,
                            i32::MAX,
                            clamp_exp,
                        )?;
                        k.moe_down_bucketed_write(
                            stream,
                            lb.down_ptr as *const u8,
                            lb.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.work0.as_ptr(),
                            scratch.moe_out_tmp.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            lb.qt_down,
                            lent_max_bkt,
                        )?;
                    }
                }

                k.moe_reduce_topk(
                    stream,
                    scratch.moe_out_tmp.as_ptr(),
                    scratch.top_idx.as_ptr(),
                    gm.combined_e2s.as_ptr(),
                    scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    top_k,
                    nt_u,
                )?;

                let shexp_g = scratch.work1.as_mut_ptr();
                let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_exp) };
                let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_exp) };
                run_clamped_shexp_add(
                    k,
                    stream,
                    &layer.gate_shexp,
                    &layer.up_shexp,
                    &layer.down_shexp,
                    &scratch.cur_norm,
                    shexp_g,
                    shexp_u,
                    shexp_o,
                    scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    nt_i,
                    clamp_sh,
                    layer_lora.and_then(|s| s.ffn_down.as_ref()),
                )?;
                let gm_exp_bytes = (gm.gate_exp_stride + gm.up_exp_stride + gm.down_exp_stride) as u64;
                if let Some(tr) = trace_ring.as_deref_mut()
                    && il < tr.ev_moe_res_end.len()
                {
                    tr.ev_moe_res_end[il].record(stream)?;
                    tr.has_moe_res[il] = true;
                    // Baseline dense router + shared expert work; resident MoE experts added below
                    tr.moe_res_bytes[il] = shexp_router_bytes;
                    tr.moe_res_flops[il] = 2
                        * (nt as u64)
                        * ((N_EMBD as u64) * (hp.n_expert as u64)
                            + 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64));
                }

                if all_gpu {
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len as u64;
                    if let Some(tr) = trace_ring.as_deref_mut()
                        && il < tr.moe_res_bytes.len()
                    {
                        let est_uniq = topk_len.min(hp.n_expert) as u64;
                        tr.moe_res_bytes[il] += est_uniq * gm_exp_bytes;
                        tr.moe_res_flops[il] +=
                            2 * (topk_len as u64) * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
                    }
                } else {
                    let mut prestaged_io = if let Some(pev) = probe_ev {
                        pev.synchronize()?;
                        let h_u32 = scratch.h_probe_xfer.as_slice();
                        let h_probe_idx = unsafe {
                            std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                        };
                        let h_probe_wts = unsafe {
                            std::slice::from_raw_parts(
                                h_u32[1 + topk_len..].as_ptr() as *const f32,
                                topk_len,
                            )
                        };
                        Some(start_prestaged_regime_b(
                            il,
                            gm,
                            cold_moe,
                            &cpu_moe,
                            cpu_pool,
                            h_probe_idx,
                            h_probe_wts,
                            hp,
                            nt,
                            is_decode,
                            psr_cfg,
                            row_local_pos_packed,
                        )?)
                    } else {
                        None
                    };
                    let sync_res = {
                        let _sync_sp = airig_trace::SpanGuard::enter(
                            airig_trace::TraceLane::HostCore0,
                            "d2h_sync_stall",
                            Some(il as u16),
                        );
                        if let Some(exp_seq) = expected_moe_seq {
                            scratch.wait_moe_xfer_ready(exp_seq, d2h_ev)
                        } else {
                            d2h_ev.synchronize()
                        }
                    };
                    if let Err(e) = sync_res {
                        if let Some(pio) = prestaged_io.take()
                            && pio.has_nvme_io
                        {
                            let _ = cold_moe.direct_io.wait_batch();
                        }
                        return Err(e.into());
                    }

                    if let Some(cal) = calib.as_deref_mut()
                        && il < cal.counts.len()
                    {
                        if let Some(pio) = prestaged_io.take()
                            && pio.has_nvme_io
                        {
                            cold_moe.direct_io.wait_batch()?;
                        }
                        let (h_top_idx, h_top_wts) = {
                            let h_u32 = scratch.h_moe_xfer.as_slice();
                            let idx = unsafe {
                                std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                            };
                            let wts = unsafe {
                                std::slice::from_raw_parts(
                                    h_u32[1 + topk_len..].as_ptr() as *const f32,
                                    topk_len,
                                )
                            };
                            (idx, wts)
                        };
                        let tk_u = hp.n_expert_used.max(1);
                        let mut true_miss_count = 0usize;
                        for (i, &ex_i) in h_top_idx.iter().enumerate() {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let ex = ex_i as usize;
                                if gm.combined_e2s_host[ex] < 0 {
                                    true_miss_count += 1;
                                }
                                let tok_i = i / tk_u;
                                let w = h_top_wts[i] as f64;
                                cal.counts[il][ex] += 1;
                                if cal.think_mask.get(tok_i).copied().unwrap_or(false) {
                                    cal.think_weights[il][ex] += w;
                                } else {
                                    cal.weights[il][ex] += w;
                                }
                            }
                        }
                        *stat_lookups += topk_len as u64;
                        *stat_hits += topk_len.saturating_sub(true_miss_count) as u64;
                        if true_miss_count > 0 {
                            let h_cur = &scratch.h_cur.as_slice()[..cur_len];
                            let n_eval = eval_regime_b_missed_with_tail_cache(
                                il,
                                cold_moe,
                                &cpu_moe,
                                cpu_pool,
                                hp,
                                h_cur,
                                h_top_idx,
                                h_top_wts,
                                &gm.combined_e2s_host,
                                nt,
                                &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len],
                                true,
                                clamp_exp,
                            )?;
                            if n_eval > 0 {
                                k.add(
                                    stream,
                                    scratch.sub_out.as_ptr(),
                                    scratch.h_cpu_moe[il & 1].as_ptr(),
                                    scratch.sub_out.as_mut_ptr(),
                                    cur_len as i32,
                                )?;
                            }
                        }
                    } else {
                        gm.cur_stamp += 1;
                        let stamp = gm.cur_stamp;
                        gm.advance_crf_clock();
                        let top_k_u = hp.n_expert_used.max(1);
                        let mut tok_hits = [0u8; 512];
                        let mut anchor_mask = [0u64; 8];
                        let mut unique_active: [usize; 512] = [0; 512];
                        let mut n_unique_active = 0usize;
                        let mut unique_misses: [usize; 512] = [0; 512];
                        let mut n_unique_misses = 0usize;
                        let mut true_miss_count = 0usize;

                        let mut bank_a_hits = 0u64;
                        let mut bank_b_hits = 0u64;
                        {
                            let h_u32 = scratch.h_moe_xfer.as_slice();
                            let h_top_idx = unsafe {
                                std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                            };
                            for (idx, &ex_i) in h_top_idx.iter().enumerate() {
                                if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                    let ex = ex_i as usize;
                                    let comb_slot = gm.combined_e2s_host[ex];
                                    if comb_slot < 0 {
                                        true_miss_count += 1;
                                    } else if dsv41_comb_is_hot(comb_slot) {
                                        bank_a_hits += 1;
                                    } else {
                                        bank_b_hits += 1;
                                    }
                                    if tok_hits[ex] == 0 {
                                        if n_unique_active < unique_active.len() {
                                            unique_active[n_unique_active] = ex;
                                            n_unique_active += 1;
                                        }
                                        if comb_slot < 0
                                            && n_unique_misses < unique_misses.len()
                                        {
                                            unique_misses[n_unique_misses] = ex;
                                            n_unique_misses += 1;
                                        }
                                    }
                                    tok_hits[ex] = tok_hits[ex].saturating_add(1);
                                    if idx < top_k_u {
                                        anchor_mask[ex >> 6] |= 1u64 << (ex & 63);
                                    }
                                }
                            }
                        }
                        let mut crf_touched = [0u64; 8];
                        let mut probe_tok_hits = [0u8; 512];
                        if use_psr && probe_ev.is_some() && psr_cfg.lambda_vram > psr_cfg.lambda_host
                        {
                            let hp_u32 = scratch.h_probe_xfer.as_slice();
                            let h_p_idx = unsafe {
                                std::slice::from_raw_parts(
                                    hp_u32[1..].as_ptr() as *const i32,
                                    topk_len,
                                )
                            };
                            for &ex_i in h_p_idx {
                                if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                    let ex = ex_i as usize;
                                    probe_tok_hits[ex] = probe_tok_hits[ex].saturating_add(1);
                                }
                            }
                        }
                        for &ex in &unique_active[..n_unique_active] {
                            let comb = gm.combined_e2s_host[ex];
                            if !dsv41_comb_is_hot(comb) && !dsv41_comb_is_lent(comb) {
                                gm.touch_crf(ex, tok_hits[ex].max(probe_tok_hits[ex]));
                                crf_touched[ex >> 6] |= 1u64 << (ex & 63);
                            }
                            let slot = gm.exp_to_slot_host[ex];
                            if slot >= 0 {
                                gm.slot_stamp[slot as usize] = stamp;
                            }
                        }
                        if use_psr && probe_ev.is_some() && psr_cfg.lambda_vram > psr_cfg.lambda_host
                        {
                            for (ex, &ph) in probe_tok_hits[..n_exp_u].iter().enumerate() {
                                if ph > 0 && ((crf_touched[ex >> 6] >> (ex & 63)) & 1) == 0 {
                                    let comb = gm.combined_e2s_host[ex];
                                    if !dsv41_comb_is_hot(comb) && !dsv41_comb_is_lent(comb) {
                                        gm.touch_crf(ex, ph);
                                    }
                                }
                            }
                        }

                        *stat_lookups += topk_len as u64;
                        *stat_hits += topk_len.saturating_sub(true_miss_count) as u64;
                        if let Some(tr) = trace_ring.as_deref_mut()
                            && il < tr.moe_res_bytes.len()
                        {
                            let mut uniq_bank_a = 0u64;
                            let mut uniq_bank_b = 0u64;
                            for &ex in &unique_active[..n_unique_active] {
                                let comb = gm.combined_e2s_host[ex];
                                if dsv41_comb_is_hot(comb) {
                                    uniq_bank_a += 1;
                                } else if comb >= 0 {
                                    uniq_bank_b += 1;
                                }
                            }
                            let res_hits = bank_a_hits + bank_b_hits;
                            tr.moe_res_bytes[il] +=
                                uniq_bank_a * hot_exp_bytes + uniq_bank_b * gm_exp_bytes;
                            tr.moe_res_flops[il] +=
                                2 * res_hits * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
                        }
                        airig_trace::with_active_collector(|c| {
                            if il < c.layers.len() {
                                c.layers[il].vram_bank_a_hits += bank_a_hits;
                                c.layers[il].vram_bank_b_hits += bank_b_hits;
                            }
                        });

                        if true_miss_count > 0 {
                            run_regime_b_dual_engine_missed(
                                k,
                                stream,
                                trace_ring.as_deref_mut(),
                                il,
                                gm,
                                cold_moe,
                                &cpu_moe,
                                scratch,
                                cpu_pool,
                                stage_runner,
                                hp,
                                &unique_misses[..n_unique_misses],
                                &tok_hits,
                                &anchor_mask,
                                nt,
                                stamp,
                                is_decode,
                                clamp_exp,
                                prestaged_io.take(),
                            )?;
                        } else if let Some(pio) = prestaged_io.take()
                            && pio.has_nvme_io
                        {
                            cold_moe.direct_io.wait_batch()?;
                        }
                    }
                }
            } else {
                // Regime C (`nt > 64`): promote domain experts (`nt <= 256`), resident + ColdMoeGpu + sparse CPU overlap
                let mut miss_freq = [0u16; 512];
                let mut res_freq = [0u16; 512];
                let mut res_n_active = 0usize;
                let mut res_max_m = 0usize;
                let mut hot_freq = [0u16; 512];
                let mut hot_n_active = 0usize;
                let mut hot_max_m = 0usize;
                let mut lent_freq = [0u16; 512];
                let mut lent_n_active = 0usize;
                let mut lent_max_m = 0usize;
                let mut missed_vec: Option<Vec<usize>> = None;

                let mut shexp_launched = false;
                if nt <= 256 && calib.is_none() {
                    scratch.top_idx.copy_slice_to_host(
                        0,
                        &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                        stream,
                    )?;
                    if cur_d2h_avail {
                        scratch.top_wts.copy_slice_to_host(
                            0,
                            &mut scratch.h_top_wts.as_mut_slice()[..topk_len],
                            stream,
                        )?;
                    }
                    d2h_ev.record(stream)?;
                    scratch.sub_out.zero_async(stream)?;
                    let shexp_g = scratch.work1.as_mut_ptr();
                    let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_exp) };
                    let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_exp) };
                    run_clamped_shexp_add(
                        k,
                        stream,
                        &layer.gate_shexp,
                        &layer.up_shexp,
                        &layer.down_shexp,
                        &scratch.cur_norm,
                        shexp_g,
                        shexp_u,
                        shexp_o,
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        nt_i,
                        clamp_sh,
                        layer_lora.and_then(|s| s.ffn_down.as_ref()),
                    )?;
                    shexp_launched = true;
                    d2h_ev.synchronize()?;

                    gm.cur_stamp += 1;
                    let stamp = gm.cur_stamp;
                    gm.advance_crf_clock();
                    let mut missed = Vec::with_capacity(n_exp_u);
                    let mut miss_count = 0usize;
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let comb = gm.combined_e2s_host[ex];
                            if comb < 0 {
                                miss_count += 1;
                                if miss_freq[ex] == 0 {
                                    missed.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            } else if dsv41_comb_is_hot(comb) {
                                hot_freq[ex] = hot_freq[ex].saturating_add(1);
                                if hot_freq[ex] == 1 {
                                    hot_n_active += 1;
                                }
                                hot_max_m = hot_max_m.max(hot_freq[ex] as usize);
                            } else if dsv41_comb_is_lent(comb) {
                                lent_freq[ex] = lent_freq[ex].saturating_add(1);
                                if lent_freq[ex] == 1 {
                                    lent_n_active += 1;
                                }
                                lent_max_m = lent_max_m.max(lent_freq[ex] as usize);
                            } else {
                                let s = comb as usize;
                                if gm.slot_stamp[s] != stamp {
                                    gm.slot_stamp[s] = stamp;
                                }
                                res_freq[ex] = res_freq[ex].saturating_add(1);
                                if res_freq[ex] == 1 {
                                    res_n_active += 1;
                                }
                                res_max_m = res_max_m.max(res_freq[ex] as usize);
                            }
                        }
                    }
                    for ex in 0..n_exp_u {
                        if res_freq[ex] > 0 {
                            gm.touch_crf(ex, res_freq[ex].min(8) as u8);
                        } else if miss_freq[ex] > 0 {
                            gm.touch_crf(ex, (miss_freq[ex] / 2).clamp(1, 8) as u8);
                        }
                    }
                    let avail = gm
                        .slot_ref
                        .iter()
                        .zip(gm.slot_stamp.iter())
                        .filter(|&(&r, &st)| r != 255 && st != stamp)
                        .count();
                    let g_slice = cpu_moe.gate_slice();
                    let u_slice = cpu_moe.up_slice();
                    let d_slice = cpu_moe.down_slice();
                    let mut promote: Vec<(u16, usize)> = missed
                        .iter()
                        .copied()
                        .filter(|&ex| {
                            miss_freq[ex] >= 8
                                && cpu_moe.is_ddr_warm(ex)
                                && is_expert_slices_resident(
                                    g_slice,
                                    u_slice,
                                    d_slice,
                                    ex,
                                    gm.gate_exp_stride,
                                    gm.up_exp_stride,
                                    gm.down_exp_stride,
                                )
                        })
                        .map(|ex| (miss_freq[ex], ex))
                        .collect();
                    promote.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let promo_exps: Vec<usize> =
                        promote.into_iter().take(4.min(avail)).map(|(_, e)| e).collect();
                    if !promo_exps.is_empty() {
                        cold_moe.sync_h2d()?;
                        let n_paged = page_missed_experts_pool(
                            stream,
                            gm,
                            &cpu_moe,
                            staging,
                            cpu_pool,
                            Some(stamp),
                            &promo_exps,
                            il,
                            cold_moe.tail_cache.as_ref(),
                        )?;
                        if n_paged > 0 {
                            d2h_ev.record(stream)?;
                            let paged_slice = &promo_exps[..n_paged];
                            let promoted_hits: usize = paged_slice.iter().map(|&ex| miss_freq[ex] as usize).sum();
                            miss_count = miss_count.saturating_sub(promoted_hits);
                            for &ex in paged_slice {
                                res_n_active += 1;
                                res_max_m = res_max_m.max(miss_freq[ex] as usize);
                            }
                            missed.retain(|&ex| gm.combined_e2s_host[ex] < 0);
                        }
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;
                    missed_vec = Some(missed);
                }

                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    gm.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    n_exp,
                )?;
                if missed_vec.is_none() {
                    scratch.top_idx.copy_slice_to_host(0, &mut scratch.h_top_idx.as_mut_slice()[..topk_len], stream)?;
                    if calib.is_some() || cur_d2h_avail {
                        scratch.top_wts.copy_slice_to_host(0, &mut scratch.h_top_wts.as_mut_slice()[..topk_len], stream)?;
                    }
                    d2h_ev.record(stream)?;
                }

                if !shexp_launched {
                    scratch.sub_out.zero_async(stream)?;
                    let shexp_g = scratch.work1.as_mut_ptr();
                    let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_exp) };
                    let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_exp) };
                    run_clamped_shexp_add(
                        k,
                        stream,
                        &layer.gate_shexp,
                        &layer.up_shexp,
                        &layer.down_shexp,
                        &scratch.cur_norm,
                        shexp_g,
                        shexp_u,
                        shexp_o,
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        nt_i,
                        clamp_sh,
                        layer_lora.and_then(|s| s.ffn_down.as_ref()),
                    )?;
                }

                let missed = if let Some(m) = missed_vec {
                    m
                } else {
                    d2h_ev.synchronize()?;
                    if let Some(cal) = calib.as_deref_mut()
                        && il < cal.counts.len()
                    {
                        let tk_u = hp.n_expert_used.max(1);
                        let wts = &scratch.h_top_wts.as_slice()[..topk_len];
                        for (i, &ex_i) in scratch.h_top_idx.as_slice()[..topk_len].iter().enumerate() {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let ex = ex_i as usize;
                                let tok_i = i / tk_u;
                                let w = wts[i] as f64;
                                cal.counts[il][ex] += 1;
                                if cal.think_mask.get(tok_i).copied().unwrap_or(false) {
                                    cal.think_weights[il][ex] += w;
                                } else {
                                    cal.weights[il][ex] += w;
                                }
                            }
                        }
                    }
                    let mut m = Vec::with_capacity(n_exp_u);
                    let mut miss_count = 0usize;
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let comb = gm.combined_e2s_host[ex];
                            if comb < 0 {
                                miss_count += 1;
                                if miss_freq[ex] == 0 {
                                    m.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            } else if dsv41_comb_is_hot(comb) {
                                hot_freq[ex] = hot_freq[ex].saturating_add(1);
                                if hot_freq[ex] == 1 {
                                    hot_n_active += 1;
                                }
                                hot_max_m = hot_max_m.max(hot_freq[ex] as usize);
                            } else if dsv41_comb_is_lent(comb) {
                                lent_freq[ex] = lent_freq[ex].saturating_add(1);
                                if lent_freq[ex] == 1 {
                                    lent_n_active += 1;
                                }
                                lent_max_m = lent_max_m.max(lent_freq[ex] as usize);
                            } else {
                                res_freq[ex] = res_freq[ex].saturating_add(1);
                                if res_freq[ex] == 1 {
                                    res_n_active += 1;
                                }
                                res_max_m = res_max_m.max(res_freq[ex] as usize);
                            }
                        }
                    }
                    if calib.is_none() {
                        gm.advance_crf_clock();
                        for ex in 0..n_exp_u {
                            if res_freq[ex] > 0 {
                                gm.touch_crf(ex, res_freq[ex].min(8) as u8);
                            } else if miss_freq[ex] > 0 {
                                gm.touch_crf(ex, (miss_freq[ex] / 2).clamp(1, 8) as u8);
                            }
                        }
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;
                    m
                };

                let (simt_max_m, wmma_min_m): (i32, i32) = if nt > 128 { (4, 5) } else { (8, 9) };
                if res_n_active > 0 && !gm.slot_to_exp.is_empty() {
                    let res_buckets = (res_n_active as u32).min(max_buckets).max(1);
                    let res_max_m_u = (res_max_m as u32).max(1);
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.gate.qt,
                        gm.up.qt,
                        res_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.gate.qt,
                        gm.up.qt,
                        res_buckets,
                        wmma_min_m,
                        res_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.down.qt,
                        res_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.down.qt,
                        res_buckets,
                        wmma_min_m,
                        res_max_m_u,
                    )?;
                }

                if hot_n_active > 0
                    && let Some(ref hb) = layer.gpu_moe_hot
                    && hb.n_slots > 0
                {
                    let hot_max_bkt = hb.n_slots.min(topk_len).max(1) as u32;
                    let hot_buckets = (hot_n_active as u32).min(hot_max_bkt).max(1);
                    let hot_max_m_u = (hot_max_m as u32).max(1);
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        hb.exp_to_slot.as_ptr(),
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        topk_len as i32,
                        n_exp,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        hb.gate.as_u8_ptr(),
                        hb.gate_exp_stride,
                        hb.up.as_u8_ptr(),
                        hb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        hb.gate.qt,
                        hb.up.qt,
                        hot_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        hb.gate.as_u8_ptr(),
                        hb.gate_exp_stride,
                        hb.up.as_u8_ptr(),
                        hb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        hb.gate.qt,
                        hb.up.qt,
                        hot_buckets,
                        wmma_min_m,
                        hot_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        hb.down.as_u8_ptr(),
                        hb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        hb.down.qt,
                        hot_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        hb.down.as_u8_ptr(),
                        hb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        hb.down.qt,
                        hot_buckets,
                        wmma_min_m,
                        hot_max_m_u,
                    )?;
                }

                if lent_n_active > 0
                    && let Some(ref lb) = layer.gpu_moe_lent
                    && lb.active
                    && lb.n_slots > 0
                {
                    let lent_max_bkt = lb.n_slots.min(topk_len).max(1) as u32;
                    let lent_buckets = (lent_n_active as u32).min(lent_max_bkt).max(1);
                    let lent_max_m_u = (lent_max_m as u32).max(1);
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        lb.exp_to_slot.as_ptr(),
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        topk_len as i32,
                        n_exp,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        lb.gate_ptr as *const u8,
                        lb.gate_exp_stride,
                        lb.up_ptr as *const u8,
                        lb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        lb.qt_gate,
                        lb.qt_up,
                        lent_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        lb.gate_ptr as *const u8,
                        lb.gate_exp_stride,
                        lb.up_ptr as *const u8,
                        lb.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        lb.qt_gate,
                        lb.qt_up,
                        lent_buckets,
                        wmma_min_m,
                        lent_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        lb.down_ptr as *const u8,
                        lb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        lb.qt_down,
                        lent_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        lb.down_ptr as *const u8,
                        lb.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        lb.qt_down,
                        lent_buckets,
                        wmma_min_m,
                        lent_max_m_u,
                    )?;
                }

                if !missed.is_empty() {
                    if cur_d2h_avail && calib.is_none() {
                        d2h_ev.synchronize()?;
                        let cptrs = Dsv41ColdMoePtrs::from_scratch(scratch);
                        let sub_chunks = [Dsv41ColdSubChunk {
                            nt,
                            top_idx: cptrs.top_idx,
                            cur_norm: cptrs.cur_norm,
                            top_wts: cptrs.top_wts,
                            sub_out: cptrs.sub_out,
                            miss_freq: Some(&miss_freq),
                        }];
                        let allow_lookahead = nt > REGIME_B_MAX_T && il + 1 < hp.n_layer;
                        let prep = prepare_cold_moe_layer(
                            k,
                            stream,
                            il,
                            cold_moe,
                            &cpu_moe,
                            &cptrs,
                            cpu_pool,
                            hp,
                            &missed,
                            &miss_freq,
                            &gm.combined_e2s_host,
                            &sub_chunks,
                            clamp_exp,
                            allow_lookahead,
                        )?;
                        let h_cur_s = &scratch.h_cur.as_slice()[..cur_len];
                        let h_top_idx_s = &scratch.h_top_idx.as_slice()[..topk_len];
                        let h_top_wts_s = &scratch.h_top_wts.as_slice()[..topk_len];
                        if prep.has_cpu_exps {
                            let (n_act_rows, host_res) = moe_ffn_cpu_sparse_compact_with_host_clamped(
                                h_cur_s,
                                h_top_idx_s,
                                h_top_wts_s,
                                &prep.is_cpu_exp,
                                nt,
                                hp.n_expert_used,
                                cpu_moe.qt_gate,
                                cpu_moe.gate_slice(),
                                cpu_moe.qt_up,
                                cpu_moe.up_slice(),
                                cpu_moe.qt_down,
                                cpu_moe.down_slice(),
                                N_EMBD,
                                hp.n_ff_exp,
                                cpu_pool,
                                scratch.h_sparse_toks[il & 1].as_mut_slice(),
                                scratch.h_sparse_out[il & 1].as_mut_slice(),
                                clamp_exp,
                                || {
                                    finish_cold_moe_layer(
                                        k,
                                        stream,
                                        il,
                                        cold_moe,
                                        &cpu_moe,
                                        &cptrs,
                                        hp,
                                        &sub_chunks,
                                        clamp_exp,
                                        allow_lookahead,
                                        None,
                                        &prep,
                                    )
                                },
                            );
                            host_res?;
                            if n_act_rows > 0 {
                                k.scatter_add_rows(
                                    stream,
                                    cptrs.sub_out,
                                    scratch.h_sparse_out[il & 1].as_ptr(),
                                    scratch.h_sparse_toks[il & 1].as_ptr(),
                                    n_embd,
                                    n_act_rows as i32,
                                )?;
                            }
                        } else {
                            finish_cold_moe_layer(
                                k,
                                stream,
                                il,
                                cold_moe,
                                &cpu_moe,
                                &cptrs,
                                hp,
                                &sub_chunks,
                                clamp_exp,
                                allow_lookahead,
                                Some(cpu_pool),
                                &prep,
                            )?;
                        }
                    } else if calib.is_some() {
                        cold_moe.drain_lookahead()?;
                        d2h_ev.synchronize()?;
                        let h_cur_s = &scratch.h_cur.as_slice()[..cur_len];
                        let h_top_idx_s = &scratch.h_top_idx.as_slice()[..topk_len];
                        let h_top_wts_s = &scratch.h_top_wts.as_slice()[..topk_len];
                        let n_eval = moe_ffn_cpu_missed_ext_clamped(
                            h_cur_s,
                            h_top_idx_s,
                            h_top_wts_s,
                            &gm.combined_e2s_host,
                            nt,
                            hp.n_expert_used,
                            cpu_moe.qt_gate,
                            cpu_moe.gate_slice(),
                            cpu_moe.qt_up,
                            cpu_moe.up_slice(),
                            cpu_moe.qt_down,
                            cpu_moe.down_slice(),
                            N_EMBD,
                            hp.n_ff_exp,
                            cpu_pool,
                            &mut scratch.h_sparse_out[il & 1].as_mut_slice()[..cur_len],
                            None,
                            None,
                            clamp_exp,
                        );
                        if n_eval > 0 {
                            k.add(
                                stream,
                                scratch.sub_out.as_ptr(),
                                scratch.h_sparse_out[il & 1].as_ptr(),
                                scratch.sub_out.as_mut_ptr(),
                                cur_len as i32,
                            )?;
                        }
                    }
                } else {
                    cold_moe.drain_lookahead()?;
                    if nt > REGIME_B_MAX_T && calib.is_none() && il + 1 < hp.n_layer {
                        start_lookahead_for_next_layer(il + 1, 0, cold_moe, hp)?;
                    }
                }
            }
        } else {
            cold_moe.drain_lookahead()?;
            // Pure CPU fallback if max_gpu_moe_layers == Some(0)
            scratch.top_idx.copy_slice_to_host(0, &mut scratch.h_top_idx.as_mut_slice()[..topk_len], stream)?;
            scratch.top_wts.copy_slice_to_host(0, &mut scratch.h_top_wts.as_mut_slice()[..topk_len], stream)?;
            d2h_ev.record(stream)?;

            scratch.sub_out.zero_async(stream)?;
            let shexp_g = scratch.work1.as_mut_ptr();
            let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_exp) };
            let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_exp) };
            run_clamped_shexp_add(
                k,
                stream,
                &layer.gate_shexp,
                &layer.up_shexp,
                &layer.down_shexp,
                &scratch.cur_norm,
                shexp_g,
                shexp_u,
                shexp_o,
                scratch.sub_out.as_mut_ptr(),
                n_embd,
                nt_i,
                clamp_sh,
                layer_lora.and_then(|s| s.ffn_down.as_ref()),
            )?;

            d2h_ev.synchronize()?;
            let h_top_idx_s = &scratch.h_top_idx.as_slice()[..topk_len];
            let h_top_wts_s = &scratch.h_top_wts.as_slice()[..topk_len];
            *stat_lookups += topk_len as u64;
            if let Some(cal) = calib.as_deref_mut()
                && il < cal.counts.len()
            {
                let tk_u = hp.n_expert_used.max(1);
                for (i, &ex_i) in h_top_idx_s.iter().enumerate() {
                    if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                        let ex = ex_i as usize;
                        let tok_i = i / tk_u;
                        let w = h_top_wts_s[i] as f64;
                        cal.counts[il][ex] += 1;
                        if cal.think_mask.get(tok_i).copied().unwrap_or(false) {
                            cal.think_weights[il][ex] += w;
                        } else {
                            cal.weights[il][ex] += w;
                        }
                    }
                }
            }
            if cur_d2h_avail && small_cpu_path {
                let n_eval = eval_regime_b_missed_with_tail_cache(
                    il,
                    cold_moe,
                    &cpu_moe,
                    cpu_pool,
                    hp,
                    &scratch.h_cur.as_slice()[..cur_len],
                    h_top_idx_s,
                    h_top_wts_s,
                    all_cpu_e2s,
                    nt,
                    &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len],
                    calib.is_some(),
                    clamp_exp,
                )?;
                if n_eval > 0 {
                    k.add(
                        stream,
                        scratch.sub_out.as_ptr(),
                        scratch.h_cpu_moe[il & 1].as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        cur_len as i32,
                    )?;
                }
            } else {
                let mut exps: Vec<usize> = Vec::with_capacity(n_exp_u);
                let mut seen = [false; 512];
                for &ex_i in h_top_idx_s {
                    if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                        let ex = ex_i as usize;
                        if !seen[ex] {
                            seen[ex] = true;
                            exps.push(ex);
                        }
                    }
                }
                let cptrs = Dsv41ColdMoePtrs::from_scratch(scratch);
                let layout = Dsv41ColdMoeChunkLayout::build(cold_moe, &cpu_moe, hp);
                run_cold_moe_chunks(
                    k, stream, il, cold_moe, &layout, &cpu_moe, &cptrs, Some(cpu_pool), hp, nt, clamp_exp, &exps, None,
                )?;
            }
        }
        Ok(())
    }

    fn upload_penalties_packed(
        &mut self,
        rows: Vec<(usize, usize, usize, f32, f32, f32)>,
        total_pen: usize,
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        if total_pen == 0 || rows.is_empty() {
            return Ok(Vec::new());
        }
        self.scratch.d_pen_ids.copy_chunk_from_host(
            0,
            &self.scratch.h_pen_ids.as_slice()[..total_pen],
            &self.stream,
        )?;
        self.scratch.d_pen_cnts.copy_chunk_from_host(
            0,
            &self.scratch.h_pen_cnts.as_slice()[..total_pen],
            &self.stream,
        )?;
        Ok(rows)
    }

    fn apply_prepared_penalties(
        &mut self,
        rows: &[(usize, usize, usize, f32, f32, f32)],
    ) -> Result<(), ModelError> {
        let vocab_sz = self.vocab_size;
        for &(row_idx, pen_off, n_pen, rep_p, pres_p, freq_p) in rows {
            if n_pen > 0 {
                self.kernels.apply_token_penalties(
                    &self.stream,
                    unsafe { self.scratch.logits.as_mut_ptr().add(row_idx * vocab_sz) },
                    unsafe { self.scratch.d_pen_ids.as_ptr().add(pen_off) },
                    unsafe { self.scratch.d_pen_cnts.as_ptr().add(pen_off) },
                    n_pen as i32,
                    vocab_sz as i32,
                    1,
                    rep_p,
                    pres_p,
                    freq_p,
                )?;
            }
        }
        Ok(())
    }

    fn prepare_single_row_penalties(
        &mut self,
        row_idx: usize,
        params: &SamplingParams,
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        if !params.has_penalties() {
            return Ok(Vec::new());
        }
        let src = if params.penalty_tokens.len() > 1024 {
            &params.penalty_tokens[params.penalty_tokens.len() - 1024..]
        } else {
            &params.penalty_tokens[..]
        };
        let n = src.len();
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (i, &(tok, cnt)) in src.iter().enumerate() {
                h_ids[i] = tok;
                h_cnts[i] = cnt;
            }
        }
        let spec = vec![(
            row_idx,
            0usize,
            n,
            params.repetition_penalty,
            params.presence_penalty,
            params.frequency_penalty,
        )];
        self.upload_penalties_packed(spec, n)
    }

    fn prepare_batch_prefill_penalties(
        &mut self,
        reqs: &[BatchPrefillReq<'_>],
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        let mut specs = Vec::with_capacity(reqs.len());
        let mut cursor = 0usize;
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (bi, r) in reqs.iter().enumerate() {
                if !r.params.has_penalties() {
                    continue;
                }
                let src = if r.params.penalty_tokens.len() > 1024 {
                    &r.params.penalty_tokens[r.params.penalty_tokens.len() - 1024..]
                } else {
                    &r.params.penalty_tokens[..]
                };
                let start_c = cursor;
                for &(tok, cnt) in src {
                    if cursor < h_ids.len() {
                        h_ids[cursor] = tok;
                        h_cnts[cursor] = cnt;
                        cursor += 1;
                    }
                }
                let n_pen = cursor - start_c;
                if n_pen > 0 {
                    specs.push((
                        bi,
                        start_c,
                        n_pen,
                        r.params.repetition_penalty,
                        r.params.presence_penalty,
                        r.params.frequency_penalty,
                    ));
                }
            }
        }
        self.upload_penalties_packed(specs, cursor)
    }

    fn prepare_swarm_penalties(
        &mut self,
        items: &[SwarmStepItem<'_>],
        row_slices: &[(usize, usize)],
        drafts_per_item: &[Vec<u32>],
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        let mut specs = Vec::new();
        let mut cursor = 0usize;
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (bi, item) in items.iter().enumerate() {
                if !item.has_penalties() {
                    continue;
                }
                let (row_off, w_len) = row_slices[bi];
                let dvec = &drafts_per_item[bi];
                let base_src = if item.penalty_tokens.len() > 1008 {
                    &item.penalty_tokens[item.penalty_tokens.len() - 1008..]
                } else {
                    item.penalty_tokens
                };
                for idx in 0..w_len {
                    if base_src.is_empty() && idx == 0 {
                        continue;
                    }
                    let start_c = cursor;
                    for &(tok, cnt) in base_src {
                        if cursor < h_ids.len() {
                            h_ids[cursor] = tok;
                            h_cnts[cursor] = cnt;
                            cursor += 1;
                        }
                    }
                    for &dtok in &dvec[..idx.min(dvec.len())] {
                        let mut found = false;
                        for p in start_c..cursor {
                            if h_ids[p] == dtok {
                                h_cnts[p] = h_cnts[p].saturating_add(1);
                                found = true;
                                break;
                            }
                        }
                        if !found && cursor < h_ids.len() {
                            h_ids[cursor] = dtok;
                            h_cnts[cursor] = 1;
                            cursor += 1;
                        }
                    }
                    let n_pen = cursor - start_c;
                    if n_pen > 0 {
                        specs.push((
                            row_off + idx,
                            start_c,
                            n_pen,
                            item.repetition_penalty,
                            item.presence_penalty,
                            item.frequency_penalty,
                        ));
                    }
                }
            }
        }
        self.upload_penalties_packed(specs, cursor)
    }

    fn extract_screened_head_outputs(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
        use_pen_logits: bool,
    ) -> Result<Vec<u32>, ModelError> {
        let sh = self.screened_head.as_ref().expect("screened_head checked");
        let pen_ptr = if use_pen_logits {
            self.scratch.logits.as_ptr()
        } else {
            std::ptr::null()
        };
        let k = &self.kernels;
        let stream = &self.stream;
        match head_mode {
            HeadOutMode::FullLogits => unreachable!("FullLogits handled outside screened path"),
            HeadOutMode::TopK(k_req) => {
                let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                k.head_topk_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    pen_ptr,
                    self.scratch.d_topk_ids.as_mut_ptr(),
                    self.scratch.d_topk_vals.as_mut_ptr(),
                    self.vocab_size as i32,
                    k_top as i32,
                    n_out as i32,
                )?;
                self.scratch.d_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_ids.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                self.scratch.d_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_vals.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                Ok((0..n_out).map(|r| ids_s[r * k_top].max(0) as u32).collect())
            }
            HeadOutMode::Greedy => {
                k.head_argmax_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    pen_ptr,
                    self.scratch.argmax_out.as_mut_ptr(),
                    std::ptr::null_mut(),
                    self.vocab_size as i32,
                    n_out as i32,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_argmax.as_mut_slice()[..n_out],
                    stream,
                )?;
                stream.synchronize()?;
                Ok(self.scratch.h_argmax.as_slice()[..n_out]
                    .iter()
                    .map(|&v| v as u32)
                    .collect())
            }
        }
    }

    fn eval_output_head(
        &mut self,
        x_ptr: *const f32,
        n_out: usize,
        head_mode: HeadOutMode,
        pen_specs: &[(usize, usize, usize, f32, f32, f32)],
    ) -> Result<Vec<u32>, ModelError> {
        let head_lora = self.lora.active_arc();
        let head_lora_pair = head_lora.as_deref().and_then(|a| a.output_head.as_ref());
        let can_screen = self.screened_head.is_some()
            && head_lora_pair.is_none()
            && n_out > 0
            && n_out <= airig_hip::ops::HEAD_SCREEN_MAX_NT
            && !matches!(head_mode, HeadOutMode::FullLogits);
        if can_screen {
            if let Some(ref mut sh) = self.screened_head {
                sh.screen(
                    &self.kernels,
                    &self.stream,
                    x_ptr,
                    self.scratch.logits.as_mut_ptr(),
                    n_out,
                )?;
            }
            let has_pen = !pen_specs.is_empty();
            if has_pen {
                self.apply_prepared_penalties(pen_specs)?;
            }
            if let Some(ref mut sh) = self.screened_head {
                let scatter = if has_pen {
                    self.scratch.logits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                sh.pick_and_rescore(
                    &self.kernels,
                    &self.stream,
                    &self.output,
                    x_ptr,
                    self.scratch.logits.as_ptr(),
                    scatter,
                    n_out,
                )?;
            }
            if has_pen {
                self.apply_prepared_penalties(pen_specs)?;
            }
            self.extract_screened_head_outputs(n_out, head_mode, has_pen)
        } else {
            self.kernels.gemm_quant(
                &self.stream,
                self.output.as_u8_ptr(),
                x_ptr,
                self.scratch.logits.as_mut_ptr(),
                self.output.ne1 as i32,
                self.output.ne0 as i32,
                self.output.qt,
                n_out as u32,
            )?;
            if let Some(lp) = head_lora_pair {
                lp.apply(
                    &self.kernels,
                    &self.stream,
                    x_ptr,
                    self.scratch.logits.as_mut_ptr(),
                    n_out as i32,
                )?;
            }
            if !pen_specs.is_empty() {
                self.apply_prepared_penalties(pen_specs)?;
            }
            self.extract_head_outputs(n_out, head_mode)
        }
    }

    fn extract_head_outputs(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
    ) -> Result<Vec<u32>, ModelError> {
        let k = &self.kernels;
        let stream = &self.stream;
        let n_out_u = n_out as u32;
        match head_mode {
            HeadOutMode::FullLogits => {
                self.scratch.logits.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_logits.as_mut_slice()[..n_out * self.vocab_size],
                    stream,
                )?;
                stream.synchronize()?;
                Ok(vec![0u32; n_out])
            }
            HeadOutMode::TopK(k_req) => {
                let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                k.topk_logits(
                    stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_topk_ids.as_mut_ptr(),
                    self.scratch.d_topk_vals.as_mut_ptr(),
                    self.vocab_size as i32,
                    k_top as i32,
                    n_out_u,
                )?;
                self.scratch.d_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_ids.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                self.scratch.d_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_vals.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                Ok((0..n_out).map(|r| ids_s[r * k_top].max(0) as u32).collect())
            }
            HeadOutMode::Greedy => {
                k.argmax_batch(
                    stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.argmax_out.as_mut_ptr(),
                    self.vocab_size as i32,
                    n_out_u,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_argmax.as_mut_slice()[..n_out],
                    stream,
                )?;
                stream.synchronize()?;
                Ok(self.scratch.h_argmax.as_slice()[..n_out]
                    .iter()
                    .map(|&v| v as u32)
                    .collect())
            }
        }
    }

    fn max_slab_chunks(&self) -> usize {
        let max_t = self.scratch.max_t.max(1);
        let chunk_embd = max_t * N_EMBD;
        let top_k = self.hp.n_expert_used.max(1);
        let out_cap = (self.scratch.q_buf.len() / chunk_embd)
            + (self.scratch.attn_raw.len() / chunk_embd)
            + (self.scratch.work1.len() / chunk_embd)
            + (self.scratch.engram_proj.len() / chunk_embd)
            + (self.scratch.x_hc_norm.len() / chunk_embd)
            + self
                .scratch
                .dspark_tap
                .iter()
                .map(|b| b.len() / chunk_embd)
                .sum::<usize>()
            + (self.scratch.cur_norm.len() / chunk_embd)
            + (self.scratch.sub_out.len() / chunk_embd);
        let idx_cap = self.scratch.idx_q_buf.len() / (max_t * top_k);
        let wts_cap = self.scratch.q_a_buf.len() / (max_t * top_k);
        out_cap.min(idx_cap).min(wts_cap).min(32)
    }

    fn slab_phase_b_ptrs(
        scratch: &mut Dsv41Scratch,
        max_t: usize,
        top_k: usize,
        sub_ranges: &[(usize, usize)],
        ws_cur_norm: *const f32,
    ) -> Vec<(*mut f32, bool, *mut f32, *mut i32, *mut f32)> {
        let chunk_embd = max_t * N_EMBD;
        let n_chunks = sub_ranges.len();
        let a_cap = scratch.x_hc_a.len() / chunk_embd;
        let b_cap = scratch.x_hc_b.len() / chunk_embd;
        let out_pools: [(*mut f32, usize); 10] = [
            (scratch.q_buf.as_mut_ptr(), scratch.q_buf.len() / chunk_embd),
            (
                scratch.attn_raw.as_mut_ptr(),
                scratch.attn_raw.len() / chunk_embd,
            ),
            (scratch.work1.as_mut_ptr(), scratch.work1.len() / chunk_embd),
            (
                scratch.engram_proj.as_mut_ptr(),
                scratch.engram_proj.len() / chunk_embd,
            ),
            (
                scratch.x_hc_norm.as_mut_ptr(),
                scratch.x_hc_norm.len() / chunk_embd,
            ),
            (
                scratch.dspark_tap[0].as_mut_ptr(),
                scratch.dspark_tap[0].len() / chunk_embd,
            ),
            (
                scratch.dspark_tap[1].as_mut_ptr(),
                scratch.dspark_tap[1].len() / chunk_embd,
            ),
            (
                scratch.dspark_tap[2].as_mut_ptr(),
                scratch.dspark_tap[2].len() / chunk_embd,
            ),
            (
                scratch.cur_norm.as_mut_ptr(),
                scratch.cur_norm.len() / chunk_embd,
            ),
            (
                scratch.sub_out.as_mut_ptr(),
                scratch.sub_out.len() / chunk_embd,
            ),
        ];
        let mut pool_idx = 0usize;
        let mut pool_off = 0usize;
        let mut out = Vec::with_capacity(n_chunks);
        for (c, &(c_off, _)) in sub_ranges.iter().enumerate() {
            let (d_cur, cur_is_vram) = if c < a_cap {
                (
                    unsafe { scratch.x_hc_a.as_mut_ptr().add(c * chunk_embd) },
                    true,
                )
            } else if c < a_cap + b_cap {
                (
                    unsafe { scratch.x_hc_b.as_mut_ptr().add((c - a_cap) * chunk_embd) },
                    true,
                )
            } else {
                (unsafe { ws_cur_norm.add(c_off * N_EMBD) as *mut f32 }, false)
            };
            while pool_idx < out_pools.len() && pool_off >= out_pools[pool_idx].1 {
                pool_idx += 1;
                pool_off = 0;
            }
            debug_assert!(pool_idx < out_pools.len());
            let d_out = unsafe { out_pools[pool_idx].0.add(pool_off * chunk_embd) };
            pool_off += 1;
            let d_idx =
                unsafe { (scratch.idx_q_buf.as_mut_ptr() as *mut i32).add(c * max_t * top_k) };
            let d_wts = unsafe { scratch.q_a_buf.as_mut_ptr().add(c * max_t * top_k) };
            out.push((d_cur, cur_is_vram, d_out, d_idx, d_wts));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_slab_prefill(
        &mut self,
        session_id: &str,
        slab_tokens: &[u32],
        n_out: usize,
        head_mode: Option<HeadOutMode>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        swa_capture: Option<(&mut Dsv41SlabSwaCapture, &[u64], usize)>,
    ) -> Result<Vec<u32>, ModelError> {
        let total_nt = slab_tokens.len();
        if total_nt == 0 {
            return Ok(Vec::new());
        }
        let max_t = self.scratch.max_t;
        let n_chunks = total_nt.div_ceil(max_t);
        if n_chunks <= 1 || n_chunks > self.max_slab_chunks() {
            return self.forward_trunk_single(session_id, slab_tokens, n_out, head_mode);
        }

        let (recr_slot, base_start_pos, full_hist_toks) = {
            let s = self
                .state_pool
                .get_session(session_id)
                .ok_or_else(|| ModelError::Format(format!("Session not found: {session_id}")))?;
            let sp = s.tokens.len();
            let mut full = Vec::with_capacity(sp + total_nt);
            full.extend_from_slice(&s.tokens);
            full.extend_from_slice(slab_tokens);
            (s.recr_slot, sp, full)
        };
        self.ensure_kv_lending_for_len(base_start_pos + total_nt)?;

        let top_k_u = self.hp.n_expert_used.max(1);
        let need_realloc = self.slab_ws.as_ref().is_none_or(|ws| {
            ws.cap_tokens < total_nt || ws.cap_chunks < n_chunks
        });
        if need_realloc {
            self.slab_ws = None;
            self.slab_ws = Some(Box::new(Dsv41SlabWorkspace::alloc(
                total_nt,
                n_chunks,
                top_k_u,
            )?));
        }
        let mut ws = self.slab_ws.take().unwrap();

        let mut _slab_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GpuCompute,
            "dsv41_mega_slab_prefill",
            None,
        );
        _slab_span.add_work(0, total_nt as u32);
        let res = self.run_trunk_slab_inner(
            &mut ws,
            recr_slot,
            base_start_pos,
            slab_tokens,
            &full_hist_toks,
            max_t,
            cancel,
            swa_capture,
            None,
        );
        if ws.cap_tokens <= 8192 {
            self.slab_ws = Some(ws);
        }
        let last_sub_nt = res?;

        let st = self.state_pool.sessions.get_mut(session_id).unwrap();
        st.tokens.extend_from_slice(slab_tokens);
        st.dspark_inj_len = st.tokens.len();

        let n_out = n_out.clamp(1, last_sub_nt).min(self.scratch.max_out_logits);
        if let Some(hm) = head_mode {
            let tail_ptr = unsafe { self.scratch.work0.as_ptr().add((last_sub_nt - n_out) * N_EMBD) };
            self.eval_output_head(tail_ptr, n_out, hm, &[])
        } else {
            Ok(Vec::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_slab_inner(
        &mut self,
        ws: &mut Dsv41SlabWorkspace,
        recr_slot: usize,
        base_start_pos: usize,
        slab_tokens: &[u32],
        full_hist_toks: &[u32],
        max_t: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut swa_capture: Option<(&mut Dsv41SlabSwaCapture, &[u64], usize)>,
        mut calib_tap: Option<(&mut Dsv41CalibTapOut, usize)>,
    ) -> Result<usize, ModelError> {
        let indep_seqs = calib_tap.is_some();
        let total_nt = slab_tokens.len();
        let n_embd_i = N_EMBD as i32;
        let n_ff = self.hp.n_ff_exp as i32;
        let top_k = self.hp.n_expert_used as i32;
        let top_k_u = self.hp.n_expert_used;
        let n_exp = self.hp.n_expert as i32;
        let n_exp_u = self.hp.n_expert.min(512);
        let kq_scale = (COMP_DIM as f32).sqrt().recip();
        let cand_top_k = self.hp.index_cand_top_k_blocks;
        let top_k_idx = self.hp.index_top_k;
        let has_dspark = self.dspark.is_some();
        let tail_tap_start = total_nt.saturating_sub(SWA_RING_CAP.min(total_nt));

        let mut sub_ranges: Vec<(usize, usize)> = Vec::with_capacity(total_nt.div_ceil(max_t));
        let mut off = 0usize;
        while off < total_nt {
            let nt_c = (total_nt - off).min(max_t);
            sub_ranges.push((off, nt_c));
            off += nt_c;
        }
        let n_chunks = sub_ranges.len();
        let last_sub_nt = sub_ranges.last().map(|&(_, nt)| nt).unwrap_or(1);

        if let Some(ref tx) = self.engram_prefetch_tx {
            let hist_init = &full_hist_toks[..base_start_pos];
            for &ple_layer in &self.hp.ple_layers {
                if let Some(ple_idx) = self.hp.ple_layer_idx(ple_layer) {
                    let mut pref_idxs = Vec::new();
                    if indep_seqs {
                        for &(c_off, nt_c) in &sub_ranges {
                            pref_idxs.extend_from_slice(&compute_engram_indices(
                                &self.hp,
                                ple_idx,
                                &slab_tokens[c_off..c_off + nt_c],
                                &[],
                            ));
                        }
                    } else {
                        pref_idxs = compute_engram_indices(&self.hp, ple_idx, slab_tokens, hist_init);
                    }
                    if !pref_idxs.is_empty() {
                        let _ = tx.try_send(pref_idxs);
                    }
                }
            }
        }

        let k = &self.kernels;
        let stream = &self.stream;

        let abs_slab_spans: Vec<(usize, &EncodedImageEmbeddings)> =
            if self.active_prefill_spans.is_empty() {
                Vec::new()
            } else {
                self.active_prefill_spans
                    .iter()
                    .map(|(off, arc)| (*off, arc.as_ref()))
                    .collect()
            };

        for &(c_off, nt_c) in &sub_ranges {
            let nt_ci = nt_c as i32;
            let tok_i32: Vec<i32> = slab_tokens[c_off..c_off + nt_c]
                .iter()
                .map(|&t| t as i32)
                .collect();
            self.scratch.token_ids.copy_chunk_from_host(0, &tok_i32, stream)?;
            k.embed_gather(
                stream,
                self.tok_embd.as_u8_ptr(),
                self.scratch.token_ids.as_ptr(),
                self.scratch.cur_norm.as_mut_ptr(),
                n_embd_i,
                self.tok_embd.qt,
                nt_ci,
            )?;
            if !abs_slab_spans.is_empty() {
                overwrite_chunk_media_spans(
                    k,
                    stream,
                    self.scratch.cur_norm.as_mut_ptr(),
                    self.scratch.x_hc_b.as_mut_ptr() as *mut u16,
                    base_start_pos + c_off,
                    nt_c,
                    N_EMBD,
                    &abs_slab_spans,
                )?;
            }
            k.repeat_hc(
                stream,
                self.scratch.cur_norm.as_ptr(),
                self.scratch.x_hc_a.as_mut_ptr(),
                n_embd_i,
                HC_COUNT as i32,
                nt_ci,
            )?;
            k.cvt_f32_to_bf16(
                stream,
                self.scratch.x_hc_a.as_ptr(),
                unsafe { ws.x_hc.as_mut_ptr().add(c_off * HC_FLAT_DIM) },
                nt_c * HC_FLAT_DIM,
            )?;
        }

        let prompt_skip_enabled = !indep_seqs
            && calib_tap.is_none()
            && self.calib_stats.is_none()
            && std::env::var("AIRIG_DISABLE_PROMPT_SKIP").ok().as_deref() != Some("1");

        let mut cap_slot_for_ci: Vec<Option<usize>> = vec![None; n_chunks];
        if let Some((ref mut cap, block_hashes, terminal_end)) = swa_capture {
            let n_layer = self.hp.n_layer;
            let row_elems = RADIX_BLOCK_TOKENS * COMP_DIM;
            for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                let start_pos_c = base_start_pos + c_off;
                let end_pos_c = start_pos_c + nt_c;
                let p_1k = (end_pos_c / 1024) * 1024;
                let cand_end = if p_1k >= 1024
                    && start_pos_c < p_1k
                    && end_pos_c - p_1k <= (SWA_RING_CAP - RADIX_BLOCK_TOKENS)
                {
                    Some(p_1k)
                } else if nt_c >= RADIX_BLOCK_TOKENS
                    && end_pos_c >= RADIX_BLOCK_TOKENS
                    && end_pos_c % RADIX_BLOCK_TOKENS == 0
                    && (c_off + nt_c) % 1024 == 0
                {
                    Some(end_pos_c)
                } else {
                    None
                };
                if let Some(snap_end) = cand_end
                    && snap_end < terminal_end
                {
                    let block_idx_1 = snap_end / RADIX_BLOCK_TOKENS;
                    if block_idx_1 > 0 && block_idx_1 <= block_hashes.len() {
                        let bh = block_hashes[block_idx_1 - 1];
                        // Preserve first 1K anchor, near-terminal anchors, and periodic 16K anchors
                        // while letting interior prefix chunks skip layers > 20 outside SWA light cones.
                        let keep_anchor = !prompt_skip_enabled
                            || snap_end <= base_start_pos + 1024
                            || snap_end + 1024 >= terminal_end
                            || snap_end % 16384 == 0;
                        if keep_anchor && !self.radix_cache.has_swa(bh) {
                            let cap_idx = cap.end_positions.len();
                            cap.end_positions.push(snap_end);
                            cap.hashes.push(bh);
                            cap.raw_kvs.push(vec![0u16; n_layer * row_elems]);
                            cap_slot_for_ci[ci] = Some(cap_idx);
                        }
                    }
                }
            }
        }

        let last_kv_src_layer = self.hp.kv_source_layers.iter().copied().max().unwrap_or(20);
        let mut exact_targets_local: Vec<(usize, usize)> = Vec::new();
        if prompt_skip_enabled {
            let tail_req_start = tail_tap_start.min(total_nt.saturating_sub(SWA_RING_CAP));
            exact_targets_local.push((tail_req_start, total_nt));
            if let Some((ref cap, _, _)) = swa_capture {
                for &snap_end in &cap.end_positions {
                    if snap_end > base_start_pos {
                        let loc_end = (snap_end - base_start_pos).min(total_nt);
                        let loc_start = loc_end.saturating_sub(RADIX_BLOCK_TOKENS);
                        exact_targets_local.push((loc_start, loc_end));
                    }
                }
            }
        }

        let mut idx_sel_valid = vec![false; n_chunks];
        let mut sub_miss_freq = vec![[0u16; 512]; n_chunks];
        let mut active_ci = vec![true; n_chunks];

        for il in 0..self.hp.n_layer {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                self.cold_moe.drain_lookahead()?;
                return Err(ModelError::Cancelled);
            }
            let (freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow) =
                self.hp.layer_rope_params(il);
            let clamp_exp = *self.hp.swiglu_clamp_exp.get(il).unwrap_or(&10.0);
            let clamp_sh = *self.hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0);
            let layer_ratio = self.hp.compress_ratios[il];
            let has_prev = il > 0;

            if prompt_skip_enabled && il > last_kv_src_layer {
                let hops = self.hp.n_layer - il;
                let reach = hops * (SWA_WINDOW - 1);
                for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                    let c_end = c_off + nt_c;
                    active_ci[ci] = exact_targets_local.iter().any(|&(req_start, req_end)| {
                        let cone_start = req_start.saturating_sub(reach);
                        c_end > cone_start && c_off < req_end
                    });
                }
            } else {
                active_ci.fill(true);
            }

            if let Some((ref mut tap, base_tok_off)) = calib_tap
                && il == tap.tap_start_layer
            {
                stream.synchronize()?;
                tap.x_hc_36
                    [base_tok_off * HC_FLAT_DIM..(base_tok_off + total_nt) * HC_FLAT_DIM]
                    .copy_from_slice(&ws.x_hc.as_slice()[..total_nt * HC_FLAT_DIM]);
                tap.hc_pre_ffn_35
                    [base_tok_off * HC_COUNT..(base_tok_off + total_nt) * HC_COUNT]
                    .copy_from_slice(&ws.pre_ffn.as_slice()[..total_nt * HC_COUNT]);
            }

            let mut layer_miss_freq = [0u16; 512];
            let mut layer_missed: Vec<usize> = Vec::with_capacity(n_exp_u);

            // Phase A: Attention + Router + Shared Expert + Resident GPU MoE per causal sub-chunk
            for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                if !active_ci[ci] {
                    sub_miss_freq[ci].fill(0);
                    ws.top_idx.as_mut_slice()[c_off * top_k_u..(c_off + nt_c) * top_k_u].fill(-1);
                    continue;
                }
                let nt_ci = nt_c as i32;
                let nt_cu = nt_c as u32;
                let start_pos_c = if indep_seqs { 0 } else { base_start_pos + c_off };
                let pos_c: Vec<i32> = (0..nt_c).map(|i| (start_pos_c + i) as i32).collect();

                k.cvt_bf16_to_f32(
                    stream,
                    unsafe { ws.x_hc.as_ptr().add(c_off * HC_FLAT_DIM) },
                    self.scratch.x_hc_a.as_mut_ptr(),
                    nt_c * HC_FLAT_DIM,
                )?;
                self.scratch.pos_ids.copy_chunk_from_host(0, &pos_c, stream)?;
                if has_prev {
                    self.scratch.hc_pre_ffn.copy_chunk_from_host(
                        0,
                        &ws.pre_ffn.as_slice()[c_off * HC_COUNT..(c_off + nt_c) * HC_COUNT],
                        stream,
                    )?;
                }

                if let (Some(engram), Some(ple)) = (&self.layers[il].engram, &self.ple_gatherer) {
                    let cols_dim = self.hp.ple_cols_per_layer() * self.hp.ple_head_dim;
                    let sub_toks = &slab_tokens[c_off..c_off + nt_c];
                    let hist = if indep_seqs {
                        &[][..]
                    } else {
                        &full_hist_toks[..start_pos_c]
                    };
                    let gathered = ple.gather_token_engram_f32(
                        &self.hp,
                        engram.ple_idx,
                        sub_toks,
                        hist,
                        &self.cpu_pool,
                    );
                    if let Some((ref mut tap, base_tok_off)) = calib_tap {
                        let dst_off = (base_tok_off + c_off) * cols_dim;
                        let dst_opt = if il == 1 {
                            Some(&mut tap.engram_in_l1[dst_off..dst_off + nt_c * cols_dim])
                        } else if il == 14 {
                            Some(&mut tap.engram_in_l14[dst_off..dst_off + nt_c * cols_dim])
                        } else {
                            None
                        };
                        if let Some(dst) = dst_opt {
                            for (d, &v) in dst.iter_mut().zip(gathered[..nt_c * cols_dim].iter()) {
                                *d = f32_to_bf16_bits_rne(v);
                            }
                        }
                    }
                    self.scratch.engram_in.copy_chunk_from_host(0, &gathered, stream)?;
                    k.gemm_quant(
                        stream,
                        engram.kv.as_u8_ptr(),
                        self.scratch.engram_in.as_ptr(),
                        self.scratch.engram_proj.as_mut_ptr(),
                        ((HC_COUNT + 1) * N_EMBD) as i32,
                        cols_dim as i32,
                        engram.kv.qt,
                        nt_cu,
                    )?;
                    k.dsv41_engram_inject(
                        stream,
                        self.scratch.x_hc_a.as_mut_ptr(),
                        self.scratch.engram_proj.as_ptr(),
                        engram.gate.as_f32_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_ci,
                    )?;
                }

                if let Some((ref mut tap, base_tok_off)) = calib_tap
                    && (37..=39).contains(&il)
                {
                    let tap_idx = il - 37;
                    k.mhc_mean_4(
                        stream,
                        self.scratch.x_hc_a.as_ptr(),
                        self.scratch.dspark_tap[tap_idx].as_mut_ptr(),
                        n_embd_i,
                        nt_ci,
                    )?;
                    let mut tap_f32_tmp = vec![0.0f32; nt_c * N_EMBD];
                    self.scratch.dspark_tap[tap_idx].copy_slice_to_host(
                        0,
                        &mut tap_f32_tmp,
                        stream,
                    )?;
                    stream.synchronize()?;
                    let dst_off = (base_tok_off + c_off) * N_EMBD;
                    for (d, &v) in tap.dspark_taps[tap_idx][dst_off..dst_off + nt_c * N_EMBD]
                        .iter_mut()
                        .zip(tap_f32_tmp.iter())
                    {
                        *d = f32_to_bf16_bits_rne(v);
                    }
                } else if has_dspark
                    && let Some(tap_idx) = self
                        .dspark
                        .as_ref()
                        .and_then(|d| d.dhp.target_layers.iter().position(|&tl| tl == il))
                    && tap_idx < DSPARK_TARGET_TAPS
                    && c_off + nt_c > tail_tap_start
                {
                    k.mhc_mean_4(
                        stream,
                        self.scratch.x_hc_a.as_ptr(),
                        self.scratch.dspark_tap[tap_idx].as_mut_ptr(),
                        n_embd_i,
                        nt_ci,
                    )?;
                    let local_start = tail_tap_start.saturating_sub(c_off);
                    let rows_keep = nt_c - local_start;
                    let dst_row = c_off + local_start - tail_tap_start;
                    self.scratch.dspark_tap[tap_idx].copy_slice_to_host(
                        local_start * N_EMBD,
                        &mut ws.dspark_tap[tap_idx].as_mut_slice()
                            [dst_row * N_EMBD..(dst_row + rows_keep) * N_EMBD],
                        stream,
                    )?;
                }

                {
                    let layer = &self.layers[il];
                    k.rmsnorm_noweight(
                        stream,
                        self.scratch.x_hc_a.as_ptr(),
                        self.scratch.x_hc_norm.as_mut_ptr(),
                        nt_ci,
                        HC_FLAT_DIM as i32,
                        self.hp.rms_norm_eps,
                    )?;
                    gemm_f32_exact(
                        k,
                        stream,
                        &layer.hc_attn_fn,
                        self.scratch.x_hc_norm.as_ptr(),
                        self.scratch.hc_mixes.as_mut_ptr(),
                        24,
                        HC_FLAT_DIM as i32,
                        nt_cu,
                    )?;
                    k.dsv41_hc_sinkhorn(
                        stream,
                        self.scratch.hc_mixes.as_ptr(),
                        layer.hc_attn_scale.as_f32_ptr(),
                        layer.hc_attn_base.as_f32_ptr(),
                        self.scratch.hc_pre_attn.as_mut_ptr(),
                        self.scratch.hc_post.as_mut_ptr(),
                        self.scratch.hc_comb.as_mut_ptr(),
                        self.hp.hc_eps,
                        self.hp.hc_sinkhorn_iters as i32,
                        nt_ci,
                    )?;
                    let pre_prev = if has_prev {
                        self.scratch.hc_pre_ffn.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    k.dsv41_hc_apply_pre(
                        stream,
                        self.scratch.x_hc_a.as_ptr(),
                        pre_prev,
                        layer.attn_norm.as_f32_ptr(),
                        self.scratch.cur_norm.as_mut_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_ci,
                    )?;

                    k.gemm_quant(
                        stream,
                        layer.q_a.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.q_a_buf.as_mut_ptr(),
                        self.hp.q_lora_rank as i32,
                        n_embd_i,
                        layer.q_a.qt,
                        nt_cu,
                    )?;
                    k.rmsnorm_grouped(
                        stream,
                        self.scratch.q_a_buf.as_ptr(),
                        layer.q_a_norm.as_f32_ptr(),
                        self.scratch.q_a_norm.as_mut_ptr(),
                        nt_cu,
                        self.hp.q_lora_rank as i32,
                        1,
                        self.hp.rms_norm_eps,
                    )?;
                    k.gemm_quant(
                        stream,
                        layer.q_b.as_u8_ptr(),
                        self.scratch.q_a_norm.as_ptr(),
                        self.scratch.q_buf.as_mut_ptr(),
                        (self.hp.n_head * COMP_DIM) as i32,
                        self.hp.q_lora_rank as i32,
                        layer.q_b.qt,
                        nt_cu,
                    )?;
                    k.dsv41_rope_tail(
                        stream,
                        self.scratch.q_buf.as_mut_ptr(),
                        self.scratch.pos_ids.as_ptr(),
                        self.hp.n_head as i32,
                        COMP_DIM as i32,
                        self.hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        false,
                        nt_ci,
                    )?;

                    k.gemm_quant(
                        stream,
                        layer.kv.as_u8_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.kv_buf.as_mut_ptr(),
                        COMP_DIM as i32,
                        n_embd_i,
                        layer.kv.qt,
                        nt_cu,
                    )?;
                    k.rmsnorm_grouped(
                        stream,
                        self.scratch.kv_buf.as_ptr(),
                        layer.kv_a_norm.as_f32_ptr(),
                        self.scratch.kv_norm.as_mut_ptr(),
                        nt_cu,
                        COMP_DIM as i32,
                        1,
                        self.hp.rms_norm_eps,
                    )?;
                    k.dsv41_rope_tail(
                        stream,
                        self.scratch.kv_norm.as_mut_ptr(),
                        self.scratch.pos_ids.as_ptr(),
                        1,
                        COMP_DIM as i32,
                        self.hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        false,
                        nt_ci,
                    )?;
                    k.dsv41_store_kv_fp16(
                        stream,
                        self.scratch.kv_norm.as_ptr(),
                        self.scratch.raw_kv_batch.as_mut_ptr(),
                        0,
                        COMP_DIM as i32,
                        0,
                        nt_ci,
                    )?;

                    if let Some(ref kv_prod) = layer.kv_prod {
                        k.gemm_quant(
                            stream,
                            kv_prod.comp_kv.as_u8_ptr(),
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.ckv_buf.as_mut_ptr(),
                            COMP_DIM as i32,
                            n_embd_i,
                            kv_prod.comp_kv.qt,
                            nt_cu,
                        )?;
                        if let Some(ref cgate) = kv_prod.comp_gate {
                            k.gemm_quant(
                                stream,
                                cgate.as_u8_ptr(),
                                self.scratch.cur_norm.as_ptr(),
                                self.scratch.cgate_buf.as_mut_ptr(),
                                COMP_DIM as i32,
                                n_embd_i,
                                cgate.qt,
                                nt_cu,
                            )?;
                        }
                        let slot = &mut self.state_pool.slots[recr_slot];
                        let kv_idx = kv_prod.kv_idx;
                        let new_end = start_pos_c + nt_c;
                        if kv_prod.ratio == 2 {
                            let kv_row_off = if indep_seqs { c_off / 2 } else { 0 };
                            let old_blocks = start_pos_c / 2;
                            let new_total = new_end / 2;
                            let n_new_blocks = new_total.saturating_sub(old_blocks);
                            if n_new_blocks > 0 {
                                k.dsv41_compressor_pool_r2_fp8(
                                    stream,
                                    self.scratch.ckv_buf.as_ptr(),
                                    self.scratch.cgate_buf.as_ptr(),
                                    kv_prod.comp_norm.as_f32_ptr(),
                                    slot.comp_rem_ckv[kv_idx].as_ptr(),
                                    slot.comp_rem_cgate[kv_idx].as_ptr(),
                                    self.scratch.comp_latent.as_mut_ptr(),
                                    unsafe { slot.comp_kv_fp8[kv_idx].as_mut_ptr().add(kv_row_off * COMP_DIM) },
                                    unsafe { slot.comp_kv_scale[kv_idx].as_mut_ptr().add(kv_row_off) },
                                    COMP_DIM as i32,
                                    start_pos_c as i32,
                                    self.hp.rope_dim as i32,
                                    freq_base,
                                    yarn_scale,
                                    orig_ctx,
                                    beta_fast,
                                    beta_slow,
                                    self.hp.rms_norm_eps,
                                    n_new_blocks as i32,
                                )?;
                                let blk_pos: Vec<i32> = (0..n_new_blocks)
                                    .map(|j| ((old_blocks + j) * 2) as i32)
                                    .collect();
                                self.scratch.idx_pos_tmp.copy_chunk_from_host(0, &blk_pos, stream)?;
                                k.gemm_quant(
                                    stream,
                                    kv_prod.idx_attn_k.as_u8_ptr(),
                                    self.scratch.comp_latent.as_ptr(),
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    IDX_DIM as i32,
                                    COMP_DIM as i32,
                                    kv_prod.idx_attn_k.qt,
                                    n_new_blocks as u32,
                                )?;
                                k.rmsnorm_grouped(
                                    stream,
                                    self.scratch.idx_k_tmp.as_ptr(),
                                    kv_prod.idx_k_norm.as_f32_ptr(),
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    n_new_blocks as u32,
                                    IDX_DIM as i32,
                                    1,
                                    self.hp.rms_norm_eps,
                                )?;
                                k.dsv41_rope_tail(
                                    stream,
                                    self.scratch.idx_k_tmp.as_mut_ptr(),
                                    self.scratch.idx_pos_tmp.as_ptr(),
                                    1,
                                    IDX_DIM as i32,
                                    self.hp.rope_dim as i32,
                                    freq_base,
                                    yarn_scale,
                                    orig_ctx,
                                    beta_fast,
                                    beta_slow,
                                    false,
                                    n_new_blocks as i32,
                                )?;
                                k.dsv41_store_kv_fp8(
                                    stream,
                                    self.scratch.idx_k_tmp.as_ptr(),
                                    unsafe { slot.idx_k_fp8[kv_idx].as_mut_ptr().add(kv_row_off * IDX_DIM) },
                                    unsafe { slot.idx_k_scale[kv_idx].as_mut_ptr().add(kv_row_off) },
                                    old_blocks as i32,
                                    IDX_DIM as i32,
                                    n_new_blocks as i32,
                                )?;
                            }
                            if (new_end & 1) == 1 {
                                unsafe {
                                    hip_copy_d2d_f32(
                                        slot.comp_rem_ckv[kv_idx].as_mut_ptr(),
                                        self.scratch.ckv_buf.as_ptr().add((nt_c - 1) * COMP_DIM),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                    hip_copy_d2d_f32(
                                        slot.comp_rem_cgate[kv_idx].as_mut_ptr(),
                                        self.scratch.cgate_buf.as_ptr().add((nt_c - 1) * COMP_DIM),
                                        COMP_DIM,
                                        stream,
                                    )?;
                                }
                            }
                        } else {
                            let kv_row_off = if indep_seqs { c_off } else { 0 };
                            k.rmsnorm_grouped(
                                stream,
                                self.scratch.ckv_buf.as_ptr(),
                                kv_prod.comp_norm.as_f32_ptr(),
                                self.scratch.comp_latent.as_mut_ptr(),
                                nt_cu,
                                COMP_DIM as i32,
                                1,
                                self.hp.rms_norm_eps,
                            )?;
                            k.gemm_quant(
                                stream,
                                kv_prod.idx_attn_k.as_u8_ptr(),
                                self.scratch.comp_latent.as_ptr(),
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                IDX_DIM as i32,
                                COMP_DIM as i32,
                                kv_prod.idx_attn_k.qt,
                                nt_cu,
                            )?;
                            k.rmsnorm_grouped(
                                stream,
                                self.scratch.idx_k_tmp.as_ptr(),
                                kv_prod.idx_k_norm.as_f32_ptr(),
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                nt_cu,
                                IDX_DIM as i32,
                                1,
                                self.hp.rms_norm_eps,
                            )?;
                            k.dsv41_rope_tail(
                                stream,
                                self.scratch.idx_k_tmp.as_mut_ptr(),
                                self.scratch.pos_ids.as_ptr(),
                                1,
                                IDX_DIM as i32,
                                self.hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                false,
                                nt_ci,
                            )?;
                            k.dsv41_store_kv_fp8(
                                stream,
                                self.scratch.idx_k_tmp.as_ptr(),
                                unsafe { slot.idx_k_fp8[kv_idx].as_mut_ptr().add(kv_row_off * IDX_DIM) },
                                unsafe { slot.idx_k_scale[kv_idx].as_mut_ptr().add(kv_row_off) },
                                start_pos_c as i32,
                                IDX_DIM as i32,
                                nt_ci,
                            )?;
                            k.dsv41_rope_tail(
                                stream,
                                self.scratch.comp_latent.as_mut_ptr(),
                                self.scratch.pos_ids.as_ptr(),
                                1,
                                COMP_DIM as i32,
                                self.hp.rope_dim as i32,
                                freq_base,
                                yarn_scale,
                                orig_ctx,
                                beta_fast,
                                beta_slow,
                                false,
                                nt_ci,
                            )?;
                            k.dsv41_store_kv_fp8(
                                stream,
                                self.scratch.comp_latent.as_ptr(),
                                unsafe { slot.comp_kv_fp8[kv_idx].as_mut_ptr().add(kv_row_off * COMP_DIM) },
                                unsafe { slot.comp_kv_scale[kv_idx].as_mut_ptr().add(kv_row_off) },
                                start_pos_c as i32,
                                COMP_DIM as i32,
                                nt_ci,
                            )?;
                        }
                    }

                    let n_comp = if layer_ratio > 0 {
                        (start_pos_c + nt_c) / layer_ratio
                    } else {
                        0
                    };
                    let use_comp =
                        layer_ratio > 0 && (start_pos_c + nt_c) > SWA_WINDOW && n_comp > 0;
                    if let Some(ref idx_q) = layer.idx_query
                        && use_comp
                    {
                        k.gemm_quant(
                            stream,
                            idx_q.attn_q_b.as_u8_ptr(),
                            self.scratch.q_a_norm.as_ptr(),
                            self.scratch.idx_q_buf.as_mut_ptr(),
                            (IDX_HEADS * IDX_DIM) as i32,
                            self.hp.q_lora_rank as i32,
                            idx_q.attn_q_b.qt,
                            nt_cu,
                        )?;
                        k.dsv41_rope_tail(
                            stream,
                            self.scratch.idx_q_buf.as_mut_ptr(),
                            self.scratch.pos_ids.as_ptr(),
                            IDX_HEADS as i32,
                            IDX_DIM as i32,
                            self.hp.rope_dim as i32,
                            freq_base,
                            yarn_scale,
                            orig_ctx,
                            beta_fast,
                            beta_slow,
                            false,
                            nt_ci,
                        )?;
                        k.gemm_quant(
                            stream,
                            idx_q.proj.as_u8_ptr(),
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.idx_w_buf.as_mut_ptr(),
                            IDX_HEADS as i32,
                            n_embd_i,
                            idx_q.proj.qt,
                            nt_cu,
                        )?;
                        let kv_src_layer = self.hp.kv_src_of_layer[il];
                        let src_ratio = self
                            .hp
                            .compress_ratios
                            .get(kv_src_layer)
                            .copied()
                            .unwrap_or(1)
                            .max(1);
                        let kv_row_off = if indep_seqs { c_off / src_ratio } else { 0 };
                        let kv_idx = self
                            .hp
                            .kv_source_layers
                            .iter()
                            .position(|&l| l == kv_src_layer)
                            .unwrap_or(0);
                        let slot = &self.state_pool.slots[recr_slot];
                        let cand_bs = self.hp.index_cand_block_size.max(1);
                        let is_cand_src = self.hp.index_cand_source_layer == Some(il);
                        let use_cand_mask =
                            self.hp.index_cand_source_layer.is_some_and(|cl| il > cl);
                        let cand_src_ratio = self
                            .hp
                            .index_cand_source_layer
                            .and_then(|cl| self.hp.compress_ratios.get(cl).copied())
                            .unwrap_or(1)
                            .max(1);
                        let n_comp_cand_src = (start_pos_c + nt_c) / cand_src_ratio;
                        let n_cand_blocks = n_comp_cand_src.div_ceil(cand_bs).max(1);
                        let need_cand = (is_cand_src || use_cand_mask) && n_cand_blocks > cand_top_k;
                        if use_cand_mask && need_cand {
                            let need_len = nt_c * n_cand_blocks;
                            if ws.cand_mask[ci].len() >= need_len {
                                self.scratch.idx_cand_mask.copy_chunk_from_host(
                                    0,
                                    &ws.cand_mask[ci][..need_len],
                                    stream,
                                )?;
                            }
                        }
                        let w_scale = ((IDX_HEADS * IDX_DIM) as f32).sqrt().recip();
                        let mut q0 = 0usize;
                        while q0 < nt_c {
                            let q_nt = (nt_c - q0).min(self.scratch.idx_q_tile);
                            let scores_ptr = self.scratch.idx_scores.as_mut_ptr();
                            let cand_mask_ptr = if use_cand_mask && n_cand_blocks > cand_top_k {
                                unsafe { self.scratch.idx_cand_mask.as_ptr().add(q0 * n_cand_blocks) }
                            } else {
                                std::ptr::null()
                            };
                            k.dsv41_indexer_score_fp8(
                                stream,
                                unsafe { self.scratch.idx_q_buf.as_ptr().add(q0 * IDX_HEADS * IDX_DIM) },
                                unsafe { self.scratch.idx_w_buf.as_ptr().add(q0 * IDX_HEADS) },
                                unsafe { slot.idx_k_fp8[kv_idx].as_ptr().add(kv_row_off * IDX_DIM) },
                                unsafe { slot.idx_k_scale[kv_idx].as_ptr().add(kv_row_off) },
                                cand_mask_ptr,
                                unsafe { self.scratch.pos_ids.as_ptr().add(q0) },
                                scores_ptr,
                                self.scratch.idx_score_stride as i32,
                                n_comp as i32,
                                IDX_HEADS as i32,
                                layer_ratio as i32,
                                SWA_WINDOW as i32,
                                cand_bs as i32,
                                n_cand_blocks as i32,
                                w_scale,
                                q_nt as i32,
                            )?;
                            if is_cand_src && n_cand_blocks > cand_top_k {
                                let cand_scores_ptr = self.scratch.idx_cand_scores.as_mut_ptr();
                                let cand_mask_mut = unsafe {
                                    self.scratch.idx_cand_mask.as_mut_ptr().add(q0 * n_cand_blocks)
                                };
                                k.dsv41_indexer_cand_pool(
                                    stream,
                                    scores_ptr,
                                    cand_scores_ptr,
                                    self.scratch.idx_score_stride as i32,
                                    n_comp as i32,
                                    n_cand_blocks as i32,
                                    cand_bs as i32,
                                    q_nt as i32,
                                )?;
                                k.dsv41_radix_topk(
                                    stream,
                                    cand_scores_ptr,
                                    std::ptr::null_mut(),
                                    cand_mask_mut,
                                    n_cand_blocks as i32,
                                    n_cand_blocks as i32,
                                    cand_top_k as i32,
                                    q_nt as i32,
                                    -1e20,
                                )?;
                            }
                            k.dsv41_radix_topk(
                                stream,
                                scores_ptr,
                                unsafe { self.scratch.idx_sel.as_mut_ptr().add(q0 * IDX_TOP_K) },
                                std::ptr::null_mut(),
                                self.scratch.idx_score_stride as i32,
                                n_comp as i32,
                                top_k_idx as i32,
                                q_nt as i32,
                                -1e20,
                            )?;
                            q0 += q_nt;
                        }
                        if is_cand_src && n_cand_blocks > cand_top_k {
                            ws.cand_mask[ci].resize(nt_c * n_cand_blocks, 0);
                            self.scratch.idx_cand_mask.copy_slice_to_host(
                                0,
                                &mut ws.cand_mask[ci],
                                stream,
                            )?;
                        }
                        self.scratch.idx_sel.copy_slice_to_host(
                            0,
                            &mut ws.idx_sel.as_mut_slice()[c_off * IDX_TOP_K..(c_off + nt_c) * IDX_TOP_K],
                            stream,
                        )?;
                        idx_sel_valid[ci] = true;
                    } else if layer.idx_query.is_none() && use_comp && idx_sel_valid[ci] {
                        self.scratch.idx_sel.copy_chunk_from_host(
                            0,
                            &ws.idx_sel.as_slice()[c_off * IDX_TOP_K..(c_off + nt_c) * IDX_TOP_K],
                            stream,
                        )?;
                    }

                    let kv_src_layer = self.hp.kv_src_of_layer[il];
                    let src_ratio_attn = self
                        .hp
                        .compress_ratios
                        .get(kv_src_layer)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let kv_row_off_attn = if indep_seqs { c_off / src_ratio_attn } else { 0 };
                    let kv_src_idx = self
                        .hp
                        .kv_source_layers
                        .iter()
                        .position(|&l| l == kv_src_layer)
                        .unwrap_or(0);
                    let slot = &mut self.state_pool.slots[recr_slot];
                    let (comp_kv_ptr, comp_sc_ptr, sel_ptr, max_sel, comp_cap) = if use_comp {
                        (
                            unsafe {
                                slot.comp_kv_fp8[kv_src_idx]
                                    .as_ptr()
                                    .add(kv_row_off_attn * COMP_DIM)
                            },
                            unsafe { slot.comp_kv_scale[kv_src_idx].as_ptr().add(kv_row_off_attn) },
                            self.scratch.idx_sel.as_ptr(),
                            top_k_idx as i32,
                            n_comp as i32,
                        )
                    } else {
                        (
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            0,
                        )
                    };
                    k.dsv41_mla_attn_512_fp8(
                        stream,
                        self.scratch.q_buf.as_ptr(),
                        slot.raw_kv[il].as_ptr(),
                        self.scratch.raw_kv_batch.as_ptr(),
                        comp_kv_ptr,
                        comp_sc_ptr,
                        sel_ptr,
                        layer.sinks.as_f32_ptr(),
                        self.scratch.attn_raw.as_mut_ptr(),
                        self.hp.n_head as i32,
                        SWA_RING_CAP as i32,
                        start_pos_c as i32,
                        SWA_WINDOW as i32,
                        max_sel,
                        comp_cap,
                        kq_scale,
                        false,
                        nt_ci,
                    )?;
                    k.dsv41_store_kv_fp16(
                        stream,
                        self.scratch.kv_norm.as_ptr(),
                        slot.raw_kv[il].as_mut_ptr(),
                        start_pos_c as i32,
                        COMP_DIM as i32,
                        SWA_RING_MASK,
                        nt_ci,
                    )?;
                    if let Some(cap_idx) = cap_slot_for_ci[ci]
                        && let Some((ref mut cap, _, _)) = swa_capture
                    {
                        let snap_end = cap.end_positions[cap_idx];
                        let ring_half_row = (snap_end - RADIX_BLOCK_TOKENS) & (SWA_RING_CAP - 1);
                        let row_elems = RADIX_BLOCK_TOKENS * COMP_DIM;
                        let dst_off = il * row_elems;
                        slot.raw_kv[il].copy_slice_to_host(
                            ring_half_row * COMP_DIM,
                            &mut cap.raw_kvs[cap_idx][dst_off..dst_off + row_elems],
                            stream,
                        )?;
                    }

                    k.dsv41_rope_tail(
                        stream,
                        self.scratch.attn_raw.as_mut_ptr(),
                        self.scratch.pos_ids.as_ptr(),
                        self.hp.n_head as i32,
                        COMP_DIM as i32,
                        self.hp.rope_dim as i32,
                        freq_base,
                        yarn_scale,
                        orig_ctx,
                        beta_fast,
                        beta_slow,
                        true,
                        nt_ci,
                    )?;
                    let oa_in_dim = (self.hp.n_head / self.hp.attn_out_groups) * COMP_DIM;
                    let rb_oa = layer.output_a.qt.row_bytes(oa_in_dim);
                    let hs_oa = self.hp.attn_out_lora_rank * rb_oa;
                    k.batched_head_gemm_quant(
                        stream,
                        layer.output_a.as_u8_ptr(),
                        self.scratch.attn_raw.as_ptr(),
                        self.scratch.attn_mid.as_mut_ptr(),
                        nt_ci,
                        self.hp.attn_out_groups as i32,
                        self.hp.attn_out_lora_rank as i32,
                        oa_in_dim as i32,
                        hs_oa,
                        rb_oa,
                        layer.output_a.qt,
                    )?;
                    let slab_layer_lora = self.lora.active().and_then(|a| a.layers.get(il));
                    k.gemm_quant(
                        stream,
                        layer.output_b.as_u8_ptr(),
                        self.scratch.attn_mid.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        n_embd_i,
                        (self.hp.attn_out_groups * self.hp.attn_out_lora_rank) as i32,
                        layer.output_b.qt,
                        nt_cu,
                    )?;
                    if let Some(lp) = slab_layer_lora.and_then(|s| s.attn_out.as_ref()) {
                        lp.apply(
                            k,
                            stream,
                            self.scratch.attn_mid.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            nt_ci,
                        )?;
                    }
                    k.mhc_post_combine_rmsnorm_noweight(
                        stream,
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.x_hc_a.as_ptr(),
                        self.scratch.hc_post.as_ptr(),
                        self.scratch.hc_comb.as_ptr(),
                        self.scratch.x_hc_b.as_mut_ptr(),
                        self.scratch.x_hc_norm.as_mut_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_ci,
                    )?;

                    // Lagged mHC Pre-FFN (`x_hc_norm` fused above) + Router
                    gemm_f32_exact(
                        k,
                        stream,
                        &layer.hc_ffn_fn,
                        self.scratch.x_hc_norm.as_ptr(),
                        self.scratch.hc_mixes.as_mut_ptr(),
                        24,
                        HC_FLAT_DIM as i32,
                        nt_cu,
                    )?;
                    k.dsv41_hc_sinkhorn(
                        stream,
                        self.scratch.hc_mixes.as_ptr(),
                        layer.hc_ffn_scale.as_f32_ptr(),
                        layer.hc_ffn_base.as_f32_ptr(),
                        self.scratch.hc_pre_ffn.as_mut_ptr(),
                        self.scratch.hc_post.as_mut_ptr(),
                        self.scratch.hc_comb.as_mut_ptr(),
                        self.hp.hc_eps,
                        self.hp.hc_sinkhorn_iters as i32,
                        nt_ci,
                    )?;
                    k.dsv41_hc_apply_pre(
                        stream,
                        self.scratch.x_hc_b.as_ptr(),
                        self.scratch.hc_pre_attn.as_ptr(),
                        layer.ffn_norm.as_f32_ptr(),
                        self.scratch.cur_norm.as_mut_ptr(),
                        n_embd_i,
                        self.hp.rms_norm_eps,
                        nt_ci,
                    )?;

                    gemm_f32_exact(
                        k,
                        stream,
                        &layer.gate_inp,
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.router_logits.as_mut_ptr(),
                        n_exp,
                        n_embd_i,
                        nt_cu,
                    )?;
                    if let Some(lp) = slab_layer_lora.and_then(|s| s.router.as_ref()) {
                        lp.apply(
                            k,
                            stream,
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.router_logits.as_mut_ptr(),
                            nt_ci,
                        )?;
                    }
                    let slab_chunk_has_vl = !abs_slab_spans.is_empty() && {
                        let c_abs_start = base_start_pos + c_off;
                        let c_abs_end = c_abs_start + nt_c;
                        abs_slab_spans.iter().any(|&(sp_start, enc)| {
                            sp_start + enc.n_tokens > c_abs_start && sp_start < c_abs_end
                        })
                    };
                    if let Some(ref b_vl) = layer.exp_probs_b_vl.as_ref().filter(|_| slab_chunk_has_vl) {
                        let tok_i32: Vec<i32> = slab_tokens[c_off..c_off + nt_c]
                            .iter()
                            .map(|&t| t as i32)
                            .collect();
                        self.scratch.token_ids.copy_chunk_from_host(0, &tok_i32, stream)?;
                        k.moe_topk_sqrtsoftplus_bias_vl(
                            stream,
                            self.scratch.router_logits.as_ptr(),
                            layer.exp_probs_b.as_f32_ptr(),
                            b_vl.as_f32_ptr(),
                            self.scratch.token_ids.as_ptr(),
                            DSV41_IMAGE_TOKEN_ID,
                            self.scratch.top_idx.as_mut_ptr(),
                            self.scratch.top_wts.as_mut_ptr(),
                            nt_ci,
                            n_exp,
                            top_k,
                            self.hp.expert_weights_norm,
                            self.hp.expert_weights_scale,
                        )?;
                    } else {
                        k.moe_topk_sqrtsoftplus_bias(
                            stream,
                            self.scratch.router_logits.as_ptr(),
                            layer.exp_probs_b.as_f32_ptr(),
                            self.scratch.top_idx.as_mut_ptr(),
                            self.scratch.top_wts.as_mut_ptr(),
                            nt_ci,
                            n_exp,
                            top_k,
                            self.hp.expert_weights_norm,
                            self.hp.expert_weights_scale,
                        )?;
                    }
                }

                let topk_c = nt_c * top_k_u;
                k.cvt_f32_to_bf16(
                    stream,
                    self.scratch.x_hc_b.as_ptr(),
                    unsafe { ws.x_hc.as_mut_ptr().add(c_off * HC_FLAT_DIM) },
                    nt_c * HC_FLAT_DIM,
                )?;
                self.scratch.hc_pre_ffn.copy_slice_to_host(
                    0,
                    &mut ws.pre_ffn.as_mut_slice()[c_off * HC_COUNT..(c_off + nt_c) * HC_COUNT],
                    stream,
                )?;
                self.scratch.hc_post.copy_slice_to_host(
                    0,
                    &mut ws.ffn_post.as_mut_slice()[c_off * HC_COUNT..(c_off + nt_c) * HC_COUNT],
                    stream,
                )?;
                self.scratch.hc_comb.copy_slice_to_host(
                    0,
                    &mut ws.ffn_comb.as_mut_slice()[c_off * 16..(c_off + nt_c) * 16],
                    stream,
                )?;
                self.scratch.cur_norm.copy_slice_to_host(
                    0,
                    &mut ws.cur_norm.as_mut_slice()[c_off * N_EMBD..(c_off + nt_c) * N_EMBD],
                    stream,
                )?;
                self.scratch.top_idx.copy_slice_to_host(
                    0,
                    &mut ws.top_idx.as_mut_slice()[c_off * top_k_u..c_off * top_k_u + topk_c],
                    stream,
                )?;
                self.scratch.top_wts.copy_slice_to_host(
                    0,
                    &mut ws.top_wts.as_mut_slice()[c_off * top_k_u..c_off * top_k_u + topk_c],
                    stream,
                )?;
                self.d2h_ev.record(stream)?;

                if let Some(ref gm) = self.layers[il].gpu_moe {
                    gm.wait_promo_on(stream)?;
                    k.moe_build_buckets(
                        stream,
                        self.scratch.top_idx.as_ptr(),
                        gm.exp_to_slot.as_ptr(),
                        self.scratch.act_slots.as_mut_ptr(),
                        self.scratch.bkt_offs.as_mut_ptr(),
                        self.scratch.bkt_assigns.as_mut_ptr(),
                        self.scratch.d_n_act.as_mut_ptr(),
                        self.scratch.d_miss.as_mut_ptr(),
                        topk_c as i32,
                        n_exp,
                    )?;
                }

                self.scratch.sub_out.zero_async(stream)?;
                let slab_layer_lora = self.lora.active().and_then(|a| a.layers.get(il));
                let shexp_g = self.scratch.work1.as_mut_ptr();
                let shexp_u = unsafe { shexp_g.add(nt_c * self.hp.n_ff_exp) };
                let shexp_o = unsafe { shexp_u.add(nt_c * self.hp.n_ff_exp) };
                run_clamped_shexp_add(
                    k,
                    stream,
                    &self.layers[il].gate_shexp,
                    &self.layers[il].up_shexp,
                    &self.layers[il].down_shexp,
                    &self.scratch.cur_norm,
                    shexp_g,
                    shexp_u,
                    shexp_o,
                    self.scratch.sub_out.as_mut_ptr(),
                    n_embd_i,
                    nt_ci,
                    clamp_sh,
                    slab_layer_lora.and_then(|s| s.ffn_down.as_ref()),
                )?;

                self.d2h_ev.synchronize()?;

                let top_idx_c =
                    &ws.top_idx.as_slice()[c_off * top_k_u..c_off * top_k_u + topk_c];
                sub_miss_freq[ci].fill(0);

                let mut hot_n_active = 0usize;
                let mut hot_max_m = 0usize;
                let mut lent_n_active = 0usize;
                let mut lent_max_m = 0usize;
                if let Some(gm) = self.layers[il].gpu_moe.as_mut() {
                    gm.cur_stamp += 1;
                    let stamp = gm.cur_stamp;
                    let mut res_freq = [0u16; 512];
                    let mut res_n_active = 0usize;
                    let mut res_max_m = 0usize;
                    let mut hot_freq = [0u16; 512];
                    let mut lent_freq = [0u16; 512];
                    let mut miss_count = 0usize;
                    for &ex_i in top_idx_c {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let comb = gm.combined_e2s_host[ex];
                            if comb < 0 {
                                miss_count += 1;
                                sub_miss_freq[ci][ex] = sub_miss_freq[ci][ex].saturating_add(1);
                                if layer_miss_freq[ex] == 0 {
                                    layer_missed.push(ex);
                                }
                                layer_miss_freq[ex] = layer_miss_freq[ex].saturating_add(1);
                            } else if dsv41_comb_is_hot(comb) {
                                hot_freq[ex] = hot_freq[ex].saturating_add(1);
                                if hot_freq[ex] == 1 {
                                    hot_n_active += 1;
                                }
                                hot_max_m = hot_max_m.max(hot_freq[ex] as usize);
                            } else if dsv41_comb_is_lent(comb) {
                                lent_freq[ex] = lent_freq[ex].saturating_add(1);
                                if lent_freq[ex] == 1 {
                                    lent_n_active += 1;
                                }
                                lent_max_m = lent_max_m.max(lent_freq[ex] as usize);
                            } else {
                                let s = comb as usize;
                                if gm.slot_stamp[s] != stamp {
                                    gm.slot_stamp[s] = stamp;
                                    if gm.slot_ref[s] < 3 {
                                        gm.slot_ref[s] += 1;
                                    }
                                }
                                res_freq[ex] = res_freq[ex].saturating_add(1);
                                if res_freq[ex] == 1 {
                                    res_n_active += 1;
                                }
                                res_max_m = res_max_m.max(res_freq[ex] as usize);
                            }
                        }
                    }
                    self.stats.moe_lookups += topk_c as u64;
                    self.stats.moe_hits += topk_c.saturating_sub(miss_count) as u64;

                    if res_n_active > 0 && !gm.slot_to_exp.is_empty() {
                        let max_buckets = gm.slot_to_exp.len().min(topk_c).max(1) as u32;
                        let res_buckets = (res_n_active as u32).min(max_buckets).max(1);
                        let res_max_m_u = (res_max_m as u32).max(1);
                        let (simt_max_m, wmma_min_m): (i32, i32) =
                            if nt_c > 128 { (4, 5) } else { (8, 9) };
                        k.moe_gate_up_bucketed_clamped(
                            stream,
                            gm.gate.as_u8_ptr(),
                            gm.gate_exp_stride,
                            gm.up.as_u8_ptr(),
                            gm.up_exp_stride,
                            self.scratch.act_slots.as_ptr(),
                            self.scratch.bkt_offs.as_ptr(),
                            self.scratch.bkt_assigns.as_ptr(),
                            self.scratch.d_n_act.as_ptr(),
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.work0.as_mut_ptr(),
                            n_embd_i,
                            n_ff,
                            top_k,
                            gm.gate.qt,
                            gm.up.qt,
                            res_buckets,
                            simt_max_m,
                            clamp_exp,
                        )?;
                        k.moe_wmma_gate_up_bucketed_clamped(
                            stream,
                            gm.gate.as_u8_ptr(),
                            gm.gate_exp_stride,
                            gm.up.as_u8_ptr(),
                            gm.up_exp_stride,
                            self.scratch.act_slots.as_ptr(),
                            self.scratch.bkt_offs.as_ptr(),
                            self.scratch.bkt_assigns.as_ptr(),
                            self.scratch.d_n_act.as_ptr(),
                            self.scratch.cur_norm.as_ptr(),
                            self.scratch.work0.as_mut_ptr(),
                            n_embd_i,
                            n_ff,
                            top_k,
                            gm.gate.qt,
                            gm.up.qt,
                            res_buckets,
                            wmma_min_m,
                            res_max_m_u,
                            clamp_exp,
                        )?;
                        k.moe_down_bucketed_atomic(
                            stream,
                            gm.down.as_u8_ptr(),
                            gm.down_exp_stride,
                            self.scratch.act_slots.as_ptr(),
                            self.scratch.bkt_offs.as_ptr(),
                            self.scratch.bkt_assigns.as_ptr(),
                            self.scratch.d_n_act.as_ptr(),
                            self.scratch.top_wts.as_ptr(),
                            self.scratch.work0.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            n_embd_i,
                            n_ff,
                            top_k,
                            gm.down.qt,
                            res_buckets,
                            simt_max_m,
                        )?;
                        k.moe_wmma_down_bucketed_atomic(
                            stream,
                            gm.down.as_u8_ptr(),
                            gm.down_exp_stride,
                            self.scratch.act_slots.as_ptr(),
                            self.scratch.bkt_offs.as_ptr(),
                            self.scratch.bkt_assigns.as_ptr(),
                            self.scratch.d_n_act.as_ptr(),
                            self.scratch.top_wts.as_ptr(),
                            self.scratch.work0.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            n_embd_i,
                            n_ff,
                            top_k,
                            gm.down.qt,
                            res_buckets,
                            wmma_min_m,
                            res_max_m_u,
                        )?;
                    }
                } else {
                    self.stats.moe_lookups += topk_c as u64;
                    for &ex_i in top_idx_c {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            sub_miss_freq[ci][ex] = sub_miss_freq[ci][ex].saturating_add(1);
                            if layer_miss_freq[ex] == 0 {
                                layer_missed.push(ex);
                            }
                            layer_miss_freq[ex] = layer_miss_freq[ex].saturating_add(1);
                        }
                    }
                }

                if hot_n_active > 0
                    && let Some(ref hb) = self.layers[il].gpu_moe_hot
                    && hb.n_slots > 0
                {
                    let hot_max_bkt = hb.n_slots.min(topk_c).max(1) as u32;
                    let hot_buckets = (hot_n_active as u32).min(hot_max_bkt).max(1);
                    let hot_max_m_u = (hot_max_m as u32).max(1);
                    let (simt_max_m, wmma_min_m): (i32, i32) =
                        if nt_c > 128 { (4, 5) } else { (8, 9) };
                    k.moe_build_buckets(
                        stream,
                        self.scratch.top_idx.as_ptr(),
                        hb.exp_to_slot.as_ptr(),
                        self.scratch.act_slots.as_mut_ptr(),
                        self.scratch.bkt_offs.as_mut_ptr(),
                        self.scratch.bkt_assigns.as_mut_ptr(),
                        self.scratch.d_n_act.as_mut_ptr(),
                        self.scratch.d_miss.as_mut_ptr(),
                        topk_c as i32,
                        n_exp,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        hb.gate.as_u8_ptr(),
                        hb.gate_exp_stride,
                        hb.up.as_u8_ptr(),
                        hb.up_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        hb.gate.qt,
                        hb.up.qt,
                        hot_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        hb.gate.as_u8_ptr(),
                        hb.gate_exp_stride,
                        hb.up.as_u8_ptr(),
                        hb.up_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        hb.gate.qt,
                        hb.up.qt,
                        hot_buckets,
                        wmma_min_m,
                        hot_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        hb.down.as_u8_ptr(),
                        hb.down_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.top_wts.as_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        hb.down.qt,
                        hot_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        hb.down.as_u8_ptr(),
                        hb.down_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.top_wts.as_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        hb.down.qt,
                        hot_buckets,
                        wmma_min_m,
                        hot_max_m_u,
                    )?;
                }

                if lent_n_active > 0
                    && let Some(ref lb) = self.layers[il].gpu_moe_lent
                    && lb.active
                    && lb.n_slots > 0
                {
                    let lent_max_bkt = lb.n_slots.min(topk_c).max(1) as u32;
                    let lent_buckets = (lent_n_active as u32).min(lent_max_bkt).max(1);
                    let lent_max_m_u = (lent_max_m as u32).max(1);
                    let (simt_max_m, wmma_min_m): (i32, i32) =
                        if nt_c > 128 { (4, 5) } else { (8, 9) };
                    k.moe_build_buckets(
                        stream,
                        self.scratch.top_idx.as_ptr(),
                        lb.exp_to_slot.as_ptr(),
                        self.scratch.act_slots.as_mut_ptr(),
                        self.scratch.bkt_offs.as_mut_ptr(),
                        self.scratch.bkt_assigns.as_mut_ptr(),
                        self.scratch.d_n_act.as_mut_ptr(),
                        self.scratch.d_miss.as_mut_ptr(),
                        topk_c as i32,
                        n_exp,
                    )?;
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        lb.gate_ptr as *const u8,
                        lb.gate_exp_stride,
                        lb.up_ptr as *const u8,
                        lb.up_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        lb.qt_gate,
                        lb.qt_up,
                        lent_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        lb.gate_ptr as *const u8,
                        lb.gate_exp_stride,
                        lb.up_ptr as *const u8,
                        lb.up_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        lb.qt_gate,
                        lb.qt_up,
                        lent_buckets,
                        wmma_min_m,
                        lent_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        lb.down_ptr as *const u8,
                        lb.down_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.top_wts.as_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        lb.qt_down,
                        lent_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        lb.down_ptr as *const u8,
                        lb.down_exp_stride,
                        self.scratch.act_slots.as_ptr(),
                        self.scratch.bkt_offs.as_ptr(),
                        self.scratch.bkt_assigns.as_ptr(),
                        self.scratch.d_n_act.as_ptr(),
                        self.scratch.top_wts.as_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        n_embd_i,
                        n_ff,
                        top_k,
                        lb.qt_down,
                        lent_buckets,
                        wmma_min_m,
                        lent_max_m_u,
                    )?;
                }

                if let Some(lp) = self
                    .lora
                    .active()
                    .and_then(|a| a.layers.get(il))
                    .and_then(|s| s.ffn_res.as_ref())
                {
                    lp.apply(
                        k,
                        stream,
                        self.scratch.cur_norm.as_ptr(),
                        self.scratch.sub_out.as_mut_ptr(),
                        nt_ci,
                    )?;
                }
                k.cvt_f32_to_bf16(
                    stream,
                    self.scratch.sub_out.as_ptr(),
                    unsafe { ws.sub_out.as_mut_ptr().add(c_off * N_EMBD) },
                    nt_c * N_EMBD,
                )?;
            }

            if il == 20
                && let Some((ref mut tap, base_tok_off)) = calib_tap
            {
                let slot = &self.state_pool.slots[recr_slot];
                slot.comp_kv_fp8[3].copy_slice_to_host(
                    0,
                    &mut tap.comp_kv_20_fp8
                        [base_tok_off * COMP_DIM..(base_tok_off + total_nt) * COMP_DIM],
                    stream,
                )?;
                slot.comp_kv_scale[3].copy_slice_to_host(
                    0,
                    &mut tap.comp_kv_20_scale[base_tok_off..base_tok_off + total_nt],
                    stream,
                )?;
                slot.idx_k_fp8[3].copy_slice_to_host(
                    0,
                    &mut tap.idx_k_20_fp8
                        [base_tok_off * IDX_DIM..(base_tok_off + total_nt) * IDX_DIM],
                    stream,
                )?;
                slot.idx_k_scale[3].copy_slice_to_host(
                    0,
                    &mut tap.idx_k_20_scale[base_tok_off..base_tok_off + total_nt],
                    stream,
                )?;
                stream.synchronize()?;
            }

            // Seed session domain `exp_crf` from Mega-Slab prefill frequencies without altering mid-prefill slots.
            if !layer_missed.is_empty()
                && let Some(gm) = self.layers[il].gpu_moe.as_mut()
            {
                gm.advance_crf_clock();
                for &ex in &layer_missed {
                    let boost = (layer_miss_freq[ex] / 4).clamp(1, 8) as u8;
                    gm.touch_crf(ex, boost);
                }
            }

            // Phase B: Single Cold-NVMe + Warm-DDR5 Pass across all `C` sub-chunks
            let phase_b_ptrs = Self::slab_phase_b_ptrs(
                &mut self.scratch,
                max_t,
                top_k_u,
                &sub_ranges,
                ws.cur_norm.as_ptr(),
            );
            for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                if !active_ci[ci] {
                    continue;
                }
                let (d_cur, cur_is_vram, d_out, d_idx, d_wts) = phase_b_ptrs[ci];
                k.cvt_bf16_to_f32(
                    stream,
                    unsafe { ws.sub_out.as_ptr().add(c_off * N_EMBD) },
                    d_out,
                    nt_c * N_EMBD,
                )?;
                unsafe {
                    if !layer_missed.is_empty() {
                        if cur_is_vram {
                            hip_copy_htod_async(
                                d_cur,
                                ws.cur_norm.as_ptr().add(c_off * N_EMBD),
                                nt_c * N_EMBD,
                                stream,
                            )?;
                        }
                        hip_copy_htod_async(
                            d_idx,
                            ws.top_idx.as_ptr().add(c_off * top_k_u),
                            nt_c * top_k_u,
                            stream,
                        )?;
                        hip_copy_htod_async(
                            d_wts,
                            ws.top_wts.as_ptr().add(c_off * top_k_u),
                            nt_c * top_k_u,
                            stream,
                        )?;
                    }
                }
            }

            let cptrs = Dsv41ColdMoePtrs::from_scratch(&mut self.scratch);
            let sub_chunks: Vec<Dsv41ColdSubChunk<'_>> = sub_ranges
                .iter()
                .enumerate()
                .map(|(ci, &(_, nt_c))| {
                    let (d_cur, _, d_out, d_idx, d_wts) = phase_b_ptrs[ci];
                    Dsv41ColdSubChunk {
                        nt: if active_ci[ci] { nt_c } else { 0 },
                        top_idx: d_idx,
                        cur_norm: d_cur,
                        top_wts: d_wts,
                        sub_out: d_out,
                        miss_freq: Some(&sub_miss_freq[ci]),
                    }
                })
                .collect();

            if !layer_missed.is_empty() {
                let cpu_moe = self.layers[il].cpu_moe;
                if let Some(ref gm) = self.layers[il].gpu_moe {
                    let allow_lookahead = il + 1 < self.hp.n_layer;
                    let prep = prepare_cold_moe_layer(
                        k,
                        stream,
                        il,
                        &mut self.cold_moe,
                        &cpu_moe,
                        &cptrs,
                        &self.cpu_pool,
                        &self.hp,
                        &layer_missed,
                        &layer_miss_freq,
                        &gm.combined_e2s_host,
                        &sub_chunks,
                        clamp_exp,
                        allow_lookahead,
                    )?;
                    if prep.has_cpu_exps {
                        let cur_len_tot = total_nt * N_EMBD;
                        let topk_len_tot = total_nt * top_k_u;
                        if ws.sparse_toks.len() < total_nt {
                            ws.sparse_toks.resize(total_nt, 0);
                        }
                        if ws.sparse_out.len() < cur_len_tot {
                            ws.sparse_out.resize(cur_len_tot, 0.0);
                        }
                        let (n_act_rows, host_res) = moe_ffn_cpu_sparse_compact_with_host_clamped(
                            &ws.cur_norm.as_slice()[..cur_len_tot],
                            &ws.top_idx.as_slice()[..topk_len_tot],
                            &ws.top_wts.as_slice()[..topk_len_tot],
                            &prep.is_cpu_exp,
                            total_nt,
                            top_k_u,
                            cpu_moe.qt_gate,
                            cpu_moe.gate_slice(),
                            cpu_moe.qt_up,
                            cpu_moe.up_slice(),
                            cpu_moe.qt_down,
                            cpu_moe.down_slice(),
                            N_EMBD,
                            self.hp.n_ff_exp,
                            &self.cpu_pool,
                            &mut ws.sparse_toks,
                            &mut ws.sparse_out,
                            clamp_exp,
                            || {
                                finish_cold_moe_layer(
                                    k,
                                    stream,
                                    il,
                                    &mut self.cold_moe,
                                    &cpu_moe,
                                    &cptrs,
                                    &self.hp,
                                    &sub_chunks,
                                    clamp_exp,
                                    allow_lookahead,
                                    None,
                                    &prep,
                                )
                            },
                        );
                        host_res?;
                        if n_act_rows > 0 {
                            let mut r_cur = 0usize;
                            let mut sp_ev_used = [false; 2];
                            for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                                let c_end = c_off + nt_c;
                                let r0 = r_cur;
                                while r_cur < n_act_rows
                                    && (ws.sparse_toks[r_cur] as usize) < c_end
                                {
                                    r_cur += 1;
                                }
                                let n_sub = r_cur - r0;
                                if n_sub > 0 {
                                    let ev_slot = ci & 1;
                                    if sp_ev_used[ev_slot] {
                                        ws.sparse_h2d_ev[ev_slot].synchronize()?;
                                    }
                                    let h_toks = &mut self.scratch.h_sparse_toks[ev_slot]
                                        .as_mut_slice()[..n_sub];
                                    for (j, &g_tok) in ws.sparse_toks[r0..r_cur].iter().enumerate() {
                                        h_toks[j] = g_tok - (c_off as i32);
                                    }
                                    let h_out = &mut self.scratch.h_sparse_out[ev_slot]
                                        .as_mut_slice()[..n_sub * N_EMBD];
                                    h_out.copy_from_slice(
                                        &ws.sparse_out[r0 * N_EMBD..r_cur * N_EMBD],
                                    );
                                    k.scatter_add_rows(
                                        stream,
                                        phase_b_ptrs[ci].2,
                                        self.scratch.h_sparse_out[ev_slot].as_ptr(),
                                        self.scratch.h_sparse_toks[ev_slot].as_ptr(),
                                        n_embd_i,
                                        n_sub as i32,
                                    )?;
                                    ws.sparse_h2d_ev[ev_slot].record(stream)?;
                                    sp_ev_used[ev_slot] = true;
                                }
                            }
                            for used in sp_ev_used.iter().enumerate() {
                                if *used.1 {
                                    ws.sparse_h2d_ev[used.0].synchronize()?;
                                }
                            }
                        }
                    } else {
                        finish_cold_moe_layer(
                            k,
                            stream,
                            il,
                            &mut self.cold_moe,
                            &cpu_moe,
                            &cptrs,
                            &self.hp,
                            &sub_chunks,
                            clamp_exp,
                            allow_lookahead,
                            Some(&self.cpu_pool),
                            &prep,
                        )?;
                    }
                } else {
                    self.cold_moe.drain_lookahead()?;
                    let layout =
                        Dsv41ColdMoeChunkLayout::build(&self.cold_moe, &cpu_moe, &self.hp);
                    let chunks: Vec<&[usize]> =
                        layer_missed.chunks(layout.layer_batch_exps).collect();
                    let mut next_hslot = 0usize;
                    let mut next_gslot = 0usize;
                    let mut pending = Some((
                        0usize,
                        start_cold_moe_nvme(
                            il,
                            &layout,
                            chunks[0],
                            next_hslot,
                            &mut self.cold_moe,
                            &cpu_moe,
                        )?,
                    ));
                    next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
                    while let Some((ci, started)) = pending.take() {
                        pack_warm_items(
                            il,
                            started.hslot,
                            &started.warm_items,
                            &layout,
                            &self.cold_moe,
                            &cpu_moe,
                            Some(&self.cpu_pool),
                        );
                        self.cold_moe.direct_io.wait_batch()?;
                        if ci + 1 < chunks.len() {
                            let nxt = start_cold_moe_nvme(
                                il,
                                &layout,
                                chunks[ci + 1],
                                next_hslot,
                                &mut self.cold_moe,
                                &cpu_moe,
                            )?;
                            pending = Some((ci + 1, nxt));
                            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
                        }
                        upload_hslot_to_gslot(
                            &layout,
                            started.n_exps,
                            started.hslot,
                            next_gslot,
                            &mut self.cold_moe,
                        )?;
                        enqueue_cold_moe_chunk_subchunks(
                            k,
                            stream,
                            &mut self.cold_moe,
                            &layout,
                            &cpu_moe,
                            &cptrs,
                            &sub_chunks,
                            &self.hp,
                            clamp_exp,
                            chunks[ci],
                            next_gslot,
                        )?;
                        next_gslot ^= 1;
                    }
                }
            } else {
                self.cold_moe.drain_lookahead()?;
                if il + 1 < self.hp.n_layer {
                    start_lookahead_for_next_layer(il + 1, 0, &mut self.cold_moe, &self.hp)?;
                }
            }

            // Phase C: Apply final mHC post-combine per sub-chunk
            let is_last_layer = il + 1 == self.hp.n_layer;
            for (ci, &(c_off, nt_c)) in sub_ranges.iter().enumerate() {
                if !active_ci[ci] || (is_last_layer && calib_tap.is_none() && ci + 1 < n_chunks) {
                    continue;
                }
                let nt_ci = nt_c as i32;
                k.cvt_bf16_to_f32(
                    stream,
                    unsafe { ws.x_hc.as_ptr().add(c_off * HC_FLAT_DIM) },
                    self.scratch.x_hc_a.as_mut_ptr(),
                    nt_c * HC_FLAT_DIM,
                )?;
                self.scratch.hc_post.copy_chunk_from_host(
                    0,
                    &ws.ffn_post.as_slice()[c_off * HC_COUNT..(c_off + nt_c) * HC_COUNT],
                    stream,
                )?;
                self.scratch.hc_comb.copy_chunk_from_host(
                    0,
                    &ws.ffn_comb.as_slice()[c_off * 16..(c_off + nt_c) * 16],
                    stream,
                )?;
                k.mhc_post_combine(
                    stream,
                    phase_b_ptrs[ci].2,
                    self.scratch.x_hc_a.as_ptr(),
                    self.scratch.hc_post.as_ptr(),
                    self.scratch.hc_comb.as_ptr(),
                    self.scratch.x_hc_b.as_mut_ptr(),
                    n_embd_i,
                    nt_ci,
                )?;
                if !is_last_layer || calib_tap.is_some() {
                    k.cvt_f32_to_bf16(
                        stream,
                        self.scratch.x_hc_b.as_ptr(),
                        unsafe { ws.x_hc.as_mut_ptr().add(c_off * HC_FLAT_DIM) },
                        nt_c * HC_FLAT_DIM,
                    )?;
                }
            }
        }

        self.cold_moe.drain_lookahead()?;

        if let Some((tap, base_tok_off)) = calib_tap {
            let tk = tap.top_k_logits;
            let vocab = self.vocab_size;
            let max_tile = self.scratch.max_out_logits.max(1);
            for &(c_off, nt_c) in &sub_ranges {
                self.kernels.cvt_bf16_to_f32(
                    &self.stream,
                    unsafe { ws.x_hc.as_ptr().add(c_off * HC_FLAT_DIM) },
                    self.scratch.x_hc_b.as_mut_ptr(),
                    nt_c * HC_FLAT_DIM,
                )?;
                self.scratch.hc_pre_ffn.copy_chunk_from_host(
                    0,
                    &ws.pre_ffn.as_slice()[c_off * HC_COUNT..(c_off + nt_c) * HC_COUNT],
                    &self.stream,
                )?;
                self.kernels.dsv41_hc_apply_pre(
                    &self.stream,
                    self.scratch.x_hc_b.as_ptr(),
                    self.scratch.hc_pre_ffn.as_ptr(),
                    self.output_norm.as_f32_ptr(),
                    self.scratch.work0.as_mut_ptr(),
                    n_embd_i,
                    self.hp.rms_norm_eps,
                    nt_c as i32,
                )?;
                let mut r0 = 0usize;
                while r0 < nt_c {
                    let n_tile = (nt_c - r0).min(max_tile);
                    let ptr = unsafe { self.scratch.work0.as_ptr().add(r0 * N_EMBD) };
                    self.eval_output_head(ptr, n_tile, HeadOutMode::FullLogits, &[])?;
                    let logits = &self.scratch.h_logits.as_slice()[..n_tile * vocab];
                    for tr in 0..n_tile {
                        let row = &logits[tr * vocab..(tr + 1) * vocab];
                        let max_v = row
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .fold(f32::NEG_INFINITY, f32::max) as f64;
                        let mut sum_exp = 0.0f64;
                        for &v in row {
                            if v.is_finite() {
                                sum_exp += ((v as f64) - max_v).exp();
                            }
                        }
                        let log_z = max_v + sum_exp.max(1e-30).ln();
                        let mut cands: Vec<(f32, i32)> = row
                            .iter()
                            .enumerate()
                            .map(|(vid, &v)| {
                                let lp = if v.is_finite() {
                                    ((v as f64) - log_z) as f32
                                } else {
                                    -80.0f32
                                };
                                (lp, vid as i32)
                            })
                            .collect();
                        let k_keep = tk.min(cands.len());
                        if k_keep > 0 {
                            cands.select_nth_unstable_by(k_keep - 1, |a, b| {
                                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                            });
                            cands.truncate(k_keep);
                            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        }
                        let g_row = base_tok_off + c_off + r0 + tr;
                        let out_ids = &mut tap.topk_ids[g_row * tk..(g_row + 1) * tk];
                        let out_lps = &mut tap.topk_logprobs[g_row * tk..(g_row + 1) * tk];
                        for (j, &(lp, vid)) in cands.iter().enumerate() {
                            out_ids[j] = vid;
                            out_lps[j] = lp;
                        }
                    }
                    r0 += n_tile;
                }
            }
            return Ok(last_sub_nt);
        }

        let last_off = sub_ranges.last().map(|&(o, _)| o).unwrap_or(0);
        self.scratch.hc_pre_ffn.copy_chunk_from_host(
            0,
            &ws.pre_ffn.as_slice()[last_off * HC_COUNT..(last_off + last_sub_nt) * HC_COUNT],
            stream,
        )?;
        k.dsv41_hc_apply_pre(
            stream,
            self.scratch.x_hc_b.as_ptr(),
            self.scratch.hc_pre_ffn.as_ptr(),
            self.output_norm.as_f32_ptr(),
            self.scratch.work0.as_mut_ptr(),
            n_embd_i,
            self.hp.rms_norm_eps,
            last_sub_nt as i32,
        )?;

        if let Some(ref mut dspark) = self.dspark {
            let tail_len = total_nt - tail_tap_start;
            let mut t_off = 0usize;
            while t_off < tail_len {
                let slice_nt = (tail_len - t_off).min(max_t);
                for ti in 0..DSPARK_TARGET_TAPS {
                    self.scratch.dspark_tap[ti].copy_chunk_from_host(
                        0,
                        &ws.dspark_tap[ti].as_slice()
                            [t_off * N_EMBD..(t_off + slice_nt) * N_EMBD],
                        stream,
                    )?;
                }
                dspark.inject_target_features(
                    k,
                    stream,
                    0,
                    slice_nt,
                    base_start_pos + tail_tap_start + t_off,
                    recr_slot,
                    &self.scratch.dspark_tap,
                    &mut self.state_pool,
                )?;
                t_off += slice_nt;
            }
        }

        if ws.sparse_toks.capacity() > 4096 {
            ws.sparse_toks.truncate(2048);
            ws.sparse_toks.shrink_to(2048);
        }
        if ws.sparse_out.capacity() > 4096 * N_EMBD {
            ws.sparse_out.truncate(2048 * N_EMBD);
            ws.sparse_out.shrink_to(2048 * N_EMBD);
        }

        Ok(last_sub_nt)
    }

    fn forward_trunk_single(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        n_out: usize,
        head_mode: Option<HeadOutMode>,
    ) -> Result<Vec<u32>, ModelError> {
        let nt = tokens.len();
        let (recr_slot, start_pos) = {
            let s = self
                .state_pool
                .get_session(session_id)
                .ok_or_else(|| ModelError::Format(format!("Session not found: {session_id}")))?;
            (s.recr_slot, s.tokens.len())
        };
        let pos: Vec<i32> = (0..nt).map(|i| (start_pos + i) as i32).collect();
        let sl = [BatchSlice {
            session_id: session_id.to_owned(),
            row_off: 0,
            nt,
            start_pos,
            recr_slot,
        }];
        self.forward_trunk_slices(&sl, tokens, &pos, false, false)?;

        if let Some(ref mut dspark) = self.dspark {
            dspark.inject_target_features(
                &self.kernels,
                &self.stream,
                0,
                nt,
                start_pos,
                recr_slot,
                &self.scratch.dspark_tap,
                &mut self.state_pool,
            )?;
        }

        let st = self.state_pool.sessions.get_mut(session_id).unwrap();
        st.tokens.extend_from_slice(tokens);
        st.dspark_inj_len = st.tokens.len();

        let n_out = n_out.clamp(1, nt).min(self.scratch.max_out_logits);
        let out = if let Some(hm) = head_mode {
            let tail_ptr = unsafe { self.scratch.work0.as_ptr().add((nt - n_out) * N_EMBD) };
            let ids = self.eval_output_head(tail_ptr, n_out, hm, &[])?;
            if self.trace_ring.armed && airig_trace::layer_trace_enabled() {
                self.trace_ring.ev_head_end.record(&self.stream)?;
                self.trace_ring.has_head = true;
                self.stream.synchronize()?;
                self.trace_ring.harvest();
            }
            ids
        } else {
            if self.trace_ring.armed && airig_trace::layer_trace_enabled() {
                self.stream.synchronize()?;
                self.trace_ring.harvest();
            }
            Vec::new()
        };
        Ok(out)
    }

    pub fn prefill_session(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
    ) -> Result<(u32, f64), ModelError> {
        self.prefill_session_cancellable(
            session_id,
            prompt_tokens,
            reset_session,
            params,
            grammar,
            None,
        )
    }

    pub fn prefill_session_cancellable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(u32, f64), ModelError> {
        self.prefill_session_multimodal_cancellable(
            session_id,
            prompt_tokens,
            &[],
            reset_session,
            params,
            grammar,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_session_multimodal_cancellable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        media_spans: &[PromptMediaSpan],
        reset_session: bool,
        params: &SamplingParams,
        mut grammar: Option<&mut CompiledGrammar>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(u32, f64), ModelError> {
        self.last_radix_disk_hit_tokens = 0;
        if prompt_tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        for sp in media_spans {
            if sp.encoded.n_embd != N_EMBD {
                return Err(ModelError::Format(format!(
                    "media span n_embd={} does not match DeepSeek-V4.1 n_embd={N_EMBD}",
                    sp.encoded.n_embd
                )));
            }
            if sp
                .prompt_token_offset
                .checked_add(sp.encoded.n_tokens)
                .is_none_or(|end| end > prompt_tokens.len())
            {
                return Err(ModelError::Format(format!(
                    "media span [{}..+{}] exceeds prompt_tokens len={}",
                    sp.prompt_token_offset,
                    sp.encoded.n_tokens,
                    prompt_tokens.len()
                )));
            }
        }
        self.hip.bind_thread()?;
        let t0 = Instant::now();

        let existing_len = if !reset_session {
            self.state_pool
                .get_session(session_id)
                .map_or(0, |s| s.tokens.len())
        } else {
            0
        };
        let final_len = existing_len + prompt_tokens.len();
        if final_len > self.state_pool.max_ctx {
            return Err(ModelError::Format(format!(
                "Context length {} exceeds DeepSeek-V4.1 max_ctx {}",
                final_len, self.state_pool.max_ctx
            )));
        }

        let prompt_media_metas: Vec<MediaSpanMeta> = if media_spans.is_empty() {
            Vec::new()
        } else {
            media_spans
                .iter()
                .map(|sp| sp.to_session_meta(existing_len))
                .collect()
        };

        let radix_active = self.radix_cache.is_enabled() && self.calib_stats.is_none();
        let model_fp = dsv41_mix64(self.base_model_radix_fp ^ self.lora.active_hash64());
        let seed_hash = dsv41_mix64(model_fp ^ 0x5241_4449_5831);
        let mut p_hit = 0usize;
        let mut hit_blocks = 0usize;
        let mut hit_has_dspark = false;

        if reset_session || self.state_pool.get_session(session_id).is_none() {
            let mut restored = false;
            if radix_active && prompt_tokens.len() > RADIX_BLOCK_TOKENS {
                let n_dspark_layer = self
                    .state_pool
                    .slots
                    .first()
                    .map_or(0, |s| s.dspark_kv_inj.len());
                if let Some(pools) = self.radix_cache.load_best_prefix(
                    model_fp,
                    seed_hash,
                    prompt_tokens,
                    &prompt_media_metas,
                    self.hp.n_layer,
                    n_dspark_layer,
                    self.dspark.is_some(),
                    &self.cpu_pool,
                ) {
                    self.ensure_kv_lending_for_len(pools.n_blocks * RADIX_BLOCK_TOKENS)?;
                    p_hit = {
                        let _rk_sp = airig_trace::SpanGuard::enter(
                            airig_trace::TraceLane::GatewaySched,
                            "radix_kv_restore",
                            None,
                        );
                        self.state_pool.restore_from_radix_pools(
                            session_id,
                            prompt_tokens,
                            &pools,
                            &self.stream,
                        )?
                    };
                    hit_blocks = pools.n_blocks;
                    hit_has_dspark = pools.has_dspark;
                    self.last_radix_disk_hit_tokens = p_hit;
                    restored = true;
                }
            }
            if !restored {
                self.state_pool.create_session(session_id, &self.stream)?;
            }
        }
        if !prompt_media_metas.is_empty() {
            self.state_pool
                .append_media_spans(session_id, &prompt_media_metas);
        }

        let active_tokens = &prompt_tokens[p_hit..];
        let full_media_spans: Vec<MediaSpanMeta> = self
            .state_pool
            .get_session(session_id)
            .filter(|s| !s.media_spans.is_empty())
            .map(|s| s.media_spans.clone())
            .unwrap_or_default();
        let mut full_tokens = Vec::new();
        let mut chain: Vec<(u64, u64)> = Vec::new();
        let mut block_hashes: Vec<u64> = Vec::new();
        let n_full_blocks = if radix_active {
            let nb = (final_len / RADIX_BLOCK_TOKENS).min(RADIX_MAX_KV_BLOCKS);
            if nb > 0 {
                full_tokens = if p_hit > 0 || existing_len == 0 {
                    prompt_tokens.to_vec()
                } else {
                    let mut ft = Vec::with_capacity(final_len);
                    if let Some(st) = self.state_pool.get_session(session_id) {
                        ft.extend_from_slice(&st.tokens);
                    }
                    ft.extend_from_slice(prompt_tokens);
                    ft
                };
                chain.reserve(nb);
                block_hashes.reserve(nb);
                let mut prev_h = seed_hash;
                for bi in 0..nb {
                    let b_start = bi * RADIX_BLOCK_TOKENS;
                    let b_end = b_start + RADIX_BLOCK_TOKENS;
                    let btoks = &full_tokens[b_start..b_end];
                    let this_h = mix_media_spans_into_hash(
                        radix_chain_hash_128(prev_h, bi, btoks),
                        b_start,
                        b_end,
                        &full_media_spans,
                    );
                    chain.push((prev_h, this_h));
                    block_hashes.push(this_h);
                    prev_h = this_h;
                }
            }
            nb
        } else {
            0
        };
        let mut swa_capture = Dsv41SlabSwaCapture {
            hashes: Vec::new(),
            raw_kvs: Vec::new(),
            end_positions: Vec::new(),
        };

        self.active_prefill_spans.clear();
        for sp in media_spans {
            self.active_prefill_spans.push((
                existing_len + sp.prompt_token_offset,
                Arc::clone(&sp.encoded),
            ));
        }

        let max_c = self.max_chunk_tokens;
        let head_mode = HeadOutMode::for_single(
            self.vocab_size,
            params.temperature,
            params.top_k,
            grammar.is_some(),
        );
        let needs_logits_sample = grammar.is_some() || params.temperature > 0.0;
        let mut last_greedy = 0u32;

        let disable_slab =
            std::env::var("AIRIG_DISABLE_SLAB_PREFILL").ok().as_deref() == Some("1");
        let max_slabs = self.max_slab_chunks();
        let can_slab = active_tokens.len() > max_c
            && self.calib_stats.is_none()
            && !disable_slab
            && max_slabs >= 2;

        let prefill_res: Result<(), ModelError> = (|| {
            if can_slab {
                let slab_cap = max_slabs * max_c;
                let n_slabs = active_tokens.len().div_ceil(slab_cap);
                for (si, slab) in active_tokens.chunks(slab_cap).enumerate() {
                    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                        return Err(ModelError::Cancelled);
                    }
                    let is_last = si + 1 == n_slabs;
                    if slab.len() <= max_c {
                        if is_last && params.has_penalties() {
                            self.forward_trunk_single(session_id, slab, 1, None)?;
                            let pen_specs = self.prepare_single_row_penalties(0, params)?;
                            let tail_ptr = unsafe {
                                self.scratch.work0.as_ptr().add((slab.len() - 1) * N_EMBD)
                            };
                            let ids = self.eval_output_head(tail_ptr, 1, head_mode, &pen_specs)?;
                            last_greedy = ids[0];
                        } else {
                            let hm = is_last.then_some(head_mode);
                            let ids = self.forward_trunk_single(session_id, slab, 1, hm)?;
                            if is_last {
                                last_greedy = ids[0];
                            }
                        }
                    } else {
                        let last_sub_nt = ((slab.len() - 1) % max_c) + 1;
                        let swa_arg = if radix_active && n_full_blocks > 0 {
                            Some((
                                &mut swa_capture,
                                block_hashes.as_slice(),
                                n_full_blocks * RADIX_BLOCK_TOKENS,
                            ))
                        } else {
                            None
                        };
                        if is_last && params.has_penalties() {
                            self.forward_trunk_slab_prefill(
                                session_id, slab, 1, None, cancel, swa_arg,
                            )?;
                            let pen_specs = self.prepare_single_row_penalties(0, params)?;
                            let tail_ptr = unsafe {
                                self.scratch.work0.as_ptr().add((last_sub_nt - 1) * N_EMBD)
                            };
                            let ids = self.eval_output_head(tail_ptr, 1, head_mode, &pen_specs)?;
                            last_greedy = ids[0];
                        } else {
                            let hm = is_last.then_some(head_mode);
                            let ids = self.forward_trunk_slab_prefill(
                                session_id, slab, 1, hm, cancel, swa_arg,
                            )?;
                            if is_last {
                                last_greedy = ids[0];
                            }
                        }
                    }
                }
            } else {
                let n_chunks = active_tokens.len().div_ceil(max_c);
                for (ci, chunk) in active_tokens.chunks(max_c).enumerate() {
                    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                        return Err(ModelError::Cancelled);
                    }
                    let is_last = ci + 1 == n_chunks;
                    if is_last && params.has_penalties() {
                        self.forward_trunk_single(session_id, chunk, 1, None)?;
                        let pen_specs = self.prepare_single_row_penalties(0, params)?;
                        let tail_ptr =
                            unsafe { self.scratch.work0.as_ptr().add((chunk.len() - 1) * N_EMBD) };
                        let ids = self.eval_output_head(tail_ptr, 1, head_mode, &pen_specs)?;
                        last_greedy = ids[0];
                    } else {
                        let hm = is_last.then_some(head_mode);
                        let ids = self.forward_trunk_single(session_id, chunk, 1, hm)?;
                        if is_last {
                            last_greedy = ids[0];
                        }
                    }
                }
            }
            Ok(())
        })();
        self.active_prefill_spans.clear();
        prefill_res?;

        let next_tok = if needs_logits_sample {
            match head_mode {
                HeadOutMode::TopK(k_top) => {
                    let k_item = if params.top_k == 0 {
                        k_top
                    } else {
                        params.top_k.min(k_top)
                    };
                    sample_or_verify_topk(
                        &self.scratch.h_topk_ids.as_slice()[..k_item],
                        &self.scratch.h_topk_vals.as_slice()[..k_item],
                        None,
                        params,
                        &self.vocab_bytes,
                    )
                }
                _ => sample_from_logits(
                    &mut self.scratch.h_logits.as_mut_slice()[..self.vocab_size],
                    params,
                    grammar.as_deref_mut(),
                    &self.vocab_bytes,
                ),
            }
        } else {
            last_greedy
        };

        if radix_active && n_full_blocks > 0 {
            self.stream.synchronize()?;
            let recr_slot = self.state_pool.get_session(session_id).unwrap().recr_slot;
            let slot = &self.state_pool.slots[recr_slot];
            let n_dspark_layer = slot.dspark_kv_inj.len();
            let start_save_block = if existing_len == 0 {
                hit_blocks
            } else {
                existing_len / RADIX_BLOCK_TOKENS
            };
            self.radix_cache.save_rkv_blocks(
                model_fp,
                &chain[..n_full_blocks],
                &full_tokens,
                start_save_block,
                slot,
                &self.stream,
                &self.cpu_pool,
            )?;
            for ((&hash, &end_pos), raw_kv) in swa_capture
                .hashes
                .iter()
                .zip(swa_capture.end_positions.iter())
                .zip(swa_capture.raw_kvs.iter())
            {
                if !self.radix_cache.has_swa(hash) {
                    self.radix_cache.save_swa_anchor(
                        model_fp,
                        hash,
                        end_pos,
                        self.hp.n_layer,
                        n_dspark_layer,
                        raw_kv,
                        None,
                    );
                }
            }

            let row_elems = RADIX_BLOCK_TOKENS * COMP_DIM;
            let n_layer = self.hp.n_layer;
            let save_terminal_half =
                |b_cnt_1: usize, want_dsp: bool| -> Result<(), ModelError> {
                    let end_pos = b_cnt_1 * RADIX_BLOCK_TOKENS;
                    let hash = chain[b_cnt_1 - 1].1;
                    let existing_dsp = self.radix_cache.probe_swa_header(
                        hash,
                        model_fp,
                        end_pos,
                        n_layer,
                        n_dspark_layer,
                    );
                    if existing_dsp.is_some_and(|had| had || !want_dsp) {
                        return Ok(());
                    }
                    let ring_half_row = (end_pos - RADIX_BLOCK_TOKENS) & (SWA_RING_CAP - 1);
                    let mut raw_buf = vec![0u16; n_layer * row_elems];
                    for (il, b) in slot.raw_kv.iter().enumerate() {
                        b.copy_slice_to_host(
                            ring_half_row * COMP_DIM,
                            &mut raw_buf[il * row_elems..(il + 1) * row_elems],
                            &self.stream,
                        )?;
                    }
                    let dsp_buf = if want_dsp && n_dspark_layer > 0 {
                        let mut db = vec![0u16; n_dspark_layer * row_elems];
                        for (dl, b) in slot.dspark_kv_inj.iter().enumerate() {
                            b.copy_slice_to_host(
                                ring_half_row * COMP_DIM,
                                &mut db[dl * row_elems..(dl + 1) * row_elems],
                                &self.stream,
                            )?;
                        }
                        Some(db)
                    } else {
                        None
                    };
                    self.stream.synchronize()?;
                    self.radix_cache.save_swa_anchor(
                        model_fp,
                        hash,
                        end_pos,
                        n_layer,
                        n_dspark_layer,
                        &raw_buf,
                        dsp_buf.as_deref(),
                    );
                    Ok(())
                };

            let b_anchor = n_full_blocks;
            let anchor_end = b_anchor * RADIX_BLOCK_TOKENS;
            let want_dsp_anchor = self.dspark.is_some()
                && ((final_len - p_hit) >= RADIX_BLOCK_TOKENS
                    || (hit_has_dspark && p_hit >= anchor_end));
            save_terminal_half(b_anchor, want_dsp_anchor)?;

            if final_len.is_multiple_of(RADIX_BLOCK_TOKENS) && b_anchor >= 2 {
                let prev_end = (b_anchor - 1) * RADIX_BLOCK_TOKENS;
                let want_dsp_prev = self.dspark.is_some()
                    && ((final_len - p_hit) >= SWA_RING_CAP
                        || (hit_has_dspark && p_hit >= prev_end));
                save_terminal_half(b_anchor - 1, want_dsp_prev)?;
            }
            self.radix_cache.trim_to_cap();
        }

        Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn prefill_sessions_batch(
        &mut self,
        reqs: &mut [BatchPrefillReq<'_>],
    ) -> Result<(Vec<u32>, f64), ModelError> {
        self.last_radix_disk_hit_tokens = 0;
        let b_cnt = reqs.len();
        if b_cnt == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let max_c = self.max_chunk_tokens;
        let total_len: usize = reqs.iter().map(|r| r.prompt_tokens.len()).sum();
        if b_cnt == 1
            || total_len > max_c
            || b_cnt > self.scratch.max_out_logits
            || reqs.iter().any(|r| r.prompt_tokens.is_empty())
        {
            let t0 = Instant::now();
            let mut toks = Vec::with_capacity(b_cnt);
            for r in reqs.iter_mut() {
                let (tok, _) = self.prefill_session(
                    r.session_id,
                    r.prompt_tokens,
                    r.reset_session,
                    &r.params,
                    r.grammar.as_deref_mut(),
                )?;
                toks.push(tok);
            }
            return Ok((toks, t0.elapsed().as_secs_f64() * 1000.0));
        }

        self.hip.bind_thread()?;
        let t0 = Instant::now();
        let mut all_tokens = Vec::with_capacity(total_len);
        let mut all_pos = Vec::with_capacity(total_len);
        let mut slices = Vec::with_capacity(b_cnt);

        for r in reqs.iter() {
            if r.reset_session || self.state_pool.get_session(r.session_id).is_none() {
                self.state_pool.create_session(r.session_id, &self.stream)?;
            }
            let sess = self.state_pool.get_session(r.session_id).unwrap();
            let row_off = all_tokens.len();
            let start_pos = sess.tokens.len();
            for (i, &tok) in r.prompt_tokens.iter().enumerate() {
                all_tokens.push(tok);
                all_pos.push((start_pos + i) as i32);
            }
            slices.push(BatchSlice {
                session_id: r.session_id.to_owned(),
                row_off,
                nt: r.prompt_tokens.len(),
                start_pos,
                recr_slot: sess.recr_slot,
            });
        }

        self.forward_trunk_slices(&slices, &all_tokens, &all_pos, false, false)?;

        for (bi, sl) in slices.iter().enumerate() {
            if let Some(ref mut dspark) = self.dspark {
                dspark.inject_target_features(
                    &self.kernels,
                    &self.stream,
                    sl.row_off,
                    sl.nt,
                    sl.start_pos,
                    sl.recr_slot,
                    &self.scratch.dspark_tap,
                    &mut self.state_pool,
                )?;
            }
            let st = self.state_pool.sessions.get_mut(&sl.session_id).unwrap();
            st.tokens.extend_from_slice(reqs[bi].prompt_tokens);
            st.dspark_inj_len = st.tokens.len();

            let tail_row = sl.row_off + sl.nt - 1;
            unsafe {
                hip_copy_d2d_f32(
                    self.scratch.cur_norm.as_mut_ptr().add(bi * N_EMBD),
                    self.scratch.work0.as_ptr().add(tail_row * N_EMBD),
                    N_EMBD,
                    &self.stream,
                )?;
            }
        }

        let mut head_mode = HeadOutMode::Greedy;
        let mut any_pen = false;
        for r in reqs.iter() {
            any_pen |= r.params.has_penalties();
            head_mode = head_mode.merge(HeadOutMode::for_single(
                self.vocab_size,
                r.params.temperature,
                r.params.top_k,
                r.grammar.is_some(),
            ));
        }
        let pen_specs = if any_pen {
            self.prepare_batch_prefill_penalties(reqs)?
        } else {
            Vec::new()
        };
        let greedy = self.eval_output_head(
            self.scratch.cur_norm.as_ptr(),
            b_cnt,
            head_mode,
            &pen_specs,
        )?;
        let mut next_toks = Vec::with_capacity(b_cnt);
        for (bi, r) in reqs.iter_mut().enumerate() {
            let tok = if r.grammar.is_some() || r.params.temperature > 0.0 {
                match head_mode {
                    HeadOutMode::TopK(k_stride) => {
                        let k_item = if r.params.top_k == 0 {
                            k_stride
                        } else {
                            r.params.top_k.min(k_stride)
                        };
                        let base = bi * k_stride;
                        sample_or_verify_topk(
                            &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                            &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                            None,
                            r.params,
                            &self.vocab_bytes,
                        )
                    }
                    _ => {
                        let start = bi * self.vocab_size;
                        sample_from_logits(
                            &mut self.scratch.h_logits.as_mut_slice()[start..start + self.vocab_size],
                            r.params,
                            r.grammar.as_deref_mut(),
                            &self.vocab_bytes,
                        )
                    }
                }
            } else {
                greedy[bi]
            };
            next_toks.push(tok);
        }
        Ok((next_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn step_swarm_batch(
        &mut self,
        items: &mut [SwarmStepItem<'_>],
    ) -> Result<Vec<SwarmStepOutput>, ModelError> {
        let b_cnt = items.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        self.hip.bind_thread()?;

        let max_total = self.scratch.max_out_logits;
        if b_cnt > max_total {
            let mut all_out = Vec::with_capacity(b_cnt);
            for chunk in items.chunks_mut(max_total) {
                all_out.extend(self.step_swarm_batch(chunk)?);
            }
            return Ok(all_out);
        }

        let gpu_layer_trace = airig_trace::layer_trace_enabled();
        if gpu_layer_trace {
            self.trace_ring.arm(&self.stream)?;
        }

        let step_t0 = Instant::now();
        let lazy_grammar = self.screened_head.is_some()
            && !std::env::var("AIRIG_DISABLE_LAZY_GRAMMAR")
                .ok()
                .is_some_and(|v| {
                    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
                });
        let per_slot_cap = (max_total / b_cnt).max(1);
        let mut drafts_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut draft_dists_per_item: Vec<Option<Vec<TopKDist>>> = Vec::with_capacity(b_cnt);
        let mut draft_probs_per_item: Vec<Vec<f32>> = Vec::with_capacity(b_cnt);
        let mut copy_cands_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut tokens_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut pos0s: Vec<usize> = Vec::with_capacity(b_cnt);
        let mut head_mode = HeadOutMode::Greedy;
        let mut any_drafts = false;

        let offload_trunk = self.stats.moe_gpu_experts < self.stats.moe_total_experts;
        let dspark_resting = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.trust.is_resting());
        let dspark_bsz = self.dspark.as_ref().map_or(5, |d| d.dhp.block_size.max(5));
        let mut item_meta: Vec<(usize, usize, Vec<u32>, bool, usize, bool)> =
            Vec::with_capacity(b_cnt);
        let mut greedy_dspark_indices: Vec<usize> = Vec::with_capacity(b_cnt);

        for (bi, item) in items.iter_mut().enumerate() {
            let force_full_for_grammar = item.grammar.is_some() && !lazy_grammar;
            head_mode = head_mode.merge(HeadOutMode::for_single(
                self.vocab_size,
                item.temperature,
                item.top_k,
                force_full_for_grammar,
            ));
            let (pos0, dspark_inj_len, copy_cand, copy_gram_len, prefer_copy) = {
                let sess = self
                    .state_pool
                    .sessions
                    .get_mut(&item.session_id)
                    .ok_or_else(|| {
                        ModelError::Format(format!("Session not found: {}", item.session_id))
                    })?;
                let pos0 = sess.tokens.len();
                let dspark_inj_len = sess.dspark_inj_len;
                let max_drafts_by_rem = item.max_new_tokens.saturating_sub(1);
                let base_copy_k = item.spec_k.max(4).min(MAX_SPEC_K);
                let wide_copy_max = if b_cnt == 1 {
                    MAX_VERIFY_K
                } else {
                    base_copy_k
                };
                let (cc, glen, pref) = if item.spec_k > 0 && max_drafts_by_rem > 0 && per_slot_cap > 1 {
                    sess.ngram.sync_history(&sess.tokens);
                    let copy_cap = sess
                        .ngram
                        .copy_draft_cap(base_copy_k, wide_copy_max)
                        .min(max_drafts_by_rem)
                        .min(per_slot_cap.saturating_sub(1));
                    let (cc, glen) = sess.ngram.propose(
                        &sess.tokens,
                        item.anchor_tok,
                        copy_cap,
                        |t| self.tokenizer.is_eos(t),
                    );
                    let has_neural = self.dspark.is_some() && dspark_inj_len == pos0;
                    let pref = sess.ngram.should_prefer_copy(cc.len(), glen, has_neural);
                    (cc, glen, pref)
                } else {
                    (Vec::new(), 0, false)
                };
                (pos0, dspark_inj_len, cc, glen, pref)
            };
            let _ = copy_gram_len;
            pos0s.push(pos0);

            let max_drafts_by_rem = item.max_new_tokens.saturating_sub(1);
            let eff_spec_k = if item.spec_k == 4
                && offload_trunk
                && self.spec_min_p == 0.0
                && self.dspark.as_ref().is_some_and(|d| {
                    d.oasd_enabled && d.dhp.sample_from_anchor && d.dhp.block_size >= 5
                }) {
                5
            } else {
                item.spec_k
            };
            let k_budget = eff_spec_k
                .min(MAX_SPEC_K)
                .min(max_drafts_by_rem)
                .min(per_slot_cap.saturating_sub(1));

            let allow_spec = k_budget > 0 && (item.grammar.is_none() || lazy_grammar);
            let want_neural = allow_spec
                && !prefer_copy
                && !dspark_resting
                && self.dspark.is_some()
                && dspark_inj_len == pos0;
            if want_neural && item.temperature == 0.0 {
                greedy_dspark_indices.push(bi);
            }
            item_meta.push((pos0, dspark_inj_len, copy_cand, prefer_copy, k_budget, allow_spec));
        }

        // Fuse multi-stream greedy DSpark drafting (`b_cnt >= 2`, `total_nt <= 12`) to read
        // DSpark's `2.7 GiB` weights and `250 MB` 2-bit `ScreenedLmHead` once across the batch.
        let mut prefetched_dspark: Vec<Option<(Vec<u32>, Option<Vec<TopKDist>>, Vec<f32>)>> =
            vec![None; b_cnt];
        if greedy_dspark_indices.len() >= 2
            && greedy_dspark_indices.len() * dspark_bsz <= 12
            && let Some(dspark) = self.dspark.as_mut()
        {
            let batch_req: Vec<(&str, u32, usize, usize)> = greedy_dspark_indices
                .iter()
                .map(|&bi| {
                    let it = &items[bi];
                    (it.session_id.as_str(), it.anchor_tok, item_meta[bi].0, item_meta[bi].4)
                })
                .collect();
            if gpu_layer_trace && self.trace_ring.armed && !self.trace_ring.has_dspark {
                self.trace_ring.ev_dspark_start.record(&self.stream)?;
            }
            let drafted_batch = dspark.draft_tokens_batch(
                &batch_req,
                self.spec_min_p,
                offload_trunk,
                &self.tok_embd,
                &self.output,
                self.screened_head.as_mut(),
                self.vocab_size,
                &self.tokenizer,
                &self.cpu_pool,
                &self.state_pool,
                &mut self.scratch,
                &self.kernels,
                &self.d2h_ev,
                &self.stream,
            )?;
            if gpu_layer_trace && self.trace_ring.armed {
                self.trace_ring.ev_dspark_end.record(&self.stream)?;
                self.trace_ring.has_dspark = true;
                let total_d: usize = drafted_batch.iter().map(|d| d.0.len()).sum();
                let (db, df) = dspark.estimate_draft_work(total_d.max(1), self.vocab_size);
                self.trace_ring.dspark_bytes += db;
                self.trace_ring.dspark_flops += df;
            }
            for (&bi, res) in greedy_dspark_indices.iter().zip(drafted_batch.into_iter()) {
                prefetched_dspark[bi] = Some(res);
            }
        }

        let mut used_copy_per_item: Vec<bool> = Vec::with_capacity(b_cnt);
        for (bi, (item, (pos0, dspark_inj_len, copy_cand, prefer_copy, k_budget, allow_spec))) in
            items.iter().zip(item_meta.into_iter()).enumerate()
        {
            let mut used_copy = false;
            let (drafts, draft_dists, draft_probs) = if let Some(res) = prefetched_dspark[bi].take()
            {
                res
            } else if allow_spec && prefer_copy {
                used_copy = true;
                let copy_k_cap = if b_cnt == 1 {
                    MAX_VERIFY_K
                        .min(item.max_new_tokens.saturating_sub(1))
                        .min(per_slot_cap.saturating_sub(1))
                } else {
                    k_budget
                };
                let dvec = copy_cand[..copy_cand.len().min(copy_k_cap)].to_vec();
                let ddists = if item.temperature > 0.0 {
                    Some(dvec.iter().map(|&t| TopKDist::point_mass(t)).collect())
                } else {
                    None
                };
                (dvec, ddists, Vec::new())
            } else if allow_spec
                && !dspark_resting
                && self.dspark.is_some()
                && dspark_inj_len == pos0
            {
                let item_sp = SamplingParams {
                    max_tokens: item.max_new_tokens,
                    temperature: item.temperature,
                    top_k: item.top_k,
                    top_p: item.top_p,
                    min_p: item.min_p,
                    presence_penalty: item.presence_penalty,
                    frequency_penalty: item.frequency_penalty,
                    repetition_penalty: item.repetition_penalty,
                    penalty_tokens: Vec::new(),
                };
                let dspark = self.dspark.as_mut().unwrap();
                if gpu_layer_trace && self.trace_ring.armed && !self.trace_ring.has_dspark {
                    self.trace_ring.ev_dspark_start.record(&self.stream)?;
                }
                let drafted = dspark.draft_tokens(
                    &item.session_id,
                    item.anchor_tok,
                    pos0,
                    k_budget,
                    self.spec_min_p,
                    offload_trunk,
                    (item.temperature > 0.0).then_some(&item_sp),
                    &self.tok_embd,
                    &self.output,
                    self.screened_head.as_mut(),
                    self.vocab_size,
                    &self.tokenizer,
                    &self.cpu_pool,
                    &self.state_pool,
                    &mut self.scratch,
                    &self.kernels,
                    &self.d2h_ev,
                    &self.stream,
                )?;
                if gpu_layer_trace && self.trace_ring.armed {
                    self.trace_ring.ev_dspark_end.record(&self.stream)?;
                    self.trace_ring.has_dspark = true;
                    let (db, df) =
                        dspark.estimate_draft_work(drafted.0.len().max(1), self.vocab_size);
                    self.trace_ring.dspark_bytes += db;
                    self.trace_ring.dspark_flops += df;
                }
                drafted
            } else {
                (Vec::new(), None, Vec::new())
            };
            if !drafts.is_empty() {
                any_drafts = true;
            }
            let mut vtoks = Vec::with_capacity(1 + drafts.len());
            vtoks.push(item.anchor_tok);
            vtoks.extend_from_slice(&drafts);
            drafts_per_item.push(drafts);
            draft_dists_per_item.push(draft_dists);
            draft_probs_per_item.push(draft_probs);
            copy_cands_per_item.push(copy_cand);
            used_copy_per_item.push(used_copy);
            tokens_per_item.push(vtoks);
        }

        let total_w: usize = tokens_per_item.iter().map(|v| v.len()).sum();
        let mut all_tokens = Vec::with_capacity(total_w);
        let mut all_pos = Vec::with_capacity(total_w);
        let mut slices = Vec::with_capacity(b_cnt);
        let mut row_slices = Vec::with_capacity(b_cnt);
        let mut cursor = 0usize;

        for (bi, item) in items.iter().enumerate() {
            let recr_slot = self.state_pool.get_session(&item.session_id).unwrap().recr_slot;
            let vtoks = &tokens_per_item[bi];
            let pos0 = pos0s[bi];
            for (j, &tok) in vtoks.iter().enumerate() {
                all_tokens.push(tok);
                all_pos.push((pos0 + j) as i32);
            }
            slices.push(BatchSlice {
                session_id: item.session_id.clone(),
                row_off: cursor,
                nt: vtoks.len(),
                start_pos: pos0,
                recr_slot,
            });
            row_slices.push((cursor, vtoks.len()));
            cursor += vtoks.len();
        }

        self.forward_trunk_slices(&slices, &all_tokens, &all_pos, any_drafts, true)?;
        let pen_specs = if items.iter().any(|it| it.has_penalties()) {
            self.prepare_swarm_penalties(items, &row_slices, &drafts_per_item)?
        } else {
            Vec::new()
        };
        let greedy = self.eval_output_head(
            self.scratch.work0.as_ptr(),
            total_w,
            head_mode,
            &pen_specs,
        )?;
        if gpu_layer_trace && self.trace_ring.armed {
            self.trace_ring.ev_head_end.record(&self.stream)?;
            self.trace_ring.has_head = true;
            let (hb, hf) = if self.screened_head.is_some() {
                let row_b = self.output.qt.row_bytes(N_EMBD);
                (
                    ((self.vocab_size * N_EMBD) / 4 + 512 * row_b) as u64,
                    2 * (total_w as u64) * ((self.vocab_size as u64) + 512) * (N_EMBD as u64),
                )
            } else {
                (
                    self.output.byte_len() as u64,
                    2 * (total_w as u64) * (self.vocab_size as u64) * (N_EMBD as u64),
                )
            };
            self.trace_ring.head_bytes = hb;
            self.trace_ring.head_flops = hf;
        }

        let mut outputs = Vec::with_capacity(b_cnt);
        for (bi, item) in items.iter_mut().enumerate() {
            let (row_off, w_len) = row_slices[bi];
            let vtoks = &tokens_per_item[bi];
            let k_len = drafts_per_item[bi].len();
            let pos0 = pos0s[bi];
            let recr_slot = slices[bi].recr_slot;
            let mut emitted = Vec::with_capacity(k_len + 1);
            let mut a = 0usize;
            let mut finished = false;
            let mut next_anchor = 0u32;

            let item_sp = SamplingParams {
                max_tokens: item.max_new_tokens,
                temperature: item.temperature,
                top_k: item.top_k,
                top_p: item.top_p,
                min_p: item.min_p,
                presence_penalty: item.presence_penalty,
                frequency_penalty: item.frequency_penalty,
                repetition_penalty: item.repetition_penalty,
                penalty_tokens: Vec::new(),
            };
            let use_lazy_gram = item.grammar.is_some()
                && lazy_grammar
                && !matches!(head_mode, HeadOutMode::FullLogits);

            // Helper closure for exact single-row masked redraw on the rare token that violates the DFA.
            let redraw_grammar_row = |eng: &mut Self,
                                      abs_row: usize,
                                      g: &mut CompiledGrammar|
             -> Result<u32, ModelError> {
                let row_pen: Vec<(usize, usize, usize, f32, f32, f32)> = pen_specs
                    .iter()
                    .copied()
                    .filter(|p| p.0 == abs_row)
                    .map(|(_, off, len, rep, freq, pres)| (0, off, len, rep, freq, pres))
                    .collect();
                let x_row = unsafe { eng.scratch.work0.as_ptr().add(abs_row * N_EMBD) };
                eng.eval_output_head(x_row, 1, HeadOutMode::FullLogits, &row_pen)?;
                let tok = sample_from_logits(
                    &mut eng.scratch.h_logits.as_mut_slice()[..eng.vocab_size],
                    &item_sp,
                    Some(g),
                    &eng.vocab_bytes,
                );
                Ok(tok)
            };

            if item.temperature > 0.0
                && (item.grammar.is_none() || use_lazy_gram)
                && k_len > 0
                && let Some(ref q_dists) = draft_dists_per_item[bi]
                && q_dists.len() == k_len
            {
                let mut target_dists = Vec::with_capacity(w_len);
                for idx in 0..w_len {
                    let td = match head_mode {
                        HeadOutMode::TopK(k_stride) => {
                            let k_item = if item.top_k == 0 {
                                k_stride
                            } else {
                                item.top_k.min(k_stride)
                            };
                            let base = (row_off + idx) * k_stride;
                            TopKDist::from_topk_logits(
                                &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                                &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                                &item_sp,
                                self.tokenizer.eos_token_id,
                            )
                        }
                        _ => {
                            let start = (row_off + idx) * self.vocab_size;
                            TopKDist::from_full_logits(
                                &self.scratch.h_logits.as_slice()[start..start + self.vocab_size],
                                &item_sp,
                                self.tokenizer.eos_token_id,
                            )
                        }
                    };
                    target_dists.push(td);
                }
                let (a_raw, next_tok) = verify_chain_traversal(
                    &drafts_per_item[bi],
                    q_dists,
                    &target_dists,
                    &mut next_u01,
                );
                let mut cand_seq = Vec::with_capacity(a_raw + 1);
                cand_seq.extend_from_slice(&drafts_per_item[bi][..a_raw]);
                cand_seq.push(next_tok);

                for (idx, &raw_tok) in cand_seq.iter().enumerate() {
                    let (tok, redrew) = if let Some(g) = item.grammar.as_deref_mut() {
                        if g.advance_token(&self.vocab_bytes, raw_tok) {
                            (raw_tok, false)
                        } else {
                            let rt = redraw_grammar_row(self, row_off + idx, g)?;
                            let ok = g.advance_token(&self.vocab_bytes, rt);
                            if !ok {
                                finished = true;
                            }
                            (rt, true)
                        }
                    } else {
                        (raw_tok, false)
                    };

                    if self.tokenizer.is_eos(tok) {
                        finished = true;
                        next_anchor = tok;
                        break;
                    }
                    emitted.push(tok);
                    let gram_done = item.grammar.as_deref().is_some_and(|g| g.is_finished());
                    if redrew || gram_done || finished || emitted.len() >= item.max_new_tokens {
                        next_anchor = tok;
                        if gram_done || emitted.len() >= item.max_new_tokens {
                            finished = true;
                        }
                        break;
                    }
                    if idx < a_raw {
                        a += 1;
                    } else {
                        next_anchor = tok;
                    }
                }
            } else {
                for idx in 0..w_len {
                    let raw_tok = if (item.grammar.is_some() && !use_lazy_gram)
                        || item.temperature > 0.0
                    {
                        match head_mode {
                            HeadOutMode::TopK(k_stride) => {
                                let k_item = if item.top_k == 0 {
                                    k_stride
                                } else {
                                    item.top_k.min(k_stride)
                                };
                                let base = (row_off + idx) * k_stride;
                                let target = (idx < k_len).then(|| vtoks[idx + 1]);
                                sample_or_verify_topk(
                                    &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                                    &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                                    target,
                                    &item_sp,
                                    &self.vocab_bytes,
                                )
                            }
                            _ => {
                                let start = (row_off + idx) * self.vocab_size;
                                let target = (idx < k_len).then(|| vtoks[idx + 1]);
                                verify_or_sample_from_logits(
                                    &mut self.scratch.h_logits.as_mut_slice()
                                        [start..start + self.vocab_size],
                                    target,
                                    &item_sp,
                                    item.grammar.as_deref_mut(),
                                    &self.vocab_bytes,
                                )
                            }
                        }
                    } else {
                        greedy[row_off + idx]
                    };

                    let (sampled, redrew) = if use_lazy_gram
                        && let Some(g) = item.grammar.as_deref_mut()
                    {
                        if g.advance_token(&self.vocab_bytes, raw_tok) {
                            (raw_tok, false)
                        } else {
                            let rt = redraw_grammar_row(self, row_off + idx, g)?;
                            let ok = g.advance_token(&self.vocab_bytes, rt);
                            if !ok {
                                finished = true;
                            }
                            (rt, true)
                        }
                    } else if let Some(g) = item.grammar.as_deref_mut() {
                        if self.tokenizer.is_eos(raw_tok) {
                            finished = true;
                            next_anchor = raw_tok;
                            break;
                        }
                        let ok = g.advance_token(&self.vocab_bytes, raw_tok);
                        if !ok {
                            finished = true;
                        }
                        (raw_tok, false)
                    } else {
                        (raw_tok, false)
                    };

                    if self.tokenizer.is_eos(sampled) {
                        finished = true;
                        next_anchor = sampled;
                        break;
                    }
                    emitted.push(sampled);
                    let gram_done = item.grammar.as_deref().is_some_and(|g| g.is_finished());
                    if gram_done || finished || emitted.len() >= item.max_new_tokens {
                        finished = true;
                        next_anchor = sampled;
                        break;
                    }
                    if !redrew && idx < k_len && sampled == vtoks[idx + 1] {
                        a += 1;
                    } else {
                        next_anchor = sampled;
                        break;
                    }
                }
            }
            if !finished && a == k_len {
                next_anchor = *emitted.last().unwrap();
            }

            let accepted_n = 1 + a;
            let new_len = pos0 + accepted_n;

            // Restore exact odd-token `(ckv, cgate)` remainder if speculative drafts were rejected
            if any_drafts && a < k_len && (new_len & 1) == 1 {
                let stride_b = (MAX_VERIFY_K + 2) * COMP_DIM;
                let row_snap_off = accepted_n * COMP_DIM;
                let slot = &mut self.state_pool.slots[recr_slot];
                for ri in 0..COMP_REM_COUNT {
                    unsafe {
                        hip_copy_d2d_f32(
                            slot.comp_rem_ckv[ri].as_mut_ptr(),
                            self.state_pool.verify_rem_ckv_snap[recr_slot]
                                .as_ptr()
                                .add(ri * stride_b + row_snap_off),
                            COMP_DIM,
                            &self.stream,
                        )?;
                        hip_copy_d2d_f32(
                            slot.comp_rem_cgate[ri].as_mut_ptr(),
                            self.state_pool.verify_rem_cgate_snap[recr_slot]
                                .as_ptr()
                                .add(ri * stride_b + row_snap_off),
                            COMP_DIM,
                            &self.stream,
                        )?;
                    }
                }
            }

            if let Some(ref mut dspark) = self.dspark {
                dspark.inject_target_features(
                    &self.kernels,
                    &self.stream,
                    row_off,
                    accepted_n,
                    pos0,
                    recr_slot,
                    &self.scratch.dspark_tap,
                    &mut self.state_pool,
                )?;
                let step_ms = step_t0.elapsed().as_secs_f32() * 1000.0;
                if !draft_probs_per_item[bi].is_empty() {
                    dspark
                        .trust
                        .observe_step(&draft_probs_per_item[bi], a, step_ms);
                }
            }

            let st = self.state_pool.sessions.get_mut(&item.session_id).unwrap();
            st.ngram.observe_outcome(
                &copy_cands_per_item[bi],
                &emitted,
                used_copy_per_item[bi],
            );
            st.tokens.extend_from_slice(&vtoks[..accepted_n]);
            st.dspark_inj_len = st.tokens.len();

            self.stats.drafts_proposed += k_len as u64;
            self.stats.drafts_accepted += a as u64;
            airig_trace::with_active_collector(|c| {
                c.speculative.decode_steps = c.speculative.decode_steps.saturating_add(1);
                c.speculative.drafts_proposed += k_len as u64;
                c.speculative.drafts_accepted += a as u64;
                for p_i in 0..a.min(5) {
                    c.speculative.accepted_by_pos[p_i] += 1;
                }
            });

            outputs.push(SwarmStepOutput {
                emitted_tokens: emitted,
                next_anchor_tok: next_anchor,
                drafts_proposed: k_len,
                drafts_accepted: a,
                finished,
            });
        }
        {
            let _sync_sp = airig_trace::SpanGuard::enter(
                airig_trace::TraceLane::HostCore0,
                "step_end_sync",
                None,
            );
            self.stream.synchronize()?;
        }
        if gpu_layer_trace {
            let anchor_base = self.trace_ring.cpu_anchor_ns;
            self.trace_ring.harvest();
            self.trace_ring_b
                .harvest_with_anchor(Some(&self.trace_ring.ev_anchor), anchor_base);
        }
        Ok(outputs)
    }

    pub fn generate(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        mut grammar: Option<&mut CompiledGrammar>,
    ) -> Result<(String, Vec<u32>, GenerationStats), ModelError> {
        let t_total = Instant::now();
        let l0 = self.stats.moe_lookups;
        let h0 = self.stats.moe_hits;

        let (mut next_tok, prefill_ms) = self.prefill_session(
            session_id,
            prompt_tokens,
            reset_session,
            params,
            grammar.as_deref_mut(),
        )?;

        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut drafts_proposed = 0usize;
        let mut drafts_accepted = 0usize;
        let t_decode = Instant::now();

        if params.max_tokens > 0 && !self.tokenizer.is_eos(next_tok) {
            generated.push(next_tok);
            let track_pen = params.has_penalties();
            let mut pen_vec: Vec<(u32, u32)> = if track_pen {
                let mut v = params.penalty_tokens.clone();
                if v.is_empty() {
                    let tail = &prompt_tokens[prompt_tokens.len().saturating_sub(512)..];
                    for &pt in tail {
                        if let Some(e) = v.iter_mut().find(|x| x.0 == pt) {
                            e.1 = e.1.saturating_add(1);
                        } else {
                            v.push((pt, 1));
                        }
                    }
                }
                if let Some(e) = v.iter_mut().find(|x| x.0 == next_tok) {
                    e.1 = e.1.saturating_add(1);
                } else {
                    v.push((next_tok, 1));
                }
                v
            } else {
                Vec::new()
            };
            let mut done = if let Some(g) = grammar.as_deref_mut() {
                let ok = g.advance_token(&self.vocab_bytes, next_tok);
                !ok || g.is_finished()
            } else {
                false
            };

            while !done && generated.len() < params.max_tokens {
                let rem = params.max_tokens - generated.len();
                let mut item = SwarmStepItem {
                    session_id: session_id.to_owned(),
                    anchor_tok: next_tok,
                    max_new_tokens: rem,
                    spec_k: self.default_spec_k(),
                    temperature: params.temperature,
                    top_k: params.top_k,
                    top_p: params.top_p,
                    min_p: params.min_p,
                    presence_penalty: params.presence_penalty,
                    frequency_penalty: params.frequency_penalty,
                    repetition_penalty: params.repetition_penalty,
                    penalty_tokens: &pen_vec,
                    grammar: grammar.as_deref_mut(),
                };
                let mut step_out = self.step_swarm_batch(std::slice::from_mut(&mut item))?;
                let out = step_out.pop().unwrap();
                drafts_proposed += out.drafts_proposed;
                drafts_accepted += out.drafts_accepted;
                for tok in out.emitted_tokens {
                    if generated.len() >= params.max_tokens {
                        break;
                    }
                    if track_pen {
                        if let Some(e) = pen_vec.iter_mut().find(|x| x.0 == tok) {
                            e.1 = e.1.saturating_add(1);
                        } else {
                            pen_vec.push((tok, 1));
                        }
                    }
                    generated.push(tok);
                }
                next_tok = out.next_anchor_tok;
                done = out.finished || generated.len() >= params.max_tokens;
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_ms > 0.0 && generated.len() > 1 {
            ((generated.len() - 1) as f64) / (decode_ms / 1000.0)
        } else if decode_ms > 0.0 {
            (generated.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let moe_lookups = self.stats.moe_lookups - l0;
        let moe_hits = self.stats.moe_hits - h0;
        let moe_hit_rate = if moe_lookups > 0 {
            moe_hits as f64 / moe_lookups as f64
        } else {
            1.0
        };
        let draft_accept_rate = if drafts_proposed > 0 {
            drafts_accepted as f64 / drafts_proposed as f64
        } else {
            0.0
        };
        let text = self.tokenizer.decode(&generated, true);
        let stats = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            decode_tok_s,
            total_ms,
            drafts_proposed,
            drafts_accepted,
            draft_accept_rate,
            moe_lookups,
            moe_hits,
            moe_hit_rate,
        };
        Ok((text, generated, stats))
    }

    pub fn calibrate_expert_ranks(&mut self, corpus: &[&str]) -> Result<Vec<ExpertRankEntry>, ModelError> {
        let profiles = self.profile_reap_saliency(corpus, &[])?;
        let mut scored: Vec<(f64, u16, u16)> = Vec::with_capacity(self.hp.n_layer * self.hp.n_expert);
        for lp in &profiles {
            let eb_f = lp.expert_bytes.max(1) as f64;
            for ex in 0..lp.n_experts {
                let w = lp.domain_saliency[ex] + lp.think_saliency[ex];
                let score = (lp.counts[ex] as f64 + 0.25 * w) / eb_f;
                scored.push((score, lp.layer as u16, ex as u16));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        Ok(scored
            .into_iter()
            .map(|(_, layer, expert)| ExpertRankEntry { layer, expert })
            .collect())
    }

    pub fn profile_reap_saliency(
        &mut self,
        domain_corpus: &[&str],
        think_corpus: &[&str],
    ) -> Result<Vec<ReapLayerProfile>, ModelError> {
        self.hip.bind_thread()?;
        self.calib_stats = Some(Box::new(Dsv41CalibStats {
            counts: vec![[0u64; 512]; self.hp.n_layer],
            weights: vec![[0.0f64; 512]; self.hp.n_layer],
            think_weights: vec![[0.0f64; 512]; self.hp.n_layer],
            think_mask: Vec::new(),
        }));

        let sid = "__calib__";
        let res: Result<(), ModelError> = (|| {
            for (force_think, corpus) in [(false, domain_corpus), (true, think_corpus)] {
                for &sample in corpus {
                    self.state_pool.create_session(sid, &self.stream)?;
                    let toks = self.tokenizer.encode(sample, true);
                    if toks.is_empty() {
                        continue;
                    }
                    let full_mask = build_think_token_mask(&self.tokenizer, &toks, force_think);
                    for (chunk, cmask) in toks
                        .chunks(self.max_chunk_tokens)
                        .zip(full_mask.chunks(self.max_chunk_tokens))
                    {
                        if let Some(ref mut cs) = self.calib_stats {
                            cs.think_mask.clear();
                            cs.think_mask.extend_from_slice(cmask);
                        }
                        self.forward_trunk_single(sid, chunk, 1, Some(HeadOutMode::Greedy))?;
                    }
                }
            }
            Ok(())
        })();

        let cal = self.calib_stats.take().unwrap();
        self.state_pool.release_session(sid);
        res?;

        let mut out = Vec::with_capacity(self.hp.n_layer);
        for il in 0..self.hp.n_layer {
            let cpu_moe = self.layers[il].cpu_moe;
            let eb = self.hp.n_ff_exp * cpu_moe.qt_gate.row_bytes(N_EMBD)
                + self.hp.n_ff_exp * cpu_moe.qt_up.row_bytes(N_EMBD)
                + N_EMBD * cpu_moe.qt_down.row_bytes(self.hp.n_ff_exp);
            out.push(ReapLayerProfile {
                layer: il,
                n_experts: self.hp.n_expert,
                expert_bytes: eb,
                counts: cal.counts[il][..self.hp.n_expert].to_vec(),
                domain_saliency: cal.weights[il][..self.hp.n_expert].to_vec(),
                think_saliency: cal.think_weights[il][..self.hp.n_expert].to_vec(),
            });
        }
        Ok(out)
    }

    pub fn save_calibrated_expert_ranks(
        &mut self,
        out_path: &Path,
        corpus: &[&str],
    ) -> Result<Vec<ExpertRankEntry>, ModelError> {
        let entries = self.calibrate_expert_ranks(corpus)?;
        save_expert_rank_table(out_path, self.hp.n_layer, self.hp.n_expert, &entries)?;
        Ok(entries)
    }

    pub fn compact_to_orig(&self) -> &[u32] {
        &self.identity_vocab
    }

    pub fn eval_tail_logits(&mut self, tokens: &[u32], n_out: usize) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        self.hip.bind_thread()?;
        let k = n_out.clamp(1, 16).min(tokens.len());
        let sid = "__kl_probe__";
        self.state_pool.create_session(sid, &self.stream)?;
        let res = (|| -> Result<Vec<f32>, ModelError> {
            let max_c = self.max_chunk_tokens;
            if tokens.len() <= max_c {
                self.forward_trunk_single(sid, tokens, k, Some(HeadOutMode::FullLogits))?;
            } else {
                let tail_len = max_c.max(k).min(tokens.len());
                let prefix_end = tokens.len() - tail_len;
                for ch in tokens[..prefix_end].chunks(max_c) {
                    self.forward_trunk_single(sid, ch, 1, Some(HeadOutMode::Greedy))?;
                }
                self.forward_trunk_single(
                    sid,
                    &tokens[prefix_end..],
                    k,
                    Some(HeadOutMode::FullLogits),
                )?;
            }
            Ok(self.scratch.h_logits.as_slice()[..k * self.vocab_size].to_vec())
        })();
        self.state_pool.release_session(sid);
        res
    }

    /// Capture exact multi-sequence Mega-Slab teacher taps (`Engram[L1,L14]`, `comp_kv[L20]`,
    /// `hc_pre_ffn[L35]`, `x_hc[L36]`, `dspark_taps[L37..L39]`, and full-vocab normalized Top-K
    /// logprobs) across `seqs` (`n_seqs` independent sequences of uniform even length `seq_len`),
    /// verifying Sequence 0 against standalone `eval_tail_logits`.
    pub fn capture_calibration_slab(
        &mut self,
        seqs: &[Vec<u32>],
        seq_len: usize,
        top_k_logits: usize,
    ) -> Result<Dsv41CalibTapOut, ModelError> {
        self.capture_calibration_slab_with_opts(seqs, seq_len, top_k_logits, 36, true)
    }

    pub fn capture_calibration_slab_with_opts(
        &mut self,
        seqs: &[Vec<u32>],
        seq_len: usize,
        top_k_logits: usize,
        tap_start_layer: usize,
        check_parity: bool,
    ) -> Result<Dsv41CalibTapOut, ModelError> {
        if seqs.is_empty() || seq_len == 0 || (seq_len & 1) != 0 {
            return Err(ModelError::Format(
                "capture_calibration_slab requires non-empty even seq_len".into(),
            ));
        }
        if !(21..=39).contains(&tap_start_layer) {
            return Err(ModelError::Format(format!(
                "tap_start_layer {tap_start_layer} must be in 21..=39 (post-L20 MLA KV boundary)"
            )));
        }
        if seq_len > self.scratch.max_t {
            return Err(ModelError::Format(format!(
                "seq_len {} exceeds max_chunk_tokens {}",
                seq_len, self.scratch.max_t
            )));
        }
        for (i, s) in seqs.iter().enumerate() {
            if s.len() != seq_len {
                return Err(ModelError::Format(format!(
                    "seq[{i}] length {} != expected seq_len {}",
                    s.len(),
                    seq_len
                )));
            }
        }
        self.hip.bind_thread()?;
        let n_seqs = seqs.len();
        let total_toks = n_seqs * seq_len;
        let tk = top_k_logits.clamp(1, 128).min(self.vocab_size);
        let cols_dim = self.hp.ple_cols_per_layer() * self.hp.ple_head_dim;

        let mut token_ids = Vec::with_capacity(total_toks);
        for s in seqs {
            for &t in s {
                token_ids.push(t as i32);
            }
        }

        let mut tap = Dsv41CalibTapOut {
            n_seqs,
            seq_len,
            tap_start_layer,
            top_k_logits: tk,
            engram_cols_dim: cols_dim,
            token_ids,
            engram_in_l1: vec![0u16; total_toks * cols_dim],
            engram_in_l14: vec![0u16; total_toks * cols_dim],
            comp_kv_20_fp8: vec![0u8; total_toks * COMP_DIM],
            comp_kv_20_scale: vec![0.0f32; total_toks],
            idx_k_20_fp8: vec![0u8; total_toks * IDX_DIM],
            idx_k_20_scale: vec![0.0f32; total_toks],
            hc_pre_ffn_35: vec![0.0f32; total_toks * HC_COUNT],
            x_hc_36: vec![0u16; total_toks * HC_FLAT_DIM],
            dspark_taps: [
                vec![0u16; total_toks * N_EMBD],
                vec![0u16; total_toks * N_EMBD],
                vec![0u16; total_toks * N_EMBD],
            ],
            topk_ids: vec![0i32; total_toks * tk],
            topk_logprobs: vec![0.0f32; total_toks * tk],
            parity_top1_matches: 0,
            parity_checked: 0,
            parity_max_logprob_diff: 0.0,
        };

        let max_chunks_per_slab = self
            .max_slab_chunks()
            .min(self.state_pool.max_ctx / seq_len)
            .max(1);
        let top_k_u = self.hp.n_expert_used.max(1);
        let max_slab_toks = n_seqs.min(max_chunks_per_slab) * seq_len;
        let mut ws = Dsv41SlabWorkspace::alloc(max_slab_toks, max_chunks_per_slab, top_k_u)?;

        let sid = "__calib_tap_slab__";
        self.state_pool.create_session(sid, &self.stream)?;
        let recr_slot = self.state_pool.get_session(sid).unwrap().recr_slot;

        let run_res = (|| -> Result<(), ModelError> {
            let mut s0 = 0usize;
            while s0 < n_seqs {
                let n_sub = (n_seqs - s0).min(max_chunks_per_slab);
                let mut slab_toks = Vec::with_capacity(n_sub * seq_len);
                for s in &seqs[s0..s0 + n_sub] {
                    slab_toks.extend_from_slice(s);
                }
                self.run_trunk_slab_inner(
                    &mut ws,
                    recr_slot,
                    0,
                    &slab_toks,
                    &slab_toks,
                    seq_len,
                    None,
                    None,
                    Some((&mut tap, s0 * seq_len)),
                )?;
                s0 += n_sub;
            }
            Ok(())
        })();
        self.state_pool.release_session(sid);
        run_res?;

        if check_parity {
            // Self-verify Sequence 0's trailing 16 tokens against standalone `eval_tail_logits`.
            let k_chk = 16usize.min(seq_len);
            let ref_logits = self.eval_tail_logits(&seqs[0], k_chk)?;
            let vocab = self.vocab_size;
            let mut matches = 0usize;
            let mut max_diff = 0.0f32;
            for r in 0..k_chk {
                let row = &ref_logits[r * vocab..(r + 1) * vocab];
                let mut max_v = f32::NEG_INFINITY;
                let mut argmax = 0i32;
                for (idx, &v) in row.iter().enumerate() {
                    if v.is_finite() && v > max_v {
                        max_v = v;
                        argmax = idx as i32;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    if v.is_finite() {
                        sum_exp += ((v - max_v) as f64).exp();
                    }
                }
                let ref_lp = (max_v as f64 - ((max_v as f64) + sum_exp.max(1e-30).ln())) as f32;
                let g_row = seq_len - k_chk + r;
                let tap_id = tap.topk_ids[g_row * tk];
                let tap_lp = tap.topk_logprobs[g_row * tk];
                if tap_id == argmax {
                    matches += 1;
                }
                max_diff = max_diff.max((tap_lp - ref_lp).abs());
            }
            tap.parity_top1_matches = matches;
            tap.parity_checked = k_chk;
            tap.parity_max_logprob_diff = max_diff;
        }
        Ok(tap)
    }

    // Session & KV state delegation for EngineBackend
    pub fn used_pages(&self) -> usize {
        self.state_pool
            .sessions
            .values()
            .map(|s| s.tokens.len().div_ceil(16))
            .sum()
    }

    pub fn total_pages(&self) -> usize {
        self.state_pool.max_ctx / 16
    }

    pub fn min_free_pages(&self) -> usize {
        let cap_pages = self.state_pool.max_ctx / 16;
        let free_slots = self.state_pool.free_recr_slots();
        if free_slots > 0 {
            free_slots * cap_pages
        } else {
            self.state_pool
                .sessions
                .values()
                .map(|s| cap_pages.saturating_sub(s.tokens.len().div_ceil(16)))
                .max()
                .unwrap_or(0)
        }
    }

    pub fn last_radix_disk_hit_tokens(&self) -> usize {
        self.last_radix_disk_hit_tokens
    }

    pub fn active_sessions(&self) -> usize {
        self.state_pool.active_sessions()
    }

    pub fn free_recr_slots(&self) -> usize {
        self.state_pool.free_recr_slots()
    }

    pub fn max_recr_slots(&self) -> usize {
        self.state_pool.slots.len()
    }

    pub fn capture_checkpoint(&self, session_id: &str) -> Result<DeepSeekV41Checkpoint, ModelError> {
        self.state_pool.capture_checkpoint(session_id, &self.stream)
    }

    pub fn restore_checkpoint(
        &mut self,
        session_id: &str,
        ckpt: &DeepSeekV41Checkpoint,
    ) -> Result<(), ModelError> {
        self.ensure_kv_lending_for_len(ckpt.tokens.len())?;
        self.state_pool.restore_checkpoint(session_id, ckpt, &self.stream)
    }

    pub fn session_ids(&self) -> Vec<String> {
        self.state_pool.session_ids()
    }

    pub fn session_tokens(&self, id: &str) -> Option<&[u32]> {
        self.state_pool.get_session(id).map(|s| s.tokens.as_slice())
    }

    pub fn fork_session(&mut self, parent_id: &str, child_id: &str) -> Result<u64, ModelError> {
        let parent_len = self
            .state_pool
            .get_session(parent_id)
            .map_or(0, |s| s.tokens.len());
        self.ensure_kv_lending_for_len(parent_len)?;
        self.state_pool.fork_session(parent_id, child_id, &self.stream)
    }

    pub fn release_session(&mut self, id: &str) {
        self.state_pool.release_session(id);
        self.rearm_kv_lending_if_safe();
    }

    pub fn save_session_to_file(&self, session_id: &str, path: &Path) -> Result<(), ModelError> {
        self.state_pool.save_session_to_file(session_id, path, &self.stream)
    }

    pub fn load_session_from_file(&mut self, session_id: &str, path: &Path) -> Result<(), ModelError> {
        // Reclaim lent tail defensively before loading an arbitrary-length persisted session.
        self.ensure_kv_lending_for_len(usize::MAX)?;
        let res = self.state_pool.load_session_from_file(session_id, path, &self.stream);
        self.rearm_kv_lending_if_safe();
        res
    }
}

struct Dsv41ColdMoePtrs {
    top_idx: *const i32,
    act_slots: *mut i32,
    bkt_offs: *mut i32,
    bkt_assigns: *mut i32,
    d_n_act: *mut i32,
    d_miss: *mut i32,
    cur_norm: *const f32,
    work0: *mut f32,
    top_wts: *const f32,
    sub_out: *mut f32,
}

impl Dsv41ColdMoePtrs {
    fn from_scratch(scratch: &mut Dsv41Scratch) -> Self {
        Self {
            top_idx: scratch.top_idx.as_ptr(),
            act_slots: scratch.act_slots.as_mut_ptr(),
            bkt_offs: scratch.bkt_offs.as_mut_ptr(),
            bkt_assigns: scratch.bkt_assigns.as_mut_ptr(),
            d_n_act: scratch.d_n_act.as_mut_ptr(),
            d_miss: scratch.d_miss.as_mut_ptr(),
            cur_norm: scratch.cur_norm.as_ptr(),
            work0: scratch.work0.as_mut_ptr(),
            top_wts: scratch.top_wts.as_ptr(),
            sub_out: scratch.sub_out.as_mut_ptr(),
        }
    }
}

struct Dsv41ColdMoeChunkLayout {
    n_exp_u: usize,
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    exp_bytes: usize,
    hdr_bytes: usize,
    slot_cap: usize,
    layer_batch_exps: usize,
    slot_addrs: [usize; COLD_MOE_SLOTS],
}

impl Dsv41ColdMoeChunkLayout {
    fn build(
        cold_moe: &Dsv41ColdMoeGpu,
        cpu_moe: &Dsv41CpuMoeRef,
        hp: &DeepSeekV41HyperParams,
    ) -> Self {
        let g_eb = hp.n_ff_exp * cpu_moe.qt_gate.row_bytes(N_EMBD);
        let u_eb = hp.n_ff_exp * cpu_moe.qt_up.row_bytes(N_EMBD);
        let d_eb = N_EMBD * cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
        let hdr_bytes = cold_moe.hdr_bytes;
        let slot_cap = cold_moe.slot_cap_bytes;
        let cap_bytes = slot_cap.saturating_sub(hdr_bytes);
        let exp_bytes = (g_eb + u_eb + d_eb).max(1).next_multiple_of(4096);
        let layer_batch_exps = (cap_bytes / exp_bytes).max(1);
        let mut slot_addrs = [0usize; COLD_MOE_SLOTS];
        for (i, b) in cold_moe.bufs.iter().enumerate() {
            slot_addrs[i] = b.as_ptr() as usize;
        }
        Self {
            n_exp_u: hp.n_expert,
            g_eb,
            u_eb,
            d_eb,
            exp_bytes,
            hdr_bytes,
            slot_cap,
            layer_batch_exps,
            slot_addrs,
        }
    }
}

struct Dsv41ColdSubChunk<'a> {
    nt: usize,
    top_idx: *const i32,
    cur_norm: *const f32,
    top_wts: *const f32,
    sub_out: *mut f32,
    miss_freq: Option<&'a [u16; 512]>,
}

struct StartedColdChunk {
    hslot: usize,
    n_exps: usize,
    warm_items: Vec<(usize, usize)>,
}

struct Dsv41PreparedColdLayer {
    layout: Dsv41ColdMoeChunkLayout,
    gpu_stream_exps: Vec<usize>,
    is_cpu_exp: [bool; 512],
    has_cpu_exps: bool,
    pending: Option<(usize, StartedColdChunk)>,
    next_hslot: usize,
    next_gslot: usize,
}

#[allow(clippy::too_many_arguments)]
fn pack_striped_gpu_stream_exps(
    il: usize,
    b_cap: usize,
    has_lookahead_chunk: bool,
    warm_missed: &[usize],
    tail_missed: &[usize],
    sidecar: Option<&Dsv41ColdSidecar>,
    cpu_moe: &Dsv41CpuMoeRef,
) -> (Vec<usize>, usize) {
    let pre_warm_target = if has_lookahead_chunk {
        0
    } else if warm_missed.len() >= 2 * b_cap {
        if tail_missed.is_empty() { 2 * b_cap } else { b_cap }
    } else if warm_missed.len() >= b_cap {
        b_cap
    } else {
        0
    };

    let mut s0_tail = Vec::with_capacity(tail_missed.len());
    let mut s1_tail = Vec::new();
    if let Some(sc) = sidecar {
        for &ex in tail_missed {
            let e = sc.get(il, ex);
            if e.stripe == 1 && e.len_4k > 0 {
                s1_tail.push((e.off_4k, ex));
            } else {
                s0_tail.push((e.stripe, e.off_4k, cpu_moe.gate_shard, ex));
            }
        }
        s0_tail.sort_unstable();
        s1_tail.sort_unstable();
    } else {
        for &ex in tail_missed {
            s0_tail.push((0xFF, 0, cpu_moe.gate_shard, ex));
        }
        s0_tail.sort_unstable();
    }

    let mut out = Vec::with_capacity(warm_missed.len() + tail_missed.len());
    out.extend_from_slice(&warm_missed[..pre_warm_target]);
    let warm_rest = &warm_missed[pre_warm_target..];
    if s0_tail.is_empty() && s1_tail.is_empty() {
        out.extend_from_slice(warm_rest);
    } else {
        let total_rem = warm_rest.len() + s0_tail.len() + s1_tail.len();
        let rem_chunks = total_rem.div_ceil(b_cap);
        let mut w_idx = 0usize;
        let mut s0_idx = 0usize;
        let mut s1_idx = 0usize;
        for ci in 0..rem_chunks {
            let rem_c = rem_chunks - ci;
            let rem_w = warm_rest.len() - w_idx;
            let rem_s0 = s0_tail.len() - s0_idx;
            let rem_s1 = s1_tail.len() - s1_idx;
            let rem_tail = rem_s0 + rem_s1;
            let t_min = rem_tail.saturating_sub((rem_c - 1) * b_cap);
            let w_take = rem_w.div_ceil(rem_c).min(b_cap - t_min).min(rem_w);
            let tail_room = (b_cap - w_take).min(rem_tail);
            let mut s0_take = if rem_tail == 0 {
                0
            } else {
                (tail_room * rem_s0 / rem_tail).min(rem_s0)
            };
            let mut s1_take = tail_room.saturating_sub(s0_take).min(rem_s1);
            if s0_take + s1_take < tail_room {
                let need = tail_room - s0_take - s1_take;
                let add0 = need.min(rem_s0 - s0_take);
                s0_take += add0;
                let add1 = (need - add0).min(rem_s1 - s1_take);
                s1_take += add1;
            }
            out.extend_from_slice(&warm_rest[w_idx..w_idx + w_take]);
            for &(_, _, _, ex) in &s0_tail[s0_idx..s0_idx + s0_take] {
                out.push(ex);
            }
            for &(_, ex) in &s1_tail[s1_idx..s1_idx + s1_take] {
                out.push(ex);
            }
            w_idx += w_take;
            s0_idx += s0_take;
            s1_idx += s1_take;
        }
        debug_assert_eq!(w_idx, warm_rest.len());
        debug_assert_eq!(s0_idx, s0_tail.len());
        debug_assert_eq!(s1_idx, s1_tail.len());
    }
    (out, pre_warm_target / b_cap)
}

fn fill_hslot_e2s(
    hslot: usize,
    layout: &Dsv41ColdMoeChunkLayout,
    cold: &Dsv41ColdMoeGpu,
    chunk: &[usize],
    active_mask: Option<&[u16; 512]>,
) {
    let q_base = cold.hslot_base_addr(hslot);
    let e2s_slice = unsafe { std::slice::from_raw_parts_mut(q_base as *mut i32, layout.n_exp_u) };
    e2s_slice.fill(-1);
    for (s_idx, &ex) in chunk.iter().enumerate() {
        if active_mask.is_none_or(|freqs| freqs[ex] > 0) {
            e2s_slice[ex] = s_idx as i32;
        }
    }
}

fn start_cold_moe_nvme(
    il: usize,
    layout: &Dsv41ColdMoeChunkLayout,
    chunk: &[usize],
    hslot: usize,
    cold: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
) -> Result<StartedColdChunk, ModelError> {
    let b = chunk.len();
    if cold.hslot_used[hslot] {
        cold.hslot_h2d_ev[hslot].synchronize()?;
    }
    let q_base = cold.hslot_base_addr(hslot);
    let total_bytes = layout.hdr_bytes + b * layout.exp_bytes;
    assert!(total_bytes <= layout.slot_cap);
    fill_hslot_e2s(hslot, layout, cold, chunk, None);

    let g_eb = layout.g_eb;
    let u_eb = layout.u_eb;
    let d_eb = layout.d_eb;
    let exp_bytes = layout.exp_bytes;
    let w_base = q_base + layout.hdr_bytes;
    let mut warm_items: Vec<(usize, usize)> = Vec::new();
    let mut q0_jobs: Vec<DirectReadJob> = Vec::new();
    let mut q1_jobs: Vec<DirectReadJob> = Vec::new();

    let mut i = 0usize;
    while i < b {
        let ex = chunk[i];
        let dst_ptr = w_base + i * exp_bytes;
        let in_tc = cold
            .tail_cache
            .as_ref()
            .and_then(|tc| tc.peek_slot(il, ex))
            .is_some();
        if cpu_moe.is_ddr_warm(ex) || in_tc {
            warm_items.push((i, ex));
            i += 1;
            continue;
        }
        if let Some(ref sc) = cold.sidecar {
            let ent = sc.get(il, ex);
            if ent.is_present() && (ent.len_4k as usize) * 4096 == exp_bytes {
                let mut run = 1usize;
                let mut prev_off = ent.abs_off_bytes();
                while i + run < b {
                    let nex = chunk[i + run];
                    let nex_tc = cold
                        .tail_cache
                        .as_ref()
                        .and_then(|tc| tc.peek_slot(il, nex))
                        .is_some();
                    if cpu_moe.is_ddr_warm(nex) || nex_tc {
                        break;
                    }
                    let nent = sc.get(il, nex);
                    if nent.stripe != ent.stripe
                        || !nent.is_present()
                        || (nent.len_4k as usize) * 4096 != exp_bytes
                        || nent.abs_off_bytes() != prev_off + exp_bytes
                    {
                        break;
                    }
                    prev_off = nent.abs_off_bytes();
                    run += 1;
                }
                let job = DirectReadJob {
                    source: DirectReadSource::SidecarStripe(ent.stripe),
                    abs_off: ent.abs_off_bytes(),
                    dst_addr: dst_ptr,
                    len: run * exp_bytes,
                };
                if ent.stripe == 1 {
                    q1_jobs.push(job);
                } else {
                    q0_jobs.push(job);
                }
                i += run;
                continue;
            }
        }
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
            abs_off: cpu_moe.gate_abs_off + ex * g_eb,
            dst_addr: dst_ptr,
            len: g_eb,
        });
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
            abs_off: cpu_moe.up_abs_off + ex * u_eb,
            dst_addr: dst_ptr + g_eb,
            len: u_eb,
        });
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
            abs_off: cpu_moe.down_abs_off + ex * d_eb,
            dst_addr: dst_ptr + g_eb + u_eb,
            len: d_eb,
        });
        i += 1;
    }

    if !q0_jobs.is_empty() || !q1_jobs.is_empty() {
        q0_jobs.sort_unstable_by_key(|j| (match j.source {
            DirectReadSource::GgufShard(s) => s,
            DirectReadSource::SidecarStripe(_) => usize::MAX,
        }, j.abs_off));
        q1_jobs.sort_unstable_by_key(|j| j.abs_off);
        cold.direct_io.start_batch(q0_jobs, q1_jobs)?;
    }

    Ok(StartedColdChunk {
        hslot,
        n_exps: b,
        warm_items,
    })
}

fn pack_warm_items(
    il: usize,
    hslot: usize,
    warm_items: &[(usize, usize)],
    layout: &Dsv41ColdMoeChunkLayout,
    cold: &Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cpu_pool: Option<&PinnedPool>,
) {
    if warm_items.is_empty() {
        return;
    }
    let g_src = cpu_moe.gate_slice();
    let u_src = cpu_moe.up_slice();
    let d_src = cpu_moe.down_slice();
    let g_eb = layout.g_eb;
    let u_eb = layout.u_eb;
    let d_eb = layout.d_eb;
    let raw_eb = g_eb + u_eb + d_eb;
    let exp_bytes = layout.exp_bytes;
    let w_base = cold.hslot_base_addr(hslot) + layout.hdr_bytes;
    let tc_layer: Option<(&[u8], usize, &[i32])> = cold.tail_cache.as_ref().and_then(|tc| {
        if il < tc.n_layer {
            let k0 = il * tc.n_expert;
            Some((
                tc.layer_slice(il),
                tc.layer_stride[il],
                &tc.key_to_slot[k0..k0 + tc.n_expert],
            ))
        } else {
            None
        }
    });
    let copy_warm = |i: usize, ex: usize| {
        let dst_ptr = (w_base + i * exp_bytes) as *mut u8;
        if !cpu_moe.is_ddr_warm(ex)
            && let Some((l_slice, stride, k2s)) = tc_layer
            && let Some(&tslot_i) = k2s.get(ex)
            && tslot_i >= 0
        {
            let off = (tslot_i as usize) * stride;
            if off + raw_eb <= l_slice.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(l_slice.as_ptr().add(off), dst_ptr, raw_eb);
                }
                return;
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(g_src.as_ptr().add(ex * g_eb), dst_ptr, g_eb);
            std::ptr::copy_nonoverlapping(u_src.as_ptr().add(ex * u_eb), dst_ptr.add(g_eb), u_eb);
            std::ptr::copy_nonoverlapping(d_src.as_ptr().add(ex * d_eb), dst_ptr.add(g_eb + u_eb), d_eb);
        }
    };
    let pool = cpu_pool.unwrap_or(&cold.packer_pool);
    if warm_items.len() >= 2 {
        pool.dispatch(warm_items.len(), |idx| {
            let (i, ex) = warm_items[idx];
            copy_warm(i, ex);
        });
    } else {
        let (i, ex) = warm_items[0];
        copy_warm(i, ex);
    }
}

fn upload_hslot_to_gslot(
    layout: &Dsv41ColdMoeChunkLayout,
    n_exps: usize,
    hslot: usize,
    gslot: usize,
    cold: &mut Dsv41ColdMoeGpu,
) -> Result<(), ModelError> {
    if cold.slot_used[gslot] {
        cold.h2d_ev[gslot].synchronize()?;
        cold.h2d_stream.wait_event(&cold.comp_ev[gslot])?;
    }
    let q_base = cold.hslot_base_addr(hslot);
    let total_bytes = layout.hdr_bytes + n_exps * layout.exp_bytes;
    assert!(total_bytes <= layout.slot_cap);
    let stg_slice = unsafe { std::slice::from_raw_parts(q_base as *const u8, total_bytes) };
    unsafe {
        cold.h2d_stream.copy_htod_raw(layout.slot_addrs[gslot] as *mut u8, stg_slice)?;
    }
    cold.h2d_ev[gslot].record(&cold.h2d_stream)?;
    cold.hslot_h2d_ev[hslot].record(&cold.h2d_stream)?;
    cold.slot_used[gslot] = true;
    cold.hslot_used[hslot] = true;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_cold_moe_chunk_subchunks(
    k: &HipKernels,
    stream: &HipStream,
    cold_moe: &mut Dsv41ColdMoeGpu,
    layout: &Dsv41ColdMoeChunkLayout,
    cpu_moe: &Dsv41CpuMoeRef,
    cptrs: &Dsv41ColdMoePtrs,
    sub_chunks: &[Dsv41ColdSubChunk<'_>],
    hp: &DeepSeekV41HyperParams,
    swiglu_limit: f32,
    chunk: &[usize],
    gslot: usize,
) -> Result<(), ModelError> {
    let n_embd = N_EMBD as i32;
    let n_ff = hp.n_ff_exp as i32;
    let top_k = hp.n_expert_used as i32;
    let n_exp = hp.n_expert as i32;
    let g_eb = layout.g_eb;
    let u_eb = layout.u_eb;
    let exp_bytes = layout.exp_bytes;
    let hdr_bytes = layout.hdr_bytes;
    let max_buckets = chunk.len() as u32;

    stream.wait_event(&cold_moe.h2d_ev[gslot])?;
    let base_dev = layout.slot_addrs[gslot] as *const u8;
    let e2s_ptr = base_dev as *const i32;
    let g_ptr = unsafe { base_dev.add(hdr_bytes) };
    let u_ptr = unsafe { g_ptr.add(g_eb) };
    let d_ptr = unsafe { u_ptr.add(u_eb) };

    for sc in sub_chunks {
        if sc.nt == 0 {
            continue;
        }
        let (min_f, max_f) = if let Some(freqs) = sc.miss_freq {
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for &ex in chunk {
                let f = freqs[ex] as usize;
                if f > 0 {
                    lo = lo.min(f);
                    hi = hi.max(f);
                }
            }
            if hi == 0 {
                continue;
            }
            (lo, hi)
        } else {
            (1usize, sc.nt)
        };

        let topk_len = (sc.nt * hp.n_expert_used) as i32;
        k.moe_build_buckets(
            stream,
            sc.top_idx,
            e2s_ptr,
            cptrs.act_slots,
            cptrs.bkt_offs,
            cptrs.bkt_assigns,
            cptrs.d_n_act,
            cptrs.d_miss,
            topk_len,
            n_exp,
        )?;

        let (simt_max_m, wmma_min_m): (i32, i32) = if sc.nt > 128 { (4, 5) } else { (8, 9) };
        if max_f <= simt_max_m as usize {
            k.moe_gate_up_bucketed_clamped(
                stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, i32::MAX, swiglu_limit,
            )?;
            k.moe_down_bucketed_atomic(
                stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.top_wts, cptrs.work0, sc.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, i32::MAX,
            )?;
        } else if min_f >= wmma_min_m as usize {
            k.moe_wmma_gate_up_bucketed_clamped(
                stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, 1, (max_f as u32).max(1), swiglu_limit,
            )?;
            k.moe_wmma_down_bucketed_atomic(
                stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.top_wts, cptrs.work0, sc.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, 1, (max_f as u32).max(1),
            )?;
        } else {
            k.moe_gate_up_bucketed_clamped(
                stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, simt_max_m, swiglu_limit,
            )?;
            k.moe_wmma_gate_up_bucketed_clamped(
                stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, wmma_min_m, (max_f as u32).max(1), swiglu_limit,
            )?;
            k.moe_down_bucketed_atomic(
                stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.top_wts, cptrs.work0, sc.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, simt_max_m,
            )?;
            k.moe_wmma_down_bucketed_atomic(
                stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
                sc.top_wts, cptrs.work0, sc.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, wmma_min_m, (max_f as u32).max(1),
            )?;
        }
    }
    cold_moe.comp_ev[gslot].record(stream)?;
    Ok(())
}

fn start_lookahead_for_next_layer(
    next_il: usize,
    hslot: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    hp: &DeepSeekV41HyperParams,
) -> Result<(), ModelError> {
    if cold_moe.lookahead.is_some() {
        return Ok(());
    }
    let Some((next_cpu_moe, next_exps_all)) = cold_moe
        .cold_lookahead
        .get(next_il)
        .and_then(|o| o.as_ref())
        .map(|info| (info.cpu_moe, info.exps.clone()))
    else {
        return Ok(());
    };
    let next_layout = Dsv41ColdMoeChunkLayout::build(cold_moe, &next_cpu_moe, hp);
    let take_n = next_exps_all.len().min(next_layout.layer_batch_exps);
    if take_n == 0 {
        return Ok(());
    }
    let exps = next_exps_all[..take_n].to_vec();
    let started =
        start_cold_moe_nvme(next_il, &next_layout, &exps, hslot, cold_moe, &next_cpu_moe)?;
    cold_moe.lookahead = Some(Dsv41ColdLookahead {
        layer: next_il,
        hslot,
        exps,
        layout: next_layout,
        warm_items: started.warm_items,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_cold_moe_layer(
    k: &HipKernels,
    stream: &HipStream,
    il: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cptrs: &Dsv41ColdMoePtrs,
    cpu_pool: &PinnedPool,
    hp: &DeepSeekV41HyperParams,
    missed: &[usize],
    miss_freq: &[u16; 512],
    exp_to_slot_host: &[i32],
    sub_chunks: &[Dsv41ColdSubChunk<'_>],
    swiglu_limit: f32,
    allow_lookahead: bool,
) -> Result<Dsv41PreparedColdLayer, ModelError> {
    let mut la_chunk = None;
    let mut la_handled = [false; 512];
    if let Some(la) = cold_moe.lookahead.take() {
        cold_moe.direct_io.wait_batch()?;
        if la.layer == il {
            let mut has_hit = false;
            for &ex in &la.exps {
                if miss_freq[ex] > 0 && exp_to_slot_host[ex] < 0 {
                    la_handled[ex] = true;
                    has_hit = true;
                }
            }
            if has_hit {
                if !la.warm_items.is_empty() {
                    let hit_warm: Vec<(usize, usize)> = la
                        .warm_items
                        .iter()
                        .copied()
                        .filter(|&(_, ex)| miss_freq[ex] > 0 && exp_to_slot_host[ex] < 0)
                        .collect();
                    pack_warm_items(
                        il,
                        la.hslot,
                        &hit_warm,
                        &la.layout,
                        cold_moe,
                        cpu_moe,
                        Some(cpu_pool),
                    );
                }
                fill_hslot_e2s(la.hslot, &la.layout, cold_moe, &la.exps, Some(miss_freq));
                la_chunk = Some(la);
            }
        }
    }

    let mut ddr_warm_missed = Vec::with_capacity(missed.len());
    let mut tc_warm_missed = Vec::with_capacity(36);
    let mut tail_missed = Vec::with_capacity(missed.len());
    for &ex in missed {
        if la_handled[ex] {
            continue;
        }
        if cpu_moe.is_ddr_warm(ex) {
            ddr_warm_missed.push(ex);
        } else if cold_moe
            .tail_cache
            .as_ref()
            .and_then(|tc| tc.peek_slot(il, ex))
            .is_some()
        {
            tc_warm_missed.push(ex);
        } else {
            tail_missed.push(ex);
        }
    }
    ddr_warm_missed.sort_by(|&a, &b| miss_freq[b].cmp(&miss_freq[a]).then_with(|| a.cmp(&b)));
    tc_warm_missed.sort_by(|&a, &b| miss_freq[b].cmp(&miss_freq[a]).then_with(|| a.cmp(&b)));
    tail_missed.sort_unstable();
    let total_missed = ddr_warm_missed.len() + tc_warm_missed.len() + tail_missed.len();
    let sub_total_nt: usize = sub_chunks.iter().map(|s| s.nt).sum();
    let est_io_us =
        tail_missed.len() * 1100 + (ddr_warm_missed.len() + tc_warm_missed.len()) * 280;
    // On slabs (`sub_total_nt > 384`), keeping `cpu_exps` empty unlocks 8-core parallel
    // `pack_warm_items` (`Some(&cpu_pool)`) + R9700 `64x64` BF16 WMMA instead of forcing
    // single-core `memcpy` on Core 0. On `17..=384` short/medium prefills, multi-token Zen 4
    // VNNI (`320 + 55*f` us) overlaps NVMe `O_DIRECT` + PCIe H2D.
    let cpu_budget_us = if sub_total_nt <= 384 {
        ((est_io_us * 65 / 100).saturating_sub(350)).min(28_000)
    } else {
        0
    };
    let max_cpu_exps = if tail_missed.is_empty() {
        (ddr_warm_missed.len() / 2).min(56)
    } else {
        ddr_warm_missed.len().min(56)
    };
    let mut cpu_exps: Vec<usize> = Vec::new();
    if total_missed > 10 && cpu_budget_us > 0 && !ddr_warm_missed.is_empty() {
        let mut used_cpu_us = 0usize;
        while cpu_exps.len() < max_cpu_exps
            && let Some(&cand_ex) = ddr_warm_missed.last()
        {
            let f = (miss_freq[cand_ex] as usize).max(1);
            let exp_cost_us = 320 + 55 * f;
            if used_cpu_us + exp_cost_us > cpu_budget_us {
                break;
            }
            used_cpu_us += exp_cost_us;
            cpu_exps.push(ddr_warm_missed.pop().unwrap());
        }
    }
    let mut warm_missed = ddr_warm_missed;
    warm_missed.extend_from_slice(&tc_warm_missed);
    warm_missed.sort_by(|&a, &b| miss_freq[b].cmp(&miss_freq[a]).then_with(|| a.cmp(&b)));
    let mut is_cpu_exp = [false; 512];
    for &ex in &cpu_exps {
        is_cpu_exp[ex] = true;
    }

    let layout = Dsv41ColdMoeChunkLayout::build(cold_moe, cpu_moe, hp);
    let b_cap = layout.layer_batch_exps.max(1);
    let (gpu_stream_exps, pre_prime) = pack_striped_gpu_stream_exps(
        il,
        b_cap,
        la_chunk.is_some(),
        &warm_missed,
        &tail_missed,
        cold_moe.sidecar.as_ref(),
        cpu_moe,
    );
    let chunks: Vec<&[usize]> = gpu_stream_exps.chunks(b_cap).collect();

    let mut next_hslot = if let Some(ref la) = la_chunk {
        (la.hslot + 1) % COLD_HOST_SLOTS
    } else {
        0
    };
    let mut next_gslot = 0usize;
    let mut pending: Option<(usize, StartedColdChunk)> = None;

    if let Some(la) = la_chunk {
        if !chunks.is_empty() {
            let started = start_cold_moe_nvme(il, &layout, chunks[0], next_hslot, cold_moe, cpu_moe)?;
            pending = Some((0, started));
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        } else if allow_lookahead && il + 1 < hp.n_layer {
            start_lookahead_for_next_layer(il + 1, next_hslot, cold_moe, hp)?;
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        }
        upload_hslot_to_gslot(&la.layout, la.exps.len(), la.hslot, next_gslot, cold_moe)?;
        enqueue_cold_moe_chunk_subchunks(
            k,
            stream,
            cold_moe,
            &la.layout,
            cpu_moe,
            cptrs,
            sub_chunks,
            hp,
            swiglu_limit,
            &la.exps,
            next_gslot,
        )?;
        next_gslot ^= 1;
    } else {
        let eff_pre = chunks.len().min(pre_prime);
        for chunk in chunks.iter().take(eff_pre) {
            if cold_moe.hslot_used[next_hslot] {
                cold_moe.hslot_h2d_ev[next_hslot].synchronize()?;
            }
            fill_hslot_e2s(next_hslot, &layout, cold_moe, chunk, None);
            let warm_items: Vec<(usize, usize)> = chunk.iter().copied().enumerate().collect();
            pack_warm_items(il, next_hslot, &warm_items, &layout, cold_moe, cpu_moe, Some(cpu_pool));
            upload_hslot_to_gslot(&layout, chunk.len(), next_hslot, next_gslot, cold_moe)?;
            enqueue_cold_moe_chunk_subchunks(
                k,
                stream,
                cold_moe,
                &layout,
                cpu_moe,
                cptrs,
                sub_chunks,
                hp,
                swiglu_limit,
                chunk,
                next_gslot,
            )?;
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
            next_gslot ^= 1;
        }
        if eff_pre < chunks.len() {
            let started = start_cold_moe_nvme(il, &layout, chunks[eff_pre], next_hslot, cold_moe, cpu_moe)?;
            pending = Some((eff_pre, started));
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        } else if allow_lookahead && il + 1 < hp.n_layer {
            start_lookahead_for_next_layer(il + 1, next_hslot, cold_moe, hp)?;
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        }
    }

    Ok(Dsv41PreparedColdLayer {
        layout,
        gpu_stream_exps,
        is_cpu_exp,
        has_cpu_exps: !cpu_exps.is_empty(),
        pending,
        next_hslot,
        next_gslot,
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_cold_moe_layer(
    k: &HipKernels,
    stream: &HipStream,
    il: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cptrs: &Dsv41ColdMoePtrs,
    hp: &DeepSeekV41HyperParams,
    sub_chunks: &[Dsv41ColdSubChunk<'_>],
    swiglu_limit: f32,
    allow_lookahead: bool,
    opt_cpu_pool: Option<&PinnedPool>,
    prep: &Dsv41PreparedColdLayer,
) -> Result<(), ModelError> {
    let chunks: Vec<&[usize]> = prep.gpu_stream_exps.chunks(prep.layout.layer_batch_exps).collect();
    let mut next_hslot = prep.next_hslot;
    let mut next_gslot = prep.next_gslot;
    let mut pending = prep.pending.as_ref().map(|(ci, s)| {
        (
            *ci,
            StartedColdChunk {
                hslot: s.hslot,
                n_exps: s.n_exps,
                warm_items: s.warm_items.clone(),
            },
        )
    });

    while let Some((ci, started)) = pending.take() {
        pack_warm_items(
            il,
            started.hslot,
            &started.warm_items,
            &prep.layout,
            cold_moe,
            cpu_moe,
            opt_cpu_pool,
        );
        cold_moe.direct_io.wait_batch()?;

        if ci + 1 < chunks.len() {
            let nxt = start_cold_moe_nvme(
                il,
                &prep.layout,
                chunks[ci + 1],
                next_hslot,
                cold_moe,
                cpu_moe,
            )?;
            pending = Some((ci + 1, nxt));
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        } else if allow_lookahead && il + 1 < hp.n_layer {
            start_lookahead_for_next_layer(il + 1, next_hslot, cold_moe, hp)?;
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        }

        upload_hslot_to_gslot(&prep.layout, started.n_exps, started.hslot, next_gslot, cold_moe)?;
        enqueue_cold_moe_chunk_subchunks(
            k,
            stream,
            cold_moe,
            &prep.layout,
            cpu_moe,
            cptrs,
            sub_chunks,
            hp,
            swiglu_limit,
            chunks[ci],
            next_gslot,
        )?;
        next_gslot ^= 1;
    }

    if allow_lookahead && il + 1 < hp.n_layer && cold_moe.lookahead.is_none() {
        start_lookahead_for_next_layer(il + 1, next_hslot, cold_moe, hp)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_cold_moe_chunks(
    k: &HipKernels,
    stream: &HipStream,
    il: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    layout: &Dsv41ColdMoeChunkLayout,
    cpu_moe: &Dsv41CpuMoeRef,
    cptrs: &Dsv41ColdMoePtrs,
    cpu_pool: Option<&PinnedPool>,
    hp: &DeepSeekV41HyperParams,
    nt: usize,
    swiglu_limit: f32,
    missed_experts: &[usize],
    miss_freq: Option<&[u16; 512]>,
) -> Result<(), ModelError> {
    if missed_experts.is_empty() {
        return Ok(());
    }
    let chunks: Vec<&[usize]> = missed_experts.chunks(layout.layer_batch_exps).collect();
    let sub_chunks = [Dsv41ColdSubChunk {
        nt,
        top_idx: cptrs.top_idx,
        cur_norm: cptrs.cur_norm,
        top_wts: cptrs.top_wts,
        sub_out: cptrs.sub_out,
        miss_freq,
    }];
    let mut next_hslot = 0usize;
    let mut next_gslot = 0usize;
    let mut pending = Some((
        0usize,
        start_cold_moe_nvme(il, layout, chunks[0], next_hslot, cold_moe, cpu_moe)?,
    ));
    next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;

    while let Some((ci, started)) = pending.take() {
        pack_warm_items(il, started.hslot, &started.warm_items, layout, cold_moe, cpu_moe, cpu_pool);
        cold_moe.direct_io.wait_batch()?;
        if ci + 1 < chunks.len() {
            let nxt = start_cold_moe_nvme(il, layout, chunks[ci + 1], next_hslot, cold_moe, cpu_moe)?;
            pending = Some((ci + 1, nxt));
            next_hslot = (next_hslot + 1) % COLD_HOST_SLOTS;
        }
        upload_hslot_to_gslot(layout, started.n_exps, started.hslot, next_gslot, cold_moe)?;
        enqueue_cold_moe_chunk_subchunks(
            k,
            stream,
            cold_moe,
            layout,
            cpu_moe,
            cptrs,
            &sub_chunks,
            hp,
            swiglu_limit,
            chunks[ci],
            next_gslot,
        )?;
        next_gslot ^= 1;
    }
    Ok(())
}

#[inline]
fn advise_dontneed_interior_4k(ptr_addr: usize, len: usize) {
    let start = (ptr_addr + 4095) & !4095usize;
    let end = (ptr_addr + len) & !4095usize;
    if end > start {
        unsafe {
            let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
        }
    }
}

struct PrestagedRegimeB {
    tc_stamp: u32,
    fetching_mask: [u64; 8],
    has_nvme_io: bool,
    pci_exps: Vec<(usize, Option<usize>, bool)>,
    pci_ring: usize,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_cold_expert_read_jobs(
    il: usize,
    ex: usize,
    dst_ptr: usize,
    exp_bytes_4k: usize,
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    gu_stride: usize,
    cpu_moe: &Dsv41CpuMoeRef,
    sidecar: Option<&Dsv41ColdSidecar>,
    q0_jobs: &mut Vec<DirectReadJob>,
    q1_jobs: &mut Vec<DirectReadJob>,
) {
    let used_sidecar = if let Some(sc) = sidecar {
        let ent = sc.get(il, ex);
        if ent.is_present() && (ent.len_4k as usize) * 4096 == exp_bytes_4k {
            let job = DirectReadJob {
                source: DirectReadSource::SidecarStripe(ent.stripe),
                abs_off: ent.abs_off_bytes(),
                dst_addr: dst_ptr,
                len: exp_bytes_4k,
            };
            if ent.stripe == 1 {
                q1_jobs.push(job);
            } else {
                q0_jobs.push(job);
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !used_sidecar {
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
            abs_off: cpu_moe.gate_abs_off + ex * g_eb,
            dst_addr: dst_ptr,
            len: g_eb,
        });
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
            abs_off: cpu_moe.up_abs_off + ex * u_eb,
            dst_addr: dst_ptr + g_eb,
            len: u_eb,
        });
        q0_jobs.push(DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
            abs_off: cpu_moe.down_abs_off + ex * d_eb,
            dst_addr: dst_ptr + gu_stride,
            len: d_eb,
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_cold_expert_read_jobs_buf(
    il: usize,
    ex: usize,
    dst_ptr: usize,
    exp_bytes_4k: usize,
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    gu_stride: usize,
    cpu_moe: &Dsv41CpuMoeRef,
    sidecar: Option<&Dsv41ColdSidecar>,
    q0_buf: &mut [DirectReadJob],
    n_q0: &mut usize,
    q1_buf: &mut [DirectReadJob],
    n_q1: &mut usize,
) {
    let used_sidecar = if let Some(sc) = sidecar {
        let ent = sc.get(il, ex);
        if ent.is_present() && (ent.len_4k as usize) * 4096 == exp_bytes_4k {
            let job = DirectReadJob {
                source: DirectReadSource::SidecarStripe(ent.stripe),
                abs_off: ent.abs_off_bytes(),
                dst_addr: dst_ptr,
                len: exp_bytes_4k,
            };
            if ent.stripe == 1 {
                if *n_q1 < q1_buf.len() {
                    q1_buf[*n_q1] = job;
                    *n_q1 += 1;
                    true
                } else {
                    false
                }
            } else if *n_q0 < q0_buf.len() {
                q0_buf[*n_q0] = job;
                *n_q0 += 1;
                true
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    if !used_sidecar && *n_q0 + 3 <= q0_buf.len() {
        q0_buf[*n_q0] = DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
            abs_off: cpu_moe.gate_abs_off + ex * g_eb,
            dst_addr: dst_ptr,
            len: g_eb,
        };
        q0_buf[*n_q0 + 1] = DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
            abs_off: cpu_moe.up_abs_off + ex * u_eb,
            dst_addr: dst_ptr + g_eb,
            len: u_eb,
        };
        q0_buf[*n_q0 + 2] = DirectReadJob {
            source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
            abs_off: cpu_moe.down_abs_off + ex * d_eb,
            dst_addr: dst_ptr + gu_stride,
            len: d_eb,
        };
        *n_q0 += 3;
    }
}

#[inline]
fn dsv41_nvme_tail_skip_w() -> f32 {
    static SKIP_W: OnceLock<f32> = OnceLock::new();
    *SKIP_W.get_or_init(|| {
        std::env::var("AIRIG_NVME_TAIL_SKIP_W")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(0.0, 0.25))
            .unwrap_or(0.0)
    })
}

fn sort_and_start_cold_read_batch_slices(
    direct_io: &Dsv41DirectIoPool,
    q0_jobs: &mut [DirectReadJob],
    q1_jobs: &mut [DirectReadJob],
) -> Result<(), ModelError> {
    q0_jobs.sort_unstable_by_key(|j| {
        (
            match j.source {
                DirectReadSource::GgufShard(s) => s,
                DirectReadSource::SidecarStripe(_) => usize::MAX,
            },
            j.abs_off,
        )
    });
    q1_jobs.sort_unstable_by_key(|j| j.abs_off);
    if airig_trace::trace_enabled() {
        let b0: u64 = q0_jobs.iter().map(|j| j.len as u64).sum();
        let b1: u64 = q1_jobs.iter().map(|j| j.len as u64).sum();
        airig_trace::with_active_collector(|c| {
            if let Some(il) = c.cur_layer
                && (il as usize) < c.layers.len()
            {
                c.layers[il as usize].nvme0_bytes += b0;
                c.layers[il as usize].nvme1_bytes += b1;
            }
        });
    }
    direct_io.start_batch_slices(q0_jobs, q1_jobs)
}

fn sort_and_append_cold_read_batch_slices(
    direct_io: &Dsv41DirectIoPool,
    q0_jobs: &mut [DirectReadJob],
    q1_jobs: &mut [DirectReadJob],
) -> Result<bool, ModelError> {
    q0_jobs.sort_unstable_by_key(|j| {
        (
            match j.source {
                DirectReadSource::GgufShard(s) => s,
                DirectReadSource::SidecarStripe(_) => usize::MAX,
            },
            j.abs_off,
        )
    });
    q1_jobs.sort_unstable_by_key(|j| j.abs_off);
    let ok = direct_io.try_append_uring_slices(q0_jobs, q1_jobs)?;
    if ok && airig_trace::trace_enabled() {
        let b0: u64 = q0_jobs.iter().map(|j| j.len as u64).sum();
        let b1: u64 = q1_jobs.iter().map(|j| j.len as u64).sum();
        airig_trace::with_active_collector(|c| {
            if let Some(il) = c.cur_layer
                && (il as usize) < c.layers.len()
            {
                c.layers[il as usize].nvme0_bytes += b0;
                c.layers[il as usize].nvme1_bytes += b1;
            }
        });
    }
    Ok(ok)
}

fn sort_and_start_cold_read_batch(
    direct_io: &mut Dsv41DirectIoPool,
    mut q0_jobs: Vec<DirectReadJob>,
    mut q1_jobs: Vec<DirectReadJob>,
) -> Result<(), ModelError> {
    sort_and_start_cold_read_batch_slices(direct_io, &mut q0_jobs, &mut q1_jobs)
}

struct PciStageCtx<'a> {
    bufs: &'a mut Vec<DeviceBuffer<u8>>,
    staging_aligned_base: usize,
    slot_cap_bytes: usize,
    hdr_bytes: usize,
    h2d_stream: &'a HipStream,
    h2d_gu_ev: &'a [HipEvent],
    h2d_ev: &'a [HipEvent],
    comp_ev: &'a [HipEvent],
    promo_war_ev: &'a [HipEvent],
    slot_used: &'a mut [bool; COLD_MOE_SLOTS],
    hslot_h2d_ev: &'a [HipEvent],
    hslot_used: &'a mut [bool; COLD_HOST_SLOTS],
    rb_e2s_host: &'a mut PinnedHostBuffer<i32>,
    rb_gm_e2s_host: &'a mut PinnedHostBuffer<i32>,
    rb_comb_e2s_host: &'a mut PinnedHostBuffer<i32>,
    rb_hdr_ev: &'a [HipEvent; REGIME_B_HDR_RING],
    rb_gm_ev: &'a [HipEvent; REGIME_B_HDR_RING],
    rb_hdr_used: &'a mut [bool; REGIME_B_HDR_RING],
    rb_gm_used: &'a mut [bool; REGIME_B_HDR_RING],
    rb_ring_cursor: &'a mut usize,
    tail_layer_base_addr: usize,
    tail_layer_stride: usize,
    slot_idx: usize,
}

struct PciGpuScratch<'a> {
    top_idx: &'a DeviceBuffer<i32>,
    top_wts: &'a DeviceBuffer<f32>,
    cur_norm: &'a DeviceBuffer<f32>,
    act_slots: &'a mut DeviceBuffer<i32>,
    bkt_offs: &'a mut DeviceBuffer<i32>,
    bkt_assigns: &'a mut DeviceBuffer<i32>,
    d_n_act: &'a mut DeviceBuffer<i32>,
    d_miss: &'a mut DeviceBuffer<i32>,
    work0: &'a mut DeviceBuffer<f32>,
    work1: &'a mut DeviceBuffer<f32>,
    moe_out_tmp: &'a mut DeviceBuffer<f32>,
    sub_out: &'a mut DeviceBuffer<f32>,
    sub_out_off: usize,
}

/// Pipelined 2-stage Regime B PCIe H2D + GPU MoE compute + async `h2d_stream` ClassLRU promotion.
/// Stage 1 copies zero-copy `gate+up` + NT-stages DDR5 `gate+up`, records `h2d_gu_ev`, and
/// IMMEDIATELY launches GPU `moe_build_buckets` + `moe_gate_up_bucketed_clamped` BEFORE a single
/// byte of `down` is staged. Stage 2 then pipelines `down` H2D + GPU `moe_down` + async promotion.
#[allow(clippy::too_many_arguments)]
fn enqueue_regime_b_pci_and_compute_pipelined(
    k: &HipKernels,
    stream: &HipStream,
    mut trace_ring: Option<&mut Dsv41GpuTraceRing>,
    il: usize,
    gm: &mut Dsv41GpuMoeWeights,
    pci: &mut PciStageCtx<'_>,
    cpu_moe: &Dsv41CpuMoeRef,
    stage_pool: &PinnedPool,
    stage_tiles: usize,
    gpu_sc: &mut PciGpuScratch<'_>,
    hp: &DeepSeekV41HyperParams,
    gpu_pci_exps: &[(usize, Option<usize>, bool, Option<usize>)],
    tok_hits: &[u8; 512],
    nt: usize,
    stamp: u32,
    clamp_exp: f32,
) -> Result<(u64, u64), ModelError> {
    let pci_t0 = airig_trace::mono_now_ns();
    let b = gpu_pci_exps.len();
    let g_eb = gm.gate_exp_stride;
    let u_eb = gm.up_exp_stride;
    let d_eb = gm.down_exp_stride;
    let gu_stride = g_eb + u_eb;
    let raw_eb = gu_stride + d_eb;
    let gslot = pci.slot_idx % COLD_MOE_SLOTS;
    let hdr_bytes = pci.hdr_bytes;
    let gu_plane_bytes = b * gu_stride;
    let d_off_base = hdr_bytes + gu_plane_bytes;
    let topk_len = nt * hp.n_expert_used;
    let cur_len = nt * N_EMBD;
    debug_assert!(d_off_base + b * d_eb <= pci.slot_cap_bytes);

    let ring = *pci.rb_ring_cursor % REGIME_B_HDR_RING;
    *pci.rb_ring_cursor = pci.rb_ring_cursor.wrapping_add(1);
    if pci.rb_hdr_used[ring] {
        pci.rb_hdr_ev[ring].synchronize()?;
        pci.rb_hdr_used[ring] = false;
    }
    let ring_stride = hp.n_expert.max(512);
    {
        let e2s_h = &mut pci.rb_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        e2s_h.fill(-1);
        for (slot_i, &(ex, _, _, _)) in gpu_pci_exps.iter().enumerate() {
            if ex < e2s_h.len() {
                e2s_h[ex] = slot_i as i32;
            }
        }
    }

    let g_slice = cpu_moe.gate_slice();
    let u_slice = cpu_moe.up_slice();
    let d_slice = cpu_moe.down_slice();

    let need_staging = gpu_pci_exps.iter().any(|x| !x.2);
    let hslot = pci.slot_idx % COLD_HOST_SLOTS;
    let hslot_base = pci.staging_aligned_base + hslot * pci.slot_cap_bytes;

    if pci.slot_used[gslot] {
        pci.h2d_stream.wait_event(&pci.comp_ev[gslot])?;
    }
    let dev_base = pci.bufs[gslot].as_mut_ptr();
    {
        let e2s_bytes = unsafe {
            std::slice::from_raw_parts(
                pci.rb_e2s_host.as_slice()[ring * ring_stride..].as_ptr() as *const u8,
                hp.n_expert * std::mem::size_of::<i32>(),
            )
        };
        unsafe {
            pci.h2d_stream.copy_htod_raw(dev_base, e2s_bytes)?;
        }
    }

    // Stage 1a: Enqueue all zero-copy `gate+up` copies onto `h2d_stream` at t=0.
    for (slot_i, &(ex, ts, is_zc, _)) in gpu_pci_exps.iter().enumerate() {
        if !is_zc {
            continue;
        }
        let dst_gu = unsafe { dev_base.add(hdr_bytes + slot_i * gu_stride) };
        if let Some(tslot) = ts
            && pci.tail_layer_base_addr != 0
        {
            let src_gu = unsafe {
                std::slice::from_raw_parts(
                    (pci.tail_layer_base_addr + tslot * pci.tail_layer_stride) as *const u8,
                    gu_stride,
                )
            };
            unsafe {
                pci.h2d_stream.copy_htod_raw(dst_gu, src_gu)?;
            }
        } else {
            unsafe {
                pci.h2d_stream
                    .copy_htod_raw(dst_gu, &g_slice[ex * g_eb..(ex + 1) * g_eb])?;
                pci.h2d_stream
                    .copy_htod_raw(dst_gu.add(g_eb), &u_slice[ex * u_eb..(ex + 1) * u_eb])?;
            }
        }
    }

    // Stage 1b: Pipeline per-expert AVX-512 NT staging for `gate+up` -> immediate `h2d_stream` kick.
    if need_staging {
        if pci.hslot_used[hslot] {
            pci.hslot_h2d_ev[hslot].synchronize()?;
            pci.hslot_used[hslot] = false;
        }
        let n_tiles = stage_tiles.max(1);
        for (slot_i, &(ex, ts, is_zc, _)) in gpu_pci_exps.iter().enumerate() {
            if is_zc {
                continue;
            }
            let stg_exp_base = hslot_base + slot_i * raw_eb;
            if let Some(tslot) = ts
                && pci.tail_layer_base_addr != 0
            {
                let src_base = pci.tail_layer_base_addr + tslot * pci.tail_layer_stride;
                if n_tiles == 1 {
                    unsafe {
                        copy_bytes_nt(src_base as *const u8, stg_exp_base as *mut u8, gu_stride);
                    }
                } else {
                    let tile_b = gu_stride.div_ceil(n_tiles);
                    stage_pool.dispatch(n_tiles, |ti| {
                        let off = ti * tile_b;
                        if off < gu_stride {
                            let len = (gu_stride - off).min(tile_b);
                            unsafe {
                                copy_bytes_nt(
                                    (src_base + off) as *const u8,
                                    (stg_exp_base + off) as *mut u8,
                                    len,
                                );
                            }
                        }
                    });
                }
            } else {
                let g_src = g_slice.as_ptr() as usize + ex * g_eb;
                let u_src = u_slice.as_ptr() as usize + ex * u_eb;
                if n_tiles == 1 {
                    unsafe {
                        copy_bytes_nt(g_src as *const u8, stg_exp_base as *mut u8, g_eb);
                        copy_bytes_nt(
                            u_src as *const u8,
                            (stg_exp_base + g_eb) as *mut u8,
                            u_eb,
                        );
                    }
                } else {
                    let g_tile = g_eb.div_ceil(n_tiles);
                    let u_tile = u_eb.div_ceil(n_tiles);
                    stage_pool.dispatch(n_tiles, |ti| {
                        let g_off = ti * g_tile;
                        if g_off < g_eb {
                            let len = (g_eb - g_off).min(g_tile);
                            unsafe {
                                copy_bytes_nt(
                                    (g_src + g_off) as *const u8,
                                    (stg_exp_base + g_off) as *mut u8,
                                    len,
                                );
                            }
                        }
                        let u_off = ti * u_tile;
                        if u_off < u_eb {
                            let len = (u_eb - u_off).min(u_tile);
                            unsafe {
                                copy_bytes_nt(
                                    (u_src + u_off) as *const u8,
                                    (stg_exp_base + g_eb + u_off) as *mut u8,
                                    len,
                                );
                            }
                        }
                    });
                }
            }
            let dst_gu = unsafe { dev_base.add(hdr_bytes + slot_i * gu_stride) };
            let src_gu = unsafe { std::slice::from_raw_parts(stg_exp_base as *const u8, gu_stride) };
            unsafe {
                pci.h2d_stream.copy_htod_raw(dst_gu, src_gu)?;
            }
        }
    }
    pci.h2d_gu_ev[gslot].record(pci.h2d_stream)?;

    // Stage 1c: IMMEDIATELY launch GPU `moe_build_buckets` + `moe_gate_up_bucketed_clamped`
    //           BEFORE staging a single byte of `down`!
    let e2s_dev = dev_base as *const i32;
    let g_dev = unsafe { dev_base.add(hdr_bytes) as *const u8 };
    let u_dev = unsafe { g_dev.add(g_eb) };
    let d_dev = unsafe { dev_base.add(d_off_base) as *const u8 };
    let shexp_o = unsafe { gpu_sc.work1.as_mut_ptr().add(2 * nt * hp.n_ff_exp) };
    let has_promo = gpu_pci_exps.iter().any(|x| x.3.is_some());
    if has_promo {
        pci.promo_war_ev[gslot].record(stream)?;
    }

    stream.wait_event(&pci.h2d_gu_ev[gslot])?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_start.len()
    {
        tr.ev_moe_pci_start[il].record(stream)?;
    }
    k.moe_build_buckets(
        stream,
        gpu_sc.top_idx.as_ptr(),
        e2s_dev,
        gpu_sc.act_slots.as_mut_ptr(),
        gpu_sc.bkt_offs.as_mut_ptr(),
        gpu_sc.bkt_assigns.as_mut_ptr(),
        gpu_sc.d_n_act.as_mut_ptr(),
        gpu_sc.d_miss.as_mut_ptr(),
        topk_len as i32,
        hp.n_expert as i32,
    )?;
    k.moe_gate_up_bucketed_clamped(
        stream,
        g_dev,
        gu_stride,
        u_dev,
        gu_stride,
        gpu_sc.act_slots.as_ptr(),
        gpu_sc.bkt_offs.as_ptr(),
        gpu_sc.bkt_assigns.as_ptr(),
        gpu_sc.d_n_act.as_ptr(),
        gpu_sc.cur_norm.as_ptr(),
        gpu_sc.work0.as_mut_ptr(),
        N_EMBD as i32,
        hp.n_ff_exp as i32,
        hp.n_expert_used as i32,
        cpu_moe.qt_gate,
        cpu_moe.qt_up,
        b as u32,
        i32::MAX,
        clamp_exp,
    )?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_gu_end.len()
    {
        tr.ev_moe_pci_gu_end[il].record(stream)?;
    }

    // Stage 2a: Enqueue zero-copy `down` + pipeline staged `down` NT copies while GPU computes `gate+up`.
    for (slot_i, &(ex, ts, is_zc, _)) in gpu_pci_exps.iter().enumerate() {
        if !is_zc {
            continue;
        }
        let dst_d = unsafe { dev_base.add(d_off_base + slot_i * d_eb) };
        if let Some(tslot) = ts
            && pci.tail_layer_base_addr != 0
        {
            let src_d = unsafe {
                std::slice::from_raw_parts(
                    (pci.tail_layer_base_addr + tslot * pci.tail_layer_stride + gu_stride)
                        as *const u8,
                    d_eb,
                )
            };
            unsafe {
                pci.h2d_stream.copy_htod_raw(dst_d, src_d)?;
            }
        } else {
            unsafe {
                pci.h2d_stream
                    .copy_htod_raw(dst_d, &d_slice[ex * d_eb..(ex + 1) * d_eb])?;
            }
        }
    }
    if need_staging {
        let n_tiles = stage_tiles.max(1);
        for (slot_i, &(ex, ts, is_zc, _)) in gpu_pci_exps.iter().enumerate() {
            if is_zc {
                continue;
            }
            let stg_d_base = hslot_base + slot_i * raw_eb + gu_stride;
            let d_src = if let Some(tslot) = ts
                && pci.tail_layer_base_addr != 0
            {
                pci.tail_layer_base_addr + tslot * pci.tail_layer_stride + gu_stride
            } else {
                d_slice.as_ptr() as usize + ex * d_eb
            };
            if n_tiles == 1 {
                unsafe {
                    copy_bytes_nt(d_src as *const u8, stg_d_base as *mut u8, d_eb);
                }
            } else {
                let d_tile = d_eb.div_ceil(n_tiles);
                stage_pool.dispatch(n_tiles, |ti| {
                    let d_off = ti * d_tile;
                    if d_off < d_eb {
                        let len = (d_eb - d_off).min(d_tile);
                        unsafe {
                            copy_bytes_nt(
                                (d_src + d_off) as *const u8,
                                (stg_d_base + d_off) as *mut u8,
                                len,
                            );
                        }
                    }
                });
            }
            let dst_d = unsafe { dev_base.add(d_off_base + slot_i * d_eb) };
            let src_d = unsafe { std::slice::from_raw_parts(stg_d_base as *const u8, d_eb) };
            unsafe {
                pci.h2d_stream.copy_htod_raw(dst_d, src_d)?;
            }
        }
    }
    pci.h2d_ev[gslot].record(pci.h2d_stream)?;
    pci.rb_hdr_ev[ring].record(pci.h2d_stream)?;
    pci.rb_hdr_used[ring] = true;
    if need_staging {
        pci.hslot_h2d_ev[hslot].record(pci.h2d_stream)?;
        pci.hslot_used[hslot] = true;
    }
    pci.slot_used[gslot] = true;
    let enq_ns = airig_trace::mono_now_ns().saturating_sub(pci_t0);

    // Stage 2b: GPU `moe_down_bucketed_write` + `moe_reduce_topk` + `k.add` + async `h2d_stream` promotion.
    stream.wait_event(&pci.h2d_ev[gslot])?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_dn_start.len()
    {
        tr.ev_moe_pci_dn_start[il].record(stream)?;
    }
    k.moe_down_bucketed_write(
        stream,
        d_dev,
        d_eb,
        gpu_sc.act_slots.as_ptr(),
        gpu_sc.bkt_offs.as_ptr(),
        gpu_sc.bkt_assigns.as_ptr(),
        gpu_sc.d_n_act.as_ptr(),
        gpu_sc.top_wts.as_ptr(),
        gpu_sc.work0.as_ptr(),
        gpu_sc.moe_out_tmp.as_mut_ptr(),
        N_EMBD as i32,
        hp.n_ff_exp as i32,
        cpu_moe.qt_down,
        b as u32,
    )?;
    k.moe_reduce_topk(
        stream,
        gpu_sc.moe_out_tmp.as_ptr(),
        gpu_sc.top_idx.as_ptr(),
        e2s_dev,
        shexp_o,
        N_EMBD as i32,
        hp.n_expert_used as i32,
        nt as u32,
    )?;
    let sub_out_ptr = unsafe { gpu_sc.sub_out.as_mut_ptr().add(gpu_sc.sub_out_off) };
    k.add(
        stream,
        sub_out_ptr as *const f32,
        shexp_o,
        sub_out_ptr,
        cur_len as i32,
    )?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_end.len()
    {
        tr.ev_moe_pci_end[il].record(stream)?;
        tr.has_moe_pci[il] = true;
        tr.has_moe_pci_split[il] = true;
        let pci_hits: u64 = gpu_pci_exps
            .iter()
            .map(|&(ex, _, _, _)| tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64)
            .sum();
        tr.moe_pci_gu_bytes[il] = (b * gu_stride) as u64;
        tr.moe_pci_gu_flops[il] = 2 * pci_hits * 2 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
        tr.moe_pci_bytes[il] = (b * raw_eb) as u64;
        tr.moe_pci_flops[il] = 2 * pci_hits * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
    }

    if has_promo {
        if pci.rb_gm_used[ring] {
            pci.rb_gm_ev[ring].synchronize()?;
            pci.rb_gm_used[ring] = false;
        }
        let promo_stream = pci.h2d_stream;
        promo_stream.wait_event(&pci.promo_war_ev[gslot])?;
        for (slot_i, &(ex, _, _, opt_vic)) in gpu_pci_exps.iter().enumerate() {
            let Some(victim) = opt_vic else {
                continue;
            };
            let old_ex = gm.slot_to_exp[victim] as usize;
            if old_ex < gm.exp_to_slot_host.len() {
                gm.exp_to_slot_host[old_ex] = -1;
                if dsv41_comb_is_bank_b(gm.combined_e2s_host[old_ex]) {
                    gm.combined_e2s_host[old_ex] = -1;
                }
            }
            gm.exp_to_slot_host[ex] = victim as i32;
            gm.combined_e2s_host[ex] = victim as i32;
            gm.slot_to_exp[victim] = ex as u16;
            gm.slot_stamp[victim] = stamp;

            gm.gate.buf.copy_slice_from_device(
                victim * g_eb,
                &pci.bufs[gslot],
                hdr_bytes + slot_i * gu_stride,
                g_eb,
                promo_stream,
            )?;
            gm.up.buf.copy_slice_from_device(
                victim * u_eb,
                &pci.bufs[gslot],
                hdr_bytes + slot_i * gu_stride + g_eb,
                u_eb,
                promo_stream,
            )?;
            gm.down.buf.copy_slice_from_device(
                victim * d_eb,
                &pci.bufs[gslot],
                d_off_base + slot_i * d_eb,
                d_eb,
                promo_stream,
            )?;
        }
        let gm_pinned = &mut pci.rb_gm_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        gm_pinned.copy_from_slice(&gm.exp_to_slot_host[..hp.n_expert]);
        gm.exp_to_slot
            .copy_chunk_from_host(0, gm_pinned, promo_stream)?;
        let comb_pinned = &mut pci.rb_comb_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        comb_pinned.copy_from_slice(&gm.combined_e2s_host[..hp.n_expert]);
        gm.combined_e2s
            .copy_chunk_from_host(0, comb_pinned, promo_stream)?;
        pci.rb_gm_ev[ring].record(promo_stream)?;
        pci.rb_gm_used[ring] = true;
        if let Some(ref ev) = gm.promo_done_ev {
            ev.record(promo_stream)?;
            gm.promo_pending.store(true, Ordering::Release);
        }
    }

    pci.comp_ev[gslot].record(stream)?;
    Ok((pci_t0, enq_ns))
}

#[allow(clippy::too_many_arguments)]
fn enqueue_regime_b_pci_h2d(
    il: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cpu_pool: &PinnedPool,
    hp: &DeepSeekV41HyperParams,
    pci_exps: &[(usize, Option<usize>, bool)],
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    record_fallback_comp_ev: bool,
) -> Result<usize, ModelError> {
    let b = pci_exps.len();
    let gu_stride = g_eb + u_eb;
    let raw_eb = gu_stride + d_eb;
    let gslot = il % COLD_MOE_SLOTS;
    let hdr_bytes = cold_moe.hdr_bytes;
    let gu_plane_bytes = b * gu_stride;
    let d_off_base = hdr_bytes + gu_plane_bytes;
    debug_assert!(d_off_base + b * d_eb <= cold_moe.slot_cap_bytes);

    let ring = cold_moe.rb_ring_cursor % REGIME_B_HDR_RING;
    cold_moe.rb_ring_cursor = cold_moe.rb_ring_cursor.wrapping_add(1);
    if cold_moe.rb_hdr_used[ring] {
        cold_moe.rb_hdr_ev[ring].synchronize()?;
        cold_moe.rb_hdr_used[ring] = false;
    }
    let ring_stride = hp.n_expert.max(512);
    {
        let e2s_h = &mut cold_moe.rb_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        e2s_h.fill(-1);
        for (slot_i, &(ex, _, _)) in pci_exps.iter().enumerate() {
            if ex < e2s_h.len() {
                e2s_h[ex] = slot_i as i32;
            }
        }
    }

    let g_slice = cpu_moe.gate_slice();
    let u_slice = cpu_moe.up_slice();
    let d_slice = cpu_moe.down_slice();

    let need_staging = pci_exps.iter().any(|x| !x.2);
    let hslot = il % COLD_HOST_SLOTS;
    let hslot_base = cold_moe.hslot_base_addr(hslot);

    // 1. Start PCIe 4.0 x16 SDMA at t=0: enqueue `e2s` + all zero-copy (`GTT` / host-registered)
    //    `gate+up` copies BEFORE touching `hslot` or running CPU staging, eliminating startup bubbles.
    if cold_moe.slot_used[gslot] {
        cold_moe.h2d_stream.wait_event(&cold_moe.comp_ev[gslot])?;
    }
    let dev_base = cold_moe.bufs[gslot].as_mut_ptr();
    {
        let e2s_bytes = unsafe {
            std::slice::from_raw_parts(
                cold_moe.rb_e2s_host.as_slice()[ring * ring_stride..].as_ptr() as *const u8,
                hp.n_expert * std::mem::size_of::<i32>(),
            )
        };
        unsafe {
            cold_moe.h2d_stream.copy_htod_raw(dev_base, e2s_bytes)?;
        }
    }

    for (slot_i, &(ex, ts, is_zc)) in pci_exps.iter().enumerate() {
        if !is_zc {
            continue;
        }
        let dst_gu = unsafe { dev_base.add(hdr_bytes + slot_i * gu_stride) };
        if let Some(tslot) = ts
            && let Some(ref tc) = cold_moe.tail_cache
        {
            let src_gu = unsafe {
                std::slice::from_raw_parts(tc.slot_addr(il, tslot) as *const u8, gu_stride)
            };
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(dst_gu, src_gu)?;
            }
        } else {
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(
                    dst_gu,
                    &g_slice[ex * g_eb..(ex + 1) * g_eb],
                )?;
                cold_moe.h2d_stream.copy_htod_raw(
                    dst_gu.add(g_eb),
                    &u_slice[ex * u_eb..(ex + 1) * u_eb],
                )?;
            }
        }
    }

    // 2. Pipelined per-expert AVX-512 non-temporal staging for `gate+up` only: immediately kick
    //    `h2d_stream` after each expert so expert `i`'s PCIe DMA overlaps expert `i+1`'s NT copy,
    //    and record `h2d_gu_ev` BEFORE staging a single byte of `down`.
    if need_staging {
        if cold_moe.hslot_used[hslot] {
            cold_moe.hslot_h2d_ev[hslot].synchronize()?;
            cold_moe.hslot_used[hslot] = false;
        }
        for (slot_i, &(ex, ts, is_zc)) in pci_exps.iter().enumerate() {
            if is_zc {
                continue;
            }
            let stg_exp_base = hslot_base + slot_i * raw_eb;
            let n_tiles = 8usize;
            if let Some(tslot) = ts
                && let Some(ref tc) = cold_moe.tail_cache
            {
                let src_base = tc.slot_addr(il, tslot);
                let tile_b = gu_stride.div_ceil(n_tiles);
                cpu_pool.dispatch(n_tiles, |ti| {
                    let off = ti * tile_b;
                    if off < gu_stride {
                        let len = (gu_stride - off).min(tile_b);
                        unsafe {
                            copy_bytes_nt(
                                (src_base + off) as *const u8,
                                (stg_exp_base + off) as *mut u8,
                                len,
                            );
                        }
                    }
                });
            } else {
                let g_src = g_slice.as_ptr() as usize + ex * g_eb;
                let u_src = u_slice.as_ptr() as usize + ex * u_eb;
                let g_tile = g_eb.div_ceil(n_tiles);
                let u_tile = u_eb.div_ceil(n_tiles);
                cpu_pool.dispatch(n_tiles, |ti| {
                    let g_off = ti * g_tile;
                    if g_off < g_eb {
                        let len = (g_eb - g_off).min(g_tile);
                        unsafe {
                            copy_bytes_nt(
                                (g_src + g_off) as *const u8,
                                (stg_exp_base + g_off) as *mut u8,
                                len,
                            );
                        }
                    }
                    let u_off = ti * u_tile;
                    if u_off < u_eb {
                        let len = (u_eb - u_off).min(u_tile);
                        unsafe {
                            copy_bytes_nt(
                                (u_src + u_off) as *const u8,
                                (stg_exp_base + g_eb + u_off) as *mut u8,
                                len,
                            );
                        }
                    }
                });
            }
            let dst_gu = unsafe { dev_base.add(hdr_bytes + slot_i * gu_stride) };
            let src_gu = unsafe { std::slice::from_raw_parts(stg_exp_base as *const u8, gu_stride) };
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(dst_gu, src_gu)?;
            }
        }
    }
    cold_moe.h2d_gu_ev[gslot].record(&cold_moe.h2d_stream)?;

    // 3. Enqueue zero-copy `down` copies immediately, then pipeline staged `down` NT copies behind
    //    in-flight `gate+up` PCIe DMA and GPU `moe_gate_up_bucketed_clamped`.
    for (slot_i, &(ex, ts, is_zc)) in pci_exps.iter().enumerate() {
        if !is_zc {
            continue;
        }
        let dst_d = unsafe { dev_base.add(d_off_base + slot_i * d_eb) };
        if let Some(tslot) = ts
            && let Some(ref tc) = cold_moe.tail_cache
        {
            let src_d = unsafe {
                std::slice::from_raw_parts(
                    (tc.slot_addr(il, tslot) + gu_stride) as *const u8,
                    d_eb,
                )
            };
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(dst_d, src_d)?;
            }
        } else {
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(
                    dst_d,
                    &d_slice[ex * d_eb..(ex + 1) * d_eb],
                )?;
            }
        }
    }

    if need_staging {
        for (slot_i, &(ex, ts, is_zc)) in pci_exps.iter().enumerate() {
            if is_zc {
                continue;
            }
            let stg_d_base = hslot_base + slot_i * raw_eb + gu_stride;
            let n_tiles = 8usize;
            let d_tile = d_eb.div_ceil(n_tiles);
            let d_src = if let Some(tslot) = ts
                && let Some(ref tc) = cold_moe.tail_cache
            {
                tc.slot_addr(il, tslot) + gu_stride
            } else {
                d_slice.as_ptr() as usize + ex * d_eb
            };
            cpu_pool.dispatch(n_tiles, |ti| {
                let d_off = ti * d_tile;
                if d_off < d_eb {
                    let len = (d_eb - d_off).min(d_tile);
                    unsafe {
                        copy_bytes_nt(
                            (d_src + d_off) as *const u8,
                            (stg_d_base + d_off) as *mut u8,
                            len,
                        );
                    }
                }
            });
            let dst_d = unsafe { dev_base.add(d_off_base + slot_i * d_eb) };
            let src_d = unsafe { std::slice::from_raw_parts(stg_d_base as *const u8, d_eb) };
            unsafe {
                cold_moe.h2d_stream.copy_htod_raw(dst_d, src_d)?;
            }
        }
    }
    cold_moe.h2d_ev[gslot].record(&cold_moe.h2d_stream)?;
    cold_moe.rb_hdr_ev[ring].record(&cold_moe.h2d_stream)?;
    cold_moe.rb_hdr_used[ring] = true;
    if need_staging {
        cold_moe.hslot_h2d_ev[hslot].record(&cold_moe.h2d_stream)?;
        cold_moe.hslot_used[hslot] = true;
    }
    if record_fallback_comp_ev {
        cold_moe.comp_ev[gslot].record(&cold_moe.h2d_stream)?;
    }
    cold_moe.slot_used[gslot] = true;
    Ok(ring)
}

#[allow(clippy::too_many_arguments)]
fn enqueue_regime_b_split_join_compute_and_promo(
    k: &HipKernels,
    stream: &HipStream,
    mut trace_ring: Option<&mut Dsv41GpuTraceRing>,
    il: usize,
    gm: &mut Dsv41GpuMoeWeights,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    scratch: &mut Dsv41Scratch,
    hp: &DeepSeekV41HyperParams,
    gpu_pci_exps: &[(usize, Option<usize>, bool, Option<usize>)],
    tok_hits: &[u8; 512],
    ring: usize,
    nt: usize,
    stamp: u32,
    clamp_exp: f32,
) -> Result<(), ModelError> {
    let b = gpu_pci_exps.len();
    let gslot = il % COLD_MOE_SLOTS;
    let g_eb = gm.gate_exp_stride;
    let u_eb = gm.up_exp_stride;
    let d_eb = gm.down_exp_stride;
    let gu_stride = g_eb + u_eb;
    let hdr_bytes = cold_moe.hdr_bytes;
    let d_off_base = hdr_bytes + b * gu_stride;
    let topk_len = nt * hp.n_expert_used;
    let cur_len = nt * N_EMBD;
    let ring_stride = hp.n_expert.max(512);

    let dev_base = cold_moe.bufs[gslot].as_mut_ptr();
    let e2s_dev = dev_base as *const i32;
    let g_dev = unsafe { dev_base.add(hdr_bytes) as *const u8 };
    let u_dev = unsafe { g_dev.add(g_eb) };
    let d_dev = unsafe { dev_base.add(d_off_base) as *const u8 };
    let shexp_o = unsafe { scratch.work1.as_mut_ptr().add(2 * nt * hp.n_ff_exp) };
    let has_promo = gpu_pci_exps.iter().any(|x| x.3.is_some());
    if has_promo {
        // Record WAR barrier right after Bank B finished on `stream` (before waiting on `h2d_gu_ev`),
        // so `h2d_stream` can asynchronously run all ClassLRU VRAM D2D + e2s promotion copies
        // completely off the main compute `stream` without overwriting active Bank B slots.
        cold_moe.promo_war_ev[gslot].record(stream)?;
    }

    stream.wait_event(&cold_moe.h2d_gu_ev[gslot])?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_start.len()
    {
        tr.ev_moe_pci_start[il].record(stream)?;
    }
    k.moe_build_buckets(
        stream,
        scratch.top_idx.as_ptr(),
        e2s_dev,
        scratch.act_slots.as_mut_ptr(),
        scratch.bkt_offs.as_mut_ptr(),
        scratch.bkt_assigns.as_mut_ptr(),
        scratch.d_n_act.as_mut_ptr(),
        scratch.d_miss.as_mut_ptr(),
        topk_len as i32,
        hp.n_expert as i32,
    )?;
    k.moe_gate_up_bucketed_clamped(
        stream,
        g_dev,
        gu_stride,
        u_dev,
        gu_stride,
        scratch.act_slots.as_ptr(),
        scratch.bkt_offs.as_ptr(),
        scratch.bkt_assigns.as_ptr(),
        scratch.d_n_act.as_ptr(),
        scratch.cur_norm.as_ptr(),
        scratch.work0.as_mut_ptr(),
        N_EMBD as i32,
        hp.n_ff_exp as i32,
        hp.n_expert_used as i32,
        cpu_moe.qt_gate,
        cpu_moe.qt_up,
        b as u32,
        i32::MAX,
        clamp_exp,
    )?;

    stream.wait_event(&cold_moe.h2d_ev[gslot])?;
    k.moe_down_bucketed_write(
        stream,
        d_dev,
        d_eb,
        scratch.act_slots.as_ptr(),
        scratch.bkt_offs.as_ptr(),
        scratch.bkt_assigns.as_ptr(),
        scratch.d_n_act.as_ptr(),
        scratch.top_wts.as_ptr(),
        scratch.work0.as_ptr(),
        scratch.moe_out_tmp.as_mut_ptr(),
        N_EMBD as i32,
        hp.n_ff_exp as i32,
        cpu_moe.qt_down,
        b as u32,
    )?;
    k.moe_reduce_topk(
        stream,
        scratch.moe_out_tmp.as_ptr(),
        scratch.top_idx.as_ptr(),
        e2s_dev,
        shexp_o,
        N_EMBD as i32,
        hp.n_expert_used as i32,
        nt as u32,
    )?;
    k.add(
        stream,
        scratch.sub_out.as_ptr(),
        shexp_o,
        scratch.sub_out.as_mut_ptr(),
        cur_len as i32,
    )?;
    if let Some(tr) = trace_ring.as_deref_mut()
        && il < tr.ev_moe_pci_end.len()
    {
        tr.ev_moe_pci_end[il].record(stream)?;
        tr.has_moe_pci[il] = true;
        let pci_hits: u64 = gpu_pci_exps
            .iter()
            .map(|&(ex, _, _, _)| tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64)
            .sum();
        tr.moe_pci_bytes[il] = (b * (gu_stride + d_eb)) as u64;
        tr.moe_pci_flops[il] = 2 * pci_hits * 3 * (N_EMBD as u64) * (hp.n_ff_exp as u64);
    }

    if has_promo {
        if cold_moe.rb_gm_used[ring] {
            cold_moe.rb_gm_ev[ring].synchronize()?;
            cold_moe.rb_gm_used[ring] = false;
        }
        // Async `h2d_stream` ClassLRU promotion: `h2d_stream` already finished populating
        // `cold_moe.bufs[gslot]` (FIFO) and waits on `promo_war_ev[gslot]` before overwriting
        // victim slots in `gm`, removing all 6 D2D + 2 H2D `__amd_rocclr_copyBuffer` launches
        // from the main compute `stream`!
        let promo_stream = &cold_moe.h2d_stream;
        promo_stream.wait_event(&cold_moe.promo_war_ev[gslot])?;
        for (slot_i, &(ex, _, _, opt_vic)) in gpu_pci_exps.iter().enumerate() {
            let Some(victim) = opt_vic else {
                continue;
            };
            let old_ex = gm.slot_to_exp[victim] as usize;
            if old_ex < gm.exp_to_slot_host.len() {
                gm.exp_to_slot_host[old_ex] = -1;
                if dsv41_comb_is_bank_b(gm.combined_e2s_host[old_ex]) {
                    gm.combined_e2s_host[old_ex] = -1;
                }
            }
            gm.exp_to_slot_host[ex] = victim as i32;
            gm.combined_e2s_host[ex] = victim as i32;
            gm.slot_to_exp[victim] = ex as u16;
            gm.slot_stamp[victim] = stamp;

            gm.gate.buf.copy_slice_from_device(
                victim * g_eb,
                &cold_moe.bufs[gslot],
                hdr_bytes + slot_i * gu_stride,
                g_eb,
                promo_stream,
            )?;
            gm.up.buf.copy_slice_from_device(
                victim * u_eb,
                &cold_moe.bufs[gslot],
                hdr_bytes + slot_i * gu_stride + g_eb,
                u_eb,
                promo_stream,
            )?;
            gm.down.buf.copy_slice_from_device(
                victim * d_eb,
                &cold_moe.bufs[gslot],
                d_off_base + slot_i * d_eb,
                d_eb,
                promo_stream,
            )?;
        }
        let gm_pinned = &mut cold_moe.rb_gm_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        gm_pinned.copy_from_slice(&gm.exp_to_slot_host[..hp.n_expert]);
        gm.exp_to_slot.copy_chunk_from_host(0, gm_pinned, promo_stream)?;
        let comb_pinned = &mut cold_moe.rb_comb_e2s_host.as_mut_slice()
            [ring * ring_stride..ring * ring_stride + hp.n_expert];
        comb_pinned.copy_from_slice(&gm.combined_e2s_host[..hp.n_expert]);
        gm.combined_e2s.copy_chunk_from_host(0, comb_pinned, promo_stream)?;
        cold_moe.rb_gm_ev[ring].record(promo_stream)?;
        cold_moe.rb_gm_used[ring] = true;
        if let Some(ref ev) = gm.promo_done_ev {
            ev.record(promo_stream)?;
            gm.promo_pending.store(true, Ordering::Release);
        }
    }

    cold_moe.comp_ev[gslot].record(stream)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn start_prestaged_regime_b(
    il: usize,
    gm: &Dsv41GpuMoeWeights,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cpu_pool: &PinnedPool,
    h_probe_idx: &[i32],
    h_probe_wts: &[f32],
    hp: &DeepSeekV41HyperParams,
    nt: usize,
    is_decode: bool,
    psr_cfg: &Dsv41PsrConfig,
    row_local_pos_packed: u64,
) -> Result<PrestagedRegimeB, ModelError> {
    let n_exp_u = hp.n_expert.min(512);
    let top_k_u = hp.n_expert_used.max(1);
    let psr_active = psr_cfg.enabled && is_decode;
    let mut probe_hits = [0u8; 512];
    let mut best_rank = [u8::MAX; 512];
    let mut protected_cold = [0u64; 8];
    let mut max_rel_w = [0.0f32; 512];
    let mut sum_rel_w = [0.0f32; 512];
    let mut probe_anchor = [0u64; 8];
    let mut unique_miss = [0usize; 512];
    let mut n_unique_miss = 0usize;

    for row in 0..nt {
        let base = row * top_k_u;
        let end = (base + top_k_u).min(h_probe_idx.len()).min(h_probe_wts.len());
        if base >= end {
            break;
        }
        let local_row = if row < 16 {
            let p = ((row_local_pos_packed >> (row * 4)) & 0xF) as usize;
            if p > 0 { p - 1 } else { row }
        } else {
            row
        };
        let mut row_w_sum = 0.0f32;
        for &w in &h_probe_wts[base..end] {
            row_w_sum += w.max(0.0);
        }
        let inv_sum = if row_w_sum > 1e-9 { 1.0 / row_w_sum } else { 1.0 };
        for (col, (&ex_i, &wt)) in h_probe_idx[base..end]
            .iter()
            .zip(h_probe_wts[base..end].iter())
            .enumerate()
        {
            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                let ex = ex_i as usize;
                if gm.combined_e2s_host[ex] >= 0 {
                    continue;
                }
                if probe_hits[ex] == 0 && n_unique_miss < unique_miss.len() {
                    unique_miss[n_unique_miss] = ex;
                    n_unique_miss += 1;
                }
                probe_hits[ex] = probe_hits[ex].saturating_add(1);
                best_rank[ex] = best_rank[ex].min(col as u8);
                if psr_active && local_row < psr_cfg.protect_rows && col < psr_cfg.protect_top_j {
                    protected_cold[ex >> 6] |= 1u64 << (ex & 63);
                }
                let rel_w = wt.max(0.0) * inv_sum;
                max_rel_w[ex] = max_rel_w[ex].max(rel_w);
                sum_rel_w[ex] += rel_w;
                if local_row == 0 {
                    probe_anchor[ex >> 6] |= 1u64 << (ex & 63);
                }
            }
        }
    }

    if n_unique_miss == 0 {
        return Ok(PrestagedRegimeB {
            tc_stamp: 0,
            fetching_mask: [0u64; 8],
            has_nvme_io: false,
            pci_exps: Vec::new(),
            pci_ring: 0,
        });
    }

    let g_eb = gm.gate_exp_stride;
    let u_eb = gm.up_exp_stride;
    let d_eb = gm.down_exp_stride;
    let gu_stride = g_eb + u_eb;
    let raw_eb = gu_stride + d_eb;
    let exp_bytes_4k = raw_eb.max(4096).next_multiple_of(4096);

    let mut tc_stamp = 0u32;
    let mut fetching_mask = [0u64; 8];
    let mut has_nvme_io = false;

    // P2a: Up to 2 high-confidence (`>90%` precision) cold NVMe reads when `nt >= 2`
    //      (prioritizing opposite physical NVMe stripes `nvme0` + `nvme1` so both drives
    //      overlap GPU Attention + Bank B/A + Zen 4 Phase 1a/2a; delta misses append
    //      onto the live `io_uring` ring post-attention without blocking).
    // P2a: Up to 2 high-confidence (`>90%` precision) cold NVMe reads when `nt >= 2`
    //      (prioritizing opposite physical NVMe stripes `nvme0` + `nvme1` so both drives
    //      overlap GPU Attention + Bank B/A + Zen 4 Phase 1a/2a; loosening to 3-way / `0.145`
    //      added `+1.33 MB/visit` false-positive NVMe reads and `+524 ms` wait).
    let nvme_skip_w = if is_decode { dsv41_nvme_tail_skip_w() } else { 0.0 };
    let allow_p2a = !psr_active
        || psr_cfg.nvme_budget > 0
        || (psr_cfg.protect_top_j > 0 && psr_cfg.protect_rows > 0);
    let max_p2a = if !psr_active {
        if nt >= 2 { 2 } else { 1 }
    } else if psr_cfg.nvme_budget > 0 {
        psr_cfg.nvme_budget.min(if nt >= 2 { 2 } else { 1 })
    } else {
        (psr_cfg.protect_rows * psr_cfg.protect_top_j).clamp(1, if nt >= 2 { 2 } else { 1 })
    };
    if cold_moe.tail_cache.is_some() && allow_p2a {
        let mut best_cold: Option<(u8, f32, usize, bool, u8)> = None;
        let mut cold_cands = [(0u8, 0.0f32, 0usize, false, 0u8); 64];
        let mut n_cold_cands = 0usize;
        {
            let tc = cold_moe.tail_cache.as_ref().unwrap();
            let sc_opt = cold_moe.sidecar.as_ref();
            for &ex in &unique_miss[..n_unique_miss] {
                if cpu_moe.is_ddr_warm(ex) || tc.peek_slot(il, ex).is_some() {
                    continue;
                }
                if psr_active
                    && psr_cfg.nvme_budget == 0
                    && ((protected_cold[ex >> 6] >> (ex & 63)) & 1) == 0
                {
                    continue;
                }
                let mw = max_rel_w[ex];
                if nvme_skip_w > 0.0 && mw < nvme_skip_w {
                    continue;
                }
                let hits = probe_hits[ex];
                let rank = best_rank[ex];
                let sw = sum_rel_w[ex];
                let confident_cold = (rank == 0 && mw >= 0.185)
                    || (rank == 1 && mw >= 0.215)
                    || (hits >= 2 && mw >= 0.165)
                    || mw >= 0.23;
                if !confident_cold {
                    continue;
                }
                let stripe = sc_opt.map_or(0u8, |sc| sc.get(il, ex).stripe & 1);
                let high_val =
                    nt == 1 || hits >= 2 || ((probe_anchor[ex >> 6] >> (ex & 63)) & 1) != 0;
                let key0 = hits.min(2);
                if best_cold.is_none_or(|(bh, bsw, _, _, _)| {
                    key0 > bh || (key0 == bh && sw > bsw)
                }) {
                    best_cold = Some((key0, sw, ex, high_val, stripe));
                }
                if max_p2a >= 2 && n_cold_cands < cold_cands.len() {
                    let strong_second =
                        (hits >= 2 && mw >= 0.175) || (rank <= 1 && mw >= 0.20) || mw >= 0.24;
                    if strong_second {
                        cold_cands[n_cold_cands] = (key0, sw, ex, high_val, stripe);
                        n_cold_cands += 1;
                    }
                }
            }
        }

        if let Some((_, _, ex1, hv1, stripe1)) = best_cold {
            let mut picked = [(ex1, hv1); 2];
            let mut n_picked = 1usize;
            if max_p2a >= 2 && n_cold_cands >= 2 {
                let mut best2: Option<(bool, u8, f32, usize, bool)> = None;
                for &(k0, sw, ex, hv, st) in &cold_cands[..n_cold_cands] {
                    if ex == ex1 {
                        continue;
                    }
                    let diff_drive = st != stripe1;
                    if best2.is_none_or(|(bd, bk, bsw, _, _)| {
                        diff_drive > bd
                            || (diff_drive == bd && (k0 > bk || (k0 == bk && sw > bsw)))
                    }) {
                        best2 = Some((diff_drive, k0, sw, ex, hv));
                    }
                }
                if let Some((_, _, _, ex2, hv2)) = best2 {
                    picked[1] = (ex2, hv2);
                    n_picked = 2;
                }
            }

            let mut q0_jobs = Vec::new();
            let mut q1_jobs = Vec::new();
            {
                let tc = cold_moe.tail_cache.as_mut().unwrap();
                let st = tc.next_stamp(il);
                tc_stamp = st;
                for &ex in &unique_miss[..n_unique_miss] {
                    if let Some(s) = tc.peek_slot(il, ex) {
                        tc.mark_stamp(il, s, st);
                    }
                }
                for &(ex_cold, high_val) in &picked[..n_picked] {
                    let slot = tc.alloc_victim(il, st);
                    let dst_ptr = tc.slot_addr(il, slot);
                    push_cold_expert_read_jobs(
                        il,
                        ex_cold,
                        dst_ptr,
                        exp_bytes_4k,
                        g_eb,
                        u_eb,
                        d_eb,
                        gu_stride,
                        cpu_moe,
                        cold_moe.sidecar.as_ref(),
                        &mut q0_jobs,
                        &mut q1_jobs,
                    );
                    tc.commit_slot(il, slot, ex_cold, st, high_val);
                    let w = ex_cold >> 6;
                    if w < fetching_mask.len() {
                        fetching_mask[w] |= 1u64 << (ex_cold & 63);
                    }
                }
            }
            has_nvme_io = !q0_jobs.is_empty() || !q1_jobs.is_empty();
            if has_nvme_io {
                cold_moe.probe_prefetched += n_picked as u64;
                sort_and_start_cold_read_batch(&mut cold_moe.direct_io, q0_jobs, q1_jobs)?;
            }
        }
    }

    // P2b: Pre-stream high-confidence promotable or multi-miss DDR5 / GTT `tail_cache` experts
    //      onto `cold_moe.bufs[gslot]` via otherwise-idle PCIe x16 `h2d_stream` during GPU Attention!
    let psr_pci_cap = if psr_active {
        if nt >= 6 {
            psr_cfg.pci_budget.max(3)
        } else {
            psr_cfg.pci_budget
        }
    } else {
        REGIME_B_MAX_PCI_EXPS
    };
    let max_fit = (cold_moe.slot_cap_bytes.saturating_sub(cold_moe.hdr_bytes) / raw_eb.max(1))
        .min(REGIME_B_MAX_PCI_EXPS)
        .min(psr_pci_cap);
    let mut pci_exps: Vec<(usize, Option<usize>, bool)> = Vec::new();
    let mut pci_ring = 0usize;

    if max_fit > 0 {
        let tail_reg = cold_moe
            .tail_cache
            .as_ref()
            .is_some_and(|tc| tc.is_host_registered());
        let g_slice = cpu_moe.gate_slice();
        let u_slice = cpu_moe.up_slice();
        let d_slice = cpu_moe.down_slice();
        let warmup = gm.decode_steps <= 64;
        let min_crf: f32 = if warmup { 1.85 } else { 2.45 };
        let can_promote_layer = is_decode && gm.slot_to_exp.len() >= 10;

        // `(is_promotable, is_zc, hits, est_crf, sum_rel_w, ex, opt_ts)`
        let mut ready_pci_cands: Vec<(bool, bool, u8, f32, f32, usize, Option<usize>)> = Vec::new();
        let mut total_ready_pred = 0usize;

        for &ex in &unique_miss[..n_unique_miss] {
            if ((fetching_mask[ex >> 6] >> (ex & 63)) & 1) != 0 {
                continue;
            }
            let loc = if let Some(ts) = cold_moe
                .tail_cache
                .as_ref()
                .and_then(|tc| tc.peek_slot(il, ex))
            {
                Some((tail_reg, Some(ts)))
            } else if cpu_moe.is_ddr_warm(ex)
                && is_expert_slices_resident(g_slice, u_slice, d_slice, ex, g_eb, u_eb, d_eb)
            {
                Some((cpu_moe.is_expert_host_registered(ex, g_eb, u_eb, d_eb), None))
            } else {
                None
            };
            let Some((zc, opt_ts)) = loc else {
                continue;
            };
            total_ready_pred += 1;

            let hits = probe_hits[ex];
            let rank = best_rank[ex];
            let mw = max_rel_w[ex];
            let confident_pci =
                hits >= 2 || mw >= 0.19 || (nt == 1 && rank <= 1 && mw >= 0.175);
            if !confident_pci {
                continue;
            }
            let est_crf = gm.decayed_crf(ex) + 1.0 + 0.25 * (hits.saturating_sub(1) as f32);
            let is_promo = can_promote_layer && est_crf >= min_crf;
            ready_pci_cands.push((is_promo, zc, hits, est_crf, sum_rel_w[ex], ex, opt_ts));
        }

        if !ready_pci_cands.is_empty() {
            ready_pci_cands.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.3.total_cmp(&a.3))
                    .then_with(|| b.4.total_cmp(&a.4))
                    .then_with(|| a.5.cmp(&b.5))
            });

            let first = ready_pci_cands[0];
            let other_work = total_ready_pred.saturating_sub(1) + usize::from(has_nvme_io);
            let allow_first = first.0
                || (first.1 && (other_work >= 1 || nt >= 2))
                || (!first.1 && nt >= 2 && other_work >= 1);

            if allow_first {
                let want_two = nt >= 2
                    && raw_eb <= 12 * 1024 * 1024
                    && max_fit >= 2
                    && total_ready_pred >= 3
                    && ready_pci_cands.len() >= 2;
                let second_ok = want_two && {
                    let s = ready_pci_cands[1];
                    (s.1 || total_ready_pred >= 4) && (s.0 || s.2 >= 2 || max_rel_w[s.5] >= 0.21)
                };

                let skip_single_on_wide_unpinned =
                    !second_ok && !first.0 && !first.1 && total_ready_pred >= 4;

                if !skip_single_on_wide_unpinned {
                    pci_exps.push((first.5, first.6, first.1));
                    if second_ok {
                        let s = ready_pci_cands[1];
                        pci_exps.push((s.5, s.6, s.1));
                        if nt >= 6
                            && max_fit >= 3
                            && total_ready_pred >= 5
                            && ready_pci_cands.len() >= 3
                        {
                            let t = ready_pci_cands[2];
                            if t.0 || t.2 >= 2 || max_rel_w[t.5] >= 0.21 {
                                pci_exps.push((t.5, t.6, t.1));
                            }
                        }
                    }

                    if let Some(tc) = cold_moe.tail_cache.as_mut() {
                        if tc_stamp == 0 && pci_exps.iter().any(|x| x.1.is_some()) {
                            tc_stamp = tc.next_stamp(il);
                        }
                        for &(_, opt_ts, _) in &pci_exps {
                            if let Some(ts) = opt_ts {
                                tc.mark_stamp(il, ts, tc_stamp);
                            }
                        }
                    }

                    let pci_t0 = airig_trace::mono_now_ns();
                    pci_ring = enqueue_regime_b_pci_h2d(
                        il,
                        cold_moe,
                        cpu_moe,
                        cpu_pool,
                        hp,
                        &pci_exps,
                        g_eb,
                        u_eb,
                        d_eb,
                        true,
                    )?;
                    let enq_ns = airig_trace::mono_now_ns().saturating_sub(pci_t0);
                    if airig_trace::trace_enabled() {
                        let p_bytes_total = (pci_exps.len() * raw_eb) as u64;
                        let est_dma_ns = enq_ns.max(((p_bytes_total as f64) / 24.7) as u64);
                        airig_trace::with_active_collector(|c| {
                            c.push_span_abs(
                                airig_trace::TraceLane::PcieSdma,
                                "regime_b_pcie_h2d",
                                pci_t0,
                                pci_t0 + est_dma_ns,
                                Some(il as u16),
                                p_bytes_total,
                                pci_exps.len() as u32,
                            );
                        });
                    }
                    cold_moe.probe_pci_prestreamed += pci_exps.len() as u64;
                }
            }
        }
    }

    Ok(PrestagedRegimeB {
        tc_stamp,
        fetching_mask,
        has_nvme_io,
        pci_exps,
        pci_ring,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_regime_b_dual_engine_missed(
    k: &HipKernels,
    stream: &HipStream,
    mut trace_ring: Option<&mut Dsv41GpuTraceRing>,
    il: usize,
    gm: &mut Dsv41GpuMoeWeights,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    scratch: &mut Dsv41Scratch,
    cpu_pool: &PinnedPool,
    stage_runner: &AsyncStageRunner,
    hp: &DeepSeekV41HyperParams,
    unique_misses: &[usize],
    tok_hits: &[u8; 512],
    anchor_mask: &[u64; 8],
    nt: usize,
    stamp: u32,
    is_decode: bool,
    clamp_exp: f32,
    prestaged: Option<PrestagedRegimeB>,
) -> Result<(), ModelError> {
    let n_exp_u = hp.n_expert.min(512);
    let cur_len = nt * N_EMBD;
    let topk_len = nt * hp.n_expert_used;
    let g_eb = gm.gate_exp_stride;
    let u_eb = gm.up_exp_stride;
    let d_eb = gm.down_exp_stride;
    let gu_stride = g_eb + u_eb;
    let raw_eb = gu_stride + d_eb;
    let exp_bytes_4k = raw_eb.max(4096).next_multiple_of(4096);

    let had_prestage = prestaged.is_some();
    let pio = prestaged.unwrap_or(PrestagedRegimeB {
        tc_stamp: 0,
        fetching_mask: [0u64; 8],
        has_nvme_io: false,
        pci_exps: Vec::new(),
        pci_ring: 0,
    });

    // 1. Reconcile pre-attention `P2a` cold NVMe prefetch with exact post-attention misses,
    //    protect any `P2a`/`P2b` in-flight `tail_cache` DMA slots, and append delta `io_uring`
    //    reads without stalling Core 0, PCIe `h2d_stream`, or Zen 4 Phase 1a/2a.
    let nvme_skip_w = if is_decode { dsv41_nvme_tail_skip_w() } else { 0.0 };
    let mut skipped_cold_mask = [0u64; 8];
    let mut post_max_rel_w = [0.0f32; 512];
    if nvme_skip_w > 0.0 {
        let top_k_u = hp.n_expert_used.max(1);
        let h_u32 = scratch.h_moe_xfer.as_slice();
        let h_top_idx =
            unsafe { std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len) };
        let h_top_wts = unsafe {
            std::slice::from_raw_parts(h_u32[1 + topk_len..].as_ptr() as *const f32, topk_len)
        };
        for row in 0..nt {
            let base = row * top_k_u;
            let end = (base + top_k_u).min(topk_len);
            let mut row_sum = 0.0f32;
            for &w in &h_top_wts[base..end] {
                row_sum += w.max(0.0);
            }
            let inv = if row_sum > 1e-9 { 1.0 / row_sum } else { 1.0 };
            for (&ex_i, &w) in h_top_idx[base..end].iter().zip(h_top_wts[base..end].iter()) {
                if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                    let ex = ex_i as usize;
                    let rw = w.max(0.0) * inv;
                    if rw > post_max_rel_w[ex] {
                        post_max_rel_w[ex] = rw;
                    }
                }
            }
        }
    }

    let mut fetching_mask = [0u64; 8];
    let mut cold_fetch_count = 0usize;
    let mut has_io = false;
    let mut prestaged_headstart = false;
    let mut cold_slot_overflow = false;
    if cold_moe.tail_cache.is_some() {
        let mut delta_to_fetch = [(0usize, false); 512];
        let mut n_delta = 0usize;
        let mut actual_inflight_cold = 0usize;
        let mut actual_inflight_mask = [0u64; 8];
        let mut resident_tc_hits = 0usize;
        {
            let tc = cold_moe.tail_cache.as_mut().unwrap();
            let tc_stamp = if pio.tc_stamp != 0 {
                pio.tc_stamp
            } else {
                tc.next_stamp(il)
            };
            for &(_, opt_ts, _) in &pio.pci_exps {
                if let Some(ts) = opt_ts {
                    tc.mark_stamp(il, ts, tc_stamp);
                }
            }
            tc.exp_to_cold[..n_exp_u].fill(-1);
            for &ex in unique_misses {
                if cpu_moe.is_ddr_warm(ex) {
                    continue;
                }
                let w = ex >> 6;
                let bit = 1u64 << (ex & 63);
                let high_val = nt == 1 || tok_hits[ex] >= 2 || (anchor_mask[w] & bit) != 0;
                if (pio.fetching_mask[w] & bit) != 0 {
                    if let Some(s) = tc.peek_slot(il, ex) {
                        tc.mark_stamp(il, s, tc_stamp);
                        tc.exp_to_cold[ex] = s as i32;
                        actual_inflight_cold += 1;
                        actual_inflight_mask[w] |= bit;
                    } else if nvme_skip_w > 0.0 && post_max_rel_w[ex] < nvme_skip_w {
                        skipped_cold_mask[w] |= bit;
                    } else if n_delta < delta_to_fetch.len() {
                        delta_to_fetch[n_delta] = (ex, high_val);
                        n_delta += 1;
                    }
                } else if let Some(s) = tc.lookup_and_touch(il, ex, tc_stamp, high_val) {
                    tc.exp_to_cold[ex] = s as i32;
                    resident_tc_hits += 1;
                } else if nvme_skip_w > 0.0 && post_max_rel_w[ex] < nvme_skip_w {
                    skipped_cold_mask[w] |= bit;
                } else if n_delta < delta_to_fetch.len() {
                    delta_to_fetch[n_delta] = (ex, high_val);
                    n_delta += 1;
                }
            }
            let pio_inflight_total: usize = pio
                .fetching_mask
                .iter()
                .map(|m| m.count_ones() as usize)
                .sum();
            if pio_inflight_total + resident_tc_hits + n_delta > tc.slots_per_layer {
                cold_slot_overflow = true;
            }
        }

        if cold_slot_overflow {
            if pio.has_nvme_io {
                cold_moe.direct_io.wait_batch()?;
            }
            let h_cur = &scratch.h_cur.as_slice()[..cur_len];
            let h_u32 = scratch.h_moe_xfer.as_slice();
            let h_top_idx =
                unsafe { std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len) };
            let h_top_wts = unsafe {
                std::slice::from_raw_parts(h_u32[1 + topk_len..].as_ptr() as *const f32, topk_len)
            };
            let n_eval = eval_regime_b_missed_with_tail_cache(
                il,
                cold_moe,
                cpu_moe,
                cpu_pool,
                hp,
                h_cur,
                h_top_idx,
                h_top_wts,
                &gm.combined_e2s_host,
                nt,
                &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len],
                true,
                clamp_exp,
            )?;
            if n_eval > 0 {
                k.add(
                    stream,
                    scratch.sub_out.as_ptr(),
                    scratch.h_cpu_moe[il & 1].as_ptr(),
                    scratch.sub_out.as_mut_ptr(),
                    cur_len as i32,
                )?;
            }
            return Ok(());
        }

        if had_prestage {
            cold_moe.probe_hit_inflight += actual_inflight_cold as u64;
            cold_moe.probe_delta_missed += n_delta as u64;
        }

        if n_delta == 0 {
            fetching_mask = actual_inflight_mask;
            has_io = pio.has_nvme_io;
            cold_fetch_count = actual_inflight_cold;
            prestaged_headstart = actual_inflight_cold > 0;
        } else {
            let mut q0_jobs = [ZERO_DIRECT_READ_JOB; 512];
            let mut n_q0 = 0usize;
            let mut q1_jobs = [ZERO_DIRECT_READ_JOB; 256];
            let mut n_q1 = 0usize;
            let mut delta_fetching_mask = [0u64; 8];
            {
                let tc = cold_moe.tail_cache.as_mut().unwrap();
                let sc_ref = cold_moe.sidecar.as_ref();
                let post_stamp = tc.next_stamp(il);
                for &(_, opt_ts, _) in &pio.pci_exps {
                    if let Some(ts) = opt_ts {
                        tc.mark_stamp(il, ts, post_stamp);
                    }
                }
                // Protect ALL in-flight `P2a` slots (including any false-positive prefetch)
                // so `alloc_victim` never reuses a destination slot while `io_uring` is DMAing!
                for w in 0..pio.fetching_mask.len() {
                    let mut m = pio.fetching_mask[w];
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        let ex = (w << 6) + b;
                        if ex < n_exp_u
                            && let Some(s) = tc.peek_slot(il, ex)
                        {
                            tc.mark_stamp(il, s, post_stamp);
                        }
                        m &= m - 1;
                    }
                }
                for &ex in unique_misses {
                    if cpu_moe.is_ddr_warm(ex) {
                        continue;
                    }
                    if let Some(s) = tc.peek_slot(il, ex) {
                        tc.mark_stamp(il, s, post_stamp);
                        tc.exp_to_cold[ex] = s as i32;
                    }
                }
                delta_to_fetch[..n_delta].sort_unstable_by_key(|&(ex, _)| ex);
                for &(ex, high_val) in &delta_to_fetch[..n_delta] {
                    let slot = tc.alloc_victim(il, post_stamp);
                    let dst_ptr = tc.slot_addr(il, slot);
                    push_cold_expert_read_jobs_buf(
                        il,
                        ex,
                        dst_ptr,
                        exp_bytes_4k,
                        g_eb,
                        u_eb,
                        d_eb,
                        gu_stride,
                        cpu_moe,
                        sc_ref,
                        &mut q0_jobs,
                        &mut n_q0,
                        &mut q1_jobs,
                        &mut n_q1,
                    );
                    tc.commit_slot(il, slot, ex, post_stamp, high_val);
                    tc.exp_to_cold[ex] = slot as i32;
                    let w = ex >> 6;
                    if w < delta_fetching_mask.len() {
                        delta_fetching_mask[w] |= 1u64 << (ex & 63);
                    }
                }
            }
            let delta_has_jobs = n_q0 > 0 || n_q1 > 0;
            if pio.has_nvme_io && delta_has_jobs {
                if sort_and_append_cold_read_batch_slices(
                    &cold_moe.direct_io,
                    &mut q0_jobs[..n_q0],
                    &mut q1_jobs[..n_q1],
                )? {
                    for w in 0..8 {
                        fetching_mask[w] = actual_inflight_mask[w] | delta_fetching_mask[w];
                    }
                    cold_fetch_count = actual_inflight_cold + n_delta;
                    prestaged_headstart = actual_inflight_cold > 0;
                    has_io = true;
                } else {
                    cold_moe.direct_io.wait_batch()?;
                    cold_moe
                        .direct_io
                        .start_batch_slices(&q0_jobs[..n_q0], &q1_jobs[..n_q1])?;
                    fetching_mask = delta_fetching_mask;
                    cold_fetch_count = n_delta;
                    has_io = true;
                }
            } else if delta_has_jobs {
                sort_and_start_cold_read_batch_slices(
                    &cold_moe.direct_io,
                    &mut q0_jobs[..n_q0],
                    &mut q1_jobs[..n_q1],
                )?;
                fetching_mask = delta_fetching_mask;
                cold_fetch_count = n_delta;
                has_io = true;
            } else {
                fetching_mask = actual_inflight_mask;
                cold_fetch_count = actual_inflight_cold;
                prestaged_headstart = pio.has_nvme_io && actual_inflight_cold > 0;
                has_io = pio.has_nvme_io;
            }
        }
    }

    let mut actual_miss_mask = [0u64; 8];
    for &ex in unique_misses {
        if ex < 512 {
            actual_miss_mask[ex >> 6] |= 1u64 << (ex & 63);
        }
    }
    let matched_pre_pci = pio
        .pci_exps
        .iter()
        .filter(|&&(ex, _, _)| ex < 512 && ((actual_miss_mask[ex >> 6] >> (ex & 63)) & 1) != 0)
        .count();

    let g_slice = cpu_moe.gate_slice();
    let u_slice = cpu_moe.up_slice();
    let d_slice = cpu_moe.down_slice();

    let mut cpu_e2s = [-1i32; 512];
    let e2s_len = gm.combined_e2s_host.len().min(512);
    cpu_e2s[..e2s_len].copy_from_slice(&gm.combined_e2s_host[..e2s_len]);
    if nvme_skip_w > 0.0 {
        for w in 0..skipped_cold_mask.len() {
            let mut m = skipped_cold_mask[w];
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                let ex = (w << 6) + b;
                if ex < e2s_len {
                    cpu_e2s[ex] = 0;
                }
                m &= m - 1;
            }
        }
    }

    let mut p2b_did_compute = false;
    if matched_pre_pci > 0 {
        // P2b Hit: `pio.pci_exps` is ALREADY in-flight / resident in `cold_moe.bufs[gslot]`!
        cold_moe.probe_pci_used += matched_pre_pci as u64;
        let max_fit = pio.pci_exps.len();
        let mut gpu_pci_exps: Vec<(usize, Option<usize>, bool, Option<usize>)> = pio
            .pci_exps
            .iter()
            .map(|&(ex, ts, zc)| (ex, ts, zc, None))
            .collect();

        if is_decode && nt <= REGIME_B_MAX_T && gm.slot_to_exp.len() >= 8 {
            gm.decode_steps += 1;
            let warmup = gm.decode_steps <= 64;
            let min_crf: f32 = if warmup { 1.15 } else { 1.55 };
            let max_promo: usize = if warmup { 2 } else { 1 }.min(max_fit);

            let mut promo_cands: Vec<(f32, usize)> = gpu_pci_exps
                .iter()
                .enumerate()
                .filter_map(|(slot_i, &(ex, _, _, _))| {
                    let is_actual = ex < 512 && ((actual_miss_mask[ex >> 6] >> (ex & 63)) & 1) != 0;
                    let crf = gm.exp_crf[ex];
                    (is_actual && crf >= min_crf).then_some((crf, slot_i))
                })
                .collect();
            if !promo_cands.is_empty() {
                promo_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let victims = gm.peek_victims_crf(max_promo.min(promo_cands.len()), Some(stamp));
                for ((cand_crf, slot_i), (victim_slot, victim_crf)) in
                    promo_cands.into_iter().zip(victims.into_iter())
                {
                    if cand_crf > victim_crf * 1.05 {
                        gpu_pci_exps[slot_i].3 = Some(victim_slot);
                    }
                }
            }
        }

        for &(ex, _, _, _) in &gpu_pci_exps {
            if ex < 512 && ((actual_miss_mask[ex >> 6] >> (ex & 63)) & 1) != 0 {
                cpu_e2s[ex] = 0;
            }
        }

        enqueue_regime_b_split_join_compute_and_promo(
            k,
            stream,
            trace_ring.as_deref_mut(),
            il,
            gm,
            cold_moe,
            cpu_moe,
            scratch,
            hp,
            &gpu_pci_exps,
            tok_hits,
            pio.pci_ring,
            nt,
            stamp,
            clamp_exp,
        )?;
        p2b_did_compute = true;
    }

    // 2. Gather remaining unhandled ready DDR5 / `tail_cache` missed candidates.
    //    When `p2b_did_compute` is true (`matched_pre_pci > 0`), top up on the opposite ring slot
    //    `il + 1` whenever `>= 3` unhandled ready misses remain (e.g. 2-way swarm `nt=8..10` or
    //    heavy early layers) so PCIe continues overlapping `ResMoE` + CPU AVX-512 cleanly.
    {
        let tail_reg = cold_moe
            .tail_cache
            .as_ref()
            .is_some_and(|tc| tc.is_host_registered());
        let mut ready_cands = [(0usize, None::<usize>, false); 512];
        let mut n_ready = 0usize;
        for &ex in unique_misses {
            if (ex < e2s_len && cpu_e2s[ex] >= 0)
                || ((fetching_mask[ex >> 6] >> (ex & 63)) & 1) != 0
                || ((skipped_cold_mask[ex >> 6] >> (ex & 63)) & 1) != 0
            {
                continue;
            }
            if let Some(ts) = cold_moe
                .tail_cache
                .as_ref()
                .and_then(|tc| tc.peek_slot(il, ex))
            {
                if n_ready < ready_cands.len() {
                    ready_cands[n_ready] = (ex, Some(ts), tail_reg);
                    n_ready += 1;
                }
            } else if cpu_moe.is_ddr_warm(ex)
                && is_expert_slices_resident(g_slice, u_slice, d_slice, ex, g_eb, u_eb, d_eb)
                && n_ready < ready_cands.len()
            {
                let zc = cpu_moe.is_expert_host_registered(ex, g_eb, u_eb, d_eb);
                ready_cands[n_ready] = (ex, None, zc);
                n_ready += 1;
            }
        }

        let allow_post_pci = !p2b_did_compute || n_ready >= 3;
        let max_fit = if !allow_post_pci {
            0
        } else {
            let cap = (cold_moe.slot_cap_bytes.saturating_sub(cold_moe.hdr_bytes) / raw_eb.max(1))
                .min(REGIME_B_MAX_PCI_EXPS);
            if p2b_did_compute { cap.min(4) } else { cap }
        };
        let mut gpu_pci_exps =
            [(0usize, None::<usize>, false, None::<usize>); REGIME_B_MAX_PCI_EXPS];
        let mut n_gpu_pci = 0usize;
        let mut picked_mask = [0u64; 8];

        if !p2b_did_compute
            && is_decode
            && nt <= REGIME_B_MAX_T
            && gm.slot_to_exp.len() >= 8
            && n_ready > 0
            && max_fit > 0
        {
            gm.decode_steps += 1;
            let warmup = gm.decode_steps <= 64;
            let min_crf: f32 = if warmup { 1.15 } else { 1.55 };
            let max_promo: usize = if warmup || n_ready >= 3 { 2 } else { 1 }.min(max_fit);

            let mut promo_cands = [(0.0f32, 0usize, None::<usize>, false); 512];
            let mut n_promo = 0usize;
            for &(ex, ts, zc) in &ready_cands[..n_ready] {
                let crf = gm.exp_crf[ex];
                if crf >= min_crf && n_promo < promo_cands.len() {
                    promo_cands[n_promo] = (crf, ex, ts, zc);
                    n_promo += 1;
                }
            }
            if n_promo > 0 {
                promo_cands[..n_promo]
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let victims = gm.peek_victims_crf(max_promo.min(n_promo), Some(stamp));
                for (&(cand_crf, ex, ts, zc), (victim_slot, victim_crf)) in
                    promo_cands[..n_promo].iter().zip(victims.into_iter())
                {
                    if cand_crf > victim_crf * 1.03 && n_gpu_pci < max_fit {
                        picked_mask[ex >> 6] |= 1u64 << (ex & 63);
                        gpu_pci_exps[n_gpu_pci] = (ex, ts, zc, Some(victim_slot));
                        n_gpu_pci += 1;
                    }
                }
            }
        }

        // 3. Min-Max Makespan Dual-Engine Split: balance cIOD PCIe 4.0 x16 `h2d_stream` (`24.7 GB/s`)
        //    against 8-core Zen 4 AVX-512 (`~27.3 GB/s` multi-token VNNI + Phase 1a/2a NVMe overlap).
        if n_ready > n_gpu_pci && n_gpu_pci < max_fit {
            let mut rem_ready = [(0usize, None::<usize>, false); 512];
            let mut n_rem = 0usize;
            for &(ex, ts, zc) in &ready_cands[..n_ready] {
                if ((picked_mask[ex >> 6] >> (ex & 63)) & 1) == 0 {
                    rem_ready[n_rem] = (ex, ts, zc);
                    n_rem += 1;
                }
            }
            rem_ready[..n_rem].sort_unstable_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| tok_hits[b.0].cmp(&tok_hits[a.0]))
                    .then_with(|| gm.exp_crf[b.0].total_cmp(&gm.exp_crf[a.0]))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let raw_kb = (raw_eb >> 10).max(1);
            let nt_eff = nt.clamp(1, 10);
            let ddr_cpu_us = (raw_kb * (34 + 2 * nt_eff)) / 1024;
            // GTT `hipHostMalloc` tail-cache slots are uncached/WC DMA pages on x86 and have
            // `ex >= k_warm`, so reading them on CPU is ~2.2x slower than cached DDR5 and
            // falls after `prefix_ready_len` in Phase 2b; prefer zero-copy PCIe `h2d_stream`!
            let gtt_cpu_us = (raw_kb * (78 + 3 * nt_eff)) / 1024;
            let pci_dma_us = (raw_kb * 41) / 1024;
            let stage_per_exp_us = (raw_kb * 16) / 1024;
            let raw_nvme_us = cold_fetch_count * ((raw_kb * 115) / 1024);
            let nvme_us = if prestaged_headstart {
                raw_nvme_us.saturating_sub(240)
            } else {
                raw_nvme_us
            };
            let cold_cpu_us = cold_fetch_count * ((raw_kb * (46 + 2 * nt_eff)) / 1024);

            let mut cur_staged = gpu_pci_exps[..n_gpu_pci]
                .iter()
                .filter(|x| !x.2)
                .count();
            let mut cur_cpu_ready_us: usize = rem_ready[..n_rem]
                .iter()
                .map(|&(_, ts, _)| if ts.is_some() { gtt_cpu_us } else { ddr_cpu_us })
                .sum();

            let overlap_on = dsv41_stage_overlap_enabled();
            let makespan = |b: usize, staged: usize, cpu_ready_us: usize| -> usize {
                let stage_us = staged * stage_per_exp_us;
                if overlap_on && staged > 0 && (cpu_ready_us > 0 || cold_fetch_count > 0) {
                    // SMT Core 8 pipelines NT staging concurrently with 8-core Zen 4 VNNI from t=0:
                    // PCIe pays single-thread pipelined stage + DMA cost while CPU starts at t=0
                    // with ~8% shared-DDR5 bus contention.
                    let pci_fin = b * pci_dma_us + (staged * stage_per_exp_us * 5) / 4 + 35;
                    let cpu_eff = (cpu_ready_us * 27) / 25;
                    let cpu_nvme_fin = if cold_fetch_count == 0 {
                        cpu_eff
                    } else {
                        cpu_eff.max(nvme_us) + cold_cpu_us
                    };
                    pci_fin.max(cpu_nvme_fin)
                } else {
                    let pci_fin = if b == 0 {
                        0
                    } else {
                        stage_us + b * pci_dma_us + 35
                    };
                    let cpu_nvme_fin = if cpu_ready_us == 0 && cold_fetch_count == 0 {
                        stage_us
                    } else if cold_fetch_count == 0 {
                        stage_us + cpu_ready_us
                    } else {
                        (stage_us + cpu_ready_us).max(nvme_us) + cold_cpu_us
                    };
                    pci_fin.max(cpu_nvme_fin)
                }
            };

            for &(ex, ts, is_zc) in &rem_ready[..n_rem] {
                if n_gpu_pci >= max_fit {
                    break;
                }
                let exp_cpu_us = if ts.is_some() { gtt_cpu_us } else { ddr_cpu_us };
                let cur_l = makespan(n_gpu_pci, cur_staged, cur_cpu_ready_us);
                let next_b = n_gpu_pci + 1;
                let next_staged = cur_staged + usize::from(!is_zc);
                let next_cpu_ready_us = cur_cpu_ready_us.saturating_sub(exp_cpu_us);
                let next_l = makespan(next_b, next_staged, next_cpu_ready_us);
                let async_zc_bypass =
                    cold_fetch_count == 0 && next_cpu_ready_us == 0 && is_zc && next_staged == 0;
                // Zero-copy GTT (`is_zc && ts.is_some()`) costs 0 us of CPU staging and keeps
                // uncached GTT reads + trailing Phase 2b Down off the Zen 4 CPU whenever its
                // async H2D DMA fits inside the current layer makespan (`next_l <= cur_l`).
                let improves = if async_zc_bypass {
                    next_l <= cur_l + 20
                } else if is_zc && ts.is_some() {
                    next_l <= cur_l
                } else {
                    next_l + 15 < cur_l
                };
                if improves {
                    picked_mask[ex >> 6] |= 1u64 << (ex & 63);
                    gpu_pci_exps[n_gpu_pci] = (ex, ts, is_zc, None);
                    n_gpu_pci = next_b;
                    cur_staged = next_staged;
                    cur_cpu_ready_us = next_cpu_ready_us;
                } else if !is_zc {
                    break;
                }
            }
        }

        let gpu_pci_slice = &gpu_pci_exps[..n_gpu_pci];
        for &(ex, _, _, _) in gpu_pci_slice {
            if ex < 512 {
                cpu_e2s[ex] = 0;
            }
        }

        let any_cpu_miss_now = unique_misses
            .iter()
            .any(|&ex| ex >= e2s_len || cpu_e2s[ex] < 0);
        let need_staging = gpu_pci_slice.iter().any(|x| !x.2);

        if !gpu_pci_slice.is_empty() {
            if airig_trace::trace_enabled() {
                let mut gtt_p = 0u64;
                let mut ddr_p = 0u64;
                let mut promos = 0u64;
                for &(ex, ts, _, vic) in gpu_pci_slice {
                    let hits = tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64;
                    if ts.is_some() {
                        gtt_p += hits;
                    } else {
                        ddr_p += hits;
                    }
                    if vic.is_some() {
                        promos += 1;
                    }
                }
                airig_trace::with_active_collector(|c| {
                    if il < c.layers.len() {
                        c.layers[il].gtt_tail_pcie_hits += gtt_p;
                        c.layers[il].ddr5_pcie_hits += ddr_p;
                        c.layers[il].classlru_promotions += promos;
                    }
                });
            }
            let p_bytes_total = (gpu_pci_slice.len() * raw_eb) as u64;

            // CONCURRENT OVERLAP PATH: When DDR5 staging (`need_staging`) AND CPU MoE misses
            // (`any_cpu_miss_now`) both exist, overlap NT staging + `h2d_stream` + pipelined GPU
            // `gate+up`/`down` launch on `stage_runner` (SMT Core 8 + `packer_pool`) simultaneously
            // with 8-core Zen 4 AVX-512 MoE + `io_uring` cold NVMe on Core 0 + Cores 1..=7!
            if need_staging && any_cpu_miss_now && dsv41_stage_overlap_enabled() {
                if airig_trace::trace_enabled() {
                    let mut gtt_c = 0u64;
                    let mut ddr_c = 0u64;
                    let mut nvme_c = 0u64;
                    for &ex in unique_misses {
                        if ex < e2s_len && cpu_e2s[ex] >= 0 {
                            continue;
                        }
                        let hits = tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64;
                        let is_fetching =
                            ex < 512 && ((fetching_mask[ex >> 6] >> (ex & 63)) & 1) != 0;
                        if is_fetching {
                            nvme_c += hits;
                        } else if cold_moe
                            .tail_cache
                            .as_ref()
                            .and_then(|tc| tc.peek_slot(il, ex))
                            .is_some()
                        {
                            gtt_c += hits;
                        } else {
                            ddr_c += hits;
                        }
                    }
                    airig_trace::with_active_collector(|c| {
                        if il < c.layers.len() {
                            c.layers[il].gtt_tail_cpu_hits += gtt_c;
                            c.layers[il].ddr5_cpu_hits += ddr_c;
                            c.layers[il].nvme_cold_misses += nvme_c;
                        }
                    });
                }

                let stage_tiles = dsv41_stage_threads();
                let mut pci_res: Result<(u64, u64), ModelError> = Ok((0, 0));
                let mut io_res: Result<(), ModelError> = Ok(());

                let Dsv41ColdMoeGpu {
                    bufs,
                    staging_aligned_base,
                    slot_cap_bytes,
                    hdr_bytes,
                    h2d_stream,
                    h2d_gu_ev,
                    h2d_ev,
                    comp_ev,
                    promo_war_ev,
                    slot_used,
                    hslot_h2d_ev,
                    hslot_used,
                    rb_e2s_host,
                    rb_gm_e2s_host,
                    rb_comb_e2s_host,
                    rb_hdr_ev,
                    rb_gm_ev,
                    rb_hdr_used,
                    rb_gm_used,
                    rb_ring_cursor,
                    packer_pool,
                    direct_io,
                    tail_cache,
                    ..
                } = cold_moe;

                let mut pci_ctx = PciStageCtx {
                    bufs,
                    staging_aligned_base: *staging_aligned_base,
                    slot_cap_bytes: *slot_cap_bytes,
                    hdr_bytes: *hdr_bytes,
                    h2d_stream,
                    h2d_gu_ev,
                    h2d_ev,
                    comp_ev,
                    promo_war_ev,
                    slot_used,
                    hslot_h2d_ev,
                    hslot_used,
                    rb_e2s_host,
                    rb_gm_e2s_host,
                    rb_comb_e2s_host,
                    rb_hdr_ev,
                    rb_gm_ev,
                    rb_hdr_used,
                    rb_gm_used,
                    rb_ring_cursor,
                    tail_layer_base_addr: tail_cache.as_ref().map_or(0, |tc| tc.slot_addr(il, 0)),
                    tail_layer_stride: tail_cache.as_ref().map_or(0, |tc| tc.layer_stride[il]),
                    slot_idx: if p2b_did_compute { il + 1 } else { il },
                };
                let mut gpu_sc = PciGpuScratch {
                    top_idx: &scratch.top_idx,
                    top_wts: &scratch.top_wts,
                    cur_norm: &scratch.cur_norm,
                    act_slots: &mut scratch.act_slots,
                    bkt_offs: &mut scratch.bkt_offs,
                    bkt_assigns: &mut scratch.bkt_assigns,
                    d_n_act: &mut scratch.d_n_act,
                    d_miss: &mut scratch.d_miss,
                    work0: &mut scratch.work0,
                    work1: &mut scratch.work1,
                    moe_out_tmp: &mut scratch.moe_out_tmp,
                    sub_out: &mut scratch.sub_out,
                    sub_out_off: 0,
                };

                let h_cur = &scratch.h_cur.as_slice()[..cur_len];
                let h_u32 = scratch.h_moe_xfer.as_slice();
                let h_top_idx = unsafe {
                    std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                };
                let h_top_wts = unsafe {
                    std::slice::from_raw_parts(
                        h_u32[1 + topk_len..].as_ptr() as *const f32,
                        topk_len,
                    )
                };
                let out_buf = &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len];
                let cpu_e2s_slice = &cpu_e2s[..e2s_len];
                let tc_ref = tail_cache.as_ref();
                let mut tr_topup = if p2b_did_compute { None } else { trace_ring.as_deref_mut() };

                let n_eval = stage_runner.run_scoped(
                    || {
                        pci_res = enqueue_regime_b_pci_and_compute_pipelined(
                            k,
                            stream,
                            tr_topup.as_deref_mut(),
                            il,
                            gm,
                            &mut pci_ctx,
                            cpu_moe,
                            packer_pool,
                            stage_tiles,
                            &mut gpu_sc,
                            hp,
                            gpu_pci_slice,
                            tok_hits,
                            nt,
                            stamp,
                            clamp_exp,
                        );
                    },
                    || {
                        if let Some(tc) = tc_ref {
                            if has_io {
                                let mut waited = false;
                                let res = moe_ffn_cpu_missed_aos_clamped_async_cold(
                                    h_cur,
                                    h_top_idx,
                                    h_top_wts,
                                    cpu_e2s_slice,
                                    nt,
                                    hp.n_expert_used,
                                    cpu_moe.qt_gate,
                                    g_slice,
                                    cpu_moe.qt_up,
                                    u_slice,
                                    cpu_moe.qt_down,
                                    d_slice,
                                    N_EMBD,
                                    hp.n_ff_exp,
                                    cpu_pool,
                                    out_buf,
                                    None,
                                    Some(ColdExpertAosRef {
                                        packed: tc.layer_slice(il),
                                        slot_stride: tc.layer_stride[il],
                                        exp_to_cold: &tc.exp_to_cold[..n_exp_u],
                                    }),
                                    clamp_exp,
                                    Some(&fetching_mask),
                                    || {
                                        if !waited {
                                            waited = true;
                                            io_res = direct_io.wait_batch();
                                        }
                                    },
                                );
                                if !waited {
                                    io_res = direct_io.wait_batch();
                                }
                                res
                            } else {
                                moe_ffn_cpu_missed_aos_clamped(
                                    h_cur,
                                    h_top_idx,
                                    h_top_wts,
                                    cpu_e2s_slice,
                                    nt,
                                    hp.n_expert_used,
                                    cpu_moe.qt_gate,
                                    g_slice,
                                    cpu_moe.qt_up,
                                    u_slice,
                                    cpu_moe.qt_down,
                                    d_slice,
                                    N_EMBD,
                                    hp.n_ff_exp,
                                    cpu_pool,
                                    out_buf,
                                    None,
                                    Some(ColdExpertAosRef {
                                        packed: tc.layer_slice(il),
                                        slot_stride: tc.layer_stride[il],
                                        exp_to_cold: &tc.exp_to_cold[..n_exp_u],
                                    }),
                                    clamp_exp,
                                )
                            }
                        } else {
                            moe_ffn_cpu_missed_ext_clamped(
                                h_cur,
                                h_top_idx,
                                h_top_wts,
                                cpu_e2s_slice,
                                nt,
                                hp.n_expert_used,
                                cpu_moe.qt_gate,
                                g_slice,
                                cpu_moe.qt_up,
                                u_slice,
                                cpu_moe.qt_down,
                                d_slice,
                                N_EMBD,
                                hp.n_ff_exp,
                                cpu_pool,
                                out_buf,
                                None,
                                None,
                                clamp_exp,
                            )
                        }
                    },
                );

                let (pci_t0, enq_ns) = pci_res?;
                io_res?;
                if airig_trace::trace_enabled() {
                    let est_dma_ns = enq_ns.max(((p_bytes_total as f64) / 24.7) as u64);
                    airig_trace::with_active_collector(|c| {
                        c.push_span_abs(
                            airig_trace::TraceLane::PcieSdma,
                            "regime_b_pcie_h2d",
                            pci_t0,
                            pci_t0 + est_dma_ns,
                            Some(il as u16),
                            p_bytes_total,
                            gpu_pci_slice.len() as u32,
                        );
                    });
                }
                if n_eval > 0 {
                    k.add(
                        stream,
                        scratch.sub_out.as_ptr(),
                        scratch.h_cpu_moe[il & 1].as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        cur_len as i32,
                    )?;
                }
                return Ok(());
            }

            // Non-overlapped pipelined path (zero-copy only, no CPU misses, or overlap disabled):
            // still launches GPU `moe_gate_up` immediately after `h2d_gu_ev` before staging `down`.
            let (pci_t0, enq_ns) = {
                let Dsv41ColdMoeGpu {
                    bufs,
                    staging_aligned_base,
                    slot_cap_bytes,
                    hdr_bytes,
                    h2d_stream,
                    h2d_gu_ev,
                    h2d_ev,
                    comp_ev,
                    promo_war_ev,
                    slot_used,
                    hslot_h2d_ev,
                    hslot_used,
                    rb_e2s_host,
                    rb_gm_e2s_host,
                    rb_comb_e2s_host,
                    rb_hdr_ev,
                    rb_gm_ev,
                    rb_hdr_used,
                    rb_gm_used,
                    rb_ring_cursor,
                    tail_cache,
                    ..
                } = cold_moe;
                let mut pci_ctx = PciStageCtx {
                    bufs,
                    staging_aligned_base: *staging_aligned_base,
                    slot_cap_bytes: *slot_cap_bytes,
                    hdr_bytes: *hdr_bytes,
                    h2d_stream,
                    h2d_gu_ev,
                    h2d_ev,
                    comp_ev,
                    promo_war_ev,
                    slot_used,
                    hslot_h2d_ev,
                    hslot_used,
                    rb_e2s_host,
                    rb_gm_e2s_host,
                    rb_comb_e2s_host,
                    rb_hdr_ev,
                    rb_gm_ev,
                    rb_hdr_used,
                    rb_gm_used,
                    rb_ring_cursor,
                    tail_layer_base_addr: tail_cache.as_ref().map_or(0, |tc| tc.slot_addr(il, 0)),
                    tail_layer_stride: tail_cache.as_ref().map_or(0, |tc| tc.layer_stride[il]),
                    slot_idx: if p2b_did_compute { il + 1 } else { il },
                };
                let mut gpu_sc = PciGpuScratch {
                    top_idx: &scratch.top_idx,
                    top_wts: &scratch.top_wts,
                    cur_norm: &scratch.cur_norm,
                    act_slots: &mut scratch.act_slots,
                    bkt_offs: &mut scratch.bkt_offs,
                    bkt_assigns: &mut scratch.bkt_assigns,
                    d_n_act: &mut scratch.d_n_act,
                    d_miss: &mut scratch.d_miss,
                    work0: &mut scratch.work0,
                    work1: &mut scratch.work1,
                    moe_out_tmp: &mut scratch.moe_out_tmp,
                    sub_out: &mut scratch.sub_out,
                    sub_out_off: 0,
                };
                let mut tr_topup = if p2b_did_compute { None } else { trace_ring.as_deref_mut() };
                enqueue_regime_b_pci_and_compute_pipelined(
                    k,
                    stream,
                    tr_topup.as_deref_mut(),
                    il,
                    gm,
                    &mut pci_ctx,
                    cpu_moe,
                    cpu_pool,
                    8,
                    &mut gpu_sc,
                    hp,
                    gpu_pci_slice,
                    tok_hits,
                    nt,
                    stamp,
                    clamp_exp,
                )?
            };
            if airig_trace::trace_enabled() {
                let est_dma_ns = enq_ns.max(((p_bytes_total as f64) / 24.7) as u64);
                airig_trace::with_active_collector(|c| {
                    c.push_span_abs(
                        airig_trace::TraceLane::PcieSdma,
                        "regime_b_pcie_h2d",
                        pci_t0,
                        pci_t0 + est_dma_ns,
                        Some(il as u16),
                        p_bytes_total,
                        gpu_pci_slice.len() as u32,
                    );
                });
            }
        }
    }

    // 5. Concurrently evaluate remaining CPU misses + async `io_uring` cold NVMe misses on 8-core Zen 4 AVX-512.
    //    Fast bypass when pre-streamed / split-join GPU experts already covered 100% of `unique_misses`!
    let any_cpu_miss = unique_misses
        .iter()
        .any(|&ex| ex >= e2s_len || cpu_e2s[ex] < 0);
    if airig_trace::trace_enabled() {
        let mut gtt_c = 0u64;
        let mut ddr_c = 0u64;
        let mut nvme_c = 0u64;
        for &ex in unique_misses {
            if ex < e2s_len && cpu_e2s[ex] >= 0 {
                continue;
            }
            let hits = tok_hits.get(ex).copied().unwrap_or(1).max(1) as u64;
            let is_fetching = ex < 512 && ((fetching_mask[ex >> 6] >> (ex & 63)) & 1) != 0;
            if is_fetching {
                nvme_c += hits;
            } else if cold_moe
                .tail_cache
                .as_ref()
                .and_then(|tc| tc.peek_slot(il, ex))
                .is_some()
            {
                gtt_c += hits;
            } else {
                ddr_c += hits;
            }
        }
        airig_trace::with_active_collector(|c| {
            if il < c.layers.len() {
                c.layers[il].gtt_tail_cpu_hits += gtt_c;
                c.layers[il].ddr5_cpu_hits += ddr_c;
                c.layers[il].nvme_cold_misses += nvme_c;
            }
        });
    }
    if !any_cpu_miss {
        if has_io {
            cold_moe.direct_io.wait_batch()?;
        }
        return Ok(());
    }

    let h_cur = &scratch.h_cur.as_slice()[..cur_len];
    let h_u32 = scratch.h_moe_xfer.as_slice();
    let h_top_idx =
        unsafe { std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len) };
    let h_top_wts = unsafe {
        std::slice::from_raw_parts(h_u32[1 + topk_len..].as_ptr() as *const f32, topk_len)
    };
    let out_buf = &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len];
    let cpu_e2s_slice = &cpu_e2s[..e2s_len];
    let n_eval = if cold_moe.tail_cache.is_none() {
        moe_ffn_cpu_missed_ext_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            cpu_e2s_slice,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            g_slice,
            cpu_moe.qt_up,
            u_slice,
            cpu_moe.qt_down,
            d_slice,
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            None,
            clamp_exp,
        )
    } else if has_io {
        let mut waited = false;
        let mut io_res: Result<(), ModelError> = Ok(());
        let tc = cold_moe.tail_cache.as_ref().unwrap();
        let dio = &mut cold_moe.direct_io;
        let res = moe_ffn_cpu_missed_aos_clamped_async_cold(
            h_cur,
            h_top_idx,
            h_top_wts,
            cpu_e2s_slice,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            g_slice,
            cpu_moe.qt_up,
            u_slice,
            cpu_moe.qt_down,
            d_slice,
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
            Some(&fetching_mask),
            || {
                if !waited {
                    waited = true;
                    io_res = dio.wait_batch();
                }
            },
        );
        if !waited {
            io_res = dio.wait_batch();
        }
        io_res?;
        res
    } else {
        let tc = cold_moe.tail_cache.as_ref().unwrap();
        moe_ffn_cpu_missed_aos_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            cpu_e2s_slice,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            g_slice,
            cpu_moe.qt_up,
            u_slice,
            cpu_moe.qt_down,
            d_slice,
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
        )
    };
    if n_eval > 0 {
        k.add(
            stream,
            scratch.sub_out.as_ptr(),
            scratch.h_cpu_moe[il & 1].as_ptr(),
            scratch.sub_out.as_mut_ptr(),
            cur_len as i32,
        )?;
    }
    Ok(())
}

struct PingPongBgEvalResult {
    n_eval: usize,
    cpu_t0: u64,
    cpu_t1: u64,
    cpu_bytes: u64,
    nvme_t0: u64,
    nvme_t1: u64,
    nvme_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn eval_regime_b_missed_with_tail_cache_traced(
    il: usize,
    tail_cache: &mut Option<Dsv41DecodeTailCache>,
    direct_io: &mut Dsv41DirectIoPool,
    sidecar: Option<&Dsv41ColdSidecar>,
    cpu_moe: &Dsv41CpuMoeRef,
    cpu_pool: &PinnedPool,
    hp: &DeepSeekV41HyperParams,
    h_cur: &[f32],
    h_top_idx: &[i32],
    h_top_wts: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    out_buf: &mut [f32],
    clamp_exp: f32,
) -> Result<PingPongBgEvalResult, ModelError> {
    let trace_on = airig_trace::layer_trace_enabled();
    let n_exp_u = hp.n_expert.min(512);
    let grb = cpu_moe.qt_gate.row_bytes(N_EMBD);
    let urb = cpu_moe.qt_up.row_bytes(N_EMBD);
    let drb = cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
    let g_eb = hp.n_ff_exp * grb;
    let u_eb = hp.n_ff_exp * urb;
    let d_eb = N_EMBD * drb;
    let raw_eb = g_eb + u_eb + d_eb;
    let exp_bytes_4k = raw_eb.max(4096).next_multiple_of(4096);

    if tail_cache.is_none() {
        let cpu_t0 = if trace_on { airig_trace::mono_now_ns() } else { 0 };
        let n_eval = moe_ffn_cpu_missed_ext_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            None,
            clamp_exp,
        );
        let cpu_t1 = if trace_on { airig_trace::mono_now_ns() } else { 0 };
        return Ok(PingPongBgEvalResult {
            n_eval,
            cpu_t0,
            cpu_t1,
            cpu_bytes: (n_eval as u64) * (raw_eb as u64),
            nvme_t0: 0,
            nvme_t1: 0,
            nvme_bytes: 0,
        });
    }

    let mut q0_jobs: Vec<DirectReadJob> = Vec::new();
    let mut q1_jobs: Vec<DirectReadJob> = Vec::new();
    let mut fetching_mask = [0u64; 8];
    let mut uniq_missed = 0u64;
    let mut fetched_exps = 0u64;
    {
        let tc = tail_cache.as_mut().unwrap();
        let stamp = tc.next_stamp(il);
        tc.exp_to_cold[..n_exp_u].fill(-1);
        let top_k_u = hp.n_expert_used.max(1);
        let mut tok_hits = [0u8; 512];
        let mut anchor_mask = [0u64; 8];
        for (idx, &ex_i) in h_top_idx.iter().enumerate() {
            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                let ex = ex_i as usize;
                if exp_to_gpu_slot[ex] < 0 {
                    tok_hits[ex] = tok_hits[ex].saturating_add(1);
                    if idx < top_k_u {
                        anchor_mask[ex >> 6] |= 1u64 << (ex & 63);
                    }
                }
            }
        }
        let mut seen = [0u64; 8];
        let mut to_fetch: Vec<(usize, bool)> = Vec::new();
        for &ex_i in h_top_idx {
            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                let ex = ex_i as usize;
                if exp_to_gpu_slot[ex] >= 0 {
                    continue;
                }
                let w = ex >> 6;
                let bit = 1u64 << (ex & 63);
                if (seen[w] & bit) != 0 {
                    continue;
                }
                seen[w] |= bit;
                uniq_missed += 1;
                if cpu_moe.is_ddr_warm(ex) {
                    continue;
                }
                let high_val = nt == 1 || tok_hits[ex] >= 2 || (anchor_mask[w] & bit) != 0;
                if let Some(s) = tc.lookup_and_touch(il, ex, stamp, high_val) {
                    tc.exp_to_cold[ex] = s as i32;
                } else {
                    to_fetch.push((ex, high_val));
                }
            }
        }
        if !to_fetch.is_empty() {
            to_fetch.sort_unstable_by_key(|&(ex, _)| ex);
            fetched_exps = to_fetch.len() as u64;
            for &(ex, high_val) in &to_fetch {
                let slot = tc.alloc_victim(il, stamp);
                let dst_ptr = tc.slot_addr(il, slot);
                let used_sidecar = if let Some(sc) = sidecar {
                    let ent = sc.get(il, ex);
                    if ent.is_present() && (ent.len_4k as usize) * 4096 == exp_bytes_4k {
                        let job = DirectReadJob {
                            source: DirectReadSource::SidecarStripe(ent.stripe),
                            abs_off: ent.abs_off_bytes(),
                            dst_addr: dst_ptr,
                            len: exp_bytes_4k,
                        };
                        if ent.stripe == 1 {
                            q1_jobs.push(job);
                        } else {
                            q0_jobs.push(job);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_sidecar {
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
                        abs_off: cpu_moe.gate_abs_off + ex * g_eb,
                        dst_addr: dst_ptr,
                        len: g_eb,
                    });
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
                        abs_off: cpu_moe.up_abs_off + ex * u_eb,
                        dst_addr: dst_ptr + g_eb,
                        len: u_eb,
                    });
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
                        abs_off: cpu_moe.down_abs_off + ex * d_eb,
                        dst_addr: dst_ptr + g_eb + u_eb,
                        len: d_eb,
                    });
                }
                tc.commit_slot(il, slot, ex, stamp, high_val);
                tc.exp_to_cold[ex] = slot as i32;
                let w = ex >> 6;
                if w < fetching_mask.len() {
                    fetching_mask[w] |= 1u64 << (ex & 63);
                }
            }
        }
    }

    let has_io = !q0_jobs.is_empty() || !q1_jobs.is_empty();
    let mut nvme_t0 = 0u64;
    let mut nvme_t1 = 0u64;
    if has_io {
        q0_jobs.sort_unstable_by_key(|j| (match j.source {
            DirectReadSource::GgufShard(s) => s,
            DirectReadSource::SidecarStripe(_) => usize::MAX,
        }, j.abs_off));
        q1_jobs.sort_unstable_by_key(|j| j.abs_off);
        direct_io.start_batch(q0_jobs, q1_jobs)?;
    }

    let cpu_t0 = if trace_on { airig_trace::mono_now_ns() } else { 0 };
    let n_eval = if has_io {
        let mut waited = false;
        let mut io_res: Result<(), ModelError> = Ok(());
        let tc = tail_cache.as_ref().unwrap();
        let dio = direct_io;
        let res = moe_ffn_cpu_missed_aos_clamped_async_cold(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
            Some(&fetching_mask),
            || {
                if !waited {
                    waited = true;
                    if trace_on {
                        nvme_t0 = airig_trace::mono_now_ns();
                    }
                    io_res = dio.wait_batch();
                    if trace_on {
                        nvme_t1 = airig_trace::mono_now_ns();
                    }
                }
            },
        );
        if !waited {
            if trace_on {
                nvme_t0 = airig_trace::mono_now_ns();
            }
            io_res = dio.wait_batch();
            if trace_on {
                nvme_t1 = airig_trace::mono_now_ns();
            }
        }
        io_res?;
        res
    } else {
        let tc = tail_cache.as_ref().unwrap();
        moe_ffn_cpu_missed_aos_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
        )
    };
    let cpu_t1 = if trace_on { airig_trace::mono_now_ns() } else { 0 };
    Ok(PingPongBgEvalResult {
        n_eval,
        cpu_t0,
        cpu_t1,
        cpu_bytes: uniq_missed * (raw_eb as u64),
        nvme_t0,
        nvme_t1,
        nvme_bytes: fetched_exps * (exp_bytes_4k as u64),
    })
}

fn dsv41_pingpong_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AIRIG_DSV41_PINGPONG")
            .ok()
            .map(|v| {
                let l = v.trim().to_ascii_lowercase();
                l == "1" || l == "true" || l == "on" || l == "yes"
            })
            .unwrap_or(false)
    })
}

/// Opt-in PCIe DDR5-warm offload inside `forward_trunk_pingpong_2`.
/// Defaults to `false` because concurrent PCIe NT staging + H2D (`~18 GB/s`) contends with the
/// background 8-core Zen 4 AVX-512 worker (`~30 GB/s`) on the shared 2-channel `48 GB/s` DDR5 bus.
fn dsv41_pingpong_pci_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AIRIG_DSV41_PINGPONG_PCI")
            .ok()
            .map(|v| {
                let l = v.trim().to_ascii_lowercase();
                l == "1" || l == "true" || l == "on" || l == "yes"
            })
            .unwrap_or(false)
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_regime_b_missed_with_tail_cache(
    il: usize,
    cold_moe: &mut Dsv41ColdMoeGpu,
    cpu_moe: &Dsv41CpuMoeRef,
    cpu_pool: &PinnedPool,
    hp: &DeepSeekV41HyperParams,
    h_cur: &[f32],
    h_top_idx: &[i32],
    h_top_wts: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    out_buf: &mut [f32],
    calib_active: bool,
    clamp_exp: f32,
) -> Result<usize, ModelError> {
    if calib_active || cold_moe.tail_cache.is_none() {
        return Ok(moe_ffn_cpu_missed_ext_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            None,
            clamp_exp,
        ));
    }

    let n_exp_u = hp.n_expert.min(512);
    let grb = cpu_moe.qt_gate.row_bytes(N_EMBD);
    let urb = cpu_moe.qt_up.row_bytes(N_EMBD);
    let drb = cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
    let g_eb = hp.n_ff_exp * grb;
    let u_eb = hp.n_ff_exp * urb;
    let d_eb = N_EMBD * drb;
    let raw_eb = g_eb + u_eb + d_eb;
    let exp_bytes_4k = raw_eb.max(4096).next_multiple_of(4096);

    let mut q0_jobs: Vec<DirectReadJob> = Vec::new();
    let mut q1_jobs: Vec<DirectReadJob> = Vec::new();
    let mut fetching_mask = [0u64; 8];
    {
        let tc = cold_moe.tail_cache.as_mut().unwrap();
        let stamp = tc.next_stamp(il);
        tc.exp_to_cold[..n_exp_u].fill(-1);
        let top_k_u = hp.n_expert_used.max(1);
        let mut tok_hits = [0u8; 512];
        let mut anchor_mask = [0u64; 8];
        for (idx, &ex_i) in h_top_idx.iter().enumerate() {
            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                let ex = ex_i as usize;
                if exp_to_gpu_slot[ex] < 0 {
                    tok_hits[ex] = tok_hits[ex].saturating_add(1);
                    if idx < top_k_u {
                        anchor_mask[ex >> 6] |= 1u64 << (ex & 63);
                    }
                }
            }
        }
        let mut seen = [0u64; 8];
        let mut to_fetch: Vec<(usize, bool)> = Vec::new();
        for &ex_i in h_top_idx {
            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                let ex = ex_i as usize;
                if exp_to_gpu_slot[ex] >= 0 {
                    continue;
                }
                let w = ex >> 6;
                let bit = 1u64 << (ex & 63);
                if (seen[w] & bit) != 0 {
                    continue;
                }
                seen[w] |= bit;
                if cpu_moe.is_ddr_warm(ex) {
                    continue;
                }
                let high_val = nt == 1 || tok_hits[ex] >= 2 || (anchor_mask[w] & bit) != 0;
                if let Some(s) = tc.lookup_and_touch(il, ex, stamp, high_val) {
                    tc.exp_to_cold[ex] = s as i32;
                } else {
                    to_fetch.push((ex, high_val));
                }
            }
        }
        if !to_fetch.is_empty() {
            to_fetch.sort_unstable_by_key(|&(ex, _)| ex);
            for &(ex, high_val) in &to_fetch {
                let slot = tc.alloc_victim(il, stamp);
                let dst_ptr = tc.slot_addr(il, slot);
                let used_sidecar = if let Some(ref sc) = cold_moe.sidecar {
                    let ent = sc.get(il, ex);
                    if ent.is_present() && (ent.len_4k as usize) * 4096 == exp_bytes_4k {
                        let job = DirectReadJob {
                            source: DirectReadSource::SidecarStripe(ent.stripe),
                            abs_off: ent.abs_off_bytes(),
                            dst_addr: dst_ptr,
                            len: exp_bytes_4k,
                        };
                        if ent.stripe == 1 {
                            q1_jobs.push(job);
                        } else {
                            q0_jobs.push(job);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_sidecar {
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.gate_shard as usize),
                        abs_off: cpu_moe.gate_abs_off + ex * g_eb,
                        dst_addr: dst_ptr,
                        len: g_eb,
                    });
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.up_shard as usize),
                        abs_off: cpu_moe.up_abs_off + ex * u_eb,
                        dst_addr: dst_ptr + g_eb,
                        len: u_eb,
                    });
                    q0_jobs.push(DirectReadJob {
                        source: DirectReadSource::GgufShard(cpu_moe.down_shard as usize),
                        abs_off: cpu_moe.down_abs_off + ex * d_eb,
                        dst_addr: dst_ptr + g_eb + u_eb,
                        len: d_eb,
                    });
                }
                tc.commit_slot(il, slot, ex, stamp, high_val);
                tc.exp_to_cold[ex] = slot as i32;
                let w = ex >> 6;
                if w < fetching_mask.len() {
                    fetching_mask[w] |= 1u64 << (ex & 63);
                }
            }
        }
    }

    let has_io = !q0_jobs.is_empty() || !q1_jobs.is_empty();
    if has_io {
        q0_jobs.sort_unstable_by_key(|j| (match j.source {
            DirectReadSource::GgufShard(s) => s,
            DirectReadSource::SidecarStripe(_) => usize::MAX,
        }, j.abs_off));
        q1_jobs.sort_unstable_by_key(|j| j.abs_off);
        cold_moe.direct_io.start_batch(q0_jobs, q1_jobs)?;
    }

    let n_eval = if has_io {
        let mut waited = false;
        let mut io_res: Result<(), ModelError> = Ok(());
        let tc = cold_moe.tail_cache.as_ref().unwrap();
        let dio = &mut cold_moe.direct_io;
        let res = moe_ffn_cpu_missed_aos_clamped_async_cold(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
            Some(&fetching_mask),
            || {
                if !waited {
                    waited = true;
                    io_res = dio.wait_batch();
                }
            },
        );
        if !waited {
            io_res = dio.wait_batch();
        }
        io_res?;
        res
    } else {
        let tc = cold_moe.tail_cache.as_ref().unwrap();
        moe_ffn_cpu_missed_aos_clamped(
            h_cur,
            h_top_idx,
            h_top_wts,
            exp_to_gpu_slot,
            nt,
            hp.n_expert_used,
            cpu_moe.qt_gate,
            cpu_moe.gate_slice(),
            cpu_moe.qt_up,
            cpu_moe.up_slice(),
            cpu_moe.qt_down,
            cpu_moe.down_slice(),
            N_EMBD,
            hp.n_ff_exp,
            cpu_pool,
            out_buf,
            None,
            Some(ColdExpertAosRef {
                packed: tc.layer_slice(il),
                slot_stride: tc.layer_stride[il],
                exp_to_cold: &tc.exp_to_cold[..n_exp_u],
            }),
            clamp_exp,
        )
    };
    Ok(n_eval)
}

#[allow(clippy::too_many_arguments)]
fn page_missed_experts_pool(
    stream: &HipStream,
    gpu_moe: &mut Dsv41GpuMoeWeights,
    cpu_moe: &Dsv41CpuMoeRef,
    staging: &mut PinnedHostBuffer<u8>,
    cpu_pool: &PinnedPool,
    protect_stamp: Option<u32>,
    to_page: &[usize],
    il: usize,
    tail_cache: Option<&Dsv41DecodeTailCache>,
) -> Result<usize, ModelError> {
    if to_page.is_empty() {
        return Ok(0);
    }
    gpu_moe.wait_promo_on(stream)?;
    let g_eb = gpu_moe.gate_exp_stride;
    let u_eb = gpu_moe.up_exp_stride;
    let d_eb = gpu_moe.down_exp_stride;
    let exp_total = g_eb + u_eb + d_eb;
    let cap = (staging.as_slice().len() / exp_total).max(1);
    let victims = gpu_moe.alloc_victims(to_page.len(), protect_stamp);
    let to_page = &to_page[..victims.len().min(to_page.len())];
    if to_page.is_empty() {
        return Ok(0);
    }

    let g_ptr = cpu_moe.gate_slice().as_ptr() as usize;
    let u_ptr = cpu_moe.up_slice().as_ptr() as usize;
    let d_ptr = cpu_moe.down_slice().as_ptr() as usize;
    let tc_meta: Option<(usize, usize, &[i32])> = tail_cache.map(|tc| {
        let base_key = il * tc.n_expert;
        let end_key = (base_key + tc.n_expert).min(tc.key_to_slot.len());
        (
            tc.layer_slice(il).as_ptr() as usize,
            tc.layer_stride[il],
            &tc.key_to_slot[base_key..end_key],
        )
    });

    for (ci, chunk) in to_page.chunks(cap).enumerate() {
        if ci > 0 {
            stream.synchronize()?;
        }
        let b = chunk.len();
        let stg_addr = staging.as_mut_slice().as_mut_ptr() as usize;
        let copy_one = |i: usize, ex: usize| {
            let base_ptr = unsafe { (stg_addr as *mut u8).add(i * exp_total) };
            if let Some((tc_base, tc_stride, tc_k2s)) = tc_meta
                && let Some(&tslot) = tc_k2s.get(ex)
                && tslot >= 0
            {
                let src_ptr = (tc_base + (tslot as usize) * tc_stride) as *const u8;
                unsafe {
                    std::ptr::copy_nonoverlapping(src_ptr, base_ptr, exp_total);
                }
                return;
            }
            unsafe {
                std::ptr::copy_nonoverlapping((g_ptr as *const u8).add(ex * g_eb), base_ptr, g_eb);
                std::ptr::copy_nonoverlapping((u_ptr as *const u8).add(ex * u_eb), base_ptr.add(g_eb), u_eb);
                std::ptr::copy_nonoverlapping((d_ptr as *const u8).add(ex * d_eb), base_ptr.add(g_eb + u_eb), d_eb);
            }
        };
        if b >= 3 {
            cpu_pool.dispatch(b, |i| copy_one(i, chunk[i]));
        } else {
            for (i, &ex) in chunk.iter().enumerate() {
                copy_one(i, ex);
            }
        }
        let stg = staging.as_slice();
        for (i, &ex) in chunk.iter().enumerate() {
            let victim = victims[ci * cap + i];
            let old_ex = gpu_moe.slot_to_exp[victim] as usize;
            gpu_moe.exp_to_slot_host[old_ex] = -1;
            if dsv41_comb_is_bank_b(gpu_moe.combined_e2s_host[old_ex]) {
                gpu_moe.combined_e2s_host[old_ex] = -1;
            }
            gpu_moe.exp_to_slot_host[ex] = victim as i32;
            gpu_moe.combined_e2s_host[ex] = victim as i32;
            gpu_moe.slot_to_exp[victim] = ex as u16;
            let base = i * exp_total;
            gpu_moe.gate.buf.copy_chunk_from_host(victim * g_eb, &stg[base..base + g_eb], stream)?;
            gpu_moe.up.buf.copy_chunk_from_host(victim * u_eb, &stg[base + g_eb..base + g_eb + u_eb], stream)?;
            gpu_moe.down.buf.copy_chunk_from_host(victim * d_eb, &stg[base + g_eb + u_eb..base + exp_total], stream)?;
        }
    }
    gpu_moe.exp_to_slot.copy_chunk_from_host(0, &gpu_moe.exp_to_slot_host, stream)?;
    gpu_moe.combined_e2s.copy_chunk_from_host(0, &gpu_moe.combined_e2s_host, stream)?;
    Ok(to_page.len())
}

fn read_mem_total_bytes() -> usize {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(64 * 1024 * 1024);
                return kb * 1024;
            }
        }
    }
    64usize * 1024 * 1024 * 1024
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn gemm_f32_exact(
    k: &HipKernels,
    stream: &HipStream,
    t: &Dsv41Tensor,
    x: *const f32,
    y: *mut f32,
    n_rows: i32,
    n_cols: i32,
    nt: u32,
) -> Result<(), ModelError> {
    if t.qt == QuantType::F32 && nt > 16 {
        k.gemm_f32_tiled(stream, t.as_f32_ptr(), x, y, n_rows, n_cols, nt)?;
    } else {
        k.gemm_quant(stream, t.as_u8_ptr(), x, y, n_rows, n_cols, t.qt, nt)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_clamped_shexp_add(
    k: &HipKernels,
    stream: &HipStream,
    gate: &Dsv41Tensor,
    up: &Dsv41Tensor,
    down: &Dsv41Tensor,
    cur_norm: &DeviceBuffer<f32>,
    shexp_g: *mut f32,
    shexp_u: *mut f32,
    shexp_o: *mut f32,
    acc_out: *mut f32,
    n_embd: i32,
    nt: i32,
    limit: f32,
    down_lora: Option<&GpuLoraPair>,
) -> Result<(), ModelError> {
    let nt_u = nt as u32;
    let n_ff = gate.ne1 as i32;
    if nt <= 16 && (gate.ne0 % 8 == 0) {
        k.shexp_gate_up_glu_mt_clamped(
            stream,
            gate.as_u8_ptr(),
            up.as_u8_ptr(),
            cur_norm.as_ptr(),
            shexp_g,
            n_ff,
            gate.ne0 as i32,
            gate.qt,
            up.qt,
            nt,
            limit,
        )?;
    } else {
        k.gemm_quant(stream, gate.as_u8_ptr(), cur_norm.as_ptr(), shexp_g, n_ff, gate.ne0 as i32, gate.qt, nt_u)?;
        k.gemm_quant(stream, up.as_u8_ptr(), cur_norm.as_ptr(), shexp_u, n_ff, up.ne0 as i32, up.qt, nt_u)?;
        k.silu_glu_clamped(stream, shexp_g, shexp_u, shexp_g, nt * n_ff, limit)?;
    }
    if nt <= 12
        && (n_embd % 8 == 0)
        && (n_ff % 128 == 0)
        && matches!(down.qt, QuantType::Q8_0 | QuantType::BF16 | QuantType::Q6_K)
    {
        k.shexp_down_sigmoid_acc_mt(
            stream,
            down.as_u8_ptr(),
            shexp_g as *const f32,
            std::ptr::null(),
            acc_out,
            n_embd,
            n_ff,
            down.qt,
            nt,
        )?;
        if let Some(lp) = down_lora {
            lp.apply(k, stream, shexp_g, acc_out, nt)?;
        }
    } else {
        k.gemm_quant(stream, down.as_u8_ptr(), shexp_g, shexp_o, n_embd, down.ne0 as i32, down.qt, nt_u)?;
        if let Some(lp) = down_lora {
            lp.apply(k, stream, shexp_g, shexp_o, nt)?;
        }
        k.add(stream, acc_out, shexp_o, acc_out, nt * n_embd)?;
    }
    Ok(())
}

fn discover_engram_path(cfg: &EngineConfig) -> Option<PathBuf> {
    if let Some(ref p) = cfg.engram_path
        && p.exists()
    {
        return Some(p.clone());
    }
    if let Ok(raw) = std::env::var("AIRIG_ENGRAM_PATH") {
        let p = PathBuf::from(raw.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(s0) = cfg.model_shards.first() {
        for anc in s0.ancestors().skip(1).take(2) {
            for sub in [anc.to_path_buf(), anc.join("engram")] {
                if let Ok(rd) = std::fs::read_dir(&sub) {
                    for ent in rd.flatten() {
                        let p = ent.path();
                        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if p.is_file() && fname.contains("engram") && fname.contains(".gguf") {
                            return Some(p);
                        }
                    }
                }
            }
        }
    }
    None
}

fn discover_dspark_path(cfg: &EngineConfig, prefer_smallest_2bit: bool) -> Option<PathBuf> {
    if let Some(ref p) = cfg.mtp_path
        && p.exists()
    {
        return Some(p.clone());
    }
    for env_key in ["AIRIG_DSPARK_PATH", "AIRIG_MTP_PATH"] {
        if let Ok(raw) = std::env::var(env_key) {
            let p = PathBuf::from(raw.trim());
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Some(s0) = cfg.model_shards.first() {
        let mut cands: Vec<PathBuf> = Vec::new();
        for anc in s0.ancestors().skip(1).take(2) {
            for sub in [anc.to_path_buf(), anc.join("dspark")] {
                if let Ok(rd) = std::fs::read_dir(&sub) {
                    for ent in rd.flatten() {
                        let p = ent.path();
                        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                        if p.is_file() && fname.starts_with("dspark") && fname.ends_with(".gguf") {
                            cands.push(p);
                        }
                    }
                }
            }
        }
        if !cands.is_empty() {
            let rank = |p: &Path| -> u8 {
                let low = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if prefer_smallest_2bit {
                    if low.contains("iq2_xxs") || low.contains("q2_0") {
                        0
                    } else if low.contains("iq2_s") {
                        1
                    } else {
                        2
                    }
                } else if low.contains("iq2_s") {
                    0
                } else if low.contains("iq2_xxs") || low.contains("q2_0") {
                    1
                } else {
                    2
                }
            };
            cands.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
            return cands.into_iter().next();
        }
    }
    None
}

fn discover_harex_tail_gguf(
    cfg: &EngineConfig,
    gguf: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    is_heavy_path1: bool,
) -> Option<Box<GgufModelSet>> {
    if std::env::var("AIRIG_DISABLE_HAREX").ok().as_deref() == Some("1")
        || gguf.tensor("blk.0.ffn_gate_exps_hot.weight").is_some()
    {
        return None;
    }
    let primary_g0 = gguf.tensor("blk.0.ffn_gate_exps.weight")?;
    let mut cand_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(raw) = std::env::var("AIRIG_HAREX_TAIL_DIR")
        && !raw.trim().is_empty()
    {
        cand_dirs.push(PathBuf::from(raw.trim()));
    } else if is_heavy_path1
        && matches!(
            primary_g0.desc.quant,
            QuantType::MXFP4 | QuantType::IQ4_XS | QuantType::IQ4_NL | QuantType::Q4_K
        )
        && let Some(s0) = cfg.model_shards.first()
        && let Some(model_dir) = s0.parent()
        && let Some(parent_dir) = model_dir.parent()
    {
        for sub in ["AREX-H_TAIL", "AREX-PATH1_FAST", "AREX-IQ2_TIERED"] {
            let p = parent_dir.join(sub);
            if p != model_dir && p.is_dir() {
                cand_dirs.push(p);
            }
        }
    }

    for dir in cand_dirs {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut shards: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let low = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                p.is_file()
                    && low.ends_with(".gguf")
                    && !low.contains("engram")
                    && !low.contains("mmproj")
                    && !low.starts_with("dspark")
            })
            .collect();
        shards.sort();
        if shards.is_empty() {
            continue;
        }
        let Ok(cand) = GgufModelSet::open(&shards) else {
            continue;
        };
        let Ok(chp) = DeepSeekV41HyperParams::from_gguf(&cand) else {
            continue;
        };
        if chp.n_layer != hp.n_layer
            || chp.n_expert != hp.n_expert
            || chp.n_ff_exp != hp.n_ff_exp
        {
            continue;
        }
        let Some(cand_g0) = cand.tensor("blk.0.ffn_gate_exps.weight") else {
            continue;
        };
        if cand_g0.desc.byte_len >= primary_g0.desc.byte_len {
            continue;
        }
        // Verify all 40 layers have byte-for-byte identical AREX router weights and expert biases!
        let mut arex_aligned = true;
        for il in 0..hp.n_layer {
            let b_name = format!("blk.{il}.exp_probs_b.bias");
            let g_name = format!("blk.{il}.ffn_gate_inp.weight");
            let (Some(pb), Some(cb), Some(pg), Some(cg)) = (
                gguf.tensor(&b_name),
                cand.tensor(&b_name),
                gguf.tensor(&g_name),
                cand.tensor(&g_name),
            ) else {
                arex_aligned = false;
                break;
            };
            if pb.as_bytes() != cb.as_bytes() || pg.as_bytes() != cg.as_bytes() {
                arex_aligned = false;
                break;
            }
        }
        if !arex_aligned {
            continue;
        }
        eprintln!(
            "DeepSeekV41 H-AREX companion fast-tier mounted: {} (verified {}/{} AREX router alignment)",
            dir.display(),
            hp.n_layer,
            hp.n_layer
        );
        return Some(Box::new(cand));
    }
    None
}

fn load_dsv41_rank_table(
    cfg: &EngineConfig,
    gguf: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
) -> Vec<ExpertRankEntry> {
    let valid = |p: &Path| -> Option<Vec<ExpertRankEntry>> {
        if !p.exists() {
            return None;
        }
        let (_, n_l, n_e, entries) = load_expert_rank_table_header(p).ok()?;
        if n_l == hp.n_layer && n_e == hp.n_expert && entries.len() == hp.n_layer * hp.n_expert {
            Some(entries)
        } else {
            None
        }
    };
    if let Ok(raw) = std::env::var("AIRIG_EXPERT_RANK_PATH")
        && let Some(t) = valid(Path::new(raw.trim()))
    {
        return t;
    }
    let is_arex_sorted = matches!(
        gguf.meta("deepseek41.arex_sorted"),
        Some(MetaValue::Bool(true))
    );
    if is_arex_sorted
        && let Some(s0) = cfg.model_shards.first()
        && let Some(dir) = s0.parent()
        && let Some(t) = valid(&dir.join("expert_rank.bin"))
    {
        return t;
    }
    if let Some(ref p) = cfg.expert_rank_path
        && let Some(t) = valid(p)
    {
        return t;
    }
    if let Some(s0) = cfg.model_shards.first()
        && let Some(dir) = s0.parent()
        && let Some(t) = valid(&dir.join("expert_rank.bin"))
    {
        return t;
    }
    let candidates = [
        PathBuf::from("config/expert_rank_deepseek41.bin"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config/expert_rank_deepseek41.bin"),
    ];
    for p in candidates {
        if let Some(t) = valid(&p) {
            return t;
        }
    }
    let mut fallback = Vec::with_capacity(hp.n_layer * hp.n_expert);
    for ex in 0..hp.n_expert {
        for il in 0..hp.n_layer {
            fallback.push(ExpertRankEntry {
                layer: il as u16,
                expert: ex as u16,
            });
        }
    }
    fallback
}

unsafe fn hip_copy_htod_async<T>(
    dst: *mut T,
    src: *const T,
    elems: usize,
    stream: &HipStream,
) -> Result<(), HipError> {
    if elems == 0 {
        return Ok(());
    }
    airig_hip::runtime::check(unsafe {
        airig_hip::ffi::hipMemcpyAsync(
            dst as *mut libc::c_void,
            src as *const libc::c_void,
            elems * std::mem::size_of::<T>(),
            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        )
    })
}

unsafe fn hip_copy_d2d_f32(
    dst: *mut f32,
    src: *const f32,
    elems: usize,
    stream: &HipStream,
) -> Result<(), HipError> {
    if elems == 0 {
        return Ok(());
    }
    airig_hip::runtime::check(unsafe {
        airig_hip::ffi::hipMemcpyAsync(
            dst as *mut libc::c_void,
            src as *const libc::c_void,
            elems * std::mem::size_of::<f32>(),
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
            stream.handle,
        )
    })
}

#[cfg(all(test, target_os = "linux"))]
mod linux_uring_tests {
    use super::*;

    #[test]
    fn test_io_uring_direct_multi_chunk_read_parity() {
        let mut ring = linux_uring_dio::IoUringDirectRing::try_new()
            .expect("io_uring must initialize on Linux 6.8+/7.0+");
        let tmp_path = std::env::temp_dir().join(format!(
            "airig_dsv41_uring_dio_test_{}.bin",
            std::process::id()
        ));
        // 5 MiB + 12 KiB (exercises multi-1MiB splitting + tail 4K block)
        let total_len = 5 * 1024 * 1024 + 12 * 1024;
        let mut expected = vec![0u8; total_len];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 9)) & 0xFF) as u8;
        }
        std::fs::write(&tmp_path, &expected).unwrap();

        let sio = Dsv41ShardIo::open_path(&tmp_path).unwrap();
        assert!(sio.direct_file.is_some(), "expected O_DIRECT fd on temp fs / ext4 / nvme");
        let readers = DirectIoReaders {
            shards: vec![sio],
            sidecar_stripes: OnceLock::new(),
        };

        let mut dst = Aligned4kBuf::new(total_len);
        let jobs = vec![
            DirectReadJob {
                source: DirectReadSource::GgufShard(0),
                abs_off: 0,
                dst_addr: dst.as_mut_slice().as_mut_ptr() as usize,
                len: 3 * 1024 * 1024,
            },
            DirectReadJob {
                source: DirectReadSource::GgufShard(0),
                abs_off: 3 * 1024 * 1024,
                dst_addr: dst.as_mut_slice().as_mut_ptr() as usize + 3 * 1024 * 1024,
                len: total_len - 3 * 1024 * 1024,
            },
        ];
        let submitted = ring.try_submit_batch(&readers, &jobs, &[]).unwrap();
        assert!(submitted, "4K-aligned O_DIRECT batch should submit via io_uring");
        ring.wait_batch(&readers).unwrap();
        assert_eq!(&dst.as_slice()[..total_len], &expected[..]);

        // Unaligned request cleanly declines io_uring so worker fallback handles it
        let unaligned = vec![DirectReadJob {
            source: DirectReadSource::GgufShard(0),
            abs_off: 128,
            dst_addr: dst.as_mut_slice().as_mut_ptr() as usize,
            len: 4096,
        }];
        assert!(!ring.try_submit_batch(&readers, &unaligned, &[]).unwrap());
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_class_lru_crf_eviction_and_retention() {
        // Zero-GPU unit test using `DeviceBuffer::empty()`.
        assert!((dsv41_crf_decay(0) - 1.0).abs() < 1e-6);
        assert!((dsv41_crf_decay(128) - 0.5).abs() < 1e-6);
        assert!((dsv41_crf_decay(256) - 0.25).abs() < 1e-6);

        let mk_empty = || Dsv41Tensor {
            buf: DeviceBuffer::empty(),
            qt: QuantType::Q8_0,
            ne0: 32,
            ne1: 32,
        };
        let mut gm = Dsv41GpuMoeWeights {
            gate: mk_empty(),
            up: mk_empty(),
            down: mk_empty(),
            exp_to_slot: DeviceBuffer::empty(),
            exp_to_slot_host: vec![0, 1, 2, 3, -1, -1],
            combined_e2s: DeviceBuffer::empty(),
            combined_e2s_host: vec![0, 1, 2, 3, -1, -1],
            host_res_bits_dev: DeviceBuffer::empty(),
            host_res_bits_cached: [0u64; 8],
            slot_to_exp: vec![0, 1, 2, 3],
            // slot 0 frozen (255), slots 1..=3 adaptable
            slot_ref: vec![255, 1, 1, 1],
            slot_stamp: vec![0, 0, 7, 0],
            exp_crf: vec![6.0, 5.0, 1.6, 1.7, 0.0, 0.0],
            exp_last_step: vec![0, 10, 0, 0, 0, 0],
            crf_clock: 20,
            decode_steps: 0,
            cur_stamp: 7,
            gate_exp_stride: 32,
            up_exp_stride: 32,
            down_exp_stride: 32,
            promo_done_ev: None,
            promo_pending: std::sync::atomic::AtomicBool::new(false),
        };
        // Slot 0 is frozen (255); slot 2 is protected by stamp=7;
        // Between slot 1 (crf ~5.0, age=10, class=2 -> score=2.5) and slot 3 (crf ~1.5, age=20, class=0 -> score=20.0),
        // slot 3 MUST be chosen first!
        let vics = gm.peek_victims_crf(2, Some(7));
        assert_eq!(vics.len(), 2);
        assert_eq!(vics[0].0, 3);
        assert_eq!(vics[1].0, 1);

        // Retained CRF across evictions: touching uncached expert 4 accumulates and decays across steps.
        gm.advance_crf_clock(); // 21
        let c1 = gm.touch_crf(4, 3); // 1.0 + 0.5 = 1.5
        assert!((c1 - 1.5).abs() < 1e-5);
        gm.advance_crf_clock(); // 22
        let c2 = gm.touch_crf(4, 2); // 1.5 * 2^(-1/128) + 1.25 > 2.7
        assert!(c2 > 2.7 && c2 < 2.8);
    }

    #[test]
    fn test_psr_config_parsing_and_tail_cache_res_bits() {
        let off = Dsv41PsrConfig::from_vars(|_| None);
        assert!(!off.enabled);

        let bal = Dsv41PsrConfig::from_vars(|k| match k {
            "AIRIG_DSV41_PSR" => Some("balanced".into()),
            _ => None,
        });
        assert!(bal.enabled);
        assert!(!bal.use_probe);
        assert!(bal.lambda_vram >= bal.lambda_host && bal.lambda_host > 0.0);
        assert_eq!(bal.protect_top_j, 1);

        let turbo = Dsv41PsrConfig::from_vars(|k| match k {
            "AIRIG_DSV41_PSR" => Some("turbo".into()),
            _ => None,
        });
        assert!(turbo.enabled && !turbo.use_probe);
        assert_eq!(turbo.protect_top_j, 0);
        assert!((turbo.lambda_host - 0.55).abs() < 1e-6);
        assert!((turbo.lambda_vram - 0.72).abs() < 1e-6);

        let ov = Dsv41PsrConfig::from_vars(|k| match k {
            "AIRIG_DSV41_PSR" => Some("psr".into()),
            "AIRIG_PSR_HOST_LAMBDA" => Some("0.22".into()),
            "AIRIG_PSR_VRAM_LAMBDA" => Some("0.34".into()),
            "AIRIG_PSR_NVME_BUDGET" => Some("2".into()),
            _ => None,
        });
        assert!(ov.enabled && ov.use_probe);
        assert!((ov.lambda_host - 0.22).abs() < 1e-6);
        assert!((ov.lambda_vram - 0.34).abs() < 1e-6);
        assert_eq!(ov.nvme_budget, 2);

        let pool = PinnedPool::new(&[]);
        let mut tc = Dsv41DecodeTailCache::alloc(2, 384, &[(4096, 0, 0, 4096); 2], 2, &pool);
        assert_eq!(tc.res_bits[0], [0u64; 8]);
        let st1 = tc.next_stamp(0);
        let s0 = tc.alloc_victim(0, st1);
        tc.commit_slot(0, s0, 70, st1, true);
        let s1 = tc.alloc_victim(0, st1);
        tc.commit_slot(0, s1, 200, st1, false);
        assert_ne!(tc.res_bits[0][70 >> 6] & (1u64 << (70 & 63)), 0);
        assert_ne!(tc.res_bits[0][200 >> 6] & (1u64 << (200 & 63)), 0);

        let st2 = tc.next_stamp(0);
        tc.mark_stamp(0, s0, st2);
        let vic = tc.alloc_victim(0, st2);
        assert_eq!(vic, s1);
        assert_eq!(tc.res_bits[0][200 >> 6] & (1u64 << (200 & 63)), 0);
        assert_ne!(tc.res_bits[0][70 >> 6] & (1u64 << (70 & 63)), 0);
    }
}
