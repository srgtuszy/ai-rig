use crate::ffi;
use libc::c_void;
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use thiserror::Error;

pub const HSACO_BYTES: &[u8] = include_bytes!(env!("AIRIG_HIP_HSACO"));

#[derive(Debug, Error)]
pub enum HipError {
    #[error("HIP error {code}: {message}")]
    Api { code: i32, message: String },
    #[error("Invalid kernel name: {0}")]
    InvalidName(String),
    #[error("Host/Device size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: usize, actual: usize },
}

pub fn check(err: ffi::hipError_t) -> Result<(), HipError> {
    if err == ffi::HIP_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let p = ffi::hipGetErrorString(err);
        if p.is_null() {
            "unknown HIP error".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(HipError::Api {
        code: err,
        message: msg,
    })
}

/// Asynchronous raw Host -> Device byte copy onto `stream`.
///
/// # Safety
/// `dst_dev` and `src_host` must point to at least `bytes` valid memory.
pub unsafe fn memcpy_h2d_async(
    dst_dev: *mut u8,
    src_host: *const u8,
    bytes: usize,
    stream: &HipStream,
) -> Result<(), HipError> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::hipMemcpyAsync(
            dst_dev as *mut c_void,
            src_host as *const c_void,
            bytes,
            ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        )
    })
}

/// Asynchronous raw Device -> Host byte copy onto `stream`.
///
/// # Safety
/// `dst_host` and `src_dev` must point to at least `bytes` valid memory.
pub unsafe fn memcpy_d2h_async(
    dst_host: *mut u8,
    src_dev: *const u8,
    bytes: usize,
    stream: &HipStream,
) -> Result<(), HipError> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::hipMemcpyAsync(
            dst_host as *mut c_void,
            src_dev as *const c_void,
            bytes,
            ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        )
    })
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
}

pub struct HipContext {
    device_id: i32,
    module: ffi::hipModule_t,
}

unsafe impl Send for HipContext {}
unsafe impl Sync for HipContext {}

impl HipContext {
    pub fn init(device_id: i32) -> Result<Arc<Self>, HipError> {
        let mut count = 0i32;
        check(unsafe { ffi::hipGetDeviceCount(&mut count) })?;
        if device_id < 0 || device_id >= count {
            return Err(HipError::Api {
                code: -1,
                message: format!("HIP device {device_id} out of range (count={count})"),
            });
        }
        check(unsafe { ffi::hipSetDevice(device_id) })?;
        let mut module = ptr::null_mut();
        check(unsafe { ffi::hipModuleLoadData(&mut module, HSACO_BYTES.as_ptr() as *const c_void) })?;
        Ok(Arc::new(Self { device_id, module }))
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn bind_thread(&self) -> Result<(), HipError> {
        check(unsafe { ffi::hipSetDevice(self.device_id) })
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        check(unsafe { ffi::hipDeviceSynchronize() })
    }

    pub fn info(&self) -> Result<DeviceInfo, HipError> {
        let mut buf = [0u8; 256];
        check(unsafe {
            ffi::hipDeviceGetName(buf.as_mut_ptr() as *mut libc::c_char, 256, self.device_id)
        })?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr() as *const libc::c_char) }
            .to_string_lossy()
            .into_owned();
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { ffi::hipMemGetInfo(&mut free, &mut total) })?;
        Ok(DeviceInfo {
            device_id: self.device_id,
            name,
            total_vram_bytes: total,
            free_vram_bytes: free,
        })
    }

    pub fn function(&self, name: &str) -> Result<HipFunction, HipError> {
        let cname = CString::new(name).map_err(|_| HipError::InvalidName(name.to_owned()))?;
        let mut func = ptr::null_mut();
        check(unsafe { ffi::hipModuleGetFunction(&mut func, self.module, cname.as_ptr()) })?;
        Ok(HipFunction { handle: func })
    }
}

impl Drop for HipContext {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = unsafe { ffi::hipModuleUnload(self.module) };
        }
    }
}

#[derive(Clone, Copy)]
pub struct HipFunction {
    pub handle: ffi::hipFunction_t,
}

unsafe impl Send for HipFunction {}
unsafe impl Sync for HipFunction {}

impl HipFunction {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        check(unsafe {
            ffi::hipModuleLaunchKernel(
                self.handle,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem,
                stream.handle,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }
}

pub struct HipStream {
    pub handle: ffi::hipStream_t,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn new_non_blocking() -> Result<Self, HipError> {
        let mut handle = ptr::null_mut();
        check(unsafe { ffi::hipStreamCreateWithFlags(&mut handle, ffi::HIP_STREAM_NON_BLOCKING) })?;
        Ok(Self { handle })
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        check(unsafe { ffi::hipStreamSynchronize(self.handle) })
    }

    pub fn wait_event(&self, event: &HipEvent) -> Result<(), HipError> {
        check(unsafe { ffi::hipStreamWaitEvent(self.handle, event.handle, 0) })
    }

    pub unsafe fn copy_htod_raw(&self, dst: *mut u8, src: &[u8]) -> Result<(), HipError> {
        if src.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::hipMemcpyAsync(
                dst as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                self.handle,
            )
        })
    }

    pub fn begin_capture(&self) -> Result<(), HipError> {
        check(unsafe { ffi::hipStreamBeginCapture(self.handle, ffi::HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) })
    }

    pub fn end_capture(&self) -> Result<HipGraphExec, HipError> {
        let mut graph = ptr::null_mut();
        check(unsafe { ffi::hipStreamEndCapture(self.handle, &mut graph) })?;
        let mut exec = ptr::null_mut();
        let res = unsafe { ffi::hipGraphInstantiateWithFlags(&mut exec, graph, 0) };
        let _ = unsafe { ffi::hipGraphDestroy(graph) };
        check(res)?;
        Ok(HipGraphExec { handle: exec })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { ffi::hipStreamDestroy(self.handle) };
        }
    }
}

pub struct HipEvent {
    pub handle: ffi::hipEvent_t,
}

unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    pub fn new() -> Result<Self, HipError> {
        let mut handle = ptr::null_mut();
        check(unsafe { ffi::hipEventCreateWithFlags(&mut handle, ffi::HIP_EVENT_DEFAULT) })?;
        Ok(Self { handle })
    }

    pub fn new_disable_timing() -> Result<Self, HipError> {
        let mut handle = ptr::null_mut();
        check(unsafe { ffi::hipEventCreateWithFlags(&mut handle, ffi::HIP_EVENT_DISABLE_TIMING) })?;
        Ok(Self { handle })
    }

    pub fn record(&self, stream: &HipStream) -> Result<(), HipError> {
        check(unsafe { ffi::hipEventRecord(self.handle, stream.handle) })
    }

    #[inline]
    /// Non-blocking single query of event completion (`Ok(true)` if signaled, `Ok(false)` if still in flight).
    /// Note: Do NOT poll `query()` in a tight user-space spin loop on ROCm `ROCclr` (`gfx1201`) —
    /// `hipEventQuery` acquires internal stream locks and triggers PCIe HDP read-flush barriers
    /// (`+159 ms` decode regression when busy-spun; use `synchronize()` instead).
    pub fn query(&self) -> Result<bool, HipError> {
        let err = unsafe { ffi::hipEventQuery(self.handle) };
        if err == ffi::HIP_SUCCESS {
            Ok(true)
        } else if err == ffi::HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            check(err)?;
            Ok(false)
        }
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        check(unsafe { ffi::hipEventSynchronize(self.handle) })
    }

    pub fn elapsed_ms(start: &Self, stop: &Self) -> Result<f32, HipError> {
        let mut ms = 0.0f32;
        check(unsafe { ffi::hipEventElapsedTime(&mut ms, start.handle, stop.handle) })?;
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { ffi::hipEventDestroy(self.handle) };
        }
    }
}

pub struct HipGraphExec {
    pub handle: ffi::hipGraphExec_t,
}

unsafe impl Send for HipGraphExec {}
unsafe impl Sync for HipGraphExec {}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), HipError> {
        check(unsafe { ffi::hipGraphLaunch(self.handle, stream.handle) })
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { ffi::hipGraphExecDestroy(self.handle) };
        }
    }
}

pub struct DeviceBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    pub fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            _marker: PhantomData,
        }
    }

    pub fn alloc_or_empty(len: usize) -> Result<Self, HipError> {
        if len == 0 {
            Ok(Self::empty())
        } else {
            Self::alloc(len)
        }
    }

    pub fn alloc(len: usize) -> Result<Self, HipError> {
        let bytes = len.saturating_mul(std::mem::size_of::<T>()).max(16);
        let mut raw = ptr::null_mut();
        check(unsafe { ffi::hipMalloc(&mut raw, bytes) })?;
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    pub fn from_slice(src: &[T], stream: &HipStream) -> Result<Self, HipError> {
        let buf = Self::alloc(src.len())?;
        buf.copy_from_host(src, stream)?;
        stream.synchronize()?;
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn as_raw_mut(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        if self.len == 0 {
            return Ok(());
        }
        check(unsafe { ffi::hipMemsetAsync(self.ptr as *mut c_void, 0, self.byte_len(), stream.handle) })
    }

    pub fn copy_from_host(&self, src: &[T], stream: &HipStream) -> Result<(), HipError> {
        if src.len() > self.len {
            return Err(HipError::SizeMismatch {
                expected: self.byte_len(),
                actual: src.len() * std::mem::size_of::<T>(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        check(unsafe {
            ffi::hipMemcpyAsync(
                self.ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                stream.handle,
            )
        })
    }

    pub fn copy_chunk_from_host(
        &mut self,
        elem_offset: usize,
        src: &[T],
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if elem_offset.saturating_add(src.len()) > self.len {
            return Err(HipError::SizeMismatch {
                expected: self.byte_len(),
                actual: (elem_offset + src.len()) * std::mem::size_of::<T>(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        check(unsafe {
            ffi::hipMemcpyAsync(
                self.ptr.add(elem_offset) as *mut c_void,
                src.as_ptr() as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
                stream.handle,
            )
        })
    }

    pub fn copy_to_host(&self, dst: &mut [T], stream: &HipStream) -> Result<(), HipError> {
        if dst.len() > self.len {
            return Err(HipError::SizeMismatch {
                expected: self.byte_len(),
                actual: dst.len() * std::mem::size_of::<T>(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let bytes = dst.len() * std::mem::size_of::<T>();
        check(unsafe {
            ffi::hipMemcpyAsync(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                stream.handle,
            )
        })
    }

    pub fn copy_from_device(&mut self, src: &Self, stream: &HipStream) -> Result<(), HipError> {
        let bytes = self.byte_len().min(src.byte_len());
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::hipMemcpyAsync(
                self.ptr as *mut c_void,
                src.ptr as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                stream.handle,
            )
        })
    }

    pub fn copy_slice_from_device(
        &mut self,
        dst_elem_off: usize,
        src: &Self,
        src_elem_off: usize,
        elem_count: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if dst_elem_off.saturating_add(elem_count) > self.len {
            return Err(HipError::SizeMismatch {
                expected: self.byte_len(),
                actual: (dst_elem_off + elem_count) * std::mem::size_of::<T>(),
            });
        }
        if src_elem_off.saturating_add(elem_count) > src.len {
            return Err(HipError::SizeMismatch {
                expected: src.byte_len(),
                actual: (src_elem_off + elem_count) * std::mem::size_of::<T>(),
            });
        }
        if elem_count == 0 {
            return Ok(());
        }
        let bytes = elem_count * std::mem::size_of::<T>();
        check(unsafe {
            ffi::hipMemcpyAsync(
                self.ptr.add(dst_elem_off) as *mut c_void,
                src.ptr.add(src_elem_off) as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                stream.handle,
            )
        })
    }

    pub fn copy_slice_to_host(
        &self,
        src_elem_off: usize,
        dst: &mut [T],
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if src_elem_off.saturating_add(dst.len()) > self.len {
            return Err(HipError::SizeMismatch {
                expected: self.byte_len(),
                actual: (src_elem_off + dst.len()) * std::mem::size_of::<T>(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        let bytes = dst.len() * std::mem::size_of::<T>();
        check(unsafe {
            ffi::hipMemcpyAsync(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.add(src_elem_off) as *const c_void,
                bytes,
                ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                stream.handle,
            )
        })
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::hipFree(self.ptr as *mut c_void) };
        }
    }
}

pub struct PinnedHostBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for PinnedHostBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuffer<T> {}

impl<T: Copy> PinnedHostBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self, HipError> {
        let bytes = len.saturating_mul(std::mem::size_of::<T>()).max(16);
        let mut raw = ptr::null_mut();
        check(unsafe { ffi::hipHostMalloc(&mut raw, bytes, ffi::HIP_HOST_MALLOC_DEFAULT) })?;
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocate fine-grained host-pinned memory visible immediately across PCIe via
    /// `hipHostMallocMapped | hipHostMallocCoherent` (for zero-ioctl atomic host/GPU mailboxes).
    pub fn alloc_coherent(len: usize) -> Result<Self, HipError> {
        let bytes = len.saturating_mul(std::mem::size_of::<T>()).max(16);
        let mut raw = ptr::null_mut();
        check(unsafe {
            ffi::hipHostMalloc(
                &mut raw,
                bytes,
                ffi::HIP_HOST_MALLOC_MAPPED | ffi::HIP_HOST_MALLOC_COHERENT,
            )
        })?;
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

impl<T: Copy> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::hipHostFree(self.ptr as *mut c_void) };
        }
    }
}

/// RAII guard for existing 4 KiB-aligned host allocations (anonymous THP or read-only file-backed
/// `mmap` ranges) registered with ROCm SDMA via `hipHostRegister`.
pub struct HostRegisteredRegion {
    ptr: *mut c_void,
    addr: usize,
    len: usize,
}

unsafe impl Send for HostRegisteredRegion {}
unsafe impl Sync for HostRegisteredRegion {}

impl HostRegisteredRegion {
    /// Register a writable 4 KiB-aligned anonymous host buffer (e.g. `Dsv41DecodeTailCache` THP)
    /// for zero-copy asynchronous SDMA `hipMemcpyAsync`.
    pub unsafe fn try_register_rw(ptr: *mut u8, len: usize) -> Option<Self> {
        let addr = ptr as usize;
        if ptr.is_null() || len == 0 || (addr & 4095) != 0 || (len & 4095) != 0 {
            return None;
        }
        let code = unsafe {
            ffi::hipHostRegister(ptr as *mut c_void, len, ffi::HIP_HOST_REGISTER_MAPPED)
        };
        if code == ffi::HIP_SUCCESS {
            Some(Self {
                ptr: ptr as *mut c_void,
                addr,
                len,
            })
        } else {
            None
        }
    }

    /// Register the inward 4 KiB-aligned sub-range of `[base_addr, base_addr + byte_len)` as
    /// read-only mapped host memory (`HIP_HOST_REGISTER_MAPPED | HIP_HOST_REGISTER_READ_ONLY`),
    /// suitable for `PROT_READ` GGUF weight `mmap` slices.
    pub unsafe fn try_register_ro_4k_inward(base_addr: usize, byte_len: usize) -> Option<Self> {
        const PAGE: usize = 4096;
        let start = (base_addr.saturating_add(PAGE - 1)) & !(PAGE - 1);
        let end = base_addr.saturating_add(byte_len) & !(PAGE - 1);
        if start == 0 || end <= start {
            return None;
        }
        let len = end - start;
        let ptr = start as *mut c_void;
        let code = unsafe {
            ffi::hipHostRegister(
                ptr,
                len,
                ffi::HIP_HOST_REGISTER_MAPPED | ffi::HIP_HOST_REGISTER_READ_ONLY,
            )
        };
        if code == ffi::HIP_SUCCESS {
            Some(Self {
                ptr,
                addr: start,
                len,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn addr_range(&self) -> (usize, usize) {
        (self.addr, self.addr + self.len)
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn contains_range(&self, addr: usize, len: usize) -> bool {
        addr >= self.addr && addr.saturating_add(len) <= self.addr.saturating_add(self.len)
    }
}

impl Drop for HostRegisteredRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::hipHostUnregister(self.ptr) };
        }
    }
}
