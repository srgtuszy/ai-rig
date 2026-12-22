#![allow(non_camel_case_types, dead_code)]

use libc::{c_char, c_int, c_uint, c_ulonglong, c_void, size_t};

pub type hipError_t = c_int;
pub type hipStream_t = *mut c_void;
pub type hipEvent_t = *mut c_void;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;
pub type hipGraph_t = *mut c_void;
pub type hipGraphExec_t = *mut c_void;
pub type hipGraphNode_t = *mut c_void;

pub const HIP_SUCCESS: hipError_t = 0;
pub const HIP_ERROR_NOT_READY: hipError_t = 600;

pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_MEMCPY_DEFAULT: c_int = 4;

pub const HIP_STREAM_DEFAULT: c_uint = 0x0;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x1;

pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x0;
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x1;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x2;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
pub const HIP_HOST_MALLOC_NON_COHERENT: c_uint = 0x8000_0000;

pub const HIP_HOST_REGISTER_DEFAULT: c_uint = 0x0;
pub const HIP_HOST_REGISTER_PORTABLE: c_uint = 0x1;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x2;
pub const HIP_HOST_REGISTER_IO_MEMORY: c_uint = 0x4;
pub const HIP_HOST_REGISTER_READ_ONLY: c_uint = 0x8;

pub const HIP_EVENT_DEFAULT: c_uint = 0x0;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x2;

pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

unsafe extern "C" {
    pub fn hipGetErrorString(hip_error: hipError_t) -> *const c_char;
    pub fn hipGetDeviceCount(count: *mut c_int) -> hipError_t;
    pub fn hipSetDevice(device_id: c_int) -> hipError_t;
    pub fn hipGetDevice(device_id: *mut c_int) -> hipError_t;
    pub fn hipDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> hipError_t;
    pub fn hipDeviceTotalMem(bytes: *mut size_t, device: c_int) -> hipError_t;
    pub fn hipDeviceSynchronize() -> hipError_t;

    pub fn hipMemGetInfo(free: *mut size_t, total: *mut size_t) -> hipError_t;
    pub fn hipMalloc(ptr: *mut *mut c_void, size: size_t) -> hipError_t;
    pub fn hipFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: size_t, flags: c_uint) -> hipError_t;
    pub fn hipHostFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipHostRegister(host_ptr: *mut c_void, size_bytes: size_t, flags: c_uint) -> hipError_t;
    pub fn hipHostUnregister(host_ptr: *mut c_void) -> hipError_t;

    pub fn hipMemcpy(dst: *mut c_void, src: *const c_void, size_bytes: size_t, kind: c_int) -> hipError_t;
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: size_t,
        kind: c_int,
        stream: hipStream_t,
    ) -> hipError_t;
    pub fn hipMemsetAsync(dst: *mut c_void, value: c_int, size_bytes: size_t, stream: hipStream_t) -> hipError_t;

    pub fn hipStreamCreateWithFlags(stream: *mut hipStream_t, flags: c_uint) -> hipError_t;
    pub fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamWaitEvent(stream: hipStream_t, event: hipEvent_t, flags: c_uint) -> hipError_t;

    pub fn hipEventCreateWithFlags(event: *mut hipEvent_t, flags: c_uint) -> hipError_t;
    pub fn hipEventDestroy(event: hipEvent_t) -> hipError_t;
    pub fn hipEventRecord(event: hipEvent_t, stream: hipStream_t) -> hipError_t;
    pub fn hipEventQuery(event: hipEvent_t) -> hipError_t;
    pub fn hipEventSynchronize(event: hipEvent_t) -> hipError_t;
    pub fn hipEventElapsedTime(ms: *mut f32, start: hipEvent_t, stop: hipEvent_t) -> hipError_t;

    pub fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    pub fn hipModuleUnload(module: hipModule_t) -> hipError_t;
    pub fn hipModuleGetFunction(
        function: *mut hipFunction_t,
        module: hipModule_t,
        kname: *const c_char,
    ) -> hipError_t;
    pub fn hipModuleLaunchKernel(
        f: hipFunction_t,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: hipStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> hipError_t;

    pub fn hipStreamBeginCapture(stream: hipStream_t, mode: c_int) -> hipError_t;
    pub fn hipStreamEndCapture(stream: hipStream_t, graph: *mut hipGraph_t) -> hipError_t;
    pub fn hipGraphInstantiateWithFlags(
        graph_exec: *mut hipGraphExec_t,
        graph: hipGraph_t,
        flags: c_ulonglong,
    ) -> hipError_t;
    pub fn hipGraphDestroy(graph: hipGraph_t) -> hipError_t;
    pub fn hipGraphExecDestroy(graph_exec: hipGraphExec_t) -> hipError_t;
    pub fn hipGraphLaunch(graph_exec: hipGraphExec_t, stream: hipStream_t) -> hipError_t;
}
