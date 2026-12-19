//! Native Windows SM120a CUDA Driver & WDDM D3DKMT runtime helper.
//!
//! Ported concepts from NVIDIA Hyperflare (`helios/src/cuda.rs`, `stack_limit.rs`,
//! `wddm.rs`, and `transport.rs`):
//!   1. Direct `nvcuda.dll` `cuCtxSetLimit(CU_LIMIT_STACK_SIZE, bytes)` to reclaim
//!      hundreds of MiB of resident-thread stack VRAM on SM120a (188 SMs).
//!   2. Direct `gdi32.dll` `D3DKMTQueryVideoMemoryInfo` + `KMTQAITYPE_QUERY_GPUMMU_CAPS`
//!      for exact WDDM Local VRAM budget/usage, Non-Local Shared Sysmem spill detection,
//!      and adapter GPU VA width.
//!   3. Direct `nvml.dll` telemetry for live core/memory clocks, P-state, power, temp,
//!      and configured overclock offsets.
//!   4. Low-jitter `ParkMode::Spin` (`cuEventQuery` + `_mm_pause`) event waiter.

#![allow(non_camel_case_types, non_snake_case)]

pub mod transport;

use libloading::Library;
use std::ffi::c_void;
use std::sync::OnceLock;

const CU_LIMIT_STACK_SIZE: u32 = 0x00;
const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;

const D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
const D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;
const KMTQAITYPE_QUERY_GPUMMU_CAPS: u32 = 34;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WddmMemoryInfo {
    pub local_budget_bytes: u64,
    pub local_usage_bytes: u64,
    pub non_local_budget_bytes: u64,
    pub non_local_usage_bytes: u64,
    pub gpu_va_bits: u32,
    pub status: i32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvmlClockStatus {
    pub graphics_mhz: u32,
    pub sm_mhz: u32,
    pub mem_mhz: u32,
    pub max_graphics_mhz: u32,
    pub max_mem_mhz: u32,
    pub pstate: u32,
    pub power_mw: u32,
    pub temp_c: u32,
    pub graphics_offset_mhz: i32,
    pub mem_offset_mhz: i32,
    pub status: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Luid {
    low_part: u32,
    high_part: i32,
}

#[repr(C)]
struct D3dkmtOpenAdapterFromLuid {
    adapter_luid: Luid,
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtQueryVideoMemoryInfo {
    h_process: *mut c_void,
    h_adapter: u32,
    memory_segment_group: u32,
    budget: u64,
    current_usage: u64,
    current_reservation: u64,
    available_for_reservation: u64,
    physical_adapter_index: u32,
}

#[repr(C)]
struct D3dkmtQueryAdapterInfo {
    h_adapter: u32,
    r#type: u32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

#[repr(C)]
struct D3dkmtGpuMmuCaps {
    flags: u32,
    virtual_address_bit_count: u32,
}

#[repr(C)]
struct NvmlClockOffsetV1 {
    version: u32,
    clock_type: u32,
    pstate: u32,
    clock_offset_mhz: i32,
    min_clock_offset_mhz: i32,
    max_clock_offset_mhz: i32,
}

struct CudaApi {
    _lib: Library,
    cu_ctx_set_limit: unsafe extern "C" fn(u32, usize) -> i32,
    cu_ctx_get_limit: unsafe extern "C" fn(*mut usize, u32) -> i32,
    cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    cu_device_get_luid: unsafe extern "C" fn(*mut u8, *mut u32, i32) -> i32,
    cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
}

struct GdiApi {
    _lib: Library,
    open_adapter: unsafe extern "system" fn(*mut D3dkmtOpenAdapterFromLuid) -> i32,
    close_adapter: unsafe extern "system" fn(*const D3dkmtCloseAdapter) -> i32,
    query_video_mem: unsafe extern "system" fn(*mut D3dkmtQueryVideoMemoryInfo) -> i32,
    query_adapter_info: unsafe extern "system" fn(*mut D3dkmtQueryAdapterInfo) -> i32,
}

struct NvmlApi {
    _lib: Library,
    get_handle: unsafe extern "C" fn(u32, *mut *mut c_void) -> i32,
    get_clock: unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32,
    get_max_clock: unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32,
    get_pstate: unsafe extern "C" fn(*mut c_void, *mut u32) -> i32,
    get_power: unsafe extern "C" fn(*mut c_void, *mut u32) -> i32,
    get_temp: unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32,
    get_clock_offsets: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlClockOffsetV1) -> i32>,
}

static CUDA_API: OnceLock<Option<CudaApi>> = OnceLock::new();
static GDI_API: OnceLock<Option<GdiApi>> = OnceLock::new();
static NVML_API: OnceLock<Option<NvmlApi>> = OnceLock::new();

fn cuda() -> Option<&'static CudaApi> {
    CUDA_API
        .get_or_init(|| unsafe {
            let lib = Library::new("nvcuda.dll").ok()?;
            if let Ok(cu_init) = lib.get::<unsafe extern "C" fn(u32) -> i32>(b"cuInit\0") {
                let _ = cu_init(0);
            }
            let cu_ctx_set_limit = *lib.get(b"cuCtxSetLimit\0").ok()?;
            let cu_ctx_get_limit = *lib.get(b"cuCtxGetLimit\0").ok()?;
            let cu_device_get = *lib.get(b"cuDeviceGet\0").ok()?;
            let cu_device_get_luid = *lib.get(b"cuDeviceGetLuid\0").ok()?;
            let cu_event_query = *lib.get(b"cuEventQuery\0").ok()?;
            let cu_event_synchronize = *lib.get(b"cuEventSynchronize\0").ok()?;
            Some(CudaApi {
                _lib: lib,
                cu_ctx_set_limit,
                cu_ctx_get_limit,
                cu_device_get,
                cu_device_get_luid,
                cu_event_query,
                cu_event_synchronize,
            })
        })
        .as_ref()
}

fn gdi() -> Option<&'static GdiApi> {
    GDI_API
        .get_or_init(|| unsafe {
            let lib = Library::new("gdi32.dll").ok()?;
            let open_adapter = *lib.get(b"D3DKMTOpenAdapterFromLuid\0").ok()?;
            let close_adapter = *lib.get(b"D3DKMTCloseAdapter\0").ok()?;
            let query_video_mem = *lib.get(b"D3DKMTQueryVideoMemoryInfo\0").ok()?;
            let query_adapter_info = *lib.get(b"D3DKMTQueryAdapterInfo\0").ok()?;
            Some(GdiApi {
                _lib: lib,
                open_adapter,
                close_adapter,
                query_video_mem,
                query_adapter_info,
            })
        })
        .as_ref()
}

fn nvml() -> Option<&'static NvmlApi> {
    NVML_API
        .get_or_init(|| unsafe {
            let lib = Library::new("nvml.dll").ok()?;
            let init_v2: unsafe extern "C" fn() -> i32 = *lib.get(b"nvmlInit_v2\0").ok()?;
            if init_v2() != 0 {
                return None;
            }
            let get_handle = *lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let get_clock = *lib.get(b"nvmlDeviceGetClockInfo\0").ok()?;
            let get_max_clock = *lib.get(b"nvmlDeviceGetMaxClockInfo\0").ok()?;
            let get_pstate = *lib.get(b"nvmlDeviceGetPerformanceState\0").ok()?;
            let get_power = *lib.get(b"nvmlDeviceGetPowerUsage\0").ok()?;
            let get_temp = *lib.get(b"nvmlDeviceGetTemperature\0").ok()?;
            let get_clock_offsets = lib
                .get(b"nvmlDeviceGetClockOffsets\0")
                .ok()
                .map(|s| *s);
            Some(NvmlApi {
                _lib: lib,
                get_handle,
                get_clock,
                get_max_clock,
                get_pstate,
                get_power,
                get_temp,
                get_clock_offsets,
            })
        })
        .as_ref()
}

/// Set CUDA context per-thread stack size (Hyperflare `stack_limit.rs`).
#[no_mangle]
pub extern "C" fn vllm_rt_set_stack_limit(limit_bytes: usize) -> i32 {
    let Some(c) = cuda() else { return -1 };
    let aligned = (limit_bytes.max(64) + 31) & !31;
    unsafe { (c.cu_ctx_set_limit)(CU_LIMIT_STACK_SIZE, aligned) }
}

/// Get current CUDA context per-thread stack size.
#[no_mangle]
pub extern "C" fn vllm_rt_get_stack_limit(out_bytes: *mut usize) -> i32 {
    if out_bytes.is_null() {
        return -2;
    }
    let Some(c) = cuda() else { return -1 };
    unsafe { (c.cu_ctx_get_limit)(out_bytes, CU_LIMIT_STACK_SIZE) }
}

/// Query exact Windows WDDM Local & Non-Local (Shared Sysmem) memory + GPU VA width.
pub fn query_wddm_memory(device_index: i32) -> WddmMemoryInfo {
    let mut out = WddmMemoryInfo {
        status: -1,
        ..Default::default()
    };
    let (Some(c), Some(g)) = (cuda(), gdi()) else {
        return out;
    };
    unsafe {
        let mut dev: i32 = 0;
        let rc = (c.cu_device_get)(&mut dev, device_index);
        if rc != CUDA_SUCCESS {
            out.status = rc;
            return out;
        }
        let mut luid_bytes = [0u8; 8];
        let mut node_mask: u32 = 0;
        let rc = (c.cu_device_get_luid)(luid_bytes.as_mut_ptr(), &mut node_mask, dev);
        if rc != CUDA_SUCCESS {
            out.status = rc;
            return out;
        }
        let luid = Luid {
            low_part: u32::from_le_bytes(luid_bytes[0..4].try_into().unwrap()),
            high_part: i32::from_le_bytes(luid_bytes[4..8].try_into().unwrap()),
        };
        let mut open = D3dkmtOpenAdapterFromLuid {
            adapter_luid: luid,
            h_adapter: 0,
        };
        let nt = (g.open_adapter)(&mut open);
        if nt != 0 || open.h_adapter == 0 {
            out.status = nt;
            return out;
        }

        let mut local = D3dkmtQueryVideoMemoryInfo {
            h_process: std::ptr::null_mut(),
            h_adapter: open.h_adapter,
            memory_segment_group: D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL,
            budget: 0,
            current_usage: 0,
            current_reservation: 0,
            available_for_reservation: 0,
            physical_adapter_index: 0,
        };
        if (g.query_video_mem)(&mut local) == 0 {
            out.local_budget_bytes = local.budget;
            out.local_usage_bytes = local.current_usage;
        }

        let mut nonlocal = D3dkmtQueryVideoMemoryInfo {
            h_process: std::ptr::null_mut(),
            h_adapter: open.h_adapter,
            memory_segment_group: D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            budget: 0,
            current_usage: 0,
            current_reservation: 0,
            available_for_reservation: 0,
            physical_adapter_index: 0,
        };
        if (g.query_video_mem)(&mut nonlocal) == 0 {
            out.non_local_budget_bytes = nonlocal.budget;
            out.non_local_usage_bytes = nonlocal.current_usage;
        }

        let mut mmu_caps = D3dkmtGpuMmuCaps {
            flags: 0,
            virtual_address_bit_count: 0,
        };
        let mut qai = D3dkmtQueryAdapterInfo {
            h_adapter: open.h_adapter,
            r#type: KMTQAITYPE_QUERY_GPUMMU_CAPS,
            private_driver_data: (&mut mmu_caps as *mut D3dkmtGpuMmuCaps).cast(),
            private_driver_data_size: std::mem::size_of::<D3dkmtGpuMmuCaps>() as u32,
        };
        if (g.query_adapter_info)(&mut qai) == 0 {
            out.gpu_va_bits = mmu_caps.virtual_address_bit_count;
        }

        let close = D3dkmtCloseAdapter {
            h_adapter: open.h_adapter,
        };
        let _ = (g.close_adapter)(&close);
        out.status = 0;
    }
    out
}

#[no_mangle]
pub extern "C" fn vllm_rt_query_wddm_memory(device_index: i32, out: *mut WddmMemoryInfo) -> i32 {
    if out.is_null() {
        return -2;
    }
    let info = query_wddm_memory(device_index);
    unsafe {
        *out = info;
    }
    info.status
}

/// Query live NVML clocks, power, temperature, and OC offsets.
pub fn query_nvml_clocks(device_index: u32) -> NvmlClockStatus {
    let mut out = NvmlClockStatus {
        status: -1,
        ..Default::default()
    };
    let Some(n) = nvml() else { return out };
    unsafe {
        let mut h: *mut c_void = std::ptr::null_mut();
        let rc = (n.get_handle)(device_index, &mut h);
        if rc != 0 {
            out.status = rc;
            return out;
        }
        let _ = (n.get_clock)(h, 0, &mut out.graphics_mhz);
        let _ = (n.get_clock)(h, 1, &mut out.sm_mhz);
        let _ = (n.get_clock)(h, 2, &mut out.mem_mhz);
        let _ = (n.get_max_clock)(h, 0, &mut out.max_graphics_mhz);
        let _ = (n.get_max_clock)(h, 2, &mut out.max_mem_mhz);
        let _ = (n.get_pstate)(h, &mut out.pstate);
        let _ = (n.get_power)(h, &mut out.power_mw);
        let _ = (n.get_temp)(h, 0, &mut out.temp_c);
        if let Some(get_off) = n.get_clock_offsets {
            let ver = (1u32 << 24) | (std::mem::size_of::<NvmlClockOffsetV1>() as u32);
            let mut g = NvmlClockOffsetV1 {
                version: ver,
                clock_type: 0,
                pstate: 0,
                clock_offset_mhz: 0,
                min_clock_offset_mhz: 0,
                max_clock_offset_mhz: 0,
            };
            if get_off(h, &mut g) == 0 {
                out.graphics_offset_mhz = g.clock_offset_mhz;
            }
            let mut m = NvmlClockOffsetV1 {
                version: ver,
                clock_type: 2,
                pstate: 0,
                clock_offset_mhz: 0,
                min_clock_offset_mhz: 0,
                max_clock_offset_mhz: 0,
            };
            if get_off(h, &mut m) == 0 {
                out.mem_offset_mhz = m.clock_offset_mhz;
            }
        }
        out.status = 0;
    }
    out
}

#[no_mangle]
pub extern "C" fn vllm_rt_query_nvml_clocks(device_index: u32, out: *mut NvmlClockStatus) -> i32 {
    if out.is_null() {
        return -2;
    }
    let info = query_nvml_clocks(device_index);
    unsafe {
        *out = info;
    }
    info.status
}

/// Hyperflare `ParkMode::Spin` low-jitter CUDA event waiter (`cuEventQuery` + PAUSE),
/// falling back to `cuEventSynchronize` after `spin_limit_us` microseconds.
#[no_mangle]
pub extern "C" fn vllm_rt_spin_wait_event(event_handle: usize, spin_limit_us: u32) -> i32 {
    let Some(c) = cuda() else { return -1 };
    let ev = event_handle as *mut c_void;
    if ev.is_null() {
        return -2;
    }
    let deadline = std::time::Instant::now()
        + std::time::Duration::from_micros(spin_limit_us as u64);
    unsafe {
        loop {
            let rc = (c.cu_event_query)(ev);
            if rc == CUDA_SUCCESS {
                return 0;
            }
            if rc != CUDA_ERROR_NOT_READY {
                return rc;
            }
            if std::time::Instant::now() >= deadline {
                return (c.cu_event_synchronize)(ev);
            }
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        }
    }
}
