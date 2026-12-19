//! Hyperflare-style native CUDA driver transport layer (`nvcuda.dll`).
//!
//! Provides:
//!   1. `cuMemcpyBatchAsync_v2` with automatic Green-Context detection and
//!      transparent `cuMemcpyHtoDAsync_v2` / `cuMemcpyDtoHAsync_v2` fallback.
//!   2. Direct `cuGraphLaunch` single and batched-sequence launchers.
//!   3. `ParkMode::Spin` (`cuEventQuery` + `std::hint::spin_loop()`) waiter with
//!      bounded timeout fallback to `cuEventSynchronize`.
//!   4. `InputStagingRing`: lock-light multi-frame pinned host ring for coalesced
//!      H2D metadata uploads retired by per-frame `CUevent`s.
//!   5. `ReadbackRing`: lock-free slot acquisition multi-frame pinned host ring
//!      for coalesced D2H readbacks (with zero mutex held across spinning!).

#![allow(non_camel_case_types, non_snake_case)]

use libloading::Library;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
const CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP: u32 = 0x03;
const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: i32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemLocation {
    pub loc_type: i32,
    pub id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemcpyAttributes {
    pub src_access_order: i32,
    pub src_loc_hint: CuMemLocation,
    pub dst_loc_hint: CuMemLocation,
    pub flags: u32,
}

impl Default for CuMemcpyAttributes {
    fn default() -> Self {
        Self {
            src_access_order: CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            src_loc_hint: CuMemLocation { loc_type: 0, id: 0 },
            dst_loc_hint: CuMemLocation { loc_type: 0, id: 0 },
            flags: 0,
        }
    }
}

type CuMemcpyBatchAsyncV2Fn = unsafe extern "C" fn(
    *mut u64,
    *mut u64,
    *mut usize,
    usize,
    *mut CuMemcpyAttributes,
    *mut usize,
    usize,
    *mut c_void,
) -> i32;

pub struct TransportApi {
    _lib: Library,
    cu_graph_launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    cu_memcpy_htod_async_v2: unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    cu_memcpy_dtoh_async_v2: unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> i32,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    cu_event_destroy_v2: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    cu_event_query: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
    cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> i32,
    cu_memcpy_batch_async_v2: Option<CuMemcpyBatchAsyncV2Fn>,
    cu_stream_get_green_ctx: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>,
}

unsafe impl Send for TransportApi {}
unsafe impl Sync for TransportApi {}

static TRANSPORT_API: OnceLock<Option<TransportApi>> = OnceLock::new();
static CACHED_STREAM_PTR: AtomicUsize = AtomicUsize::new(0);
static CACHED_STREAM_IS_GREEN: AtomicBool = AtomicBool::new(false);

pub fn api() -> Option<&'static TransportApi> {
    TRANSPORT_API
        .get_or_init(|| unsafe {
            let lib = Library::new("nvcuda.dll").ok()?;
            if let Ok(cu_init) = lib.get::<unsafe extern "C" fn(u32) -> i32>(b"cuInit\0") {
                let _ = cu_init(0);
            }
            let cu_graph_launch = *lib.get(b"cuGraphLaunch\0").ok()?;
            let cu_memcpy_htod_async_v2 = *lib.get(b"cuMemcpyHtoDAsync_v2\0").ok()?;
            let cu_memcpy_dtoh_async_v2 = *lib.get(b"cuMemcpyDtoHAsync_v2\0").ok()?;
            let cu_mem_host_alloc = *lib.get(b"cuMemHostAlloc\0").ok()?;
            let cu_mem_free_host = *lib.get(b"cuMemFreeHost\0").ok()?;
            let cu_event_create = *lib.get(b"cuEventCreate\0").ok()?;
            let cu_event_destroy_v2 = *lib.get(b"cuEventDestroy_v2\0").ok()?;
            let cu_event_record = *lib.get(b"cuEventRecord\0").ok()?;
            let cu_event_query = *lib.get(b"cuEventQuery\0").ok()?;
            let cu_event_synchronize = *lib.get(b"cuEventSynchronize\0").ok()?;
            let cu_stream_wait_event = *lib.get(b"cuStreamWaitEvent\0").ok()?;
            let cu_memcpy_batch_async_v2 = lib
                .get::<CuMemcpyBatchAsyncV2Fn>(b"cuMemcpyBatchAsync_v2\0")
                .ok()
                .map(|s| *s);
            let cu_stream_get_green_ctx = lib
                .get::<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>(
                    b"cuStreamGetGreenCtx\0",
                )
                .ok()
                .map(|s| *s);
            Some(TransportApi {
                _lib: lib,
                cu_graph_launch,
                cu_memcpy_htod_async_v2,
                cu_memcpy_dtoh_async_v2,
                cu_mem_host_alloc,
                cu_mem_free_host,
                cu_event_create,
                cu_event_destroy_v2,
                cu_event_record,
                cu_event_query,
                cu_event_synchronize,
                cu_stream_wait_event,
                cu_memcpy_batch_async_v2,
                cu_stream_get_green_ctx,
            })
        })
        .as_ref()
}

pub fn driver_caps() -> (bool, bool, bool) {
    match api() {
        Some(a) => (
            true,
            a.cu_memcpy_batch_async_v2.is_some(),
            a.cu_stream_get_green_ctx.is_some(),
        ),
        None => (false, false, false),
    }
}

#[inline]
fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

#[inline]
fn is_green_ctx_stream(a: &TransportApi, stream: *mut c_void) -> bool {
    let Some(get_green) = a.cu_stream_get_green_ctx else {
        return false;
    };
    let s_addr = stream as usize;
    if s_addr != 0 && CACHED_STREAM_PTR.load(Ordering::Relaxed) == s_addr {
        return CACHED_STREAM_IS_GREEN.load(Ordering::Relaxed);
    }
    let mut gctx: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { get_green(stream, &mut gctx) };
    let is_green = rc == CUDA_SUCCESS && !gctx.is_null();
    if s_addr != 0 {
        CACHED_STREAM_IS_GREEN.store(is_green, Ordering::Relaxed);
        CACHED_STREAM_PTR.store(s_addr, Ordering::Relaxed);
    }
    is_green
}

/// Hyperflare `ParkMode::Spin` low-jitter event waiter.
/// Returns `Ok(true)` if resolved via `cuEventQuery` spin-wait,
/// `Ok(false)` if it fell back to `cuEventSynchronize`.
pub fn spin_wait_event_raw(event_handle: usize, spin_limit_us: u32) -> Result<bool, i32> {
    let a = api().ok_or(-1)?;
    let ev = event_handle as *mut c_void;
    if ev.is_null() {
        return Err(-2);
    }
    unsafe {
        if spin_limit_us == 0 {
            let rc = (a.cu_event_synchronize)(ev);
            return if rc == CUDA_SUCCESS {
                Ok(false)
            } else {
                Err(rc)
            };
        }
        // Zero-overhead immediate fast hit.
        let rc = (a.cu_event_query)(ev);
        if rc == CUDA_SUCCESS {
            return Ok(true);
        }
        if rc != CUDA_ERROR_NOT_READY {
            return Err(rc);
        }
        let deadline = Instant::now() + Duration::from_micros(spin_limit_us as u64);
        let mut iter: u32 = 0;
        loop {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            let rc = (a.cu_event_query)(ev);
            if rc == CUDA_SUCCESS {
                return Ok(true);
            }
            if rc != CUDA_ERROR_NOT_READY {
                return Err(rc);
            }
            iter = iter.wrapping_add(1);
            if (iter & 31) == 0 && Instant::now() >= deadline {
                let sync_rc = (a.cu_event_synchronize)(ev);
                return if sync_rc == CUDA_SUCCESS {
                    Ok(false)
                } else {
                    Err(sync_rc)
                };
            }
        }
    }
}

/// Direct `cuGraphLaunch`.
pub fn launch_graph_raw(exec_handle: usize, stream_handle: usize) -> Result<(), i32> {
    let a = api().ok_or(-1)?;
    if exec_handle == 0 {
        return Err(-2);
    }
    let rc = unsafe { (a.cu_graph_launch)(exec_handle as *mut c_void, stream_handle as *mut c_void) };
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Launch a sequence of `CUgraphExec` handles back-to-back on `stream_handle` with zero Python overhead.
pub fn launch_graph_sequence_raw(exec_handles: &[usize], stream_handle: usize) -> Result<(), i32> {
    let a = api().ok_or(-1)?;
    let stream = stream_handle as *mut c_void;
    for &exec_h in exec_handles {
        if exec_h == 0 {
            return Err(-2);
        }
        let rc = unsafe { (a.cu_graph_launch)(exec_h as *mut c_void, stream) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
    }
    Ok(())
}

/// Issue batched H2D copies using `cuMemcpyBatchAsync_v2` (with Green-Context & legacy fallback).
/// Returns `Ok(true)` if `cuMemcpyBatchAsync_v2` was used, `Ok(false)` if individual copies ran.
pub fn memcpy_batch_h2d(
    stream: *mut c_void,
    dsts: &mut [u64],
    srcs: &mut [u64],
    sizes: &mut [usize],
) -> Result<bool, i32> {
    let a = api().ok_or(-1)?;
    let count = dsts.len();
    if count == 0 {
        return Ok(false);
    }
    if count >= 2 && !is_green_ctx_stream(a, stream) {
        if let Some(batch_fn) = a.cu_memcpy_batch_async_v2 {
            let mut attr = CuMemcpyAttributes::default();
            let mut attr_idx: usize = 0;
            let rc = unsafe {
                batch_fn(
                    dsts.as_mut_ptr(),
                    srcs.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    count,
                    &mut attr,
                    &mut attr_idx,
                    1,
                    stream,
                )
            };
            if rc == CUDA_SUCCESS {
                return Ok(true);
            }
        }
    }
    for i in 0..count {
        let rc = unsafe {
            (a.cu_memcpy_htod_async_v2)(dsts[i], srcs[i] as *const c_void, sizes[i], stream)
        };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
    }
    Ok(false)
}

/// Issue batched D2H copies using `cuMemcpyBatchAsync_v2` (with Green-Context & legacy fallback).
/// Returns `Ok(true)` if `cuMemcpyBatchAsync_v2` was used, `Ok(false)` if individual copies ran.
pub fn memcpy_batch_d2h(
    stream: *mut c_void,
    dsts: &mut [u64],
    srcs: &mut [u64],
    sizes: &mut [usize],
) -> Result<bool, i32> {
    let a = api().ok_or(-1)?;
    let count = dsts.len();
    if count == 0 {
        return Ok(false);
    }
    if count >= 2 && !is_green_ctx_stream(a, stream) {
        if let Some(batch_fn) = a.cu_memcpy_batch_async_v2 {
            let mut attr = CuMemcpyAttributes::default();
            let mut attr_idx: usize = 0;
            let rc = unsafe {
                batch_fn(
                    dsts.as_mut_ptr(),
                    srcs.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    count,
                    &mut attr,
                    &mut attr_idx,
                    1,
                    stream,
                )
            };
            if rc == CUDA_SUCCESS {
                return Ok(true);
            }
        }
    }
    for i in 0..count {
        let rc = unsafe {
            (a.cu_memcpy_dtoh_async_v2)(dsts[i] as *mut c_void, srcs[i], sizes[i], stream)
        };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
    }
    Ok(false)
}

struct InputFrame {
    host_ptr: *mut u8,
    h2d_done: *mut c_void,
    ever_used: bool,
}

unsafe impl Send for InputFrame {}

struct InputRingState {
    frames: Vec<InputFrame>,
    next_slot: usize,
}

pub struct InputStagingStats {
    pub uploads: u64,
    pub batch_memcpy_used: u64,
    pub fallback_copies: u64,
    pub slot_waits: u64,
    pub num_frames: usize,
    pub frame_bytes: usize,
}

/// Multi-frame pinned host staging ring for coalesced H2D metadata uploads.
pub struct InputStagingRing {
    state: Mutex<InputRingState>,
    frame_bytes: usize,
    uploads: AtomicU64,
    batch_memcpy_used: AtomicU64,
    fallback_copies: AtomicU64,
    slot_waits: AtomicU64,
}

unsafe impl Send for InputStagingRing {}
unsafe impl Sync for InputStagingRing {}

impl InputStagingRing {
    pub fn new(num_frames: usize, frame_bytes: usize) -> Result<Self, i32> {
        let a = api().ok_or(-1)?;
        let n = num_frames.max(2);
        let bytes = align_up_64(frame_bytes.max(4096));
        let mut frames: Vec<InputFrame> = Vec::with_capacity(n);
        for _ in 0..n {
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (a.cu_mem_host_alloc)(&mut raw_ptr, bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP) };
            if rc != CUDA_SUCCESS || raw_ptr.is_null() {
                // Clean up already-allocated frames.
                for f in frames.drain(..) {
                    unsafe {
                        let _ = (a.cu_event_destroy_v2)(f.h2d_done);
                        let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                    }
                }
                return Err(if rc != CUDA_SUCCESS { rc } else { -3 });
            }
            let mut ev: *mut c_void = std::ptr::null_mut();
            let ev_rc = unsafe { (a.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) };
            if ev_rc != CUDA_SUCCESS || ev.is_null() {
                unsafe {
                    let _ = (a.cu_mem_free_host)(raw_ptr);
                }
                for f in frames.drain(..) {
                    unsafe {
                        let _ = (a.cu_event_destroy_v2)(f.h2d_done);
                        let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                    }
                }
                return Err(if ev_rc != CUDA_SUCCESS { ev_rc } else { -4 });
            }
            frames.push(InputFrame {
                host_ptr: raw_ptr.cast::<u8>(),
                h2d_done: ev,
                ever_used: false,
            });
        }
        Ok(Self {
            state: Mutex::new(InputRingState {
                frames,
                next_slot: 0,
            }),
            frame_bytes: bytes,
            uploads: AtomicU64::new(0),
            batch_memcpy_used: AtomicU64::new(0),
            fallback_copies: AtomicU64::new(0),
            slot_waits: AtomicU64::new(0),
        })
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Acquire the next staging slot and wait for any prior H2D read from it to finish.
    pub fn prepare_slot(&self, spin_limit_us: u32) -> Result<(usize, *mut u8, usize), i32> {
        let (slot, host_ptr, ev_to_wait) = {
            let mut st = self.state.lock().map_err(|_| -5)?;
            let slot = st.next_slot % st.frames.len();
            st.next_slot = (slot + 1) % st.frames.len();
            let f = &st.frames[slot];
            let ev = if f.ever_used {
                f.h2d_done as usize
            } else {
                0
            };
            (slot, f.host_ptr, ev)
        };
        if ev_to_wait != 0 {
            self.slot_waits.fetch_add(1, Ordering::Relaxed);
            spin_wait_event_raw(ev_to_wait, spin_limit_us)?;
        }
        Ok((slot, host_ptr, self.frame_bytes))
    }

    /// Commit staged H2D transfers from `slot` to GPU pointers on `stream_handle` and record `h2d_done`.
    pub fn commit_slot_h2d(
        &self,
        slot: usize,
        stream_handle: usize,
        transfers: &[(usize, u64, usize)],
    ) -> Result<(), i32> {
        let a = api().ok_or(-1)?;
        let (host_base, h2d_done) = {
            let st = self.state.lock().map_err(|_| -5)?;
            let f = st.frames.get(slot).ok_or(-2)?;
            (f.host_ptr as u64, f.h2d_done)
        };
        if transfers.is_empty() {
            return Ok(());
        }
        let mut dsts: Vec<u64> = Vec::with_capacity(transfers.len());
        let mut srcs: Vec<u64> = Vec::with_capacity(transfers.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(transfers.len());
        for &(off, dst_ptr, len) in transfers {
            if len == 0 {
                continue;
            }
            if off.saturating_add(len) > self.frame_bytes {
                return Err(-6);
            }
            srcs.push(host_base + off as u64);
            dsts.push(dst_ptr);
            sizes.push(len);
        }
        if dsts.is_empty() {
            return Ok(());
        }
        let stream = stream_handle as *mut c_void;
        let used_batch = memcpy_batch_h2d(stream, &mut dsts, &mut srcs, &mut sizes)?;
        let rc = unsafe { (a.cu_event_record)(h2d_done, stream) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        {
            let mut st = self.state.lock().map_err(|_| -5)?;
            if let Some(f) = st.frames.get_mut(slot) {
                f.ever_used = true;
            }
        }
        self.uploads.fetch_add(1, Ordering::Relaxed);
        if used_batch {
            self.batch_memcpy_used.fetch_add(1, Ordering::Relaxed);
        } else {
            self.fallback_copies.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn stats(&self) -> InputStagingStats {
        let num_frames = self.state.lock().map(|s| s.frames.len()).unwrap_or(0);
        InputStagingStats {
            uploads: self.uploads.load(Ordering::Relaxed),
            batch_memcpy_used: self.batch_memcpy_used.load(Ordering::Relaxed),
            fallback_copies: self.fallback_copies.load(Ordering::Relaxed),
            slot_waits: self.slot_waits.load(Ordering::Relaxed),
            num_frames,
            frame_bytes: self.frame_bytes,
        }
    }
}

impl Drop for InputStagingRing {
    fn drop(&mut self) {
        if let Some(a) = api() {
            if let Ok(mut st) = self.state.lock() {
                for f in st.frames.drain(..) {
                    unsafe {
                        if f.ever_used {
                            let _ = (a.cu_event_synchronize)(f.h2d_done);
                        }
                        let _ = (a.cu_event_destroy_v2)(f.h2d_done);
                        let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ReadbackMeta {
    pub num_reqs: usize,
    pub cols: usize,
    pub sampled_itemsize: usize,
    pub num_sampled_itemsize: usize,
    pub has_nans: bool,
    pub nans_itemsize: usize,
}

pub struct ReadbackData {
    pub sampled_ptr: *const u8,
    pub num_sampled_ptr: *const u8,
    pub nans_ptr: *const u8,
    pub meta: ReadbackMeta,
    pub spun: bool,
}

struct ReadbackFrame {
    host_ptr: *mut u8,
    produced_ev: *mut c_void,
    transferred_ev: *mut c_void,
    in_use: AtomicBool,
    meta: UnsafeCell<ReadbackMeta>,
}

unsafe impl Send for ReadbackFrame {}
unsafe impl Sync for ReadbackFrame {}

pub struct ReadbackStats {
    pub readbacks: u64,
    pub batch_memcpy_used: u64,
    pub fallback_copies: u64,
    pub spin_hits: u64,
    pub sync_fallbacks: u64,
    pub slot_exhausted_fallbacks: u64,
    pub num_frames: usize,
    pub max_reqs: usize,
    pub max_cols: usize,
}

/// Multi-frame pinned host readback ring for coalesced D2H sampling outputs.
/// Acquires slots lock-free via CAS and never holds a mutex across `ParkMode::Spin`.
pub struct ReadbackRing {
    frames: Vec<ReadbackFrame>,
    next_slot: AtomicUsize,
    max_reqs: usize,
    max_cols: usize,
    num_sampled_off: usize,
    nans_off: usize,
    readbacks: AtomicU64,
    batch_memcpy_used: AtomicU64,
    fallback_copies: AtomicU64,
    spin_hits: AtomicU64,
    sync_fallbacks: AtomicU64,
    slot_exhausted_fallbacks: AtomicU64,
}

unsafe impl Send for ReadbackRing {}
unsafe impl Sync for ReadbackRing {}

impl ReadbackRing {
    pub fn new(num_frames: usize, max_reqs: usize, max_cols: usize) -> Result<Self, i32> {
        let a = api().ok_or(-1)?;
        let n = num_frames.max(2);
        let mr = max_reqs.max(1);
        let mc = max_cols.max(1);
        let sampled_bytes = align_up_64(mr.checked_mul(mc).and_then(|v| v.checked_mul(8)).ok_or(-6)?);
        let num_sampled_bytes = align_up_64(mr.checked_mul(8).ok_or(-6)?);
        let nans_bytes = align_up_64(mr.checked_mul(8).ok_or(-6)?);
        let num_sampled_off = sampled_bytes;
        let nans_off = num_sampled_off.checked_add(num_sampled_bytes).ok_or(-6)?;
        let total_bytes = nans_off.checked_add(nans_bytes).ok_or(-6)?;

        let mut frames: Vec<ReadbackFrame> = Vec::with_capacity(n);
        for _ in 0..n {
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                (a.cu_mem_host_alloc)(&mut raw_ptr, total_bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP)
            };
            if rc != CUDA_SUCCESS || raw_ptr.is_null() {
                for f in frames.drain(..) {
                    unsafe {
                        let _ = (a.cu_event_destroy_v2)(f.produced_ev);
                        let _ = (a.cu_event_destroy_v2)(f.transferred_ev);
                        let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                    }
                }
                return Err(if rc != CUDA_SUCCESS { rc } else { -3 });
            }
            let mut produced_ev: *mut c_void = std::ptr::null_mut();
            let mut transferred_ev: *mut c_void = std::ptr::null_mut();
            let rc1 = unsafe { (a.cu_event_create)(&mut produced_ev, CU_EVENT_DISABLE_TIMING) };
            let rc2 = if rc1 == CUDA_SUCCESS {
                unsafe { (a.cu_event_create)(&mut transferred_ev, CU_EVENT_DISABLE_TIMING) }
            } else {
                rc1
            };
            if rc2 != CUDA_SUCCESS || produced_ev.is_null() || transferred_ev.is_null() {
                unsafe {
                    if !produced_ev.is_null() {
                        let _ = (a.cu_event_destroy_v2)(produced_ev);
                    }
                    if !transferred_ev.is_null() {
                        let _ = (a.cu_event_destroy_v2)(transferred_ev);
                    }
                    let _ = (a.cu_mem_free_host)(raw_ptr);
                }
                for f in frames.drain(..) {
                    unsafe {
                        let _ = (a.cu_event_destroy_v2)(f.produced_ev);
                        let _ = (a.cu_event_destroy_v2)(f.transferred_ev);
                        let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                    }
                }
                return Err(if rc2 != CUDA_SUCCESS { rc2 } else { -4 });
            }
            frames.push(ReadbackFrame {
                host_ptr: raw_ptr.cast::<u8>(),
                produced_ev,
                transferred_ev,
                in_use: AtomicBool::new(false),
                meta: UnsafeCell::new(ReadbackMeta::default()),
            });
        }
        Ok(Self {
            frames,
            next_slot: AtomicUsize::new(0),
            max_reqs: mr,
            max_cols: mc,
            num_sampled_off,
            nans_off,
            readbacks: AtomicU64::new(0),
            batch_memcpy_used: AtomicU64::new(0),
            fallback_copies: AtomicU64::new(0),
            spin_hits: AtomicU64::new(0),
            sync_fallbacks: AtomicU64::new(0),
            slot_exhausted_fallbacks: AtomicU64::new(0),
        })
    }

    /// Submit a coalesced D2H readback batch on `copy_stream` synchronized after `main_stream`.
    /// Returns `Ok(Some(slot))` on success, `Ok(None)` if shapes unsupported or all slots busy.
    #[allow(clippy::too_many_arguments)]
    pub fn try_submit(
        &self,
        main_stream: usize,
        copy_stream: usize,
        sampled_ptr: usize,
        num_reqs: usize,
        cols: usize,
        sampled_itemsize: usize,
        num_sampled_ptr: usize,
        num_sampled_itemsize: usize,
        nans_ptr: usize,
        nans_itemsize: usize,
    ) -> Result<Option<usize>, i32> {
        if num_reqs > self.max_reqs
            || cols > self.max_cols
            || (sampled_itemsize != 4 && sampled_itemsize != 8)
            || (num_sampled_itemsize != 4 && num_sampled_itemsize != 8)
            || (nans_itemsize != 0 && nans_itemsize != 4 && nans_itemsize != 8)
            || (nans_itemsize != 0 && nans_ptr == 0)
        {
            return Ok(None);
        }
        let has_nans = nans_itemsize != 0;
        let num_frames = self.frames.len();
        let start = self.next_slot.fetch_add(1, Ordering::Relaxed);
        let mut chosen: Option<usize> = None;
        for i in 0..num_frames {
            let idx = (start + i) % num_frames;
            if self.frames[idx]
                .in_use
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                chosen = Some(idx);
                break;
            }
        }
        let Some(slot) = chosen else {
            self.slot_exhausted_fallbacks.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };

        let a = match api() {
            Some(a) => a,
            None => {
                self.frames[slot].in_use.store(false, Ordering::Release);
                return Err(-1);
            }
        };
        let f = &self.frames[slot];
        let meta = ReadbackMeta {
            num_reqs,
            cols,
            sampled_itemsize,
            num_sampled_itemsize,
            has_nans,
            nans_itemsize,
        };
        unsafe {
            *f.meta.get() = meta;
        }

        let main_s = main_stream as *mut c_void;
        let copy_s = copy_stream as *mut c_void;
        let mut rc = unsafe { (a.cu_event_record)(f.produced_ev, main_s) };
        if rc == CUDA_SUCCESS {
            rc = unsafe { (a.cu_stream_wait_event)(copy_s, f.produced_ev, 0) };
        }
        let mut used_batch = false;
        if rc == CUDA_SUCCESS && num_reqs > 0 {
            let sampled_bytes = num_reqs * cols * sampled_itemsize;
            let num_sampled_bytes = num_reqs * num_sampled_itemsize;
            let host_base = f.host_ptr as u64;
            let mut dsts = [0u64; 3];
            let mut srcs = [0u64; 3];
            let mut sizes = [0usize; 3];
            let mut count = 0usize;
            if sampled_bytes > 0 {
                dsts[count] = host_base;
                srcs[count] = sampled_ptr as u64;
                sizes[count] = sampled_bytes;
                count += 1;
            }
            dsts[count] = host_base + self.num_sampled_off as u64;
            srcs[count] = num_sampled_ptr as u64;
            sizes[count] = num_sampled_bytes;
            count += 1;
            if has_nans {
                dsts[count] = host_base + self.nans_off as u64;
                srcs[count] = nans_ptr as u64;
                sizes[count] = num_reqs * nans_itemsize;
                count += 1;
            }
            match memcpy_batch_d2h(copy_s, &mut dsts[..count], &mut srcs[..count], &mut sizes[..count]) {
                Ok(b) => used_batch = b,
                Err(e) => rc = e,
            }
        }
        if rc == CUDA_SUCCESS {
            rc = unsafe { (a.cu_event_record)(f.transferred_ev, copy_s) };
        }
        if rc != CUDA_SUCCESS {
            f.in_use.store(false, Ordering::Release);
            return Err(rc);
        }

        self.readbacks.fetch_add(1, Ordering::Relaxed);
        if used_batch {
            self.batch_memcpy_used.fetch_add(1, Ordering::Relaxed);
        } else if num_reqs > 0 {
            self.fallback_copies.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(slot))
    }

    /// Wait for `slot`'s DMA transfer to complete using Hyperflare `ParkMode::Spin` (zero mutex!).
    /// Caller MUST call `finish_slot(slot)` once it finishes reading the returned host pointers.
    pub fn wait_slot(&self, slot: usize, spin_limit_us: u32) -> Result<ReadbackData, i32> {
        let f = self.frames.get(slot).ok_or(-2)?;
        if !f.in_use.load(Ordering::Acquire) {
            return Err(-7);
        }
        let spun = spin_wait_event_raw(f.transferred_ev as usize, spin_limit_us)?;
        if spun {
            self.spin_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.sync_fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        let meta = unsafe { *f.meta.get() };
        Ok(ReadbackData {
            sampled_ptr: f.host_ptr,
            num_sampled_ptr: unsafe { f.host_ptr.add(self.num_sampled_off) },
            nans_ptr: unsafe { f.host_ptr.add(self.nans_off) },
            meta,
            spun,
        })
    }

    /// Release `slot` back to the ring after host reading finishes.
    #[inline]
    pub fn finish_slot(&self, slot: usize) {
        if let Some(f) = self.frames.get(slot) {
            unsafe {
                *f.meta.get() = ReadbackMeta::default();
            }
            f.in_use.store(false, Ordering::Release);
        }
    }

    /// Safely drain and release a slot whose `AsyncOutput` was dropped without `get_output()`.
    pub fn release_slot_abandoned(&self, slot: usize) {
        let Some(f) = self.frames.get(slot) else {
            return;
        };
        if !f.in_use.load(Ordering::Acquire) {
            return;
        }
        if let Some(a) = api() {
            unsafe {
                let _ = (a.cu_event_synchronize)(f.transferred_ev);
            }
        }
        unsafe {
            *f.meta.get() = ReadbackMeta::default();
        }
        f.in_use.store(false, Ordering::Release);
    }

    pub fn stats(&self) -> ReadbackStats {
        ReadbackStats {
            readbacks: self.readbacks.load(Ordering::Relaxed),
            batch_memcpy_used: self.batch_memcpy_used.load(Ordering::Relaxed),
            fallback_copies: self.fallback_copies.load(Ordering::Relaxed),
            spin_hits: self.spin_hits.load(Ordering::Relaxed),
            sync_fallbacks: self.sync_fallbacks.load(Ordering::Relaxed),
            slot_exhausted_fallbacks: self.slot_exhausted_fallbacks.load(Ordering::Relaxed),
            num_frames: self.frames.len(),
            max_reqs: self.max_reqs,
            max_cols: self.max_cols,
        }
    }
}

impl Drop for ReadbackRing {
    fn drop(&mut self) {
        if let Some(a) = api() {
            for f in self.frames.drain(..) {
                unsafe {
                    if f.in_use.load(Ordering::Acquire) {
                        let _ = (a.cu_event_synchronize)(f.transferred_ev);
                    }
                    let _ = (a.cu_event_destroy_v2)(f.produced_ev);
                    let _ = (a.cu_event_destroy_v2)(f.transferred_ev);
                    let _ = (a.cu_mem_free_host)(f.host_ptr.cast());
                }
            }
        }
    }
}
