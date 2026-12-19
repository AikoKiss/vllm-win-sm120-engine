//! PyO3 Python bindings for the native Rust 2-frame CUDA graph driver and
//! Hyperflare-style batched transport (`vllm_cuda_rt::transport`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::mem::MaybeUninit;
use std::sync::Arc;
use vllm_cuda_rt::transport::{self, InputStagingRing as RtInputRing, ReadbackRing as RtReadbackRing};

/// RAII wrapper around CPython `Py_buffer` (`PyBUF_CONTIG_RO`) that accepts any
/// C-contiguous buffer dtype (int64, int32, uint8, float32, etc.) with zero Python overhead.
struct ContigBuf {
    view: ffi::Py_buffer,
}

impl ContigBuf {
    fn get(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = MaybeUninit::<ffi::Py_buffer>::uninit();
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_CONTIG_RO) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        let view = unsafe { view.assume_init() };
        if view.len < 0 {
            let mut v = view;
            unsafe { ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err("Negative buffer length"));
        }
        Ok(Self { view })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.view.buf as *const u8
    }

    #[inline]
    fn len_bytes(&self) -> usize {
        self.view.len as usize
    }
}

impl Drop for ContigBuf {
    fn drop(&mut self) {
        unsafe {
            ffi::PyBuffer_Release(&mut self.view);
        }
    }
}

#[inline]
fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

#[inline]
fn cuda_err(op: &str, code: i32) -> PyErr {
    PyRuntimeError::new_err(format!("{op} failed with CUDA/RT status {code}"))
}

#[pyfunction]
fn init_driver(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let (driver_ok, has_batch_memcpy, has_green_ctx_query) = transport::driver_caps();
    let d = PyDict::new(py);
    d.set_item("driver_ok", driver_ok)?;
    d.set_item("has_batch_memcpy", has_batch_memcpy)?;
    d.set_item("has_green_ctx_query", has_green_ctx_query)?;
    Ok(d.unbind())
}

#[pyfunction]
fn launch_graph(py: Python<'_>, exec_handle: usize, stream_handle: usize) -> PyResult<()> {
    let res = py.allow_threads(|| transport::launch_graph_raw(exec_handle, stream_handle));
    res.map_err(|rc| cuda_err("cuGraphLaunch", rc))
}

#[pyfunction]
fn launch_graph_sequence(
    py: Python<'_>,
    exec_handles: Vec<usize>,
    stream_handle: usize,
) -> PyResult<()> {
    let res = py.allow_threads(|| transport::launch_graph_sequence_raw(&exec_handles, stream_handle));
    res.map_err(|rc| cuda_err("cuGraphLaunch sequence", rc))
}

#[pyfunction]
#[pyo3(signature = (event_handle, spin_limit_us=15000))]
fn spin_wait_event(py: Python<'_>, event_handle: usize, spin_limit_us: u32) -> PyResult<bool> {
    let res = py.allow_threads(|| transport::spin_wait_event_raw(event_handle, spin_limit_us));
    res.map_err(|rc| cuda_err("spin_wait_event", rc))
}

#[pyclass]
struct InputStagingRing {
    inner: Arc<RtInputRing>,
}

#[pymethods]
impl InputStagingRing {
    #[new]
    #[pyo3(signature = (num_frames=4, frame_bytes=65536))]
    fn new(num_frames: usize, frame_bytes: usize) -> PyResult<Self> {
        let ring = RtInputRing::new(num_frames, frame_bytes)
            .map_err(|rc| cuda_err("InputStagingRing::new", rc))?;
        Ok(Self {
            inner: Arc::new(ring),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        stream_handle,
        idx_mapping,
        idx_dst_ptr,
        cu_num_logits,
        cu_dst_ptr,
        query_start_loc,
        qsl_dst_ptr,
        spin_limit_us=15000
    ))]
    fn upload_prepare_inputs(
        &self,
        py: Python<'_>,
        stream_handle: usize,
        idx_mapping: &Bound<'_, PyAny>,
        idx_dst_ptr: usize,
        cu_num_logits: Option<&Bound<'_, PyAny>>,
        cu_dst_ptr: usize,
        query_start_loc: &Bound<'_, PyAny>,
        qsl_dst_ptr: usize,
        spin_limit_us: u32,
    ) -> PyResult<()> {
        let idx_buf = ContigBuf::get(idx_mapping)?;
        let qsl_buf = ContigBuf::get(query_start_loc)?;
        let cu_buf = match cu_num_logits {
            Some(obj) => Some(ContigBuf::get(obj)?),
            None => None,
        };

        let idx_len = idx_buf.len_bytes();
        let cu_len = cu_buf.as_ref().map(|b| b.len_bytes()).unwrap_or(0);
        let qsl_len = qsl_buf.len_bytes();

        let off_idx = 0usize;
        let off_cu = align_up_64(off_idx + idx_len);
        let off_qsl = if cu_buf.is_some() {
            align_up_64(off_cu + cu_len)
        } else {
            off_cu
        };
        let needed = off_qsl + qsl_len;
        if needed > self.inner.frame_bytes() {
            return Err(PyValueError::new_err(format!(
                "prepare_inputs payload ({needed} B) exceeds frame_bytes ({})",
                self.inner.frame_bytes()
            )));
        }

        let inner = Arc::clone(&self.inner);
        let (slot, host_addr, _cap) = py
            .allow_threads(|| {
                inner
                    .prepare_slot(spin_limit_us)
                    .map(|(s, p, c)| (s, p as usize, c))
            })
            .map_err(|rc| cuda_err("InputStagingRing::prepare_slot", rc))?;

        let host_ptr = host_addr as *mut u8;
        let mut transfers: Vec<(usize, u64, usize)> = Vec::with_capacity(3);
        unsafe {
            if idx_len > 0 {
                std::ptr::copy_nonoverlapping(
                    idx_buf.as_ptr(),
                    host_ptr.add(off_idx),
                    idx_len,
                );
                transfers.push((off_idx, idx_dst_ptr as u64, idx_len));
            }
            if let Some(ref b) = cu_buf {
                if cu_len > 0 {
                    std::ptr::copy_nonoverlapping(
                        b.as_ptr(),
                        host_ptr.add(off_cu),
                        cu_len,
                    );
                    transfers.push((off_cu, cu_dst_ptr as u64, cu_len));
                }
            }
            if qsl_len > 0 {
                std::ptr::copy_nonoverlapping(
                    qsl_buf.as_ptr(),
                    host_ptr.add(off_qsl),
                    qsl_len,
                );
                transfers.push((off_qsl, qsl_dst_ptr as u64, qsl_len));
            }
        }

        let inner2 = Arc::clone(&self.inner);
        let res = py.allow_threads(|| inner2.commit_slot_h2d(slot, stream_handle, &transfers));
        res.map_err(|rc| cuda_err("InputStagingRing::commit_slot_h2d", rc))
    }

    #[pyo3(signature = (stream_handle, transfers, spin_limit_us=15000))]
    fn upload_buffers(
        &self,
        py: Python<'_>,
        stream_handle: usize,
        transfers: Vec<(Py<PyAny>, usize)>,
        spin_limit_us: u32,
    ) -> PyResult<()> {
        let mut bufs: Vec<(ContigBuf, usize, usize)> = Vec::with_capacity(transfers.len());
        let mut cursor = 0usize;
        for (obj, dst_ptr) in &transfers {
            let b = ContigBuf::get(obj.bind(py))?;
            let len = b.len_bytes();
            let off = cursor;
            cursor = align_up_64(cursor + len);
            bufs.push((b, off, *dst_ptr));
        }
        if cursor > self.inner.frame_bytes() {
            return Err(PyValueError::new_err(format!(
                "upload_buffers payload ({cursor} B) exceeds frame_bytes ({})",
                self.inner.frame_bytes()
            )));
        }

        let inner = Arc::clone(&self.inner);
        let (slot, host_addr, _cap) = py
            .allow_threads(|| {
                inner
                    .prepare_slot(spin_limit_us)
                    .map(|(s, p, c)| (s, p as usize, c))
            })
            .map_err(|rc| cuda_err("InputStagingRing::prepare_slot", rc))?;

        let host_ptr = host_addr as *mut u8;
        let mut specs: Vec<(usize, u64, usize)> = Vec::with_capacity(bufs.len());
        unsafe {
            for (b, off, dst_ptr) in &bufs {
                let len = b.len_bytes();
                if len > 0 {
                    std::ptr::copy_nonoverlapping(
                        b.as_ptr(),
                        host_ptr.add(*off),
                        len,
                    );
                    specs.push((*off, *dst_ptr as u64, len));
                }
            }
        }

        let inner2 = Arc::clone(&self.inner);
        let res = py.allow_threads(|| inner2.commit_slot_h2d(slot, stream_handle, &specs));
        res.map_err(|rc| cuda_err("InputStagingRing::commit_slot_h2d", rc))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("uploads", s.uploads)?;
        d.set_item("batch_memcpy_used", s.batch_memcpy_used)?;
        d.set_item("fallback_copies", s.fallback_copies)?;
        d.set_item("slot_waits", s.slot_waits)?;
        d.set_item("num_frames", s.num_frames)?;
        d.set_item("frame_bytes", s.frame_bytes)?;
        Ok(d.unbind())
    }
}

struct SlotGuard<'a> {
    ring: &'a RtReadbackRing,
    slot: usize,
}

impl<'a> Drop for SlotGuard<'a> {
    fn drop(&mut self) {
        self.ring.finish_slot(self.slot);
    }
}

#[inline]
unsafe fn read_int(ptr: *const u8, idx: usize, itemsize: usize) -> i64 {
    if itemsize == 8 {
        *(ptr as *const i64).add(idx)
    } else {
        *(ptr as *const i32).add(idx) as i64
    }
}

#[pyclass]
struct ReadbackRing {
    inner: Arc<RtReadbackRing>,
}

#[pymethods]
impl ReadbackRing {
    #[new]
    #[pyo3(signature = (num_frames=4, max_reqs=64, max_cols=16))]
    fn new(num_frames: usize, max_reqs: usize, max_cols: usize) -> PyResult<Self> {
        let ring = RtReadbackRing::new(num_frames, max_reqs, max_cols)
            .map_err(|rc| cuda_err("ReadbackRing::new", rc))?;
        Ok(Self {
            inner: Arc::new(ring),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        main_stream,
        copy_stream,
        sampled_ptr,
        num_reqs,
        cols,
        sampled_itemsize,
        num_sampled_ptr,
        num_sampled_itemsize,
        nans_ptr=0,
        nans_itemsize=0
    ))]
    fn try_submit(
        &self,
        py: Python<'_>,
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
    ) -> PyResult<i32> {
        let inner = Arc::clone(&self.inner);
        let res = py.allow_threads(|| {
            inner.try_submit(
                main_stream,
                copy_stream,
                sampled_ptr,
                num_reqs,
                cols,
                sampled_itemsize,
                num_sampled_ptr,
                num_sampled_itemsize,
                nans_ptr,
                nans_itemsize,
            )
        });
        match res {
            Ok(Some(slot)) => Ok(slot as i32),
            Ok(None) => Ok(-1),
            Err(rc) => Err(cuda_err("ReadbackRing::try_submit", rc)),
        }
    }

    #[pyo3(signature = (slot, spin_limit_us=15000))]
    fn wait_and_read(
        &self,
        py: Python<'_>,
        slot: usize,
        spin_limit_us: u32,
    ) -> PyResult<(Py<PyList>, Option<Py<PyList>>)> {
        let inner = Arc::clone(&self.inner);
        // Release GIL while spinning on the CUDA event; wait_slot holds NO mutex!
        let (sampled_addr, num_sampled_addr, nans_addr, meta) = py
            .allow_threads(|| {
                inner.wait_slot(slot, spin_limit_us).map(|d| {
                    (
                        d.sampled_ptr as usize,
                        d.num_sampled_ptr as usize,
                        d.nans_ptr as usize,
                        d.meta,
                    )
                })
            })
            .map_err(|rc| cuda_err("ReadbackRing::wait_slot", rc))?;

        // RAII guard ensures the slot is ALWAYS returned to the ring even on Python error.
        let _guard = SlotGuard {
            ring: &self.inner,
            slot,
        };

        let sampled_ptr = sampled_addr as *const u8;
        let num_sampled_ptr = num_sampled_addr as *const u8;
        let nans_ptr = nans_addr as *const u8;

        let mut rows: Vec<Py<PyList>> = Vec::with_capacity(meta.num_reqs);
        let mut row_buf: Vec<i64> = Vec::with_capacity(meta.cols);
        for r in 0..meta.num_reqs {
            let raw_n = unsafe { read_int(num_sampled_ptr, r, meta.num_sampled_itemsize) };
            let n = raw_n.clamp(0, meta.cols as i64) as usize;
            row_buf.clear();
            let base = r * meta.cols;
            for c in 0..n {
                let tok = unsafe { read_int(sampled_ptr, base + c, meta.sampled_itemsize) };
                row_buf.push(tok);
            }
            let py_row = PyList::new(py, &row_buf)?;
            rows.push(py_row.unbind());
        }
        let sampled_list = PyList::new(py, rows)?.unbind();

        let nans_list = if meta.has_nans {
            let mut nans_vec: Vec<i64> = Vec::with_capacity(meta.num_reqs);
            for r in 0..meta.num_reqs {
                let v = unsafe { read_int(nans_ptr, r, meta.nans_itemsize) };
                nans_vec.push(v);
            }
            Some(PyList::new(py, &nans_vec)?.unbind())
        } else {
            None
        };

        Ok((sampled_list, nans_list))
    }

    fn release_slot(&self, py: Python<'_>, slot: usize) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(|| inner.release_slot_abandoned(slot));
        Ok(())
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("readbacks", s.readbacks)?;
        d.set_item("batch_memcpy_used", s.batch_memcpy_used)?;
        d.set_item("fallback_copies", s.fallback_copies)?;
        d.set_item("spin_hits", s.spin_hits)?;
        d.set_item("sync_fallbacks", s.sync_fallbacks)?;
        d.set_item("slot_exhausted_fallbacks", s.slot_exhausted_fallbacks)?;
        d.set_item("num_frames", s.num_frames)?;
        d.set_item("max_reqs", s.max_reqs)?;
        d.set_item("max_cols", s.max_cols)?;
        Ok(d.unbind())
    }
}

#[pymodule]
fn vllm_rust_driver(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init_driver, m)?)?;
    m.add_function(wrap_pyfunction!(launch_graph, m)?)?;
    m.add_function(wrap_pyfunction!(launch_graph_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(spin_wait_event, m)?)?;
    m.add_class::<InputStagingRing>()?;
    m.add_class::<ReadbackRing>()?;
    Ok(())
}
