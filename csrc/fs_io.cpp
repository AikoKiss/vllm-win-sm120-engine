// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <Python.h>

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstdint>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(O_DIRECT)
constexpr int kODirectFlag = O_DIRECT;
#else
constexpr int kODirectFlag = 0;
#endif

extern "C" {

namespace {

// Returns 0 on success, or the std::error_code's POSIX-compatible value on
// failure, mirroring the errno convention used by the syscalls below.
inline int ensure_parent_dirs(const std::string& path) {
  const auto parent = std::filesystem::u8path(path).parent_path();
  if (parent.empty()) {
    return 0;
  }
  std::error_code ec;
  std::filesystem::create_directories(parent, ec);
  return ec ? ec.value() : 0;
}

#ifdef _WIN32
inline std::wstring utf8_to_wide(const char* s) {
  if (!s || !*s) return L"";
  int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
  if (len <= 1) return L"";
  std::wstring out(static_cast<size_t>(len - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), len);
  return out;
}

inline int win32_to_errno(DWORD err) {
  switch (err) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
      return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
      return EACCES;
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS:
      return EEXIST;
    case ERROR_DISK_FULL:
    case ERROR_HANDLE_DISK_FULL:
      return ENOSPC;
    case ERROR_TOO_MANY_OPEN_FILES:
      return EMFILE;
    case ERROR_INVALID_PARAMETER:
      return EINVAL;
    default:
      return EIO;
  }
}

inline bool win32_write_all(HANDLE h, const char* src, size_t size) {
  constexpr size_t kChunk = 16ULL * 1024 * 1024;  // 16 MiB chunks (optimal for 100GbE SMB/iSCSI)
  size_t done = 0;
  while (done < size) {
    DWORD to_write = static_cast<DWORD>(std::min<size_t>(kChunk, size - done));
    DWORD written = 0;
    if (!WriteFile(h, src + done, to_write, &written, nullptr) || written == 0) {
      return false;
    }
    done += written;
  }
  return true;
}

inline bool win32_read_all(HANDLE h, char* dst, size_t size, size_t* out_read) {
  constexpr size_t kChunk = 16ULL * 1024 * 1024;
  size_t done = 0;
  while (done < size) {
    DWORD to_read = static_cast<DWORD>(std::min<size_t>(kChunk, size - done));
    DWORD got = 0;
    if (!ReadFile(h, dst + done, to_read, &got, nullptr)) {
      *out_read = done;
      return false;
    }
    if (got == 0) {
      *out_read = done;
      return true;  // EOF before size
    }
    done += got;
  }
  *out_read = done;
  return true;
}
#endif

// Core single-block store: src/size are raw pointer + byte count. Returns 0
// on success, or the errno of the failing step on failure -- captured
// before any subsequent cleanup call can overwrite it. On failure, the temp
// file is removed.
inline int _store_block(const char* tmp_path, const char* dest_path,
                        const char* src, size_t size, bool use_o_direct) {
#ifdef _WIN32
  const std::wstring wdest = utf8_to_wide(dest_path);
  if (GetFileAttributesW(wdest.c_str()) != INVALID_FILE_ATTRIBUTES) {
    return 0;  // Already present
  }
  if (const int err = ensure_parent_dirs(dest_path); err != 0) {
    return err;
  }
  const std::wstring wtmp = utf8_to_wide(tmp_path);

  const bool aligned =
      use_o_direct && ((reinterpret_cast<uintptr_t>(src) & 4095ULL) == 0) &&
      ((size & 4095ULL) == 0) && (size > 0);
  DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN;
  if (aligned) {
    flags |= FILE_FLAG_NO_BUFFERING;
  }

  HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         flags, nullptr);
  if (h == INVALID_HANDLE_VALUE && aligned) {
    // Fallback if remote FS rejects FILE_FLAG_NO_BUFFERING
    h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  }
  if (h == INVALID_HANDLE_VALUE) {
    return win32_to_errno(GetLastError());
  }

  if (!win32_write_all(h, src, size)) {
    DWORD le = GetLastError();
    CloseHandle(h);
    DeleteFileW(wtmp.c_str());
    return win32_to_errno(le);
  }
  if (!CloseHandle(h)) {
    DWORD le = GetLastError();
    DeleteFileW(wtmp.c_str());
    return win32_to_errno(le);
  }

  if (!MoveFileExW(wtmp.c_str(), wdest.c_str(), MOVEFILE_REPLACE_EXISTING)) {
    DWORD le = GetLastError();
    DeleteFileW(wtmp.c_str());
    if (GetFileAttributesW(wdest.c_str()) != INVALID_FILE_ATTRIBUTES) {
      return 0;  // Concurrent writer won
    }
    return win32_to_errno(le);
  }
  return 0;
#else
  if (access(dest_path, F_OK) == 0) {
    return 0;  // Already present.
  }

  if (const int err = ensure_parent_dirs(dest_path); err != 0) {
    return err;
  }

  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(
      tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_TRUNC | o_direct_flag, 0644);
  if (fd < 0) {
    return errno;
  }

  const ssize_t written = write(fd, src, size);
  if (written < 0 || static_cast<size_t>(written) != size) {
    const int err = written < 0 ? errno : EIO;
    close(fd);  // Best-effort cleanup; the real error is already captured.
    unlink(tmp_path);
    return err;
  }

  if (close(fd) != 0) {
    const int err = errno;
    unlink(tmp_path);
    return err;
  }

  if (rename(tmp_path, dest_path) != 0) {
    const int err = errno;
    unlink(tmp_path);
    // Another writer published this block after the access() above; some
    // shared filesystems fail rename(2) with EEXIST instead of replacing.
    // File names are content hashes, so the file already in place holds this
    // block and the store is done.
    return err == EEXIST ? 0 : err;
  }

  return 0;
#endif
}

// Core single-block load: dst/size are raw pointer + byte count. Returns 0
// on success, or the errno of the failing step on failure. Removes the source
// file ONLY on a provable short read (the read completed but returned fewer
// bytes than requested): stores are atomic, so a too-short file is genuine
// corruption. Open failures and read errors (bytes_read < 0) are
// transient/ambiguous and leave the file untouched; a close failure after a
// full read is harmless and does not fail the load.
inline int _load_block(const char* source_path, char* dst, size_t size,
                       bool use_o_direct) {
#ifdef _WIN32
  const std::wstring wsrc = utf8_to_wide(source_path);
  const bool aligned =
      use_o_direct && ((reinterpret_cast<uintptr_t>(dst) & 4095ULL) == 0) &&
      ((size & 4095ULL) == 0) && (size > 0);
  DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN;
  if (aligned) {
    flags |= FILE_FLAG_NO_BUFFERING;
  }

  HANDLE h = CreateFileW(wsrc.c_str(), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, flags, nullptr);
  if (h == INVALID_HANDLE_VALUE && aligned) {
    h = CreateFileW(wsrc.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  }
  if (h == INVALID_HANDLE_VALUE) {
    return win32_to_errno(GetLastError());
  }

  size_t bytes_read = 0;
  const bool ok = win32_read_all(h, dst, size, &bytes_read);
  const DWORD le = ok ? 0 : GetLastError();
  CloseHandle(h);

  if (!ok) {
    return win32_to_errno(le);
  }
  if (bytes_read < size) {
    // Provable short read (EOF before size): remove corrupt block file.
    DeleteFileW(wsrc.c_str());
    return EIO;
  }
  return 0;
#else
  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(source_path, O_RDONLY | o_direct_flag, 0);
  if (fd < 0) {
    return errno;
  }

  const ssize_t bytes_read = read(fd, dst, size);
  if (bytes_read < 0) {
    // Transient read error: leave the file untouched.
    const int err = errno;
    close(fd);
    return err;
  }
  if (static_cast<size_t>(bytes_read) < size) {
    // Provable short read: the block is genuinely corrupt, so remove it.
    close(fd);
    unlink(source_path);
    return EIO;
  }

  // A close error after a successful full read is harmless: the data is
  // already in the destination buffer, so the load succeeds.
  close(fd);
  return 0;
#endif
}

inline void _batch_lookup(const std::vector<const char*>& paths,
                          std::vector<int>& exists_flags) {
  for (size_t i = 0; i < paths.size(); i++) {
#ifdef _WIN32
    const std::wstring wp = utf8_to_wide(paths[i]);
    exists_flags[i] =
        (GetFileAttributesW(wp.c_str()) != INVALID_FILE_ATTRIBUTES) ? 1 : 0;
#else
    std::error_code error;
    const auto path = std::filesystem::u8path(paths[i]);
    exists_flags[i] = std::filesystem::exists(path, error) ? 1 : 0;
#endif
  }
}

// Helper: extract a list[str] of length n into a vector<const char*>.
// Returns false and sets a Python exception on error.
inline bool extract_str_list(PyObject* list, Py_ssize_t n,
                             std::vector<const char*>& out) {
  for (Py_ssize_t i = 0; i < n; i++) {
    out[i] = PyUnicode_AsUTF8AndSize(PyList_GetItem(list, i), nullptr);
    if (out[i] == nullptr) {
      return false;
    }
  }
  return true;
}

// Helper: extract a Py_buffer per element of a list[bytes-like] of length n.
// On success, `out` holds n acquired buffers (caller must PyBuffer_Release
// each). On failure, any buffers already acquired are released before
// returning false, and a Python exception is set.
inline bool extract_buffer_list(PyObject* list, Py_ssize_t n, int flags,
                                std::vector<Py_buffer>& out) {
  for (Py_ssize_t i = 0; i < n; i++) {
    if (PyObject_GetBuffer(PyList_GetItem(list, i), &out[i], flags) != 0) {
      for (Py_ssize_t j = 0; j < i; j++) {
        PyBuffer_Release(&out[j]);
      }
      return false;
    }
  }
  return true;
}

inline void release_buffer_list(std::vector<Py_buffer>& buffers) {
  for (auto& buf : buffers) {
    PyBuffer_Release(&buf);
  }
}

}  // namespace

/// @brief Check file existence for a batch of paths.
/// @param paths list[str] – absolute paths to check.
/// @return list[bool] – True if the corresponding path exists, False otherwise.
/// @note Releases the GIL for the entire batch.
static PyObject* batch_lookup(PyObject* /*self*/, PyObject* args) {
  PyObject* path_list;
  if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &path_list)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(path_list);
  std::vector<const char*> paths(n);
  for (Py_ssize_t i = 0; i < n; i++) {
    paths[i] = PyUnicode_AsUTF8AndSize(PyList_GetItem(path_list, i), nullptr);
    if (paths[i] == nullptr) {
      return nullptr;
    }
  }

  std::vector<int> exists_flags(n);
  {
    Py_BEGIN_ALLOW_THREADS _batch_lookup(paths, exists_flags);
    Py_END_ALLOW_THREADS
  }

  PyObject* result = PyList_New(n);
  if (result == nullptr) {
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < n; i++) {
    PyList_SetItem(result, i, PyBool_FromLong(exists_flags[i]));
  }
  return result;
}

/// @brief Store a batch of blocks, each from its own buffer, to disk.
/// @param tmp_paths    list[str] – one temp path per block.
/// @param dest_paths   list[str] – one destination path per block.
/// @param buffers      list[bytes-like] – one source buffer per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_store_block(PyObject* /*self*/, PyObject* args) {
  PyObject* tmp_paths_obj = nullptr;
  PyObject* dest_paths_obj = nullptr;
  PyObject* buffers_obj = nullptr;
  int use_o_direct = 1;

  if (!PyArg_ParseTuple(args, "O!O!O!|p", &PyList_Type, &tmp_paths_obj,
                        &PyList_Type, &dest_paths_obj, &PyList_Type,
                        &buffers_obj, &use_o_direct)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(tmp_paths_obj);
  if (PyList_Size(dest_paths_obj) != n || PyList_Size(buffers_obj) != n) {
    PyErr_SetString(
        PyExc_ValueError,
        "tmp_paths, dest_paths and buffers must have the same length");
    return nullptr;
  }

  std::vector<const char*> tmp_paths(n);
  std::vector<const char*> dest_paths(n);

  if (!extract_str_list(tmp_paths_obj, n, tmp_paths)) return nullptr;
  if (!extract_str_list(dest_paths_obj, n, dest_paths)) return nullptr;

  std::vector<Py_buffer> buffers(n);
  if (!extract_buffer_list(buffers_obj, n, PyBUF_SIMPLE, buffers)) {
    return nullptr;
  }

  Py_ssize_t failed_index = -1;
  int failure_errno = 0;

  {
    Py_BEGIN_ALLOW_THREADS for (Py_ssize_t i = 0; i < n; i++) {
      const char* buf = static_cast<const char*>(buffers[i].buf);
      const int err =
          _store_block(tmp_paths[i], dest_paths[i], buf,
                       static_cast<size_t>(buffers[i].len), use_o_direct);
      if (err != 0) {
        failed_index = i;
        failure_errno = err;
        break;
      }
    }
    Py_END_ALLOW_THREADS
  }

  release_buffer_list(buffers);

  if (failed_index >= 0) {
    // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
    errno = failure_errno;
    return PyErr_SetFromErrnoWithFilename(PyExc_OSError,
                                          dest_paths[failed_index]);
  }

  Py_RETURN_NONE;
}

/// @brief Load a batch of blocks from disk, each into its own buffer.
/// @param source_paths list[str] – one source path per block.
/// @param buffers      list[writable bytes-like] – one destination buffer
///                     per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_load_block(PyObject* /*self*/, PyObject* args) {
  PyObject* source_paths_obj = nullptr;
  PyObject* buffers_obj = nullptr;
  int use_o_direct = 1;

  if (!PyArg_ParseTuple(args, "O!O!|p", &PyList_Type, &source_paths_obj,
                        &PyList_Type, &buffers_obj, &use_o_direct)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(source_paths_obj);
  if (PyList_Size(buffers_obj) != n) {
    PyErr_SetString(PyExc_ValueError,
                    "source_paths and buffers must have the same length");
    return nullptr;
  }

  std::vector<const char*> source_paths(n);
  if (!extract_str_list(source_paths_obj, n, source_paths)) return nullptr;

  std::vector<Py_buffer> buffers(n);
  if (!extract_buffer_list(buffers_obj, n, PyBUF_WRITABLE, buffers)) {
    return nullptr;
  }

  Py_ssize_t failed_index = -1;
  int failure_errno = 0;

  {
    Py_BEGIN_ALLOW_THREADS for (Py_ssize_t i = 0; i < n; i++) {
      char* buf = static_cast<char*>(buffers[i].buf);
      const int err =
          _load_block(source_paths[i], buf, static_cast<size_t>(buffers[i].len),
                      use_o_direct);
      if (err != 0) {
        failed_index = i;
        failure_errno = err;
        break;
      }
    }
    Py_END_ALLOW_THREADS
  }

  release_buffer_list(buffers);

  if (failed_index >= 0) {
    // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
    errno = failure_errno;
    PyErr_SetFromErrnoWithFilename(PyExc_OSError, source_paths[failed_index]);
    // Attach the number of blocks that loaded before the failure so the tier
    // can keep them (partial success). failed_index == count of blocks read OK.
    PyObject *etype, *evalue, *etb;
    PyErr_Fetch(&etype, &evalue, &etb);
    PyErr_NormalizeException(&etype, &evalue, &etb);
    if (evalue != nullptr) {
      PyObject* num = PyLong_FromSsize_t(failed_index);
      if (num != nullptr) {
        PyObject_SetAttrString(evalue, "num_succeeded", num);
        Py_DECREF(num);
      }
    }
    PyErr_Restore(etype, evalue, etb);
    return nullptr;
  }

  Py_RETURN_NONE;
}

static PyObject* probe_direct_io(PyObject* /*self*/, PyObject* args) {
  const char* dir_path = nullptr;
  if (!PyArg_ParseTuple(args, "s", &dir_path)) {
    return nullptr;
  }
#ifdef _WIN32
  bool ok = false;
  Py_BEGIN_ALLOW_THREADS
  std::string probe_file =
      std::string(dir_path) + "\\.vllm_direct_probe_" +
      std::to_string(GetCurrentProcessId()) + "_" +
      std::to_string(GetCurrentThreadId()) + ".tmp";
  std::wstring wp = utf8_to_wide(probe_file.c_str());
  void* page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE,
                            PAGE_READWRITE);
  if (page != nullptr) {
    HANDLE h = CreateFileW(
        wp.c_str(), GENERIC_WRITE | GENERIC_READ, 0, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
            FILE_FLAG_DELETE_ON_CLOSE,
        nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      DWORD written = 0;
      if (WriteFile(h, page, 4096, &written, nullptr) && written == 4096) {
        ok = true;
      }
      CloseHandle(h);
    }
    VirtualFree(page, 0, MEM_RELEASE);
  }
  Py_END_ALLOW_THREADS
  return PyBool_FromLong(ok ? 1 : 0);
#else
  Py_RETURN_FALSE;
#endif
}

static PyMethodDef fs_io_C_methods[] = {
    {"batch_lookup", batch_lookup, METH_VARARGS,
     "batch_lookup(paths: list[str]) -> list[bool]\n"
     "\n"
     "Check file existence for a batch of paths."},
    {"batch_store_block", batch_store_block, METH_VARARGS,
     "batch_store_block(tmp_paths: list[str], dest_paths: list[str],\n"
     "                  buffers: list[bytes-like],\n"
     "                  use_o_direct: bool = True) -> None\n"
     "\n"
     "Store a batch of blocks, each from its own buffer, to disk. Raises on "
     "first error."},
    {"batch_load_block", batch_load_block, METH_VARARGS,
     "batch_load_block(source_paths: list[str],\n"
     "                 buffers: list[writable bytes-like],\n"
     "                 use_o_direct: bool = True) -> None\n"
     "\n"
     "Load a batch of blocks from disk into corresponding buffers. "
     "Raises on first error."},
    {"probe_direct_io", probe_direct_io, METH_VARARGS,
     "probe_direct_io(directory: str) -> bool\n"
     "\n"
     "Probe whether Windows FILE_FLAG_NO_BUFFERING works in directory."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef fs_io_C_module = {
    PyModuleDef_HEAD_INIT, "fs_io_C", "Filesystem helpers for KV offload", -1,
    fs_io_C_methods,
};

PyMODINIT_FUNC PyInit_fs_io_C(void) { return PyModule_Create(&fs_io_C_module); }

}  // extern "C"
