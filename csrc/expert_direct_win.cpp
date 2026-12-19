// SPDX-License-Identifier: Apache-2.0
// Native Windows 3-SSD DirectStorage 1.4 + Multi-Threaded IoRing Read-Only
// Expert Streaming Engine for MoE models (NemoChonk-Nano-95B-A7B-Preview).
//
// Features:
//   1. Backends:
//        - "direct_gpu":   Native hardware DirectStorage 1.4 GPU (WDDM:
//                          NVMe -> D3D12 DEFAULT-heap VRAM -> CUDA ext mem),
//                          auto-falling back cleanly on MCDM compute-only GPUs
//                          to zero-copy "ioring_mt" (or mcdm_fallback="dstorage_mem").
//        - "dstorage_gpu": DirectStorage 1.4 FILE -> D3D12 VRAM -> CUDA ext sem.
//        - "dstorage_mem": DirectStorage 1.4 BypassIO memory queues (MCDM safe!).
//        - "ioring_mt":    Per-drive Windows 11 IoRing v3 worker pool reading
//                          directly into cudaHostAllocMapped pinned staging
//                          with 4KB-aligned sub-read striping for full Gen4 QD.
//        - "overlapped":   Win32 unbuffered overlapped read fallback.
//   2. Strictly read-only SSD slab access (GENERIC_READ, FILE_SHARE_READ).
//   3. Heterogeneous multi-SSD scheduler (e.g. P5 Plus + FireCuda 520 + P41 Plus):
//        - Fast ~25 ms read-only bandwidth auto-calibration at attach time
//          (or explicit drive_weights), refined with live EWMA.
//        - Sub-expert proportional 4KB-aligned chunk splitting for small miss
//          counts (1..split_max_experts): ALL drives contribute simultaneously
//          even to a single cold 3.1875 MiB expert!
//        - Greedy Least-Estimated-Finish-Time (EFT) assignment + water-filled
//          final-expert tail split for larger miss batches / prefill waves.
//   4. Exclusive Tier 1 Host RAM 4-way set-associative CLOCK warm cache
//      (VirtualLock'd + chunked cudaHostRegister with graceful staging fallback).
//   5. Persistent C++ async prefetch worker for shortcut_moe_pos1 overlap
//      behind attention/GDP + shared experts.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <ioringapi.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <dxcore.h>
#include <objbase.h>
#include <wrl/client.h>
#include <dstorage.h>

#include <cuda_runtime_api.h>

#include <Python.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cwctype>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxcore.lib")
#pragma comment(lib, "ole32.lib")

using Microsoft::WRL::ComPtr;

namespace {

constexpr uint64_t kSectorSize = 4096ULL;
constexpr uint64_t kSectorMask = kSectorSize - 1ULL;
constexpr int kDefaultWorkersPerDrive = 6;
constexpr uint64_t kMinSplitChunkBytes = 64ULL * 1024ULL;      // 64 KiB
constexpr uint64_t kIoRingSubReadBytes = 256ULL * 1024ULL;     // 256 KiB (finer NVMe->H2D overlap)
constexpr size_t kRamRegisterChunkBytes = 256ULL << 20;        // 256 MiB

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return L"";
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  std::wstring out(n, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), out.data(), n);
  return out;
}

// Dynamic WaitOnAddress / WakeByAddressAll loader
struct SynchApi {
  using PfnWait = BOOL(WINAPI*)(volatile VOID*, PVOID, SIZE_T, DWORD);
  using PfnWakeAll = VOID(WINAPI*)(PVOID);
  PfnWait wait_fn = nullptr;
  PfnWakeAll wake_all_fn = nullptr;

  static SynchApi& instance() {
    static SynchApi inst;
    return inst;
  }

  SynchApi() {
    HMODULE m = GetModuleHandleW(L"api-ms-win-core-synch-l1-2-0.dll");
    if (!m) m = LoadLibraryW(L"api-ms-win-core-synch-l1-2-0.dll");
    if (!m) m = GetModuleHandleW(L"kernelbase.dll");
    if (!m) return;
    wait_fn = reinterpret_cast<PfnWait>(GetProcAddress(m, "WaitOnAddress"));
    wake_all_fn =
        reinterpret_cast<PfnWakeAll>(GetProcAddress(m, "WakeByAddressAll"));
  }
};

// Working-set minimum ledger + chunked VirtualLock helpers
static std::mutex g_ws_mutex;
static size_t g_locked_bytes = 0;

static void enable_working_set_privilege() {
  static std::once_flag once;
  std::call_once(once, []() {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(),
                          TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
      return;
    }
    LUID luid{};
    if (LookupPrivilegeValueW(nullptr, L"SeIncreaseWorkingSetPrivilege",
                              &luid)) {
      TOKEN_PRIVILEGES tp{};
      tp.PrivilegeCount = 1;
      tp.Privileges[0].Luid = luid;
      tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
      AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr);
    }
    CloseHandle(tok);
  });
}

static bool lock_memory_region(void* ptr, size_t nbytes) {
  if (!ptr || nbytes == 0) return false;
  enable_working_set_privilege();
  std::lock_guard<std::mutex> lock(g_ws_mutex);
  SIZE_T cur_min = 0, cur_max = 0;
  DWORD cur_flags = 0;
  if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &cur_min, &cur_max,
                                 &cur_flags)) {
    SIZE_T need_min = std::max<SIZE_T>(
        cur_min, g_locked_bytes + static_cast<SIZE_T>(nbytes) + (64ULL << 20));
    SIZE_T need_max = std::max<SIZE_T>(cur_max, need_min + (256ULL << 20));
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), need_min, need_max,
                               QUOTA_LIMITS_HARDWS_MIN_ENABLE);
  }
  const size_t chunk = 256ULL << 20;
  uint8_t* base = static_cast<uint8_t*>(ptr);
  size_t done = 0;
  while (done < nbytes) {
    size_t step = std::min<size_t>(chunk, nbytes - done);
    if (!VirtualLock(base + done, step)) {
      if (done > 0) VirtualUnlock(base, done);
      return false;
    }
    done += step;
  }
  g_locked_bytes += nbytes;
  return true;
}

static void unlock_memory_region(void* ptr, size_t nbytes) {
  if (!ptr || nbytes == 0) return;
  std::lock_guard<std::mutex> lock(g_ws_mutex);
  uint8_t* base = static_cast<uint8_t*>(ptr);
  const size_t chunk = 256ULL << 20;
  size_t done = 0;
  while (done < nbytes) {
    size_t step = std::min<size_t>(chunk, nbytes - done);
    VirtualUnlock(base + done, step);
    done += step;
  }
  g_locked_bytes = (g_locked_bytes > nbytes) ? (g_locked_bytes - nbytes) : 0;
}

// Dynamic loader for DirectStorage 1.4 DLLs next to this .pyd
struct DStorageLoader {
  HMODULE dll = nullptr;
  using PfnGetFactory = HRESULT(WINAPI*)(REFIID riid, void** ppv);
  using PfnSetConfig = HRESULT(WINAPI*)(DSTORAGE_CONFIGURATION const*);
  PfnGetFactory get_factory = nullptr;
  PfnSetConfig set_config = nullptr;
  bool configured = false;
  std::string load_error;

  static DStorageLoader& instance() {
    static DStorageLoader inst;
    return inst;
  }

  bool ensure_loaded() {
    if (dll && get_factory) return true;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (dll && get_factory) return true;

    HMODULE self_mod = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&utf8_to_wide), &self_mod)) {
      wchar_t mod_path[MAX_PATH];
      DWORD n = GetModuleFileNameW(self_mod, mod_path, MAX_PATH);
      if (n > 0 && n < MAX_PATH) {
        std::wstring dir(mod_path, n);
        auto slash = dir.find_last_of(L"\\/");
        if (slash != std::wstring::npos) {
          dir.resize(slash + 1);
          std::wstring core = dir + L"dstoragecore.dll";
          LoadLibraryExW(core.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
          std::wstring candidate = dir + L"dstorage.dll";
          dll = LoadLibraryExW(candidate.c_str(), nullptr,
                               LOAD_WITH_ALTERED_SEARCH_PATH);
        }
      }
    }
    if (!dll) dll = LoadLibraryW(L"dstorage.dll");
    if (!dll) {
      load_error = "Failed to load dstorage.dll (GetLastError=" +
                   std::to_string(GetLastError()) + ")";
      return false;
    }
    get_factory = reinterpret_cast<PfnGetFactory>(
        GetProcAddress(dll, "DStorageGetFactory"));
    set_config = reinterpret_cast<PfnSetConfig>(
        GetProcAddress(dll, "DStorageSetConfiguration"));
    if (!get_factory) {
      load_error = "DStorageGetFactory missing in dstorage.dll";
      return false;
    }
    if (set_config && !configured) {
      DSTORAGE_CONFIGURATION cfg{};
      cfg.NumSubmitThreads = 16;
      cfg.NumBuiltInCpuDecompressionThreads =
          DSTORAGE_DISABLE_BUILTIN_CPU_DECOMPRESSION;
      cfg.ForceMappingLayer = FALSE;
      cfg.DisableBypassIO = FALSE;
      cfg.DisableTelemetry = TRUE;
      cfg.DisableGpuDecompressionMetacommand = TRUE;
      cfg.DisableGpuDecompression = TRUE;
      set_config(&cfg);
      configured = true;
    }
    return true;
  }
};

// Dynamic loader for Windows 11 IoRing APIs
struct IoRingApi {
  using PfnCreate = HRESULT(WINAPI*)(IORING_VERSION, IORING_CREATE_FLAGS,
                                     UINT32, UINT32, HIORING*);
  using PfnClose = HRESULT(WINAPI*)(HIORING);
  using PfnBuildRead = HRESULT(WINAPI*)(HIORING, IORING_HANDLE_REF,
                                        IORING_BUFFER_REF, UINT32, UINT64,
                                        UINT_PTR, IORING_SQE_FLAGS);
  using PfnSubmit = HRESULT(WINAPI*)(HIORING, UINT32, UINT32, UINT32*);
  using PfnPopCqe = HRESULT(WINAPI*)(HIORING, IORING_CQE*);
  using PfnRegFiles = HRESULT(WINAPI*)(HIORING, UINT32, HANDLE const[],
                                       UINT_PTR);
  using PfnRegBufs = HRESULT(WINAPI*)(HIORING, UINT32,
                                      IORING_BUFFER_INFO const[], UINT_PTR);

  PfnCreate create_fn = nullptr;
  PfnClose close_fn = nullptr;
  PfnBuildRead build_read_fn = nullptr;
  PfnSubmit submit_fn = nullptr;
  PfnPopCqe pop_cqe_fn = nullptr;
  PfnRegFiles reg_files_fn = nullptr;
  PfnRegBufs reg_bufs_fn = nullptr;
  bool available = false;

  static IoRingApi& instance() {
    static IoRingApi inst;
    return inst;
  }

  IoRingApi() {
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    if (!kb) kb = LoadLibraryW(L"kernelbase.dll");
    if (!kb) return;
    create_fn = reinterpret_cast<PfnCreate>(GetProcAddress(kb, "CreateIoRing"));
    close_fn = reinterpret_cast<PfnClose>(GetProcAddress(kb, "CloseIoRing"));
    build_read_fn = reinterpret_cast<PfnBuildRead>(
        GetProcAddress(kb, "BuildIoRingReadFile"));
    submit_fn = reinterpret_cast<PfnSubmit>(GetProcAddress(kb, "SubmitIoRing"));
    pop_cqe_fn =
        reinterpret_cast<PfnPopCqe>(GetProcAddress(kb, "PopIoRingCompletion"));
    reg_files_fn = reinterpret_cast<PfnRegFiles>(
        GetProcAddress(kb, "BuildIoRingRegisterFileHandles"));
    reg_bufs_fn = reinterpret_cast<PfnRegBufs>(
        GetProcAddress(kb, "BuildIoRingRegisterBuffers"));
    available =
        (create_fn && close_fn && build_read_fn && submit_fn && pop_cqe_fn);
  }
};

// ============================================================================
// Exclusive Tier 1 Host RAM Fully-Associative CLOCK Expert Cache
// Uses 100% of allocated RAM budget (no power-of-2 rounding waste, ZERO
// set-associative conflict misses — huge win for 28 GiB / ~9,000-slot cache!).
// ============================================================================
struct ExpertRamCache {
  static constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();

  uint8_t* data = nullptr;
  size_t alloc_bytes = 0;
  size_t slot_bytes = 0;
  size_t record_bytes = 0;
  size_t total_slots = 0;
  size_t clock_hand = 0;
  bool is_locked = false;
  bool cuda_registered = false;
  std::vector<void*> reg_chunks;
  std::vector<uint64_t> slot_keys;
  std::vector<uint8_t> slot_ref;
  std::unordered_map<uint64_t, size_t> key_to_slot;

  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t inserts = 0;
  uint64_t evictions = 0;

  ~ExpertRamCache() { release(); }

  void release() {
    if (!reg_chunks.empty()) {
      for (void* p : reg_chunks) cudaHostUnregister(p);
      reg_chunks.clear();
      cuda_registered = false;
    }
    if (data) {
      if (is_locked) {
        unlock_memory_region(data, alloc_bytes);
        is_locked = false;
      }
      VirtualFree(data, 0, MEM_RELEASE);
      data = nullptr;
    }
    alloc_bytes = 0;
    slot_bytes = 0;
    record_bytes = 0;
    total_slots = 0;
    clock_hand = 0;
    slot_keys.clear();
    slot_ref.clear();
    key_to_slot.clear();
  }

  bool enabled() const { return data != nullptr && total_slots > 0; }
  size_t num_slots() const { return total_slots; }

  void configure(size_t budget_bytes, size_t rec_bytes, bool register_cuda) {
    release();
    if (budget_bytes == 0 || rec_bytes == 0) return;
    size_t sb = static_cast<size_t>(align_up_u64(rec_bytes, kSectorSize));
    size_t nslots = budget_bytes / sb;
    if (nslots < 1) return;
    size_t bytes = nslots * sb;

    void* mem = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE,
                             PAGE_READWRITE);
    if (!mem) {
      throw std::runtime_error("ExpertRamCache VirtualAlloc failed for " +
                               std::to_string(bytes) + " bytes");
    }
    data = static_cast<uint8_t*>(mem);
    alloc_bytes = bytes;
    slot_bytes = sb;
    record_bytes = rec_bytes;
    total_slots = nslots;
    clock_hand = 0;
    slot_keys.assign(nslots, kEmptyKey);
    slot_ref.assign(nslots, 0);
    key_to_slot.reserve(nslots * 2);
    is_locked = lock_memory_region(data, alloc_bytes);

    if (register_cuda) {
      cudaError_t ce =
          cudaHostRegister(data, alloc_bytes, cudaHostRegisterDefault);
      if (ce == cudaSuccess) {
        reg_chunks.push_back(data);
        cuda_registered = true;
      } else {
        cudaGetLastError();
        size_t slots_per_chunk = std::max<size_t>(1, kRamRegisterChunkBytes / sb);
        size_t chunk_bytes = slots_per_chunk * sb;
        bool all_ok = true;
        for (size_t off = 0; off < alloc_bytes; off += chunk_bytes) {
          size_t step = std::min<size_t>(chunk_bytes, alloc_bytes - off);
          cudaError_t cce = cudaHostRegister(data + off, step,
                                             cudaHostRegisterDefault);
          if (cce != cudaSuccess) {
            cudaGetLastError();
            all_ok = false;
            break;
          }
          reg_chunks.push_back(data + off);
        }
        if (!all_ok) {
          for (void* p : reg_chunks) cudaHostUnregister(p);
          reg_chunks.clear();
          cuda_registered = false;
        } else {
          cuda_registered = true;
        }
      }
    }
    hits = misses = inserts = evictions = 0;
  }

  void clear() {
    std::fill(slot_keys.begin(), slot_keys.end(), kEmptyKey);
    std::fill(slot_ref.begin(), slot_ref.end(), 0);
    key_to_slot.clear();
    clock_hand = 0;
    hits = misses = inserts = evictions = 0;
  }

  inline uint8_t* slot_ptr(size_t slot) const {
    return data + slot * slot_bytes;
  }

  inline uint8_t* lookup_ptr(uint64_t key, bool count_stat = true) {
    if (!enabled()) return nullptr;
    auto it = key_to_slot.find(key);
    if (it != key_to_slot.end()) {
      size_t slot = it->second;
      slot_ref[slot] = 1;
      if (count_stat) ++hits;
      return slot_ptr(slot);
    }
    if (count_stat) ++misses;
    return nullptr;
  }

  inline bool contains(uint64_t key) const {
    if (!enabled()) return false;
    return key_to_slot.find(key) != key_to_slot.end();
  }

  // Reserve/overwrite a slot for `key` using global CLOCK replacement.
  // Skips slots holding keys in `protect` so victim spills never clobber
  // experts being promoted in the same batch.
  inline uint8_t* allocate_slot(uint64_t key, bool mark_valid = true,
                                const std::vector<uint64_t>* protect = nullptr) {
    (void)mark_valid;
    auto it = key_to_slot.find(key);
    if (it != key_to_slot.end()) {
      size_t slot = it->second;
      slot_ref[slot] = 1;
      return slot_ptr(slot);
    }
    auto is_protected = [&](uint64_t k) -> bool {
      if (!protect) return false;
      for (uint64_t pk : *protect) {
        if (pk == k) return true;
      }
      return false;
    };
    const size_t N = total_slots;
    for (size_t step = 0; step < N * 2 + 16; ++step) {
      size_t s = clock_hand;
      clock_hand = (s + 1) % N;
      uint64_t old_k = slot_keys[s];
      if (old_k == kEmptyKey) {
        slot_keys[s] = key;
        slot_ref[s] = 1;
        key_to_slot[key] = s;
        ++inserts;
        return slot_ptr(s);
      }
      if (is_protected(old_k)) continue;
      if (slot_ref[s] == 0) {
        key_to_slot.erase(old_k);
        slot_keys[s] = key;
        slot_ref[s] = 1;
        key_to_slot[key] = s;
        ++inserts;
        ++evictions;
        return slot_ptr(s);
      }
      slot_ref[s] = 0;
    }
    size_t s = clock_hand;
    clock_hand = (s + 1) % N;
    if (slot_keys[s] != kEmptyKey) key_to_slot.erase(slot_keys[s]);
    slot_keys[s] = key;
    slot_ref[s] = 1;
    key_to_slot[key] = s;
    ++inserts;
    ++evictions;
    return slot_ptr(s);
  }
};

// ============================================================================
// Multi-Drive Read Request & IoRing Worker Pool
// ============================================================================
struct ReadChunk {
  int drive_id;
  uint64_t file_offset;
  uint32_t size;
  uint64_t dst_offset;
  uint64_t vram_dst_ptr = 0;  // non-zero enables per-chunk overlapped H2D DMA
};

struct MtBatchWave {
  const std::vector<ReadChunk>* per_drive = nullptr;
  uint8_t* dst_base = nullptr;
  bool using_internal_pinned = false;
  bool enable_overlap_h2d = false;
  std::atomic<uint32_t> workers_remaining{0};
  std::atomic<bool> has_error{false};
  std::mutex err_mu;
  std::string err_msg;
  std::atomic<int64_t> drive_end_ns[16];

  // Lock-free MPSC completion ring for overlapped NVMe -> H2D pipelining
  struct ReadyChunk {
    uint64_t vram_ptr;
    uint64_t pinned_off;
    uint32_t size;
  };
  std::vector<ReadyChunk> done_items;
  std::unique_ptr<std::atomic<uint8_t>[]> done_ready;
  size_t done_cap = 0;
  std::atomic<uint32_t> done_write{0};

  void prepare_done_ring(size_t total_chunks) {
    if (total_chunks == 0) return;
    if (done_cap < total_chunks) {
      done_items.resize(total_chunks);
      done_ready = std::make_unique<std::atomic<uint8_t>[]>(total_chunks);
      done_cap = total_chunks;
    }
    for (size_t i = 0; i < total_chunks; ++i) {
      done_ready[i].store(0, std::memory_order_relaxed);
    }
    done_write.store(0, std::memory_order_relaxed);
  }

  inline void push_ready(uint64_t vram_ptr, uint64_t pinned_off, uint32_t sz) {
    uint32_t slot = done_write.fetch_add(1, std::memory_order_acq_rel);
    if (slot < done_cap) {
      done_items[slot] = {vram_ptr, pinned_off, sz};
      done_ready[slot].store(1, std::memory_order_release);
    }
  }
};

struct IoRingWorker {
  int drive_id = 0;
  int worker_idx = 0;
  int active_in_wave = 1;
  HANDLE read_handle = INVALID_HANDLE_VALUE;
  HIORING ioring = nullptr;
  bool buf_registered = false;
  bool files_registered = false;
  size_t registered_bytes = 0;

  std::thread th;
  std::atomic<bool> stop_flag{false};
  std::atomic<bool> sleeping{false};
  std::atomic<uint64_t> job_gen{0};
  MtBatchWave* cur_wave = nullptr;
  int64_t spin_us = 15000;

  ~IoRingWorker() { shutdown(); }

  void init(int did, int widx, const std::wstring& wpath,
            void* pinned_base, size_t pinned_bytes) {
    drive_id = did;
    worker_idx = widx;
    auto& api = IoRingApi::instance();
    // Strictly READ-ONLY unbuffered direct handle
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED |
                  FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING;
    read_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, flags, nullptr);
    if (read_handle == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("CreateFileW(GENERIC_READ) failed err=" +
                               std::to_string(GetLastError()));
    }
    IORING_CREATE_FLAGS cf{};
    HRESULT hr = api.create_fn(IORING_VERSION_3, cf, 2048, 2048, &ioring);
    if (FAILED(hr)) {
      hr = api.create_fn(IORING_VERSION_2, cf, 2048, 2048, &ioring);
    }
    if (FAILED(hr)) {
      shutdown();
      throw std::runtime_error("CreateIoRing failed hr=" +
                               std::to_string((long)hr));
    }
    if (api.reg_files_fn) {
      HANDLE hs[1] = {read_handle};
      if (SUCCEEDED(api.reg_files_fn(ioring, 1, hs, 0x2001))) {
        UINT32 sub = 0;
        if (SUCCEEDED(api.submit_fn(ioring, 1, INFINITE, &sub))) {
          IORING_CQE cqe{};
          if (api.pop_cqe_fn(ioring, &cqe) == S_OK &&
              SUCCEEDED(cqe.ResultCode)) {
            files_registered = true;
          }
        }
      }
    }
    if (api.reg_bufs_fn && pinned_base && pinned_bytes > 0) {
      size_t reg_len = std::min<size_t>(pinned_bytes, 0x7FFFFFFFU);
      IORING_BUFFER_INFO bi{};
      bi.Address = pinned_base;
      bi.Length = static_cast<UINT32>(reg_len);
      if (SUCCEEDED(api.reg_bufs_fn(ioring, 1, &bi, 0x1001))) {
        UINT32 sub = 0;
        if (SUCCEEDED(api.submit_fn(ioring, 1, INFINITE, &sub))) {
          IORING_CQE cqe{};
          if (api.pop_cqe_fn(ioring, &cqe) == S_OK &&
              SUCCEEDED(cqe.ResultCode)) {
            buf_registered = true;
            registered_bytes = reg_len;
          }
        }
      }
    }
    th = std::thread([this]() { run_loop(); });
  }

  void exec_wave(MtBatchWave& wave) {
    auto& api = IoRingApi::instance();
    const auto& chunks = wave.per_drive[drive_id];
    const size_t n = chunks.size();
    const size_t step = static_cast<size_t>(active_in_wave);
    IORING_HANDLE_REF href = files_registered
                                 ? IoRingHandleRefFromIndex(0)
                                 : IoRingHandleRefFromHandle(read_handle);

    size_t idx = static_cast<size_t>(worker_idx);
    while (idx < n) {
      uint32_t queued = 0;
      while (idx < n && queued < 1024) {
        const ReadChunk& c = chunks[idx];
        IORING_BUFFER_REF bref =
            (buf_registered && wave.using_internal_pinned &&
             c.dst_offset + c.size <= registered_bytes)
                ? IoRingBufferRefFromIndexAndOffset(
                      0, static_cast<UINT32>(c.dst_offset))
                : IoRingBufferRefFromPointer(wave.dst_base + c.dst_offset);
        HRESULT hr = api.build_read_fn(ioring, href, bref, c.size,
                                       c.file_offset, idx, IOSQE_FLAGS_NONE);
        if (FAILED(hr)) {
          throw std::runtime_error("BuildIoRingReadFile failed hr=" +
                                   std::to_string((long)hr));
        }
        ++queued;
        idx += step;
      }
      if (queued == 0) break;
      UINT32 sub = 0;
      if (FAILED(api.submit_fn(ioring, 0, 0, &sub))) {
        throw std::runtime_error("SubmitIoRing(kick) failed");
      }
      uint32_t got = 0;
      while (got < queued) {
        IORING_CQE cqe{};
        if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
          if (FAILED(cqe.ResultCode)) {
            throw std::runtime_error("IoRing CQE failed hr=" +
                                     std::to_string((long)cqe.ResultCode));
          }
          if (wave.enable_overlap_h2d) {
            size_t cidx = static_cast<size_t>(cqe.UserData);
            if (cidx < n && chunks[cidx].vram_dst_ptr != 0) {
              wave.push_ready(chunks[cidx].vram_dst_ptr,
                              chunks[cidx].dst_offset, chunks[cidx].size);
            }
          }
          ++got;
        } else {
          UINT32 wsub = 0;
          if (FAILED(api.submit_fn(ioring, 1, INFINITE, &wsub))) {
            throw std::runtime_error("SubmitIoRing(wait) failed");
          }
        }
      }
    }
    if (drive_id < 16) {
      int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
      int64_t prev = wave.drive_end_ns[drive_id].load(std::memory_order_relaxed);
      while (now_ns > prev &&
             !wave.drive_end_ns[drive_id].compare_exchange_weak(
                 prev, now_ns, std::memory_order_relaxed)) {
      }
    }
  }

  void run_loop() {
    uint64_t seen = 0;
    auto& synch = SynchApi::instance();
    while (true) {
      uint64_t cur = job_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        auto t_idle = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while ((cur = job_gen.load(std::memory_order_acquire)) == seen) {
          if (stop_flag.load(std::memory_order_acquire)) return;
          if ((++spins & 63U) == 0) {
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t_idle)
                          .count();
            if (us > spin_us) {
              if (synch.wait_fn) {
                sleeping.store(true, std::memory_order_release);
                uint64_t cmp = seen;
                if (job_gen.load(std::memory_order_acquire) == seen &&
                    !stop_flag.load(std::memory_order_acquire)) {
                  synch.wait_fn(&job_gen, &cmp, sizeof(cmp), 50);
                }
                sleeping.store(false, std::memory_order_release);
              } else {
                Sleep(0);
              }
              continue;
            }
          }
          YieldProcessor();
        }
      }
      if (stop_flag.load(std::memory_order_acquire)) return;
      seen = cur;
      MtBatchWave* w = cur_wave;
      if (w) {
        try {
          exec_wave(*w);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> lk(w->err_mu);
          if (w->err_msg.empty()) w->err_msg = e.what();
          w->has_error.store(true, std::memory_order_release);
        }
        w->workers_remaining.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  void shutdown() {
    if (th.joinable()) {
      stop_flag.store(true, std::memory_order_release);
      job_gen.fetch_add(1, std::memory_order_release);
      auto& synch = SynchApi::instance();
      if (synch.wake_all_fn) synch.wake_all_fn(&job_gen);
      th.join();
    }
    if (ioring) {
      IoRingApi::instance().close_fn(ioring);
      ioring = nullptr;
    }
    if (read_handle && read_handle != INVALID_HANDLE_VALUE) {
      CloseHandle(read_handle);
      read_handle = INVALID_HANDLE_VALUE;
    }
  }
};

enum class SlabLayout : int {
  Single = 0,
  Striped = 1,
  Mirrored = 2,
};

struct DriveState {
  std::wstring path;
  uint64_t file_size = 0;
  double bw_mbps = 4000.0;  // updated by auto-calibration / EWMA

  // DirectStorage
  ComPtr<IDStorageFile> ds_file;
  ComPtr<IDStorageQueue> ds_queue;
  ComPtr<IDStorageStatusArray> ds_status;
  ComPtr<ID3D12Fence> d3d_fence;
  uint64_t fence_val = 0;
  HANDLE shared_fence_handle = nullptr;
  cudaExternalSemaphore_t cuda_ext_sem = nullptr;

  // IoRing multi-thread worker pool
  std::vector<std::unique_ptr<IoRingWorker>> workers;

  // Overlapped fallback handle
  HANDLE ov_handle = INVALID_HANDLE_VALUE;

  void cleanup() {
    for (auto& w : workers) {
      if (w) w->shutdown();
    }
    workers.clear();
    ds_status.Reset();
    ds_queue.Reset();
    ds_file.Reset();
    if (cuda_ext_sem) {
      cudaDestroyExternalSemaphore(cuda_ext_sem);
      cuda_ext_sem = nullptr;
    }
    if (shared_fence_handle) {
      CloseHandle(shared_fence_handle);
      shared_fence_handle = nullptr;
    }
    d3d_fence.Reset();
    if (ov_handle && ov_handle != INVALID_HANDLE_VALUE) {
      CloseHandle(ov_handle);
      ov_handle = INVALID_HANDLE_VALUE;
    }
  }
};

struct ExpertStreamEngine {
  std::string backend;
  std::string init_notes;
  int cuda_device = 0;
  size_t staging_bytes = 0;
  int io_threads_per_drive = kDefaultWorkersPerDrive;

  ComPtr<IDStorageFactory> ds_factory;
  ComPtr<ID3D12Device> d3d_device;
  ComPtr<ID3D12Resource> d3d_staging;
  HANDLE shared_buf_handle = nullptr;
  cudaExternalMemory_t cuda_ext_mem = nullptr;
  void* cuda_staging_ptr = nullptr;
  void* host_pinned_ptr = nullptr;
  void* host_mapped_gpu_ptr = nullptr;

  // Attached slabs
  std::vector<std::unique_ptr<DriveState>> drives;
  SlabLayout layout = SlabLayout::Mirrored;
  uint64_t slot_stride = 0;
  uint64_t num_experts_total = 0;
  uint32_t split_max_experts = 6;
  bool use_ewma = true;
  MtBatchWave mt_wave;

  // Exclusive Tier 1 RAM cache
  ExpertRamCache ram_cache;

  // Telemetry
  uint64_t stat_ssd_batches = 0;
  uint64_t stat_ssd_reads = 0;
  uint64_t stat_ssd_bytes = 0;
  uint64_t stat_ssd_split_experts = 0;
  uint64_t stat_total_batch_us = 0;
  std::vector<uint64_t> stat_drive_bytes;
  std::vector<uint64_t> stat_drive_reads;

  // Reusable scratch vectors (zero steady-state heap alloc on hot decode path)
  std::vector<std::vector<ReadChunk>> tmp_per_drive;
  std::vector<uint64_t> tmp_dst_offs;
  std::vector<uint64_t> tmp_miss_eids;
  std::vector<uint64_t> tmp_miss_vptrs;
  std::vector<uint64_t> tmp_wave_eids;
  std::vector<uint64_t> tmp_wave_vptrs;

  // Double-buffer cursor inside staging_bytes for dstorage_gpu async overlap
  size_t staging_half = 0;
  cudaEvent_t gpu_stg_done[2] = {nullptr, nullptr};
  bool gpu_stg_used[2] = {false, false};

  // Persistent C++ async prefetch thread
  struct AsyncFetchJob {
    std::vector<uint64_t> global_eids;
    std::vector<uint64_t> dst_vram_ptrs;
    cudaStream_t copy_stream = nullptr;
    bool populate_ram_on_miss = false;
  };
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  std::thread async_thread;
  bool async_started = false;
  bool async_stop = false;
  bool async_busy = false;
  bool async_has_job = false;
  AsyncFetchJob async_job;
  std::string async_error;

  ~ExpertStreamEngine() { cleanup(); }

  void stop_async_worker() {
    if (!async_started) return;
    {
      std::unique_lock<std::mutex> lk(async_mu);
      async_done_cv.wait(lk, [&]() { return !async_busy && !async_has_job; });
      async_stop = true;
    }
    async_cv.notify_one();
    if (async_thread.joinable()) async_thread.join();
    async_started = false;
    async_stop = false;
  }

  void ensure_async_worker() {
    if (async_started) return;
    async_stop = false;
    async_busy = false;
    async_has_job = false;
    async_thread = std::thread([this]() {
      CoInitializeEx(nullptr, COINIT_MULTITHREADED);
      cudaSetDevice(cuda_device);
      while (true) {
        AsyncFetchJob job;
        {
          std::unique_lock<std::mutex> lk(async_mu);
          async_cv.wait(lk, [&]() { return async_stop || async_has_job; });
          if (async_stop && !async_has_job) break;
          job = std::move(async_job);
          async_has_job = false;
          async_busy = true;
          async_error.clear();
        }
        std::string err;
        try {
          fetch_experts_to_vram_sync(job.global_eids, job.dst_vram_ptrs,
                                     job.copy_stream, job.populate_ram_on_miss);
        } catch (const std::exception& e) {
          err = e.what();
        }
        {
          std::lock_guard<std::mutex> lk(async_mu);
          async_error = std::move(err);
          async_busy = false;
        }
        async_done_cv.notify_all();
      }
      CoUninitialize();
    });
    async_started = true;
  }

  void wait_fetch_async() {
    if (!async_started) return;
    std::string err;
    {
      std::unique_lock<std::mutex> lk(async_mu);
      async_done_cv.wait(lk, [&]() { return !async_busy && !async_has_job; });
      err = std::move(async_error);
      async_error.clear();
    }
    if (!err.empty()) throw std::runtime_error(err);
  }

  void start_fetch_async(AsyncFetchJob&& job) {
    wait_fetch_async();
    ensure_async_worker();
    {
      std::lock_guard<std::mutex> lk(async_mu);
      async_job = std::move(job);
      async_has_job = true;
    }
    async_cv.notify_one();
  }

  void release_drives() {
    for (auto& d : drives) {
      if (d) d->cleanup();
    }
    drives.clear();
    stat_drive_bytes.clear();
    stat_drive_reads.clear();
  }

  void cleanup() {
    stop_async_worker();
    ram_cache.release();
    release_drives();
    for (int i = 0; i < 2; ++i) {
      if (gpu_stg_done[i]) {
        cudaEventDestroy(gpu_stg_done[i]);
        gpu_stg_done[i] = nullptr;
      }
      gpu_stg_used[i] = false;
    }
    ds_factory.Reset();
    if (cuda_ext_mem) {
      cudaDestroyExternalMemory(cuda_ext_mem);
      cuda_ext_mem = nullptr;
    }
    cuda_staging_ptr = nullptr;
    if (shared_buf_handle) {
      CloseHandle(shared_buf_handle);
      shared_buf_handle = nullptr;
    }
    d3d_staging.Reset();
    d3d_device.Reset();
    if (host_pinned_ptr) {
      cudaFreeHost(host_pinned_ptr);
      host_pinned_ptr = nullptr;
    }
    host_mapped_gpu_ptr = nullptr;
  }

  // ---- Backend Init ----
  bool try_init_dstorage_gpu(size_t buf_bytes) {
    auto& loader = DStorageLoader::instance();
    if (!loader.ensure_loaded()) {
      init_notes += "dstorage_gpu: " + loader.load_error + "; ";
      return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, cuda_device) != cudaSuccess) {
      init_notes += "dstorage_gpu: cudaGetDeviceProperties failed; ";
      return false;
    }
    LUID target_luid{};
    memcpy(&target_luid, prop.luid, sizeof(LUID));
    ComPtr<IUnknown> adapter_unk;
    D3D_FEATURE_LEVEL feat_level = D3D_FEATURE_LEVEL_12_0;

    ComPtr<IDXGIFactory4> factory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
      ComPtr<IDXGIAdapter1> dxgi_adapter;
      if (SUCCEEDED(
              factory->EnumAdapterByLuid(target_luid, IID_PPV_ARGS(&dxgi_adapter))))
        adapter_unk = dxgi_adapter;
    }
    if (!adapter_unk) {
      ComPtr<IDXCoreAdapterFactory> dxcore_fac;
      if (SUCCEEDED(DXCoreCreateAdapterFactory(IID_PPV_ARGS(&dxcore_fac)))) {
        ComPtr<IDXCoreAdapter> dxcore_adapter;
        if (SUCCEEDED(dxcore_fac->GetAdapterByLuid(
                target_luid, IID_PPV_ARGS(&dxcore_adapter)))) {
          adapter_unk = dxcore_adapter;
          feat_level = D3D_FEATURE_LEVEL_1_0_CORE;
        }
      }
    }
    if (!adapter_unk) {
      init_notes += "dstorage_gpu: CUDA GPU LUID not found; ";
      return false;
    }
    if (FAILED(D3D12CreateDevice(adapter_unk.Get(), feat_level,
                                 IID_PPV_ARGS(&d3d_device)))) {
      init_notes += "dstorage_gpu: D3D12CreateDevice failed; ";
      return false;
    }
    size_t aligned_bytes = (buf_bytes + 65535ULL) & ~65535ULL;
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = aligned_bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(d3d_device->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON,
            nullptr, IID_PPV_ARGS(&d3d_staging)))) {
      init_notes += "dstorage_gpu: CreateCommittedResource failed; ";
      return false;
    }
    if (FAILED(d3d_device->CreateSharedHandle(
            d3d_staging.Get(), nullptr, GENERIC_ALL, nullptr,
            &shared_buf_handle))) {
      init_notes += "dstorage_gpu: CreateSharedHandle failed; ";
      return false;
    }
    cudaSetDevice(cuda_device);
    cudaExternalMemoryHandleDesc em_desc{};
    em_desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    em_desc.handle.win32.handle = shared_buf_handle;
    em_desc.size = aligned_bytes;
    em_desc.flags = cudaExternalMemoryDedicated;
    if (cudaImportExternalMemory(&cuda_ext_mem, &em_desc) != cudaSuccess) {
      init_notes += "dstorage_gpu: cudaImportExternalMemory failed; ";
      return false;
    }
    cudaExternalMemoryBufferDesc buf_desc{};
    buf_desc.offset = 0;
    buf_desc.size = aligned_bytes;
    if (cudaExternalMemoryGetMappedBuffer(&cuda_staging_ptr, cuda_ext_mem,
                                          &buf_desc) != cudaSuccess) {
      init_notes += "dstorage_gpu: cudaExternalMemoryGetMappedBuffer failed; ";
      return false;
    }
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(loader.get_factory(IID_PPV_ARGS(&ds_factory)))) {
      init_notes += "dstorage_gpu: DStorageGetFactory failed; ";
      return false;
    }
    ds_factory->SetStagingBufferSize(128 * 1024 * 1024);
    DSTORAGE_QUEUE_DESC probe_qd{};
    probe_qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
    probe_qd.Priority = DSTORAGE_PRIORITY_REALTIME;
    probe_qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    probe_qd.Device = d3d_device.Get();
    ComPtr<IDStorageQueue> probe_q;
    HRESULT qhr = ds_factory->CreateQueue(&probe_qd, IID_PPV_ARGS(&probe_q));
    if (FAILED(qhr)) {
      char hbuf[64];
      snprintf(hbuf, sizeof(hbuf), "0x%08lx", (unsigned long)qhr);
      init_notes += std::string("dstorage_gpu: CreateQueue(Device) hr=") +
                    hbuf + " (MCDM unsupported by dstoragecore DXGI lookup); ";
      return false;
    }
    probe_q.Reset();
    // Also allocate a small pinned host buffer for RAM cache staging fallback
    if (cudaHostAlloc(&host_pinned_ptr, 64ULL << 20, cudaHostAllocMapped) ==
        cudaSuccess) {
      cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    }
    for (int i = 0; i < 2; ++i) {
      cudaEventCreateWithFlags(&gpu_stg_done[i], cudaEventDisableTiming);
    }
    staging_bytes = aligned_bytes;
    backend = "dstorage_gpu";
    return true;
  }

  bool try_init_dstorage_mem(size_t buf_bytes) {
    auto& loader = DStorageLoader::instance();
    if (!loader.ensure_loaded()) {
      init_notes += "dstorage_mem: " + loader.load_error + "; ";
      return false;
    }
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(loader.get_factory(IID_PPV_ARGS(&ds_factory)))) {
      init_notes += "dstorage_mem: DStorageGetFactory failed; ";
      return false;
    }
    DSTORAGE_QUEUE_DESC qd{};
    qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
    qd.Priority = DSTORAGE_PRIORITY_REALTIME;
    qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    qd.Device = nullptr;
    ComPtr<IDStorageQueue> probe_q;
    if (FAILED(ds_factory->CreateQueue(&qd, IID_PPV_ARGS(&probe_q)))) {
      init_notes += "dstorage_mem: CreateQueue failed; ";
      return false;
    }
    probe_q.Reset();

    cudaSetDevice(cuda_device);
    size_t aligned_bytes = align_up_u64(buf_bytes, kSectorSize);
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) !=
        cudaSuccess) {
      init_notes += "dstorage_mem: cudaHostAlloc failed; ";
      return false;
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = "dstorage_mem";
    return true;
  }

  bool try_init_ioring_mt(size_t buf_bytes) {
    auto& api = IoRingApi::instance();
    if (!api.available) {
      init_notes += "ioring_mt: Windows 11 IoRing API unavailable; ";
      return false;
    }
    IORING_CREATE_FLAGS flags{};
    HIORING probe = nullptr;
    HRESULT hr = api.create_fn(IORING_VERSION_3, flags, 256, 256, &probe);
    if (FAILED(hr))
      hr = api.create_fn(IORING_VERSION_2, flags, 256, 256, &probe);
    if (FAILED(hr)) {
      init_notes += "ioring_mt: CreateIoRing failed; ";
      return false;
    }
    api.close_fn(probe);
    cudaSetDevice(cuda_device);
    size_t aligned_bytes = align_up_u64(buf_bytes, kSectorSize);
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) !=
        cudaSuccess) {
      init_notes += "ioring_mt: cudaHostAlloc failed; ";
      return false;
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = "ioring_mt";
    return true;
  }

  void init_overlapped(size_t buf_bytes) {
    cudaSetDevice(cuda_device);
    size_t aligned_bytes = align_up_u64(buf_bytes, kSectorSize);
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) !=
        cudaSuccess) {
      throw std::runtime_error("overlapped: cudaHostAlloc failed");
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = "overlapped";
  }

  void init(const std::string& requested_mode, int dev, size_t buf_bytes,
            int threads_per_drive, const std::string& mcdm_fallback) {
    cuda_device = dev;
    if (threads_per_drive > 0) io_threads_per_drive = threads_per_drive;
    if (buf_bytes < 16ULL * 1024 * 1024) buf_bytes = 16ULL * 1024 * 1024;

    if (requested_mode == "direct_gpu") {
      if (try_init_dstorage_gpu(buf_bytes)) return;
      cleanup();
      if (mcdm_fallback == "dstorage_mem") {
        if (try_init_dstorage_mem(buf_bytes)) return;
        cleanup();
        if (try_init_ioring_mt(buf_bytes)) return;
      } else {
        if (try_init_ioring_mt(buf_bytes)) return;
        cleanup();
        if (try_init_dstorage_mem(buf_bytes)) return;
      }
      cleanup();
      init_overlapped(buf_bytes);
      return;
    }
    if (requested_mode == "dstorage_gpu") {
      if (!try_init_dstorage_gpu(buf_bytes))
        throw std::runtime_error("dstorage_gpu init failed: " + init_notes);
      return;
    }
    if (requested_mode == "dstorage_mem") {
      if (!try_init_dstorage_mem(buf_bytes))
        throw std::runtime_error("dstorage_mem init failed: " + init_notes);
      return;
    }
    if (requested_mode == "ioring_mt") {
      if (!try_init_ioring_mt(buf_bytes))
        throw std::runtime_error("ioring_mt init failed: " + init_notes);
      return;
    }
    if (requested_mode == "overlapped") {
      init_overlapped(buf_bytes);
      return;
    }
    // "auto": prefer dstorage_mem? No, auto tries ioring_mt -> dstorage_mem -> overlapped
    if (try_init_ioring_mt(buf_bytes)) return;
    cleanup();
    if (try_init_dstorage_mem(buf_bytes)) return;
    cleanup();
    init_overlapped(buf_bytes);
  }

  // ---- Attach Read-Only Slabs ----
  void attach_slabs(const std::vector<std::string>& paths, SlabLayout lay,
                    uint64_t stride, uint64_t total_experts,
                    const std::vector<double>& explicit_weights,
                    bool auto_calibrate) {
    wait_fetch_async();
    release_drives();
    if (paths.empty()) throw std::runtime_error("attach_slabs: empty paths");
    if ((stride & kSectorMask) != 0)
      throw std::runtime_error("attach_slabs: slot_stride must be 4KB aligned");
    layout = lay;
    slot_stride = stride;
    num_experts_total = total_experts;
    drives.reserve(paths.size());

    for (size_t di = 0; di < paths.size(); ++di) {
      auto d = std::make_unique<DriveState>();
      d->path = utf8_to_wide(paths[di]);
      WIN32_FILE_ATTRIBUTE_DATA fad{};
      if (!GetFileAttributesExW(d->path.c_str(), GetFileExInfoStandard, &fad)) {
        throw std::runtime_error("Slab file not found: " + paths[di]);
      }
      LARGE_INTEGER li{};
      li.LowPart = fad.nFileSizeLow;
      li.HighPart = static_cast<LONG>(fad.nFileSizeHigh);
      d->file_size = static_cast<uint64_t>(li.QuadPart);

      if (backend == "ioring_mt") {
        int nw = std::max(1, std::min(io_threads_per_drive, 16));
        d->workers.reserve(nw);
        for (int w = 0; w < nw; ++w) {
          auto wk = std::make_unique<IoRingWorker>();
          wk->init(static_cast<int>(di), w, d->path, host_pinned_ptr,
                   staging_bytes);
          d->workers.push_back(std::move(wk));
        }
      } else if (backend == "dstorage_gpu") {
        HRESULT hr =
            ds_factory->OpenFile(d->path.c_str(), IID_PPV_ARGS(&d->ds_file));
        if (FAILED(hr))
          throw std::runtime_error("IDStorageFactory::OpenFile failed for " +
                                   paths[di] + " hr=" + std::to_string((long)hr));
        DSTORAGE_QUEUE_DESC qd{};
        qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
        qd.Priority = DSTORAGE_PRIORITY_REALTIME;
        qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        qd.Device = d3d_device.Get();
        hr = ds_factory->CreateQueue(&qd, IID_PPV_ARGS(&d->ds_queue));
        if (FAILED(hr))
          throw std::runtime_error("dstorage_gpu CreateQueue failed");
        hr = d3d_device->CreateFence(0, D3D12_FENCE_FLAG_SHARED,
                                     IID_PPV_ARGS(&d->d3d_fence));
        if (FAILED(hr))
          throw std::runtime_error("dstorage_gpu CreateFence failed");
        hr = d3d_device->CreateSharedHandle(d->d3d_fence.Get(), nullptr,
                                            GENERIC_ALL, nullptr,
                                            &d->shared_fence_handle);
        if (FAILED(hr))
          throw std::runtime_error("dstorage_gpu CreateSharedHandle failed");
        cudaExternalSemaphoreHandleDesc sem_desc{};
        sem_desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
        sem_desc.handle.win32.handle = d->shared_fence_handle;
        cudaError_t ce =
            cudaImportExternalSemaphore(&d->cuda_ext_sem, &sem_desc);
        if (ce != cudaSuccess)
          throw std::runtime_error(
              "dstorage_gpu cudaImportExternalSemaphore failed");
      } else if (backend == "dstorage_mem") {
        HRESULT hr =
            ds_factory->OpenFile(d->path.c_str(), IID_PPV_ARGS(&d->ds_file));
        if (FAILED(hr))
          throw std::runtime_error("IDStorageFactory::OpenFile failed for " +
                                   paths[di] + " hr=" + std::to_string((long)hr));
        DSTORAGE_QUEUE_DESC qd{};
        qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
        qd.Priority = DSTORAGE_PRIORITY_REALTIME;
        qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        qd.Device = nullptr;
        hr = ds_factory->CreateQueue(&qd, IID_PPV_ARGS(&d->ds_queue));
        if (FAILED(hr))
          throw std::runtime_error("dstorage_mem CreateQueue failed");
        hr = ds_factory->CreateStatusArray(1, "exp_status",
                                           IID_PPV_ARGS(&d->ds_status));
        if (FAILED(hr))
          throw std::runtime_error("dstorage_mem CreateStatusArray failed");
      } else {
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED |
                      FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING;
        d->ov_handle = CreateFileW(d->path.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   flags, nullptr);
        if (d->ov_handle == INVALID_HANDLE_VALUE)
          throw std::runtime_error("CreateFileW failed for " + paths[di]);
      }
      drives.push_back(std::move(d));
    }

    stat_drive_bytes.assign(drives.size(), 0);
    stat_drive_reads.assign(drives.size(), 0);

    if (!explicit_weights.empty()) {
      set_drive_weights(explicit_weights);
    } else if (auto_calibrate && layout == SlabLayout::Mirrored &&
               drives.size() >= 2 && backend != "dstorage_gpu") {
      calibrate_drives();
    } else if (auto_calibrate && layout == SlabLayout::Mirrored &&
               drives.size() >= 2 && backend == "dstorage_gpu") {
      // Quick Win32 unbuffered probe so we don't perturb D3D12 queues
      calibrate_drives_win32();
    }
  }

  void set_drive_weights(const std::vector<double>& weights) {
    if (weights.size() != drives.size())
      throw std::runtime_error("drive_weights length must match num_drives");
    use_ewma = false;
    for (size_t i = 0; i < drives.size(); ++i) {
      drives[i]->bw_mbps = std::max(100.0, weights[i] * 100.0);
    }
  }

  void calibrate_drives_win32() {
    // Fast ~20 ms read-only bandwidth probe per drive (16 x 1 MiB)
    constexpr uint64_t kBlock = 1024ULL * 1024ULL;
    constexpr int kBlocks = 16;
    void* tmp = VirtualAlloc(nullptr, kBlock, MEM_COMMIT | MEM_RESERVE,
                             PAGE_READWRITE);
    if (!tmp) return;
    for (size_t di = 0; di < drives.size(); ++di) {
      HANDLE h = CreateFileW(
          drives[di]->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
          OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
          nullptr);
      if (h == INVALID_HANDLE_VALUE) continue;
      uint64_t max_off =
          (drives[di]->file_size > kBlock) ? (drives[di]->file_size - kBlock) : 0;
      uint64_t step = (max_off > 0 && kBlocks > 1) ? (max_off / (kBlocks - 1)) : 0;
      step &= ~kSectorMask;
      auto t0 = std::chrono::steady_clock::now();
      uint64_t got_total = 0;
      for (int b = 0; b < kBlocks; ++b) {
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(std::min(step * b, max_off));
        SetFilePointerEx(h, pos, nullptr, FILE_BEGIN);
        DWORD got = 0;
        if (!ReadFile(h, tmp, static_cast<DWORD>(kBlock), &got, nullptr)) break;
        got_total += got;
      }
      auto t1 = std::chrono::steady_clock::now();
      CloseHandle(h);
      double sec = std::chrono::duration<double>(t1 - t0).count();
      if (sec > 1e-5 && got_total > 0) {
        double mbps = (static_cast<double>(got_total) / (1024.0 * 1024.0)) / sec;
        drives[di]->bw_mbps = std::clamp(mbps, 200.0, 20000.0);
      }
    }
    VirtualFree(tmp, 0, MEM_RELEASE);
  }

  void calibrate_drives() {
    // Use the active fast backend to measure real concurrent read BW per drive
    constexpr uint64_t kProbeBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB
    if (staging_bytes < kProbeBytes) {
      calibrate_drives_win32();
      return;
    }
    uint8_t* base = static_cast<uint8_t*>(host_pinned_ptr);
    for (size_t di = 0; di < drives.size(); ++di) {
      uint64_t avail = drives[di]->file_size;
      if (avail < kSectorSize) continue;
      uint64_t nbytes = std::min<uint64_t>(kProbeBytes, avail & ~kSectorMask);
      // Warmup 4 MiB first so NVMe idle power-state ramp does not skew initial
      // bandwidth ratios (e.g. P5 Plus vs FireCuda 520).
      uint64_t warm_bytes = std::min<uint64_t>(4ULL << 20, nbytes);
      {
        std::vector<std::vector<ReadChunk>> warm_d(drives.size());
        uint64_t off = 0;
        while (off < warm_bytes) {
          uint32_t sz = static_cast<uint32_t>(
              std::min<uint64_t>(kIoRingSubReadBytes, warm_bytes - off));
          warm_d[di].push_back({static_cast<int>(di), off, sz, off, 0});
          off += sz;
        }
        try {
          execute_read_plan(warm_d, base, nullptr, true, nullptr, false);
        } catch (...) {
          continue;
        }
      }
      std::vector<std::vector<ReadChunk>> per_d(drives.size());
      uint64_t off = 0;
      while (off < nbytes) {
        uint32_t sz = static_cast<uint32_t>(
            std::min<uint64_t>(kIoRingSubReadBytes, nbytes - off));
        per_d[di].push_back({static_cast<int>(di), off, sz, off, 0});
        off += sz;
      }
      auto t0 = std::chrono::steady_clock::now();
      try {
        execute_read_plan(per_d, base, nullptr, true, nullptr, false);
      } catch (...) {
        continue;
      }
      auto t1 = std::chrono::steady_clock::now();
      double sec = std::chrono::duration<double>(t1 - t0).count();
      if (sec > 1e-5) {
        double mbps = (static_cast<double>(nbytes) / (1024.0 * 1024.0)) / sec;
        drives[di]->bw_mbps = std::clamp(mbps, 200.0, 20000.0);
      }
    }
  }

  // ---- Request Planning (Sub-Expert Split + EFT Tail Split) ----
  void append_chunk_with_subreads(std::vector<ReadChunk>& out, int did,
                                  uint64_t foff, uint64_t size,
                                  uint64_t doff, uint64_t vram_base_ptr) const {
    if (backend == "ioring_mt" && size > kIoRingSubReadBytes) {
      uint64_t rem = size;
      uint64_t cur = 0;
      while (rem > 0) {
        uint32_t step = static_cast<uint32_t>(std::min<uint64_t>(
            kIoRingSubReadBytes, rem));
        uint64_t vp = (vram_base_ptr != 0) ? (vram_base_ptr + cur) : 0;
        out.push_back({did, foff + cur, step, doff + cur, vp});
        cur += step;
        rem -= step;
      }
    } else {
      out.push_back({did, foff, static_cast<uint32_t>(size), doff, vram_base_ptr});
    }
  }

  // Split one expert (`slot_stride` bytes) proportionally across all drives
  // with exact 4KB sector alignment and sum == slot_stride.
  void split_expert_proportional(
      uint64_t file_base_off, uint64_t dst_base_off, uint64_t vram_expert_ptr,
      const std::vector<double>& target_weights,
      std::vector<std::vector<ReadChunk>>& per_drive) const {
    const size_t D = drives.size();
    const uint64_t total_sectors = slot_stride / kSectorSize;
    const uint64_t min_sectors = kMinSplitChunkBytes / kSectorSize;

    double wsum = 0.0;
    for (double w : target_weights) wsum += std::max(0.0, w);
    if (wsum <= 0.0 || D <= 1) {
      append_chunk_with_subreads(per_drive[0], 0, file_base_off, slot_stride,
                                 dst_base_off, vram_expert_ptr);
      return;
    }

    std::vector<uint64_t> sec(D, 0);
    uint64_t used = 0;
    int last_active = 0;
    for (size_t d = 0; d < D; ++d) {
      if (target_weights[d] <= 0.0) continue;
      last_active = static_cast<int>(d);
      uint64_t s = static_cast<uint64_t>(
          std::floor(static_cast<double>(total_sectors) *
                     (target_weights[d] / wsum)));
      if (s < min_sectors && total_sectors >= min_sectors * D) {
        s = min_sectors;
      }
      if (used + s > total_sectors) s = total_sectors - used;
      sec[d] = s;
      used += s;
    }
    if (used < total_sectors) {
      sec[last_active] += (total_sectors - used);
    }

    uint64_t off = 0;
    for (size_t d = 0; d < D; ++d) {
      if (sec[d] == 0) continue;
      uint64_t bytes = sec[d] * kSectorSize;
      uint64_t vp = (vram_expert_ptr != 0) ? (vram_expert_ptr + off) : 0;
      append_chunk_with_subreads(per_drive[d], static_cast<int>(d),
                                 file_base_off + off, bytes,
                                 dst_base_off + off, vp);
      off += bytes;
    }
  }

  // Water-fill final expert across all drives to equalize predicted finish time
  void split_expert_waterfill(
      uint64_t file_base_off, uint64_t dst_base_off, uint64_t vram_expert_ptr,
      const std::vector<double>& queued_bytes,
      std::vector<std::vector<ReadChunk>>& per_drive) const {
    const size_t D = drives.size();
    double lo = 0.0, hi = 0.0;
    double min_bw = 1e18;
    for (size_t d = 0; d < D; ++d) {
      double bw = std::max(100.0, drives[d]->bw_mbps);
      min_bw = std::min(min_bw, bw);
      double t = queued_bytes[d] / bw;
      hi = std::max(hi, t);
    }
    hi += static_cast<double>(slot_stride) / min_bw + 1.0;
    for (int it = 0; it < 40; ++it) {
      double mid = 0.5 * (lo + hi);
      double cap = 0.0;
      for (size_t d = 0; d < D; ++d) {
        double bw = std::max(100.0, drives[d]->bw_mbps);
        double add = mid * bw - queued_bytes[d];
        if (add > 0.0) cap += add;
      }
      if (cap >= static_cast<double>(slot_stride)) hi = mid;
      else lo = mid;
    }
    std::vector<double> w(D, 0.0);
    for (size_t d = 0; d < D; ++d) {
      double bw = std::max(100.0, drives[d]->bw_mbps);
      double add = hi * bw - queued_bytes[d];
      w[d] = (add > 0.0) ? add : 0.0;
    }
    split_expert_proportional(file_base_off, dst_base_off, vram_expert_ptr, w,
                              per_drive);
  }

  void build_plan(const std::vector<uint64_t>& eids,
                  const std::vector<uint64_t>& dst_offs,
                  const std::vector<uint64_t>* vram_ptrs,
                  std::vector<std::vector<ReadChunk>>& per_drive,
                  uint64_t& split_count_out) const {
    const size_t D = drives.size();
    const size_t M = eids.size();
    if (per_drive.size() != D) per_drive.resize(D);
    for (size_t d = 0; d < D; ++d) per_drive[d].clear();
    split_count_out = 0;
    if (M == 0 || D == 0) return;

    auto vptr_of = [&](size_t i) -> uint64_t {
      return (vram_ptrs && i < vram_ptrs->size()) ? (*vram_ptrs)[i] : 0;
    };

    if (layout == SlabLayout::Single || D == 1) {
      for (size_t i = 0; i < M; ++i) {
        append_chunk_with_subreads(per_drive[0], 0, eids[i] * slot_stride,
                                   slot_stride, dst_offs[i], vptr_of(i));
      }
      return;
    }

    if (layout == SlabLayout::Striped) {
      for (size_t i = 0; i < M; ++i) {
        uint64_t eid = eids[i];
        int d = static_cast<int>(eid % D);
        uint64_t foff = (eid / D) * slot_stride;
        append_chunk_with_subreads(per_drive[d], d, foff, slot_stride,
                                   dst_offs[i], vptr_of(i));
      }
      return;
    }

    // Mirrored heterogeneous multi-SSD scheduling
    std::vector<double> bw_weights(D);
    for (size_t d = 0; d < D; ++d) {
      bw_weights[d] = std::max(100.0, drives[d]->bw_mbps);
    }

    if (M <= static_cast<size_t>(split_max_experts)) {
      for (size_t i = 0; i < M; ++i) {
        split_expert_proportional(eids[i] * slot_stride, dst_offs[i],
                                  vptr_of(i), bw_weights, per_drive);
        ++split_count_out;
      }
      return;
    }

    std::vector<double> queued(D, 0.0);
    for (size_t i = 0; i + 1 < M; ++i) {
      size_t best_d = 0;
      double best_eft = (queued[0] + static_cast<double>(slot_stride)) /
                        bw_weights[0];
      for (size_t d = 1; d < D; ++d) {
        double eft = (queued[d] + static_cast<double>(slot_stride)) /
                     bw_weights[d];
        if (eft < best_eft) {
          best_eft = eft;
          best_d = d;
        }
      }
      append_chunk_with_subreads(per_drive[best_d], static_cast<int>(best_d),
                                 eids[i] * slot_stride, slot_stride,
                                 dst_offs[i], vptr_of(i));
      queued[best_d] += static_cast<double>(slot_stride);
    }
    split_expert_waterfill(eids[M - 1] * slot_stride, dst_offs[M - 1],
                           vptr_of(M - 1), queued, per_drive);
    ++split_count_out;
  }

  // ---- Execute Multi-Drive Read Plan ----
  void execute_read_plan(const std::vector<std::vector<ReadChunk>>& per_drive,
                         uint8_t* dst_host_base,
                         cudaStream_t gpu_wait_stream,
                         bool using_internal_pinned,
                         std::vector<uint64_t>* out_drive_bytes,
                         bool overlap_h2d) {
    const size_t D = drives.size();
    std::vector<int> active_ds;
    std::vector<uint64_t> dbytes(D, 0);
    uint64_t total_reads = 0;
    for (size_t d = 0; d < D; ++d) {
      if (per_drive[d].empty()) continue;
      active_ds.push_back(static_cast<int>(d));
      for (const auto& c : per_drive[d]) dbytes[d] += c.size;
      total_reads += per_drive[d].size();
    }
    if (active_ds.empty()) return;
    if (out_drive_bytes) *out_drive_bytes = dbytes;

    auto t_start = std::chrono::steady_clock::now();
    int64_t t_start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             t_start.time_since_epoch())
                             .count();

    if (backend == "ioring_mt") {
      mt_wave.per_drive = per_drive.data();
      mt_wave.dst_base = dst_host_base;
      mt_wave.using_internal_pinned = using_internal_pinned;
      mt_wave.enable_overlap_h2d = overlap_h2d;
      if (overlap_h2d) {
        mt_wave.prepare_done_ring(static_cast<size_t>(total_reads));
      }
      mt_wave.has_error.store(false, std::memory_order_relaxed);
      mt_wave.err_msg.clear();
      for (size_t i = 0; i < 16; ++i) {
        mt_wave.drive_end_ns[i].store(t_start_ns, std::memory_order_relaxed);
      }

      uint32_t total_workers = 0;
      std::vector<int> act_per_d(active_ds.size(), 1);
      for (size_t i = 0; i < active_ds.size(); ++i) {
        int d = active_ds[i];
        int max_w = static_cast<int>(drives[d]->workers.size());
        int want_w = static_cast<int>(per_drive[d].size());
        int act_w = std::max(1, std::min(max_w, want_w));
        act_per_d[i] = act_w;
        total_workers += static_cast<uint32_t>(act_w);
      }
      mt_wave.workers_remaining.store(total_workers, std::memory_order_release);

      auto& synch = SynchApi::instance();
      for (size_t i = 0; i < active_ds.size(); ++i) {
        int d = active_ds[i];
        int act_w = act_per_d[i];
        for (int wi = 0; wi < act_w; ++wi) {
          auto& wk = drives[d]->workers[wi];
          wk->active_in_wave = act_w;
          wk->cur_wave = &mt_wave;
          wk->job_gen.fetch_add(1, std::memory_order_release);
          if (wk->sleeping.load(std::memory_order_acquire) &&
              synch.wake_all_fn) {
            synch.wake_all_fn(&wk->job_gen);
          }
        }
      }

      // Overlapped drain loop: launch cudaMemcpyAsync(H2D) per 256 KiB chunk
      // THE INSTANT its NVMe CQE completes, while remaining SSD reads are in flight!
      uint32_t done_read = 0;
      while (mt_wave.workers_remaining.load(std::memory_order_acquire) > 0) {
        if (overlap_h2d) {
          bool progressed = false;
          while (done_read < mt_wave.done_cap &&
                 mt_wave.done_ready[done_read].load(std::memory_order_acquire)) {
            const auto& it = mt_wave.done_items[done_read];
            cudaMemcpyAsync(
                reinterpret_cast<void*>(static_cast<uintptr_t>(it.vram_ptr)),
                dst_host_base + it.pinned_off, it.size,
                cudaMemcpyHostToDevice, gpu_wait_stream);
            ++done_read;
            progressed = true;
          }
          if (!progressed) YieldProcessor();
        } else {
          YieldProcessor();
        }
      }
      if (overlap_h2d) {
        uint32_t final_w = mt_wave.done_write.load(std::memory_order_acquire);
        while (done_read < final_w && done_read < mt_wave.done_cap) {
          while (!mt_wave.done_ready[done_read].load(std::memory_order_acquire)) {
            YieldProcessor();
          }
          const auto& it = mt_wave.done_items[done_read];
          cudaMemcpyAsync(
              reinterpret_cast<void*>(static_cast<uintptr_t>(it.vram_ptr)),
              dst_host_base + it.pinned_off, it.size,
              cudaMemcpyHostToDevice, gpu_wait_stream);
          ++done_read;
        }
      }

      if (mt_wave.has_error.load(std::memory_order_acquire)) {
        throw std::runtime_error(mt_wave.err_msg);
      }
      if (use_ewma) {
        for (int d : active_ds) {
          if (d < 16 && dbytes[d] >= (2ULL << 20)) {
            int64_t end_ns =
                mt_wave.drive_end_ns[d].load(std::memory_order_relaxed);
            double sec = static_cast<double>(end_ns - t_start_ns) * 1e-9;
            if (sec > 5e-5) {
              double mbps =
                  (static_cast<double>(dbytes[d]) / (1024.0 * 1024.0)) / sec;
              mbps = std::clamp(mbps, 200.0, 20000.0);
              drives[d]->bw_mbps = 0.85 * drives[d]->bw_mbps + 0.15 * mbps;
            }
          }
        }
      }
      return;
    }

    if (backend == "dstorage_mem") {
      constexpr size_t kMaxPerSubmit = DSTORAGE_MAX_QUEUE_CAPACITY - 8;
      std::vector<size_t> cursors(active_ds.size(), 0);
      std::vector<bool> d_done(active_ds.size(), false);
      while (true) {
        std::vector<size_t> wave_idx;
        for (size_t i = 0; i < active_ds.size(); ++i) {
          int d = active_ds[i];
          const auto& vec = per_drive[d];
          if (cursors[i] >= vec.size()) continue;
          DriveState& ds = *drives[d];
          size_t end = std::min(vec.size(), cursors[i] + kMaxPerSubmit);
          for (size_t j = cursors[i]; j < end; ++j) {
            const ReadChunk& c = vec[j];
            DSTORAGE_REQUEST dreq{};
            dreq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
            dreq.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            dreq.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            dreq.Source.File.Source = ds.ds_file.Get();
            dreq.Source.File.Offset = c.file_offset;
            dreq.Source.File.Size = c.size;
            dreq.Destination.Memory.Buffer = dst_host_base + c.dst_offset;
            dreq.Destination.Memory.Size = c.size;
            dreq.UncompressedSize = c.size;
            ds.ds_queue->EnqueueRequest(&dreq);
          }
          ds.ds_queue->EnqueueStatus(ds.ds_status.Get(), 0);
          cursors[i] = end;
          d_done[i] = false;
          wave_idx.push_back(i);
        }
        if (wave_idx.empty()) break;

        for (size_t i : wave_idx) drives[active_ds[i]]->ds_queue->Submit();
        size_t rem = wave_idx.size();
        while (rem > 0) {
          for (size_t i : wave_idx) {
            if (d_done[i]) continue;
            DriveState& ds = *drives[active_ds[i]];
            if (ds.ds_status->IsComplete(0)) {
              HRESULT hr = ds.ds_status->GetHResult(0);
              if (FAILED(hr)) {
                throw std::runtime_error("dstorage_mem read failed hr=" +
                                         std::to_string((long)hr));
              }
              d_done[i] = true;
              --rem;
              if (use_ewma && dbytes[active_ds[i]] >= (2ULL << 20)) {
                double sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start)
                                 .count();
                if (sec > 5e-5) {
                  double mbps =
                      (static_cast<double>(dbytes[active_ds[i]]) /
                       (1024.0 * 1024.0)) /
                      sec;
                  mbps = std::clamp(mbps, 200.0, 20000.0);
                  ds.bw_mbps = 0.85 * ds.bw_mbps + 0.15 * mbps;
                }
              }
            }
          }
          if (rem > 0) YieldProcessor();
        }
      }
      return;
    }

    if (backend == "dstorage_gpu") {
      constexpr size_t kMaxPerSubmit = DSTORAGE_MAX_QUEUE_CAPACITY - 8;
      std::vector<size_t> cursors(active_ds.size(), 0);
      std::vector<cudaExternalSemaphore_t> sems;
      std::vector<cudaExternalSemaphoreWaitParams> wps;
      sems.reserve(active_ds.size());
      wps.reserve(active_ds.size());

      while (true) {
        std::vector<int> wave_ds;
        sems.clear();
        wps.clear();
        for (size_t i = 0; i < active_ds.size(); ++i) {
          int d = active_ds[i];
          const auto& vec = per_drive[d];
          if (cursors[i] >= vec.size()) continue;
          DriveState& ds = *drives[d];
          size_t end = std::min(vec.size(), cursors[i] + kMaxPerSubmit);
          for (size_t j = cursors[i]; j < end; ++j) {
            const ReadChunk& c = vec[j];
            if (c.dst_offset + c.size > staging_bytes)
              throw std::runtime_error(
                  "dstorage_gpu read exceeds staging buffer");
            DSTORAGE_REQUEST dreq{};
            dreq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
            dreq.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            dreq.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
            dreq.Source.File.Source = ds.ds_file.Get();
            dreq.Source.File.Offset = c.file_offset;
            dreq.Source.File.Size = c.size;
            dreq.Destination.Buffer.Resource = d3d_staging.Get();
            dreq.Destination.Buffer.Offset = c.dst_offset;
            dreq.Destination.Buffer.Size = c.size;
            dreq.UncompressedSize = c.size;
            ds.ds_queue->EnqueueRequest(&dreq);
          }
          uint64_t sig = ++ds.fence_val;
          ds.ds_queue->EnqueueSignal(ds.d3d_fence.Get(), sig);
          sems.push_back(ds.cuda_ext_sem);
          cudaExternalSemaphoreWaitParams wp{};
          wp.params.fence.value = sig;
          wps.push_back(wp);
          cursors[i] = end;
          wave_ds.push_back(d);
        }
        if (wave_ds.empty()) break;
        for (int d : wave_ds) drives[d]->ds_queue->Submit();
        cudaError_t ce = cudaWaitExternalSemaphoresAsync(
            sems.data(), wps.data(), static_cast<unsigned int>(sems.size()),
            gpu_wait_stream);
        if (ce != cudaSuccess)
          throw std::runtime_error(cudaGetErrorString(ce));
      }
      return;
    }

    // Overlapped fallback
    for (int d : active_ds) {
      HANDLE h = drives[d]->ov_handle;
      for (const auto& c : per_drive[d]) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(c.file_offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(c.file_offset >> 32);
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        DWORD got = 0;
        BOOL ok = ReadFile(h, dst_host_base + c.dst_offset, c.size, &got, &ov);
        if (!ok && GetLastError() == ERROR_IO_PENDING) {
          GetOverlappedResult(h, &ov, &got, TRUE);
        }
        CloseHandle(ov.hEvent);
      }
    }
  }

  void record_ssd_stats(const std::vector<std::vector<ReadChunk>>& per_drive,
                        uint64_t split_cnt, uint64_t batch_us) {
    ++stat_ssd_batches;
    stat_ssd_split_experts += split_cnt;
    stat_total_batch_us += batch_us;
    for (size_t d = 0; d < per_drive.size(); ++d) {
      uint64_t b = 0;
      for (const auto& c : per_drive[d]) b += c.size;
      stat_ssd_reads += per_drive[d].size();
      stat_ssd_bytes += b;
      if (d < stat_drive_bytes.size()) {
        stat_drive_bytes[d] += b;
        stat_drive_reads[d] += per_drive[d].size();
      }
    }
  }

  // ---- Combined Exclusive Fetch: RAM Hits (H2D) + SSD Misses (3-SSD -> GPU) ----
  void fetch_experts_to_vram_sync(const std::vector<uint64_t>& global_eids,
                                  const std::vector<uint64_t>& dst_vram_ptrs,
                                  cudaStream_t copy_stream,
                                  bool populate_ram_on_miss) {
    const size_t n = global_eids.size();
    if (n == 0) return;
    if (n != dst_vram_ptrs.size())
      throw std::runtime_error("global_eids and dst_vram_ptrs length mismatch");
    if (drives.empty())
      throw std::runtime_error("No expert slabs attached");

    auto t0 = std::chrono::steady_clock::now();
    cudaSetDevice(cuda_device);

    tmp_miss_eids.clear();
    tmp_miss_vptrs.clear();
    if (tmp_miss_eids.capacity() < n) {
      tmp_miss_eids.reserve(n);
      tmp_miss_vptrs.reserve(n);
    }

    // 1. Check Tier 1 Host RAM cache first and queue H2D immediately for hits
    size_t ram_stg_cursor = 0;
    const size_t ram_stg_cap = host_pinned_ptr ? (staging_bytes / 2) : 0;
    for (size_t i = 0; i < n; ++i) {
      uint64_t eid = global_eids[i];
      void* vdst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_vram_ptrs[i]));
      uint8_t* rptr = ram_cache.lookup_ptr(eid, true);
      if (rptr) {
        if (ram_cache.cuda_registered) {
          cudaMemcpyAsync(vdst, rptr, slot_stride, cudaMemcpyHostToDevice,
                          copy_stream);
        } else if (host_pinned_ptr && ram_stg_cap >= slot_stride) {
          if (ram_stg_cursor + slot_stride > ram_stg_cap) {
            cudaStreamSynchronize(copy_stream);
            ram_stg_cursor = 0;
          }
          uint8_t* sp = static_cast<uint8_t*>(host_pinned_ptr) + ram_stg_cursor;
          memcpy(sp, rptr, slot_stride);
          cudaMemcpyAsync(vdst, sp, slot_stride, cudaMemcpyHostToDevice,
                          copy_stream);
          ram_stg_cursor += slot_stride;
        } else {
          cudaMemcpyAsync(vdst, rptr, slot_stride, cudaMemcpyHostToDevice,
                          copy_stream);
        }
      } else {
        tmp_miss_eids.push_back(eid);
        tmp_miss_vptrs.push_back(dst_vram_ptrs[i]);
      }
    }

    if (tmp_miss_eids.empty()) return;

    const size_t half_bytes = (backend == "dstorage_gpu")
                                  ? (staging_bytes / 2) & ~kSectorMask
                                  : staging_bytes & ~kSectorMask;
    const size_t max_per_wave =
        std::max<size_t>(1, half_bytes / static_cast<size_t>(slot_stride));

    for (size_t start = 0; start < tmp_miss_eids.size(); start += max_per_wave) {
      size_t end = std::min(tmp_miss_eids.size(), start + max_per_wave);
      size_t m = end - start;

      tmp_wave_eids.assign(tmp_miss_eids.begin() + start,
                           tmp_miss_eids.begin() + end);
      tmp_wave_vptrs.assign(tmp_miss_vptrs.begin() + start,
                            tmp_miss_vptrs.begin() + end);
      size_t base_off = 0;
      if (backend == "dstorage_gpu") {
        size_t h = staging_half & 1;
        staging_half ^= 1;
        if (gpu_stg_used[h]) {
          cudaEventSynchronize(gpu_stg_done[h]);
        }
        base_off = h * half_bytes;

        tmp_dst_offs.resize(m);
        for (size_t k = 0; k < m; ++k) {
          tmp_dst_offs[k] = base_off + k * slot_stride;
        }
        uint64_t split_cnt = 0;
        build_plan(tmp_wave_eids, tmp_dst_offs, nullptr, tmp_per_drive, split_cnt);
        execute_read_plan(tmp_per_drive, nullptr, copy_stream, false, nullptr, false);

        uint8_t* gbase = static_cast<uint8_t*>(cuda_staging_ptr);
        for (size_t k = 0; k < m; ++k) {
          void* vdst =
              reinterpret_cast<void*>(static_cast<uintptr_t>(tmp_wave_vptrs[k]));
          cudaMemcpyAsync(vdst, gbase + tmp_dst_offs[k], slot_stride,
                          cudaMemcpyDeviceToDevice, copy_stream);
          if (populate_ram_on_miss && ram_cache.enabled()) {
            uint8_t* rptr = ram_cache.allocate_slot(tmp_wave_eids[k], true);
            cudaMemcpyAsync(rptr, gbase + tmp_dst_offs[k], slot_stride,
                            cudaMemcpyDeviceToHost, copy_stream);
          }
        }
        cudaEventRecord(gpu_stg_done[h], copy_stream);
        gpu_stg_used[h] = true;
        uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        record_ssd_stats(tmp_per_drive, split_cnt, us);
      } else {
        tmp_dst_offs.resize(m);
        for (size_t k = 0; k < m; ++k) {
          tmp_dst_offs[k] = k * slot_stride;
        }
        const bool do_overlap =
            (backend == "ioring_mt") && (m >= 4);  // Coalesce single H2D/expert for K<=3 (no tiny-copy MCDM contention!)
        uint64_t split_cnt = 0;
        build_plan(tmp_wave_eids, tmp_dst_offs,
                   do_overlap ? &tmp_wave_vptrs : nullptr,
                   tmp_per_drive, split_cnt);
        uint8_t* hbase = static_cast<uint8_t*>(host_pinned_ptr);
        if (start > 0 || ram_stg_cursor > 0) {
          cudaStreamSynchronize(copy_stream);
        }
        execute_read_plan(tmp_per_drive, hbase, copy_stream, true, nullptr,
                          do_overlap);
        if (!do_overlap) {
          for (size_t k = 0; k < m; ++k) {
            void* vdst =
                reinterpret_cast<void*>(static_cast<uintptr_t>(tmp_wave_vptrs[k]));
            cudaMemcpyAsync(vdst, hbase + tmp_dst_offs[k], slot_stride,
                            cudaMemcpyHostToDevice, copy_stream);
          }
        }
        if (populate_ram_on_miss && ram_cache.enabled()) {
          for (size_t k = 0; k < m; ++k) {
            uint8_t* rptr = ram_cache.allocate_slot(tmp_wave_eids[k], true);
            memcpy(rptr, hbase + tmp_dst_offs[k], slot_stride);
          }
        }
        uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        record_ssd_stats(tmp_per_drive, split_cnt, us);
      }
    }
  }

  // ---- Exclusive Eviction Spill: Tier 0 VRAM -> Tier 1 RAM ----
  size_t spill_vram_to_ram(const std::vector<uint64_t>& global_eids,
                           const std::vector<uint64_t>& src_vram_ptrs,
                           cudaStream_t d2h_stream,
                           const std::vector<uint64_t>* protect_eids = nullptr) {
    if (!ram_cache.enabled() || global_eids.empty()) return 0;
    if (global_eids.size() != src_vram_ptrs.size())
      throw std::runtime_error("spill length mismatch");
    wait_fetch_async();
    cudaSetDevice(cuda_device);
    size_t spilled = 0;
    size_t stg_off = 0;
    for (size_t i = 0; i < global_eids.size(); ++i) {
      uint64_t eid = global_eids[i];
      if (ram_cache.contains(eid)) continue;
      uint8_t* rptr = ram_cache.allocate_slot(eid, true, protect_eids);
      const void* vsrc =
          reinterpret_cast<const void*>(static_cast<uintptr_t>(src_vram_ptrs[i]));
      if (ram_cache.cuda_registered) {
        cudaMemcpyAsync(rptr, vsrc, slot_stride, cudaMemcpyDeviceToHost,
                        d2h_stream);
      } else if (host_pinned_ptr && staging_bytes >= slot_stride) {
        if (stg_off + slot_stride > staging_bytes) stg_off = 0;
        uint8_t* sp = static_cast<uint8_t*>(host_pinned_ptr) + stg_off;
        cudaMemcpyAsync(sp, vsrc, slot_stride, cudaMemcpyDeviceToHost,
                        d2h_stream);
        cudaStreamSynchronize(d2h_stream);
        memcpy(rptr, sp, slot_stride);
        stg_off += slot_stride;
      } else {
        cudaMemcpyAsync(rptr, vsrc, slot_stride, cudaMemcpyDeviceToHost,
                        d2h_stream);
      }
      ++spilled;
    }
    return spilled;
  }

  // ---- Raw Multi-SSD Read (bypasses RAM cache, for testing/benchmarking) ----
  void read_experts_raw(const std::vector<uint64_t>& global_eids,
                        uint8_t* dst_host_ptr, void* dst_gpu_ptr,
                        cudaStream_t stream) {
    if (global_eids.empty()) return;
    if (drives.empty()) throw std::runtime_error("No expert slabs attached");
    const size_t n = global_eids.size();
    const uint64_t need = static_cast<uint64_t>(n) * slot_stride;
    if (!dst_host_ptr && need > staging_bytes)
      throw std::runtime_error("Raw expert batch exceeds staging_bytes");

    auto t0 = std::chrono::steady_clock::now();
    tmp_dst_offs.resize(n);
    for (size_t i = 0; i < n; ++i) tmp_dst_offs[i] = i * slot_stride;
    uint64_t split_cnt = 0;

    if (backend == "dstorage_gpu") {
      build_plan(global_eids, tmp_dst_offs, nullptr, tmp_per_drive, split_cnt);
      execute_read_plan(tmp_per_drive, nullptr, stream, false, nullptr, false);
      if (dst_gpu_ptr && dst_gpu_ptr != cuda_staging_ptr) {
        cudaMemcpyAsync(dst_gpu_ptr, cuda_staging_ptr, need,
                        cudaMemcpyDeviceToDevice, stream);
      }
    } else {
      uint8_t* base =
          dst_host_ptr ? dst_host_ptr : static_cast<uint8_t*>(host_pinned_ptr);
      bool internal = (base == static_cast<uint8_t*>(host_pinned_ptr));
      bool do_overlap = (backend == "ioring_mt" && dst_gpu_ptr != nullptr &&
                         dst_gpu_ptr != host_mapped_gpu_ptr);
      if (do_overlap) {
        tmp_wave_vptrs.resize(n);
        uint64_t gbase = reinterpret_cast<uintptr_t>(dst_gpu_ptr);
        for (size_t i = 0; i < n; ++i) {
          tmp_wave_vptrs[i] = gbase + i * slot_stride;
        }
      }
      build_plan(global_eids, tmp_dst_offs,
                 do_overlap ? &tmp_wave_vptrs : nullptr,
                 tmp_per_drive, split_cnt);
      execute_read_plan(tmp_per_drive, base, stream, internal, nullptr,
                        do_overlap);
      if (!do_overlap && dst_gpu_ptr && dst_gpu_ptr != host_mapped_gpu_ptr) {
        cudaMemcpyAsync(dst_gpu_ptr, base, need, cudaMemcpyHostToDevice,
                        stream);
      }
    }
    uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    record_ssd_stats(tmp_per_drive, split_cnt, us);
  }
};

// ============================================================================
// Python C-API Bindings
// ============================================================================
static bool parse_u64_vec(PyObject* obj, std::vector<uint64_t>& out) {
  Py_buffer buf{};
  if (PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) == 0) {
    size_t n = static_cast<size_t>(buf.len) / sizeof(int64_t);
    out.resize(n);
    const auto* ptr = static_cast<const int64_t*>(buf.buf);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(ptr[i]);
    PyBuffer_Release(&buf);
    return true;
  }
  PyErr_Clear();
  PyObject* seq = PySequence_Fast(obj, "expected buffer or sequence of ints");
  if (!seq) return false;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.resize(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    out[i] = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(seq, i));
  }
  Py_DECREF(seq);
  return !PyErr_Occurred();
}

static bool parse_str_vec(PyObject* obj, std::vector<std::string>& out) {
  PyObject* seq = PySequence_Fast(obj, "expected sequence of strings");
  if (!seq) return false;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    const char* s = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(seq, i));
    if (!s) {
      Py_DECREF(seq);
      return false;
    }
    out.emplace_back(s);
  }
  Py_DECREF(seq);
  return true;
}

static bool parse_double_vec(PyObject* obj, std::vector<double>& out) {
  if (!obj || obj == Py_None) return true;
  PyObject* seq = PySequence_Fast(obj, "expected sequence of floats");
  if (!seq) return false;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
    if (PyErr_Occurred()) {
      Py_DECREF(seq);
      return false;
    }
    out.push_back(v);
  }
  Py_DECREF(seq);
  return true;
}

static SlabLayout parse_layout(const char* s) {
  if (!s || strcmp(s, "mirrored") == 0) return SlabLayout::Mirrored;
  if (strcmp(s, "striped") == 0) return SlabLayout::Striped;
  return SlabLayout::Single;
}

struct PyExpertStreamer {
  PyObject_HEAD
  ExpertStreamEngine* engine;
};

static void PyExpertStreamer_dealloc(PyExpertStreamer* self) {
  delete self->engine;
  self->engine = nullptr;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int PyExpertStreamer_init(PyExpertStreamer* self, PyObject* args,
                                 PyObject* kwds) {
  const char* mode = "direct_gpu";
  int cuda_device = 0;
  unsigned long long staging_bytes = 256ULL * 1024 * 1024;
  int io_threads_per_drive = kDefaultWorkersPerDrive;
  const char* mcdm_fallback = "ioring_mt";
  static const char* kwlist[] = {"mode", "cuda_device", "staging_bytes",
                                 "io_threads_per_drive", "mcdm_fallback",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "|siKis", const_cast<char**>(kwlist), &mode,
          &cuda_device, &staging_bytes, &io_threads_per_drive,
          &mcdm_fallback)) {
    return -1;
  }
  try {
    self->engine = new ExpertStreamEngine();
    self->engine->init(mode, cuda_device, static_cast<size_t>(staging_bytes),
                       io_threads_per_drive, mcdm_fallback);
  } catch (const std::exception& e) {
    delete self->engine;
    self->engine = nullptr;
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return -1;
  }
  return 0;
}

static PyObject* PyExpertStreamer_attach_slabs(PyExpertStreamer* self,
                                               PyObject* args, PyObject* kwds) {
  PyObject* paths_obj = nullptr;
  const char* layout_str = "mirrored";
  unsigned long long slot_stride = 0;
  unsigned long long num_experts_total = 0;
  PyObject* weights_obj = Py_None;
  int auto_calibrate = 1;
  static const char* kwlist[] = {"paths", "layout", "slot_stride",
                                 "num_experts_total", "drive_weights",
                                 "auto_calibrate", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "OsKK|Op", const_cast<char**>(kwlist), &paths_obj,
          &layout_str, &slot_stride, &num_experts_total, &weights_obj,
          &auto_calibrate)) {
    return nullptr;
  }
  std::vector<std::string> paths;
  std::vector<double> weights;
  if (!parse_str_vec(paths_obj, paths)) return nullptr;
  if (!parse_double_vec(weights_obj, weights)) return nullptr;
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->attach_slabs(paths, parse_layout(layout_str), slot_stride,
                               num_experts_total, weights, auto_calibrate != 0);
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_configure_ram_cache(PyExpertStreamer* self,
                                                      PyObject* args,
                                                      PyObject* kwds) {
  unsigned long long cache_bytes = 0;
  unsigned long long record_bytes = 0;
  int register_cuda = 1;
  static const char* kwlist[] = {"cache_bytes", "record_bytes", "register_cuda",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "KK|p",
                                   const_cast<char**>(kwlist), &cache_bytes,
                                   &record_bytes, &register_cuda)) {
    return nullptr;
  }
  try {
    self->engine->wait_fetch_async();
    self->engine->ram_cache.configure(static_cast<size_t>(cache_bytes),
                                      static_cast<size_t>(record_bytes),
                                      register_cuda != 0);
    return PyBool_FromLong(self->engine->ram_cache.enabled() ? 1 : 0);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject* PyExpertStreamer_clear_ram_cache(PyExpertStreamer* self,
                                                  PyObject*) {
  self->engine->wait_fetch_async();
  self->engine->ram_cache.clear();
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_set_drive_weights(PyExpertStreamer* self,
                                                    PyObject* args) {
  PyObject* obj = nullptr;
  if (!PyArg_ParseTuple(args, "O", &obj)) return nullptr;
  std::vector<double> w;
  if (!parse_double_vec(obj, w)) return nullptr;
  try {
    self->engine->set_drive_weights(w);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_set_split_max_experts(PyExpertStreamer* self,
                                                        PyObject* args) {
  unsigned int v = 6;
  if (!PyArg_ParseTuple(args, "I", &v)) return nullptr;
  self->engine->split_max_experts = v;
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_get_drive_bandwidths(PyExpertStreamer* self,
                                                       PyObject*) {
  PyObject* lst = PyList_New(static_cast<Py_ssize_t>(self->engine->drives.size()));
  for (size_t i = 0; i < self->engine->drives.size(); ++i) {
    PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i),
                    PyFloat_FromDouble(self->engine->drives[i]->bw_mbps));
  }
  return lst;
}

static PyObject* PyExpertStreamer_fetch_experts_to_vram(PyExpertStreamer* self,
                                                        PyObject* args,
                                                        PyObject* kwds) {
  PyObject* eids_obj = nullptr;
  PyObject* vptrs_obj = nullptr;
  unsigned long long copy_stream = 0;
  int populate_ram_on_miss = 0;
  static const char* kwlist[] = {"global_eids", "dst_vram_ptrs", "copy_stream",
                                 "populate_ram_on_miss", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|Kp",
                                   const_cast<char**>(kwlist), &eids_obj,
                                   &vptrs_obj, &copy_stream,
                                   &populate_ram_on_miss)) {
    return nullptr;
  }
  std::vector<uint64_t> eids, vptrs;
  if (!parse_u64_vec(eids_obj, eids)) return nullptr;
  if (!parse_u64_vec(vptrs_obj, vptrs)) return nullptr;
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->wait_fetch_async();
    self->engine->fetch_experts_to_vram_sync(
        eids, vptrs,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(copy_stream)),
        populate_ram_on_miss != 0);
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_start_fetch_async(PyExpertStreamer* self,
                                                    PyObject* args,
                                                    PyObject* kwds) {
  PyObject* eids_obj = nullptr;
  PyObject* vptrs_obj = nullptr;
  unsigned long long copy_stream = 0;
  int populate_ram_on_miss = 0;
  static const char* kwlist[] = {"global_eids", "dst_vram_ptrs", "copy_stream",
                                 "populate_ram_on_miss", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|Kp",
                                   const_cast<char**>(kwlist), &eids_obj,
                                   &vptrs_obj, &copy_stream,
                                   &populate_ram_on_miss)) {
    return nullptr;
  }
  ExpertStreamEngine::AsyncFetchJob job;
  if (!parse_u64_vec(eids_obj, job.global_eids)) return nullptr;
  if (!parse_u64_vec(vptrs_obj, job.dst_vram_ptrs)) return nullptr;
  job.copy_stream =
      reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(copy_stream));
  job.populate_ram_on_miss = (populate_ram_on_miss != 0);
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->start_fetch_async(std::move(job));
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_wait_fetch_async(PyExpertStreamer* self,
                                                   PyObject*) {
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->wait_fetch_async();
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_spill_vram_to_ram(PyExpertStreamer* self,
                                                    PyObject* args,
                                                    PyObject* kwds) {
  PyObject* eids_obj = nullptr;
  PyObject* vptrs_obj = nullptr;
  unsigned long long d2h_stream = 0;
  PyObject* protect_obj = Py_None;
  static const char* kwlist[] = {"global_eids", "src_vram_ptrs", "d2h_stream",
                                 "protect_eids", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|KO",
                                   const_cast<char**>(kwlist), &eids_obj,
                                   &vptrs_obj, &d2h_stream, &protect_obj)) {
    return nullptr;
  }
  std::vector<uint64_t> eids, vptrs, protect_eids;
  if (!parse_u64_vec(eids_obj, eids)) return nullptr;
  if (!parse_u64_vec(vptrs_obj, vptrs)) return nullptr;
  if (protect_obj && protect_obj != Py_None) {
    if (!parse_u64_vec(protect_obj, protect_eids)) return nullptr;
  }
  size_t spilled = 0;
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    spilled = self->engine->spill_vram_to_ram(
        eids, vptrs,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(d2h_stream)),
        protect_eids.empty() ? nullptr : &protect_eids);
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  return PyLong_FromUnsignedLongLong(spilled);
}

static PyObject* PyExpertStreamer_read_experts_raw(PyExpertStreamer* self,
                                                   PyObject* args,
                                                   PyObject* kwds) {
  PyObject* eids_obj = nullptr;
  unsigned long long dst_host_ptr = 0;
  unsigned long long dst_gpu_ptr = 0;
  unsigned long long cuda_stream = 0;
  static const char* kwlist[] = {"global_eids", "dst_host_ptr", "dst_gpu_ptr",
                                 "cuda_stream", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|KKK",
                                   const_cast<char**>(kwlist), &eids_obj,
                                   &dst_host_ptr, &dst_gpu_ptr,
                                   &cuda_stream)) {
    return nullptr;
  }
  std::vector<uint64_t> eids;
  if (!parse_u64_vec(eids_obj, eids)) return nullptr;
  std::string err;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->read_experts_raw(
        eids,
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst_host_ptr)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_gpu_ptr)),
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(cuda_stream)));
  } catch (const std::exception& e) {
    err = e.what();
  }
  Py_END_ALLOW_THREADS
  if (!err.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_ram_contains(PyExpertStreamer* self,
                                               PyObject* args) {
  unsigned long long eid = 0;
  if (!PyArg_ParseTuple(args, "K", &eid)) return nullptr;
  return PyBool_FromLong(self->engine->ram_cache.contains(eid) ? 1 : 0);
}

static PyObject* PyExpertStreamer_get_stats(PyExpertStreamer* self, PyObject*) {
  auto* e = self->engine;
  PyObject* d = PyDict_New();
  auto set_u64 = [&](const char* k, uint64_t v) {
    PyObject* o = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(d, k, o);
    Py_DECREF(o);
  };
  auto set_str = [&](const char* k, const std::string& v) {
    PyObject* o = PyUnicode_FromString(v.c_str());
    PyDict_SetItemString(d, k, o);
    Py_DECREF(o);
  };
  set_str("backend", e->backend);
  set_u64("num_drives", e->drives.size());
  set_u64("io_threads_per_drive", e->io_threads_per_drive);
  set_u64("split_max_experts", e->split_max_experts);
  set_u64("ssd_batches", e->stat_ssd_batches);
  set_u64("ssd_reads", e->stat_ssd_reads);
  set_u64("ssd_bytes", e->stat_ssd_bytes);
  set_u64("ssd_split_experts", e->stat_ssd_split_experts);
  double avg_us = (e->stat_ssd_batches > 0)
                      ? static_cast<double>(e->stat_total_batch_us) /
                            static_cast<double>(e->stat_ssd_batches)
                      : 0.0;
  PyObject* avg_o = PyFloat_FromDouble(avg_us);
  PyDict_SetItemString(d, "avg_batch_us", avg_o);
  Py_DECREF(avg_o);

  PyObject* bws = PyList_New(static_cast<Py_ssize_t>(e->drives.size()));
  PyObject* dby = PyList_New(static_cast<Py_ssize_t>(e->drives.size()));
  PyObject* drd = PyList_New(static_cast<Py_ssize_t>(e->drives.size()));
  for (size_t i = 0; i < e->drives.size(); ++i) {
    PyList_SET_ITEM(bws, static_cast<Py_ssize_t>(i),
                    PyFloat_FromDouble(e->drives[i]->bw_mbps));
    PyList_SET_ITEM(
        dby, static_cast<Py_ssize_t>(i),
        PyLong_FromUnsignedLongLong(
            i < e->stat_drive_bytes.size() ? e->stat_drive_bytes[i] : 0));
    PyList_SET_ITEM(
        drd, static_cast<Py_ssize_t>(i),
        PyLong_FromUnsignedLongLong(
            i < e->stat_drive_reads.size() ? e->stat_drive_reads[i] : 0));
  }
  PyDict_SetItemString(d, "drive_bw_mbps", bws);
  PyDict_SetItemString(d, "drive_bytes", dby);
  PyDict_SetItemString(d, "drive_reads", drd);
  Py_DECREF(bws);
  Py_DECREF(dby);
  Py_DECREF(drd);

  set_u64("ram_cache_enabled", e->ram_cache.enabled() ? 1 : 0);
  set_u64("ram_cache_locked", e->ram_cache.is_locked ? 1 : 0);
  set_u64("ram_cuda_registered", e->ram_cache.cuda_registered ? 1 : 0);
  set_u64("ram_cache_bytes", e->ram_cache.alloc_bytes);
  set_u64("ram_cache_slots", e->ram_cache.num_slots());
  set_u64("ram_cache_hits", e->ram_cache.hits);
  set_u64("ram_cache_misses", e->ram_cache.misses);
  set_u64("ram_cache_inserts", e->ram_cache.inserts);
  set_u64("ram_cache_evictions", e->ram_cache.evictions);
  return d;
}

static PyObject* PyExpertStreamer_close(PyExpertStreamer* self, PyObject*) {
  if (self->engine) self->engine->cleanup();
  Py_RETURN_NONE;
}

static PyObject* PyExpertStreamer_get_backend(PyExpertStreamer* self, void*) {
  return PyUnicode_FromString(self->engine->backend.c_str());
}

static PyObject* PyExpertStreamer_get_notes(PyExpertStreamer* self, void*) {
  return PyUnicode_FromString(self->engine->init_notes.c_str());
}

static PyObject* PyExpertStreamer_get_staging_bytes(PyExpertStreamer* self,
                                                    void*) {
  return PyLong_FromUnsignedLongLong(self->engine->staging_bytes);
}

static PyObject* PyExpertStreamer_get_is_true_vram(PyExpertStreamer* self,
                                                   void*) {
  return PyBool_FromLong(self->engine->cuda_staging_ptr != nullptr ? 1 : 0);
}

static PyObject* PyExpertStreamer_get_gpu_direct_ptr(PyExpertStreamer* self,
                                                     void*) {
  void* p = self->engine->cuda_staging_ptr
                ? self->engine->cuda_staging_ptr
                : self->engine->host_mapped_gpu_ptr;
  return PyLong_FromUnsignedLongLong(reinterpret_cast<uintptr_t>(p));
}

static PyMethodDef PyExpertStreamer_methods[] = {
    {"attach_slabs", (PyCFunction)PyExpertStreamer_attach_slabs,
     METH_VARARGS | METH_KEYWORDS,
     "Attach 1-N read-only expert slab files with heterogeneous scheduling."},
    {"configure_ram_cache", (PyCFunction)PyExpertStreamer_configure_ram_cache,
     METH_VARARGS | METH_KEYWORDS,
     "Configure exclusive VirtualLock'd Tier 1 host RAM 4-way CLOCK cache."},
    {"clear_ram_cache", (PyCFunction)PyExpertStreamer_clear_ram_cache,
     METH_NOARGS, "Clear Tier 1 host RAM cache entries and counters."},
    {"set_drive_weights", (PyCFunction)PyExpertStreamer_set_drive_weights,
     METH_VARARGS, "Set explicit relative bandwidth weights per drive."},
    {"set_split_max_experts",
     (PyCFunction)PyExpertStreamer_set_split_max_experts, METH_VARARGS,
     "Max cold experts per batch to sub-split proportionally across all drives."},
    {"get_drive_bandwidths", (PyCFunction)PyExpertStreamer_get_drive_bandwidths,
     METH_NOARGS, "Return current per-drive bandwidth estimates (MB/s)."},
    {"fetch_experts_to_vram",
     (PyCFunction)PyExpertStreamer_fetch_experts_to_vram,
     METH_VARARGS | METH_KEYWORDS,
     "Fetch experts from Tier 1 RAM / Tier 2 multi-SSD into Tier 0 VRAM slots."},
    {"start_fetch_async", (PyCFunction)PyExpertStreamer_start_fetch_async,
     METH_VARARGS | METH_KEYWORDS,
     "Launch fetch_experts_to_vram on persistent C++ async prefetch thread."},
    {"wait_fetch_async", (PyCFunction)PyExpertStreamer_wait_fetch_async,
     METH_NOARGS, "Wait for in-flight async expert fetch to finish queuing."},
    {"spill_vram_to_ram", (PyCFunction)PyExpertStreamer_spill_vram_to_ram,
     METH_VARARGS | METH_KEYWORDS,
     "Spill evicted Tier 0 VRAM experts to exclusive Tier 1 host RAM cache."},
    {"read_experts_raw", (PyCFunction)PyExpertStreamer_read_experts_raw,
     METH_VARARGS | METH_KEYWORDS,
     "Read raw experts directly from SSD pool bypassing RAM cache."},
    {"ram_contains", (PyCFunction)PyExpertStreamer_ram_contains, METH_VARARGS,
     "Return True if global_eid is resident in Tier 1 RAM cache."},
    {"get_stats", (PyCFunction)PyExpertStreamer_get_stats, METH_NOARGS,
     "Return detailed multi-SSD and Tier 1 RAM cache telemetry."},
    {"close", (PyCFunction)PyExpertStreamer_close, METH_NOARGS,
     "Release all threads, handles, caches, and DirectStorage/D3D12 resources."},
    {nullptr, nullptr, 0, nullptr}};

static PyGetSetDef PyExpertStreamer_getset[] = {
    {"backend", (getter)PyExpertStreamer_get_backend, nullptr, "Active backend",
     nullptr},
    {"init_notes", (getter)PyExpertStreamer_get_notes, nullptr,
     "Backend init/fallback notes", nullptr},
    {"staging_bytes", (getter)PyExpertStreamer_get_staging_bytes, nullptr,
     "Staging buffer size in bytes", nullptr},
    {"is_true_vram_staging", (getter)PyExpertStreamer_get_is_true_vram, nullptr,
     "True when DirectStorage writes directly into D3D12 DEFAULT-heap VRAM",
     nullptr},
    {"gpu_direct_ptr", (getter)PyExpertStreamer_get_gpu_direct_ptr, nullptr,
     "Zero-copy GPU-addressable staging pointer", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

static PyTypeObject PyExpertStreamerType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_expert_direct_C.ExpertDirectStreamer",
    sizeof(PyExpertStreamer),
    0,
    (destructor)PyExpertStreamer_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT,
    "Windows 3-SSD DirectStorage 1.4 / IoRing Read-Only MoE Expert Streamer",
    0, 0, 0, 0, 0, 0,
    PyExpertStreamer_methods,
    0,
    PyExpertStreamer_getset,
    0, 0, 0, 0, 0,
    (initproc)PyExpertStreamer_init,
    0,
    PyType_GenericNew,
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "_expert_direct_C",
    "Windows 3-SSD DirectStorage 1.4 + IoRing Read-Only Expert Streaming Engine",
    -1, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__expert_direct_C(void) {
  if (PyType_Ready(&PyExpertStreamerType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&module_def);
  if (!m) return nullptr;
  Py_INCREF(&PyExpertStreamerType);
  if (PyModule_AddObject(
          m, "ExpertDirectStreamer",
          reinterpret_cast<PyObject*>(&PyExpertStreamerType)) < 0) {
    Py_DECREF(&PyExpertStreamerType);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}
