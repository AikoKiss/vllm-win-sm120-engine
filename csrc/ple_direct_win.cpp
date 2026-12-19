// SPDX-License-Identifier: Apache-2.0
// Native Windows DirectStorage 1.4 + Multi-Threaded Per-Drive Windows 11 IoRing
// Multi-SSD Direct-to-GPU PLE Offload Extension.
//
// Features:
//   1. get_mapped_file_info(ptr) -> (path, file_offset)  [replaces Linux /proc/self/maps]
//   2. DirectStorageReader with per-drive independent NVMe queues (DriveChannel):
//        - Backends:
//            * "ioring_mt" (recommended for Dual Gen5 & Optane!):
//                Spawns W persistent per-core worker threads PER physical SSD (default 6/drive
//                = 12 parallel NVMe submission queues on Dual Gen5!), each owning its own
//                HIORING, dedicated FILE_FLAG_NO_BUFFERING kernel FILE_OBJECT, 4KB-aligned
//                bounce buffer, and 4 rotating per-row hedge staging slots. Uses hybrid
//                atomic spin (~0.2 us wake) + WaitOnAddress (0% idle CPU) to shatter the
//                Windows single-thread ~100K IOPS NTFS/IRP ceiling!
//            * "dstorage_mem": DirectStorage 1.4 BypassIO memory queue (NumSubmitThreads=8)
//            * "dstorage_gpu": DirectStorage 1.4 FILE -> D3D12 shared buffer -> CUDA ext mem
//            * "ioring":       Single-thread per-drive IoRing
//            * "overlapped":   Win32 overlapped unbuffered fallback
//        - Multi-SSD Layouts:
//            * "single":   1 slab file
//            * "striped":  row_id % N across N drives (2x aggregate random IOPS, 1/N space)
//            * "mirrored": full slab on N drives; high-QD prefill load-balances 50/50 across
//                          all drives (2x IOPS), while low-QD decode (<= hedge_max_batch)
//                          runs lock-free multi-core per-row hedged/raced reads across primary
//                          + mirror drives with 4 rotating staging slots (zero straggler stall!)
//        - Fixed-budget VirtualLock'd C++ 4-way CLOCK Hot-Row Cache (~50-100 ns hits)
//        - Persistent C++ async worker thread for Layer 0-1 GPU compute overlap

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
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
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cwctype>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxcore.lib")
#pragma comment(lib, "ole32.lib")

using Microsoft::WRL::ComPtr;

namespace {

constexpr uint64_t kSectorSize = 4096;
constexpr uint64_t kSectorMask = kSectorSize - 1;
constexpr uint32_t kHedgeRings = 4;
constexpr uint32_t kMaxHedgeRows = 64;
constexpr uint64_t kIoRingHedgeTag = (1ULL << 62);
constexpr int kDefaultWorkersPerDrive = 8;

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (v + a - 1) & ~(a - 1);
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

std::string wide_to_utf8(const std::wstring& w) {
  if (w.empty()) return "";
  int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0,
                              nullptr, nullptr);
  std::string out(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), out.data(), n,
                      nullptr, nullptr);
  return out;
}

std::wstring get_volume_key(const std::wstring& wpath) {
  wchar_t vol[MAX_PATH] = {};
  if (GetVolumePathNameW(wpath.c_str(), vol, MAX_PATH)) {
    std::wstring key(vol);
    for (wchar_t& ch : key) ch = towupper(ch);
    return key;
  }
  if (wpath.size() >= 2 && wpath[1] == L':') {
    std::wstring key = wpath.substr(0, 2);
    key[0] = towupper(key[0]);
    return key;
  }
  return L"DEFAULT";
}

// Convert NT device path (\Device\HarddiskVolume3\foo) -> Win32 path (C:\foo)
std::wstring nt_device_to_dos_path(const std::wstring& nt_path) {
  wchar_t drives[512];
  DWORD len = GetLogicalDriveStringsW(511, drives);
  if (len == 0 || len >= 512) return nt_path;

  wchar_t drive[3] = L" :";
  wchar_t target[1024];
  for (const wchar_t* p = drives; *p; p += wcslen(p) + 1) {
    drive[0] = *p;
    DWORD tlen = QueryDosDeviceW(drive, target, 1024);
    if (tlen > 0) {
      size_t prefix_len = wcslen(target);
      if (nt_path.size() > prefix_len &&
          _wcsnicmp(nt_path.c_str(), target, prefix_len) == 0 &&
          nt_path[prefix_len] == L'\\') {
        return std::wstring(drive) + nt_path.substr(prefix_len);
      }
    }
  }
  return nt_path;
}

// Dynamic loader for WaitOnAddress / WakeByAddressAll (zero extra link libs)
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
    if (LookupPrivilegeValueW(nullptr, L"SeIncreaseWorkingSetPrivilege", &luid)) {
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

// Dynamic loader for dstorage.dll from the directory hosting this .pyd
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
            reinterpret_cast<LPCWSTR>(&nt_device_to_dos_path), &self_mod)) {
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
    if (!dll) {
      dll = LoadLibraryW(L"dstorage.dll");
    }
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
      load_error = "DStorageGetFactory symbol missing in dstorage.dll";
      return false;
    }
    // Configure DirectStorage with high submit thread count + BypassIO enabled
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

// Dynamic loader for Windows 11 IoRing APIs in kernelbase.dll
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
  using PfnRegBufs = HRESULT(WINAPI*)(HIORING, UINT32, IORING_BUFFER_INFO const[],
                                      UINT_PTR);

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
    pop_cqe_fn = reinterpret_cast<PfnPopCqe>(GetProcAddress(kb, "PopIoRingCompletion"));
    reg_files_fn = reinterpret_cast<PfnRegFiles>(
        GetProcAddress(kb, "BuildIoRingRegisterFileHandles"));
    reg_bufs_fn = reinterpret_cast<PfnRegBufs>(
        GetProcAddress(kb, "BuildIoRingRegisterBuffers"));
    available = (create_fn && close_fn && build_read_fn && submit_fn && pop_cqe_fn);
  }
};

// Fixed-budget 4-way set-associative CLOCK Hot-Row Cache in VirtualLock'd RAM.
struct HotRowCache {
  struct alignas(64) SetMeta {
    uint64_t keys[4] = {0, 0, 0, 0};  // row_id + 1 (0 == empty)
    uint8_t ref[4] = {0, 0, 0, 0};
    uint8_t hand = 0;
  };

  uint8_t* data = nullptr;
  size_t alloc_bytes = 0;
  bool is_locked = false;
  size_t slot_bytes = 0;
  size_t record_bytes = 0;
  size_t num_sets = 0;
  size_t set_mask = 0;
  std::vector<SetMeta> sets;

  uint64_t hits = 0;
  uint64_t misses = 0;

  ~HotRowCache() { release(); }

  void release() {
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
    num_sets = 0;
    set_mask = 0;
    sets.clear();
  }

  bool enabled() const { return data != nullptr && num_sets > 0; }

  void configure(size_t budget_bytes, size_t rec_bytes) {
    release();
    if (budget_bytes == 0 || rec_bytes == 0) return;
    size_t sb = static_cast<size_t>(align_up_u64(rec_bytes, 64));
    size_t max_slots = budget_bytes / sb;
    if (max_slots < 4) return;
    size_t max_sets = max_slots / 4;
    size_t pow2_sets = 1;
    while ((pow2_sets << 1) <= max_sets) pow2_sets <<= 1;
    size_t total_slots = pow2_sets * 4;
    size_t bytes = total_slots * sb;

    void* mem = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE,
                             PAGE_READWRITE);
    if (!mem) {
      throw std::runtime_error("HotRowCache VirtualAlloc failed for " +
                               std::to_string(bytes) + " bytes");
    }
    data = static_cast<uint8_t*>(mem);
    alloc_bytes = bytes;
    slot_bytes = sb;
    record_bytes = rec_bytes;
    num_sets = pow2_sets;
    set_mask = pow2_sets - 1;
    sets.assign(pow2_sets, SetMeta{});
    is_locked = lock_memory_region(data, alloc_bytes);
    hits = 0;
    misses = 0;
  }

  inline bool lookup(uint64_t row_id, uint8_t* dst, size_t copy_bytes) {
    const uint64_t tag = row_id + 1;
    const size_t sidx = static_cast<size_t>(splitmix64(row_id)) & set_mask;
    SetMeta& s = sets[sidx];
    for (int w = 0; w < 4; ++w) {
      if (s.keys[w] == tag) {
        s.ref[w] = 1;
        const size_t slot = (sidx << 2) | static_cast<size_t>(w);
        memcpy(dst, data + slot * slot_bytes, copy_bytes);
        ++hits;
        return true;
      }
    }
    ++misses;
    return false;
  }

  inline void insert(uint64_t row_id, const uint8_t* src, size_t copy_bytes) {
    const uint64_t tag = row_id + 1;
    const size_t sidx = static_cast<size_t>(splitmix64(row_id)) & set_mask;
    SetMeta& s = sets[sidx];
    for (int w = 0; w < 4; ++w) {
      if (s.keys[w] == tag || s.keys[w] == 0) {
        s.keys[w] = tag;
        s.ref[w] = 1;
        const size_t slot = (sidx << 2) | static_cast<size_t>(w);
        memcpy(data + slot * slot_bytes, src, copy_bytes);
        return;
      }
    }
    while (true) {
      uint8_t w = s.hand & 3;
      s.hand = static_cast<uint8_t>((w + 1) & 3);
      if (s.ref[w] == 0) {
        s.keys[w] = tag;
        s.ref[w] = 1;
        const size_t slot = (sidx << 2) | static_cast<size_t>(w);
        memcpy(data + slot * slot_bytes, src, copy_bytes);
        return;
      }
      s.ref[w] = 0;
    }
  }

  void clear() {
    if (!sets.empty()) {
      std::fill(sets.begin(), sets.end(), SetMeta{});
    }
    hits = 0;
    misses = 0;
  }
};

struct ReadReq {
  int file_id;
  uint64_t file_offset;
  uint32_t size;
  uint64_t dst_offset;
};

struct MissItem {
  uint32_t out_idx;
  uint64_t row_id;
};

struct FileEntry {
  std::wstring path;
  bool mapped_elsewhere = false;
  int drive_id = 0;
  int local_idx = 0;
  ComPtr<IDStorageFile> ds_file;
  HANDLE win_handle = INVALID_HANDLE_VALUE;
};

// Shared coordination block for a parallel ioring_mt wave (either normal batch or hedged race)
struct MtWaveState {
  enum class Kind : int { None = 0, Batch = 1, Hedge = 2 };
  Kind kind = Kind::None;

  // Normal batch payload
  const std::vector<const ReadReq*>* per_ch_reqs = nullptr;
  const std::vector<FileEntry>* files = nullptr;
  uint8_t* dst_base = nullptr;
  bool using_internal_pinned = false;

  // Per-row hedged race payload
  const MissItem* misses = nullptr;
  uint32_t num_misses = 0;
  int hedge_ch0 = -1;
  int hedge_ch1 = -1;
  int hedge_local_f0 = 0;
  int hedge_local_f1 = 0;
  uint64_t slot_stride = 4096;
  uint64_t dst_stride = 0;
  uint32_t rec_bytes = 0;
  uint32_t aligned_sz = 4096;
  uint32_t hedge_delay_us = 0;
  uint64_t wave_id = 0;
  uint32_t ring_slot = 0;
  std::chrono::steady_clock::time_point t_start;

  alignas(64) std::atomic<uint64_t> row_done_mask{0};
  alignas(64) std::atomic<uint32_t> rows_completed{0};
  alignas(64) std::atomic<uint64_t> active_wave_done{0};
  alignas(64) std::atomic<uint32_t> workers_remaining{0};
  alignas(64) std::atomic<uint64_t> wins_primary{0};
  alignas(64) std::atomic<uint64_t> wins_mirror{0};
  alignas(64) std::atomic<uint64_t> extra_ssd_reads{0};
  alignas(64) std::atomic<bool> has_error{false};
  std::mutex err_mu;
  std::string err_msg;
};

// One dedicated per-core IoRing worker thread bound to one physical drive channel.
struct MtIoRingWorker {
  int drive_id = 0;
  int worker_idx = 0;
  int workers_in_drive = 1;

  HIORING ioring = nullptr;
  std::vector<HANDLE> own_handles;  // dedicated FILE_OBJECT per worker -> zero NTFS lock contention!
  bool files_registered = false;

  // 4 MiB 4KB-aligned bounce buffer (1024 x 4KB reads in flight simultaneously per worker)
  uint8_t* bounce_buf = nullptr;
  size_t bounce_bytes = 4ULL * 1024 * 1024;
  size_t pinned_staging_bytes = 0;
  bool buf_registered = false;
  bool pinned_registered = false;

  // 4 rotating 4KB-aligned hedge buffers for zero-straggler-stall per-row racing
  uint8_t* hedge_buf[kHedgeRings] = {nullptr, nullptr, nullptr, nullptr};
  size_t hedge_stride = 0;
  uint32_t ring_inflight[kHedgeRings] = {0, 0, 0, 0};
  uint32_t total_inflight = 0;

  struct Unpack {
    uint64_t bounce_off;
    uint32_t head_pad;
    uint32_t size;
    uint64_t dst_off;
  };
  std::vector<Unpack> unpacks_buf;
  int spin_us = 400;

  // Lock-free atomic job trigger (hybrid spin + WaitOnAddress)
  alignas(64) std::atomic<uint64_t> job_gen{0};
  alignas(64) std::atomic<bool> sleeping{false};
  std::atomic<bool> stop_flag{false};
  std::atomic<bool> reregister_flag{false};
  int active_workers_in_wave = 1;
  MtWaveState* cur_wave = nullptr;
  std::thread th;

  void init(int d_id, int w_idx, int w_cnt, void* host_pinned_ptr,
            size_t host_pinned_bytes) {
    drive_id = d_id;
    worker_idx = w_idx;
    workers_in_drive = w_cnt;
    pinned_staging_bytes = host_pinned_bytes;
    if (const char* env_spin = std::getenv("VLLM_PLE_SPIN_US")) {
      int v = std::atoi(env_spin);
      if (v >= 0 && v <= 100000) spin_us = v;
    } else {
      // Keep workers hot across consecutive ~8-15 ms decode steps, then 0% CPU when idle.
      spin_us = 15000;
    }
    unpacks_buf.reserve(1024);
    auto& api = IoRingApi::instance();
    IORING_CREATE_FLAGS flags{};
    HRESULT hr = api.create_fn(IORING_VERSION_3, flags, 2048, 2048, &ioring);
    if (FAILED(hr)) {
      hr = api.create_fn(IORING_VERSION_2, flags, 2048, 2048, &ioring);
    }
    if (FAILED(hr)) {
      throw std::runtime_error("ioring_mt: CreateIoRing(worker) failed hr=" +
                               std::to_string((long)hr));
    }
    bounce_buf = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, bounce_bytes, MEM_COMMIT | MEM_RESERVE,
                     PAGE_READWRITE));
    if (!bounce_buf) {
      api.close_fn(ioring);
      ioring = nullptr;
      throw std::runtime_error("ioring_mt: VirtualAlloc worker bounce failed");
    }
    // Pre-register BOTH bounce_buf (index 0) AND the CUDA-mapped host_pinned_ptr (index 1)
    // so 4KB-aligned reads DMA straight from NVMe into GPU-addressable memory with ZERO bounce!
    if (api.reg_bufs_fn) {
      IORING_BUFFER_INFO bis[2]{};
      bis[0].Address = bounce_buf;
      bis[0].Length = static_cast<UINT32>(bounce_bytes);
      UINT32 nbuf = 1;
      if (host_pinned_ptr && host_pinned_bytes > 0) {
        bis[1].Address = host_pinned_ptr;
        bis[1].Length = static_cast<UINT32>(
            std::min<size_t>(host_pinned_bytes, 0x7FFFFFFFU));
        nbuf = 2;
      }
      if (SUCCEEDED(api.reg_bufs_fn(ioring, nbuf, bis, 0x1001))) {
        UINT32 sub = 0;
        if (SUCCEEDED(api.submit_fn(ioring, 1, INFINITE, &sub))) {
          IORING_CQE cqe{};
          if (api.pop_cqe_fn(ioring, &cqe) == S_OK && SUCCEEDED(cqe.ResultCode)) {
            buf_registered = true;
            pinned_registered = (nbuf == 2);
          }
        }
      }
    }
    th = std::thread([this]() { run_loop(); });
  }

  void ensure_hedge_bufs(size_t need_stride) {
    size_t want = std::max<size_t>(kSectorSize, align_up_u64(need_stride, kSectorSize));
    if (hedge_stride >= want && hedge_buf[0]) return;
    drain_all_hedge();
    size_t bytes = static_cast<size_t>(kMaxHedgeRows) * want;
    for (uint32_t r = 0; r < kHedgeRings; ++r) {
      if (hedge_buf[r]) VirtualFree(hedge_buf[r], 0, MEM_RELEASE);
      hedge_buf[r] = static_cast<uint8_t*>(
          VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
      if (!hedge_buf[r]) {
        throw std::runtime_error("ioring_mt: VirtualAlloc worker hedge_buf failed");
      }
    }
    hedge_stride = want;
  }

  void add_file_handle(const std::wstring& wpath, bool mapped_elsewhere) {
    DWORD flags =
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (!mapped_elsewhere) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = CreateFileW(
        wpath.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("ioring_mt: CreateFileW failed err=" +
                               std::to_string(GetLastError()));
    }
    own_handles.push_back(h);
    reregister_flag.store(true, std::memory_order_release);
  }

  void maybe_reregister_files() {
    if (!reregister_flag.exchange(false, std::memory_order_acq_rel)) return;
    auto& api = IoRingApi::instance();
    if (!api.reg_files_fn || own_handles.empty()) return;
    drain_all_hedge();
    files_registered = false;
    if (SUCCEEDED(api.reg_files_fn(
            ioring, static_cast<UINT32>(own_handles.size()),
            own_handles.data(), 0x2001))) {
      UINT32 sub = 0;
      if (SUCCEEDED(api.submit_fn(ioring, 1, INFINITE, &sub))) {
        IORING_CQE cqe{};
        if (api.pop_cqe_fn(ioring, &cqe) == S_OK && SUCCEEDED(cqe.ResultCode)) {
          files_registered = true;
        }
      }
    }
  }

  void drain_all_hedge() {
    if (!ioring || total_inflight == 0) return;
    auto& api = IoRingApi::instance();
    while (total_inflight > 0) {
      IORING_CQE cqe{};
      if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
        if (cqe.UserData & kIoRingHedgeTag) {
          uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
          if (r < kHedgeRings && ring_inflight[r] > 0) --ring_inflight[r];
          --total_inflight;
        }
      } else {
        UINT32 sub = 0;
        api.submit_fn(ioring, 1, INFINITE, &sub);
      }
    }
  }

  void drain_ring_slot(uint32_t target_r) {
    if (!ioring || ring_inflight[target_r] == 0) return;
    auto& api = IoRingApi::instance();
    while (ring_inflight[target_r] > 0) {
      IORING_CQE cqe{};
      if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
        if (cqe.UserData & kIoRingHedgeTag) {
          uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
          if (r < kHedgeRings && ring_inflight[r] > 0) --ring_inflight[r];
          if (total_inflight > 0) --total_inflight;
        }
      } else {
        UINT32 sub = 0;
        api.submit_fn(ioring, 1, INFINITE, &sub);
      }
    }
  }

  void exec_batch(MtWaveState& w) {
    const auto& vec = w.per_ch_reqs[drive_id];
    const size_t total = vec.size();
    if (total == 0) return;
    const int n_act = std::max(1, active_workers_in_wave);
    if (worker_idx >= n_act) return;
    // Partition evenly across active_workers_in_wave
    const size_t start = (total * static_cast<size_t>(worker_idx)) /
                         static_cast<size_t>(n_act);
    const size_t end = (total * static_cast<size_t>(worker_idx + 1)) /
                       static_cast<size_t>(n_act);
    if (start >= end) return;

    maybe_reregister_files();
    drain_all_hedge();

    auto& api = IoRingApi::instance();
    auto& unpacks = unpacks_buf;

    size_t idx = start;
    while (idx < end) {
      uint64_t bcur = 0;
      uint32_t cnt = 0;
      unpacks.clear();

      while (idx < end && cnt < 1024) {
        const ReadReq* r = vec[idx];
        const FileEntry& fe = (*w.files)[r->file_id];
        IORING_HANDLE_REF href =
            files_registered
                ? IoRingHandleRefFromIndex(static_cast<UINT32>(fe.local_idx))
                : IoRingHandleRefFromHandle(own_handles[fe.local_idx]);

        bool aligned_direct =
            ((r->file_offset & kSectorMask) == 0) &&
            ((r->size & kSectorMask) == 0) &&
            (((uintptr_t)(w.dst_base + r->dst_offset) & kSectorMask) == 0);

        if (aligned_direct) {
          IORING_BUFFER_REF bref =
              (pinned_registered && w.using_internal_pinned &&
               r->dst_offset + r->size <= pinned_staging_bytes &&
               r->dst_offset + r->size <= 0x7FFFFFFFU)
                  ? IoRingBufferRefFromIndexAndOffset(
                        1, static_cast<UINT32>(r->dst_offset))
                  : IoRingBufferRefFromPointer(w.dst_base + r->dst_offset);
          HRESULT hr = api.build_read_fn(
              ioring, href, bref, r->size, r->file_offset, idx, IOSQE_FLAGS_NONE);
          if (FAILED(hr))
            throw std::runtime_error("ioring_mt: BuildIoRingReadFile(direct) failed");
        } else {
          uint64_t aoff = r->file_offset & ~kSectorMask;
          uint32_t hpad = static_cast<uint32_t>(r->file_offset - aoff);
          uint32_t asz = static_cast<uint32_t>((hpad + r->size + kSectorMask) & ~kSectorMask);
          if (bcur + asz > bounce_bytes) {
            if (cnt == 0)
              throw std::runtime_error("ioring_mt: single read exceeds worker bounce_buf");
            break;
          }
          IORING_BUFFER_REF bref =
              buf_registered
                  ? IoRingBufferRefFromIndexAndOffset(0, static_cast<UINT32>(bcur))
                  : IoRingBufferRefFromPointer(bounce_buf + bcur);
          HRESULT hr = api.build_read_fn(ioring, href, bref, asz, aoff, idx,
                                         IOSQE_FLAGS_NONE);
          if (FAILED(hr))
            throw std::runtime_error("ioring_mt: BuildIoRingReadFile(bounce) failed");
          unpacks.push_back({bcur, hpad, r->size, r->dst_offset});
          bcur += asz;
        }
        ++cnt;
        ++idx;
      }

      // Submit ALL queued SQEs and wait for ALL `cnt` CQEs in ONE kernel transition
      // instead of 1 kick + up to `cnt` wait(1) syscalls!
      UINT32 sub = 0;
      HRESULT hr = api.submit_fn(ioring, cnt, INFINITE, &sub);
      if (FAILED(hr))
        throw std::runtime_error("ioring_mt: SubmitIoRing(batch) failed hr=" +
                                 std::to_string((long)hr));
      uint32_t got = 0;
      while (got < cnt) {
        IORING_CQE cqe{};
        if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
          if (FAILED(cqe.ResultCode))
            throw std::runtime_error("ioring_mt: CQE error hr=" +
                                     std::to_string((long)cqe.ResultCode));
          ++got;
        } else {
          hr = api.submit_fn(ioring, cnt - got, INFINITE, &sub);
          if (FAILED(hr))
            throw std::runtime_error("ioring_mt: SubmitIoRing(wait) failed hr=" +
                                     std::to_string((long)hr));
        }
      }
      for (const auto& u : unpacks) {
        memcpy(w.dst_base + u.dst_off, bounce_buf + u.bounce_off + u.head_pad,
               u.size);
      }
    }
  }

  void exec_hedge(MtWaveState& w) {
    if (drive_id != w.hedge_ch0 && drive_id != w.hedge_ch1) return;
    const int n_act = std::max(1, active_workers_in_wave);
    if (worker_idx >= n_act) return;
    const bool is_ch0 = (drive_id == w.hedge_ch0);
    const int local_f = is_ch0 ? w.hedge_local_f0 : w.hedge_local_f1;
    const uint32_t m = w.num_misses;
    const uint32_t ring = w.ring_slot;
    const uint64_t wave24 = w.wave_id & 0xFFFFFFULL;

    maybe_reregister_files();
    ensure_hedge_bufs(w.aligned_sz);
    drain_ring_slot(ring);

    auto& api = IoRingApi::instance();
    uint8_t* hbuf = hedge_buf[ring];
    IORING_HANDLE_REF href =
        files_registered
            ? IoRingHandleRefFromIndex(static_cast<UINT32>(local_f))
            : IoRingHandleRefFromHandle(own_handles[local_f]);

    auto make_ud = [&](uint32_t row_i) -> UINT_PTR {
      return static_cast<UINT_PTR>(
          kIoRingHedgeTag | (wave24 << 24) |
          (static_cast<uint64_t>(ring) << 16) | row_i);
    };

    uint32_t my_submitted = 0;
    uint32_t my_completed = 0;
    bool mirror_submitted = (w.hedge_delay_us == 0);

    if (w.hedge_delay_us == 0) {
      // Immediate full per-row race: BOTH drives submit all M rows in parallel across active workers!
      for (uint32_t i = static_cast<uint32_t>(worker_idx); i < m;
           i += static_cast<uint32_t>(n_act)) {
        uint64_t off = w.misses[i].row_id * w.slot_stride;
        HRESULT hr = api.build_read_fn(
            ioring, href, IoRingBufferRefFromPointer(hbuf + i * hedge_stride),
            w.aligned_sz, off, make_ud(i), IOSQE_FLAGS_NONE);
        if (FAILED(hr))
          throw std::runtime_error("ioring_mt: hedge BuildIoRingReadFile failed");
        ++my_submitted;
      }
      if (my_submitted > 0) {
        ring_inflight[ring] += my_submitted;
        total_inflight += my_submitted;
        UINT32 sub = 0;
        api.submit_fn(ioring, 0, 0, &sub);
        w.extra_ssd_reads.fetch_add(my_submitted, std::memory_order_relaxed);
      }
    } else {
      // Timed tail-hedge: each drive submits ONLY its 50% primary rows first!
      const uint64_t my_parity = is_ch0 ? 0ULL : 1ULL;
      for (uint32_t i = static_cast<uint32_t>(worker_idx); i < m;
           i += static_cast<uint32_t>(n_act)) {
        if ((w.misses[i].row_id & 1ULL) == my_parity) {
          uint64_t off = w.misses[i].row_id * w.slot_stride;
          HRESULT hr = api.build_read_fn(
              ioring, href, IoRingBufferRefFromPointer(hbuf + i * hedge_stride),
              w.aligned_sz, off, make_ud(i), IOSQE_FLAGS_NONE);
          if (FAILED(hr))
            throw std::runtime_error("ioring_mt: timed hedge primary build failed");
          ++my_submitted;
        }
      }
      if (my_submitted > 0) {
        ring_inflight[ring] += my_submitted;
        total_inflight += my_submitted;
        UINT32 sub = 0;
        api.submit_fn(ioring, 0, 0, &sub);
        w.extra_ssd_reads.fetch_add(my_submitted, std::memory_order_relaxed);
      }
    }

    // Tight poll loop: exits the instant EITHER all our reads finished OR the wave is won!
    while (w.active_wave_done.load(std::memory_order_acquire) < w.wave_id) {
      IORING_CQE cqe{};
      bool popped = false;
      while (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
        popped = true;
        if (cqe.UserData & kIoRingHedgeTag) {
          uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
          uint32_t idx = static_cast<uint32_t>(cqe.UserData & 0xFFFFU);
          uint64_t cwave = (cqe.UserData >> 24) & 0xFFFFFFULL;
          if (r < kHedgeRings && ring_inflight[r] > 0) --ring_inflight[r];
          if (total_inflight > 0) --total_inflight;
          if (cwave == wave24 && idx < m) {
            ++my_completed;
            if (SUCCEEDED(cqe.ResultCode)) {
              uint64_t bit = 1ULL << idx;
              if ((w.row_done_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0) {
                uint64_t eff_ds = (w.dst_stride > 0) ? w.dst_stride : w.rec_bytes;
                memcpy(w.dst_base + static_cast<uint64_t>(w.misses[idx].out_idx) * eff_ds,
                       hbuf + idx * hedge_stride, w.rec_bytes);
                w.rows_completed.fetch_add(1, std::memory_order_release);
                bool primary_won = (w.hedge_delay_us == 0)
                                       ? is_ch0
                                       : ((w.misses[idx].row_id & 1ULL) == (is_ch0 ? 0ULL : 1ULL));
                if (primary_won) w.wins_primary.fetch_add(1, std::memory_order_relaxed);
                else w.wins_mirror.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        }
      }

      if (w.active_wave_done.load(std::memory_order_acquire) >= w.wave_id) break;
      if (mirror_submitted && my_completed >= my_submitted) break;

      if (!mirror_submitted) {
        auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - w.t_start)
                              .count();
        if (elapsed_us >= static_cast<long long>(w.hedge_delay_us)) {
          mirror_submitted = true;
          const uint64_t other_parity = is_ch0 ? 1ULL : 0ULL;
          uint64_t done_snap = w.row_done_mask.load(std::memory_order_acquire);
          uint32_t add = 0;
          for (uint32_t i = static_cast<uint32_t>(worker_idx); i < m;
               i += static_cast<uint32_t>(n_act)) {
            if ((w.misses[i].row_id & 1ULL) == other_parity &&
                ((done_snap & (1ULL << i)) == 0)) {
              uint64_t off = w.misses[i].row_id * w.slot_stride;
              HRESULT hr = api.build_read_fn(
                  ioring, href,
                  IoRingBufferRefFromPointer(hbuf + i * hedge_stride),
                  w.aligned_sz, off, make_ud(i), IOSQE_FLAGS_NONE);
              if (SUCCEEDED(hr)) {
                ++add;
                ++my_submitted;
              }
            }
          }
          if (add > 0) {
            ring_inflight[ring] += add;
            total_inflight += add;
            UINT32 sub = 0;
            api.submit_fn(ioring, 0, 0, &sub);
            w.extra_ssd_reads.fetch_add(add, std::memory_order_relaxed);
          } else if (my_completed >= my_submitted) {
            break;
          }
        }
      }
      if (!popped) YieldProcessor();
    }
  }

  void run_loop() {
    uint64_t seen = 0;
    auto& synch = SynchApi::instance();
    while (true) {
      // Hybrid spin (`spin_us`, default 15 ms across decode steps) for ~0.2 us
      // wake latency during active inference, then WaitOnAddress for 0.0% CPU when idle!
      uint64_t cur = job_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        auto t_idle = std::chrono::steady_clock::now();
        uint32_t spin_iters = 0;
        while ((cur = job_gen.load(std::memory_order_acquire)) == seen) {
          if (stop_flag.load(std::memory_order_acquire)) return;
          if ((++spin_iters & 63U) == 0) {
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

      MtWaveState* w = cur_wave;
      if (w) {
        try {
          if (w->kind == MtWaveState::Kind::Batch) {
            exec_batch(*w);
          } else if (w->kind == MtWaveState::Kind::Hedge) {
            exec_hedge(*w);
          }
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
    drain_all_hedge();
    for (uint32_t r = 0; r < kHedgeRings; ++r) {
      if (hedge_buf[r]) {
        VirtualFree(hedge_buf[r], 0, MEM_RELEASE);
        hedge_buf[r] = nullptr;
      }
    }
    if (ioring) {
      IoRingApi::instance().close_fn(ioring);
      ioring = nullptr;
    }
    if (bounce_buf) {
      VirtualFree(bounce_buf, 0, MEM_RELEASE);
      bounce_buf = nullptr;
    }
    for (HANDLE h : own_handles) {
      if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    own_handles.clear();
  }
};

// One independent NVMe queue / worker pool per physical drive volume (e.g. C:\, D:\, O:\).
struct DriveChannel {
  std::wstring volume_key;

  // DirectStorage per-drive queue & status
  ComPtr<IDStorageQueue> ds_queue;
  ComPtr<IDStorageStatusArray> ds_status;

  // dstorage_gpu per-drive fence & CUDA semaphore
  ComPtr<ID3D12Fence> d3d_fence;
  uint64_t fence_val = 0;
  HANDLE shared_fence_handle = nullptr;
  cudaExternalSemaphore_t cuda_ext_sem = nullptr;

  // Single-thread IoRing state (used by backend="ioring")
  HIORING ioring = nullptr;
  bool ioring_buf_registered = false;
  bool ioring_files_registered = false;
  std::vector<HANDLE> ioring_handles;
  void* bounce_aligned_ptr = nullptr;
  size_t bounce_bytes = 0;

  // Multi-thread IoRing worker pool (used by backend="ioring_mt")
  std::vector<std::unique_ptr<MtIoRingWorker>> mt_workers;

  // Per-row hedged read rotating staging slots (for dstorage_mem & single-thread ioring)
  ComPtr<IDStorageStatusArray> hedge_status[kHedgeRings];
  uint8_t* hedge_buf[kHedgeRings] = {nullptr, nullptr, nullptr, nullptr};
  size_t hedge_slot_stride = 0;
  size_t hedge_buf_bytes = 0;
  bool hedge_ds_inflight[kHedgeRings] = {false, false, false, false};
  uint32_t hedge_ds_sentinel[kHedgeRings] = {0, 0, 0, 0};

  uint32_t ioring_hedge_inflight[kHedgeRings] = {0, 0, 0, 0};
  uint32_t ioring_hedge_total_inflight = 0;

  void drain_all_hedge_ds() {
    for (uint32_t r = 0; r < kHedgeRings; ++r) {
      if (hedge_ds_inflight[r] && hedge_status[r]) {
        while (!hedge_status[r]->IsComplete(hedge_ds_sentinel[r])) {
          YieldProcessor();
        }
        hedge_ds_inflight[r] = false;
      }
    }
  }

  void drain_hedge_slot_ds(uint32_t r) {
    if (hedge_ds_inflight[r] && hedge_status[r]) {
      while (!hedge_status[r]->IsComplete(hedge_ds_sentinel[r])) {
        YieldProcessor();
      }
      hedge_ds_inflight[r] = false;
    }
  }

  void drain_all_hedge_ioring() {
    if (!ioring || ioring_hedge_total_inflight == 0) return;
    auto& api = IoRingApi::instance();
    while (ioring_hedge_total_inflight > 0) {
      IORING_CQE cqe{};
      if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
        if (cqe.UserData & kIoRingHedgeTag) {
          uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
          if (r < kHedgeRings && ioring_hedge_inflight[r] > 0) {
            --ioring_hedge_inflight[r];
          }
          --ioring_hedge_total_inflight;
        }
      } else {
        UINT32 sub = 0;
        api.submit_fn(ioring, 1, INFINITE, &sub);
      }
    }
  }

  void drain_hedge_slot_ioring(uint32_t target_r) {
    if (!ioring || ioring_hedge_inflight[target_r] == 0) return;
    auto& api = IoRingApi::instance();
    while (ioring_hedge_inflight[target_r] > 0) {
      IORING_CQE cqe{};
      if (api.pop_cqe_fn(ioring, &cqe) == S_OK) {
        if (cqe.UserData & kIoRingHedgeTag) {
          uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
          if (r < kHedgeRings && ioring_hedge_inflight[r] > 0) {
            --ioring_hedge_inflight[r];
          }
          if (ioring_hedge_total_inflight > 0) --ioring_hedge_total_inflight;
        }
      } else {
        UINT32 sub = 0;
        api.submit_fn(ioring, 1, INFINITE, &sub);
      }
    }
  }

  void cleanup() {
    for (auto& w : mt_workers) {
      if (w) w->shutdown();
    }
    mt_workers.clear();

    drain_all_hedge_ds();
    drain_all_hedge_ioring();
    for (uint32_t r = 0; r < kHedgeRings; ++r) {
      hedge_status[r].Reset();
      if (hedge_buf[r]) {
        VirtualFree(hedge_buf[r], 0, MEM_RELEASE);
        hedge_buf[r] = nullptr;
      }
    }
    hedge_buf_bytes = 0;
    hedge_slot_stride = 0;
    if (ioring) {
      IoRingApi::instance().close_fn(ioring);
      ioring = nullptr;
    }
    ioring_handles.clear();
    if (bounce_aligned_ptr) {
      VirtualFree(bounce_aligned_ptr, 0, MEM_RELEASE);
      bounce_aligned_ptr = nullptr;
    }
    bounce_bytes = 0;
    ds_status.Reset();
    ds_queue.Reset();
    if (cuda_ext_sem) {
      cudaDestroyExternalSemaphore(cuda_ext_sem);
      cuda_ext_sem = nullptr;
    }
    if (shared_fence_handle) {
      CloseHandle(shared_fence_handle);
      shared_fence_handle = nullptr;
    }
    d3d_fence.Reset();
  }
};

enum class SlabLayout : int {
  Single = 0,
  Striped = 1,
  Mirrored = 2,
};

struct PleDirectEngine {
  std::string backend;  // "ioring_mt", "dstorage_mem", "dstorage_gpu", "ioring", "overlapped"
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
  void* host_mapped_gpu_ptr = nullptr;  // cudaHostGetDevicePointer(host_pinned_ptr) for zero-copy GPU direct reads!

  std::vector<std::unique_ptr<DriveChannel>> channels;
  std::unordered_map<std::wstring, int> vol_to_channel;
  std::vector<FileEntry> files;

  uint64_t hedge_wave_counter = 0;
  MtWaveState mt_wave;

  HotRowCache hot_cache;

  uint64_t stat_ssd_reads = 0;
  uint64_t stat_hedged_batches = 0;
  uint64_t stat_hedged_wins_primary = 0;
  uint64_t stat_hedged_wins_mirror = 0;
  uint64_t stat_prefill_balanced_batches = 0;

  // Persistent C++ worker thread for async Layer 0-1 overlap
  struct AsyncJob {
    std::vector<uint64_t> row_ids;
    std::vector<int> slab_fids;
    SlabLayout layout = SlabLayout::Single;
    uint64_t slot_stride = 0;
    uint32_t rec_bytes = 0;
    void* dst_gpu_ptr = nullptr;
    void* dst_host_ptr = nullptr;
    cudaStream_t stream = nullptr;
    uint32_t hedge_delay_us = 0;
    uint32_t hedge_max_batch = kMaxHedgeRows;
    uint64_t dst_stride = 0;
  };
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  std::thread async_thread;
  bool async_started = false;
  bool async_stop = false;
  bool async_busy = false;
  bool async_has_job = false;
  AsyncJob async_job;
  std::string async_error;

  ~PleDirectEngine() { cleanup(); }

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
        AsyncJob job;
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
          read_slab_rows_sync(job.row_ids.data(), job.row_ids.size(),
                              job.slab_fids, job.layout, job.slot_stride,
                              job.rec_bytes, job.dst_gpu_ptr, job.dst_host_ptr,
                              job.stream, job.hedge_delay_us,
                              job.hedge_max_batch, job.dst_stride);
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

  void wait_slab_read_async() {
    if (!async_started) return;
    std::string err;
    {
      std::unique_lock<std::mutex> lk(async_mu);
      async_done_cv.wait(lk, [&]() { return !async_busy && !async_has_job; });
      err = std::move(async_error);
      async_error.clear();
    }
    if (!err.empty()) {
      throw std::runtime_error(err);
    }
  }

  void start_slab_read_async(AsyncJob&& job) {
    wait_slab_read_async();
    ensure_async_worker();
    {
      std::lock_guard<std::mutex> lk(async_mu);
      async_job = std::move(job);
      async_has_job = true;
    }
    async_cv.notify_one();
  }

  void cleanup() {
    stop_async_worker();
    hot_cache.release();
    for (auto& ch : channels) {
      if (ch) ch->cleanup();
    }
    channels.clear();
    vol_to_channel.clear();

    for (auto& f : files) {
      f.ds_file.Reset();
      if (f.win_handle && f.win_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(f.win_handle);
        f.win_handle = INVALID_HANDLE_VALUE;
      }
    }
    files.clear();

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

  int create_channel(const std::wstring& vol_key) {
    auto ch = std::make_unique<DriveChannel>();
    ch->volume_key = vol_key;
    int ch_id = static_cast<int>(channels.size());

    if (backend == "ioring_mt") {
      int nworkers = std::max(1, std::min(io_threads_per_drive, 16));
      ch->mt_workers.reserve(nworkers);
      for (int w = 0; w < nworkers; ++w) {
        auto worker = std::make_unique<MtIoRingWorker>();
        worker->init(ch_id, w, nworkers, host_pinned_ptr, staging_bytes);
        ch->mt_workers.push_back(std::move(worker));
      }
    } else if (backend == "dstorage_gpu") {
      DSTORAGE_QUEUE_DESC qd{};
      qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
      qd.Priority = DSTORAGE_PRIORITY_REALTIME;
      qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
      qd.Device = d3d_device.Get();
      HRESULT hr = ds_factory->CreateQueue(&qd, IID_PPV_ARGS(&ch->ds_queue));
      if (FAILED(hr))
        throw std::runtime_error("dstorage_gpu: CreateQueue(channel) failed");
      hr = d3d_device->CreateFence(0, D3D12_FENCE_FLAG_SHARED,
                                   IID_PPV_ARGS(&ch->d3d_fence));
      if (FAILED(hr))
        throw std::runtime_error("dstorage_gpu: CreateFence(channel) failed");
      hr = d3d_device->CreateSharedHandle(ch->d3d_fence.Get(), nullptr,
                                          GENERIC_ALL, nullptr,
                                          &ch->shared_fence_handle);
      if (FAILED(hr))
        throw std::runtime_error("dstorage_gpu: CreateSharedHandle(fence) failed");
      cudaExternalSemaphoreHandleDesc sem_desc{};
      sem_desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
      sem_desc.handle.win32.handle = ch->shared_fence_handle;
      cudaError_t cerr =
          cudaImportExternalSemaphore(&ch->cuda_ext_sem, &sem_desc);
      if (cerr != cudaSuccess)
        throw std::runtime_error("dstorage_gpu: cudaImportExternalSemaphore failed");
    } else if (backend == "dstorage_mem") {
      DSTORAGE_QUEUE_DESC qd{};
      qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
      qd.Priority = DSTORAGE_PRIORITY_REALTIME;
      qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
      qd.Device = nullptr;
      HRESULT hr = ds_factory->CreateQueue(&qd, IID_PPV_ARGS(&ch->ds_queue));
      if (FAILED(hr))
        throw std::runtime_error("dstorage_mem: CreateQueue(channel) failed");
      hr = ds_factory->CreateStatusArray(1, "ple_ch_status",
                                         IID_PPV_ARGS(&ch->ds_status));
      if (FAILED(hr))
        throw std::runtime_error("dstorage_mem: CreateStatusArray failed");
    } else if (backend == "ioring") {
      auto& api = IoRingApi::instance();
      IORING_CREATE_FLAGS flags{};
      HRESULT hr = api.create_fn(IORING_VERSION_3, flags, 2048, 2048, &ch->ioring);
      if (FAILED(hr))
        hr = api.create_fn(IORING_VERSION_2, flags, 2048, 2048, &ch->ioring);
      if (FAILED(hr))
        throw std::runtime_error("ioring: CreateIoRing(channel) failed");
      ch->bounce_bytes = std::max<size_t>(staging_bytes, 16ULL * 1024 * 1024);
      ch->bounce_bytes = static_cast<size_t>(align_up_u64(ch->bounce_bytes, kSectorSize));
      ch->bounce_aligned_ptr = VirtualAlloc(
          nullptr, ch->bounce_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (!ch->bounce_aligned_ptr) {
        ch->cleanup();
        throw std::runtime_error("ioring: VirtualAlloc channel bounce failed");
      }
      if (api.reg_bufs_fn) {
        IORING_BUFFER_INFO bufs[2];
        bufs[0].Address = host_pinned_ptr;
        bufs[0].Length = static_cast<UINT32>(std::min<size_t>(staging_bytes, 0x7FFFFFFFU));
        bufs[1].Address = ch->bounce_aligned_ptr;
        bufs[1].Length = static_cast<UINT32>(std::min<size_t>(ch->bounce_bytes, 0x7FFFFFFFU));
        if (SUCCEEDED(api.reg_bufs_fn(ch->ioring, 2, bufs, 0x1001))) {
          UINT32 sub = 0;
          if (SUCCEEDED(api.submit_fn(ch->ioring, 1, INFINITE, &sub))) {
            IORING_CQE cqe{};
            if (api.pop_cqe_fn(ch->ioring, &cqe) == S_OK && SUCCEEDED(cqe.ResultCode)) {
              ch->ioring_buf_registered = true;
            }
          }
        }
      }
    } else {
      ch->bounce_bytes = std::max<size_t>(staging_bytes, 16ULL * 1024 * 1024);
      ch->bounce_bytes = static_cast<size_t>(align_up_u64(ch->bounce_bytes, kSectorSize));
      ch->bounce_aligned_ptr = VirtualAlloc(
          nullptr, ch->bounce_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    }

    channels.push_back(std::move(ch));
    return ch_id;
  }

  void ensure_hedge_buffers(DriveChannel& ch, size_t aligned_rec_bytes) {
    size_t want_stride =
        std::max<size_t>(kSectorSize, align_up_u64(aligned_rec_bytes, kSectorSize));
    if (ch.hedge_slot_stride >= want_stride && ch.hedge_buf[0] != nullptr) {
      return;
    }
    ch.drain_all_hedge_ds();
    ch.drain_all_hedge_ioring();
    size_t want_bytes = static_cast<size_t>(kMaxHedgeRows) * want_stride;
    for (uint32_t r = 0; r < kHedgeRings; ++r) {
      if (ch.hedge_buf[r]) {
        VirtualFree(ch.hedge_buf[r], 0, MEM_RELEASE);
        ch.hedge_buf[r] = nullptr;
      }
      ch.hedge_buf[r] = static_cast<uint8_t*>(
          VirtualAlloc(nullptr, want_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
      if (!ch.hedge_buf[r]) {
        throw std::runtime_error("Failed to allocate per-row hedge staging buffer");
      }
      if (backend == "dstorage_mem" && !ch.hedge_status[r]) {
        HRESULT hr = ds_factory->CreateStatusArray(
            2 * kMaxHedgeRows + 4, "ple_hedge_status",
            IID_PPV_ARGS(&ch.hedge_status[r]));
        if (FAILED(hr))
          throw std::runtime_error("CreateStatusArray(hedge) failed");
      }
    }
    ch.hedge_slot_stride = want_stride;
    ch.hedge_buf_bytes = want_bytes;
  }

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
      if (SUCCEEDED(factory->EnumAdapterByLuid(target_luid, IID_PPV_ARGS(&dxgi_adapter))))
        adapter_unk = dxgi_adapter;
    }
    if (!adapter_unk) {
      ComPtr<IDXCoreAdapterFactory> dxcore_fac;
      if (SUCCEEDED(DXCoreCreateAdapterFactory(IID_PPV_ARGS(&dxcore_fac)))) {
        ComPtr<IDXCoreAdapter> dxcore_adapter;
        if (SUCCEEDED(dxcore_fac->GetAdapterByLuid(target_luid, IID_PPV_ARGS(&dxcore_adapter)))) {
          adapter_unk = dxcore_adapter;
          feat_level = D3D_FEATURE_LEVEL_1_0_CORE;
        }
      }
    }
    if (!adapter_unk) {
      init_notes += "dstorage_gpu: CUDA GPU LUID not found; ";
      return false;
    }
    HRESULT hr = D3D12CreateDevice(adapter_unk.Get(), feat_level, IID_PPV_ARGS(&d3d_device));
    if (FAILED(hr)) {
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
            nullptr, IID_PPV_ARGS(&d3d_staging))))
      return false;
    if (FAILED(d3d_device->CreateSharedHandle(
            d3d_staging.Get(), nullptr, GENERIC_ALL, nullptr, &shared_buf_handle)))
      return false;

    cudaSetDevice(cuda_device);
    cudaExternalMemoryHandleDesc em_desc{};
    em_desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    em_desc.handle.win32.handle = shared_buf_handle;
    em_desc.size = aligned_bytes;
    em_desc.flags = cudaExternalMemoryDedicated;
    if (cudaImportExternalMemory(&cuda_ext_mem, &em_desc) != cudaSuccess) return false;
    cudaExternalMemoryBufferDesc buf_desc{};
    buf_desc.offset = 0;
    buf_desc.size = aligned_bytes;
    if (cudaExternalMemoryGetMappedBuffer(&cuda_staging_ptr, cuda_ext_mem, &buf_desc) != cudaSuccess)
      return false;

    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(loader.get_factory(IID_PPV_ARGS(&ds_factory)))) return false;
    ds_factory->SetStagingBufferSize(128 * 1024 * 1024);
    // Eagerly validate CreateQueue(Device=d3d_device) so MCDM adapters (where Microsoft's
    // dstoragecore.dll returns DXGI_ERROR_NOT_FOUND 0x887a0002) fall back cleanly at init!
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
      init_notes += std::string("dstorage_gpu: CreateQueue(Device) failed hr=") + hbuf +
                    " (MCDM compute-only adapter not supported by dstoragecore DXGI lookup); ";
      return false;
    }
    probe_q.Reset();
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
    size_t aligned_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) != cudaSuccess) {
      init_notes += "dstorage_mem: cudaHostAlloc failed; ";
      return false;
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = "dstorage_mem";
    return true;
  }

  bool try_init_ioring_common(size_t buf_bytes, const char* name) {
    auto& api = IoRingApi::instance();
    if (!api.available) {
      init_notes += std::string(name) + ": Windows 11 IoRing API unavailable; ";
      return false;
    }
    IORING_CREATE_FLAGS flags{};
    HIORING probe = nullptr;
    HRESULT hr = api.create_fn(IORING_VERSION_3, flags, 256, 256, &probe);
    if (FAILED(hr))
      hr = api.create_fn(IORING_VERSION_2, flags, 256, 256, &probe);
    if (FAILED(hr)) {
      init_notes += std::string(name) + ": CreateIoRing failed; ";
      return false;
    }
    api.close_fn(probe);

    cudaSetDevice(cuda_device);
    size_t aligned_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) != cudaSuccess) {
      init_notes += std::string(name) + ": cudaHostAlloc failed; ";
      return false;
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = name;
    return true;
  }

  void init_overlapped(size_t buf_bytes) {
    cudaSetDevice(cuda_device);
    size_t aligned_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
    if (cudaHostAlloc(&host_pinned_ptr, aligned_bytes, cudaHostAllocMapped) != cudaSuccess) {
      throw std::runtime_error("overlapped: cudaHostAlloc failed");
    }
    cudaHostGetDevicePointer(&host_mapped_gpu_ptr, host_pinned_ptr, 0);
    staging_bytes = aligned_bytes;
    backend = "overlapped";
  }

  void init(const std::string& requested_mode, int dev, size_t buf_bytes,
            int threads_per_drive) {
    cuda_device = dev;
    if (threads_per_drive > 0) io_threads_per_drive = threads_per_drive;
    if (requested_mode == "direct_gpu") {
      // Prefer native hardware DirectStorage GPU (WDDM), else zero-copy GPU-mapped ioring_mt (MCDM)!
      if (try_init_dstorage_gpu(buf_bytes)) return;
      cleanup();
      if (try_init_ioring_common(buf_bytes, "ioring_mt")) return;
      cleanup();
      if (try_init_dstorage_mem(buf_bytes)) return;
      cleanup();
      init_overlapped(buf_bytes);
      return;
    }
    if (requested_mode == "ioring_mt") {
      if (!try_init_ioring_common(buf_bytes, "ioring_mt"))
        throw std::runtime_error("ioring_mt init failed: " + init_notes);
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
    if (requested_mode == "ioring") {
      if (!try_init_ioring_common(buf_bytes, "ioring"))
        throw std::runtime_error("ioring init failed: " + init_notes);
      return;
    }
    if (requested_mode == "overlapped") {
      init_overlapped(buf_bytes);
      return;
    }
    // "auto": multi-threaded per-drive IoRing shatters the Windows single-thread
    // ~100K IOPS ceiling and gives true parallel multi-SSD queue scaling + hedging!
    if (try_init_ioring_common(buf_bytes, "ioring_mt")) return;
    cleanup();
    if (try_init_dstorage_mem(buf_bytes)) return;
    cleanup();
    if (try_init_ioring_common(buf_bytes, "ioring")) return;
    cleanup();
    init_overlapped(buf_bytes);
  }

  int open_file(const std::string& utf8_path, bool mapped_elsewhere = false,
                bool dedicated_queue = false) {
    std::wstring wpath = utf8_to_wide(utf8_path);
    std::wstring vol_key = get_volume_key(wpath);

    int ch_id = -1;
    if (!dedicated_queue) {
      auto it = vol_to_channel.find(vol_key);
      if (it != vol_to_channel.end()) ch_id = it->second;
    }
    if (ch_id < 0) {
      ch_id = create_channel(vol_key);
      if (!dedicated_queue) vol_to_channel[vol_key] = ch_id;
    }

    int id = static_cast<int>(files.size());
    FileEntry entry;
    entry.path = wpath;
    entry.mapped_elsewhere = mapped_elsewhere;
    entry.drive_id = ch_id;

    if (backend == "ioring_mt") {
      DriveChannel& ch = *channels[ch_id];
      entry.local_idx = static_cast<int>(ch.mt_workers[0]->own_handles.size());
      for (auto& w : ch.mt_workers) {
        w->add_file_handle(wpath, mapped_elsewhere);
      }
      files.push_back(std::move(entry));
      return id;
    }

    if (backend == "dstorage_gpu" || backend == "dstorage_mem") {
      ComPtr<IDStorageFile> f;
      HRESULT hr = ds_factory->OpenFile(wpath.c_str(), IID_PPV_ARGS(&f));
      if (FAILED(hr)) {
        throw std::runtime_error("IDStorageFactory::OpenFile failed for " +
                                 utf8_path + " hr=" + std::to_string((long)hr));
      }
      entry.ds_file = f;
      files.push_back(std::move(entry));
      return id;
    }

    DWORD flags =
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (!mapped_elsewhere) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = CreateFileW(
        wpath.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("CreateFileW failed for " + utf8_path +
                               " err=" + std::to_string(GetLastError()));
    }
    entry.win_handle = h;
    DriveChannel& ch = *channels[ch_id];
    entry.local_idx = static_cast<int>(ch.ioring_handles.size());
    ch.ioring_handles.push_back(h);

    if (backend == "ioring" && IoRingApi::instance().reg_files_fn) {
      ch.drain_all_hedge_ioring();
      auto& api = IoRingApi::instance();
      ch.ioring_files_registered = false;
      if (SUCCEEDED(api.reg_files_fn(
              ch.ioring, static_cast<UINT32>(ch.ioring_handles.size()),
              ch.ioring_handles.data(), 0x2001))) {
        UINT32 sub = 0;
        if (SUCCEEDED(api.submit_fn(ch.ioring, 1, INFINITE, &sub))) {
          IORING_CQE cqe{};
          if (api.pop_cqe_fn(ch.ioring, &cqe) == S_OK &&
              SUCCEEDED(cqe.ResultCode)) {
            ch.ioring_files_registered = true;
          }
        }
      }
    }

    files.push_back(std::move(entry));
    return id;
  }

  void read_batch(const std::vector<ReadReq>& reqs, void* dst_gpu_ptr,
                  void* dst_host_ptr, cudaStream_t stream) {
    if (reqs.empty()) return;
    stat_ssd_reads += reqs.size();

    const size_t nch = channels.size();
    if (nch == 0) throw std::runtime_error("No files opened");

    std::vector<std::vector<const ReadReq*>> per_ch(nch);
    std::vector<int> active_chs;
    uint64_t total_end = 0;
    for (const auto& r : reqs) {
      if (r.file_id < 0 || r.file_id >= static_cast<int>(files.size()))
        throw std::runtime_error("Invalid file_id");
      int cid = files[r.file_id].drive_id;
      if (per_ch[cid].empty()) active_chs.push_back(cid);
      per_ch[cid].push_back(&r);
      total_end = std::max(total_end, r.dst_offset + r.size);
    }

    if (backend == "ioring_mt") {
      uint8_t* dst_base = dst_host_ptr ? static_cast<uint8_t*>(dst_host_ptr)
                                       : static_cast<uint8_t*>(host_pinned_ptr);
      mt_wave.kind = MtWaveState::Kind::Batch;
      mt_wave.per_ch_reqs = per_ch.data();
      mt_wave.files = &files;
      mt_wave.dst_base = dst_base;
      mt_wave.using_internal_pinned =
          (dst_base == static_cast<uint8_t*>(host_pinned_ptr));
      mt_wave.has_error.store(false, std::memory_order_relaxed);
      mt_wave.err_msg.clear();

      // Adaptively wake only as many workers per drive as needed (~4 reads/worker min)
      // so tiny decode avoids cross-core wake overhead while prefill saturates all 8/drive!
      std::vector<int> ch_act(active_chs.size(), 1);
      uint32_t total_workers = 0;
      for (size_t i = 0; i < active_chs.size(); ++i) {
        int cid = active_chs[i];
        int max_w = static_cast<int>(channels[cid]->mt_workers.size());
        int want_w = static_cast<int>((per_ch[cid].size() + 3) / 4);
        int act_w = std::max(1, std::min(max_w, want_w));
        ch_act[i] = act_w;
        total_workers += static_cast<uint32_t>(act_w);
      }
      mt_wave.workers_remaining.store(total_workers, std::memory_order_release);

      auto& synch = SynchApi::instance();
      for (size_t i = 0; i < active_chs.size(); ++i) {
        int cid = active_chs[i];
        int act_w = ch_act[i];
        for (int wi = 0; wi < act_w; ++wi) {
          auto& w = channels[cid]->mt_workers[wi];
          w->active_workers_in_wave = act_w;
          w->cur_wave = &mt_wave;
          w->job_gen.fetch_add(1, std::memory_order_release);
          if (w->sleeping.load(std::memory_order_acquire) && synch.wake_all_fn) {
            synch.wake_all_fn(&w->job_gen);
          }
        }
      }

      while (mt_wave.workers_remaining.load(std::memory_order_acquire) > 0) {
        YieldProcessor();
      }
      if (mt_wave.has_error.load(std::memory_order_acquire)) {
        throw std::runtime_error(mt_wave.err_msg);
      }
      if (dst_gpu_ptr && total_end > 0) {
        cudaMemcpyAsync(dst_gpu_ptr, dst_base, total_end,
                        cudaMemcpyHostToDevice, stream);
      }
      return;
    }

    if (backend == "dstorage_gpu") {
      constexpr size_t kMaxPerSubmit = DSTORAGE_MAX_QUEUE_CAPACITY - 8;
      std::vector<size_t> cursors(active_chs.size(), 0);
      std::vector<cudaExternalSemaphore_t> sems;
      std::vector<cudaExternalSemaphoreWaitParams> wps;
      sems.reserve(active_chs.size());
      wps.reserve(active_chs.size());

      while (true) {
        std::vector<int> wave_chs;
        sems.clear();
        wps.clear();
        for (size_t i = 0; i < active_chs.size(); ++i) {
          int cid = active_chs[i];
          auto& vec = per_ch[cid];
          if (cursors[i] >= vec.size()) continue;
          DriveChannel& ch = *channels[cid];
          size_t end = std::min(vec.size(), cursors[i] + kMaxPerSubmit);
          for (size_t j = cursors[i]; j < end; ++j) {
            const ReadReq* r = vec[j];
            if (r->dst_offset + r->size > staging_bytes)
              throw std::runtime_error("Read exceeds dstorage_gpu staging buffer");
            DSTORAGE_REQUEST dreq{};
            dreq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
            dreq.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            dreq.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
            dreq.Source.File.Source = files[r->file_id].ds_file.Get();
            dreq.Source.File.Offset = r->file_offset;
            dreq.Source.File.Size = r->size;
            dreq.Destination.Buffer.Resource = d3d_staging.Get();
            dreq.Destination.Buffer.Offset = r->dst_offset;
            dreq.Destination.Buffer.Size = r->size;
            dreq.UncompressedSize = r->size;
            ch.ds_queue->EnqueueRequest(&dreq);
          }
          uint64_t sig = ++ch.fence_val;
          ch.ds_queue->EnqueueSignal(ch.d3d_fence.Get(), sig);
          sems.push_back(ch.cuda_ext_sem);
          cudaExternalSemaphoreWaitParams wp{};
          wp.params.fence.value = sig;
          wps.push_back(wp);
          cursors[i] = end;
          wave_chs.push_back(cid);
        }
        if (wave_chs.empty()) break;
        for (int cid : wave_chs) channels[cid]->ds_queue->Submit();
        cudaError_t cerr = cudaWaitExternalSemaphoresAsync(
            sems.data(), wps.data(), static_cast<unsigned int>(sems.size()),
            stream);
        if (cerr != cudaSuccess)
          throw std::runtime_error(cudaGetErrorString(cerr));
      }
      if (dst_gpu_ptr && dst_gpu_ptr != cuda_staging_ptr && total_end > 0) {
        cudaMemcpyAsync(dst_gpu_ptr, cuda_staging_ptr, total_end,
                        cudaMemcpyDeviceToDevice, stream);
      }
      return;
    }

    if (backend == "dstorage_mem") {
      uint8_t* base = dst_host_ptr ? static_cast<uint8_t*>(dst_host_ptr)
                                   : static_cast<uint8_t*>(host_pinned_ptr);
      constexpr size_t kMaxPerSubmit = DSTORAGE_MAX_QUEUE_CAPACITY - 8;
      std::vector<size_t> cursors(active_chs.size(), 0);
      while (true) {
        std::vector<int> wave_chs;
        for (size_t i = 0; i < active_chs.size(); ++i) {
          int cid = active_chs[i];
          auto& vec = per_ch[cid];
          if (cursors[i] >= vec.size()) continue;
          DriveChannel& ch = *channels[cid];
          size_t end = std::min(vec.size(), cursors[i] + kMaxPerSubmit);
          for (size_t j = cursors[i]; j < end; ++j) {
            const ReadReq* r = vec[j];
            DSTORAGE_REQUEST dreq{};
            dreq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
            dreq.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            dreq.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            dreq.Source.File.Source = files[r->file_id].ds_file.Get();
            dreq.Source.File.Offset = r->file_offset;
            dreq.Source.File.Size = r->size;
            dreq.Destination.Memory.Buffer = base + r->dst_offset;
            dreq.Destination.Memory.Size = r->size;
            dreq.UncompressedSize = r->size;
            ch.ds_queue->EnqueueRequest(&dreq);
          }
          ch.ds_queue->EnqueueStatus(ch.ds_status.Get(), 0);
          cursors[i] = end;
          wave_chs.push_back(cid);
        }
        if (wave_chs.empty()) break;

        for (int cid : wave_chs) channels[cid]->ds_queue->Submit();
        for (int cid : wave_chs) {
          DriveChannel& ch = *channels[cid];
          while (!ch.ds_status->IsComplete(0)) YieldProcessor();
          HRESULT hr = ch.ds_status->GetHResult(0);
          if (FAILED(hr))
            throw std::runtime_error("DirectStorage memory read failed hr=" +
                                     std::to_string((long)hr));
        }
      }
      if (dst_gpu_ptr && total_end > 0) {
        cudaMemcpyAsync(dst_gpu_ptr, base, total_end, cudaMemcpyHostToDevice,
                        stream);
      }
      return;
    }

    if (backend == "ioring") {
      auto& api = IoRingApi::instance();
      uint8_t* dst_base = dst_host_ptr ? static_cast<uint8_t*>(dst_host_ptr)
                                       : static_cast<uint8_t*>(host_pinned_ptr);
      const bool using_internal_pinned =
          (dst_base == static_cast<uint8_t*>(host_pinned_ptr));
      struct UnpackItem {
        uint64_t bounce_off;
        uint32_t head_pad;
        uint32_t size;
        uint64_t dst_off;
      };
      std::vector<size_t> cursors(active_chs.size(), 0);
      std::vector<std::vector<UnpackItem>> ch_unpacks(active_chs.size());
      std::vector<uint32_t> ch_batch_cnt(active_chs.size(), 0);

      for (int cid : active_chs) channels[cid]->drain_all_hedge_ioring();

      while (true) {
        std::vector<size_t> wave_indices;
        for (size_t wi = 0; wi < active_chs.size(); ++wi) {
          int cid = active_chs[wi];
          auto& vec = per_ch[cid];
          if (cursors[wi] >= vec.size()) continue;
          DriveChannel& ch = *channels[cid];
          uint8_t* bounce_base = static_cast<uint8_t*>(ch.bounce_aligned_ptr);
          uint64_t bounce_cursor = 0;
          uint32_t batch_count = 0;
          ch_unpacks[wi].clear();

          while (cursors[wi] < vec.size() && batch_count < 1024) {
            const ReadReq* r = vec[cursors[wi]];
            const FileEntry& fe = files[r->file_id];
            bool aligned_direct =
                ((r->file_offset & kSectorMask) == 0) &&
                ((r->size & kSectorMask) == 0) &&
                (((uintptr_t)(dst_base + r->dst_offset) & kSectorMask) == 0);
            IORING_HANDLE_REF href =
                ch.ioring_files_registered
                    ? IoRingHandleRefFromIndex(static_cast<UINT32>(fe.local_idx))
                    : IoRingHandleRefFromHandle(fe.win_handle);
            if (aligned_direct) {
              IORING_BUFFER_REF bref =
                  (ch.ioring_buf_registered && using_internal_pinned &&
                   r->dst_offset + r->size <= 0x7FFFFFFFU)
                      ? IoRingBufferRefFromIndexAndOffset(
                            0, static_cast<UINT32>(r->dst_offset))
                      : IoRingBufferRefFromPointer(dst_base + r->dst_offset);
              HRESULT hr = api.build_read_fn(ch.ioring, href, bref, r->size,
                                             r->file_offset, cursors[wi],
                                             IOSQE_FLAGS_NONE);
              if (FAILED(hr))
                throw std::runtime_error("BuildIoRingReadFile(aligned) failed");
            } else {
              uint64_t aligned_off = r->file_offset & ~kSectorMask;
              uint32_t head_pad = static_cast<uint32_t>(r->file_offset - aligned_off);
              uint32_t aligned_sz = static_cast<uint32_t>(
                  (head_pad + r->size + kSectorMask) & ~kSectorMask);
              if (bounce_cursor + aligned_sz > ch.bounce_bytes) {
                if (batch_count == 0)
                  throw std::runtime_error("Single read exceeds bounce buffer");
                break;
              }
              IORING_BUFFER_REF bref =
                  (ch.ioring_buf_registered &&
                   bounce_cursor + aligned_sz <= 0x7FFFFFFFU)
                      ? IoRingBufferRefFromIndexAndOffset(
                            1, static_cast<UINT32>(bounce_cursor))
                      : IoRingBufferRefFromPointer(bounce_base + bounce_cursor);
              HRESULT hr = api.build_read_fn(ch.ioring, href, bref, aligned_sz,
                                             aligned_off, cursors[wi],
                                             IOSQE_FLAGS_NONE);
              if (FAILED(hr))
                throw std::runtime_error("BuildIoRingReadFile(bounce) failed");
              ch_unpacks[wi].push_back(
                  {bounce_cursor, head_pad, r->size, r->dst_offset});
              bounce_cursor += aligned_sz;
            }
            ++batch_count;
            ++cursors[wi];
          }
          ch_batch_cnt[wi] = batch_count;
          wave_indices.push_back(wi);
        }
        if (wave_indices.empty()) break;

        for (size_t wi : wave_indices) {
          DriveChannel& ch = *channels[active_chs[wi]];
          UINT32 sub = 0;
          if (FAILED(api.submit_fn(ch.ioring, 0, 0, &sub)))
            throw std::runtime_error("SubmitIoRing(kick) failed");
        }
        for (size_t wi : wave_indices) {
          DriveChannel& ch = *channels[active_chs[wi]];
          uint32_t need = ch_batch_cnt[wi];
          uint32_t got = 0;
          while (got < need) {
            IORING_CQE cqe{};
            if (api.pop_cqe_fn(ch.ioring, &cqe) == S_OK) {
              if (FAILED(cqe.ResultCode))
                throw std::runtime_error("IoRing CQE error");
              ++got;
            } else {
              UINT32 sub = 0;
              if (FAILED(api.submit_fn(ch.ioring, 1, INFINITE, &sub)))
                throw std::runtime_error("SubmitIoRing(wait) failed");
            }
          }
          uint8_t* bounce_base = static_cast<uint8_t*>(ch.bounce_aligned_ptr);
          for (const auto& u : ch_unpacks[wi]) {
            memcpy(dst_base + u.dst_off, bounce_base + u.bounce_off + u.head_pad,
                   u.size);
          }
        }
      }
      if (dst_gpu_ptr && total_end > 0) {
        cudaMemcpyAsync(dst_gpu_ptr, dst_base, total_end,
                        cudaMemcpyHostToDevice, stream);
      }
      return;
    }

    // Overlapped fallback
    uint8_t* dst_base = dst_host_ptr ? static_cast<uint8_t*>(dst_host_ptr)
                                     : static_cast<uint8_t*>(host_pinned_ptr);
    uint8_t* bounce_base = static_cast<uint8_t*>(channels[0]->bounce_aligned_ptr);
    for (const auto& r : reqs) {
      uint64_t aligned_off = r.file_offset & ~kSectorMask;
      uint32_t head_pad = static_cast<uint32_t>(r.file_offset - aligned_off);
      uint32_t aligned_sz =
          static_cast<uint32_t>((head_pad + r.size + kSectorMask) & ~kSectorMask);
      OVERLAPPED ov{};
      ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
      ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
      ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      DWORD got = 0;
      HANDLE h = files[r.file_id].win_handle;
      BOOL ok = ReadFile(h, bounce_base, aligned_sz, &got, &ov);
      if (!ok && GetLastError() == ERROR_IO_PENDING) {
        GetOverlappedResult(h, &ov, &got, TRUE);
      }
      CloseHandle(ov.hEvent);
      memcpy(dst_base + r.dst_offset, bounce_base + head_pad, r.size);
    }
    if (dst_gpu_ptr && total_end > 0) {
      cudaMemcpyAsync(dst_gpu_ptr, dst_base, total_end, cudaMemcpyHostToDevice,
                      stream);
    }
  }

  void read_misses_hedged_2drive(const std::vector<MissItem>& misses,
                                 int fid0, int fid1, uint64_t slot_stride,
                                 uint32_t rec_bytes, uint8_t* dst_base,
                                 uint32_t hedge_delay_us,
                                 uint64_t dst_stride = 0) {
    const uint32_t m = static_cast<uint32_t>(misses.size());
    if (m == 0) return;
    if (m > kMaxHedgeRows)
      throw std::runtime_error("Hedged batch exceeds kMaxHedgeRows");
    const uint64_t eff_ds = (dst_stride > 0) ? dst_stride : rec_bytes;

    const FileEntry& f0 = files[fid0];
    const FileEntry& f1 = files[fid1];
    DriveChannel& ch0 = *channels[f0.drive_id];
    DriveChannel& ch1 = *channels[f1.drive_id];
    if (f0.drive_id == f1.drive_id) {
      std::vector<ReadReq> reqs(m);
      for (uint32_t i = 0; i < m; ++i) {
        reqs[i] = {fid0, misses[i].row_id * slot_stride, rec_bytes,
                   static_cast<uint64_t>(misses[i].out_idx) * eff_ds};
      }
      read_batch(reqs, nullptr, dst_base, nullptr);
      return;
    }

    const uint64_t wave_id = ++hedge_wave_counter;
    const uint32_t ring = static_cast<uint32_t>((wave_id - 1) % kHedgeRings);
    ++stat_hedged_batches;

    // Multi-threaded per-drive IoRing: TRUE parallel hardware race on separate cores!
    if (backend == "ioring_mt") {
      mt_wave.kind = MtWaveState::Kind::Hedge;
      mt_wave.misses = misses.data();
      mt_wave.num_misses = m;
      mt_wave.hedge_ch0 = f0.drive_id;
      mt_wave.hedge_ch1 = f1.drive_id;
      mt_wave.hedge_local_f0 = f0.local_idx;
      mt_wave.hedge_local_f1 = f1.local_idx;
      mt_wave.slot_stride = slot_stride;
      mt_wave.dst_stride = eff_ds;
      mt_wave.rec_bytes = rec_bytes;
      mt_wave.aligned_sz = static_cast<uint32_t>(align_up_u64(rec_bytes, kSectorSize));
      mt_wave.hedge_delay_us = hedge_delay_us;
      mt_wave.wave_id = wave_id;
      mt_wave.ring_slot = ring;
      mt_wave.dst_base = dst_base;
      mt_wave.t_start = std::chrono::steady_clock::now();

      mt_wave.row_done_mask.store(0, std::memory_order_relaxed);
      mt_wave.rows_completed.store(0, std::memory_order_relaxed);
      mt_wave.wins_primary.store(0, std::memory_order_relaxed);
      mt_wave.wins_mirror.store(0, std::memory_order_relaxed);
      mt_wave.extra_ssd_reads.store(0, std::memory_order_relaxed);
      mt_wave.has_error.store(false, std::memory_order_relaxed);
      mt_wave.err_msg.clear();

      int max0 = static_cast<int>(ch0.mt_workers.size());
      int max1 = static_cast<int>(ch1.mt_workers.size());
      int want_h = static_cast<int>((m + 3) / 4);
      int act0 = std::max(1, std::min(max0, want_h));
      int act1 = std::max(1, std::min(max1, want_h));
      mt_wave.workers_remaining.store(static_cast<uint32_t>(act0 + act1),
                                      std::memory_order_release);

      auto& synch = SynchApi::instance();
      for (int wi = 0; wi < act0; ++wi) {
        auto& w = ch0.mt_workers[wi];
        w->active_workers_in_wave = act0;
        w->cur_wave = &mt_wave;
        w->job_gen.fetch_add(1, std::memory_order_release);
        if (w->sleeping.load(std::memory_order_acquire) && synch.wake_all_fn) {
          synch.wake_all_fn(&w->job_gen);
        }
      }
      for (int wi = 0; wi < act1; ++wi) {
        auto& w = ch1.mt_workers[wi];
        w->active_workers_in_wave = act1;
        w->cur_wave = &mt_wave;
        w->job_gen.fetch_add(1, std::memory_order_release);
        if (w->sleeping.load(std::memory_order_acquire) && synch.wake_all_fn) {
          synch.wake_all_fn(&w->job_gen);
        }
      }

      // Spin until EVERY row has at least one winner from EITHER Drive 0 OR Drive 1!
      while (mt_wave.rows_completed.load(std::memory_order_acquire) < m) {
        if (mt_wave.has_error.load(std::memory_order_acquire)) break;
        YieldProcessor();
      }
      // Signal ALL workers to immediately exit without waiting on losing stragglers!
      mt_wave.active_wave_done.store(wave_id, std::memory_order_release);
      // Wait ~0.3 us for workers to leave the wave loop so MtWaveState pointers are safe
      while (mt_wave.workers_remaining.load(std::memory_order_acquire) > 0) {
        YieldProcessor();
      }

      stat_ssd_reads += mt_wave.extra_ssd_reads.load(std::memory_order_relaxed);
      stat_hedged_wins_primary += mt_wave.wins_primary.load(std::memory_order_relaxed);
      stat_hedged_wins_mirror += mt_wave.wins_mirror.load(std::memory_order_relaxed);
      if (mt_wave.has_error.load(std::memory_order_acquire)) {
        throw std::runtime_error(mt_wave.err_msg);
      }
      return;
    }

    ensure_hedge_buffers(ch0, rec_bytes);
    ensure_hedge_buffers(ch1, rec_bytes);
    const size_t hstride = ch0.hedge_slot_stride;

    if (backend == "dstorage_mem") {
      ch0.drain_hedge_slot_ds(ring);
      ch1.drain_hedge_slot_ds(ring);

      uint8_t* buf0 = ch0.hedge_buf[ring];
      uint8_t* buf1 = ch1.hedge_buf[ring];
      IDStorageStatusArray* st0 = ch0.hedge_status[ring].Get();
      IDStorageStatusArray* st1 = ch1.hedge_status[ring].Get();

      auto enqueue_one = [](DriveChannel& ch, IDStorageFile* dsf,
                            IDStorageStatusArray* st, uint32_t st_idx,
                            uint64_t off, uint8_t* dst, uint32_t sz) {
        DSTORAGE_REQUEST dreq{};
        dreq.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
        dreq.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        dreq.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
        dreq.Source.File.Source = dsf;
        dreq.Source.File.Offset = off;
        dreq.Source.File.Size = sz;
        dreq.Destination.Memory.Buffer = dst;
        dreq.Destination.Memory.Size = sz;
        dreq.UncompressedSize = sz;
        ch.ds_queue->EnqueueRequest(&dreq);
        ch.ds_queue->EnqueueStatus(st, st_idx);
      };

      bool done[kMaxHedgeRows] = {};
      uint8_t winner[kMaxHedgeRows] = {};
      uint32_t remaining = m;

      if (hedge_delay_us == 0) {
        for (uint32_t i = 0; i < m; ++i) {
          uint64_t off = misses[i].row_id * slot_stride;
          enqueue_one(ch0, f0.ds_file.Get(), st0, i, off, buf0 + i * hstride, rec_bytes);
          enqueue_one(ch1, f1.ds_file.Get(), st1, i, off, buf1 + i * hstride, rec_bytes);
        }
        ch0.ds_queue->EnqueueStatus(st0, m);
        ch1.ds_queue->EnqueueStatus(st1, m);
        ch0.hedge_ds_sentinel[ring] = m;
        ch1.hedge_ds_sentinel[ring] = m;
        ch0.hedge_ds_inflight[ring] = true;
        ch1.hedge_ds_inflight[ring] = true;
        ch0.ds_queue->Submit();
        ch1.ds_queue->Submit();
        stat_ssd_reads += 2ULL * m;

        while (remaining > 0) {
          for (uint32_t i = 0; i < m; ++i) {
            if (done[i]) continue;
            bool c0 = st0->IsComplete(i);
            bool c1 = st1->IsComplete(i);
            if (c0 && SUCCEEDED(st0->GetHResult(i))) {
              done[i] = true; winner[i] = 0; --remaining; ++stat_hedged_wins_primary; continue;
            }
            if (c1 && SUCCEEDED(st1->GetHResult(i))) {
              done[i] = true; winner[i] = 1; --remaining; ++stat_hedged_wins_mirror; continue;
            }
            if (c0 && c1) {
              throw std::runtime_error("Both primary & mirror DirectStorage reads failed");
            }
          }
          if (remaining > 0) YieldProcessor();
        }
      } else {
        uint8_t primary_ch[kMaxHedgeRows] = {};
        uint32_t slot_on_ch0[kMaxHedgeRows] = {};
        uint32_t slot_on_ch1[kMaxHedgeRows] = {};
        uint32_t cnt0 = 0, cnt1 = 0;
        for (uint32_t i = 0; i < m; ++i) {
          uint64_t off = misses[i].row_id * slot_stride;
          if ((misses[i].row_id & 1ULL) == 0) {
            primary_ch[i] = 0; slot_on_ch0[i] = cnt0;
            enqueue_one(ch0, f0.ds_file.Get(), st0, cnt0, off, buf0 + i * hstride, rec_bytes);
            ++cnt0;
          } else {
            primary_ch[i] = 1; slot_on_ch1[i] = cnt1;
            enqueue_one(ch1, f1.ds_file.Get(), st1, cnt1, off, buf1 + i * hstride, rec_bytes);
            ++cnt1;
          }
        }
        if (cnt0 > 0) {
          ch0.ds_queue->EnqueueStatus(st0, cnt0);
          ch0.hedge_ds_sentinel[ring] = cnt0; ch0.hedge_ds_inflight[ring] = true;
          ch0.ds_queue->Submit();
        }
        if (cnt1 > 0) {
          ch1.ds_queue->EnqueueStatus(st1, cnt1);
          ch1.hedge_ds_sentinel[ring] = cnt1; ch1.hedge_ds_inflight[ring] = true;
          ch1.ds_queue->Submit();
        }
        stat_ssd_reads += m;

        auto t0 = std::chrono::steady_clock::now();
        bool hedged = false;
        bool has_hedge[kMaxHedgeRows] = {};
        uint32_t h_slot0[kMaxHedgeRows] = {};
        uint32_t h_slot1[kMaxHedgeRows] = {};
        while (remaining > 0) {
          for (uint32_t i = 0; i < m; ++i) {
            if (done[i]) continue;
            if (primary_ch[i] == 0) {
              if (st0->IsComplete(slot_on_ch0[i]) && SUCCEEDED(st0->GetHResult(slot_on_ch0[i]))) {
                done[i] = true; winner[i] = 0; --remaining; ++stat_hedged_wins_primary; continue;
              }
              if (has_hedge[i] && st1->IsComplete(h_slot1[i]) && SUCCEEDED(st1->GetHResult(h_slot1[i]))) {
                done[i] = true; winner[i] = 1; --remaining; ++stat_hedged_wins_mirror;
              }
            } else {
              if (st1->IsComplete(slot_on_ch1[i]) && SUCCEEDED(st1->GetHResult(slot_on_ch1[i]))) {
                done[i] = true; winner[i] = 1; --remaining; ++stat_hedged_wins_primary; continue;
              }
              if (has_hedge[i] && st0->IsComplete(h_slot0[i]) && SUCCEEDED(st0->GetHResult(h_slot0[i]))) {
                done[i] = true; winner[i] = 0; --remaining; ++stat_hedged_wins_mirror;
              }
            }
          }
          if (remaining == 0) break;
          if (!hedged) {
            auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (elapsed_us >= static_cast<long long>(hedge_delay_us)) {
              hedged = true;
              uint32_t add0 = 0, add1 = 0;
              uint32_t next0 = cnt0 + 1, next1 = cnt1 + 1;
              const uint32_t max_st = 2 * kMaxHedgeRows + 2;
              for (uint32_t i = 0; i < m; ++i) {
                if (done[i]) continue;
                uint64_t off = misses[i].row_id * slot_stride;
                if (primary_ch[i] == 0 && next1 < max_st) {
                  h_slot1[i] = next1; has_hedge[i] = true;
                  enqueue_one(ch1, f1.ds_file.Get(), st1, next1, off, buf1 + i * hstride, rec_bytes);
                  ++next1; ++add1;
                } else if (primary_ch[i] == 1 && next0 < max_st) {
                  h_slot0[i] = next0; has_hedge[i] = true;
                  enqueue_one(ch0, f0.ds_file.Get(), st0, next0, off, buf0 + i * hstride, rec_bytes);
                  ++next0; ++add0;
                }
              }
              if (add0 > 0) {
                ch0.ds_queue->EnqueueStatus(st0, next0);
                ch0.hedge_ds_sentinel[ring] = next0; ch0.hedge_ds_inflight[ring] = true;
                ch0.ds_queue->Submit(); stat_ssd_reads += add0;
              }
              if (add1 > 0) {
                ch1.ds_queue->EnqueueStatus(st1, next1);
                ch1.hedge_ds_sentinel[ring] = next1; ch1.hedge_ds_inflight[ring] = true;
                ch1.ds_queue->Submit(); stat_ssd_reads += add1;
              }
            }
          }
          YieldProcessor();
        }
      }
      for (uint32_t i = 0; i < m; ++i) {
        const uint8_t* src = (winner[i] == 0 ? buf0 : buf1) + i * hstride;
        memcpy(dst_base + static_cast<uint64_t>(misses[i].out_idx) * eff_ds,
               src, rec_bytes);
      }
      return;
    }

    if (backend == "ioring") {
      auto& api = IoRingApi::instance();
      ch0.drain_hedge_slot_ioring(ring);
      ch1.drain_hedge_slot_ioring(ring);

      uint8_t* buf0 = ch0.hedge_buf[ring];
      uint8_t* buf1 = ch1.hedge_buf[ring];
      const uint32_t aligned_sz = static_cast<uint32_t>(align_up_u64(rec_bytes, kSectorSize));

      IORING_HANDLE_REF href0 =
          ch0.ioring_files_registered
              ? IoRingHandleRefFromIndex(static_cast<UINT32>(f0.local_idx))
              : IoRingHandleRefFromHandle(f0.win_handle);
      IORING_HANDLE_REF href1 =
          ch1.ioring_files_registered
              ? IoRingHandleRefFromIndex(static_cast<UINT32>(f1.local_idx))
              : IoRingHandleRefFromHandle(f1.win_handle);

      auto make_ud = [&](uint32_t r_slot, uint32_t row_i) -> UINT_PTR {
        return static_cast<UINT_PTR>(kIoRingHedgeTag | (static_cast<uint64_t>(r_slot) << 16) | row_i);
      };

      bool done[kMaxHedgeRows] = {};
      uint8_t winner[kMaxHedgeRows] = {};
      uint8_t primary_ch[kMaxHedgeRows] = {};
      uint32_t remaining = m;

      if (hedge_delay_us == 0) {
        for (uint32_t i = 0; i < m; ++i) {
          uint64_t off = misses[i].row_id * slot_stride;
          api.build_read_fn(ch0.ioring, href0, IoRingBufferRefFromPointer(buf0 + i * hstride),
                            aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
          api.build_read_fn(ch1.ioring, href1, IoRingBufferRefFromPointer(buf1 + i * hstride),
                            aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
        }
        ch0.ioring_hedge_inflight[ring] += m; ch0.ioring_hedge_total_inflight += m;
        ch1.ioring_hedge_inflight[ring] += m; ch1.ioring_hedge_total_inflight += m;
        UINT32 sub0 = 0, sub1 = 0;
        api.submit_fn(ch0.ioring, 0, 0, &sub0);
        api.submit_fn(ch1.ioring, 0, 0, &sub1);
        stat_ssd_reads += 2ULL * m;
      } else {
        uint32_t c0 = 0, c1 = 0;
        for (uint32_t i = 0; i < m; ++i) {
          uint64_t off = misses[i].row_id * slot_stride;
          if ((misses[i].row_id & 1ULL) == 0) {
            primary_ch[i] = 0;
            api.build_read_fn(ch0.ioring, href0, IoRingBufferRefFromPointer(buf0 + i * hstride),
                              aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
            ++c0;
          } else {
            primary_ch[i] = 1;
            api.build_read_fn(ch1.ioring, href1, IoRingBufferRefFromPointer(buf1 + i * hstride),
                              aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
            ++c1;
          }
        }
        if (c0 > 0) {
          ch0.ioring_hedge_inflight[ring] += c0; ch0.ioring_hedge_total_inflight += c0;
          UINT32 sub = 0; api.submit_fn(ch0.ioring, 0, 0, &sub);
        }
        if (c1 > 0) {
          ch1.ioring_hedge_inflight[ring] += c1; ch1.ioring_hedge_total_inflight += c1;
          UINT32 sub = 0; api.submit_fn(ch1.ioring, 0, 0, &sub);
        }
        stat_ssd_reads += m;
      }

      auto t0 = std::chrono::steady_clock::now();
      bool hedged = (hedge_delay_us == 0);
      auto poll_channel = [&](DriveChannel& ch, uint8_t ch_bit) {
        IORING_CQE cqe{};
        while (api.pop_cqe_fn(ch.ioring, &cqe) == S_OK) {
          if (cqe.UserData & kIoRingHedgeTag) {
            uint32_t r = static_cast<uint32_t>((cqe.UserData >> 16) & 0xFFU);
            uint32_t idx = static_cast<uint32_t>(cqe.UserData & 0xFFFFU);
            if (r < kHedgeRings && ch.ioring_hedge_inflight[r] > 0) --ch.ioring_hedge_inflight[r];
            if (ch.ioring_hedge_total_inflight > 0) --ch.ioring_hedge_total_inflight;
            if (r == ring && idx < m && !done[idx] && SUCCEEDED(cqe.ResultCode)) {
              done[idx] = true; winner[idx] = ch_bit; --remaining;
              if (hedge_delay_us == 0) {
                if (ch_bit == 0) ++stat_hedged_wins_primary; else ++stat_hedged_wins_mirror;
              } else {
                if (ch_bit == primary_ch[idx]) ++stat_hedged_wins_primary; else ++stat_hedged_wins_mirror;
              }
            }
          }
        }
      };

      while (remaining > 0) {
        poll_channel(ch0, 0);
        poll_channel(ch1, 1);
        if (remaining == 0) break;
        if (!hedged) {
          auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0).count();
          if (elapsed_us >= static_cast<long long>(hedge_delay_us)) {
            hedged = true;
            uint32_t add0 = 0, add1 = 0;
            for (uint32_t i = 0; i < m; ++i) {
              if (done[i]) continue;
              uint64_t off = misses[i].row_id * slot_stride;
              if (primary_ch[i] == 0) {
                api.build_read_fn(ch1.ioring, href1, IoRingBufferRefFromPointer(buf1 + i * hstride),
                                  aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
                ++add1;
              } else {
                api.build_read_fn(ch0.ioring, href0, IoRingBufferRefFromPointer(buf0 + i * hstride),
                                  aligned_sz, off, make_ud(ring, i), IOSQE_FLAGS_NONE);
                ++add0;
              }
            }
            if (add0 > 0) {
              ch0.ioring_hedge_inflight[ring] += add0; ch0.ioring_hedge_total_inflight += add0;
              UINT32 sub = 0; api.submit_fn(ch0.ioring, 0, 0, &sub); stat_ssd_reads += add0;
            }
            if (add1 > 0) {
              ch1.ioring_hedge_inflight[ring] += add1; ch1.ioring_hedge_total_inflight += add1;
              UINT32 sub = 0; api.submit_fn(ch1.ioring, 0, 0, &sub); stat_ssd_reads += add1;
            }
          }
        }
        YieldProcessor();
      }
      for (uint32_t i = 0; i < m; ++i) {
        const uint8_t* src = (winner[i] == 0 ? buf0 : buf1) + i * hstride;
        memcpy(dst_base + static_cast<uint64_t>(misses[i].out_idx) * eff_ds,
               src, rec_bytes);
      }
      return;
    }

    std::vector<ReadReq> reqs(m);
    for (uint32_t i = 0; i < m; ++i) {
      int fid = (i & 1U) ? fid1 : fid0;
      reqs[i] = {fid, misses[i].row_id * slot_stride, rec_bytes,
                 static_cast<uint64_t>(misses[i].out_idx) * eff_ds};
    }
    read_batch(reqs, nullptr, dst_base, nullptr);
  }

  void read_slab_rows_sync(const uint64_t* row_ids, size_t n,
                           const std::vector<int>& slab_fids, SlabLayout layout,
                           uint64_t slot_stride, uint32_t rec_bytes,
                           void* dst_gpu_ptr, void* dst_host_ptr,
                           cudaStream_t stream, uint32_t hedge_delay_us,
                           uint32_t hedge_max_batch,
                           uint64_t dst_stride = 0) {
    if (n == 0) return;
    if (slab_fids.empty()) throw std::runtime_error("slab_fids is empty");
    const uint64_t eff_ds = (dst_stride > 0) ? dst_stride : rec_bytes;

    // Hardware DirectStorage GPU path: NVMe -> D3D12 shared DEFAULT-heap VRAM -> CUDA ext mem!
    // Zero CPU bounce, zero CPU memcpy, zero CPU wait!
    if (backend == "dstorage_gpu" && !hot_cache.enabled() && !dst_host_ptr) {
      const size_t nf = slab_fids.size();
      std::vector<ReadReq> reqs(n);
      for (size_t i = 0; i < n; ++i) {
        uint64_t rid = row_ids[i];
        int fid = slab_fids[0];
        uint64_t foff = rid * slot_stride;
        if (layout == SlabLayout::Striped && nf > 1) {
          fid = slab_fids[rid % nf];
          foff = (rid / nf) * slot_stride;
        } else if (layout == SlabLayout::Mirrored && nf > 1) {
          fid = slab_fids[i % nf];
          foff = rid * slot_stride;
        }
        reqs[i] = {fid, foff, rec_bytes, static_cast<uint64_t>(i) * eff_ds};
      }
      read_batch(reqs, dst_gpu_ptr, nullptr, stream);
      return;
    }

    uint8_t* dst_base = dst_host_ptr ? static_cast<uint8_t*>(dst_host_ptr)
                                     : static_cast<uint8_t*>(host_pinned_ptr);
    const uint64_t total_bytes = static_cast<uint64_t>(n) * eff_ds;
    if (!dst_host_ptr && total_bytes > staging_bytes) {
      throw std::runtime_error("Slab read exceeds host/mapped staging buffer");
    }

    // Zero-bounce direct DMA when dst_stride & slot_stride are 4KB sector-aligned!
    const bool zero_bounce_4k =
        ((slot_stride & kSectorMask) == 0) &&
        ((eff_ds & kSectorMask) == 0) &&
        (eff_ds >= slot_stride) &&
        (((uintptr_t)dst_base & kSectorMask) == 0);
    const uint32_t io_read_sz =
        zero_bounce_4k ? static_cast<uint32_t>(slot_stride) : rec_bytes;

    std::vector<MissItem> misses;
    const bool use_cache = hot_cache.enabled() && hot_cache.record_bytes == rec_bytes;
    if (use_cache) {
      misses.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        uint8_t* slot_dst = dst_base + static_cast<uint64_t>(i) * eff_ds;
        if (!hot_cache.lookup(row_ids[i], slot_dst, rec_bytes)) {
          misses.push_back({static_cast<uint32_t>(i), row_ids[i]});
        }
      }
    } else {
      misses.resize(n);
      for (size_t i = 0; i < n; ++i) {
        misses[i] = {static_cast<uint32_t>(i), row_ids[i]};
      }
    }

    const size_t nf = slab_fids.size();
    if (!misses.empty()) {
      const uint32_t hmax = std::min<uint32_t>(hedge_max_batch, kMaxHedgeRows);
      if (layout == SlabLayout::Mirrored && nf >= 2 &&
          misses.size() <= hmax &&
          (backend == "ioring_mt" || backend == "dstorage_mem" || backend == "ioring")) {
        read_misses_hedged_2drive(misses, slab_fids[0], slab_fids[1],
                                  slot_stride, rec_bytes, dst_base,
                                  hedge_delay_us, eff_ds);
      } else {
        std::vector<ReadReq> reqs(misses.size());
        if (layout == SlabLayout::Striped && nf > 1) {
          for (size_t k = 0; k < misses.size(); ++k) {
            uint64_t rid = misses[k].row_id;
            int fid = slab_fids[rid % nf];
            uint64_t foff = (rid / nf) * slot_stride;
            reqs[k] = {fid, foff, io_read_sz,
                       static_cast<uint64_t>(misses[k].out_idx) * eff_ds};
          }
        } else if (layout == SlabLayout::Mirrored && nf > 1) {
          ++stat_prefill_balanced_batches;
          for (size_t k = 0; k < misses.size(); ++k) {
            int fid = slab_fids[k % nf];
            uint64_t foff = misses[k].row_id * slot_stride;
            reqs[k] = {fid, foff, io_read_sz,
                       static_cast<uint64_t>(misses[k].out_idx) * eff_ds};
          }
        } else {
          int fid = slab_fids[0];
          for (size_t k = 0; k < misses.size(); ++k) {
            reqs[k] = {fid, misses[k].row_id * slot_stride, io_read_sz,
                       static_cast<uint64_t>(misses[k].out_idx) * eff_ds};
          }
        }
        read_batch(reqs, nullptr, dst_base, nullptr);
      }

      if (use_cache) {
        for (const auto& mi : misses) {
          hot_cache.insert(
              mi.row_id,
              dst_base + static_cast<uint64_t>(mi.out_idx) * eff_ds,
              rec_bytes);
        }
      }
    }

    if (dst_gpu_ptr && dst_gpu_ptr != host_mapped_gpu_ptr && total_bytes > 0) {
      cudaMemcpyAsync(dst_gpu_ptr, dst_base, total_bytes,
                      cudaMemcpyHostToDevice, stream);
    }
  }
};

// ---------------- Python C-API wrappers ----------------

struct PyDirectReader {
  PyObject_HEAD
  PleDirectEngine* engine;
};

static void PyDirectReader_dealloc(PyDirectReader* self) {
  delete self->engine;
  self->engine = nullptr;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int PyDirectReader_init(PyDirectReader* self, PyObject* args,
                               PyObject* kwds) {
  const char* mode = "auto";
  int cuda_device = 0;
  unsigned long long staging_bytes = 64ULL * 1024 * 1024;
  int io_threads_per_drive = kDefaultWorkersPerDrive;
  static const char* kwlist[] = {"mode", "cuda_device", "staging_bytes",
                                 "io_threads_per_drive", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "|siKi",
                                   const_cast<char**>(kwlist), &mode,
                                   &cuda_device, &staging_bytes,
                                   &io_threads_per_drive)) {
    return -1;
  }
  try {
    self->engine = new PleDirectEngine();
    self->engine->init(mode, cuda_device, static_cast<size_t>(staging_bytes),
                       io_threads_per_drive);
  } catch (const std::exception& e) {
    delete self->engine;
    self->engine = nullptr;
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return -1;
  }
  return 0;
}

static PyObject* PyDirectReader_open_file(PyDirectReader* self, PyObject* args,
                                          PyObject* kwds) {
  const char* path = nullptr;
  int mapped_elsewhere = 0;
  int dedicated_queue = 0;
  static const char* kwlist[] = {"path", "mapped_elsewhere", "dedicated_queue",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "s|pp",
                                   const_cast<char**>(kwlist), &path,
                                   &mapped_elsewhere, &dedicated_queue)) {
    return nullptr;
  }
  try {
    int id = self->engine->open_file(path, mapped_elsewhere != 0,
                                     dedicated_queue != 0);
    return PyLong_FromLong(id);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_OSError, e.what());
    return nullptr;
  }
}

static PyObject* PyDirectReader_configure_hot_cache(PyDirectReader* self,
                                                    PyObject* args,
                                                    PyObject* kwds) {
  unsigned long long cache_bytes = 0;
  unsigned long long record_bytes = 0;
  static const char* kwlist[] = {"cache_bytes", "record_bytes", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "KK",
                                   const_cast<char**>(kwlist), &cache_bytes,
                                   &record_bytes)) {
    return nullptr;
  }
  try {
    self->engine->wait_slab_read_async();
    self->engine->hot_cache.configure(static_cast<size_t>(cache_bytes),
                                      static_cast<size_t>(record_bytes));
    return PyBool_FromLong(self->engine->hot_cache.enabled() ? 1 : 0);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject* PyDirectReader_clear_hot_cache(PyDirectReader* self, PyObject*) {
  self->engine->wait_slab_read_async();
  self->engine->hot_cache.clear();
  Py_RETURN_NONE;
}

static bool parse_u64_buffer_or_seq(PyObject* obj, std::vector<uint64_t>& out) {
  Py_buffer buf{};
  if (PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) == 0) {
    size_t n = buf.len / sizeof(int64_t);
    out.resize(n);
    const auto* ptr = static_cast<const int64_t*>(buf.buf);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(ptr[i]);
    PyBuffer_Release(&buf);
    return true;
  }
  PyErr_Clear();
  PyObject* seq = PySequence_Fast(obj, "expected a buffer or sequence of ints");
  if (!seq) return false;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.resize(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    out[i] = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(seq, i));
  }
  Py_DECREF(seq);
  return !PyErr_Occurred();
}

static bool parse_int_seq(PyObject* obj, std::vector<int>& out) {
  PyObject* seq = PySequence_Fast(obj, "slab_fids must be a sequence of ints");
  if (!seq) return false;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.resize(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    out[i] = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i)));
  }
  Py_DECREF(seq);
  return !PyErr_Occurred();
}

static SlabLayout parse_layout(const char* s) {
  if (!s || strcmp(s, "single") == 0) return SlabLayout::Single;
  if (strcmp(s, "striped") == 0) return SlabLayout::Striped;
  if (strcmp(s, "mirrored") == 0) return SlabLayout::Mirrored;
  return SlabLayout::Single;
}

static PyObject* PyDirectReader_read_slab_rows(PyDirectReader* self,
                                               PyObject* args, PyObject* kwds) {
  PyObject* rows_obj = nullptr;
  PyObject* fids_obj = nullptr;
  const char* layout_str = "single";
  unsigned long long slot_stride = 4096;
  unsigned int rec_bytes = 0;
  unsigned long long dst_gpu_ptr = 0;
  unsigned long long dst_host_ptr = 0;
  unsigned long long stream_ptr = 0;
  unsigned int hedge_delay_us = 0;
  unsigned int hedge_max_batch = kMaxHedgeRows;
  unsigned long long dst_stride = 0;
  static const char* kwlist[] = {
      "row_ids",      "slab_fids",      "layout",          "slot_stride",
      "rec_bytes",    "dst_gpu_ptr",    "dst_host_ptr",    "cuda_stream",
      "hedge_delay_us", "hedge_max_batch", "dst_stride",   nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "OOsKI|KKKIIK", const_cast<char**>(kwlist), &rows_obj,
          &fids_obj, &layout_str, &slot_stride, &rec_bytes, &dst_gpu_ptr,
          &dst_host_ptr, &stream_ptr, &hedge_delay_us, &hedge_max_batch,
          &dst_stride)) {
    return nullptr;
  }

  std::vector<uint64_t> row_ids;
  std::vector<int> slab_fids;
  if (!parse_u64_buffer_or_seq(rows_obj, row_ids)) return nullptr;
  if (!parse_int_seq(fids_obj, slab_fids)) return nullptr;
  SlabLayout layout = parse_layout(layout_str);

  std::string err_msg;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->read_slab_rows_sync(
        row_ids.data(), row_ids.size(), slab_fids, layout, slot_stride,
        rec_bytes, reinterpret_cast<void*>(static_cast<uintptr_t>(dst_gpu_ptr)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_host_ptr)),
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr)),
        hedge_delay_us, hedge_max_batch, dst_stride);
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (!err_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyDirectReader_start_slab_read_async(PyDirectReader* self,
                                                      PyObject* args,
                                                      PyObject* kwds) {
  PyObject* rows_obj = nullptr;
  PyObject* fids_obj = nullptr;
  const char* layout_str = "single";
  unsigned long long slot_stride = 4096;
  unsigned int rec_bytes = 0;
  unsigned long long dst_gpu_ptr = 0;
  unsigned long long dst_host_ptr = 0;
  unsigned long long stream_ptr = 0;
  unsigned int hedge_delay_us = 0;
  unsigned int hedge_max_batch = kMaxHedgeRows;
  unsigned long long dst_stride = 0;
  static const char* kwlist[] = {
      "row_ids",      "slab_fids",      "layout",          "slot_stride",
      "rec_bytes",    "dst_gpu_ptr",    "dst_host_ptr",    "cuda_stream",
      "hedge_delay_us", "hedge_max_batch", "dst_stride",   nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "OOsKI|KKKIIK", const_cast<char**>(kwlist), &rows_obj,
          &fids_obj, &layout_str, &slot_stride, &rec_bytes, &dst_gpu_ptr,
          &dst_host_ptr, &stream_ptr, &hedge_delay_us, &hedge_max_batch,
          &dst_stride)) {
    return nullptr;
  }

  PleDirectEngine::AsyncJob job;
  if (!parse_u64_buffer_or_seq(rows_obj, job.row_ids)) return nullptr;
  if (!parse_int_seq(fids_obj, job.slab_fids)) return nullptr;
  job.layout = parse_layout(layout_str);
  job.slot_stride = slot_stride;
  job.rec_bytes = rec_bytes;
  job.dst_gpu_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_gpu_ptr));
  job.dst_host_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_host_ptr));
  job.stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr));
  job.hedge_delay_us = hedge_delay_us;
  job.hedge_max_batch = hedge_max_batch;
  job.dst_stride = dst_stride;

  std::string err_msg;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->start_slab_read_async(std::move(job));
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (!err_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyDirectReader_wait_slab_read_async(PyDirectReader* self,
                                                     PyObject*) {
  std::string err_msg;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->wait_slab_read_async();
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (!err_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyDirectReader_get_stats(PyDirectReader* self, PyObject*) {
  auto* e = self->engine;
  PyObject* d = PyDict_New();
  if (!d) return nullptr;
  auto set_u64 = [&](const char* k, uint64_t v) {
    PyObject* o = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(d, k, o);
    Py_DECREF(o);
  };
  set_u64("num_channels", e->channels.size());
  set_u64("io_threads_per_drive", e->io_threads_per_drive);
  set_u64("num_files", e->files.size());
  set_u64("ssd_reads", e->stat_ssd_reads);
  set_u64("hot_cache_enabled", e->hot_cache.enabled() ? 1 : 0);
  set_u64("hot_cache_locked", e->hot_cache.is_locked ? 1 : 0);
  set_u64("hot_cache_bytes", e->hot_cache.alloc_bytes);
  set_u64("hot_cache_slots", e->hot_cache.num_sets * 4);
  set_u64("hot_cache_hits", e->hot_cache.hits);
  set_u64("hot_cache_misses", e->hot_cache.misses);
  set_u64("hedged_batches", e->stat_hedged_batches);
  set_u64("hedged_wins_primary", e->stat_hedged_wins_primary);
  set_u64("hedged_wins_mirror", e->stat_hedged_wins_mirror);
  set_u64("prefill_balanced_batches", e->stat_prefill_balanced_batches);
  return d;
}

static PyObject* PyDirectReader_read_batch(PyDirectReader* self, PyObject* args,
                                           PyObject* kwds) {
  PyObject* fids_obj = nullptr;
  PyObject* offs_obj = nullptr;
  PyObject* sizes_obj = nullptr;
  PyObject* doffs_obj = nullptr;
  unsigned long long dst_gpu_ptr = 0;
  unsigned long long dst_host_ptr = 0;
  unsigned long long stream_ptr = 0;
  static const char* kwlist[] = {"file_ids",    "file_offsets", "sizes",
                                 "dst_offsets", "dst_gpu_ptr",  "dst_host_ptr",
                                 "cuda_stream", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "OOOO|KKK", const_cast<char**>(kwlist), &fids_obj,
          &offs_obj, &sizes_obj, &doffs_obj, &dst_gpu_ptr, &dst_host_ptr,
          &stream_ptr)) {
    return nullptr;
  }

  Py_buffer b_fids{}, b_offs{}, b_sizes{}, b_doffs{};
  bool use_buffers =
      (PyObject_GetBuffer(fids_obj, &b_fids, PyBUF_SIMPLE) == 0 &&
       PyObject_GetBuffer(offs_obj, &b_offs, PyBUF_SIMPLE) == 0 &&
       PyObject_GetBuffer(sizes_obj, &b_sizes, PyBUF_SIMPLE) == 0 &&
       PyObject_GetBuffer(doffs_obj, &b_doffs, PyBUF_SIMPLE) == 0);

  std::vector<ReadReq> reqs;
  if (use_buffers) {
    size_t n = b_fids.len / sizeof(int64_t);
    reqs.resize(n);
    const auto* fids = static_cast<const int64_t*>(b_fids.buf);
    const auto* offs = static_cast<const int64_t*>(b_offs.buf);
    const auto* szs = static_cast<const int64_t*>(b_sizes.buf);
    const auto* doffs = static_cast<const int64_t*>(b_doffs.buf);
    for (size_t i = 0; i < n; ++i) {
      reqs[i] = {static_cast<int>(fids[i]), static_cast<uint64_t>(offs[i]),
                 static_cast<uint32_t>(szs[i]), static_cast<uint64_t>(doffs[i])};
    }
    PyBuffer_Release(&b_fids);
    PyBuffer_Release(&b_offs);
    PyBuffer_Release(&b_sizes);
    PyBuffer_Release(&b_doffs);
  } else {
    if (b_fids.buf) PyBuffer_Release(&b_fids);
    if (b_offs.buf) PyBuffer_Release(&b_offs);
    if (b_sizes.buf) PyBuffer_Release(&b_sizes);
    if (b_doffs.buf) PyBuffer_Release(&b_doffs);
    PyErr_Clear();

    PyObject* sf = PySequence_Fast(fids_obj, "file_ids must be a sequence");
    PyObject* so = PySequence_Fast(offs_obj, "file_offsets must be a sequence");
    PyObject* ss = PySequence_Fast(sizes_obj, "sizes must be a sequence");
    PyObject* sd = PySequence_Fast(doffs_obj, "dst_offsets must be a sequence");
    if (!sf || !so || !ss || !sd) {
      Py_XDECREF(sf); Py_XDECREF(so); Py_XDECREF(ss); Py_XDECREF(sd);
      return nullptr;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(sf);
    reqs.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
      reqs[i] = {
          static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(sf, i))),
          PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(so, i)),
          static_cast<uint32_t>(PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(ss, i))),
          PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(sd, i))};
    }
    Py_DECREF(sf); Py_DECREF(so); Py_DECREF(ss); Py_DECREF(sd);
    if (PyErr_Occurred()) return nullptr;
  }

  std::string err_msg;
  Py_BEGIN_ALLOW_THREADS
  try {
    self->engine->read_batch(
        reqs, reinterpret_cast<void*>(static_cast<uintptr_t>(dst_gpu_ptr)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_host_ptr)),
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr)));
  } catch (const std::exception& e) {
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (!err_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* PyDirectReader_get_backend(PyDirectReader* self, void*) {
  return PyUnicode_FromString(self->engine->backend.c_str());
}

static PyObject* PyDirectReader_get_notes(PyDirectReader* self, void*) {
  return PyUnicode_FromString(self->engine->init_notes.c_str());
}

static PyObject* PyDirectReader_get_cuda_staging_ptr(PyDirectReader* self, void*) {
  return PyLong_FromUnsignedLongLong(
      reinterpret_cast<uintptr_t>(self->engine->cuda_staging_ptr));
}

static PyObject* PyDirectReader_get_host_pinned_ptr(PyDirectReader* self, void*) {
  return PyLong_FromUnsignedLongLong(
      reinterpret_cast<uintptr_t>(self->engine->host_pinned_ptr));
}

static PyObject* PyDirectReader_get_gpu_direct_ptr(PyDirectReader* self, void*) {
  void* ptr = self->engine->cuda_staging_ptr
                  ? self->engine->cuda_staging_ptr
                  : self->engine->host_mapped_gpu_ptr;
  return PyLong_FromUnsignedLongLong(reinterpret_cast<uintptr_t>(ptr));
}

static PyObject* PyDirectReader_get_is_true_vram(PyDirectReader* self, void*) {
  return PyBool_FromLong(self->engine->cuda_staging_ptr != nullptr ? 1 : 0);
}

static PyObject* PyDirectReader_get_staging_bytes(PyDirectReader* self, void*) {
  return PyLong_FromUnsignedLongLong(self->engine->staging_bytes);
}

static PyObject* PyDirectReader_get_num_channels(PyDirectReader* self, void*) {
  return PyLong_FromUnsignedLongLong(self->engine->channels.size());
}

static PyObject* PyDirectReader_close(PyDirectReader* self, PyObject*) {
  if (self->engine) self->engine->cleanup();
  Py_RETURN_NONE;
}

static PyMethodDef PyDirectReader_methods[] = {
    {"open_file", (PyCFunction)PyDirectReader_open_file,
     METH_VARARGS | METH_KEYWORDS,
     "Open a file for Multi-SSD IoRing / DirectStorage direct reads and return file_id."},
    {"read_batch", (PyCFunction)PyDirectReader_read_batch,
     METH_VARARGS | METH_KEYWORDS,
     "Submit a multi-drive batched direct read of rows into GPU or pinned host memory."},
    {"configure_hot_cache", (PyCFunction)PyDirectReader_configure_hot_cache,
     METH_VARARGS | METH_KEYWORDS,
     "Configure a fixed-budget VirtualLock'd 4-way CLOCK hot-row cache in RAM."},
    {"clear_hot_cache", (PyCFunction)PyDirectReader_clear_hot_cache, METH_NOARGS,
     "Clear all entries and counters in the hot-row cache."},
    {"read_slab_rows", (PyCFunction)PyDirectReader_read_slab_rows,
     METH_VARARGS | METH_KEYWORDS,
     "High-speed slab gather with hot-row cache + multi-SSD striped/mirrored hedged reads."},
    {"start_slab_read_async", (PyCFunction)PyDirectReader_start_slab_read_async,
     METH_VARARGS | METH_KEYWORDS,
     "Launch read_slab_rows asynchronously on the persistent C++ worker thread."},
    {"wait_slab_read_async", (PyCFunction)PyDirectReader_wait_slab_read_async,
     METH_NOARGS,
     "Wait for an in-flight async slab read to complete."},
    {"get_stats", (PyCFunction)PyDirectReader_get_stats, METH_NOARGS,
     "Return telemetry counters (channels, workers, hot cache hit/miss, hedged primary/mirror wins)."},
    {"close", (PyCFunction)PyDirectReader_close, METH_NOARGS,
     "Close all open file handles and release worker pools / DirectStorage / IoRing resources."},
    {nullptr, nullptr, 0, nullptr}};

static PyGetSetDef PyDirectReader_getset[] = {
    {"backend", (getter)PyDirectReader_get_backend, nullptr, "Active backend", nullptr},
    {"init_notes", (getter)PyDirectReader_get_notes, nullptr, "Init fallback notes", nullptr},
    {"cuda_staging_ptr", (getter)PyDirectReader_get_cuda_staging_ptr, nullptr, "CUDA device staging ptr (dstorage_gpu)", nullptr},
    {"host_pinned_ptr", (getter)PyDirectReader_get_host_pinned_ptr, nullptr, "Pinned host staging ptr", nullptr},
    {"gpu_direct_ptr", (getter)PyDirectReader_get_gpu_direct_ptr, nullptr, "Zero-copy GPU-addressable staging ptr (VRAM or PCIe-mapped)", nullptr},
    {"is_true_vram_staging", (getter)PyDirectReader_get_is_true_vram, nullptr, "True when DirectStorage writes directly to D3D12 DEFAULT-heap VRAM", nullptr},
    {"staging_bytes", (getter)PyDirectReader_get_staging_bytes, nullptr, "Staging buffer capacity in bytes", nullptr},
    {"num_channels", (getter)PyDirectReader_get_num_channels, nullptr, "Number of independent per-drive I/O channels", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

static PyTypeObject PyDirectReaderType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_ple_direct_C.DirectStorageReader",
    sizeof(PyDirectReader),
    0,
    (destructor)PyDirectReader_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT,
    "Windows Multi-Threaded Per-Drive IoRing + DirectStorage 1.4 PLE reader",
    0, 0, 0, 0, 0, 0,
    PyDirectReader_methods,
    0,
    PyDirectReader_getset,
    0, 0, 0, 0, 0,
    (initproc)PyDirectReader_init,
    0,
    PyType_GenericNew,
};

static PyObject* py_get_mapped_file_info(PyObject*, PyObject* args) {
  unsigned long long ptr_val = 0;
  if (!PyArg_ParseTuple(args, "K", &ptr_val)) return nullptr;

  LPCVOID addr = reinterpret_cast<LPCVOID>(static_cast<uintptr_t>(ptr_val));
  MEMORY_BASIC_INFORMATION mbi{};
  if (VirtualQuery(addr, &mbi, sizeof(mbi)) == 0 || mbi.Type != MEM_MAPPED) {
    return Py_BuildValue("(sK)", "", 0ULL);
  }

  wchar_t raw_name[1024];
  DWORD n = K32GetMappedFileNameW(GetCurrentProcess(), mbi.AllocationBase,
                                  raw_name, 1024);
  if (n == 0) {
    return Py_BuildValue("(sK)", "", 0ULL);
  }
  std::wstring dos_path = nt_device_to_dos_path(std::wstring(raw_name, n));
  uint64_t offset = static_cast<uint64_t>(
      static_cast<uintptr_t>(ptr_val) -
      reinterpret_cast<uintptr_t>(mbi.AllocationBase));
  std::string utf8 = wide_to_utf8(dos_path);
  return Py_BuildValue("(sK)", utf8.c_str(), offset);
}

static PyObject* py_lock_host_memory(PyObject*, PyObject* args) {
  unsigned long long ptr_val = 0;
  unsigned long long nbytes = 0;
  if (!PyArg_ParseTuple(args, "KK", &ptr_val, &nbytes)) return nullptr;
  if (ptr_val == 0 || nbytes == 0) Py_RETURN_FALSE;
  bool ok = lock_memory_region(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr_val)),
      static_cast<size_t>(nbytes));
  return PyBool_FromLong(ok ? 1 : 0);
}

static PyObject* py_unlock_host_memory(PyObject*, PyObject* args) {
  unsigned long long ptr_val = 0;
  unsigned long long nbytes = 0;
  if (!PyArg_ParseTuple(args, "KK", &ptr_val, &nbytes)) return nullptr;
  if (ptr_val == 0 || nbytes == 0) Py_RETURN_NONE;
  unlock_memory_region(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr_val)),
      static_cast<size_t>(nbytes));
  Py_RETURN_NONE;
}

static PyMethodDef module_methods[] = {
    {"get_mapped_file_info", py_get_mapped_file_info, METH_VARARGS,
     "Return (dos_path, offset) for a memory-mapped pointer on Windows."},
    {"lock_host_memory", py_lock_host_memory, METH_VARARGS,
     "Pin host RAM pages via working-set minimum bump + chunked VirtualLock."},
    {"unlock_host_memory", py_unlock_host_memory, METH_VARARGS,
     "Release VirtualLock on previously locked host RAM pages."},
    {nullptr, nullptr, 0, nullptr}};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "_ple_direct_C",
    "Windows Multi-Threaded Per-Drive IoRing + DirectStorage 1.4 PLE offload engine",
    -1, module_methods};

}  // namespace

PyMODINIT_FUNC PyInit__ple_direct_C(void) {
  if (PyType_Ready(&PyDirectReaderType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&module_def);
  if (!m) return nullptr;
  Py_INCREF(&PyDirectReaderType);
  if (PyModule_AddObject(m, "DirectStorageReader",
                         reinterpret_cast<PyObject*>(&PyDirectReaderType)) < 0) {
    Py_DECREF(&PyDirectReaderType);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}
