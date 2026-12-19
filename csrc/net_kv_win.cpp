// SPDX-License-Identifier: Apache-2.0
// Zero-copy Winsock2 / POSIX 100GbE Network KV Cache Client (vllm._net_kv_C)
//
// Wire protocol: NKV1 (little-endian, persistent keep-alive TCP connections)
//   Request Header (16 bytes):
//     [0..4)  magic   = "NKV1"
//     [4]     op      = 1 (PUT), 2 (GET), 3 (EXISTS_BATCH), 4 (STATS), 5 (PING)
//     [5]     flags   = 0
//     [6..8)  key_len = uint16 (bytes)
//     [8..16) val_len = uint64 (bytes)
//   Followed by: key[key_len] + payload[val_len]
//
//   Response Header (12 bytes):
//     [0..4)  status   = 0 (OK), 1 (NOT_FOUND), 2 (ERR)
//     [4..12) resp_len = uint64 (bytes)
//   Followed by: resp[resp_len]

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
using sock_t = SOCKET;
constexpr sock_t kInvalidSock = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
using sock_t = int;
constexpr sock_t kInvalidSock = -1;
#endif

#include <Python.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint8_t kOpPut = 1;
constexpr uint8_t kOpGet = 2;
constexpr uint8_t kOpExistsBatch = 3;
constexpr uint8_t kOpStats = 4;
constexpr uint8_t kOpPing = 5;

constexpr uint32_t kStatusOk = 0;
constexpr uint32_t kStatusNotFound = 1;

constexpr int kSockBufBytes = 16 * 1024 * 1024;  // 16 MiB TCP windows for 100GbE

// ============================================================================
// Native High-Speed KVC1 Adaptive Precision Wire Codec (RAW / FP8 E4M3 / NVFP4)
// ============================================================================
constexpr uint8_t kCodecRaw = 0;
constexpr uint8_t kCodecFp8FromBf16 = 1;
constexpr uint8_t kCodecFp8FromFp16 = 2;
constexpr uint8_t kCodecNvfp4FromBf16 = 3;
constexpr uint8_t kCodecNvfp4FromFp16 = 4;
constexpr uint8_t kCodecNvfp4FromFp8 = 5;

constexpr float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

struct CodecLuts {
  float e4m3_to_f32[256];
  float fp16_to_f32[65536];

  CodecLuts() {
    for (int u = 0; u < 256; ++u) {
      int sign = (u >> 7) & 1;
      int exp = (u >> 3) & 0xF;
      int mant = u & 7;
      float v = 0.0f;
      if (exp == 15 && mant == 7) {
        v = 0.0f;  // clamp NaN safely
      } else if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant) * 0.125f, -6);
      } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
      }
      e4m3_to_f32[u] = sign ? -v : v;
    }
    for (int h = 0; h < 65536; ++h) {
      int sign = (h >> 15) & 1;
      int exp = (h >> 10) & 0x1F;
      int mant = h & 0x3FF;
      float v = 0.0f;
      if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant) / 1024.0f, -14);
      } else if (exp == 31) {
        v = (mant == 0) ? 65504.0f : 0.0f;
      } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, exp - 15);
      }
      fp16_to_f32[h] = sign ? -v : v;
    }
  }
};

inline const CodecLuts& codec_luts() {
  static CodecLuts luts;
  return luts;
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  // Round to nearest even
  uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

inline uint16_t f32_to_fp16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp max finite
  }
  uint32_t rounded = mant + 0x1000u;
  if (rounded & 0x800000u) {
    rounded = 0;
    exp++;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (exp << 10) | (rounded >> 13));
}

inline uint8_t f32_to_e4m3(float x) {
  if (!(x == x)) return 0;  // NaN -> 0
  uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float ax = std::fabs(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.001953125f) return sign;  // < 2^-9 -> 0
  if (ax < 0.015625f) {
    // Subnormal: step = 2^-9
    int m = static_cast<int>(std::nearbyint(ax * 512.0f));
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
  }
  uint32_t u;
  std::memcpy(&u, &ax, sizeof(uint32_t));
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = u & 0x7FFFFFu;
  // Round 23-bit mantissa to 3 bits (nearest-even)
  uint32_t half = 1u << 19;
  uint32_t m3 = (mant + half + ((mant >> 20) & 1u) - 1u) >> 20;
  if (m3 >= 8u) {
    m3 = 0;
    exp++;
  }
  if (exp > 15 || (exp == 15 && m3 >= 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp) << 3) |
                              static_cast<uint8_t>(m3));
}

inline uint8_t f32_to_e2m1(float x) {
  uint8_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  float ax = std::fabs(x);
  uint8_t code;
  if (ax < 0.25f) code = 0;
  else if (ax < 0.75f) code = 1;
  else if (ax < 1.25f) code = 2;
  else if (ax < 1.75f) code = 3;
  else if (ax < 2.50f) code = 4;
  else if (ax < 3.50f) code = 5;
  else if (ax < 5.00f) code = 6;
  else code = 7;
  return static_cast<uint8_t>(sign | code);
}

inline void pack_kvc1_hdr(uint8_t* dst, uint8_t codec_id, float gscale,
                          uint32_t orig_bytes) {
  dst[0] = 'K';
  dst[1] = 'V';
  dst[2] = 'C';
  dst[3] = '1';
  dst[4] = codec_id;
  dst[5] = 0;
  dst[6] = 0;
  dst[7] = 0;
  std::memcpy(dst + 8, &gscale, sizeof(float));
  std::memcpy(dst + 12, &orig_bytes, sizeof(uint32_t));
}

void encode_kv_buffer(const uint8_t* src, size_t src_bytes, uint8_t codec_id,
                      std::vector<uint8_t>& out) {
  const auto& luts = codec_luts();
  if (codec_id == kCodecRaw) {
    out.resize(16 + src_bytes);
    pack_kvc1_hdr(out.data(), kCodecRaw, 1.0f, static_cast<uint32_t>(src_bytes));
    std::memcpy(out.data() + 16, src, src_bytes);
    return;
  }

  if (codec_id == kCodecFp8FromBf16 || codec_id == kCodecFp8FromFp16) {
    const size_t n = src_bytes / 2;
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
    float amax = 0.0f;
    if (codec_id == kCodecFp8FromBf16) {
      for (size_t i = 0; i < n; ++i) {
        float v = std::fabs(bf16_to_f32(s16[i]));
        if (v > amax) amax = v;
      }
    } else {
      for (size_t i = 0; i < n; ++i) {
        float v = std::fabs(luts.fp16_to_f32[s16[i]]);
        if (v > amax) amax = v;
      }
    }
    const float gscale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_g = 1.0f / gscale;
    out.resize(16 + n);
    pack_kvc1_hdr(out.data(), codec_id, gscale, static_cast<uint32_t>(src_bytes));
    uint8_t* dst = out.data() + 16;
    if (codec_id == kCodecFp8FromBf16) {
      for (size_t i = 0; i < n; ++i) dst[i] = f32_to_e4m3(bf16_to_f32(s16[i]) * inv_g);
    } else {
      for (size_t i = 0; i < n; ++i) dst[i] = f32_to_e4m3(luts.fp16_to_f32[s16[i]] * inv_g);
    }
    return;
  }

  // NVFP4 (per-16 UE4M3 block scale + per-chunk FP32 global scale):
  // Layout after 16B header:
  //   [num_blocks bytes of UE4M3 scales] + [num_blocks * 8 bytes of packed E2M1]
  const bool from_fp8 = (codec_id == kCodecNvfp4FromFp8);
  const bool from_bf16 = (codec_id == kCodecNvfp4FromBf16);
  const size_t n = from_fp8 ? src_bytes : (src_bytes / 2);
  const size_t num_blocks = (n + 15) / 16;
  const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);

  auto read_f32 = [&](size_t idx) -> float {
    if (idx >= n) return 0.0f;
    if (from_fp8) return luts.e4m3_to_f32[src[idx]];
    if (from_bf16) return bf16_to_f32(s16[idx]);
    return luts.fp16_to_f32[s16[idx]];
  };

  float amax = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float v = std::fabs(read_f32(i));
    if (v > amax) amax = v;
  }
  const float gscale = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
  const float inv_g = 1.0f / gscale;

  out.resize(16 + num_blocks + num_blocks * 8);
  pack_kvc1_hdr(out.data(), codec_id, gscale, static_cast<uint32_t>(src_bytes));
  uint8_t* sf_dst = out.data() + 16;
  uint8_t* q_dst = sf_dst + num_blocks;

  float blk[16];
  for (size_t b = 0; b < num_blocks; ++b) {
    float bmax = 0.0f;
    const size_t base = b * 16;
    for (int j = 0; j < 16; ++j) {
      float v = read_f32(base + j);
      blk[j] = v;
      float av = std::fabs(v);
      if (av > bmax) bmax = av;
    }
    uint8_t sf_u8 = f32_to_e4m3((bmax * (1.0f / 6.0f)) * inv_g) & 0x7Fu;
    sf_dst[b] = sf_u8;
    float sf_real = luts.e4m3_to_f32[sf_u8] * gscale;
    float inv_sf = (sf_real > 0.0f) ? (1.0f / sf_real) : 0.0f;
    uint8_t* qb = q_dst + b * 8;
    for (int j = 0; j < 8; ++j) {
      uint8_t lo = f32_to_e2m1(blk[j * 2] * inv_sf);
      uint8_t hi = f32_to_e2m1(blk[j * 2 + 1] * inv_sf);
      qb[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
  }
}

bool decode_kv_buffer(const uint8_t* enc, size_t enc_len, uint8_t* dst,
                      size_t dst_len) {
  // Backward compatibility: raw unencoded block
  if (enc_len < 16 || enc[0] != 'K' || enc[1] != 'V' || enc[2] != 'C' ||
      enc[3] != '1') {
    if (enc_len != dst_len) return false;
    std::memcpy(dst, enc, dst_len);
    return true;
  }

  const uint8_t codec_id = enc[4];
  float gscale = 1.0f;
  uint32_t orig_bytes = 0;
  std::memcpy(&gscale, enc + 8, sizeof(float));
  std::memcpy(&orig_bytes, enc + 12, sizeof(uint32_t));
  if (static_cast<size_t>(orig_bytes) != dst_len) return false;

  const auto& luts = codec_luts();
  if (codec_id == kCodecRaw) {
    if (enc_len != 16 + dst_len) return false;
    std::memcpy(dst, enc + 16, dst_len);
    return true;
  }

  if (codec_id == kCodecFp8FromBf16 || codec_id == kCodecFp8FromFp16) {
    const size_t n = dst_len / 2;
    if (enc_len != 16 + n) return false;
    const uint8_t* src = enc + 16;
    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
    if (codec_id == kCodecFp8FromBf16) {
      for (size_t i = 0; i < n; ++i) d16[i] = f32_to_bf16(luts.e4m3_to_f32[src[i]] * gscale);
    } else {
      for (size_t i = 0; i < n; ++i) d16[i] = f32_to_fp16(luts.e4m3_to_f32[src[i]] * gscale);
    }
    return true;
  }

  const bool to_fp8 = (codec_id == kCodecNvfp4FromFp8);
  const bool to_bf16 = (codec_id == kCodecNvfp4FromBf16);
  const size_t n = to_fp8 ? dst_len : (dst_len / 2);
  const size_t num_blocks = (n + 15) / 16;
  if (enc_len != 16 + num_blocks + num_blocks * 8) return false;

  const uint8_t* sf_src = enc + 16;
  const uint8_t* q_src = sf_src + num_blocks;
  uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);

  for (size_t b = 0; b < num_blocks; ++b) {
    const float scale = luts.e4m3_to_f32[sf_src[b]] * gscale;
    const uint8_t* qb = q_src + b * 8;
    const size_t base = b * 16;
    for (int j = 0; j < 8; ++j) {
      const size_t i0 = base + j * 2;
      const size_t i1 = i0 + 1;
      const uint8_t packed = qb[j];
      const float v0 = kE2m1Lut[packed & 0xFu] * scale;
      const float v1 = kE2m1Lut[(packed >> 4) & 0xFu] * scale;
      if (to_fp8) {
        if (i0 < n) dst[i0] = f32_to_e4m3(v0);
        if (i1 < n) dst[i1] = f32_to_e4m3(v1);
      } else if (to_bf16) {
        if (i0 < n) d16[i0] = f32_to_bf16(v0);
        if (i1 < n) d16[i1] = f32_to_bf16(v1);
      } else {
        if (i0 < n) d16[i0] = f32_to_fp16(v0);
        if (i1 < n) d16[i1] = f32_to_fp16(v1);
      }
    }
  }
  return true;
}

#ifdef _WIN32
void ensure_wsa_init() {
  static std::once_flag once;
  std::call_once(once, []() {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
  });
}
inline void close_sock(sock_t s) {
  if (s != kInvalidSock) closesocket(s);
}
#else
void ensure_wsa_init() {}
inline void close_sock(sock_t s) {
  if (s != kInvalidSock) close(s);
}
#endif

inline void pack_req_hdr(uint8_t (&hdr)[16], uint8_t op, uint16_t key_len,
                         uint64_t val_len) {
  hdr[0] = 'N';
  hdr[1] = 'K';
  hdr[2] = 'V';
  hdr[3] = '1';
  hdr[4] = op;
  hdr[5] = 0;
  std::memcpy(hdr + 6, &key_len, sizeof(uint16_t));
  std::memcpy(hdr + 8, &val_len, sizeof(uint64_t));
}

inline void unpack_resp_hdr(const uint8_t (&hdr)[12], uint32_t& status,
                            uint64_t& resp_len) {
  std::memcpy(&status, hdr, sizeof(uint32_t));
  std::memcpy(&resp_len, hdr + 4, sizeof(uint64_t));
}

bool send_all(sock_t s, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  size_t done = 0;
  while (done < len) {
    int chunk = static_cast<int>(std::min<size_t>(len - done, 16ULL * 1024 * 1024));
    int n = send(s, p + done, chunk, 0);
    if (n <= 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool send_put_scatter(sock_t s, const uint8_t (&hdr)[16], const char* key,
                      size_t key_len, const char* val, size_t val_len) {
#ifdef _WIN32
  // Single scatter-gather WSASend for small/medium chunks; loop for huge chunks
  if (val_len <= 16ULL * 1024 * 1024) {
    WSABUF bufs[3];
    bufs[0].buf = const_cast<CHAR*>(reinterpret_cast<const CHAR*>(hdr));
    bufs[0].len = 16;
    bufs[1].buf = const_cast<CHAR*>(key);
    bufs[1].len = static_cast<ULONG>(key_len);
    bufs[2].buf = const_cast<CHAR*>(val);
    bufs[2].len = static_cast<ULONG>(val_len);
    size_t total = 16 + key_len + val_len;
    size_t sent_total = 0;
    while (sent_total < total) {
      WSABUF cur[3];
      DWORD cnt = 0;
      size_t skip = sent_total;
      for (int i = 0; i < 3; ++i) {
        if (skip >= bufs[i].len) {
          skip -= bufs[i].len;
        } else {
          cur[cnt].buf = bufs[i].buf + skip;
          cur[cnt].len = bufs[i].len - static_cast<ULONG>(skip);
          cnt++;
          skip = 0;
        }
      }
      DWORD bytes_sent = 0;
      if (WSASend(s, cur, cnt, &bytes_sent, 0, nullptr, nullptr) != 0 ||
          bytes_sent == 0) {
        return false;
      }
      sent_total += bytes_sent;
    }
    return true;
  }
#endif
  return send_all(s, hdr, 16) && send_all(s, key, key_len) &&
         send_all(s, val, val_len);
}

bool recv_all(sock_t s, void* dst, size_t len) {
  char* p = static_cast<char*>(dst);
  size_t done = 0;
  while (done < len) {
    int chunk = static_cast<int>(std::min<size_t>(len - done, 16ULL * 1024 * 1024));
    int n = recv(s, p + done, chunk, 0);
    if (n <= 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool drain_bytes(sock_t s, size_t len) {
  char scratch[8192];
  size_t left = len;
  while (left > 0) {
    size_t step = std::min<size_t>(left, sizeof(scratch));
    if (!recv_all(s, scratch, step)) return false;
    left -= step;
  }
  return true;
}

sock_t connect_tcp(const std::string& host, int port, int timeout_ms) {
  ensure_wsa_init();
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  std::string port_s = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    return kInvalidSock;
  }

  sock_t s = kInvalidSock;
  for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
    s = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (s == kInvalidSock) continue;

    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay),
               sizeof(nodelay));
    int buf_sz = kSockBufBytes;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_sz),
               sizeof(buf_sz));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_sz),
               sizeof(buf_sz));
#ifdef _WIN32
    DWORD to = static_cast<DWORD>(timeout_ms);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&to),
               sizeof(to));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&to),
               sizeof(to));
#else
    struct timeval tv {};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    if (connect(s, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) {
      break;
    }
    close_sock(s);
    s = kInvalidSock;
  }
  freeaddrinfo(res);
  return s;
}

// Per-thread persistent connection cache: zero lock contention across 32 threads!
struct ThreadConnPool {
  std::unordered_map<std::string, sock_t> conns;

  ~ThreadConnPool() {
    for (auto& kv : conns) close_sock(kv.second);
  }

  sock_t get(const std::string& host, int port, int timeout_ms) {
    std::string ep = host + ":" + std::to_string(port);
    auto it = conns.find(ep);
    if (it != conns.end() && it->second != kInvalidSock) {
      return it->second;
    }
    sock_t s = connect_tcp(host, port, timeout_ms);
    if (s != kInvalidSock) {
      conns[ep] = s;
    }
    return s;
  }

  void drop(const std::string& host, int port) {
    std::string ep = host + ":" + std::to_string(port);
    auto it = conns.find(ep);
    if (it != conns.end()) {
      close_sock(it->second);
      conns.erase(it);
    }
  }
};

thread_local ThreadConnPool tl_pool;

// Extract list[bytes] without copying
bool extract_bytes_list(PyObject* list_obj, Py_ssize_t n,
                        std::vector<const char*>& ptrs,
                        std::vector<size_t>& lens) {
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PyList_GetItem(list_obj, i);
    char* ptr = nullptr;
    Py_ssize_t len = 0;
    if (PyBytes_AsStringAndSize(item, &ptr, &len) != 0) {
      return false;
    }
    ptrs[i] = ptr;
    lens[i] = static_cast<size_t>(len);
  }
  return true;
}

bool extract_buffer_list(PyObject* list_obj, Py_ssize_t n, int flags,
                         std::vector<Py_buffer>& out) {
  for (Py_ssize_t i = 0; i < n; ++i) {
    if (PyObject_GetBuffer(PyList_GetItem(list_obj, i), &out[i], flags) != 0) {
      for (Py_ssize_t j = 0; j < i; ++j) PyBuffer_Release(&out[j]);
      return false;
    }
  }
  return true;
}

// ============================================================================
// Python Entry Points
// ============================================================================
static PyObject* py_batch_lookup(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  PyObject* keys_obj = nullptr;
  int timeout_ms = 5000;
  if (!PyArg_ParseTuple(args, "siO!|i", &host_c, &port, &PyList_Type, &keys_obj,
                        &timeout_ms)) {
    return nullptr;
  }
  const Py_ssize_t n = PyList_Size(keys_obj);
  if (n == 0) return PyList_New(0);

  std::vector<const char*> kptrs(n);
  std::vector<size_t> klens(n);
  if (!extract_bytes_list(keys_obj, n, kptrs, klens)) return nullptr;

  std::string host(host_c);
  std::vector<uint8_t> flags(n, 0);
  bool ok = false;

  Py_BEGIN_ALLOW_THREADS
  // Pack payload: [u32 count][u16 len, key bytes]...
  size_t payload_bytes = 4;
  for (Py_ssize_t i = 0; i < n; ++i) payload_bytes += 2 + klens[i];
  std::vector<uint8_t> payload(payload_bytes);
  uint32_t cnt = static_cast<uint32_t>(n);
  std::memcpy(payload.data(), &cnt, 4);
  size_t pos = 4;
  for (Py_ssize_t i = 0; i < n; ++i) {
    uint16_t kl = static_cast<uint16_t>(klens[i]);
    std::memcpy(payload.data() + pos, &kl, 2);
    pos += 2;
    std::memcpy(payload.data() + pos, kptrs[i], kl);
    pos += kl;
  }

  uint8_t hdr[16];
  pack_req_hdr(hdr, kOpExistsBatch, 0, payload_bytes);

  for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
    sock_t s = tl_pool.get(host, port, timeout_ms);
    if (s == kInvalidSock) break;
    uint8_t rhdr[12];
    uint32_t status = 0;
    uint64_t rlen = 0;
    if (send_all(s, hdr, 16) && send_all(s, payload.data(), payload_bytes) &&
        recv_all(s, rhdr, 12)) {
      unpack_resp_hdr(rhdr, status, rlen);
      if (status == kStatusOk && rlen == static_cast<uint64_t>(n) &&
          recv_all(s, flags.data(), static_cast<size_t>(n))) {
        ok = true;
        break;
      }
    }
    tl_pool.drop(host, port);
  }
  Py_END_ALLOW_THREADS

  if (!ok) {
    // On lookup failure, return all False so vLLM safely recomputes instead of crashing
    PyObject* res = PyList_New(n);
    if (!res) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) PyList_SetItem(res, i, PyBool_FromLong(0));
    return res;
  }

  PyObject* res = PyList_New(n);
  if (!res) return nullptr;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyList_SetItem(res, i, PyBool_FromLong(flags[i] ? 1 : 0));
  }
  return res;
}

static PyObject* py_batch_store(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  PyObject* keys_obj = nullptr;
  PyObject* bufs_obj = nullptr;
  int timeout_ms = 15000;
  if (!PyArg_ParseTuple(args, "siO!O!|i", &host_c, &port, &PyList_Type,
                        &keys_obj, &PyList_Type, &bufs_obj, &timeout_ms)) {
    return nullptr;
  }
  const Py_ssize_t n = PyList_Size(keys_obj);
  if (PyList_Size(bufs_obj) != n) {
    PyErr_SetString(PyExc_ValueError, "keys and buffers length mismatch");
    return nullptr;
  }
  std::vector<const char*> kptrs(n);
  std::vector<size_t> klens(n);
  if (!extract_bytes_list(keys_obj, n, kptrs, klens)) return nullptr;

  std::vector<Py_buffer> bufs(n);
  if (!extract_buffer_list(bufs_obj, n, PyBUF_SIMPLE, bufs)) return nullptr;

  std::string host(host_c);
  Py_ssize_t failed_idx = -1;

  Py_BEGIN_ALLOW_THREADS
  for (Py_ssize_t i = 0; i < n; ++i) {
    uint8_t hdr[16];
    pack_req_hdr(hdr, kOpPut, static_cast<uint16_t>(klens[i]),
                 static_cast<uint64_t>(bufs[i].len));
    bool sent_ok = false;
    for (int attempt = 0; attempt < 2 && !sent_ok; ++attempt) {
      sock_t s = tl_pool.get(host, port, timeout_ms);
      if (s == kInvalidSock) break;
      uint8_t rhdr[12];
      if (send_put_scatter(s, hdr, kptrs[i], klens[i],
                           static_cast<const char*>(bufs[i].buf),
                           static_cast<size_t>(bufs[i].len)) &&
          recv_all(s, rhdr, 12)) {
        uint32_t status = 0;
        uint64_t rlen = 0;
        unpack_resp_hdr(rhdr, status, rlen);
        if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
        if (status == kStatusOk) {
          sent_ok = true;
          break;
        }
      }
      tl_pool.drop(host, port);
    }
    if (!sent_ok) {
      failed_idx = i;
      break;
    }
  }
  Py_END_ALLOW_THREADS

  for (auto& b : bufs) PyBuffer_Release(&b);

  if (failed_idx >= 0) {
    errno = EIO;
    return PyErr_SetFromErrno(PyExc_OSError);
  }
  Py_RETURN_NONE;
}

static PyObject* py_batch_load(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  PyObject* keys_obj = nullptr;
  PyObject* bufs_obj = nullptr;
  int timeout_ms = 15000;
  if (!PyArg_ParseTuple(args, "siO!O!|i", &host_c, &port, &PyList_Type,
                        &keys_obj, &PyList_Type, &bufs_obj, &timeout_ms)) {
    return nullptr;
  }
  const Py_ssize_t n = PyList_Size(keys_obj);
  if (PyList_Size(bufs_obj) != n) {
    PyErr_SetString(PyExc_ValueError, "keys and buffers length mismatch");
    return nullptr;
  }
  std::vector<const char*> kptrs(n);
  std::vector<size_t> klens(n);
  if (!extract_bytes_list(keys_obj, n, kptrs, klens)) return nullptr;

  std::vector<Py_buffer> bufs(n);
  if (!extract_buffer_list(bufs_obj, n, PyBUF_WRITABLE, bufs)) return nullptr;

  std::string host(host_c);
  Py_ssize_t failed_idx = -1;
  int fail_errno = EIO;

  Py_BEGIN_ALLOW_THREADS
  for (Py_ssize_t i = 0; i < n; ++i) {
    uint8_t hdr[16];
    pack_req_hdr(hdr, kOpGet, static_cast<uint16_t>(klens[i]), 0);
    bool got_ok = false;
    for (int attempt = 0; attempt < 2 && !got_ok; ++attempt) {
      sock_t s = tl_pool.get(host, port, timeout_ms);
      if (s == kInvalidSock) break;
      uint8_t rhdr[12];
      if (send_all(s, hdr, 16) && send_all(s, kptrs[i], klens[i]) &&
          recv_all(s, rhdr, 12)) {
        uint32_t status = 0;
        uint64_t rlen = 0;
        unpack_resp_hdr(rhdr, status, rlen);
        if (status == kStatusOk && rlen == static_cast<uint64_t>(bufs[i].len)) {
          if (recv_all(s, bufs[i].buf, static_cast<size_t>(rlen))) {
            got_ok = true;
            break;
          }
        } else if (status == kStatusNotFound) {
          if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
          fail_errno = ENOENT;
          break;  // No retry on definitive miss
        } else {
          if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
          fail_errno = EIO;
          tl_pool.drop(host, port);
          break;
        }
      }
      tl_pool.drop(host, port);
    }
    if (!got_ok) {
      failed_idx = i;
      break;
    }
  }
  Py_END_ALLOW_THREADS

  for (auto& b : bufs) PyBuffer_Release(&b);

  if (failed_idx >= 0) {
    errno = fail_errno;
    PyErr_SetFromErrno(PyExc_OSError);
    PyObject *etype, *evalue, *etb;
    PyErr_Fetch(&etype, &evalue, &etb);
    PyErr_NormalizeException(&etype, &evalue, &etb);
    if (evalue != nullptr) {
      PyObject* num = PyLong_FromSsize_t(failed_idx);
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

static PyObject* py_stats(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  int timeout_ms = 5000;
  if (!PyArg_ParseTuple(args, "si|i", &host_c, &port, &timeout_ms)) {
    return nullptr;
  }
  std::string host(host_c);
  std::string out_json;
  bool ok = false;

  Py_BEGIN_ALLOW_THREADS
  uint8_t hdr[16];
  pack_req_hdr(hdr, kOpStats, 0, 0);
  sock_t s = tl_pool.get(host, port, timeout_ms);
  if (s != kInvalidSock) {
    uint8_t rhdr[12];
    if (send_all(s, hdr, 16) && recv_all(s, rhdr, 12)) {
      uint32_t status = 0;
      uint64_t rlen = 0;
      unpack_resp_hdr(rhdr, status, rlen);
      if (status == kStatusOk && rlen < (1ULL << 20)) {
        out_json.resize(static_cast<size_t>(rlen));
        if (rlen == 0 || recv_all(s, out_json.data(), static_cast<size_t>(rlen))) {
          ok = true;
        }
      }
    }
    if (!ok) tl_pool.drop(host, port);
  }
  Py_END_ALLOW_THREADS

  if (!ok) {
    errno = EIO;
    return PyErr_SetFromErrno(PyExc_OSError);
  }
  return PyUnicode_FromStringAndSize(out_json.data(),
                                     static_cast<Py_ssize_t>(out_json.size()));
}

static PyObject* py_encode_kv_chunk(PyObject*, PyObject* args) {
  Py_buffer src{};
  int codec_id = 0;
  if (!PyArg_ParseTuple(args, "y*i", &src, &codec_id)) return nullptr;
  std::vector<uint8_t> out;
  Py_BEGIN_ALLOW_THREADS
  encode_kv_buffer(static_cast<const uint8_t*>(src.buf),
                   static_cast<size_t>(src.len),
                   static_cast<uint8_t>(codec_id), out);
  Py_END_ALLOW_THREADS
  PyBuffer_Release(&src);
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()),
                                   static_cast<Py_ssize_t>(out.size()));
}

static PyObject* py_decode_kv_chunk(PyObject*, PyObject* args) {
  Py_buffer enc{};
  Py_buffer dst{};
  if (!PyArg_ParseTuple(args, "y*w*", &enc, &dst)) return nullptr;
  bool ok = false;
  Py_BEGIN_ALLOW_THREADS
  ok = decode_kv_buffer(static_cast<const uint8_t*>(enc.buf),
                        static_cast<size_t>(enc.len),
                        static_cast<uint8_t*>(dst.buf),
                        static_cast<size_t>(dst.len));
  Py_END_ALLOW_THREADS
  PyBuffer_Release(&enc);
  PyBuffer_Release(&dst);
  if (!ok) {
    PyErr_SetString(PyExc_ValueError, "KVC1 decode failed or size mismatch");
    return nullptr;
  }
  Py_RETURN_NONE;
}

static PyObject* py_batch_store_encoded(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  PyObject* keys_obj = nullptr;
  PyObject* bufs_obj = nullptr;
  PyObject* codecs_obj = nullptr;
  int timeout_ms = 15000;
  if (!PyArg_ParseTuple(args, "siO!O!O!|i", &host_c, &port, &PyList_Type,
                        &keys_obj, &PyList_Type, &bufs_obj, &PyList_Type,
                        &codecs_obj, &timeout_ms)) {
    return nullptr;
  }
  const Py_ssize_t n = PyList_Size(keys_obj);
  if (PyList_Size(bufs_obj) != n || PyList_Size(codecs_obj) != n) {
    PyErr_SetString(PyExc_ValueError, "keys, buffers, codecs length mismatch");
    return nullptr;
  }
  std::vector<const char*> kptrs(n);
  std::vector<size_t> klens(n);
  if (!extract_bytes_list(keys_obj, n, kptrs, klens)) return nullptr;
  std::vector<uint8_t> codecs(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    codecs[i] = static_cast<uint8_t>(PyLong_AsLong(PyList_GetItem(codecs_obj, i)));
  }
  if (PyErr_Occurred()) return nullptr;

  std::vector<Py_buffer> bufs(n);
  if (!extract_buffer_list(bufs_obj, n, PyBUF_SIMPLE, bufs)) return nullptr;

  std::string host(host_c);
  Py_ssize_t failed_idx = -1;
  uint64_t total_wire_bytes = 0;

  Py_BEGIN_ALLOW_THREADS
  std::vector<uint8_t> enc;
  for (Py_ssize_t i = 0; i < n; ++i) {
    encode_kv_buffer(static_cast<const uint8_t*>(bufs[i].buf),
                     static_cast<size_t>(bufs[i].len), codecs[i], enc);
    total_wire_bytes += enc.size();
    uint8_t hdr[16];
    pack_req_hdr(hdr, kOpPut, static_cast<uint16_t>(klens[i]),
                 static_cast<uint64_t>(enc.size()));
    bool sent_ok = false;
    for (int attempt = 0; attempt < 2 && !sent_ok; ++attempt) {
      sock_t s = tl_pool.get(host, port, timeout_ms);
      if (s == kInvalidSock) break;
      uint8_t rhdr[12];
      if (send_put_scatter(s, hdr, kptrs[i], klens[i],
                           reinterpret_cast<const char*>(enc.data()),
                           enc.size()) &&
          recv_all(s, rhdr, 12)) {
        uint32_t status = 0;
        uint64_t rlen = 0;
        unpack_resp_hdr(rhdr, status, rlen);
        if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
        if (status == kStatusOk) {
          sent_ok = true;
          break;
        }
      }
      tl_pool.drop(host, port);
    }
    if (!sent_ok) {
      failed_idx = i;
      break;
    }
  }
  Py_END_ALLOW_THREADS

  for (auto& b : bufs) PyBuffer_Release(&b);

  if (failed_idx >= 0) {
    errno = EIO;
    return PyErr_SetFromErrno(PyExc_OSError);
  }
  return PyLong_FromUnsignedLongLong(total_wire_bytes);
}

static PyObject* py_batch_load_decoded(PyObject*, PyObject* args) {
  const char* host_c = nullptr;
  int port = 0;
  PyObject* keys_obj = nullptr;
  PyObject* bufs_obj = nullptr;
  int timeout_ms = 15000;
  if (!PyArg_ParseTuple(args, "siO!O!|i", &host_c, &port, &PyList_Type,
                        &keys_obj, &PyList_Type, &bufs_obj, &timeout_ms)) {
    return nullptr;
  }
  const Py_ssize_t n = PyList_Size(keys_obj);
  if (PyList_Size(bufs_obj) != n) {
    PyErr_SetString(PyExc_ValueError, "keys and buffers length mismatch");
    return nullptr;
  }
  std::vector<const char*> kptrs(n);
  std::vector<size_t> klens(n);
  if (!extract_bytes_list(keys_obj, n, kptrs, klens)) return nullptr;

  std::vector<Py_buffer> bufs(n);
  if (!extract_buffer_list(bufs_obj, n, PyBUF_WRITABLE, bufs)) return nullptr;

  std::string host(host_c);
  Py_ssize_t failed_idx = -1;
  int fail_errno = EIO;
  uint64_t total_wire_bytes = 0;

  Py_BEGIN_ALLOW_THREADS
  std::vector<uint8_t> enc;
  for (Py_ssize_t i = 0; i < n; ++i) {
    uint8_t hdr[16];
    pack_req_hdr(hdr, kOpGet, static_cast<uint16_t>(klens[i]), 0);
    bool got_ok = false;
    for (int attempt = 0; attempt < 2 && !got_ok; ++attempt) {
      sock_t s = tl_pool.get(host, port, timeout_ms);
      if (s == kInvalidSock) break;
      uint8_t rhdr[12];
      if (send_all(s, hdr, 16) && send_all(s, kptrs[i], klens[i]) &&
          recv_all(s, rhdr, 12)) {
        uint32_t status = 0;
        uint64_t rlen = 0;
        unpack_resp_hdr(rhdr, status, rlen);
        if (status == kStatusOk && rlen > 0 &&
            rlen <= static_cast<uint64_t>(bufs[i].len) + 64ULL) {
          enc.resize(static_cast<size_t>(rlen));
          if (recv_all(s, enc.data(), static_cast<size_t>(rlen))) {
            total_wire_bytes += rlen;
            if (decode_kv_buffer(enc.data(), enc.size(),
                                 static_cast<uint8_t*>(bufs[i].buf),
                                 static_cast<size_t>(bufs[i].len))) {
              got_ok = true;
              break;
            }
          }
        } else if (status == kStatusNotFound) {
          if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
          fail_errno = ENOENT;
          break;
        } else {
          if (rlen > 0) drain_bytes(s, static_cast<size_t>(rlen));
          fail_errno = EIO;
          tl_pool.drop(host, port);
          break;
        }
      }
      tl_pool.drop(host, port);
    }
    if (!got_ok) {
      failed_idx = i;
      break;
    }
  }
  Py_END_ALLOW_THREADS

  for (auto& b : bufs) PyBuffer_Release(&b);

  if (failed_idx >= 0) {
    errno = fail_errno;
    PyErr_SetFromErrno(PyExc_OSError);
    PyObject *etype, *evalue, *etb;
    PyErr_Fetch(&etype, &evalue, &etb);
    PyErr_NormalizeException(&etype, &evalue, &etb);
    if (evalue != nullptr) {
      PyObject* num = PyLong_FromSsize_t(failed_idx);
      if (num != nullptr) {
        PyObject_SetAttrString(evalue, "num_succeeded", num);
        Py_DECREF(num);
      }
    }
    PyErr_Restore(etype, evalue, etb);
    return nullptr;
  }
  return PyLong_FromUnsignedLongLong(total_wire_bytes);
}

static PyMethodDef net_kv_methods[] = {
    {"batch_lookup", py_batch_lookup, METH_VARARGS,
     "batch_lookup(host, port, keys, timeout_ms=5000) -> list[bool]"},
    {"batch_store", py_batch_store, METH_VARARGS,
     "batch_store(host, port, keys, buffers, timeout_ms=15000) -> None"},
    {"batch_load", py_batch_load, METH_VARARGS,
     "batch_load(host, port, keys, buffers, timeout_ms=15000) -> None"},
    {"batch_store_encoded", py_batch_store_encoded, METH_VARARGS,
     "batch_store_encoded(host, port, keys, buffers, codecs, timeout_ms=15000) -> int (wire_bytes)"},
    {"batch_load_decoded", py_batch_load_decoded, METH_VARARGS,
     "batch_load_decoded(host, port, keys, buffers, timeout_ms=15000) -> int (wire_bytes)"},
    {"encode_kv_chunk", py_encode_kv_chunk, METH_VARARGS,
     "encode_kv_chunk(src_buf, codec_id) -> bytes"},
    {"decode_kv_chunk", py_decode_kv_chunk, METH_VARARGS,
     "decode_kv_chunk(enc_buf, dst_buf) -> None"},
    {"stats", py_stats, METH_VARARGS,
     "stats(host, port, timeout_ms=5000) -> str (JSON)"},
    {nullptr, nullptr, 0, nullptr}};

static struct PyModuleDef net_kv_module = {
    PyModuleDef_HEAD_INIT, "_net_kv_C",
    "Zero-copy 100GbE TCP network KV cache client for vLLM", -1,
    net_kv_methods};

}  // namespace

PyMODINIT_FUNC PyInit__net_kv_C(void) { return PyModule_Create(&net_kv_module); }
