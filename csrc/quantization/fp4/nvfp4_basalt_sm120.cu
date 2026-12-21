/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native Blackwell SM120 NVFP4 W4A16 decode GEMV & Fused Gate+Up+SwiGLU MoE
 * kernels, adapted from jesdga95/basalt's SM120 hardware conversion and
 * streaming weight design:
 *  - Uses SM120a PTX cvt.rn.f16x2.e2m1x2 and cvt.rn.f16x2.e4m3x2
 *  - Keeps activations in full BF16/FP16 (no decode activation FP4 quantization)
 *  - Accumulates strictly in FP32
 *  - Streams weights with L2 evict_first (ld.global.cs) to protect KV/L2 cache
 *  - Reads vLLM's existing CUTLASS 128x4 swizzled NVFP4 scale layout in-place
 *  - Chains MoE Gate+Up+SwiGLU -> Down+Reduce with Programmatic Dependent Launch
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../../torch_utils.h"
#include "../../core/pdl.cuh"
#include <torch/csrc/stable/library.h>

namespace vllm::basalt_sm120 {

// Hardware Blackwell SM120a E2M1x8 -> 4x half2 conversion (from basalt fp4_cvt.cuh)
__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(w));
#else
  // Branchless 1-cycle register-only E2M1x8 -> 4x IEEE-754 FP16x2 via prmt.b32.
  // Exact high bytes for E2M1 magnitudes 0..7:
  //   0.0=0x0000, 0.5=0x3800, 1.0=0x3C00, 1.5=0x3E00,
  //   2.0=0x4000, 3.0=0x4200, 4.0=0x4400, 6.0=0x4600
  // Low byte is always 0x00 (byte 0 of kLo). Bit-exact for all 256 byte values.
  constexpr uint32_t kLo = 0x3E3C3800u;
  constexpr uint32_t kHi = 0x46444240u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b = (w >> (i * 8)) & 0xFFu;
    uint32_t n0 = b & 7u;
    uint32_t n1 = (b >> 4) & 7u;
    uint32_t mag = __byte_perm(kLo, kHi, (n1 << 12) | (n0 << 4));
    uint32_t sgn = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    d[i] = mag | sgn;
  }
#endif
}

// Convert 4 packed FP8 E4M3 scale bytes into 4 float32 scales.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t sf4, float (&s)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t lo, hi;
  asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, h0;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, h1; }"
      : "=r"(lo), "=r"(hi)
      : "r"(sf4));
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  s[0] = f0.x;
  s[1] = f0.y;
  s[2] = f1.x;
  s[3] = f1.y;
#else
  __nv_fp8_e4m3 b0, b1, b2, b3;
  uint8_t u0 = sf4 & 0xFFu;
  uint8_t u1 = (sf4 >> 8) & 0xFFu;
  uint8_t u2 = (sf4 >> 16) & 0xFFu;
  uint8_t u3 = (sf4 >> 24) & 0xFFu;
  b0 = *reinterpret_cast<const __nv_fp8_e4m3*>(&u0);
  b1 = *reinterpret_cast<const __nv_fp8_e4m3*>(&u1);
  b2 = *reinterpret_cast<const __nv_fp8_e4m3*>(&u2);
  b3 = *reinterpret_cast<const __nv_fp8_e4m3*>(&u3);
  s[0] = float(b0);
  s[1] = float(b1);
  s[2] = float(b2);
  s[3] = float(b3);
#endif
}

// Exact CUTLASS 128x4 swizzled scale offset for 4 consecutive k-blocks
// (k_tile = k / 64, 4 contiguous bytes at this offset).
__device__ __forceinline__ int64_t swizzled_sf4_byte_offset(int row,
                                                            int k_tile,
                                                            int num_k_tiles) {
  int m_tile = row >> 7;
  int outer_m = row & 31;
  int inner_m = (row >> 5) & 3;
  return (((int64_t)m_tile * num_k_tiles + k_tile) << 9) | (outer_m << 4) |
         (inner_m << 2);
}

template <typename ActT>
__device__ __forceinline__ float2 act2_to_float2(uint32_t raw);

template <>
__device__ __forceinline__ float2 act2_to_float2<__nv_bfloat16>(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

template <>
__device__ __forceinline__ float2 act2_to_float2<__half>(uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

template <typename ActT>
__device__ __forceinline__ ActT float_to_act(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 float_to_act<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half float_to_act<__half>(float v) {
  return __float2half(v);
}

template <typename ActT>
__device__ __forceinline__ float act_to_float(ActT v);

template <>
__device__ __forceinline__ float act_to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float act_to_float<__half>(__half v) {
  return __half2float(v);
}

// Dot 16 dequantized E2M1 weights (2 uint32 words = 8 half2 pairs) against
// 16 activation elements (2 uint4 = 8 ActT pairs), scaled by block_scale.
template <typename ActT>
__device__ __forceinline__ float dot16_fp4_act(uint32_t w_lo, uint32_t w_hi,
                                               const uint4& a0, const uint4& a1,
                                               float block_scale) {
  uint32_t d0[4], d1[4];
  e2m1x8_to_f16x2(w_lo, d0);
  e2m1x8_to_f16x2(w_hi, d1);

  float acc = 0.0f;
  const uint32_t av0[4] = {a0.x, a0.y, a0.z, a0.w};
  const uint32_t av1[4] = {a1.x, a1.y, a1.z, a1.w};

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&d0[i]));
    float2 af = act2_to_float2<ActT>(av0[i]);
    acc = fmaf(wf.x, af.x, acc);
    acc = fmaf(wf.y, af.y, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&d1[i]));
    float2 af = act2_to_float2<ActT>(av1[i]);
    acc = fmaf(wf.x, af.x, acc);
    acc = fmaf(wf.y, af.y, acc);
  }
  return acc * block_scale;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

// ============================================================================
// 1. Dense NVFP4 W4A16 Decode GEMV/GEMM (M <= 16, K % 64 == 0)
// ============================================================================
// 4 warps/CTA (128 threads), 1 warp per output row n.
// Each lane handles 64 K elements per step (2 uint4 weight loads + 1 uint32
// swizzled scale load -> 1 warp spans 2048 K elements in a single step!).
// Streams weights ONCE for up to TILE_M tokens simultaneously.
template <typename ActT, int TILE_M, bool HAS_BIAS>
__global__ void __launch_bounds__(128)
    nvfp4_w4a16_gemv_sm120_kernel(ActT* __restrict__ out,
                                  const ActT* __restrict__ x,
                                  const uint8_t* __restrict__ w_fp4,
                                  const uint8_t* __restrict__ w_sf,
                                  const float* __restrict__ w_gscale_ptr,
                                  const ActT* __restrict__ bias, int M, int N,
                                  int K, int w_k_bytes, int num_k_tiles) {
  constexpr int WARPS_PER_CTA = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WARPS_PER_CTA + warp;
  const int m0 = blockIdx.y * TILE_M;

  if (row >= N) return;

  // Early constant prefetch / address setup before PDL wait
  const uint8_t* w_row = w_fp4 + static_cast<int64_t>(row) * w_k_bytes;
  const float gscale = w_gscale_ptr[0];
  const float bias_val = HAS_BIAS ? act_to_float(bias[row]) : 0.0f;

  // Number of 64-element K tiles actually present in x (unpadded K)
  const int k_tiles_active = K >> 6;  // K / 64

  float acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

  vllm::pdl::pdl_wait();

  for (int kt = lane; kt < k_tiles_active; kt += 32) {
    // Load 64 packed FP4 weights (32 bytes = 2x uint4) with L2 evict_first
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(kt) * 32);
    uint4 w0 = vllm::pdl::ld_global_cs_u4(w_ptr);
    uint4 w1 = vllm::pdl::ld_global_cs_u4(w_ptr + 1);

    // Load all 4 FP8 block scales for this 64-element K tile in one 32-bit load
    const int64_t sf_off = swizzled_sf4_byte_offset(row, kt, num_k_tiles);
    uint32_t sf4 = vllm::pdl::ld_global_cs_u32(
        reinterpret_cast<const uint32_t*>(w_sf + sf_off));
    float s[4];
    e4m3x4_to_f32(sf4, s);

    // Decode all 64 weights ONCE into 32 half2 pairs -> reuse across TILE_M!
    // Process 16 elements at a time (4 sub-blocks) to keep register count low.
    const uint32_t w_words[8] = {w0.x, w0.y, w0.z, w0.w,
                                 w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t d0[4], d1[4];
      e2m1x8_to_f16x2(w_words[b * 2], d0);
      e2m1x8_to_f16x2(w_words[b * 2 + 1], d1);

      float2 wf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wf[i] = __half22float2(*reinterpret_cast<const __half2*>(&d0[i]));
        wf[i + 4] = __half22float2(*reinterpret_cast<const __half2*>(&d1[i]));
      }
      const float sb = s[b];
      const int k_elem = kt * 64 + b * 16;

#pragma unroll
      for (int m = 0; m < TILE_M; ++m) {
        if (m0 + m < M) {
          const uint4* x_ptr = reinterpret_cast<const uint4*>(
              x + static_cast<int64_t>(m0 + m) * K + k_elem);
          uint4 a0 = x_ptr[0];
          uint4 a1 = x_ptr[1];
          const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w,
                                  a1.x, a1.y, a1.z, a1.w};
          float sub = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float2 af = act2_to_float2<ActT>(av[i]);
            sub = fmaf(wf[i].x, af.x, sub);
            sub = fmaf(wf[i].y, af.y, sub);
          }
          acc[m] = fmaf(sub, sb, acc[m]);
        }
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();

#pragma unroll
  for (int m = 0; m < TILE_M; ++m) {
    float sum = warp_reduce_sum(acc[m]);
    if (lane == 0 && (m0 + m < M)) {
      float val = fmaf(sum, gscale, bias_val);
      out[static_cast<int64_t>(m0 + m) * N + row] = float_to_act<ActT>(val);
    }
  }
}

// ============================================================================
// 2. Fused SM120 NVFP4 W4A16 MoE Decode (2 PDL-Chained Kernels, M <= 32)
// ============================================================================
// Kernel 1: Fused Gate + Up + SiLU*Mul directly from unquantized a[tok, :].
// Writes compact inter[tok, slot, n].
template <typename ActT, typename IdT>
__global__ void __launch_bounds__(128)
    nvfp4_w4a16_moe_gate_up_silu_kernel(
        ActT* __restrict__ inter, const ActT* __restrict__ a,
        const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf,
        const float* __restrict__ w1_gscale, const IdT* __restrict__ topk_ids,
        const float* __restrict__ topk_weights_f32, int M, int N, int K, int E,
        int topk, int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes,
        int num_k_tiles, bool apply_router_weight_on_input) {
  constexpr int WARPS_PER_CTA = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS_PER_CTA + warp;
  const int tok_slot = blockIdx.y;
  const int tok = tok_slot / topk;
  const int slot = tok_slot % topk;

  if (n >= N || tok >= M) return;

  vllm::pdl::pdl_wait();

  const int e = static_cast<int>(topk_ids[tok_slot]);
  if (e < 0 || e >= E) {
    if (lane == 0) {
      inter[static_cast<int64_t>(tok_slot) * N + n] = float_to_act<ActT>(0.0f);
    }
    return;
  }

  const int w_k_bytes = K >> 1;
  const uint8_t* e_w1 = w1_fp4 + static_cast<int64_t>(e) * w1_expert_bytes;
  const uint8_t* e_sf = w1_sf + static_cast<int64_t>(e) * w1_sf_expert_bytes;
  const uint8_t* w_gate_row = e_w1 + static_cast<int64_t>(n) * w_k_bytes;
  const uint8_t* w_up_row = e_w1 + static_cast<int64_t>(N + n) * w_k_bytes;
  const ActT* a_row = a + static_cast<int64_t>(tok) * K;
  const float gscale = w1_gscale[e];

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  const int k_tiles_active = K >> 6;

  for (int kt = lane; kt < k_tiles_active; kt += 32) {
    // Load activation chunk ONCE, dot against both Gate and Up rows!
    const uint4* x_ptr =
        reinterpret_cast<const uint4*>(a_row + static_cast<int64_t>(kt) * 64);
    uint4 a_buf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a_buf[i] = x_ptr[i];

    // Gate weights + scales
    const uint4* wg_ptr =
        reinterpret_cast<const uint4*>(w_gate_row + static_cast<int64_t>(kt) * 32);
    uint4 wg0 = vllm::pdl::ld_global_cs_u4(wg_ptr);
    uint4 wg1 = vllm::pdl::ld_global_cs_u4(wg_ptr + 1);
    uint32_t sfg = vllm::pdl::ld_global_cs_u32(reinterpret_cast<const uint32_t*>(
        e_sf + swizzled_sf4_byte_offset(n, kt, num_k_tiles)));
    float sg[4];
    e4m3x4_to_f32(sfg, sg);

    gate_acc += dot16_fp4_act<ActT>(wg0.x, wg0.y, a_buf[0], a_buf[1], sg[0]);
    gate_acc += dot16_fp4_act<ActT>(wg0.z, wg0.w, a_buf[2], a_buf[3], sg[1]);
    gate_acc += dot16_fp4_act<ActT>(wg1.x, wg1.y, a_buf[4], a_buf[5], sg[2]);
    gate_acc += dot16_fp4_act<ActT>(wg1.z, wg1.w, a_buf[6], a_buf[7], sg[3]);

    // Up weights + scales
    const uint4* wu_ptr =
        reinterpret_cast<const uint4*>(w_up_row + static_cast<int64_t>(kt) * 32);
    uint4 wu0 = vllm::pdl::ld_global_cs_u4(wu_ptr);
    uint4 wu1 = vllm::pdl::ld_global_cs_u4(wu_ptr + 1);
    uint32_t sfu = vllm::pdl::ld_global_cs_u32(reinterpret_cast<const uint32_t*>(
        e_sf + swizzled_sf4_byte_offset(N + n, kt, num_k_tiles)));
    float su[4];
    e4m3x4_to_f32(sfu, su);

    up_acc += dot16_fp4_act<ActT>(wu0.x, wu0.y, a_buf[0], a_buf[1], su[0]);
    up_acc += dot16_fp4_act<ActT>(wu0.z, wu0.w, a_buf[2], a_buf[3], su[1]);
    up_acc += dot16_fp4_act<ActT>(wu1.x, wu1.y, a_buf[4], a_buf[5], su[2]);
    up_acc += dot16_fp4_act<ActT>(wu1.z, wu1.w, a_buf[6], a_buf[7], su[3]);
  }

  gate_acc = warp_reduce_sum(gate_acc);
  up_acc = warp_reduce_sum(up_acc);

  vllm::pdl::pdl_launch_dependents();

  if (lane == 0) {
    float g = gate_acc * gscale;
    float u = up_acc * gscale;
    if (apply_router_weight_on_input) {
      float rw = topk_weights_f32[tok_slot];
      g *= rw;
      u *= rw;
    }
    float res = silu_f32(g) * u;
    inter[static_cast<int64_t>(tok_slot) * N + n] = float_to_act<ActT>(res);
  }
}

// Kernel 2: Fused Down projection + Router-Weighted Reduction across all topk
// experts directly into out[tok, k]. Chained via PDL behind Kernel 1!
template <typename ActT, typename IdT>
__global__ void __launch_bounds__(128)
    nvfp4_w4a16_moe_down_reduce_kernel(
        ActT* __restrict__ out, const ActT* __restrict__ inter,
        const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf,
        const float* __restrict__ w2_gscale, const IdT* __restrict__ topk_ids,
        const float* __restrict__ topk_weights_f32, int M, int N, int K, int E,
        int topk, int64_t w2_expert_bytes, int64_t w2_sf_expert_bytes,
        int num_n_tiles, bool apply_router_weight_on_input) {
  constexpr int WARPS_PER_CTA = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k_out = blockIdx.x * WARPS_PER_CTA + warp;
  const int tok = blockIdx.y;

  if (k_out >= K || tok >= M) return;

  const int w_n_bytes = N >> 1;
  const int n_tiles_active = N >> 6;
  float total = 0.0f;

  // Wait for Kernel 1's inter[tok, :, :] to finish writing
  vllm::pdl::pdl_wait();

  for (int slot = 0; slot < topk; ++slot) {
    const int tok_slot = tok * topk + slot;
    const int e = static_cast<int>(topk_ids[tok_slot]);
    if (e < 0 || e >= E) continue;

    const uint8_t* e_w2 = w2_fp4 + static_cast<int64_t>(e) * w2_expert_bytes;
    const uint8_t* e_sf = w2_sf + static_cast<int64_t>(e) * w2_sf_expert_bytes;
    const uint8_t* w_row = e_w2 + static_cast<int64_t>(k_out) * w_n_bytes;
    const ActT* inter_row = inter + static_cast<int64_t>(tok_slot) * N;
    const float scale =
        w2_gscale[e] *
        (apply_router_weight_on_input ? 1.0f : topk_weights_f32[tok_slot]);

    float acc = 0.0f;
    for (int nt = lane; nt < n_tiles_active; nt += 32) {
      const uint4* w_ptr =
          reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(nt) * 32);
      uint4 w0 = vllm::pdl::ld_global_cs_u4(w_ptr);
      uint4 w1 = vllm::pdl::ld_global_cs_u4(w_ptr + 1);
      uint32_t sf4 = vllm::pdl::ld_global_cs_u32(
          reinterpret_cast<const uint32_t*>(
              e_sf + swizzled_sf4_byte_offset(k_out, nt, num_n_tiles)));
      float s[4];
      e4m3x4_to_f32(sf4, s);

      const uint4* x_ptr = reinterpret_cast<const uint4*>(
          inter_row + static_cast<int64_t>(nt) * 64);
      acc += dot16_fp4_act<ActT>(w0.x, w0.y, x_ptr[0], x_ptr[1], s[0]);
      acc += dot16_fp4_act<ActT>(w0.z, w0.w, x_ptr[2], x_ptr[3], s[1]);
      acc += dot16_fp4_act<ActT>(w1.x, w1.y, x_ptr[4], x_ptr[5], s[2]);
      acc += dot16_fp4_act<ActT>(w1.z, w1.w, x_ptr[6], x_ptr[7], s[3]);
    }
    total = fmaf(acc, scale, total);
  }

  total = warp_reduce_sum(total);
  vllm::pdl::pdl_launch_dependents();

  if (lane == 0) {
    out[static_cast<int64_t>(tok) * K + k_out] = float_to_act<ActT>(total);
  }
}

}  // namespace vllm::basalt_sm120

// ============================================================================
// C++ Entry Points (torch::stable::Tensor)
// ============================================================================
template <typename ActT, int TILE_M>
static void launch_nvfp4_gemv_impl(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp4, torch::stable::Tensor const& w_sf,
    torch::stable::Tensor const& w_gscale,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int w_k_bytes, int num_k_tiles, cudaStream_t stream) {
  dim3 grid((N + 3) / 4, (M + TILE_M - 1) / TILE_M);
  dim3 block(128);
  const bool has_bias = bias.has_value();
  const ActT* bias_ptr =
      has_bias ? static_cast<const ActT*>(bias.value().data_ptr()) : nullptr;
  cudaError_t err;
  if (has_bias) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::nvfp4_w4a16_gemv_sm120_kernel<ActT, TILE_M, true>,
        grid, block, 0, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp4.data_ptr()),
        static_cast<const uint8_t*>(w_sf.data_ptr()),
        static_cast<const float*>(w_gscale.data_ptr()), bias_ptr, M, N, K,
        w_k_bytes, num_k_tiles);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::nvfp4_w4a16_gemv_sm120_kernel<ActT, TILE_M, false>,
        grid, block, 0, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp4.data_ptr()),
        static_cast<const uint8_t*>(w_sf.data_ptr()),
        static_cast<const float*>(w_gscale.data_ptr()), bias_ptr, M, N, K,
        w_k_bytes, num_k_tiles);
  }
  STD_TORCH_CHECK(err == cudaSuccess, "nvfp4_w4a16_gemv_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

template <typename ActT>
static void dispatch_nvfp4_gemv_m(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp4, torch::stable::Tensor const& w_sf,
    torch::stable::Tensor const& w_gscale,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int w_k_bytes, int num_k_tiles, cudaStream_t stream) {
  if (M == 1) {
    launch_nvfp4_gemv_impl<ActT, 1>(out, x, w_fp4, w_sf, w_gscale, bias, M, N,
                                    K, w_k_bytes, num_k_tiles, stream);
  } else if (M <= 2) {
    launch_nvfp4_gemv_impl<ActT, 2>(out, x, w_fp4, w_sf, w_gscale, bias, M, N,
                                    K, w_k_bytes, num_k_tiles, stream);
  } else if (M <= 4) {
    launch_nvfp4_gemv_impl<ActT, 4>(out, x, w_fp4, w_sf, w_gscale, bias, M, N,
                                    K, w_k_bytes, num_k_tiles, stream);
  } else if (M <= 8) {
    launch_nvfp4_gemv_impl<ActT, 8>(out, x, w_fp4, w_sf, w_gscale, bias, M, N,
                                    K, w_k_bytes, num_k_tiles, stream);
  } else {
    launch_nvfp4_gemv_impl<ActT, 16>(out, x, w_fp4, w_sf, w_gscale, bias, M, N,
                                     K, w_k_bytes, num_k_tiles, stream);
  }
}

void nvfp4_w4a16_gemv_sm120(torch::stable::Tensor& out,
                            torch::stable::Tensor const& x,
                            torch::stable::Tensor const& w_fp4,
                            torch::stable::Tensor const& w_sf,
                            torch::stable::Tensor const& w_gscale,
                            std::optional<torch::stable::Tensor> const& bias) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && w_fp4.is_cuda() && w_sf.is_cuda() &&
                      w_gscale.is_cuda() && out.is_cuda(),
                  "nvfp4_w4a16_gemv_sm120: all tensors must be on CUDA");
  STD_TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && out.dim() == 2,
                  "nvfp4_w4a16_gemv_sm120: expected 2D tensors");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(out.size(1));
  const int w_k_bytes = static_cast<int>(w_fp4.size(1));
  STD_TORCH_CHECK(K % 64 == 0,
                  "nvfp4_w4a16_gemv_sm120 requires K divisible by 64");
  STD_TORCH_CHECK(w_k_bytes * 2 >= K && w_fp4.size(0) >= N,
                  "nvfp4_w4a16_gemv_sm120: weight dimensions too small");
  STD_TORCH_CHECK(x.is_contiguous() && w_fp4.is_contiguous() &&
                      w_sf.is_contiguous() && out.is_contiguous(),
                  "nvfp4_w4a16_gemv_sm120: tensors must be contiguous");

  const int num_k_tiles = static_cast<int>(w_sf.size(1)) / 4;

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    dispatch_nvfp4_gemv_m<__nv_bfloat16>(out, x, w_fp4, w_sf, w_gscale, bias, M,
                                         N, K, w_k_bytes, num_k_tiles, stream);
  } else if (x.scalar_type() == ScalarType::Half) {
    dispatch_nvfp4_gemv_m<__half>(out, x, w_fp4, w_sf, w_gscale, bias, M, N, K,
                                  w_k_bytes, num_k_tiles, stream);
  } else {
    STD_TORCH_CHECK(false,
                    "nvfp4_w4a16_gemv_sm120 only supports bfloat16 and float16");
  }
}

template <typename ActT, typename IdT>
static void launch_nvfp4_moe_impl(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w1_gscale,
    torch::stable::Tensor const& w2_fp4, torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& w2_gscale,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, int M, int N, int K, int E, int topk,
    int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes, int64_t w2_expert_bytes,
    int64_t w2_sf_expert_bytes, int num_k_tiles, int num_n_tiles,
    bool apply_router_weight_on_input, cudaStream_t stream) {
  dim3 grid1((N + 3) / 4, M * topk);
  dim3 block(128);
  cudaError_t err1 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::nvfp4_w4a16_moe_gate_up_silu_kernel<ActT, IdT>, grid1,
      block, 0, stream, static_cast<ActT*>(workspace_inter.data_ptr()),
      static_cast<const ActT*>(a.data_ptr()),
      static_cast<const uint8_t*>(w1_fp4.data_ptr()),
      static_cast<const uint8_t*>(w1_sf.data_ptr()),
      static_cast<const float*>(w1_gscale.data_ptr()),
      static_cast<const IdT*>(topk_ids.data_ptr()),
      static_cast<const float*>(topk_weights_f32.data_ptr()), M, N, K, E, topk,
      w1_expert_bytes, w1_sf_expert_bytes, num_k_tiles,
      apply_router_weight_on_input);
  STD_TORCH_CHECK(err1 == cudaSuccess,
                  "nvfp4_w4a16_moe gate_up_silu launch failed: ",
                  cudaGetErrorString(err1));

  dim3 grid2((K + 3) / 4, M);
  cudaError_t err2 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::nvfp4_w4a16_moe_down_reduce_kernel<ActT, IdT>, grid2,
      block, 0, stream, static_cast<ActT*>(out.data_ptr()),
      static_cast<const ActT*>(workspace_inter.data_ptr()),
      static_cast<const uint8_t*>(w2_fp4.data_ptr()),
      static_cast<const uint8_t*>(w2_sf.data_ptr()),
      static_cast<const float*>(w2_gscale.data_ptr()),
      static_cast<const IdT*>(topk_ids.data_ptr()),
      static_cast<const float*>(topk_weights_f32.data_ptr()), M, N, K, E, topk,
      w2_expert_bytes, w2_sf_expert_bytes, num_n_tiles,
      apply_router_weight_on_input);
  STD_TORCH_CHECK(err2 == cudaSuccess,
                  "nvfp4_w4a16_moe down_reduce launch failed: ",
                  cudaGetErrorString(err2));
}

template <typename ActT>
static void dispatch_nvfp4_moe_id(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w1_gscale,
    torch::stable::Tensor const& w2_fp4, torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& w2_gscale,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, int M, int N, int K, int E, int topk,
    int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes, int64_t w2_expert_bytes,
    int64_t w2_sf_expert_bytes, int num_k_tiles, int num_n_tiles,
    bool apply_router_weight_on_input, cudaStream_t stream) {
  using torch::headeronly::ScalarType;
  if (topk_ids.scalar_type() == ScalarType::Int) {
    launch_nvfp4_moe_impl<ActT, int32_t>(
        out, workspace_inter, a, w1_fp4, w1_sf, w1_gscale, w2_fp4, w2_sf,
        w2_gscale, topk_weights_f32, topk_ids, M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, w2_expert_bytes,
        w2_sf_expert_bytes, num_k_tiles, num_n_tiles,
        apply_router_weight_on_input, stream);
  } else if (topk_ids.scalar_type() == ScalarType::Long) {
    launch_nvfp4_moe_impl<ActT, int64_t>(
        out, workspace_inter, a, w1_fp4, w1_sf, w1_gscale, w2_fp4, w2_sf,
        w2_gscale, topk_weights_f32, topk_ids, M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, w2_expert_bytes,
        w2_sf_expert_bytes, num_k_tiles, num_n_tiles,
        apply_router_weight_on_input, stream);
  } else {
    STD_TORCH_CHECK(false,
                    "nvfp4_w4a16_moe_sm120: topk_ids must be int32 or int64");
  }
}

void nvfp4_w4a16_moe_sm120(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w1_gscale,
    torch::stable::Tensor const& w2_fp4, torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& w2_gscale,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, bool apply_router_weight_on_input) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(a.is_cuda() && w1_fp4.is_cuda() && w2_fp4.is_cuda() &&
                      out.is_cuda() && workspace_inter.is_cuda(),
                  "nvfp4_w4a16_moe_sm120: tensors must be CUDA");
  const int M = static_cast<int>(a.size(0));
  const int K = static_cast<int>(a.size(1));
  const int E = static_cast<int>(w1_fp4.size(0));
  const int N = static_cast<int>(w2_fp4.size(2)) * 2;
  const int topk = static_cast<int>(topk_ids.size(1));
  STD_TORCH_CHECK(K % 64 == 0 && N % 64 == 0,
                  "nvfp4_w4a16_moe_sm120 requires K and N divisible by 64");
  STD_TORCH_CHECK(w1_fp4.size(1) == 2 * N && w1_fp4.size(2) * 2 == K,
                  "nvfp4_w4a16_moe_sm120: w1 shape mismatch");
  STD_TORCH_CHECK(w2_fp4.size(1) == K && w2_fp4.size(2) * 2 == N,
                  "nvfp4_w4a16_moe_sm120: w2 shape mismatch");
  STD_TORCH_CHECK(topk_weights_f32.scalar_type() == ScalarType::Float,
                  "nvfp4_w4a16_moe_sm120: topk_weights must be float32");

  const int64_t w1_expert_bytes = w1_fp4.stride(0);
  const int64_t w1_sf_expert_bytes = w1_sf.stride(0);
  const int64_t w2_expert_bytes = w2_fp4.stride(0);
  const int64_t w2_sf_expert_bytes = w2_sf.stride(0);
  const int num_k_tiles = static_cast<int>(w1_sf.size(2)) / 4;
  const int num_n_tiles = static_cast<int>(w2_sf.size(2)) / 4;

  torch::stable::accelerator::DeviceGuard device_guard(a.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(a.get_device_index());

  if (a.scalar_type() == ScalarType::BFloat16) {
    dispatch_nvfp4_moe_id<__nv_bfloat16>(
        out, workspace_inter, a, w1_fp4, w1_sf, w1_gscale, w2_fp4, w2_sf,
        w2_gscale, topk_weights_f32, topk_ids, M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, w2_expert_bytes,
        w2_sf_expert_bytes, num_k_tiles, num_n_tiles,
        apply_router_weight_on_input, stream);
  } else if (a.scalar_type() == ScalarType::Half) {
    dispatch_nvfp4_moe_id<__half>(
        out, workspace_inter, a, w1_fp4, w1_sf, w1_gscale, w2_fp4, w2_sf,
        w2_gscale, topk_weights_f32, topk_ids, M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, w2_expert_bytes,
        w2_sf_expert_bytes, num_k_tiles, num_n_tiles,
        apply_router_weight_on_input, stream);
  } else {
    STD_TORCH_CHECK(false,
                    "nvfp4_w4a16_moe_sm120 only supports bfloat16 and float16");
  }
}

#include "mxfp4_mxfp8_sm120.cuh"
#include "strata_sm_kernels.cuh"

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("nvfp4_w4a16_gemv_sm120", TORCH_BOX(&nvfp4_w4a16_gemv_sm120));
  m.impl("nvfp4_w4a16_moe_sm120", TORCH_BOX(&nvfp4_w4a16_moe_sm120));
  m.impl("mxfp4_w4a16_moe_clamped_relu2_sm120",
         TORCH_BOX(&mxfp4_w4a16_moe_clamped_relu2_sm120));
  m.impl("mxfp4_swizzle_scales_sm120",
         TORCH_BOX(&mxfp4_swizzle_scales_sm120));
  m.impl("moe_build_grouped_meta_sm120",
         TORCH_BOX(&moe_build_grouped_meta_sm120));
  m.impl("mxfp8_moe_gather_quant_swizzled_sm120",
         TORCH_BOX(&mxfp8_moe_gather_quant_swizzled_sm120));
  m.impl("clamped_relu2_mxfp8_moe_quant_swizzled_sm120",
         TORCH_BOX(&clamped_relu2_mxfp8_moe_quant_swizzled_sm120));
  m.impl("moe_weighted_scatter_add_sm120",
         TORCH_BOX(&moe_weighted_scatter_add_sm120));
  m.impl("gdn_decode_prep_sm120", TORCH_BOX(&gdn_decode_prep_sm120));
  m.impl("bf16_w16a16_gemv_sm120", TORCH_BOX(&bf16_w16a16_gemv_sm120));
  m.impl("mxfp4_dequant_experts_sm120",
         TORCH_BOX(&mxfp4_dequant_experts_sm120));
  m.impl("mxfp8_quantize_swizzled_sm120",
         TORCH_BOX(&mxfp8_quantize_swizzled_sm120));
  m.impl("clamped_relu2_mxfp8_quantize_swizzled_sm120",
         TORCH_BOX(&clamped_relu2_mxfp8_quantize_swizzled_sm120));
  m.impl("moe_count_sort_meta_sm120",
         TORCH_BOX(&moe_count_sort_meta_sm120));
  m.impl("moe_weighted_gather_rmsnorm_sm120",
         TORCH_BOX(&moe_weighted_gather_rmsnorm_sm120));
  m.impl("gdp_conv1d_prep_prefill_sm120",
         TORCH_BOX(&gdp_conv1d_prep_prefill_sm120));
  m.impl("mxfp8_w8a16_gemv_sm120", TORCH_BOX(&mxfp8_w8a16_gemv_sm120));
  m.impl("gdp_decode_sm120", TORCH_BOX(&gdp_decode_sm120));
  m.impl("rmsnorm_gated_silu_sm120", TORCH_BOX(&rmsnorm_gated_silu_sm120));
  m.impl("fp8_paged_mqa_logits_sm120",
         TORCH_BOX(&fp8_paged_mqa_logits_sm120));
  m.impl("sparse_mqa_fp8_decode_sm120",
         TORCH_BOX(&sparse_mqa_fp8_decode_sm120));
  m.impl("wide_write_read_rms_norm_sm120",
         TORCH_BOX(&wide_write_read_rms_norm_sm120));
  m.impl("bf16_c12_encode_sm120", TORCH_BOX(&bf16_c12_encode_sm120));
  m.impl("bf16_c12_decode_sm120", TORCH_BOX(&bf16_c12_decode_sm120));
  m.impl("bf16_c12_gemv_sm120", TORCH_BOX(&bf16_c12_gemv_sm120));
  m.impl("bf16_c12_dual_gemv_sm120", TORCH_BOX(&bf16_c12_dual_gemv_sm120));
  m.impl("gdp_prefill_scan_sm120", TORCH_BOX(&gdp_prefill_scan_sm120));
  m.impl("dsa_radix_topk_prefill_sm120",
         TORCH_BOX(&vllm::strata_sm::dsa_radix_topk_prefill_sm120));
  m.impl("mxfp4_wmma_moe_prefill_sm80",
         TORCH_BOX(&vllm::strata_sm::mxfp4_wmma_moe_prefill_sm80));
  m.impl("win_shm_allreduce", TORCH_BOX(&vllm::strata_sm::win_shm_allreduce));
  m.impl("win_shm_broadcast", TORCH_BOX(&vllm::strata_sm::win_shm_broadcast));
  m.impl("win_shm_allgather", TORCH_BOX(&vllm::strata_sm::win_shm_allgather));
  m.impl("win_shm_send", TORCH_BOX(&vllm::strata_sm::win_shm_send));
  m.impl("win_shm_recv", TORCH_BOX(&vllm::strata_sm::win_shm_recv));
  m.impl("sigmoid_bias_topk_sm120",
         TORCH_BOX(&vllm::strata_sm::sigmoid_bias_topk_sm120));
  m.impl("clamped_relu2_sm120",
         TORCH_BOX(&vllm::strata_sm::clamped_relu2_sm120));
  m.impl("megatron_norm_concat_sm120",
         TORCH_BOX(&vllm::strata_sm::megatron_norm_concat_sm120));
  m.impl("residual_add_two_rms_norm_sm120",
         TORCH_BOX(&vllm::strata_sm::residual_add_two_rms_norm_sm120));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("l2_persist_max_bytes_sm120",
         TORCH_BOX(&l2_persist_max_bytes_sm120));
  m.impl("l2_persist_set_limit_sm120",
         TORCH_BOX(&l2_persist_set_limit_sm120));
  m.impl("l2_persist_set_stream_window_sm120",
         TORCH_BOX(&l2_persist_set_stream_window_sm120));
  m.impl("win_shm_open", TORCH_BOX(&vllm::strata_sm::win_shm_open));
  m.impl("win_shm_close", TORCH_BOX(&vllm::strata_sm::win_shm_close));
}
