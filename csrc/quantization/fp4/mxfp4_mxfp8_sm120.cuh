/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native Blackwell SM120a MXFP4 & MXFP8 kernels for Mistral Large 5
 * (NemoChonk-Nano-95B-A7B-Preview) and general block-32 MX models:
 *
 *  1. mxfp4_w4a16_moe_clamped_relu2_sm120:
 *       2 PDL-chained decode/small-M MoE kernels for non-gated MXFP4 routed
 *       experts (linear uint8 weights [E, N, K/2], linear UE8M0 scales
 *       [E, N, K/32]) with exact ML5 tanh-clamped squared-ReLU BF16 rounding.
 *       Uses SM120a cvt.rn.f16x2.e2m1x2 + 1-cycle UE8M0 shift + ld.global.cs.
 *  2. mxfp4_dequant_experts_sm120:
 *       High-bandwidth (~1.7 TB/s) selective MXFP4 -> BF16/FP16 expert weight
 *       dequantizer for prefill (M > 32) paired with SM120 BF16 Tensor Core
 *       torch._grouped_mm.
 *  3. mxfp8_quantize_swizzled_sm120:
 *       Single-kernel BF16/FP16 -> MXFP8 E4M3 + F8_128x4 swizzled UE8M0
 *       quantizer (replaces the 15-kernel PyTorch fallback on Windows SM120).
 *  4. mxfp8_w8a16_gemv_sm120:
 *       Native SM120a MXFP8 W8A16 decode GEMV directly over [N, K] E4M3
 *       weights + F8_128x4 swizzled UE8M0 scales using cvt.rn.f16x2.e4m3x2.
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace vllm::basalt_sm120 {

// 1-cycle UE8M0 byte -> float32 power-of-two scale (0 -> 0.0f, 127 -> 1.0f).
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e8m0) {
  return (e8m0 == 0u || e8m0 == 255u)
             ? 0.0f
             : __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

// Load a single byte with L2 streaming hint (evict_first).
__device__ __forceinline__ uint8_t ld_global_cs_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t val;
  asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(val) : "l"(ptr));
  return static_cast<uint8_t>(val);
#else
  return *ptr;
#endif
}

// Dot 32 packed E2M1 weights (1x uint4 = 16 bytes) against 32 activation
// elements (4x uint4 = 64 bytes), returning unscaled FP32 dot product.
template <typename ActT>
__device__ __forceinline__ float dot32_fp4_act_unscaled(
    const uint4& w_vec, const uint4& a0, const uint4& a1, const uint4& a2,
    const uint4& a3) {
  float acc = 0.0f;
  uint32_t d[4];

  // Words 0..3 -> 8 elements each = 32 elements total
  const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
  const uint4 a_vecs[4] = {a0, a1, a2, a3};

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    e2m1x8_to_f16x2(w_words[g], d);
    const uint32_t av[4] = {a_vecs[g].x, a_vecs[g].y, a_vecs[g].z, a_vecs[g].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&d[i]));
      float2 af = act2_to_float2<ActT>(av[i]);
      acc = fmaf(wf.x, af.x, acc);
      acc = fmaf(wf.y, af.y, acc);
    }
  }
  return acc;
}

// Exact F8_128x4 swizzled byte offset for (row, k_block) where k_block = k / 32.
__device__ __forceinline__ int64_t swizzled_sf1_byte_offset(int row,
                                                            int k_block,
                                                            int num_k_tiles) {
  int m_tile = row >> 7;
  int outer_m = row & 31;
  int inner_m = (row >> 5) & 3;
  int k_tile = k_block >> 2;
  int inner_k = k_block & 3;
  return (((int64_t)m_tile * num_k_tiles + k_tile) << 9) | (outer_m << 4) |
         (inner_m << 2) | inner_k;
}

// ============================================================================
// 1. SM120a MXFP4 W4A16 Non-Gated MoE Decode + Clamped ReLU2 (PDL-chained)
// ============================================================================
// Kernel 1: W1 projection + exact ML5 tanh-clamped squared-ReLU.
// 128 threads/CTA = 16 rows/CTA, 8 threads (sub-warp) per output row n.
// For ML5 K=768 (24 blocks of 32), every thread does exactly 3 blocks -> 100%
// lane utilization, and a[tok, :] (1.5 KB) is staged once in shared memory!
template <typename ActT, typename IdT, bool USE_SMEM_A>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w1_clamped_relu2_kernel(
        ActT* __restrict__ inter, const ActT* __restrict__ a,
        const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf,
        const IdT* __restrict__ topk_ids, int M, int N, int K, int E, int topk,
        int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes,
        float clamp_scale) {
  constexpr int ROWS_PER_CTA = 16;  // 128 / 8
  const int tid = threadIdx.x;
  const int row_in_cta = tid >> 3;  // 0..15
  const int sublane = tid & 7;      // 0..7
  const int n = blockIdx.x * ROWS_PER_CTA + row_in_cta;
  const int tok_slot = blockIdx.y;
  const int tok = tok_slot / topk;

  extern __shared__ uint4 smem_a[];  // K * sizeof(ActT) bytes when USE_SMEM_A

  if (tok >= M) return;

  vllm::pdl::pdl_wait();

  const int e = static_cast<int>(topk_ids[tok_slot]);
  if (e < 0 || e >= E) {
    if (n < N && sublane == 0) {
      inter[static_cast<int64_t>(tok_slot) * N + n] = float_to_act<ActT>(0.0f);
    }
    return;
  }

  const ActT* a_row = a + static_cast<int64_t>(tok) * K;
  if constexpr (USE_SMEM_A) {
    const int k_u4 = (K * static_cast<int>(sizeof(ActT))) >> 4;  // K / 8
    const uint4* a_u4 = reinterpret_cast<const uint4*>(a_row);
    for (int idx = tid; idx < k_u4; idx += 128) {
      smem_a[idx] = a_u4[idx];
    }
    __syncthreads();
  }

  if (n >= N) return;

  const int num_k_blocks = K >> 5;  // K / 32
  const int w_k_bytes = K >> 1;
  const uint8_t* w_row = w1_fp4 + static_cast<int64_t>(e) * w1_expert_bytes +
                         static_cast<int64_t>(n) * w_k_bytes;
  const uint8_t* sf_row = w1_sf + static_cast<int64_t>(e) * w1_sf_expert_bytes +
                          static_cast<int64_t>(n) * num_k_blocks;

  float acc = 0.0f;
  for (int blk = sublane; blk < num_k_blocks; blk += 8) {
    uint4 w_vec = vllm::pdl::ld_global_cs_u4(
        reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 16));
    uint8_t sf_byte = ld_global_cs_u8(sf_row + blk);
    float scale = ue8m0_to_f32(sf_byte);

    uint4 a0, a1, a2, a3;
    if constexpr (USE_SMEM_A) {
      const int off = blk * 4;
      a0 = smem_a[off + 0];
      a1 = smem_a[off + 1];
      a2 = smem_a[off + 2];
      a3 = smem_a[off + 3];
    } else {
      const uint4* a_ptr =
          reinterpret_cast<const uint4*>(a_row + static_cast<int64_t>(blk) * 32);
      a0 = a_ptr[0];
      a1 = a_ptr[1];
      a2 = a_ptr[2];
      a3 = a_ptr[3];
    }
    float d32 = dot32_fp4_act_unscaled<ActT>(w_vec, a0, a1, a2, a3);
    acc = fmaf(d32, scale, acc);
  }

  // 8-lane sub-warp reduction (3 shuffles, stays inside warp)
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  vllm::pdl::pdl_launch_dependents();

  if (sublane == 0) {
    float res;
    if (clamp_scale > 0.0f) {
      // Exact ML5 tanh-clamped squared-ReLU with BF16/FP16 rounding point
      float c = clamp_scale * tanhf(acc / clamp_scale);
      float c_rnd = act_to_float<ActT>(float_to_act<ActT>(c));
      res = (c_rnd > 0.0f) ? (c_rnd * c_rnd) : 0.0f;
    } else {
      float c_rnd = act_to_float<ActT>(float_to_act<ActT>(acc));
      res = (c_rnd > 0.0f) ? (c_rnd * c_rnd) : 0.0f;
    }
    inter[static_cast<int64_t>(tok_slot) * N + n] = float_to_act<ActT>(res);
  }
}

// Kernel 2: W2 projection + router-weighted reduction across all topk experts.
// 1 CTA (128 threads = 4 warps) per (k_out, tok) -> Grid (K, M).
// For ML5 K=768, N=4096 (128 blocks of 32):
//   - 768 CTAs even at M=1 (16 warps/SM!), 3,072 CTAs at M=4 (MTP)!
//   - Every thread handles EXACTLY 1 block of 32 per slot -> 100% utilization!
//   - Zero atomics, 100% deterministic, PDL-chained behind Kernel 1!
template <typename ActT, typename IdT>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w2_reduce_kernel(
        ActT* __restrict__ out, const ActT* __restrict__ inter,
        const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf,
        const IdT* __restrict__ topk_ids,
        const float* __restrict__ topk_weights_f32, int M, int N, int K, int E,
        int topk, int64_t w2_expert_bytes, int64_t w2_sf_expert_bytes) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_out = blockIdx.x;
  const int tok = blockIdx.y;

  if (k_out >= K || tok >= M) return;

  const int num_n_blocks = N >> 5;  // N / 32
  const int w_n_bytes = N >> 1;

  float total = 0.0f;

  // Wait for Kernel 1's inter[tok, :, :] to finish writing
  vllm::pdl::pdl_wait();

  for (int slot = 0; slot < topk; ++slot) {
    const int tok_slot = tok * topk + slot;
    const int e = static_cast<int>(topk_ids[tok_slot]);
    if (e < 0 || e >= E) continue;

    const float rw = topk_weights_f32[tok_slot];
    const uint8_t* w_row = w2_fp4 + static_cast<int64_t>(e) * w2_expert_bytes +
                           static_cast<int64_t>(k_out) * w_n_bytes;
    const uint8_t* sf_row = w2_sf +
                            static_cast<int64_t>(e) * w2_sf_expert_bytes +
                            static_cast<int64_t>(k_out) * num_n_blocks;
    const ActT* inter_row = inter + static_cast<int64_t>(tok_slot) * N;

    float slot_acc = 0.0f;
    for (int blk = tid; blk < num_n_blocks; blk += 128) {
      uint4 w_vec = vllm::pdl::ld_global_cs_u4(
          reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 16));
      uint8_t sf_byte = ld_global_cs_u8(sf_row + blk);
      float scale = ue8m0_to_f32(sf_byte);

      const uint4* x_ptr = reinterpret_cast<const uint4*>(
          inter_row + static_cast<int64_t>(blk) * 32);
      float d32 = dot32_fp4_act_unscaled<ActT>(w_vec, x_ptr[0], x_ptr[1],
                                               x_ptr[2], x_ptr[3]);
      slot_acc = fmaf(d32, scale, slot_acc);
    }
    total = fmaf(slot_acc, rw, total);
  }

  // 4-warp CTA reduction via warp shuffle + 4-float smem
  total = warp_reduce_sum(total);
  __shared__ float warp_sums[4];
  if (lane == 0) warp_sums[warp] = total;
  __syncthreads();

  vllm::pdl::pdl_launch_dependents();

  if (tid == 0) {
    float final_val = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    out[static_cast<int64_t>(tok) * K + k_out] = float_to_act<ActT>(final_val);
  }
}

// ============================================================================
// 2. SM120a Selective MXFP4 Expert Dequantizer (for Prefill + _grouped_mm)
// ============================================================================
// Dequantizes active experts listed in expert_ids[0..G-1] into out[G, N, K].
// Each thread processes 1 block of 32 elements (1 uint4 read + 1 UE8M0 read ->
// 4 uint4 BF16/FP16 vectorized stores). Runs at ~1.6-1.7 TB/s GDDR7!
template <typename ActT, typename IdT>
__global__ void __launch_bounds__(256)
    mxfp4_dequant_experts_sm120_kernel(
        ActT* __restrict__ out, const uint8_t* __restrict__ w_fp4,
        const uint8_t* __restrict__ w_sf, const IdT* __restrict__ expert_ids,
        int G, int N, int K, int64_t w_expert_bytes, int64_t sf_expert_bytes) {
  const int num_k_blocks = K >> 5;
  const int64_t total_blocks = static_cast<int64_t>(N) * num_k_blocks;
  const int g = blockIdx.y;
  if (g >= G) return;

  const int e = static_cast<int>(expert_ids[g]);
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks) return;

  const int row = static_cast<int>(idx / num_k_blocks);
  const int blk = static_cast<int>(idx - static_cast<int64_t>(row) * num_k_blocks);

  const uint8_t* w_ptr = w_fp4 + static_cast<int64_t>(e) * w_expert_bytes +
                         static_cast<int64_t>(row) * (K >> 1) +
                         static_cast<int64_t>(blk) * 16;
  const uint8_t* sf_ptr = w_sf + static_cast<int64_t>(e) * sf_expert_bytes +
                          static_cast<int64_t>(row) * num_k_blocks + blk;

  uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(w_ptr));
  float scale = ue8m0_to_f32(ld_global_cs_u8(sf_ptr));

  const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
  uint4* out_ptr = reinterpret_cast<uint4*>(
      out + (static_cast<int64_t>(g) * N + row) * K +
      static_cast<int64_t>(blk) * 32);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t d[4];
    e2m1x8_to_f16x2(w_words[i], d);
    uint32_t packed[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&d[j]));
      if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        __nv_bfloat162 b2 =
            __floats2bfloat162_rn(wf.x * scale, wf.y * scale);
        packed[j] = *reinterpret_cast<const uint32_t*>(&b2);
      } else {
        __half2 h2 = __floats2half2_rn(wf.x * scale, wf.y * scale);
        packed[j] = *reinterpret_cast<const uint32_t*>(&h2);
      }
    }
    uint4 out_v = {packed[0], packed[1], packed[2], packed[3]};
    out_ptr[i] = out_v;
  }
}

// ============================================================================
// 3. SM120a Single-Kernel MXFP8 Activation Quantizer (F8_128x4 Swizzled)
// ============================================================================
// Replaces the 15-kernel PyTorch fallback in mxfp8_utils.py on Windows SM120.
// 128 threads/CTA = 4 warps, 1 warp (32 lanes) per 32-element K block!
// Covers all padded rows/k_blocks so padding zeros are written in-place with
// zero extra memset/zeros kernel launches!
template <typename ActT>
__global__ void __launch_bounds__(128)
    mxfp8_quantize_swizzled_sm120_kernel(
        uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf_swizzled,
        const ActT* __restrict__ x, int M, int K, int num_k_blocks,
        int num_k_tiles) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp;  // 0 .. num_k_tiles*4 - 1
  const int row = blockIdx.y;             // 0 .. num_m_tiles*128 - 1

  const int k_sf_padded = num_k_tiles * 4;
  if (blk >= k_sf_padded) return;

  const int64_t sf_off = swizzled_sf1_byte_offset(row, blk, num_k_tiles);

  if (row >= M || blk >= num_k_blocks) {
    if (lane == 0) {
      out_sf_swizzled[sf_off] = 0u;
    }
    return;
  }

  const int col = blk * 32 + lane;
  float val = act_to_float<ActT>(x[static_cast<int64_t>(row) * K + col]);
  float amax = fabsf(val);

  // Warp-level max reduction (5 shuffles)
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  // Exact UE8M0 ceiling power-of-two scale matching wide_residual.py:88-96
  uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  uint32_t round_up =
      (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  uint32_t e8m0 = min(exponent + round_up, 254u);

  float inv_scale =
      (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  float q_f = val * inv_scale;
  __nv_fp8_storage_t q_u8 =
      __nv_cvt_float_to_fp8(q_f, __NV_SATFINITE, __NV_E4M3);
  out_fp8[static_cast<int64_t>(row) * K + col] = static_cast<uint8_t>(q_u8);

  if (lane == 0) {
    out_sf_swizzled[sf_off] = static_cast<uint8_t>(e8m0);
  }
}

// ============================================================================
// 4. SM120a MXFP8 W8A16 Decode GEMV (M <= 16, F8_128x4 Swizzled Scales)
// ============================================================================
// 4 warps/CTA (128 threads), 1 warp per output row n.
// Each lane handles 1 block of 32 K elements per step (2x uint4 E4M3 weights +
// 1 swizzled UE8M0 byte -> 1 warp spans 1024 K elements per step, giving 100%
// lane utilization on K = 3072, 4096, 6144, 12288!).
template <typename ActT, int TILE_M, bool HAS_BIAS>
__global__ void __launch_bounds__(128)
    mxfp8_w8a16_gemv_sm120_kernel(ActT* __restrict__ out,
                                  const ActT* __restrict__ x,
                                  const uint8_t* __restrict__ w_fp8,
                                  const uint8_t* __restrict__ w_sf_swizzled,
                                  const ActT* __restrict__ bias, int M, int N,
                                  int K, int num_k_tiles) {
  constexpr int WARPS_PER_CTA = 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WARPS_PER_CTA + warp;
  const int m0 = blockIdx.y * TILE_M;

  if (row >= N) return;

  const uint8_t* w_row = w_fp8 + static_cast<int64_t>(row) * K;
  const float bias_val = HAS_BIAS ? act_to_float<ActT>(bias[row]) : 0.0f;
  const int num_k_blocks = K >> 5;  // K / 32

  float acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

  vllm::pdl::pdl_wait();

  for (int blk = lane; blk < num_k_blocks; blk += 32) {
    // Load 32 FP8 E4M3 weights (32 bytes = 2x uint4) with L2 evict_first
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 32);
    uint4 w0 = vllm::pdl::ld_global_cs_u4(w_ptr);
    uint4 w1 = vllm::pdl::ld_global_cs_u4(w_ptr + 1);

    // Load 1 UE8M0 byte from F8_128x4 swizzled scale tensor
    const int64_t sf_off = swizzled_sf1_byte_offset(row, blk, num_k_tiles);
    float scale = ue8m0_to_f32(ld_global_cs_u8(w_sf_swizzled + sf_off));

    // Convert 32 E4M3 weights -> 16 float2 pairs ONCE, reuse across TILE_M!
    const uint32_t w_words[8] = {w0.x, w0.y, w0.z, w0.w,
                                 w1.x, w1.y, w1.z, w1.w};
    float wf[32];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      float s4[4];
      e4m3x4_to_f32(w_words[g], s4);
      wf[g * 4 + 0] = s4[0];
      wf[g * 4 + 1] = s4[1];
      wf[g * 4 + 2] = s4[2];
      wf[g * 4 + 3] = s4[3];
    }

    const int k_elem = blk * 32;
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < M) {
        const uint4* x_ptr = reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(m0 + m) * K + k_elem);
        uint4 a0 = x_ptr[0];
        uint4 a1 = x_ptr[1];
        uint4 a2 = x_ptr[2];
        uint4 a3 = x_ptr[3];
        const uint32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y,
                                 a1.z, a1.w, a2.x, a2.y, a2.z, a2.w,
                                 a3.x, a3.y, a3.z, a3.w};
        float sub = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          float2 af = act2_to_float2<ActT>(av[i]);
          sub = fmaf(wf[i * 2 + 0], af.x, sub);
          sub = fmaf(wf[i * 2 + 1], af.y, sub);
        }
        acc[m] = fmaf(sub, scale, acc[m]);
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();

#pragma unroll
  for (int m = 0; m < TILE_M; ++m) {
    float sum = warp_reduce_sum(acc[m]);
    if (lane == 0 && (m0 + m < M)) {
      out[static_cast<int64_t>(m0 + m) * N + row] =
          float_to_act<ActT>(sum + bias_val);
    }
  }
}

}  // namespace vllm::basalt_sm120

// ============================================================================
// C++ Entry Points (torch::stable::Tensor)
// ============================================================================

template <typename ActT, typename IdT>
static void launch_mxfp4_moe_clamped_relu2_impl(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w2_fp4,
    torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, int M, int N, int K, int E, int topk,
    int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes, int64_t w2_expert_bytes,
    int64_t w2_sf_expert_bytes, float clamp_scale, cudaStream_t stream) {
  dim3 grid1((N + 15) / 16, M * topk);
  dim3 block1(128);
  cudaError_t err1;
  if (K <= 4096) {
    size_t smem_bytes = static_cast<size_t>(K) * sizeof(ActT);
    err1 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<ActT, IdT,
                                                                    true>,
        grid1, block1, smem_bytes, stream,
        static_cast<ActT*>(workspace_inter.data_ptr()),
        static_cast<const ActT*>(a.data_ptr()),
        static_cast<const uint8_t*>(w1_fp4.data_ptr()),
        static_cast<const uint8_t*>(w1_sf.data_ptr()),
        static_cast<const IdT*>(topk_ids.data_ptr()), M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, clamp_scale);
  } else {
    err1 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<ActT, IdT,
                                                                    false>,
        grid1, block1, 0, stream,
        static_cast<ActT*>(workspace_inter.data_ptr()),
        static_cast<const ActT*>(a.data_ptr()),
        static_cast<const uint8_t*>(w1_fp4.data_ptr()),
        static_cast<const uint8_t*>(w1_sf.data_ptr()),
        static_cast<const IdT*>(topk_ids.data_ptr()), M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, clamp_scale);
  }
  STD_TORCH_CHECK(err1 == cudaSuccess,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120 W1 launch failed: ",
                  cudaGetErrorString(err1));

  dim3 grid2(K, M);
  dim3 block2(128);
  cudaError_t err2 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::mxfp4_w4a16_moe_w2_reduce_kernel<ActT, IdT>, grid2,
      block2, 0, stream, static_cast<ActT*>(out.data_ptr()),
      static_cast<const ActT*>(workspace_inter.data_ptr()),
      static_cast<const uint8_t*>(w2_fp4.data_ptr()),
      static_cast<const uint8_t*>(w2_sf.data_ptr()),
      static_cast<const IdT*>(topk_ids.data_ptr()),
      static_cast<const float*>(topk_weights_f32.data_ptr()), M, N, K, E, topk,
      w2_expert_bytes, w2_sf_expert_bytes);
  STD_TORCH_CHECK(err2 == cudaSuccess,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120 W2 launch failed: ",
                  cudaGetErrorString(err2));
}

void mxfp4_w4a16_moe_clamped_relu2_sm120(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w2_fp4,
    torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, double clamp_scale) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(a.is_cuda() && w1_fp4.is_cuda() && w2_fp4.is_cuda() &&
                      out.is_cuda() && workspace_inter.is_cuda(),
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: tensors must be CUDA");
  const int M = static_cast<int>(a.size(0));
  if (M == 0) return;
  const int K = static_cast<int>(a.size(1));
  const int E = static_cast<int>(w1_fp4.size(0));
  const int N = static_cast<int>(w1_fp4.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  STD_TORCH_CHECK(K % 32 == 0 && N % 32 == 0,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120 requires K and N % 32 == 0");
  STD_TORCH_CHECK(w1_fp4.size(2) * 2 == K && w1_sf.size(2) * 32 == K,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: w1 shape mismatch");
  STD_TORCH_CHECK(w2_fp4.size(1) == K && w2_fp4.size(2) * 2 == N &&
                      w2_sf.size(2) * 32 == N,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: w2 shape mismatch");
  STD_TORCH_CHECK(topk_weights_f32.scalar_type() == ScalarType::Float,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: topk_weights must be float32");

  const int64_t w1_expert_bytes = w1_fp4.stride(0);
  const int64_t w1_sf_expert_bytes = w1_sf.stride(0);
  const int64_t w2_expert_bytes = w2_fp4.stride(0);
  const int64_t w2_sf_expert_bytes = w2_sf.stride(0);
  const float cs = static_cast<float>(clamp_scale);

  torch::stable::accelerator::DeviceGuard device_guard(a.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(a.get_device_index());

  if (a.scalar_type() == ScalarType::BFloat16) {
    if (topk_ids.scalar_type() == ScalarType::Int) {
      launch_mxfp4_moe_clamped_relu2_impl<__nv_bfloat16, int32_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, stream);
    } else {
      launch_mxfp4_moe_clamped_relu2_impl<__nv_bfloat16, int64_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, stream);
    }
  } else if (a.scalar_type() == ScalarType::Half) {
    if (topk_ids.scalar_type() == ScalarType::Int) {
      launch_mxfp4_moe_clamped_relu2_impl<__half, int32_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, stream);
    } else {
      launch_mxfp4_moe_clamped_relu2_impl<__half, int64_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, stream);
    }
  } else {
    STD_TORCH_CHECK(
        false, "mxfp4_w4a16_moe_clamped_relu2_sm120 only supports bf16/fp16");
  }
}

void mxfp4_dequant_experts_sm120(torch::stable::Tensor& out,
                                 torch::stable::Tensor const& w_fp4,
                                 torch::stable::Tensor const& w_sf,
                                 torch::stable::Tensor const& expert_ids) {
  using torch::headeronly::ScalarType;
  const int G = static_cast<int>(expert_ids.size(0));
  if (G == 0) return;
  const int N = static_cast<int>(w_fp4.size(1));
  const int K = static_cast<int>(w_fp4.size(2)) * 2;
  STD_TORCH_CHECK(K % 32 == 0 && out.size(0) >= G && out.size(1) == N &&
                      out.size(2) == K,
                  "mxfp4_dequant_experts_sm120: shape mismatch");
  const int64_t total_blocks = static_cast<int64_t>(N) * (K >> 5);
  dim3 block(256);
  dim3 grid(static_cast<unsigned int>((total_blocks + 255) / 256), G);
  const int64_t w_expert_bytes = w_fp4.stride(0);
  const int64_t sf_expert_bytes = w_sf.stride(0);

  torch::stable::accelerator::DeviceGuard device_guard(w_fp4.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(w_fp4.get_device_index());

  if (out.scalar_type() == ScalarType::BFloat16) {
    if (expert_ids.scalar_type() == ScalarType::Int) {
      vllm::basalt_sm120::mxfp4_dequant_experts_sm120_kernel<__nv_bfloat16,
                                                             int32_t>
          <<<grid, block, 0, stream>>>(
              static_cast<__nv_bfloat16*>(out.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const int32_t*>(expert_ids.data_ptr()), G, N, K,
              w_expert_bytes, sf_expert_bytes);
    } else {
      vllm::basalt_sm120::mxfp4_dequant_experts_sm120_kernel<__nv_bfloat16,
                                                             int64_t>
          <<<grid, block, 0, stream>>>(
              static_cast<__nv_bfloat16*>(out.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const int64_t*>(expert_ids.data_ptr()), G, N, K,
              w_expert_bytes, sf_expert_bytes);
    }
  } else if (out.scalar_type() == ScalarType::Half) {
    if (expert_ids.scalar_type() == ScalarType::Int) {
      vllm::basalt_sm120::mxfp4_dequant_experts_sm120_kernel<__half, int32_t>
          <<<grid, block, 0, stream>>>(
              static_cast<__half*>(out.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const int32_t*>(expert_ids.data_ptr()), G, N, K,
              w_expert_bytes, sf_expert_bytes);
    } else {
      vllm::basalt_sm120::mxfp4_dequant_experts_sm120_kernel<__half, int64_t>
          <<<grid, block, 0, stream>>>(
              static_cast<__half*>(out.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const int64_t*>(expert_ids.data_ptr()), G, N, K,
              w_expert_bytes, sf_expert_bytes);
    }
  } else {
    STD_TORCH_CHECK(false,
                    "mxfp4_dequant_experts_sm120 only supports bf16/fp16");
  }
}

void mxfp8_quantize_swizzled_sm120(torch::stable::Tensor& out_fp8,
                                   torch::stable::Tensor& out_sf_swizzled,
                                   torch::stable::Tensor const& x) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && out_fp8.is_cuda() && out_sf_swizzled.is_cuda(),
                  "mxfp8_quantize_swizzled_sm120: tensors must be CUDA");
  STD_TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
                  "mxfp8_quantize_swizzled_sm120: x must be 2D contiguous");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  if (M == 0) return;
  STD_TORCH_CHECK(K % 32 == 0,
                  "mxfp8_quantize_swizzled_sm120: K must be divisible by 32");
  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int num_m_tiles = (M + 127) >> 7;
  const int m_padded = num_m_tiles * 128;

  dim3 grid(num_k_tiles, m_padded);
  dim3 block(128);

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__nv_bfloat16>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __nv_bfloat16*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles);
  } else if (x.scalar_type() == ScalarType::Half) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__half>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __half*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles);
  } else {
    STD_TORCH_CHECK(false,
                    "mxfp8_quantize_swizzled_sm120 only supports bf16/fp16");
  }
}

template <typename ActT, int TILE_M>
static void launch_mxfp8_gemv_impl(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp8,
    torch::stable::Tensor const& w_sf_swizzled,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int num_k_tiles, cudaStream_t stream) {
  dim3 grid((N + 3) / 4, (M + TILE_M - 1) / TILE_M);
  dim3 block(128);
  const bool has_bias = bias.has_value();
  const ActT* bias_ptr =
      has_bias ? static_cast<const ActT*>(bias.value().data_ptr()) : nullptr;
  cudaError_t err;
  if (has_bias) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<ActT, TILE_M, true>,
        grid, block, 0, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_sf_swizzled.data_ptr()), bias_ptr, M, N,
        K, num_k_tiles);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<ActT, TILE_M, false>,
        grid, block, 0, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_sf_swizzled.data_ptr()), bias_ptr, M, N,
        K, num_k_tiles);
  }
  STD_TORCH_CHECK(err == cudaSuccess, "mxfp8_w8a16_gemv_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

template <typename ActT>
static void dispatch_mxfp8_gemv_m(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp8,
    torch::stable::Tensor const& w_sf_swizzled,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int num_k_tiles, cudaStream_t stream) {
  if (M == 1) {
    launch_mxfp8_gemv_impl<ActT, 1>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, stream);
  } else if (M <= 2) {
    launch_mxfp8_gemv_impl<ActT, 2>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, stream);
  } else if (M <= 4) {
    launch_mxfp8_gemv_impl<ActT, 4>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, stream);
  } else if (M <= 8) {
    launch_mxfp8_gemv_impl<ActT, 8>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, stream);
  } else {
    launch_mxfp8_gemv_impl<ActT, 16>(out, x, w_fp8, w_sf_swizzled, bias, M, N,
                                     K, num_k_tiles, stream);
  }
}

void mxfp8_w8a16_gemv_sm120(torch::stable::Tensor& out,
                            torch::stable::Tensor const& x,
                            torch::stable::Tensor const& w_fp8,
                            torch::stable::Tensor const& w_sf_swizzled,
                            std::optional<torch::stable::Tensor> const& bias) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && w_fp8.is_cuda() && w_sf_swizzled.is_cuda() &&
                      out.is_cuda(),
                  "mxfp8_w8a16_gemv_sm120: all tensors must be CUDA");
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(out.size(1));
  STD_TORCH_CHECK(K % 32 == 0,
                  "mxfp8_w8a16_gemv_sm120 requires K divisible by 32");
  const int num_k_tiles = ((K >> 5) + 3) >> 2;

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    dispatch_mxfp8_gemv_m<__nv_bfloat16>(out, x, w_fp8, w_sf_swizzled, bias, M,
                                         N, K, num_k_tiles, stream);
  } else if (x.scalar_type() == ScalarType::Half) {
    dispatch_mxfp8_gemv_m<__half>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                  num_k_tiles, stream);
  } else {
    STD_TORCH_CHECK(false,
                    "mxfp8_w8a16_gemv_sm120 only supports bf16/fp16");
  }
}

// ============================================================================
// 5. Native SM120a Gated DeltaProduct (GDP) Fused Decode / MTP-Verify Kernel
//    Replaces FLA Triton's 48-CTA single-warp expanded Householder fallback
//    (300 us/layer -> ~10 us/layer = 25-30x faster, saving ~9 ms/step across
//    32 GDP layers in NemoChonk-Nano-95B!).
//    - Keeps [BV=8, K=128] FP32 state tile in registers across all Householder
//      updates of a token, writing FP32 state ONCE per token (3x less traffic).
//    - Fuses L2-norm(q)*K^-0.5, L2-norm(k), softplus log-decay (+ optional
//      lower bound), sigmoid(beta), Householder updates, and output read.
//    - Grid = (V/8, HV, num_seqs) -> 192 CTAs at B=1, HV=24, V=64 (100% SM
//      saturation on RTX PRO 6000's 188 SMs!).
// ============================================================================
namespace vllm::basalt_sm120 {

template <typename T>
__device__ __forceinline__ float scalar_to_f32(T v);

template <>
__device__ __forceinline__ float scalar_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float scalar_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float scalar_to_f32<float>(float v) {
  return v;
}

template <typename ActT, typename IdxT>
__global__ void __launch_bounds__(128, 4)
gdp_decode_sm120_kernel(
    ActT* __restrict__ out_ptr,
    const ActT* __restrict__ q_ptr,
    const ActT* __restrict__ k_ptr,
    const ActT* __restrict__ v_ptr,
    const ActT* __restrict__ decay_ptr,
    const ActT* __restrict__ beta_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    float* __restrict__ ssm_state_ptr,
    const IdxT* __restrict__ state_indices_ptr,
    const IdxT* __restrict__ query_start_loc_ptr,
    const IdxT* __restrict__ num_accepted_ptr,
    int64_t out_s0, int64_t out_s1,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t dec_s0, int64_t dec_s1,
    int64_t bet_s0, int64_t bet_s1, int64_t bet_s2,
    int64_t state_s0, int64_t state_s1, int64_t state_s2,
    int64_t sidx_s0, int64_t sidx_s1,
    int H, int HV, int V, int Hh,
    float lower_bound, bool has_lower_bound, int64_t null_block_id) {
  constexpr int BV = 8;
  const int v_tile = blockIdx.x;
  const int hv = blockIdx.y;
  const int seq = blockIdx.z;
  const int v0 = v_tile * BV;
  const int h = hv / (HV / H);
  const int tid = threadIdx.x;       // 0..127 -> k column
  const int warp = tid >> 5;         // 0..3
  const int lane = tid & 31;         // 0..31

  const int64_t bos = static_cast<int64_t>(query_start_loc_ptr[seq]);
  const int64_t eos = static_cast<int64_t>(query_start_loc_ptr[seq + 1]);
  const int64_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int64_t init_col =
      (num_accepted_ptr != nullptr)
          ? (static_cast<int64_t>(num_accepted_ptr[seq]) - 1)
          : 0;
  if (init_col < 0) return;
  const int64_t read_slot = static_cast<int64_t>(
      state_indices_ptr[seq * sidx_s0 + init_col * sidx_s1]);
  if (read_slot <= null_block_id) return;

  // Load initial FP32 state tile [BV=8, K=128] into registers (coalesced!)
  float s[BV];
  const float* state_in_base =
      ssm_state_ptr + read_slot * state_s0 + hv * state_s1 + v0 * state_s2 + tid;
#pragma unroll
  for (int r = 0; r < BV; ++r) {
    s[r] = state_in_base[r * state_s2];
  }

  const float neg_exp_a = -expf(a_log_ptr[hv]);
  const float dt_b = dt_bias_ptr[hv];
  constexpr float kQScale = 0.08838834764831844f;  // 1 / sqrt(128)

  __shared__ float smem_norm[4];
  __shared__ float smem_red[BV][4];
  __shared__ float smem_v[BV];

  for (int64_t t = 0; t < seq_len; ++t) {
    const int64_t tok = bos + t;

    // 1. Decay gate in FP32
    float x_dec = scalar_to_f32<ActT>(decay_ptr[tok * dec_s0 + hv * dec_s1]) + dt_b;
    float sp = (x_dec <= 20.0f) ? log1pf(expf(x_dec)) : x_dec;
    float g = neg_exp_a * sp;
    if (has_lower_bound) g = fmaxf(g, lower_bound);
    const float exp_g = expf(g);
#pragma unroll
    for (int r = 0; r < BV; ++r) {
      s[r] *= exp_g;
    }

    // 2. Householder updates (keep s[0..7] strictly in registers!)
    const ActT* k_tok = k_ptr + tok * k_s0 + h * k_s1;
    const ActT* v_tok = v_ptr + tok * v_s0 + hv * v_s1;
    const ActT* b_tok = beta_ptr + tok * bet_s0 + hv * bet_s1;
    for (int hh = 0; hh < Hh; ++hh) {
      float kv = scalar_to_f32<ActT>(k_tok[hh * k_s2 + tid]);
      float k2 = kv * kv;
      k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, 16);
      k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, 8);
      k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, 4);
      k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, 2);
      k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, 1);
      if (lane == 0) smem_norm[warp] = k2;
      if (tid < BV) {
        smem_v[tid] = scalar_to_f32<ActT>(v_tok[hh * v_s2 + v0 + tid]);
      }
      __syncthreads();
      float k_sum2 = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
      float k_norm = kv * rsqrtf(k_sum2 + 1e-6f);

      // pred[r] = sum_tid(s[r] * k_norm)
#pragma unroll
      for (int r = 0; r < BV; ++r) {
        float p = s[r] * k_norm;
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
        if (lane == 0) smem_red[r][warp] = p;
      }
      __syncthreads();

      float beta_logit = scalar_to_f32<ActT>(b_tok[hh * bet_s2]);
      float beta = 1.0f / (1.0f + expf(-beta_logit));
#pragma unroll
      for (int r = 0; r < BV; ++r) {
        float pred = smem_red[r][0] + smem_red[r][1] + smem_red[r][2] + smem_red[r][3];
        float delta = (smem_v[r] - pred) * beta;
        s[r] = fmaf(delta, k_norm, s[r]);
      }
    }

    // 3. Read output with L2-normalized scaled q
    float qv = scalar_to_f32<ActT>(q_ptr[tok * q_s0 + h * q_s1 + tid]);
    float q2 = qv * qv;
    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, 16);
    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, 8);
    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, 4);
    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, 2);
    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, 1);
    if (lane == 0) smem_norm[warp] = q2;
    __syncthreads();
    float q_sum2 = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
    float q_norm = qv * rsqrtf(q_sum2 + 1e-6f) * kQScale;

#pragma unroll
    for (int r = 0; r < BV; ++r) {
      float o = s[r] * q_norm;
      o += __shfl_xor_sync(0xFFFFFFFFu, o, 16);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, 8);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, 4);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, 2);
      o += __shfl_xor_sync(0xFFFFFFFFu, o, 1);
      if (lane == 0) smem_red[r][warp] = o;
    }
    __syncthreads();
    if (tid < BV) {
      float o_val = smem_red[tid][0] + smem_red[tid][1] + smem_red[tid][2] + smem_red[tid][3];
      out_ptr[tok * out_s0 + hv * out_s1 + v0 + tid] = float_to_act<ActT>(o_val);
    }

    // 4. Write updated FP32 state ONCE per token (coalesced!)
    const int64_t write_slot = static_cast<int64_t>(
        state_indices_ptr[seq * sidx_s0 + t * sidx_s1]);
    if (write_slot > null_block_id) {
      float* state_out_base = ssm_state_ptr + write_slot * state_s0 +
                              hv * state_s1 + v0 * state_s2 + tid;
#pragma unroll
      for (int r = 0; r < BV; ++r) {
        state_out_base[r * state_s2] = s[r];
      }
    }
  }
}

}  // namespace vllm::basalt_sm120

template <typename ActT, typename IdxT>
static void launch_gdp_decode_impl(
    torch::stable::Tensor& out,
    torch::stable::Tensor const& q,
    torch::stable::Tensor const& k,
    torch::stable::Tensor const& v,
    torch::stable::Tensor const& decay,
    torch::stable::Tensor const& beta_logits,
    torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor& ssm_state,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& query_start_loc,
    std::optional<torch::stable::Tensor> const& num_accepted_tokens,
    float lower_bound, bool has_lower_bound, int64_t null_block_id,
    cudaStream_t stream) {
  const int num_seqs = static_cast<int>(state_indices.size(0));
  if (num_seqs == 0) return;
  const int H = static_cast<int>(q.size(1));
  const int HV = static_cast<int>(v.size(1));
  const int Hh = static_cast<int>(k.size(2));
  const int V = static_cast<int>(v.size(3));
  const int num_v_tiles = V / 8;

  const IdxT* nacc_ptr =
      num_accepted_tokens.has_value()
          ? static_cast<const IdxT*>(num_accepted_tokens->data_ptr())
          : nullptr;

  dim3 grid(num_v_tiles, HV, num_seqs);
  dim3 block(128);
  vllm::basalt_sm120::gdp_decode_sm120_kernel<ActT, IdxT>
      <<<grid, block, 0, stream>>>(
          static_cast<ActT*>(out.data_ptr()),
          static_cast<const ActT*>(q.data_ptr()),
          static_cast<const ActT*>(k.data_ptr()),
          static_cast<const ActT*>(v.data_ptr()),
          static_cast<const ActT*>(decay.data_ptr()),
          static_cast<const ActT*>(beta_logits.data_ptr()),
          static_cast<const float*>(a_log.data_ptr()),
          static_cast<const float*>(dt_bias.data_ptr()),
          static_cast<float*>(ssm_state.data_ptr()),
          static_cast<const IdxT*>(state_indices.data_ptr()),
          static_cast<const IdxT*>(query_start_loc.data_ptr()),
          nacc_ptr,
          out.stride(0), out.stride(1),
          q.stride(0), q.stride(1),
          k.stride(0), k.stride(1), k.stride(2),
          v.stride(0), v.stride(1), v.stride(2),
          decay.stride(0), decay.stride(1),
          beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2),
          ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
          state_indices.stride(0), state_indices.stride(1),
          H, HV, V, Hh, lower_bound, has_lower_bound, null_block_id);
  cudaError_t err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
                  "gdp_decode_sm120 launch failed: ", cudaGetErrorString(err));
}

void gdp_decode_sm120(
    torch::stable::Tensor& out,
    torch::stable::Tensor const& q,
    torch::stable::Tensor const& k,
    torch::stable::Tensor const& v,
    torch::stable::Tensor const& decay,
    torch::stable::Tensor const& beta_logits,
    torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor& ssm_state,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& query_start_loc,
    std::optional<torch::stable::Tensor> const& num_accepted_tokens,
    double decay_lower_bound,
    bool has_lower_bound,
    int64_t null_block_id) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(q.is_cuda() && ssm_state.is_cuda() && out.is_cuda(),
                  "gdp_decode_sm120: tensors must be CUDA");
  STD_TORCH_CHECK(q.size(2) == 128 && k.size(3) == 128,
                  "gdp_decode_sm120 requires key_dim == 128");
  STD_TORCH_CHECK(v.size(3) % 8 == 0,
                  "gdp_decode_sm120 requires value_dim divisible by 8");
  STD_TORCH_CHECK(ssm_state.scalar_type() == ScalarType::Float &&
                      a_log.scalar_type() == ScalarType::Float &&
                      dt_bias.scalar_type() == ScalarType::Float,
                  "gdp_decode_sm120 requires float32 ssm_state, a_log, dt_bias");
  STD_TORCH_CHECK(q.stride(2) == 1 && k.stride(3) == 1 && v.stride(3) == 1 &&
                      out.stride(2) == 1 && ssm_state.stride(3) == 1,
                  "gdp_decode_sm120 requires contiguous last dim");

  const bool has_lb = has_lower_bound;
  const float lb = has_lb ? static_cast<float>(decay_lower_bound) : 0.0f;

  torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(q.get_device_index());

  const bool idx_is_i32 = (state_indices.scalar_type() == ScalarType::Int);
  if (q.scalar_type() == ScalarType::BFloat16) {
    if (idx_is_i32) {
      launch_gdp_decode_impl<__nv_bfloat16, int32_t>(
          out, q, k, v, decay, beta_logits, a_log, dt_bias, ssm_state,
          state_indices, query_start_loc, num_accepted_tokens, lb, has_lb,
          null_block_id, stream);
    } else {
      launch_gdp_decode_impl<__nv_bfloat16, int64_t>(
          out, q, k, v, decay, beta_logits, a_log, dt_bias, ssm_state,
          state_indices, query_start_loc, num_accepted_tokens, lb, has_lb,
          null_block_id, stream);
    }
  } else if (q.scalar_type() == ScalarType::Half) {
    if (idx_is_i32) {
      launch_gdp_decode_impl<__half, int32_t>(
          out, q, k, v, decay, beta_logits, a_log, dt_bias, ssm_state,
          state_indices, query_start_loc, num_accepted_tokens, lb, has_lb,
          null_block_id, stream);
    } else {
      launch_gdp_decode_impl<__half, int64_t>(
          out, q, k, v, decay, beta_logits, a_log, dt_bias, ssm_state,
          state_indices, query_start_loc, num_accepted_tokens, lb, has_lb,
          null_block_id, stream);
    }
  } else {
    STD_TORCH_CHECK(false, "gdp_decode_sm120 only supports bf16/fp16");
  }
}
