/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native Blackwell SM120a MXFP4, MXFP8, GDP, Indexer, and SparseMQA kernels
 * for Mistral Large 5 (NemoChonk-Nano-95B-A7B-Preview) and general block-32 MX
 * models:
 *
 *  1. mxfp4_w4a16_moe_clamped_relu2_sm120:
 *       - M==1: 2 PDL-chained zero-atomic decode kernels (W1+clamped_relu2 -> W2+reduce).
 *       - M>=2 (MTP verify / batched decode): Expert-deduplicated grouped W1/W2
 *         kernels (in-SMEM bitonic sort -> unique-expert W1 -> unique-expert W2 ->
 *         f32_to_act), streaming each shared expert's weights ONCE from GDDR7
 *         across all tokens that select it (100% CUDA-graph safe, zero host sync).
 *  2. mxfp4_dequant_experts_sm120:
 *       High-bandwidth (~1.7 TB/s) selective MXFP4 -> BF16/FP16 expert weight
 *       dequantizer for prefill (M > 32) paired with SM120 BF16 Tensor Core
 *       torch._grouped_mm.
 *  3. mxfp8_quantize_swizzled_sm120:
 *       Single-kernel BF16/FP16 -> MXFP8 E4M3 + F8_128x4 swizzled UE8M0
 *       quantizer (replaces the 15-kernel PyTorch fallback on Windows SM120).
 *  4. mxfp8_w8a16_gemv_sm120:
 *       Native SM120a MXFP8 W8A16 decode GEMV directly over [N, K] E4M3
 *       weights + F8_128x4 swizzled UE8M0 scales using cvt.rn.f16x2.e4m3x2,
 *       SMEM-staged x (zero redundant L1/L2 loads across 4 warps), low-register
 *       streaming unpack, and optional fused ML5 clamped_relu2 epilogue.
 *  5. gdp_decode_sm120 + rmsnorm_gated_silu_sm120:
 *       PDL-chained native SM120a Gated DeltaProduct fused decode kernel and
 *       zero-SMEM warp-level RMSNormGated(group_size=64, silu, post-gate).
 *  6. fp8_paged_mqa_logits_sm120:
 *       Native SM120a CUDA H=4, D=128 FP8 paged MQA indexer (eliminates 4x
 *       Triton H_PAD=16 padding and coalesces full 64-token pages per CTA).
 *  7. sparse_mqa_fp8_decode_sm120:
 *       Native SM120a CUDA fp8_ds_mla (528B/row, D=256) split-K SparseMQA
 *       decode kernel sharing each KV row across all 16 MQA heads via SMEM.
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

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

// Load 8 bytes (uint2) with L2 streaming hint (evict_first).
__device__ __forceinline__ uint2 ld_global_cs_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint2 val;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(val.x), "=r"(val.y)
               : "l"(ptr));
  return val;
#else
  return *ptr;
#endif
}

// Fast PTX tanh approximation (~5e-7 error, exact after BF16 7-bit mantissa rounding).
__device__ __forceinline__ float tanh_approx_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

// Fast exact-after-BF16/FP16-rounding ML5 clamped squared-ReLU.
// Preserves NaN propagation while skipping tanh for val <= 0 and saturated positives.
template <typename ActT>
__device__ __forceinline__ float apply_clamped_relu2_act_fast(
    float val, float clamp_scale, float inv_clamp_scale) {
  if (val <= 0.0f) return 0.0f;
  float c;
  if (clamp_scale > 0.0f) {
    c = (val >= 10.0f * clamp_scale)
            ? clamp_scale
            : (clamp_scale * tanh_approx_f32(val * inv_clamp_scale));
  } else {
    c = val;
  }
  float c_rnd = act_to_float<ActT>(float_to_act<ActT>(c));
  return act_to_float<ActT>(float_to_act<ActT>(c_rnd * c_rnd));
}

// Quantize 8 float values per thread across a 4-lane sub-warp (4x8 = 32-elem MX block)
// to packed MXFP8 E4M3FN (uint2 = 8 bytes) and a shared UE8M0 scale byte.
__device__ __forceinline__ uint2 quant8_4lane_mxfp8(const float vals[8],
                                                    uint8_t& out_e8m0,
                                                    uint32_t sub_mask) {
  float a01 = fmaxf(fabsf(vals[0]), fabsf(vals[1]));
  float a23 = fmaxf(fabsf(vals[2]), fabsf(vals[3]));
  float a45 = fmaxf(fabsf(vals[4]), fabsf(vals[5]));
  float a67 = fmaxf(fabsf(vals[6]), fabsf(vals[7]));
  float amax = fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

  uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  uint32_t round_up =
      (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  uint32_t e8m0 = min(exponent + round_up, 254u);
  float inv_scale =
      (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

  __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
      make_float2(vals[0] * inv_scale, vals[1] * inv_scale), __NV_SATFINITE,
      __NV_E4M3);
  __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
      make_float2(vals[2] * inv_scale, vals[3] * inv_scale), __NV_SATFINITE,
      __NV_E4M3);
  __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(
      make_float2(vals[4] * inv_scale, vals[5] * inv_scale), __NV_SATFINITE,
      __NV_E4M3);
  __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(
      make_float2(vals[6] * inv_scale, vals[7] * inv_scale), __NV_SATFINITE,
      __NV_E4M3);

  out_e8m0 = static_cast<uint8_t>(e8m0);
  uint2 packed;
  packed.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  packed.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
  return packed;
}

// Exact ML5 tanh-clamped squared-ReLU with BF16/FP16 rounding point.
template <typename ActT>
__device__ __forceinline__ ActT apply_clamped_relu2_act(float acc,
                                                        float clamp_scale) {
  float res;
  if (clamp_scale > 0.0f) {
    float c = clamp_scale * tanhf(acc / clamp_scale);
    float c_rnd = act_to_float<ActT>(float_to_act<ActT>(c));
    res = (c_rnd > 0.0f) ? (c_rnd * c_rnd) : 0.0f;
  } else {
    float c_rnd = act_to_float<ActT>(float_to_act<ActT>(acc));
    res = (c_rnd > 0.0f) ? (c_rnd * c_rnd) : 0.0f;
  }
  return float_to_act<ActT>(res);
}

// Dot 32 packed E2M1 weights (1x uint4 = 16 bytes) against 32 activation
// elements (4x uint4 = 64 bytes), returning unscaled FP32 dot product.
template <typename ActT>
__device__ __forceinline__ float dot32_fp4_act_unscaled(
    const uint4& w_vec, const uint4& a0, const uint4& a1, const uint4& a2,
    const uint4& a3) {
  float acc = 0.0f;
  uint32_t d[4];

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
// 1A. SM120a MXFP4 W4A16 Non-Gated MoE Decode (M == 1 Zero-Atomic Path)
// ============================================================================
template <typename ActT, typename IdT, bool USE_SMEM_A, bool SWIZZLED_SF>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w1_clamped_relu2_kernel(
        ActT* __restrict__ inter, const ActT* __restrict__ a,
        const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf,
        const IdT* __restrict__ topk_ids, int M, int N, int K, int E, int topk,
        int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes,
        int num_k_tiles, float clamp_scale) {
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
  const uint8_t* sf_expert =
      w1_sf + static_cast<int64_t>(e) * w1_sf_expert_bytes;
  const uint8_t* sf_row = sf_expert + static_cast<int64_t>(n) * num_k_blocks;

  float acc = 0.0f;
  for (int blk = sublane; blk < num_k_blocks; blk += 8) {
    uint4 w_vec = vllm::pdl::ld_global_cs_u4(
        reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 16));
    uint8_t sf_byte;
    if constexpr (SWIZZLED_SF) {
      sf_byte = ld_global_cs_u8(
          sf_expert + swizzled_sf1_byte_offset(n, blk, num_k_tiles));
    } else {
      sf_byte = ld_global_cs_u8(sf_row + blk);
    }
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

  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  vllm::pdl::pdl_launch_dependents();

  if (sublane == 0) {
    inter[static_cast<int64_t>(tok_slot) * N + n] =
        apply_clamped_relu2_act<ActT>(acc, clamp_scale);
  }
}

template <typename ActT, typename IdT, bool SWIZZLED_SF>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w2_reduce_kernel(
        ActT* __restrict__ out, const ActT* __restrict__ inter,
        const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf,
        const IdT* __restrict__ topk_ids,
        const float* __restrict__ topk_weights_f32, int M, int N, int K, int E,
        int topk, int64_t w2_expert_bytes, int64_t w2_sf_expert_bytes,
        int num_n_tiles) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_out = blockIdx.x;
  const int tok = blockIdx.y;

  if (k_out >= K || tok >= M) return;

  const int num_n_blocks = N >> 5;  // N / 32
  const int w_n_bytes = N >> 1;

  float total = 0.0f;

  vllm::pdl::pdl_wait();

  for (int slot = 0; slot < topk; ++slot) {
    const int tok_slot = tok * topk + slot;
    const int e = static_cast<int>(topk_ids[tok_slot]);
    if (e < 0 || e >= E) continue;

    const float rw = topk_weights_f32[tok_slot];
    const uint8_t* w_row = w2_fp4 + static_cast<int64_t>(e) * w2_expert_bytes +
                           static_cast<int64_t>(k_out) * w_n_bytes;
    const uint8_t* sf_expert =
        w2_sf + static_cast<int64_t>(e) * w2_sf_expert_bytes;
    const uint8_t* sf_row =
        sf_expert + static_cast<int64_t>(k_out) * num_n_blocks;
    const ActT* inter_row = inter + static_cast<int64_t>(tok_slot) * N;

    float slot_acc = 0.0f;
    for (int blk = tid; blk < num_n_blocks; blk += 128) {
      uint4 w_vec = vllm::pdl::ld_global_cs_u4(
          reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 16));
      uint8_t sf_byte;
      if constexpr (SWIZZLED_SF) {
        sf_byte = ld_global_cs_u8(
            sf_expert + swizzled_sf1_byte_offset(k_out, blk, num_n_tiles));
      } else {
        sf_byte = ld_global_cs_u8(sf_row + blk);
      }
      float scale = ue8m0_to_f32(sf_byte);

      const uint4* x_ptr = reinterpret_cast<const uint4*>(
          inter_row + static_cast<int64_t>(blk) * 32);
      float d32 = dot32_fp4_act_unscaled<ActT>(w_vec, x_ptr[0], x_ptr[1],
                                               x_ptr[2], x_ptr[3]);
      slot_acc = fmaf(d32, scale, slot_acc);
    }
    total = fmaf(slot_acc, rw, total);
  }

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
// 1B. SM120a Expert-Deduplicated Grouped MXFP4 MoE (M >= 2, S = M*topk <= 512)
//     Streams each unique active expert's W1 & W2 ONCE from GDDR7 across all
//     tokens that select it. 100% CUDA-graph capture-safe (zero host sync!).
// ============================================================================
template <typename IdT>
__global__ void __launch_bounds__(128)
    mxfp4_moe_group_experts_kernel(int32_t* __restrict__ meta_i32,
                                   float* __restrict__ out_f32,
                                   const IdT* __restrict__ topk_ids, int S,
                                   int P, int E, int MK) {
  const int tid = threadIdx.x;
  __shared__ uint32_t smem_keys[512];

  vllm::pdl::pdl_wait();

  // Zero out_f32 in parallel with expert grouping (saves a memset launch!)
  for (int idx = tid; idx < MK; idx += 128) {
    out_f32[idx] = 0.0f;
  }

  for (int idx = tid; idx < P; idx += 128) {
    uint32_t key = 0xFFFFFFFFu;
    if (idx < S) {
      int e = static_cast<int>(topk_ids[idx]);
      if (e >= 0 && e < E) {
        key = (static_cast<uint32_t>(e) << 12) | static_cast<uint32_t>(idx);
      }
    }
    smem_keys[idx] = key;
  }
  __syncthreads();

  // Parallel bitonic sort in shared memory (P <= 512)
  for (int k = 2; k <= P; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < P; i += 128) {
        int ixj = i ^ j;
        if (ixj > i) {
          uint32_t a = smem_keys[i];
          uint32_t b = smem_keys[ixj];
          bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            smem_keys[i] = b;
            smem_keys[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int32_t* uniq_experts = meta_i32 + 1;
    int32_t* slot_offsets = meta_i32 + 1 + S;
    int32_t* packed_slots = meta_i32 + 2 + 2 * S;

    int u = 0;
    int out_pos = 0;
    int prev_e = -1;
    for (int i = 0; i < S; ++i) {
      uint32_t key = smem_keys[i];
      if (key == 0xFFFFFFFFu) break;
      int e = static_cast<int>(key >> 12);
      int slot = static_cast<int>(key & 0xFFFu);
      if (e != prev_e) {
        uniq_experts[u] = e;
        slot_offsets[u] = out_pos;
        prev_e = e;
        ++u;
      }
      packed_slots[out_pos++] = slot;
    }
    slot_offsets[u] = out_pos;
    meta_i32[0] = u;
  }

  __syncthreads();
  vllm::pdl::pdl_launch_dependents();
}

// Grouped W1 + Clamped ReLU2: loads each unique expert's W1 ONCE for up to 4
// tokens per micro-batch (single pass for M <= 4!).
template <typename ActT, bool SWIZZLED_SF>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w1_grouped_kernel(
        ActT* __restrict__ inter, const ActT* __restrict__ a,
        const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sf,
        const int32_t* __restrict__ meta_i32, int S, int N, int K, int topk,
        int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes,
        int num_k_tiles, float clamp_scale) {
  constexpr int ROWS_PER_CTA = 16;  // 128 / 8
  const int tid = threadIdx.x;
  const int row_in_cta = tid >> 3;
  const int sublane = tid & 7;
  const int n = blockIdx.x * ROWS_PER_CTA + row_in_cta;
  const int u = blockIdx.y;

  vllm::pdl::pdl_wait();

  const int uniq_count = meta_i32[0];
  if (u >= uniq_count) return;

  const int32_t* uniq_experts = meta_i32 + 1;
  const int32_t* slot_offsets = meta_i32 + 1 + S;
  const int32_t* packed_slots = meta_i32 + 2 + 2 * S;

  const int e = uniq_experts[u];
  const int s_beg = slot_offsets[u];
  const int s_end = slot_offsets[u + 1];

  const int num_k_blocks = K >> 5;
  const int w_k_bytes = K >> 1;
  const int k_u4 = (K * static_cast<int>(sizeof(ActT))) >> 4;

  const uint8_t* w_row = w1_fp4 + static_cast<int64_t>(e) * w1_expert_bytes +
                         static_cast<int64_t>(n) * w_k_bytes;
  const uint8_t* sf_expert =
      w1_sf + static_cast<int64_t>(e) * w1_sf_expert_bytes;
  const uint8_t* sf_row = sf_expert + static_cast<int64_t>(n) * num_k_blocks;

  extern __shared__ uint4 smem_a_grp[];  // 4 * k_u4 uint4s

  for (int b = s_beg; b < s_end; b += 4) {
    const int c = min(4, s_end - b);
    const int s0 = packed_slots[b + 0];
    const int s1 = (c > 1) ? packed_slots[b + 1] : 0;
    const int s2 = (c > 2) ? packed_slots[b + 2] : 0;
    const int s3 = (c > 3) ? packed_slots[b + 3] : 0;

    // Cooperatively stage c activation rows into SMEM (all 128 threads)
    {
      const uint4* a0_u4 = reinterpret_cast<const uint4*>(
          a + static_cast<int64_t>(s0 / topk) * K);
      for (int idx = tid; idx < k_u4; idx += 128) smem_a_grp[idx] = a0_u4[idx];
      if (c > 1) {
        const uint4* a1_u4 = reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(s1 / topk) * K);
        uint4* dst1 = smem_a_grp + k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) dst1[idx] = a1_u4[idx];
      }
      if (c > 2) {
        const uint4* a2_u4 = reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(s2 / topk) * K);
        uint4* dst2 = smem_a_grp + 2 * k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) dst2[idx] = a2_u4[idx];
      }
      if (c > 3) {
        const uint4* a3_u4 = reinterpret_cast<const uint4*>(
            a + static_cast<int64_t>(s3 / topk) * K);
        uint4* dst3 = smem_a_grp + 3 * k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) dst3[idx] = a3_u4[idx];
      }
    }
    __syncthreads();

    if (n < N) {
      if (c == 1) {
        // Fast path for the ~90% single-token experts at M=4, E=512:
        // dual independent accumulators break the 4-deep FMA latency chain.
        float acc0 = 0.0f;
        for (int blk = sublane; blk < num_k_blocks; blk += 8) {
          uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
              w_row + static_cast<int64_t>(blk) * 16));
          uint8_t sf_byte;
          if constexpr (SWIZZLED_SF) {
            sf_byte = ld_global_cs_u8(
                sf_expert + swizzled_sf1_byte_offset(n, blk, num_k_tiles));
          } else {
            sf_byte = ld_global_cs_u8(sf_row + blk);
          }
          float scale = ue8m0_to_f32(sf_byte);
          const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
          const int off = blk * 4;
          float da = 0.0f, db = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            uint32_t d[4];
            e2m1x8_to_f16x2(w_words[g], d);
            float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
            float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
            float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
            float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
            uint4 av = smem_a_grp[off + g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            da = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, da));
            db = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, db));
            da = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, da));
            db = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, db));
          }
          acc0 = fmaf(da + db, scale, acc0);
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        if (sublane == 0)
          inter[static_cast<int64_t>(s0) * N + n] =
              apply_clamped_relu2_act<ActT>(acc0, clamp_scale);
      } else if (c == 2) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int blk = sublane; blk < num_k_blocks; blk += 8) {
          uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
              w_row + static_cast<int64_t>(blk) * 16));
          uint8_t sf_byte;
          if constexpr (SWIZZLED_SF) {
            sf_byte = ld_global_cs_u8(
                sf_expert + swizzled_sf1_byte_offset(n, blk, num_k_tiles));
          } else {
            sf_byte = ld_global_cs_u8(sf_row + blk);
          }
          float scale = ue8m0_to_f32(sf_byte);
          const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
          const int off = blk * 4;
          float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            uint32_t d[4];
            e2m1x8_to_f16x2(w_words[g], d);
            float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
            float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
            float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
            float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
            {
              uint4 av = smem_a_grp[off + g];
              float2 f0 = act2_to_float2<ActT>(av.x);
              float2 f1 = act2_to_float2<ActT>(av.y);
              float2 f2 = act2_to_float2<ActT>(av.z);
              float2 f3 = act2_to_float2<ActT>(av.w);
              d0a = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d0a));
              d0b = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d0b));
              d0a = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d0a));
              d0b = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d0b));
            }
            {
              uint4 av = smem_a_grp[k_u4 + off + g];
              float2 f0 = act2_to_float2<ActT>(av.x);
              float2 f1 = act2_to_float2<ActT>(av.y);
              float2 f2 = act2_to_float2<ActT>(av.z);
              float2 f3 = act2_to_float2<ActT>(av.w);
              d1a = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d1a));
              d1b = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d1b));
              d1a = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d1a));
              d1b = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d1b));
            }
          }
          acc0 = fmaf(d0a + d0b, scale, acc0);
          acc1 = fmaf(d1a + d1b, scale, acc1);
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (sublane == 0) {
          inter[static_cast<int64_t>(s0) * N + n] =
              apply_clamped_relu2_act<ActT>(acc0, clamp_scale);
          inter[static_cast<int64_t>(s1) * N + n] =
              apply_clamped_relu2_act<ActT>(acc1, clamp_scale);
        }
      } else {
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      for (int blk = sublane; blk < num_k_blocks; blk += 8) {
        uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
            w_row + static_cast<int64_t>(blk) * 16));
        uint8_t sf_byte;
        if constexpr (SWIZZLED_SF) {
          sf_byte = ld_global_cs_u8(
              sf_expert + swizzled_sf1_byte_offset(n, blk, num_k_tiles));
        } else {
          sf_byte = ld_global_cs_u8(sf_row + blk);
        }
        float scale = ue8m0_to_f32(sf_byte);
        const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        const int off = blk * 4;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t d[4];
          e2m1x8_to_f16x2(w_words[g], d);
          float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
          float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
          float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
          float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
          {
            uint4 av = smem_a_grp[off + g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d0 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d0));
            d0 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d0));
            d0 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d0));
            d0 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d0));
          }
          if (c > 1) {
            uint4 av = smem_a_grp[k_u4 + off + g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d1 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d1));
            d1 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d1));
            d1 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d1));
            d1 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d1));
          }
          if (c > 2) {
            uint4 av = smem_a_grp[2 * k_u4 + off + g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d2 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d2));
            d2 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d2));
            d2 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d2));
            d2 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d2));
          }
          if (c > 3) {
            uint4 av = smem_a_grp[3 * k_u4 + off + g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d3 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d3));
            d3 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d3));
            d3 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d3));
            d3 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d3));
          }
        }
        acc0 = fmaf(d0, scale, acc0);
        if (c > 1) acc1 = fmaf(d1, scale, acc1);
        if (c > 2) acc2 = fmaf(d2, scale, acc2);
        if (c > 3) acc3 = fmaf(d3, scale, acc3);
      }

      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
      if (sublane == 0)
        inter[static_cast<int64_t>(s0) * N + n] =
            apply_clamped_relu2_act<ActT>(acc0, clamp_scale);
      if (c > 1) {
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (sublane == 0)
          inter[static_cast<int64_t>(s1) * N + n] =
              apply_clamped_relu2_act<ActT>(acc1, clamp_scale);
      }
      if (c > 2) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 4);
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1);
        if (sublane == 0)
          inter[static_cast<int64_t>(s2) * N + n] =
              apply_clamped_relu2_act<ActT>(acc2, clamp_scale);
      }
      if (c > 3) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 4);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1);
        if (sublane == 0)
          inter[static_cast<int64_t>(s3) * N + n] =
              apply_clamped_relu2_act<ActT>(acc3, clamp_scale);
      }
      }
    }
    if (b + 4 < s_end) {
      __syncthreads();
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

// Grouped W2 + Weighted Atomic Reduce into out_f32[M, K]: loads each unique
// expert's W2 ONCE across all tokens that hit it, with specialized c==1 dual-acc
// fast path (zero register spill).
template <typename ActT, bool SWIZZLED_SF, int K_PER_CTA = 1>
__global__ void __launch_bounds__(128)
    mxfp4_w4a16_moe_w2_grouped_kernel(
        float* __restrict__ out_f32, const ActT* __restrict__ inter,
        const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf,
        const float* __restrict__ topk_weights_f32,
        const int32_t* __restrict__ meta_i32, int S, int N, int K, int topk,
        int64_t w2_expert_bytes, int64_t w2_sf_expert_bytes,
        int num_n_tiles) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_out = blockIdx.x;
  const int u = blockIdx.y;

  if (k_out >= K) return;

  vllm::pdl::pdl_wait();

  const int uniq_count = meta_i32[0];
  if (u >= uniq_count) return;

  const int32_t* uniq_experts = meta_i32 + 1;
  const int32_t* slot_offsets = meta_i32 + 1 + S;
  const int32_t* packed_slots = meta_i32 + 2 + 2 * S;

  const int e = uniq_experts[u];
  const int s_beg = slot_offsets[u];
  const int s_end = slot_offsets[u + 1];

  const int num_n_blocks = N >> 5;
  const int w_n_bytes = N >> 1;
  const uint8_t* w_row = w2_fp4 + static_cast<int64_t>(e) * w2_expert_bytes +
                         static_cast<int64_t>(k_out) * w_n_bytes;
  const uint8_t* sf_expert =
      w2_sf + static_cast<int64_t>(e) * w2_sf_expert_bytes;
  const uint8_t* sf_row =
      sf_expert + static_cast<int64_t>(k_out) * num_n_blocks;

  __shared__ float warp_sums[4][4];

  for (int b = s_beg; b < s_end; b += 4) {
    const int c = min(4, s_end - b);
    const int s0 = packed_slots[b + 0];
    const int s1 = (c > 1) ? packed_slots[b + 1] : 0;
    const int s2 = (c > 2) ? packed_slots[b + 2] : 0;
    const int s3 = (c > 3) ? packed_slots[b + 3] : 0;
    const ActT* r0 = inter + static_cast<int64_t>(s0) * N;
    const ActT* r1 = inter + static_cast<int64_t>(s1) * N;
    const ActT* r2 = inter + static_cast<int64_t>(s2) * N;
    const ActT* r3 = inter + static_cast<int64_t>(s3) * N;

    if (c == 1) {
      float acc0 = 0.0f;
      for (int blk = tid; blk < num_n_blocks; blk += 128) {
        uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
            w_row + static_cast<int64_t>(blk) * 16));
        uint8_t sf_byte;
        if constexpr (SWIZZLED_SF) {
          sf_byte = ld_global_cs_u8(
              sf_expert + swizzled_sf1_byte_offset(k_out, blk, num_n_tiles));
        } else {
          sf_byte = ld_global_cs_u8(sf_row + blk);
        }
        float scale = ue8m0_to_f32(sf_byte);
        const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        const int64_t n_off = static_cast<int64_t>(blk) * 32;
        float da = 0.0f, db = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t d[4];
          e2m1x8_to_f16x2(w_words[g], d);
          float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
          float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
          float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
          float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
          uint4 av = reinterpret_cast<const uint4*>(r0 + n_off)[g];
          float2 f0 = act2_to_float2<ActT>(av.x);
          float2 f1 = act2_to_float2<ActT>(av.y);
          float2 f2 = act2_to_float2<ActT>(av.z);
          float2 f3 = act2_to_float2<ActT>(av.w);
          da = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, da));
          db = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, db));
          da = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, da));
          db = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, db));
        }
        acc0 = fmaf(da + db, scale, acc0);
      }
      float v0 = warp_reduce_sum(acc0);
      if (lane == 0) warp_sums[0][warp] = v0;
      __syncthreads();
      if (tid == 0) {
        float total = warp_sums[0][0] + warp_sums[0][1] + warp_sums[0][2] +
                      warp_sums[0][3];
        int tok = s0 / topk;
        float rw = topk_weights_f32[s0];
        atomicAdd(&out_f32[static_cast<int64_t>(tok) * K + k_out], total * rw);
      }
    } else if (c == 2) {
      float acc0 = 0.0f, acc1 = 0.0f;
      for (int blk = tid; blk < num_n_blocks; blk += 128) {
        uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
            w_row + static_cast<int64_t>(blk) * 16));
        uint8_t sf_byte;
        if constexpr (SWIZZLED_SF) {
          sf_byte = ld_global_cs_u8(
              sf_expert + swizzled_sf1_byte_offset(k_out, blk, num_n_tiles));
        } else {
          sf_byte = ld_global_cs_u8(sf_row + blk);
        }
        float scale = ue8m0_to_f32(sf_byte);
        const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        const int64_t n_off = static_cast<int64_t>(blk) * 32;
        float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t d[4];
          e2m1x8_to_f16x2(w_words[g], d);
          float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
          float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
          float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
          float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
          {
            uint4 av = reinterpret_cast<const uint4*>(r0 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d0a = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d0a));
            d0b = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d0b));
            d0a = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d0a));
            d0b = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d0b));
          }
          {
            uint4 av = reinterpret_cast<const uint4*>(r1 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d1a = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d1a));
            d1b = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d1b));
            d1a = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d1a));
            d1b = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d1b));
          }
        }
        acc0 = fmaf(d0a + d0b, scale, acc0);
        acc1 = fmaf(d1a + d1b, scale, acc1);
      }
      float v0 = warp_reduce_sum(acc0);
      float v1 = warp_reduce_sum(acc1);
      if (lane == 0) {
        warp_sums[0][warp] = v0;
        warp_sums[1][warp] = v1;
      }
      __syncthreads();
      if (tid < 2) {
        const int slot = (tid == 0) ? s0 : s1;
        float total = warp_sums[tid][0] + warp_sums[tid][1] +
                      warp_sums[tid][2] + warp_sums[tid][3];
        int tok = slot / topk;
        float rw = topk_weights_f32[slot];
        atomicAdd(&out_f32[static_cast<int64_t>(tok) * K + k_out], total * rw);
      }
    } else {
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      for (int blk = tid; blk < num_n_blocks; blk += 128) {
        uint4 w_vec = vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(
            w_row + static_cast<int64_t>(blk) * 16));
        uint8_t sf_byte;
        if constexpr (SWIZZLED_SF) {
          sf_byte = ld_global_cs_u8(
              sf_expert + swizzled_sf1_byte_offset(k_out, blk, num_n_tiles));
        } else {
          sf_byte = ld_global_cs_u8(sf_row + blk);
        }
        float scale = ue8m0_to_f32(sf_byte);
        const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        const int64_t n_off = static_cast<int64_t>(blk) * 32;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t d[4];
          e2m1x8_to_f16x2(w_words[g], d);
          float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
          float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
          float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&d[2]));
          float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&d[3]));
          {
            uint4 av = reinterpret_cast<const uint4*>(r0 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d0 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d0));
            d0 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d0));
            d0 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d0));
            d0 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d0));
          }
          if (c > 1) {
            uint4 av = reinterpret_cast<const uint4*>(r1 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d1 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d1));
            d1 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d1));
            d1 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d1));
            d1 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d1));
          }
          if (c > 2) {
            uint4 av = reinterpret_cast<const uint4*>(r2 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d2 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d2));
            d2 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d2));
            d2 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d2));
            d2 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d2));
          }
          if (c > 3) {
            uint4 av = reinterpret_cast<const uint4*>(r3 + n_off)[g];
            float2 f0 = act2_to_float2<ActT>(av.x);
            float2 f1 = act2_to_float2<ActT>(av.y);
            float2 f2 = act2_to_float2<ActT>(av.z);
            float2 f3 = act2_to_float2<ActT>(av.w);
            d3 = fmaf(wf0.x, f0.x, fmaf(wf0.y, f0.y, d3));
            d3 = fmaf(wf1.x, f1.x, fmaf(wf1.y, f1.y, d3));
            d3 = fmaf(wf2.x, f2.x, fmaf(wf2.y, f2.y, d3));
            d3 = fmaf(wf3.x, f3.x, fmaf(wf3.y, f3.y, d3));
          }
        }
        acc0 = fmaf(d0, scale, acc0);
        if (c > 1) acc1 = fmaf(d1, scale, acc1);
        if (c > 2) acc2 = fmaf(d2, scale, acc2);
        if (c > 3) acc3 = fmaf(d3, scale, acc3);
      }

      float v0 = warp_reduce_sum(acc0);
      if (lane == 0) warp_sums[0][warp] = v0;
      if (c > 1) {
        float v1 = warp_reduce_sum(acc1);
        if (lane == 0) warp_sums[1][warp] = v1;
      }
      if (c > 2) {
        float v2 = warp_reduce_sum(acc2);
        if (lane == 0) warp_sums[2][warp] = v2;
      }
      if (c > 3) {
        float v3 = warp_reduce_sum(acc3);
        if (lane == 0) warp_sums[3][warp] = v3;
      }
      __syncthreads();

      if (tid < c) {
        const int slot = (tid == 0) ? s0 : (tid == 1 ? s1 : (tid == 2 ? s2 : s3));
        float total = warp_sums[tid][0] + warp_sums[tid][1] + warp_sums[tid][2] +
                      warp_sums[tid][3];
        int tok = slot / topk;
        float rw = topk_weights_f32[slot];
        atomicAdd(&out_f32[static_cast<int64_t>(tok) * K + k_out], total * rw);
      }
    }
    if (b + 4 < s_end) {
      __syncthreads();
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

template <typename ActT>
__global__ void __launch_bounds__(256)
    mxfp4_moe_f32_to_act_kernel(ActT* __restrict__ out,
                                const float* __restrict__ out_f32, int MK) {
  vllm::pdl::pdl_wait();
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < MK) {
    out[idx] = float_to_act<ActT>(out_f32[idx]);
  }
  vllm::pdl::pdl_launch_dependents();
}

// Fused f32 -> act rounding -> RMSNorm(weight, eps) -> act (1 CTA per token,
// eliminates 29 separate RMSNorm launches + HBM round-trips per decode step!).
// Preserves the exact ActT rounding point before RMSNorm variance.
template <typename ActT>
__global__ void __launch_bounds__(256)
    mxfp4_moe_f32_to_rmsnorm_act_kernel(ActT* __restrict__ out,
                                        const float* __restrict__ out_f32,
                                        const ActT* __restrict__ norm_weight,
                                        float eps, int K) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* src = out_f32 + static_cast<int64_t>(m) * K;
  ActT* dst = out + static_cast<int64_t>(m) * K;

  vllm::pdl::pdl_wait();

  float ss = 0.0f;
  for (int i = tid; i < K; i += 256) {
    float v = act_to_float<ActT>(float_to_act<ActT>(src[i]));
    ss = fmaf(v, v, ss);
  }
  ss = warp_reduce_sum(ss);
  __shared__ float s_ss[8];
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  __shared__ float s_inv;
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    s_inv = rsqrtf(tot / static_cast<float>(K) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = tid; i < K; i += 256) {
    float v = act_to_float<ActT>(float_to_act<ActT>(src[i]));
    float w = act_to_float<ActT>(norm_weight[i]);
    dst[i] = float_to_act<ActT>(v * inv * w);
  }
  vllm::pdl::pdl_launch_dependents();
}

// Single-token M==1 RMSNorm helper (fuses norm directly after w2_reduce).
template <typename ActT>
__global__ void __launch_bounds__(256)
    mxfp4_moe_rmsnorm_inplace_kernel(ActT* __restrict__ x,
                                     const ActT* __restrict__ norm_weight,
                                     float eps, int K) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  ActT* row = x + static_cast<int64_t>(m) * K;

  vllm::pdl::pdl_wait();

  float ss = 0.0f;
  for (int i = tid; i < K; i += 256) {
    float v = act_to_float<ActT>(row[i]);
    ss = fmaf(v, v, ss);
  }
  ss = warp_reduce_sum(ss);
  __shared__ float s_ss[8];
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  __shared__ float s_inv;
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_ss[w];
    s_inv = rsqrtf(tot / static_cast<float>(K) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = tid; i < K; i += 256) {
    float v = act_to_float<ActT>(row[i]);
    float w = act_to_float<ActT>(norm_weight[i]);
    row[i] = float_to_act<ActT>(v * inv * w);
  }
  vllm::pdl::pdl_launch_dependents();
}

// ============================================================================
// 2. SM120a Selective MXFP4 Expert Dequantizer (for Prefill + _grouped_mm)
// ============================================================================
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
  const int blk =
      static_cast<int>(idx - static_cast<int64_t>(row) * num_k_blocks);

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
// 3. SM120a Vectorized MXFP8 Activation Quantizer (F8_128x4 Swizzled)
//    4 lanes/MX-block, uint4 (8 elem) loads, uint2 (8 FP8) stores, optional
//    fused ML5 clamped_relu2 activation.
// ============================================================================
template <typename ActT, bool FUSE_CLAMPED_RELU2>
__global__ void __launch_bounds__(128)
    mxfp8_quantize_swizzled_sm120_kernel(
        uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf_swizzled,
        const ActT* __restrict__ x, int M, int K, int num_k_blocks,
        int num_k_tiles, float clamp_scale, float inv_clamp_scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_lane = lane & 3;
  const uint32_t sub_mask = 0xfu << (lane & ~3);
  const int blk = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int row = blockIdx.y;

  const int k_sf_padded = num_k_tiles * 4;
  if (blk >= k_sf_padded) return;

  const int64_t sf_off = swizzled_sf1_byte_offset(row, blk, num_k_tiles);

  if (row >= M || blk >= num_k_blocks) {
    if (sub_lane == 0) {
      out_sf_swizzled[sf_off] = 0u;
    }
    return;
  }

  const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(K);
  const uint4 raw = reinterpret_cast<const uint4*>(x + row_off + blk * 32)[sub_lane];
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float vals[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f2 = act2_to_float2<ActT>(words[j]);
    if constexpr (FUSE_CLAMPED_RELU2) {
      vals[2 * j] =
          apply_clamped_relu2_act_fast<ActT>(f2.x, clamp_scale, inv_clamp_scale);
      vals[2 * j + 1] =
          apply_clamped_relu2_act_fast<ActT>(f2.y, clamp_scale, inv_clamp_scale);
    } else {
      vals[2 * j] = f2.x;
      vals[2 * j + 1] = f2.y;
    }
  }

  uint8_t e8m0;
  uint2 packed = quant8_4lane_mxfp8(vals, e8m0, sub_mask);
  reinterpret_cast<uint2*>(out_fp8 + row_off + blk * 32)[sub_lane] = packed;

  if (sub_lane == 0) {
    out_sf_swizzled[sf_off] = e8m0;
  }
}

// ============================================================================
// 4. SM120a MXFP8 W8A16 Decode GEMV (SMEM-staged x, Low-Reg Streaming Unpack,
//    Optional Fused ML5 Clamped-ReLU2 Epilogue)
// ============================================================================
template <typename ActT, int TILE_M, bool HAS_BIAS, bool USE_SMEM_X,
          bool FUSE_CLAMPED_RELU2>
__global__ void __launch_bounds__(128)
    mxfp8_w8a16_gemv_sm120_kernel(ActT* __restrict__ out,
                                  const ActT* __restrict__ x,
                                  const uint8_t* __restrict__ w_fp8,
                                  const uint8_t* __restrict__ w_sf_swizzled,
                                  const ActT* __restrict__ bias, int M, int N,
                                  int K, int num_k_tiles, float clamp_scale) {
  constexpr int WARPS_PER_CTA = 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * WARPS_PER_CTA + warp;
  const int m0 = blockIdx.y * TILE_M;

  extern __shared__ uint4 smem_x[];

  vllm::pdl::pdl_wait();

  const int k_u4 = (K * static_cast<int>(sizeof(ActT))) >> 4;
  if constexpr (USE_SMEM_X) {
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < M) {
        const uint4* src =
            reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0 + m) * K);
        uint4* dst = smem_x + m * k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) {
          dst[idx] = src[idx];
        }
      }
    }
    __syncthreads();
  }

  if (row >= N) return;

  const uint8_t* w_row = w_fp8 + static_cast<int64_t>(row) * K;
  const float bias_val = HAS_BIAS ? act_to_float<ActT>(bias[row]) : 0.0f;
  const int num_k_blocks = K >> 5;  // K / 32

  float acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

  for (int blk = lane; blk < num_k_blocks; blk += 32) {
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(w_row + static_cast<int64_t>(blk) * 32);
    uint4 w0 = vllm::pdl::ld_global_cs_u4(w_ptr);
    uint4 w1 = vllm::pdl::ld_global_cs_u4(w_ptr + 1);

    const int64_t sf_off = swizzled_sf1_byte_offset(row, blk, num_k_tiles);
    float scale = ue8m0_to_f32(ld_global_cs_u8(w_sf_swizzled + sf_off));

    const uint32_t w_words[8] = {w0.x, w0.y, w0.z, w0.w,
                                 w1.x, w1.y, w1.z, w1.w};

    float sub0[TILE_M];
    float sub1[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      sub0[m] = 0.0f;
      sub1[m] = 0.0f;
    }

    // Stream 8 FP8 weights (2 uint32 words = 1 uint4 of ActT) at a time with
    // dual independent accumulators to break the serial FMA dependency chain.
    const int k_u4_off = blk * 4;
    const int k_elem = blk * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float s0[4], s1[4];
      e4m3x4_to_f32(w_words[q * 2 + 0], s0);
      e4m3x4_to_f32(w_words[q * 2 + 1], s1);

#pragma unroll
      for (int m = 0; m < TILE_M; ++m) {
        if (m0 + m < M) {
          uint4 av4;
          if constexpr (USE_SMEM_X) {
            av4 = smem_x[m * k_u4 + k_u4_off + q];
          } else {
            const uint4* x_ptr = reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(m0 + m) * K + k_elem);
            av4 = x_ptr[q];
          }
          float2 af0 = act2_to_float2<ActT>(av4.x);
          float2 af1 = act2_to_float2<ActT>(av4.y);
          float2 af2 = act2_to_float2<ActT>(av4.z);
          float2 af3 = act2_to_float2<ActT>(av4.w);
          sub0[m] = fmaf(s0[0], af0.x, fmaf(s0[1], af0.y, sub0[m]));
          sub1[m] = fmaf(s0[2], af1.x, fmaf(s0[3], af1.y, sub1[m]));
          sub0[m] = fmaf(s1[0], af2.x, fmaf(s1[1], af2.y, sub0[m]));
          sub1[m] = fmaf(s1[2], af3.x, fmaf(s1[3], af3.y, sub1[m]));
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < M) {
        acc[m] = fmaf(sub0[m] + sub1[m], scale, acc[m]);
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();

#pragma unroll
  for (int m = 0; m < TILE_M; ++m) {
    float sum = warp_reduce_sum(acc[m]);
    if (lane == 0 && (m0 + m < M)) {
      float val = sum + bias_val;
      if constexpr (FUSE_CLAMPED_RELU2) {
        out[static_cast<int64_t>(m0 + m) * N + row] =
            apply_clamped_relu2_act<ActT>(val, clamp_scale);
      } else {
        out[static_cast<int64_t>(m0 + m) * N + row] = float_to_act<ActT>(val);
      }
    }
  }
}

// ============================================================================
// 5. Native SM120a Gated DeltaProduct (GDP) Fused Decode + PDL-Chained
//    RMSNormGated(group_size=64, silu, norm_before_gate=False)
// ============================================================================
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
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  vllm::pdl::pdl_wait();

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

    float x_dec =
        scalar_to_f32<ActT>(decay_ptr[tok * dec_s0 + hv * dec_s1]) + dt_b;
    float sp = (x_dec <= 20.0f) ? log1pf(expf(x_dec)) : x_dec;
    float g = neg_exp_a * sp;
    if (has_lower_bound) g = fmaxf(g, lower_bound);
    const float exp_g = expf(g);
#pragma unroll
    for (int r = 0; r < BV; ++r) {
      s[r] *= exp_g;
    }

    const ActT* k_tok = k_ptr + tok * k_s0 + h * k_s1;
    const ActT* v_tok = v_ptr + tok * v_s0 + hv * v_s1;
    const ActT* b_tok = beta_ptr + tok * bet_s0 + hv * bet_s1;
    for (int hh = 0; hh < Hh; ++hh) {
      float kv = scalar_to_f32<ActT>(k_tok[hh * k_s2 + tid]);
      float k2 = warp_reduce_sum(kv * kv);
      if (lane == 0) smem_norm[warp] = k2;
      if (tid < BV) {
        smem_v[tid] = scalar_to_f32<ActT>(v_tok[hh * v_s2 + v0 + tid]);
      }
      __syncthreads();
      float k_sum2 = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
      float k_norm = kv * rsqrtf(k_sum2 + 1e-6f);

#pragma unroll
      for (int r = 0; r < BV; ++r) {
        float p = warp_reduce_sum(s[r] * k_norm);
        if (lane == 0) smem_red[r][warp] = p;
      }
      __syncthreads();

      float beta_logit = scalar_to_f32<ActT>(b_tok[hh * bet_s2]);
      float beta = 1.0f / (1.0f + expf(-beta_logit));
#pragma unroll
      for (int r = 0; r < BV; ++r) {
        float pred =
            smem_red[r][0] + smem_red[r][1] + smem_red[r][2] + smem_red[r][3];
        float delta = (smem_v[r] - pred) * beta;
        s[r] = fmaf(delta, k_norm, s[r]);
      }
    }

    float qv = scalar_to_f32<ActT>(q_ptr[tok * q_s0 + h * q_s1 + tid]);
    float q2 = warp_reduce_sum(qv * qv);
    if (lane == 0) smem_norm[warp] = q2;
    __syncthreads();
    float q_sum2 = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
    float q_norm = qv * rsqrtf(q_sum2 + 1e-6f) * kQScale;

#pragma unroll
    for (int r = 0; r < BV; ++r) {
      float o = warp_reduce_sum(s[r] * q_norm);
      if (lane == 0) smem_red[r][warp] = o;
    }
    __syncthreads();
    if (tid < BV) {
      float o_val = smem_red[tid][0] + smem_red[tid][1] + smem_red[tid][2] +
                    smem_red[tid][3];
      out_ptr[tok * out_s0 + hv * out_s1 + v0 + tid] =
          float_to_act<ActT>(o_val);
    }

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

  vllm::pdl::pdl_launch_dependents();
}

// Zero-SMEM, zero-syncthreads PDL-chained RMSNormGated(group_size=64, silu,
// norm_before_gate=False): out = rms_norm(x * silu(gate)) * weight.
// 1 warp (32 lanes) = 1 group of 64 elements (2 elements/lane), 4 warps/CTA.
template <typename ActT, typename WeightT>
__global__ void __launch_bounds__(128)
    rmsnorm_gated_silu_g64_sm120_kernel(ActT* __restrict__ out,
                                        const ActT* __restrict__ x,
                                        const ActT* __restrict__ gate,
                                        const WeightT* __restrict__ weight,
                                        int64_t x_s0, int64_t g_s0,
                                        int64_t o_s0, int M, int num_groups,
                                        float eps) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = blockIdx.x * 4 + warp;
  const int total_groups = M * num_groups;
  if (grp >= total_groups) return;

  vllm::pdl::pdl_wait();

  const int tok = grp / num_groups;
  const int h = grp - tok * num_groups;
  const int col0 = h * 64 + lane * 2;
  const int col1 = col0 + 1;

  const float x0 = act_to_float<ActT>(x[static_cast<int64_t>(tok) * x_s0 + col0]);
  const float x1 = act_to_float<ActT>(x[static_cast<int64_t>(tok) * x_s0 + col1]);
  const float g0 = act_to_float<ActT>(gate[static_cast<int64_t>(tok) * g_s0 + col0]);
  const float g1 = act_to_float<ActT>(gate[static_cast<int64_t>(tok) * g_s0 + col1]);

  const float z0 = x0 * (g0 / (1.0f + expf(-g0)));
  const float z1 = x1 * (g1 / (1.0f + expf(-g1)));

  const float sum_sq = warp_reduce_sum(z0 * z0 + z1 * z1);
  const float inv_rms = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);

  const float w0 = scalar_to_f32<WeightT>(weight[col0]);
  const float w1 = scalar_to_f32<WeightT>(weight[col1]);

  vllm::pdl::pdl_launch_dependents();

  out[static_cast<int64_t>(tok) * o_s0 + col0] =
      float_to_act<ActT>(z0 * inv_rms * w0);
  out[static_cast<int64_t>(tok) * o_s0 + col1] =
      float_to_act<ActT>(z1 * inv_rms * w1);
}

// ============================================================================
// 6. Native SM120a CUDA H=4, D=128 FP8 Paged MQA Indexer Logits Kernel
//    Eliminates 4x Triton H_PAD=16 waste; streams full 64-token pages per CTA
//    (256 threads = 64 tokens x 4 lanes/token x 32 dims/lane = 128 dims!).
// ============================================================================
template <typename OutT, bool CTX_PER_ROW, bool HAS_INDICES>
__global__ void __launch_bounds__(256)
    fp8_paged_mqa_logits_h4_d128_sm120_kernel(
        OutT* __restrict__ logits_ptr,
        const uint8_t* __restrict__ q_fp8_ptr,
        const uint8_t* __restrict__ kv_val_ptr,
        const float* __restrict__ kv_scale_ptr,
        const float* __restrict__ weights_ptr,
        const int32_t* __restrict__ ctx_lens_ptr,
        const int32_t* __restrict__ block_tables_ptr,
        const int32_t* __restrict__ indices_ptr,
        int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
        int64_t stride_w_row, int64_t stride_kvblk_fp8,
        int64_t stride_kvblk_f32, int64_t scale_region_off,
        int64_t stride_bt_b, int64_t stride_logits_row, int max_blocks,
        int max_model_len, int n_splits, int next_n,
        int skip_below_seq_len = 0) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;  // 0..255

  const int b = row / next_n;
  const int n = row - b * next_n;

  vllm::pdl::pdl_wait();

  const int bt_row = HAS_INDICES ? indices_ptr[row] : b;
  int seq_len = CTX_PER_ROW ? ctx_lens_ptr[row]
                            : (ctx_lens_ptr[b] - next_n + n + 1);
  if (seq_len < 0) seq_len = 0;
  if (seq_len > max_model_len) seq_len = max_model_len;
  if (seq_len == 0 || bt_row < 0 ||
      (skip_below_seq_len > 0 && seq_len <= skip_below_seq_len))
    return;

  // Cooperatively decode q[4, 128] FP8 -> SMEM float[4][128] (2 KB) ONCE!
  __shared__ float smem_q[4][128];
  __shared__ float smem_w[4];
  {
    // 128 threads load 4 bytes each -> 4 * 128 = 512 bytes = all of q!
    if (tid < 128) {
      int h = tid >> 5;            // 0..3
      int g = tid & 31;            // 0..31 (4 elements per g)
      const uint8_t* q_src = q_fp8_ptr + b * stride_q_b + n * stride_q_n +
                             h * stride_q_h + g * 4;
      uint32_t q4 = *reinterpret_cast<const uint32_t*>(q_src);
      float qf[4];
      e4m3x4_to_f32(q4, qf);
      smem_q[h][g * 4 + 0] = qf[0];
      smem_q[h][g * 4 + 1] = qf[1];
      smem_q[h][g * 4 + 2] = qf[2];
      smem_q[h][g * 4 + 3] = qf[3];
    }
    if (tid < 4) {
      smem_w[tid] = weights_ptr[row * stride_w_row + tid];
    }
  }
  __syncthreads();

  const float w0 = smem_w[0];
  const float w1 = smem_w[1];
  const float w2 = smem_w[2];
  const float w3 = smem_w[3];

  const int tok_in_page = tid >> 2;  // 0..63
  const int sub = tid & 3;           // 0..3 -> 32 dims at d0 = sub * 32
  const int d0 = sub * 32;

  // Keep this lane's 32 dims of q[0..3] in SMEM reads (broadcast across 64 tokens!)
  const int32_t* bt_ptr =
      block_tables_ptr + static_cast<int64_t>(bt_row) * stride_bt_b;
  OutT* out_row = logits_ptr + static_cast<int64_t>(row) * stride_logits_row;

  for (int kv_start = split * 64; kv_start < seq_len; kv_start += n_splits * 64) {
    const int logical_blk = kv_start >> 6;
    if (logical_blk >= max_blocks) break;
    const int64_t page = static_cast<int64_t>(bt_ptr[logical_blk]);
    const int pos = kv_start + tok_in_page;
    const bool valid = (pos < seq_len);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid) {
      const uint8_t* k_src =
          kv_val_ptr + page * stride_kvblk_fp8 + tok_in_page * 128 + d0;
      const uint4* k_u4 = reinterpret_cast<const uint4*>(k_src);
      uint4 k0 = vllm::pdl::ld_global_cs_u4(k_u4);
      uint4 k1 = vllm::pdl::ld_global_cs_u4(k_u4 + 1);
      const uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};

#pragma unroll
      for (int g = 0; g < 8; ++g) {
        float kf[4];
        e4m3x4_to_f32(kw[g], kf);
        const int col = d0 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float kv = kf[i];
          acc0 = fmaf(kv, smem_q[0][col + i], acc0);
          acc1 = fmaf(kv, smem_q[1][col + i], acc1);
          acc2 = fmaf(kv, smem_q[2][col + i], acc2);
          acc3 = fmaf(kv, smem_q[3][col + i], acc3);
        }
      }
    }

    // 4-lane sub-warp reduction (2 shuffles, 0 syncthreads!)
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, 2);
    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, 1);
    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, 2);
    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, 1);

    if (sub == 0 && valid) {
      float k_sc =
          kv_scale_ptr[page * stride_kvblk_f32 + scale_region_off + tok_in_page];
      float s = (fmaxf(acc0, 0.0f) * w0 + fmaxf(acc1, 0.0f) * w1 +
                 fmaxf(acc2, 0.0f) * w2 + fmaxf(acc3, 0.0f) * w3) *
                k_sc;
      if constexpr (std::is_same_v<OutT, float>) {
        out_row[pos] = s;
      } else {
        out_row[pos] = float_to_act<OutT>(s);
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

// 4-token-shared (MTP-3 next_n == 4) variant: loads each 64-token FP8 KV page
// ONCE per CTA and scores all 4 tokens of sequence b simultaneously (4x less
// KV cache traffic at long context!).
template <typename OutT>
__global__ void __launch_bounds__(256)
    fp8_paged_mqa_logits_h4_d128_shared_n4_sm120_kernel(
        OutT* __restrict__ logits_ptr,
        const uint8_t* __restrict__ q_fp8_ptr,
        const uint8_t* __restrict__ kv_val_ptr,
        const float* __restrict__ kv_scale_ptr,
        const float* __restrict__ weights_ptr,
        const int32_t* __restrict__ ctx_lens_ptr,
        const int32_t* __restrict__ block_tables_ptr,
        int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
        int64_t stride_w_row, int64_t stride_kvblk_fp8,
        int64_t stride_kvblk_f32, int64_t scale_region_off,
        int64_t stride_bt_b, int64_t stride_logits_row, int max_blocks,
        int max_model_len, int n_splits, int skip_below_seq_len = 0) {
  const int b = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;  // 0..255

  vllm::pdl::pdl_wait();

  const int ctx_len = ctx_lens_ptr[b];
  int max_seq_len = ctx_len;
  if (max_seq_len < 0) max_seq_len = 0;
  if (max_seq_len > max_model_len) max_seq_len = max_model_len;
  if (max_seq_len == 0 ||
      (skip_below_seq_len > 0 && max_seq_len <= skip_below_seq_len))
    return;

  __shared__ float smem_q[4][4][128];  // 8 KB: [n][h][d]
  __shared__ float smem_w[4][4];       // 64 B: [n][h]
  {
    // 256 threads x 2 iterations = 512 uint32 loads = all 4*4*128 FP8 bytes!
    for (int idx = tid; idx < 512; idx += 256) {
      int n = idx >> 7;          // 0..3
      int rem = idx & 127;
      int h = rem >> 5;          // 0..3
      int g = rem & 31;          // 0..31 (4 bytes each)
      const uint8_t* q_src = q_fp8_ptr + b * stride_q_b + n * stride_q_n +
                             h * stride_q_h + g * 4;
      uint32_t q4 = *reinterpret_cast<const uint32_t*>(q_src);
      float qf[4];
      e4m3x4_to_f32(q4, qf);
      smem_q[n][h][g * 4 + 0] = qf[0];
      smem_q[n][h][g * 4 + 1] = qf[1];
      smem_q[n][h][g * 4 + 2] = qf[2];
      smem_q[n][h][g * 4 + 3] = qf[3];
    }
    if (tid < 16) {
      int n = tid >> 2;
      int h = tid & 3;
      smem_w[n][h] = weights_ptr[(b * 4 + n) * stride_w_row + h];
    }
  }
  __syncthreads();

  const int tok_in_page = tid >> 2;  // 0..63
  const int sub = tid & 3;           // 0..3 -> 32 dims at d0 = sub * 32
  const int d0 = sub * 32;

  const int32_t* bt_ptr =
      block_tables_ptr + static_cast<int64_t>(b) * stride_bt_b;
  const int sl0 = min(max(ctx_len - 3, 0), max_model_len);
  const int sl1 = min(max(ctx_len - 2, 0), max_model_len);
  const int sl2 = min(max(ctx_len - 1, 0), max_model_len);
  const int sl3 = max_seq_len;

  for (int kv_start = split * 64; kv_start < max_seq_len;
       kv_start += n_splits * 64) {
    const int logical_blk = kv_start >> 6;
    if (logical_blk >= max_blocks) break;
    const int64_t page = static_cast<int64_t>(bt_ptr[logical_blk]);
    const int pos = kv_start + tok_in_page;
    const bool valid = (pos < max_seq_len);

    float acc[4][4] = {{0}};
    if (valid) {
      const uint8_t* k_src =
          kv_val_ptr + page * stride_kvblk_fp8 + tok_in_page * 128 + d0;
      const uint4* k_u4 = reinterpret_cast<const uint4*>(k_src);
      uint4 k0 = vllm::pdl::ld_global_cs_u4(k_u4);
      uint4 k1 = vllm::pdl::ld_global_cs_u4(k_u4 + 1);
      const uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};

#pragma unroll
      for (int g = 0; g < 8; ++g) {
        float kf[4];
        e4m3x4_to_f32(kw[g], kf);
        const int col = d0 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float kv = kf[i];
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            acc[n][0] = fmaf(kv, smem_q[n][0][col + i], acc[n][0]);
            acc[n][1] = fmaf(kv, smem_q[n][1][col + i], acc[n][1]);
            acc[n][2] = fmaf(kv, smem_q[n][2][col + i], acc[n][2]);
            acc[n][3] = fmaf(kv, smem_q[n][3][col + i], acc[n][3]);
          }
        }
      }
    }

#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        acc[n][h] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][h], 2);
        acc[n][h] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][h], 1);
      }
    }

    if (sub == 0 && valid) {
      const float k_sc =
          kv_scale_ptr[page * stride_kvblk_f32 + scale_region_off + tok_in_page];
      const int sl[4] = {sl0, sl1, sl2, sl3};
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if (pos < sl[n]) {
          float s = (fmaxf(acc[n][0], 0.0f) * smem_w[n][0] +
                     fmaxf(acc[n][1], 0.0f) * smem_w[n][1] +
                     fmaxf(acc[n][2], 0.0f) * smem_w[n][2] +
                     fmaxf(acc[n][3], 0.0f) * smem_w[n][3]) *
                    k_sc;
          OutT* out_row =
              logits_ptr + static_cast<int64_t>(b * 4 + n) * stride_logits_row;
          if constexpr (std::is_same_v<OutT, float>) {
            out_row[pos] = s;
          } else {
            out_row[pos] = float_to_act<OutT>(s);
          }
        }
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

// ============================================================================
// 7. Native SM120a CUDA fp8_ds_mla (528B/row, D=256) SparseMQA Decode Kernel
//    1 CTA = up to 16 query heads (8 warps x 2 heads/warp) sharing each 528B
//    KV row ONCE via SMEM (16x less KV bandwidth than per-head CTAs!).
//    PDL-chained split-K -> exact LSE merge.
// ============================================================================
struct alignas(16) SparseMQAFp8RowSmem {
  uint8_t k[256];
  uint8_t v[256];
  float sc[4];  // sk0, sk1, sv0, sv1
};

template <typename ActT>
__global__ void __launch_bounds__(256)
    sparse_mqa_fp8_split_sm120_kernel(
        float* __restrict__ partial_out,   // [num_tokens, H, n_splits, 256]
        float* __restrict__ partial_lse,   // [num_tokens, H, n_splits]
        const ActT* __restrict__ q_ptr,    // [num_tokens, H, 256]
        const uint8_t* __restrict__ kv_ptr,// [seq_kv, 528]
        const int32_t* __restrict__ indices_ptr,  // [num_tokens, index_topk]
        const int32_t* __restrict__ topk_len_ptr, // [num_tokens] or nullptr
        int64_t stride_q_tok, int64_t stride_q_h, int64_t stride_kv_row,
        int64_t stride_idx_tok, int seq_kv, int H, int index_topk,
        float sm_scale_log2, int n_splits) {
  const int tok = blockIdx.x;
  const int h_grp = blockIdx.y;  // 16 heads per group
  const int split = blockIdx.z;
  const int tid = threadIdx.x;   // 0..255
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31 -> dims [lane*8 .. lane*8+7]

  vllm::pdl::pdl_wait();

  const int h0 = h_grp * 16 + warp * 2;
  const int h1 = h0 + 1;
  const bool valid_h0 = (h0 < H);
  const bool valid_h1 = (h1 < H);

  // Load 8 dims of Q for both heads in this warp into registers ONCE!
  const int d0 = lane * 8;
  float q0[8], q1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = valid_h0
                ? act_to_float<ActT>(q_ptr[tok * stride_q_tok + h0 * stride_q_h + d0 + i])
                : 0.0f;
    q1[i] = valid_h1
                ? act_to_float<ActT>(q_ptr[tok * stride_q_tok + h1 * stride_q_h + d0 + i])
                : 0.0f;
  }

  int valid_len = index_topk;
  if (topk_len_ptr != nullptr) {
    int tl = topk_len_ptr[tok];
    if (tl < valid_len) valid_len = tl;
    if (valid_len < 0) valid_len = 0;
  }

  const int per_split = (valid_len + n_splits - 1) / n_splits;
  const int split_start = split * per_split;
  const int split_end = min(split_start + per_split, valid_len);

  float e_max0 = -INFINITY, e_sum0 = 0.0f;
  float e_max1 = -INFINITY, e_sum1 = 0.0f;
  float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  __shared__ SparseMQAFp8RowSmem smem_kv[4];
  __shared__ int smem_valid[4];

  const int32_t* idx_row = indices_ptr + static_cast<int64_t>(tok) * stride_idx_tok;
  const int is_hi_half = (lane >= 16) ? 1 : 0;  // 0 -> group0 (0..127), 1 -> group1 (128..255)

  for (int base = split_start; base < split_end; base += 4) {
    // 256 threads cooperatively load 4 KV rows (64 threads per row)
    const int r_load = tid >> 6;  // 0..3
    const int t64 = tid & 63;     // 0..63
    const int pos_idx = base + r_load;
    int row_id = -1;
    if (pos_idx < split_end) {
      int candidate = idx_row[pos_idx];
      if (candidate >= 0 && candidate < seq_kv) {
        row_id = candidate;
      }
    }
    if (t64 == 0) {
      smem_valid[r_load] = (row_id >= 0) ? 1 : 0;
    }
    if (row_id >= 0) {
      const uint8_t* src = kv_ptr + static_cast<int64_t>(row_id) * stride_kv_row;
      if (t64 < 32) {
        uint2 k_u2 = ld_global_cs_u2(reinterpret_cast<const uint2*>(src + t64 * 8));
        *reinterpret_cast<uint2*>(smem_kv[r_load].k + t64 * 8) = k_u2;
      } else {
        int v_off = (t64 - 32) * 8;
        uint2 v_u2 =
            ld_global_cs_u2(reinterpret_cast<const uint2*>(src + 256 + v_off));
        *reinterpret_cast<uint2*>(smem_kv[r_load].v + v_off) = v_u2;
      }
      if (t64 < 4) {
        smem_kv[r_load].sc[t64] =
            *reinterpret_cast<const float*>(src + 512 + t64 * 4);
      }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (!smem_valid[r]) continue;

      const float sk = smem_kv[r].sc[is_hi_half];      // sk0 or sk1
      const float sv = smem_kv[r].sc[2 + is_hi_half];  // sv0 or sv1

      uint2 k_u2 = *reinterpret_cast<const uint2*>(smem_kv[r].k + d0);
      float kf0[4], kf1[4];
      e4m3x4_to_f32(k_u2.x, kf0);
      e4m3x4_to_f32(k_u2.y, kf1);

      float d_h0 = 0.0f, d_h1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float k_lo = kf0[i] * sk;
        float k_hi = kf1[i] * sk;
        d_h0 = fmaf(q0[i], k_lo, d_h0);
        d_h0 = fmaf(q0[i + 4], k_hi, d_h0);
        d_h1 = fmaf(q1[i], k_lo, d_h1);
        d_h1 = fmaf(q1[i + 4], k_hi, d_h1);
      }
      float qk0 = warp_reduce_sum(d_h0) * sm_scale_log2;
      float qk1 = warp_reduce_sum(d_h1) * sm_scale_log2;

      float n_max0 = fmaxf(e_max0, qk0);
      float safe0 = isinf(n_max0) ? 0.0f : n_max0;
      float re0 = exp2f(e_max0 - safe0);
      float p0 = exp2f(qk0 - safe0);
      e_sum0 = e_sum0 * re0 + p0;
      e_max0 = n_max0;

      float n_max1 = fmaxf(e_max1, qk1);
      float safe1 = isinf(n_max1) ? 0.0f : n_max1;
      float re1 = exp2f(e_max1 - safe1);
      float p1 = exp2f(qk1 - safe1);
      e_sum1 = e_sum1 * re1 + p1;
      e_max1 = n_max1;

      uint2 v_u2 = *reinterpret_cast<const uint2*>(smem_kv[r].v + d0);
      float vf0[4], vf1[4];
      e4m3x4_to_f32(v_u2.x, vf0);
      e4m3x4_to_f32(v_u2.y, vf1);

      const float pv0 = p0 * sv;
      const float pv1 = p1 * sv;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc0[i] = fmaf(pv0, vf0[i], acc0[i] * re0);
        acc0[i + 4] = fmaf(pv0, vf1[i], acc0[i + 4] * re0);
        acc1[i] = fmaf(pv1, vf0[i], acc1[i] * re1);
        acc1[i + 4] = fmaf(pv1, vf1[i], acc1[i + 4] * re1);
      }
    }
    __syncthreads();
  }

  constexpr float kLogE2 = 0.6931471805599453f;
  if (valid_h0) {
    const int64_t lse_idx = (static_cast<int64_t>(tok) * H + h0) * n_splits + split;
    const float inv_s = (e_sum0 > 0.0f) ? (1.0f / e_sum0) : 0.0f;
    float* po = partial_out + lse_idx * 256 + d0;
#pragma unroll
    for (int i = 0; i < 8; ++i) po[i] = acc0[i] * inv_s;
    if (lane == 0) {
      partial_lse[lse_idx] =
          (e_sum0 > 0.0f) ? ((e_max0 + log2f(e_sum0)) * kLogE2) : INFINITY;
    }
  }
  if (valid_h1) {
    const int64_t lse_idx = (static_cast<int64_t>(tok) * H + h1) * n_splits + split;
    const float inv_s = (e_sum1 > 0.0f) ? (1.0f / e_sum1) : 0.0f;
    float* po = partial_out + lse_idx * 256 + d0;
#pragma unroll
    for (int i = 0; i < 8; ++i) po[i] = acc1[i] * inv_s;
    if (lane == 0) {
      partial_lse[lse_idx] =
          (e_sum1 > 0.0f) ? ((e_max1 + log2f(e_sum1)) * kLogE2) : INFINITY;
    }
  }

  vllm::pdl::pdl_launch_dependents();
}

template <typename ActT>
__global__ void __launch_bounds__(256)
    sparse_mqa_fp8_merge_sm120_kernel(
        ActT* __restrict__ out,
        float* __restrict__ out_lse,
        const float* __restrict__ partial_out,
        const float* __restrict__ partial_lse,
        int64_t stride_out_tok, int64_t stride_out_h,
        int64_t stride_lse_tok, int64_t stride_lse_h,
        int H, int n_splits) {
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..255

  vllm::pdl::pdl_wait();

  const int64_t base_lse = (static_cast<int64_t>(tok) * H + h) * n_splits;
  float max_lse = -INFINITY;
  for (int s = 0; s < n_splits; ++s) {
    float l = partial_lse[base_lse + s];
    if (isfinite(l) && l > max_lse) max_lse = l;
  }

  if (!isfinite(max_lse)) {
    out[tok * stride_out_tok + h * stride_out_h + d] = float_to_act<ActT>(0.0f);
    if (d == 0) {
      out_lse[tok * stride_lse_tok + h * stride_lse_h] = INFINITY;
    }
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  float denom = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    float l = partial_lse[base_lse + s];
    if (isfinite(l)) {
      float w = expf(l - max_lse);
      denom += w;
      acc = fmaf(w, partial_out[(base_lse + s) * 256 + d], acc);
    }
  }

  vllm::pdl::pdl_launch_dependents();

  out[tok * stride_out_tok + h * stride_out_h + d] =
      float_to_act<ActT>(acc / denom);
  if (d == 0) {
    out_lse[tok * stride_lse_tok + h * stride_lse_h] = max_lse + logf(denom);
  }
}

// ============================================================================
// 8. SM120a Prefill MoE Support Kernels (Swizzle, Zero-Sync Meta, Fused
//    Gather+Quant, Fused ClampedReLU2+Quant, Weighted Scatter-Add)
// ============================================================================
__global__ void __launch_bounds__(256)
    mxfp4_swizzle_scales_sm120_kernel(uint8_t* __restrict__ out_sf,
                                      const uint8_t* __restrict__ in_sf,
                                      int64_t out_expert_bytes,
                                      int64_t in_expert_bytes,
                                      int64_t in_row_stride, int N, int K_blk,
                                      int N_pad, int K_blk_pad,
                                      int num_k_tiles) {
  const int e = blockIdx.y;
  const int64_t total = static_cast<int64_t>(N_pad) * K_blk_pad;
  const uint8_t* src_e = in_sf + static_cast<int64_t>(e) * in_expert_bytes;
  uint8_t* dst_e = out_sf + static_cast<int64_t>(e) * out_expert_bytes;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / K_blk_pad);
    const int blk = static_cast<int>(idx - static_cast<int64_t>(row) * K_blk_pad);
    const uint8_t val = (row < N && blk < K_blk)
                            ? src_e[static_cast<int64_t>(row) * in_row_stride + blk]
                            : 0u;
    dst_e[swizzled_sf1_byte_offset(row, blk, num_k_tiles)] = val;
  }
}

__global__ void __launch_bounds__(512)
    moe_build_grouped_meta_sm120_kernel(int32_t* __restrict__ expert_offsets,
                                        int32_t* __restrict__ sf_offsets,
                                        int32_t* __restrict__ problem_sizes,
                                        int32_t* __restrict__ active_expert_ids,
                                        const int32_t* __restrict__ sorted_e,
                                        int S, int E, int N, int K) {
  __shared__ int32_t s_counts[2048];
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < S; i += blockDim.x) {
    int e = sorted_e[i];
    if (static_cast<uint32_t>(e) < static_cast<uint32_t>(E)) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t tok_off = 0;
    int32_t sf_off = 0;
    for (int e = 0; e < E; ++e) {
      int32_t c = s_counts[e];
      expert_offsets[e] = tok_off;
      sf_offsets[e] = sf_off;
      problem_sizes[e * 3 + 0] = c;
      problem_sizes[e * 3 + 1] = N;
      problem_sizes[e * 3 + 2] = K;
      active_expert_ids[e] = e;
      tok_off += c;
      sf_off += (c + 127) & ~127;
    }
  }
}

// Helper: quantize one warp (32 lanes) of float values to MXFP8 E4M3 + UE8M0
__device__ __forceinline__ void quant32_warp_mxfp8(float val, uint8_t& out_q,
                                                   uint8_t& out_e8m0) {
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  uint32_t round_up =
      (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  uint32_t e8m0 = min(exponent + round_up, 254u);
  float inv_scale =
      (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  __nv_fp8_storage_t q_u8 =
      __nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3);
  out_q = static_cast<uint8_t>(q_u8);
  out_e8m0 = static_cast<uint8_t>(e8m0);
}

template <typename IdT, bool FUSE_CLAMPED_RELU2, bool GATHER_X>
__global__ void __launch_bounds__(128)
    mxfp8_moe_quant_swizzled_sm120_kernel(
        uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf,
        const __nv_bfloat16* __restrict__ x,
        const IdT* __restrict__ sorted_tok,
        const int32_t* __restrict__ expert_offsets,
        const int32_t* __restrict__ sf_offsets,
        const int32_t* __restrict__ problem_sizes,
        const int32_t* __restrict__ row_to_expert, int S, int K,
        int num_k_blocks, int num_k_tiles, float clamp_scale,
        float inv_clamp_scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_lane = lane & 3;
  const uint32_t sub_mask = 0xfu << (lane & ~3);
  const int blk = blockIdx.x * 32 + warp * 8 + (lane >> 2);
  const int k_sf_padded = num_k_tiles * 4;
  if (blk >= k_sf_padded) return;

  for (int idx = blockIdx.y; idx < S; idx += gridDim.y) {
    const int e = row_to_expert[idx];
    const int e_off = expert_offsets[e];
    const int m_e = problem_sizes[e * 3 + 0];
    const int r = idx - e_off;
    const int64_t sf_base =
        static_cast<int64_t>(sf_offsets[e]) * static_cast<int64_t>(k_sf_padded);

    if (blk >= num_k_blocks) {
      if (sub_lane == 0) {
        out_sf[sf_base + swizzled_sf1_byte_offset(r, blk, num_k_tiles)] = 0u;
        if (r == m_e - 1) {
          const int r_pad = (m_e + 127) & ~127;
          for (int pr = r + 1; pr < r_pad; ++pr) {
            out_sf[sf_base + swizzled_sf1_byte_offset(pr, blk, num_k_tiles)] =
                0u;
          }
        }
      }
      continue;
    }

    const int64_t src_row =
        GATHER_X ? static_cast<int64_t>(sorted_tok[idx])
                 : static_cast<int64_t>(idx);
    const uint4 raw = reinterpret_cast<const uint4*>(
        x + src_row * static_cast<int64_t>(K) + blk * 32)[sub_lane];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float vals[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f2 = __bfloat1622float2(b2[j]);
      if constexpr (FUSE_CLAMPED_RELU2) {
        vals[2 * j] = apply_clamped_relu2_act_fast<__nv_bfloat16>(
            f2.x, clamp_scale, inv_clamp_scale);
        vals[2 * j + 1] = apply_clamped_relu2_act_fast<__nv_bfloat16>(
            f2.y, clamp_scale, inv_clamp_scale);
      } else {
        vals[2 * j] = f2.x;
        vals[2 * j + 1] = f2.y;
      }
    }

    uint8_t e8m0;
    uint2 packed = quant8_4lane_mxfp8(vals, e8m0, sub_mask);
    reinterpret_cast<uint2*>(
        out_fp8 + static_cast<int64_t>(idx) * static_cast<int64_t>(K) +
        blk * 32)[sub_lane] = packed;

    if (sub_lane == 0) {
      out_sf[sf_base + swizzled_sf1_byte_offset(r, blk, num_k_tiles)] = e8m0;
      if (r == m_e - 1) {
        const int r_pad = (m_e + 127) & ~127;
        for (int pr = r + 1; pr < r_pad; ++pr) {
          out_sf[sf_base + swizzled_sf1_byte_offset(pr, blk, num_k_tiles)] = 0u;
        }
      }
    }
  }
}

template <typename IdT>
__global__ void __launch_bounds__(256)
    moe_weighted_scatter_add_sm120_kernel(
        float* __restrict__ out_f32, const __nv_bfloat16* __restrict__ y_bf16,
        const IdT* __restrict__ sorted_tok,
        const float* __restrict__ sorted_wts, int S, int K) {
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= K) return;
  for (int idx = blockIdx.x; idx < S; idx += gridDim.x) {
    const float w = sorted_wts[idx];
    if (w == 0.0f) continue;
    const int64_t tok = static_cast<int64_t>(sorted_tok[idx]);
    const float yv = act_to_float<__nv_bfloat16>(
        y_bf16[static_cast<int64_t>(idx) * K + col]);
    atomicAdd(&out_f32[tok * K + col], yv * w);
  }
}

// Deterministic 3-kernel MoE counting sort + dual metadata build (zero global atomics, zero sync)
static constexpr int kMoeSortBlocks = 32;

template <typename IdT>
__global__ void __launch_bounds__(256)
    moe_count_hist_sm120_kernel(int32_t* __restrict__ block_hist,
                                const IdT* __restrict__ topk_ids, int S, int E,
                                int chunk_size) {
  __shared__ int32_t s_cnt[2048];
  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
  __syncthreads();

  const int start = b * chunk_size;
  const int end = min(start + chunk_size, S);
  for (int i = start + tid; i < end; i += blockDim.x) {
    IdT raw_e = topk_ids[i];
    int32_t e = (raw_e >= 0 && raw_e < static_cast<IdT>(E))
                    ? static_cast<int32_t>(raw_e)
                    : 0;
    atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int32_t* dst = block_hist + static_cast<int64_t>(b) * E;
  for (int e = tid; e < E; e += blockDim.x) dst[e] = s_cnt[e];
}

__global__ void __launch_bounds__(512)
    moe_count_prefix_meta_sm120_kernel(int32_t* __restrict__ block_hist,
                                       int32_t* __restrict__ expert_offsets,
                                       int32_t* __restrict__ sf_offsets,
                                       int32_t* __restrict__ problem_sizes1,
                                       int32_t* __restrict__ problem_sizes2,
                                       int32_t* __restrict__ active_expert_ids,
                                       int E, int N, int K) {
  __shared__ int32_t s_tot[2048];
  __shared__ int32_t s_base[2048];
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) {
    int32_t sum = 0;
#pragma unroll
    for (int b = 0; b < kMoeSortBlocks; ++b) {
      int32_t* p = block_hist + static_cast<int64_t>(b) * E + e;
      int32_t h = *p;
      *p = sum;
      sum += h;
    }
    s_tot[e] = sum;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t tok_off = 0;
    int32_t sf_off = 0;
    for (int e = 0; e < E; ++e) {
      int32_t c = s_tot[e];
      s_base[e] = tok_off;
      expert_offsets[e] = tok_off;
      sf_offsets[e] = sf_off;
      problem_sizes1[e * 3 + 0] = c;
      problem_sizes1[e * 3 + 1] = N;
      problem_sizes1[e * 3 + 2] = K;
      problem_sizes2[e * 3 + 0] = c;
      problem_sizes2[e * 3 + 1] = K;
      problem_sizes2[e * 3 + 2] = N;
      active_expert_ids[e] = e;
      tok_off += c;
      sf_off += (c + 127) & ~127;
    }
  }
  __syncthreads();

  for (int e = tid; e < E; e += blockDim.x) {
    int32_t base = s_base[e];
#pragma unroll
    for (int b = 0; b < kMoeSortBlocks; ++b) {
      block_hist[static_cast<int64_t>(b) * E + e] += base;
    }
  }
}

template <typename IdT>
__global__ void __launch_bounds__(256)
    moe_count_scatter_sm120_kernel(int32_t* __restrict__ sorted_e,
                                   int32_t* __restrict__ sorted_tok,
                                   float* __restrict__ sorted_wts,
                                   const int32_t* __restrict__ block_hist,
                                   const IdT* __restrict__ topk_ids,
                                   const float* __restrict__ topk_weights,
                                   int S, int E, int topk, int chunk_size) {
  __shared__ int32_t s_off[2048];
  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  const int32_t* src = block_hist + static_cast<int64_t>(b) * E;
  for (int e = tid; e < E; e += blockDim.x) s_off[e] = src[e];
  __syncthreads();

  const int start = b * chunk_size;
  const int end = min(start + chunk_size, S);
  for (int i = start + tid; i < end; i += blockDim.x) {
    IdT raw_e = topk_ids[i];
    bool valid = (raw_e >= 0 && raw_e < static_cast<IdT>(E));
    int32_t e = valid ? static_cast<int32_t>(raw_e) : 0;
    int32_t pos = atomicAdd(&s_off[e], 1);
    sorted_e[pos] = e;
    sorted_tok[pos] = i / topk;
    sorted_wts[pos] = valid ? topk_weights[i] : 0.0f;
  }
}

// ============================================================================
// 8B. SM120a Fused GDP Prefill Conv1d (W=4, SiLU) + Split + Transpose +
//     L2Norm(Q, K) + ConvState Update + Gates Expansion
// ============================================================================
__global__ void __launch_bounds__(128)
    gdp_conv1d_qkv_prep_sm120_kernel(
        __nv_bfloat16* __restrict__ q_norm,
        __nv_bfloat16* __restrict__ k_exp,
        __nv_bfloat16* __restrict__ v_exp,
        const __nv_bfloat16* __restrict__ conv_state,
        const __nv_bfloat16* __restrict__ mixed_qkv,
        const __nv_bfloat16* __restrict__ conv_weight,
        const int32_t* __restrict__ query_start_loc,
        const int32_t* __restrict__ state_indices,
        const bool* __restrict__ has_initial_state,
        int64_t stride_qkv_tok, int64_t stride_cw_dim, int64_t stride_cw_w,
        int64_t stride_cs_seq, int64_t stride_cs_dim, int64_t stride_cs_tok,
        int T, int num_seqs, int H, int Hh, int null_block_id) {
  constexpr int T_TILE = 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_k_groups = H * Hh;
  const int total_groups = H + total_k_groups + total_k_groups;
  const int g = blockIdx.y * 4 + warp;
  if (g >= total_groups) return;

  const int t0 = blockIdx.x * T_TILE;
  if (t0 >= T) return;
  const int t1 = min(t0 + T_TILE, T);

  const int q_dim = H * 128;
  const int k_dim = total_k_groups * 128;

  const bool is_q = (g < H);
  const bool is_k = (!is_q && g < H + total_k_groups);
  const int n_elems = (is_q || is_k) ? 4 : 2;
  int h, hh, col_base;
  if (is_q) {
    h = g;
    hh = 0;
    col_base = h * 128;
  } else if (is_k) {
    int idx = g - H;
    h = idx / Hh;
    hh = idx - h * Hh;
    col_base = q_dim + idx * 128;
  } else {
    int idx = g - H - total_k_groups;
    h = idx / Hh;
    hh = idx - h * Hh;
    col_base = q_dim + k_dim + idx * 64;
  }
  const int c0 = col_base + lane * n_elems;

  // Load conv filter weights once per thread into registers
  float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < n_elems) {
      const __nv_bfloat16* cw =
          conv_weight + static_cast<int64_t>(c0 + j) * stride_cw_dim;
      w0[j] = __bfloat162float(cw[0 * stride_cw_w]);
      w1[j] = __bfloat162float(cw[1 * stride_cw_w]);
      w2[j] = __bfloat162float(cw[2 * stride_cw_w]);
      w3[j] = __bfloat162float(cw[3 * stride_cw_w]);
    } else {
      w0[j] = w1[j] = w2[j] = w3[j] = 0.0f;
    }
  }

  // Locate sequence covering t0 (skip empty sequences)
  int seq_idx = 0;
  while (seq_idx < num_seqs && query_start_loc[seq_idx + 1] <= t0) {
    ++seq_idx;
  }
  if (seq_idx >= num_seqs) return;

  int bos = query_start_loc[seq_idx];
  int eos = query_start_loc[seq_idx + 1];
  int slot = state_indices[seq_idx];
  bool has_is = has_initial_state[seq_idx] && (slot != null_block_id);

  // Initialize shift registers x_m3, x_m2, x_m1 at t == t0
  float x_m3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float x_m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float x_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto load_hist = [&](int cur_t) {
    const int rel = cur_t - bos;
    const __nv_bfloat16* cs_base =
        conv_state + static_cast<int64_t>(slot) * stride_cs_seq;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < n_elems) {
        const int c = c0 + j;
        const int64_t cs_c = static_cast<int64_t>(c) * stride_cs_dim;
        if (rel >= 3) {
          x_m3[j] = __bfloat162float(
              mixed_qkv[static_cast<int64_t>(cur_t - 3) * stride_qkv_tok + c]);
        } else if (has_is) {
          x_m3[j] = __bfloat162float(
              cs_base[cs_c + static_cast<int64_t>(rel) * stride_cs_tok]);
        } else {
          x_m3[j] = 0.0f;
        }
        if (rel >= 2) {
          x_m2[j] = __bfloat162float(
              mixed_qkv[static_cast<int64_t>(cur_t - 2) * stride_qkv_tok + c]);
        } else if (has_is) {
          x_m2[j] = __bfloat162float(
              cs_base[cs_c + static_cast<int64_t>(rel + 1) * stride_cs_tok]);
        } else {
          x_m2[j] = 0.0f;
        }
        if (rel >= 1) {
          x_m1[j] = __bfloat162float(
              mixed_qkv[static_cast<int64_t>(cur_t - 1) * stride_qkv_tok + c]);
        } else if (has_is) {
          x_m1[j] = __bfloat162float(
              cs_base[cs_c + static_cast<int64_t>(rel + 2) * stride_cs_tok]);
        } else {
          x_m1[j] = 0.0f;
        }
      }
    }
  };
  load_hist(t0);

  for (int t = t0; t < t1; ++t) {
    if (t >= eos) {
      ++seq_idx;
      while (seq_idx < num_seqs && query_start_loc[seq_idx + 1] <= t) {
        ++seq_idx;
      }
      if (seq_idx >= num_seqs) break;
      bos = query_start_loc[seq_idx];
      eos = query_start_loc[seq_idx + 1];
      slot = state_indices[seq_idx];
      has_is = has_initial_state[seq_idx] && (slot != null_block_id);
      load_hist(t);
    }

    float x_cur[4];
    float y_val[4];
    float sq_sum = 0.0f;
    const __nv_bfloat16* x_row =
        mixed_qkv + static_cast<int64_t>(t) * stride_qkv_tok + c0;
    if (is_q || is_k) {
      const uint2 raw_u2 = *reinterpret_cast<const uint2*>(x_row);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_u2);
      float2 f0 = __bfloat1622float2(b2[0]);
      float2 f1 = __bfloat1622float2(b2[1]);
      x_cur[0] = f0.x;
      x_cur[1] = f0.y;
      x_cur[2] = f1.x;
      x_cur[3] = f1.y;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float acc = fmaf(w3[j], x_cur[j],
                         fmaf(w2[j], x_m1[j],
                              fmaf(w1[j], x_m2[j], w0[j] * x_m3[j])));
        float s = acc / (1.0f + expf(-acc));
        // Round to BF16 to match causal_conv1d_fn -> l2norm_fwd boundary
        float v = __bfloat162float(__float2bfloat16(s));
        y_val[j] = v;
        sq_sum = fmaf(v, v, sq_sum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
      }
      const float rstd = rsqrtf(sq_sum + 1e-6f);
      __nv_bfloat162 out_b2[2];
      out_b2[0] = __floats2bfloat162_rn(y_val[0] * rstd, y_val[1] * rstd);
      out_b2[1] = __floats2bfloat162_rn(y_val[2] * rstd, y_val[3] * rstd);
      const uint2 out_u2 = *reinterpret_cast<const uint2*>(out_b2);
      if (is_q) {
        const int64_t o_off =
            (static_cast<int64_t>(t) * H + h) * 128 + lane * 4;
        *reinterpret_cast<uint2*>(q_norm + o_off) = out_u2;
      } else {
        const int64_t o_off =
            (static_cast<int64_t>(t * Hh + hh) * H + h) * 128 + lane * 4;
        *reinterpret_cast<uint2*>(k_exp + o_off) = out_u2;
      }
    } else {
      const __nv_bfloat162 raw_b2 = *reinterpret_cast<const __nv_bfloat162*>(x_row);
      float2 f0 = __bfloat1622float2(raw_b2);
      x_cur[0] = f0.x;
      x_cur[1] = f0.y;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float acc = fmaf(w3[j], x_cur[j],
                         fmaf(w2[j], x_m1[j],
                              fmaf(w1[j], x_m2[j], w0[j] * x_m3[j])));
        y_val[j] = acc / (1.0f + expf(-acc));
      }
      const __nv_bfloat162 out_b2 = __floats2bfloat162_rn(y_val[0], y_val[1]);
      const int64_t o_off =
          (static_cast<int64_t>(t * Hh + hh) * H + h) * 64 + lane * 2;
      *reinterpret_cast<__nv_bfloat162*>(v_exp + o_off) = out_b2;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x_m3[j] = x_m2[j];
      x_m2[j] = x_m1[j];
      x_m1[j] = x_cur[j];
    }
  }
}

// Separate race-free conv_state update (runs after gdp_conv1d_qkv_prep_sm120_kernel)
__global__ void __launch_bounds__(256)
    gdp_conv1d_state_write_sm120_kernel(
        __nv_bfloat16* __restrict__ conv_state,
        const __nv_bfloat16* __restrict__ mixed_qkv,
        const int32_t* __restrict__ query_start_loc,
        const int32_t* __restrict__ state_indices,
        const bool* __restrict__ has_initial_state,
        int64_t stride_qkv_tok, int64_t stride_cs_seq, int64_t stride_cs_dim,
        int64_t stride_cs_tok, int DIM, int num_seqs, int null_block_id) {
  const int seq = blockIdx.y;
  if (seq >= num_seqs) return;
  const int slot = state_indices[seq];
  if (slot == null_block_id) return;
  const int bos = query_start_loc[seq];
  const int eos = query_start_loc[seq + 1];
  if (eos <= bos) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= DIM) return;
  const bool has_is = has_initial_state[seq];
  __nv_bfloat16* cs = conv_state + static_cast<int64_t>(slot) * stride_cs_seq +
                      static_cast<int64_t>(c) * stride_cs_dim;
  __nv_bfloat16 out_s[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int pos = eos - 3 + k;
    if (pos >= bos) {
      out_s[k] = mixed_qkv[static_cast<int64_t>(pos) * stride_qkv_tok + c];
    } else if (has_is) {
      out_s[k] = cs[static_cast<int64_t>(3 + (pos - bos)) * stride_cs_tok];
    } else {
      out_s[k] = __float2bfloat16(0.0f);
    }
  }
  cs[0 * stride_cs_tok] = out_s[0];
  cs[1 * stride_cs_tok] = out_s[1];
  cs[2 * stride_cs_tok] = out_s[2];
}

__global__ void __launch_bounds__(256)
    gdp_gates_expand_sm120_kernel(
        float* __restrict__ g_exp, float* __restrict__ beta_exp,
        const __nv_bfloat16* __restrict__ decay,
        const __nv_bfloat16* __restrict__ beta_logits,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        int64_t dec_s0, int64_t dec_s1, int64_t beta_s0, int64_t beta_s1,
        int64_t beta_s2, float lower_bound, bool has_lower_bound, int T, int H,
        int Hh) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * H;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / H);
  const int h = static_cast<int>(idx - static_cast<int64_t>(t) * H);

  const float x =
      __bfloat162float(decay[static_cast<int64_t>(t) * dec_s0 + h * dec_s1]) +
      dt_bias[h];
  const float sp = (x > 20.0f) ? x : log1pf(expf(x));
  float g = -expf(a_log[h]) * sp;
  if (has_lower_bound) g = fmaxf(g, lower_bound);

  const int64_t base_t = static_cast<int64_t>(t) * Hh;
  const int64_t b_src_base =
      static_cast<int64_t>(t) * beta_s0 + static_cast<int64_t>(h) * beta_s1;
  for (int hh = 0; hh < Hh; ++hh) {
    const int64_t dst = (base_t + hh) * H + h;
    g_exp[dst] = (hh == 0) ? g : 0.0f;
    const float bl =
        __bfloat162float(beta_logits[b_src_base + hh * beta_s2]);
    beta_exp[dst] = 1.0f / (1.0f + expf(-bl));
  }
}

// ============================================================================
// 9. SM120a Fused Gated DeltaProduct Decode Prep (width-4 causal conv1d
//    update + decay/beta BF16 GEMV in ONE PDL-chained kernel!)
// ============================================================================
template <typename ActT, int TILE_M, bool IS_SPEC, bool USE_SMEM_X>
__global__ void __launch_bounds__(128)
    gdn_decode_prep_sm120_kernel(
        ActT* __restrict__ mixed_qkv, ActT* __restrict__ conv_state,
        const ActT* __restrict__ conv_weight,
        const int32_t* __restrict__ state_indices,
        const ActT* __restrict__ hidden_states,
        const ActT* __restrict__ decay_beta_weight,
        ActT* __restrict__ decay_beta_out,
        const int32_t* __restrict__ query_start_loc,
        const int32_t* __restrict__ num_accepted_tokens,
        int64_t stride_qkv_tok, int64_t stride_cs_seq, int64_t stride_cs_dim,
        int64_t stride_cs_tok, int64_t stride_cw_dim, int64_t stride_cw_w,
        int64_t stride_h_tok, int64_t stride_dbw_row, int64_t stride_dbo_tok,
        int num_seqs, int num_tokens, int num_conv_ctas, int conv_blocks,
        int DIM, int K, int num_rows, int null_block_id) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;

  if (bid < num_conv_ctas) {
    const int seq = bid / conv_blocks;
    const int c_blk = bid - seq * conv_blocks;
    const int c = c_blk * 128 + tid;
    if (c >= DIM) {
      vllm::pdl::pdl_launch_dependents();
      return;
    }

    // Prefetch conv filter weights before pdl_wait (independent of wqkv_gate!)
    const ActT* cw = conv_weight + static_cast<int64_t>(c) * stride_cw_dim;
    const float w0 = act_to_float<ActT>(cw[0 * stride_cw_w]);
    const float w1 = act_to_float<ActT>(cw[1 * stride_cw_w]);
    const float w2 = act_to_float<ActT>(cw[2 * stride_cw_w]);
    const float w3 = act_to_float<ActT>(cw[3 * stride_cw_w]);

    vllm::pdl::pdl_wait();

    const int64_t slot = static_cast<int64_t>(state_indices[seq]);
    if (slot == static_cast<int64_t>(null_block_id)) {
      vllm::pdl::pdl_launch_dependents();
      return;
    }

    int64_t q_start, seqlen, offset;
    if constexpr (IS_SPEC) {
      q_start = static_cast<int64_t>(query_start_loc[seq]);
      seqlen = static_cast<int64_t>(query_start_loc[seq + 1]) - q_start;
      offset = static_cast<int64_t>(num_accepted_tokens[seq]) - 1;
    } else {
      q_start = static_cast<int64_t>(seq);
      seqlen = 1;
      offset = 0;
    }
    if (seqlen <= 0 || offset < 0) {
      vllm::pdl::pdl_launch_dependents();
      return;
    }

    ActT* cs_base = conv_state + slot * stride_cs_seq +
                    static_cast<int64_t>(c) * stride_cs_dim;
    ActT* cs_prior = cs_base + offset * stride_cs_tok;
    ActT s0 = cs_prior[0];
    ActT s1 = cs_prior[stride_cs_tok];
    ActT s2 = cs_prior[2 * stride_cs_tok];
    cs_base[0] = s1;
    cs_base[stride_cs_tok] = s2;

    for (int64_t t = 0; t < seqlen; ++t) {
      ActT* xp = mixed_qkv + (q_start + t) * stride_qkv_tok + c;
      ActT xv = *xp;
      cs_base[(2 + t) * stride_cs_tok] = xv;
      float acc = act_to_float<ActT>(s0) * w0;
      acc = fmaf(act_to_float<ActT>(s1), w1, acc);
      acc = fmaf(act_to_float<ActT>(s2), w2, acc);
      acc = fmaf(act_to_float<ActT>(xv), w3, acc);
      acc = acc / (1.0f + expf(-acc));
      *xp = float_to_act<ActT>(acc);
      s0 = s1;
      s1 = s2;
      s2 = xv;
    }
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  // Decay/beta BF16 GEMV CTAs: 4 warps/CTA = 4 output rows
  const int gemv_bid = bid - num_conv_ctas;
  const int n_ctas = (num_rows + 3) >> 2;
  const int n_blk = gemv_bid % n_ctas;
  const int m0 = (gemv_bid / n_ctas) * TILE_M;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = n_blk * 4 + warp;

  extern __shared__ uint4 smem_h[];
  const int k_u4 = (K * static_cast<int>(sizeof(ActT))) >> 4;
  if constexpr (USE_SMEM_X) {
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < num_tokens) {
        const uint4* src = reinterpret_cast<const uint4*>(
            hidden_states + static_cast<int64_t>(m0 + m) * stride_h_tok);
        uint4* dst = smem_h + m * k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) {
          dst[idx] = src[idx];
        }
      }
    }
    __syncthreads();
  }

  if (row >= num_rows) {
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(
      decay_beta_weight + static_cast<int64_t>(row) * stride_dbw_row);
  float acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

  for (int i = lane; i < k_u4; i += 32) {
    uint4 wv = vllm::pdl::ld_global_cs_u4(w_u4 + i);
    float2 wf0 = act2_to_float2<ActT>(wv.x);
    float2 wf1 = act2_to_float2<ActT>(wv.y);
    float2 wf2 = act2_to_float2<ActT>(wv.z);
    float2 wf3 = act2_to_float2<ActT>(wv.w);
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < num_tokens) {
        uint4 hv;
        if constexpr (USE_SMEM_X) {
          hv = smem_h[m * k_u4 + i];
        } else {
          const uint4* h_u4 = reinterpret_cast<const uint4*>(
              hidden_states + static_cast<int64_t>(m0 + m) * stride_h_tok);
          hv = h_u4[i];
        }
        float2 hf0 = act2_to_float2<ActT>(hv.x);
        float2 hf1 = act2_to_float2<ActT>(hv.y);
        float2 hf2 = act2_to_float2<ActT>(hv.z);
        float2 hf3 = act2_to_float2<ActT>(hv.w);
        acc[m] = fmaf(wf0.x, hf0.x, fmaf(wf0.y, hf0.y, acc[m]));
        acc[m] = fmaf(wf1.x, hf1.x, fmaf(wf1.y, hf1.y, acc[m]));
        acc[m] = fmaf(wf2.x, hf2.x, fmaf(wf2.y, hf2.y, acc[m]));
        acc[m] = fmaf(wf3.x, hf3.x, fmaf(wf3.y, hf3.y, acc[m]));
      }
    }
  }

#pragma unroll
  for (int m = 0; m < TILE_M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0 && (m0 + m < num_tokens)) {
      decay_beta_out[static_cast<int64_t>(m0 + m) * stride_dbo_tok + row] =
          float_to_act<ActT>(s);
    }
  }
  vllm::pdl::pdl_launch_dependents();
}

// ============================================================================
// 10. SM120a BF16 W16A16 Small-M Decode GEMV (SMEM-staged x, evict_first w,
//     exact FP32 accumulation, optional FP32 output for router gate!)
// ============================================================================
template <int TILE_M, bool USE_SMEM_X, bool OUT_FP32>
__global__ void __launch_bounds__(128)
    bf16_w16a16_gemv_sm120_kernel(
        void* __restrict__ out_ptr, const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ weight, int64_t stride_x,
        int64_t stride_w, int64_t stride_o, int M, int N, int K) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 4 + warp;
  const int m0 = blockIdx.y * TILE_M;

  extern __shared__ uint4 smem_bf16_x[];
  const int k_u4 = K >> 3;  // K / 8 BF16 elements per uint4

  vllm::pdl::pdl_wait();

  if constexpr (USE_SMEM_X) {
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < M) {
        const uint4* src = reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(m0 + m) * stride_x);
        uint4* dst = smem_bf16_x + m * k_u4;
        for (int idx = tid; idx < k_u4; idx += 128) {
          dst[idx] = src[idx];
        }
      }
    }
    __syncthreads();
  }

  if (row >= N) {
    vllm::pdl::pdl_launch_dependents();
    return;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(
      weight + static_cast<int64_t>(row) * stride_w);
  float acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

  for (int i = lane; i < k_u4; i += 32) {
    uint4 wv = vllm::pdl::ld_global_cs_u4(w_u4 + i);
    float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m0 + m < M) {
        uint4 xv;
        if constexpr (USE_SMEM_X) {
          xv = smem_bf16_x[m * k_u4 + i];
        } else {
          const uint4* x_u4 = reinterpret_cast<const uint4*>(
              x + static_cast<int64_t>(m0 + m) * stride_x);
          xv = x_u4[i];
        }
        float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
        acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
        acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
        acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
      }
    }
  }

#pragma unroll
  for (int m = 0; m < TILE_M; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0 && (m0 + m < M)) {
      const int64_t o_idx = static_cast<int64_t>(m0 + m) * stride_o + row;
      if constexpr (OUT_FP32) {
        static_cast<float*>(out_ptr)[o_idx] = s;
      } else {
        static_cast<__nv_bfloat16*>(out_ptr)[o_idx] = __float2bfloat16(s);
      }
    }
  }
  vllm::pdl::pdl_launch_dependents();
}

}  // namespace vllm::basalt_sm120

// ============================================================================
// C++ Entry Points (torch::stable::Tensor)
// ============================================================================

template <typename ActT, typename IdT, bool SWIZZLED_SF>
static void launch_mxfp4_moe_clamped_relu2_swiz(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w2_fp4,
    torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, int M, int N, int K, int E, int topk,
    int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes, int64_t w2_expert_bytes,
    int64_t w2_sf_expert_bytes, float clamp_scale,
    std::optional<torch::stable::Tensor> const& meta_ws,
    const ActT* norm_weight_ptr, float norm_eps, cudaStream_t stream) {
  const int S = M * topk;
  const int num_k_tiles = ((K >> 5) + 3) >> 2;
  const int num_n_tiles = ((N >> 5) + 3) >> 2;
  if (M >= 2 && meta_ws.has_value() && S <= 512 && K <= 4096) {
    const int meta_header_ints = ((3 * S + 4) + 3) & ~3;
    const int64_t needed_ints =
        static_cast<int64_t>(meta_header_ints) + static_cast<int64_t>(M) * K;
    STD_TORCH_CHECK(meta_ws->numel() >= needed_ints,
                    "mxfp4_w4a16_moe_clamped_relu2_sm120: meta_ws too small");
    int32_t* meta_i32 = static_cast<int32_t*>(meta_ws->data_ptr());
    float* out_f32 = reinterpret_cast<float*>(meta_i32 + meta_header_ints);

    int P = 1;
    while (P < S) P <<= 1;

    cudaError_t err0 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_moe_group_experts_kernel<IdT>, dim3(1),
        dim3(128), 0, stream, meta_i32, out_f32,
        static_cast<const IdT*>(topk_ids.data_ptr()), S, P, E, M * K);
    STD_TORCH_CHECK(err0 == cudaSuccess,
                    "mxfp4_moe_group_experts launch failed: ",
                    cudaGetErrorString(err0));

    dim3 grid1((N + 15) / 16, S);
    size_t smem_bytes = static_cast<size_t>(4 * K) * sizeof(ActT);
    cudaError_t err1 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w1_grouped_kernel<ActT,
                                                              SWIZZLED_SF>,
        grid1, dim3(128), smem_bytes, stream,
        static_cast<ActT*>(workspace_inter.data_ptr()),
        static_cast<const ActT*>(a.data_ptr()),
        static_cast<const uint8_t*>(w1_fp4.data_ptr()),
        static_cast<const uint8_t*>(w1_sf.data_ptr()), meta_i32, S, N, K, topk,
        w1_expert_bytes, w1_sf_expert_bytes, num_k_tiles, clamp_scale);
    STD_TORCH_CHECK(err1 == cudaSuccess,
                    "mxfp4_w4a16_moe_w1_grouped launch failed: ",
                    cudaGetErrorString(err1));

    dim3 grid2(K, S);
    cudaError_t err2 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w2_grouped_kernel<ActT, SWIZZLED_SF,
                                                              1>,
        grid2, dim3(128), 0, stream, out_f32,
        static_cast<const ActT*>(workspace_inter.data_ptr()),
        static_cast<const uint8_t*>(w2_fp4.data_ptr()),
        static_cast<const uint8_t*>(w2_sf.data_ptr()),
        static_cast<const float*>(topk_weights_f32.data_ptr()), meta_i32, S, N,
        K, topk, w2_expert_bytes, w2_sf_expert_bytes, num_n_tiles);
    STD_TORCH_CHECK(err2 == cudaSuccess,
                    "mxfp4_w4a16_moe_w2_grouped launch failed: ",
                    cudaGetErrorString(err2));

    if (norm_weight_ptr != nullptr && K <= 4096) {
      cudaError_t err3 = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp4_moe_f32_to_rmsnorm_act_kernel<ActT>,
          dim3(M), dim3(256), 0, stream, static_cast<ActT*>(out.data_ptr()),
          out_f32, norm_weight_ptr, norm_eps, K);
      STD_TORCH_CHECK(err3 == cudaSuccess,
                      "mxfp4_moe_f32_to_rmsnorm_act launch failed: ",
                      cudaGetErrorString(err3));
    } else {
      dim3 grid3((M * K + 255) / 256);
      cudaError_t err3 = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::mxfp4_moe_f32_to_act_kernel<ActT>, grid3,
          dim3(256), 0, stream, static_cast<ActT*>(out.data_ptr()), out_f32,
          M * K);
      STD_TORCH_CHECK(err3 == cudaSuccess,
                      "mxfp4_moe_f32_to_act launch failed: ",
                      cudaGetErrorString(err3));
    }
    return;
  }

  dim3 grid1((N + 15) / 16, S);
  dim3 block1(128);
  cudaError_t err1;
  if (K <= 4096) {
    size_t smem_bytes = static_cast<size_t>(K) * sizeof(ActT);
    err1 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<
            ActT, IdT, true, SWIZZLED_SF>,
        grid1, block1, smem_bytes, stream,
        static_cast<ActT*>(workspace_inter.data_ptr()),
        static_cast<const ActT*>(a.data_ptr()),
        static_cast<const uint8_t*>(w1_fp4.data_ptr()),
        static_cast<const uint8_t*>(w1_sf.data_ptr()),
        static_cast<const IdT*>(topk_ids.data_ptr()), M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, num_k_tiles, clamp_scale);
  } else {
    err1 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_w4a16_moe_w1_clamped_relu2_kernel<
            ActT, IdT, false, SWIZZLED_SF>,
        grid1, block1, 0, stream,
        static_cast<ActT*>(workspace_inter.data_ptr()),
        static_cast<const ActT*>(a.data_ptr()),
        static_cast<const uint8_t*>(w1_fp4.data_ptr()),
        static_cast<const uint8_t*>(w1_sf.data_ptr()),
        static_cast<const IdT*>(topk_ids.data_ptr()), M, N, K, E, topk,
        w1_expert_bytes, w1_sf_expert_bytes, num_k_tiles, clamp_scale);
  }
  STD_TORCH_CHECK(err1 == cudaSuccess,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120 W1 launch failed: ",
                  cudaGetErrorString(err1));

  dim3 grid2(K, M);
  dim3 block2(128);
  cudaError_t err2 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::mxfp4_w4a16_moe_w2_reduce_kernel<ActT, IdT,
                                                           SWIZZLED_SF>,
      grid2, block2, 0, stream, static_cast<ActT*>(out.data_ptr()),
      static_cast<const ActT*>(workspace_inter.data_ptr()),
      static_cast<const uint8_t*>(w2_fp4.data_ptr()),
      static_cast<const uint8_t*>(w2_sf.data_ptr()),
      static_cast<const IdT*>(topk_ids.data_ptr()),
      static_cast<const float*>(topk_weights_f32.data_ptr()), M, N, K, E, topk,
      w2_expert_bytes, w2_sf_expert_bytes, num_n_tiles);
  STD_TORCH_CHECK(err2 == cudaSuccess,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120 W2 launch failed: ",
                  cudaGetErrorString(err2));
  if (norm_weight_ptr != nullptr && K <= 4096) {
    cudaError_t err3 = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp4_moe_rmsnorm_inplace_kernel<ActT>, dim3(M),
        dim3(256), 0, stream, static_cast<ActT*>(out.data_ptr()),
        norm_weight_ptr, norm_eps, K);
    STD_TORCH_CHECK(err3 == cudaSuccess,
                    "mxfp4_moe_rmsnorm_inplace launch failed: ",
                    cudaGetErrorString(err3));
  }
}

template <typename ActT, typename IdT>
static void launch_mxfp4_moe_clamped_relu2_impl(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w2_fp4,
    torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, int M, int N, int K, int E, int topk,
    int64_t w1_expert_bytes, int64_t w1_sf_expert_bytes, int64_t w2_expert_bytes,
    int64_t w2_sf_expert_bytes, float clamp_scale,
    std::optional<torch::stable::Tensor> const& meta_ws, bool sf_is_swizzled,
    std::optional<torch::stable::Tensor> const& norm_weight, float norm_eps,
    cudaStream_t stream) {
  const ActT* nw_ptr =
      norm_weight.has_value()
          ? static_cast<const ActT*>(norm_weight->data_ptr())
          : nullptr;
  if (sf_is_swizzled) {
    launch_mxfp4_moe_clamped_relu2_swiz<ActT, IdT, true>(
        out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_weights_f32,
        topk_ids, M, N, K, E, topk, w1_expert_bytes, w1_sf_expert_bytes,
        w2_expert_bytes, w2_sf_expert_bytes, clamp_scale, meta_ws, nw_ptr,
        norm_eps, stream);
  } else {
    launch_mxfp4_moe_clamped_relu2_swiz<ActT, IdT, false>(
        out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_weights_f32,
        topk_ids, M, N, K, E, topk, w1_expert_bytes, w1_sf_expert_bytes,
        w2_expert_bytes, w2_sf_expert_bytes, clamp_scale, meta_ws, nw_ptr,
        norm_eps, stream);
  }
}

void mxfp4_w4a16_moe_clamped_relu2_sm120(
    torch::stable::Tensor& out, torch::stable::Tensor& workspace_inter,
    torch::stable::Tensor const& a, torch::stable::Tensor const& w1_fp4,
    torch::stable::Tensor const& w1_sf, torch::stable::Tensor const& w2_fp4,
    torch::stable::Tensor const& w2_sf,
    torch::stable::Tensor const& topk_weights_f32,
    torch::stable::Tensor const& topk_ids, double clamp_scale,
    std::optional<torch::stable::Tensor> const& meta_ws, bool sf_is_swizzled,
    std::optional<torch::stable::Tensor> const& norm_weight, double norm_eps) {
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
  STD_TORCH_CHECK(w1_fp4.size(2) * 2 == K,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: w1 shape mismatch");
  STD_TORCH_CHECK(w2_fp4.size(1) == K && w2_fp4.size(2) * 2 == N,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: w2 shape mismatch");
  if (!sf_is_swizzled) {
    STD_TORCH_CHECK(w1_sf.size(2) * 32 == K && w2_sf.size(2) * 32 == N,
                    "mxfp4_w4a16_moe_clamped_relu2_sm120: sf shape mismatch");
  }
  STD_TORCH_CHECK(topk_weights_f32.scalar_type() == ScalarType::Float,
                  "mxfp4_w4a16_moe_clamped_relu2_sm120: topk_weights must be float32");
  if (norm_weight.has_value()) {
    STD_TORCH_CHECK(norm_weight->is_cuda() &&
                        norm_weight->scalar_type() == a.scalar_type() &&
                        norm_weight->numel() == K,
                    "mxfp4_w4a16_moe_clamped_relu2_sm120: norm_weight mismatch");
  }

  const int64_t w1_expert_bytes = w1_fp4.stride(0);
  const int64_t w1_sf_expert_bytes = w1_sf.stride(0);
  const int64_t w2_expert_bytes = w2_fp4.stride(0);
  const int64_t w2_sf_expert_bytes = w2_sf.stride(0);
  const float cs = static_cast<float>(clamp_scale);
  const float ne = static_cast<float>(norm_eps);

  torch::stable::accelerator::DeviceGuard device_guard(a.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(a.get_device_index());

  if (a.scalar_type() == ScalarType::BFloat16) {
    if (topk_ids.scalar_type() == ScalarType::Int) {
      launch_mxfp4_moe_clamped_relu2_impl<__nv_bfloat16, int32_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, meta_ws,
          sf_is_swizzled, norm_weight, ne, stream);
    } else {
      launch_mxfp4_moe_clamped_relu2_impl<__nv_bfloat16, int64_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, meta_ws,
          sf_is_swizzled, norm_weight, ne, stream);
    }
  } else if (a.scalar_type() == ScalarType::Half) {
    if (topk_ids.scalar_type() == ScalarType::Int) {
      launch_mxfp4_moe_clamped_relu2_impl<__half, int32_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, meta_ws,
          sf_is_swizzled, norm_weight, ne, stream);
    } else {
      launch_mxfp4_moe_clamped_relu2_impl<__half, int64_t>(
          out, workspace_inter, a, w1_fp4, w1_sf, w2_fp4, w2_sf,
          topk_weights_f32, topk_ids, M, N, K, E, topk, w1_expert_bytes,
          w1_sf_expert_bytes, w2_expert_bytes, w2_sf_expert_bytes, cs, meta_ws,
          sf_is_swizzled, norm_weight, ne, stream);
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
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7) == 0,
                  "mxfp8_quantize_swizzled_sm120: misaligned pointer");
  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int k_sf_padded = num_k_tiles * 4;
  const int num_m_tiles = (M + 127) >> 7;
  const int m_padded = num_m_tiles * 128;

  dim3 grid((k_sf_padded + 31) >> 5, m_padded);
  dim3 block(128);

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__nv_bfloat16,
                                                             false>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __nv_bfloat16*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles, 0.0f, 0.0f);
  } else if (x.scalar_type() == ScalarType::Half) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__half, false>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __half*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles, 0.0f, 0.0f);
  } else {
    STD_TORCH_CHECK(false,
                    "mxfp8_quantize_swizzled_sm120 only supports bf16/fp16");
  }
}

void clamped_relu2_mxfp8_quantize_swizzled_sm120(
    torch::stable::Tensor& out_fp8, torch::stable::Tensor& out_sf_swizzled,
    torch::stable::Tensor const& x, double clamp_scale) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && out_fp8.is_cuda() && out_sf_swizzled.is_cuda(),
                  "clamped_relu2_mxfp8_quantize_swizzled_sm120: need CUDA");
  STD_TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
                  "clamped_relu2_mxfp8_quantize_swizzled_sm120: need 2D contig");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  if (M == 0) return;
  STD_TORCH_CHECK(K % 32 == 0,
                  "clamped_relu2_mxfp8_quantize_swizzled_sm120: K % 32 != 0");
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7) == 0,
                  "clamped_relu2_mxfp8_quantize_swizzled_sm120: misaligned");
  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int k_sf_padded = num_k_tiles * 4;
  const int num_m_tiles = (M + 127) >> 7;
  const int m_padded = num_m_tiles * 128;
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;

  dim3 grid((k_sf_padded + 31) >> 5, m_padded);
  dim3 block(128);

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__nv_bfloat16,
                                                             true>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __nv_bfloat16*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles, cs, inv_cs);
  } else if (x.scalar_type() == ScalarType::Half) {
    vllm::basalt_sm120::mxfp8_quantize_swizzled_sm120_kernel<__half, true>
        <<<grid, block, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf_swizzled.data_ptr()),
            static_cast<const __half*>(x.data_ptr()), M, K, num_k_blocks,
            num_k_tiles, cs, inv_cs);
  } else {
    STD_TORCH_CHECK(
        false,
        "clamped_relu2_mxfp8_quantize_swizzled_sm120 only supports bf16/fp16");
  }
}

template <typename ActT, int TILE_M, bool HAS_BIAS, bool FUSE_CLAMP>
static void launch_mxfp8_gemv_smem_dispatch(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp8,
    torch::stable::Tensor const& w_sf_swizzled, const ActT* bias_ptr, int M,
    int N, int K, int num_k_tiles, float clamp_scale, cudaStream_t stream) {
  dim3 grid((N + 3) / 4, (M + TILE_M - 1) / TILE_M);
  dim3 block(128);
  const size_t smem_bytes =
      static_cast<size_t>(TILE_M) * static_cast<size_t>(K) * sizeof(ActT);
  cudaError_t err;
  if (smem_bytes <= 16384) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<ActT, TILE_M,
                                                          HAS_BIAS, true,
                                                          FUSE_CLAMP>,
        grid, block, smem_bytes, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_sf_swizzled.data_ptr()), bias_ptr, M, N,
        K, num_k_tiles, clamp_scale);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::mxfp8_w8a16_gemv_sm120_kernel<ActT, TILE_M,
                                                          HAS_BIAS, false,
                                                          FUSE_CLAMP>,
        grid, block, 0, stream, static_cast<ActT*>(out.data_ptr()),
        static_cast<const ActT*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_sf_swizzled.data_ptr()), bias_ptr, M, N,
        K, num_k_tiles, clamp_scale);
  }
  STD_TORCH_CHECK(err == cudaSuccess, "mxfp8_w8a16_gemv_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

template <typename ActT, int TILE_M>
static void launch_mxfp8_gemv_impl(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp8,
    torch::stable::Tensor const& w_sf_swizzled,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int num_k_tiles, float clamp_scale, cudaStream_t stream) {
  const bool has_bias = bias.has_value();
  const bool fuse_clamp = (clamp_scale > 0.0f);
  const ActT* bias_ptr =
      has_bias ? static_cast<const ActT*>(bias.value().data_ptr()) : nullptr;
  if (has_bias) {
    if (fuse_clamp) {
      launch_mxfp8_gemv_smem_dispatch<ActT, TILE_M, true, true>(
          out, x, w_fp8, w_sf_swizzled, bias_ptr, M, N, K, num_k_tiles,
          clamp_scale, stream);
    } else {
      launch_mxfp8_gemv_smem_dispatch<ActT, TILE_M, true, false>(
          out, x, w_fp8, w_sf_swizzled, bias_ptr, M, N, K, num_k_tiles,
          clamp_scale, stream);
    }
  } else {
    if (fuse_clamp) {
      launch_mxfp8_gemv_smem_dispatch<ActT, TILE_M, false, true>(
          out, x, w_fp8, w_sf_swizzled, bias_ptr, M, N, K, num_k_tiles,
          clamp_scale, stream);
    } else {
      launch_mxfp8_gemv_smem_dispatch<ActT, TILE_M, false, false>(
          out, x, w_fp8, w_sf_swizzled, bias_ptr, M, N, K, num_k_tiles,
          clamp_scale, stream);
    }
  }
}

template <typename ActT>
static void dispatch_mxfp8_gemv_m(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& w_fp8,
    torch::stable::Tensor const& w_sf_swizzled,
    std::optional<torch::stable::Tensor> const& bias, int M, int N, int K,
    int num_k_tiles, float clamp_scale, cudaStream_t stream) {
  if (M == 1) {
    launch_mxfp8_gemv_impl<ActT, 1>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, clamp_scale, stream);
  } else if (M <= 2) {
    launch_mxfp8_gemv_impl<ActT, 2>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, clamp_scale, stream);
  } else if (M <= 4) {
    launch_mxfp8_gemv_impl<ActT, 4>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, clamp_scale, stream);
  } else if (M <= 8) {
    launch_mxfp8_gemv_impl<ActT, 8>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                    num_k_tiles, clamp_scale, stream);
  } else {
    launch_mxfp8_gemv_impl<ActT, 16>(out, x, w_fp8, w_sf_swizzled, bias, M, N,
                                     K, num_k_tiles, clamp_scale, stream);
  }
}

void mxfp8_w8a16_gemv_sm120(torch::stable::Tensor& out,
                            torch::stable::Tensor const& x,
                            torch::stable::Tensor const& w_fp8,
                            torch::stable::Tensor const& w_sf_swizzled,
                            std::optional<torch::stable::Tensor> const& bias,
                            double clamp_scale) {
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
  const float cs = static_cast<float>(clamp_scale);

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  if (x.scalar_type() == ScalarType::BFloat16) {
    dispatch_mxfp8_gemv_m<__nv_bfloat16>(out, x, w_fp8, w_sf_swizzled, bias, M,
                                         N, K, num_k_tiles, cs, stream);
  } else if (x.scalar_type() == ScalarType::Half) {
    dispatch_mxfp8_gemv_m<__half>(out, x, w_fp8, w_sf_swizzled, bias, M, N, K,
                                  num_k_tiles, cs, stream);
  } else {
    STD_TORCH_CHECK(false,
                    "mxfp8_w8a16_gemv_sm120 only supports bf16/fp16");
  }
}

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
  cudaError_t err = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::gdp_decode_sm120_kernel<ActT, IdxT>, grid, block, 0,
      stream, static_cast<ActT*>(out.data_ptr()),
      static_cast<const ActT*>(q.data_ptr()),
      static_cast<const ActT*>(k.data_ptr()),
      static_cast<const ActT*>(v.data_ptr()),
      static_cast<const ActT*>(decay.data_ptr()),
      static_cast<const ActT*>(beta_logits.data_ptr()),
      static_cast<const float*>(a_log.data_ptr()),
      static_cast<const float*>(dt_bias.data_ptr()),
      static_cast<float*>(ssm_state.data_ptr()),
      static_cast<const IdxT*>(state_indices.data_ptr()),
      static_cast<const IdxT*>(query_start_loc.data_ptr()), nacc_ptr,
      out.stride(0), out.stride(1), q.stride(0), q.stride(1), k.stride(0),
      k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
      decay.stride(0), decay.stride(1), beta_logits.stride(0),
      beta_logits.stride(1), beta_logits.stride(2), ssm_state.stride(0),
      ssm_state.stride(1), ssm_state.stride(2), state_indices.stride(0),
      state_indices.stride(1), H, HV, V, Hh, lower_bound, has_lower_bound,
      null_block_id);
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

void rmsnorm_gated_silu_sm120(torch::stable::Tensor& out,
                              torch::stable::Tensor const& x,
                              torch::stable::Tensor const& gate,
                              torch::stable::Tensor const& weight, double eps,
                              int64_t group_size) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && gate.is_cuda() && weight.is_cuda() &&
                      out.is_cuda(),
                  "rmsnorm_gated_silu_sm120: tensors must be CUDA");
  STD_TORCH_CHECK(group_size == 64,
                  "rmsnorm_gated_silu_sm120 currently requires group_size==64");
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  const int D = static_cast<int>(x.size(1));
  STD_TORCH_CHECK(D % 64 == 0 && weight.size(0) == D && gate.size(1) == D,
                  "rmsnorm_gated_silu_sm120: shape mismatch");
  STD_TORCH_CHECK(x.stride(1) == 1 && gate.stride(1) == 1 && out.stride(1) == 1,
                  "rmsnorm_gated_silu_sm120: last dim must be contiguous");

  const int num_groups = D / 64;
  const int total_groups = M * num_groups;
  dim3 grid((total_groups + 3) / 4);
  dim3 block(128);
  const float eps_f = static_cast<float>(eps);

  torch::stable::accelerator::DeviceGuard device_guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  cudaError_t err = cudaErrorInvalidValue;
  if (x.scalar_type() == ScalarType::BFloat16) {
    if (weight.scalar_type() == ScalarType::BFloat16) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::rmsnorm_gated_silu_g64_sm120_kernel<
              __nv_bfloat16, __nv_bfloat16>,
          grid, block, 0, stream, static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.data_ptr()),
          static_cast<const __nv_bfloat16*>(weight.data_ptr()), x.stride(0),
          gate.stride(0), out.stride(0), M, num_groups, eps_f);
    } else if (weight.scalar_type() == ScalarType::Float) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::rmsnorm_gated_silu_g64_sm120_kernel<
              __nv_bfloat16, float>,
          grid, block, 0, stream, static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.data_ptr()),
          static_cast<const float*>(weight.data_ptr()), x.stride(0),
          gate.stride(0), out.stride(0), M, num_groups, eps_f);
    }
  } else if (x.scalar_type() == ScalarType::Half) {
    if (weight.scalar_type() == ScalarType::Half) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::rmsnorm_gated_silu_g64_sm120_kernel<__half,
                                                                  __half>,
          grid, block, 0, stream, static_cast<__half*>(out.data_ptr()),
          static_cast<const __half*>(x.data_ptr()),
          static_cast<const __half*>(gate.data_ptr()),
          static_cast<const __half*>(weight.data_ptr()), x.stride(0),
          gate.stride(0), out.stride(0), M, num_groups, eps_f);
    } else if (weight.scalar_type() == ScalarType::Float) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::rmsnorm_gated_silu_g64_sm120_kernel<__half,
                                                                  float>,
          grid, block, 0, stream, static_cast<__half*>(out.data_ptr()),
          static_cast<const __half*>(x.data_ptr()),
          static_cast<const __half*>(gate.data_ptr()),
          static_cast<const float*>(weight.data_ptr()), x.stride(0),
          gate.stride(0), out.stride(0), M, num_groups, eps_f);
    }
  }
  STD_TORCH_CHECK(err == cudaSuccess,
                  "rmsnorm_gated_silu_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

template <typename OutT>
static void launch_fp8_paged_mqa_logits_impl(
    torch::stable::Tensor& out_logits, torch::stable::Tensor const& q_fp8_u8,
    torch::stable::Tensor const& kv_val_u8,
    torch::stable::Tensor const& kv_scale_f32,
    torch::stable::Tensor const& weights, torch::stable::Tensor const& ctx_lens,
    torch::stable::Tensor const& block_tables,
    std::optional<torch::stable::Tensor> const& indices,
    int64_t scale_region_off, int max_model_len, int n_splits, int next_n,
    bool ctx_per_row, int skip_below_seq_len, cudaStream_t stream) {
  const int rows = static_cast<int>(out_logits.size(0));
  const int max_blocks = static_cast<int>(block_tables.size(1));
  const bool has_indices = indices.has_value();
  const int32_t* idx_ptr =
      has_indices ? static_cast<const int32_t*>(indices->data_ptr()) : nullptr;

  dim3 grid(rows, n_splits);
  dim3 block(256);
  cudaError_t err;
  if (!ctx_per_row && !has_indices && next_n == 4 && (rows % 4 == 0)) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::fp8_paged_mqa_logits_h4_d128_shared_n4_sm120_kernel<
            OutT>,
        dim3(rows / 4, n_splits), block, 0, stream,
        static_cast<OutT*>(out_logits.data_ptr()),
        static_cast<const uint8_t*>(q_fp8_u8.data_ptr()),
        static_cast<const uint8_t*>(kv_val_u8.data_ptr()),
        static_cast<const float*>(kv_scale_f32.data_ptr()),
        static_cast<const float*>(weights.data_ptr()),
        static_cast<const int32_t*>(ctx_lens.data_ptr()),
        static_cast<const int32_t*>(block_tables.data_ptr()),
        q_fp8_u8.stride(0), q_fp8_u8.stride(1), q_fp8_u8.stride(2),
        weights.stride(0), kv_val_u8.stride(0), kv_scale_f32.stride(0),
        scale_region_off, block_tables.stride(0), out_logits.stride(0),
        max_blocks, max_model_len, n_splits, skip_below_seq_len);
  } else if (ctx_per_row) {
    if (has_indices) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::fp8_paged_mqa_logits_h4_d128_sm120_kernel<
              OutT, true, true>,
          grid, block, 0, stream, static_cast<OutT*>(out_logits.data_ptr()),
          static_cast<const uint8_t*>(q_fp8_u8.data_ptr()),
          static_cast<const uint8_t*>(kv_val_u8.data_ptr()),
          static_cast<const float*>(kv_scale_f32.data_ptr()),
          static_cast<const float*>(weights.data_ptr()),
          static_cast<const int32_t*>(ctx_lens.data_ptr()),
          static_cast<const int32_t*>(block_tables.data_ptr()), idx_ptr,
          q_fp8_u8.stride(0), q_fp8_u8.stride(1), q_fp8_u8.stride(2),
          weights.stride(0), kv_val_u8.stride(0), kv_scale_f32.stride(0),
          scale_region_off, block_tables.stride(0), out_logits.stride(0),
          max_blocks, max_model_len, n_splits, next_n, skip_below_seq_len);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::fp8_paged_mqa_logits_h4_d128_sm120_kernel<
              OutT, true, false>,
          grid, block, 0, stream, static_cast<OutT*>(out_logits.data_ptr()),
          static_cast<const uint8_t*>(q_fp8_u8.data_ptr()),
          static_cast<const uint8_t*>(kv_val_u8.data_ptr()),
          static_cast<const float*>(kv_scale_f32.data_ptr()),
          static_cast<const float*>(weights.data_ptr()),
          static_cast<const int32_t*>(ctx_lens.data_ptr()),
          static_cast<const int32_t*>(block_tables.data_ptr()), idx_ptr,
          q_fp8_u8.stride(0), q_fp8_u8.stride(1), q_fp8_u8.stride(2),
          weights.stride(0), kv_val_u8.stride(0), kv_scale_f32.stride(0),
          scale_region_off, block_tables.stride(0), out_logits.stride(0),
          max_blocks, max_model_len, n_splits, next_n, skip_below_seq_len);
    }
  } else {
    if (has_indices) {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::fp8_paged_mqa_logits_h4_d128_sm120_kernel<
              OutT, false, true>,
          grid, block, 0, stream, static_cast<OutT*>(out_logits.data_ptr()),
          static_cast<const uint8_t*>(q_fp8_u8.data_ptr()),
          static_cast<const uint8_t*>(kv_val_u8.data_ptr()),
          static_cast<const float*>(kv_scale_f32.data_ptr()),
          static_cast<const float*>(weights.data_ptr()),
          static_cast<const int32_t*>(ctx_lens.data_ptr()),
          static_cast<const int32_t*>(block_tables.data_ptr()), idx_ptr,
          q_fp8_u8.stride(0), q_fp8_u8.stride(1), q_fp8_u8.stride(2),
          weights.stride(0), kv_val_u8.stride(0), kv_scale_f32.stride(0),
          scale_region_off, block_tables.stride(0), out_logits.stride(0),
          max_blocks, max_model_len, n_splits, next_n, skip_below_seq_len);
    } else {
      err = vllm::pdl::launch_pdl(
          vllm::basalt_sm120::fp8_paged_mqa_logits_h4_d128_sm120_kernel<
              OutT, false, false>,
          grid, block, 0, stream, static_cast<OutT*>(out_logits.data_ptr()),
          static_cast<const uint8_t*>(q_fp8_u8.data_ptr()),
          static_cast<const uint8_t*>(kv_val_u8.data_ptr()),
          static_cast<const float*>(kv_scale_f32.data_ptr()),
          static_cast<const float*>(weights.data_ptr()),
          static_cast<const int32_t*>(ctx_lens.data_ptr()),
          static_cast<const int32_t*>(block_tables.data_ptr()), idx_ptr,
          q_fp8_u8.stride(0), q_fp8_u8.stride(1), q_fp8_u8.stride(2),
          weights.stride(0), kv_val_u8.stride(0), kv_scale_f32.stride(0),
          scale_region_off, block_tables.stride(0), out_logits.stride(0),
          max_blocks, max_model_len, n_splits, next_n, skip_below_seq_len);
    }
  }
  STD_TORCH_CHECK(err == cudaSuccess,
                  "fp8_paged_mqa_logits_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

void fp8_paged_mqa_logits_sm120(
    torch::stable::Tensor& out_logits, torch::stable::Tensor const& q_fp8_u8,
    torch::stable::Tensor const& kv_val_u8,
    torch::stable::Tensor const& kv_scale_f32,
    torch::stable::Tensor const& weights, torch::stable::Tensor const& ctx_lens,
    torch::stable::Tensor const& block_tables,
    std::optional<torch::stable::Tensor> const& indices,
    int64_t scale_region_off, int64_t max_model_len, int64_t n_splits,
    int64_t next_n, bool ctx_per_row, int64_t skip_below_seq_len) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(out_logits.is_cuda() && q_fp8_u8.is_cuda() &&
                      kv_val_u8.is_cuda(),
                  "fp8_paged_mqa_logits_sm120: tensors must be CUDA");
  if (out_logits.size(0) == 0 || max_model_len == 0) return;
  STD_TORCH_CHECK(q_fp8_u8.size(2) == 4 && q_fp8_u8.size(3) == 128,
                  "fp8_paged_mqa_logits_sm120 requires H=4, D=128");
  STD_TORCH_CHECK(q_fp8_u8.stride(3) == 1,
                  "fp8_paged_mqa_logits_sm120 requires contiguous Q last dim");

  torch::stable::accelerator::DeviceGuard device_guard(
      out_logits.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(out_logits.get_device_index());

  if (out_logits.scalar_type() == ScalarType::Float) {
    launch_fp8_paged_mqa_logits_impl<float>(
        out_logits, q_fp8_u8, kv_val_u8, kv_scale_f32, weights, ctx_lens,
        block_tables, indices, scale_region_off,
        static_cast<int>(max_model_len), static_cast<int>(n_splits),
        static_cast<int>(next_n), ctx_per_row,
        static_cast<int>(skip_below_seq_len), stream);
  } else if (out_logits.scalar_type() == ScalarType::BFloat16) {
    launch_fp8_paged_mqa_logits_impl<__nv_bfloat16>(
        out_logits, q_fp8_u8, kv_val_u8, kv_scale_f32, weights, ctx_lens,
        block_tables, indices, scale_region_off,
        static_cast<int>(max_model_len), static_cast<int>(n_splits),
        static_cast<int>(next_n), ctx_per_row,
        static_cast<int>(skip_below_seq_len), stream);
  } else {
    STD_TORCH_CHECK(false,
                    "fp8_paged_mqa_logits_sm120 supports float32/bfloat16 out");
  }
}

template <typename ActT>
static void launch_sparse_mqa_fp8_decode_impl(
    torch::stable::Tensor& out, torch::stable::Tensor& lse,
    torch::stable::Tensor& partial_out, torch::stable::Tensor& partial_lse,
    torch::stable::Tensor const& q, torch::stable::Tensor const& kv_u8,
    torch::stable::Tensor const& indices,
    std::optional<torch::stable::Tensor> const& topk_length, float sm_scale,
    int n_splits, cudaStream_t stream) {
  const int num_tokens = static_cast<int>(q.size(0));
  const int H = static_cast<int>(q.size(1));
  const int seq_kv = static_cast<int>(kv_u8.size(0));
  const int index_topk = static_cast<int>(indices.size(1));
  const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
  const int32_t* tl_ptr =
      topk_length.has_value()
          ? static_cast<const int32_t*>(topk_length->data_ptr())
          : nullptr;

  dim3 grid1(num_tokens, (H + 15) / 16, n_splits);
  dim3 block1(256);
  cudaError_t err1 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::sparse_mqa_fp8_split_sm120_kernel<ActT>, grid1,
      block1, 0, stream, static_cast<float*>(partial_out.data_ptr()),
      static_cast<float*>(partial_lse.data_ptr()),
      static_cast<const ActT*>(q.data_ptr()),
      static_cast<const uint8_t*>(kv_u8.data_ptr()),
      static_cast<const int32_t*>(indices.data_ptr()), tl_ptr, q.stride(0),
      q.stride(1), kv_u8.stride(0), indices.stride(0), seq_kv, H, index_topk,
      sm_scale_log2, n_splits);
  STD_TORCH_CHECK(err1 == cudaSuccess,
                  "sparse_mqa_fp8_split_sm120 launch failed: ",
                  cudaGetErrorString(err1));

  dim3 grid2(num_tokens, H);
  dim3 block2(256);
  cudaError_t err2 = vllm::pdl::launch_pdl(
      vllm::basalt_sm120::sparse_mqa_fp8_merge_sm120_kernel<ActT>, grid2,
      block2, 0, stream, static_cast<ActT*>(out.data_ptr()),
      static_cast<float*>(lse.data_ptr()),
      static_cast<const float*>(partial_out.data_ptr()),
      static_cast<const float*>(partial_lse.data_ptr()), out.stride(0),
      out.stride(1), lse.stride(0), lse.stride(1), H, n_splits);
  STD_TORCH_CHECK(err2 == cudaSuccess,
                  "sparse_mqa_fp8_merge_sm120 launch failed: ",
                  cudaGetErrorString(err2));
}

void sparse_mqa_fp8_decode_sm120(
    torch::stable::Tensor& out, torch::stable::Tensor& lse,
    torch::stable::Tensor& partial_out, torch::stable::Tensor& partial_lse,
    torch::stable::Tensor const& q, torch::stable::Tensor const& kv_u8,
    torch::stable::Tensor const& indices,
    std::optional<torch::stable::Tensor> const& topk_length, double sm_scale,
    int64_t n_splits) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(out.is_cuda() && q.is_cuda() && kv_u8.is_cuda() &&
                      indices.is_cuda(),
                  "sparse_mqa_fp8_decode_sm120: tensors must be CUDA");
  if (q.size(0) == 0) return;
  STD_TORCH_CHECK(q.size(2) == 256 && kv_u8.size(1) == 528,
                  "sparse_mqa_fp8_decode_sm120 requires D=256 and 528B KV rows");
  STD_TORCH_CHECK(q.stride(2) == 1 && out.stride(2) == 1 &&
                      kv_u8.stride(1) == 1 && indices.stride(1) == 1,
                  "sparse_mqa_fp8_decode_sm120 requires contiguous last dim");

  torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(q.get_device_index());

  if (q.scalar_type() == ScalarType::BFloat16) {
    launch_sparse_mqa_fp8_decode_impl<__nv_bfloat16>(
        out, lse, partial_out, partial_lse, q, kv_u8, indices, topk_length,
        static_cast<float>(sm_scale), static_cast<int>(n_splits), stream);
  } else if (q.scalar_type() == ScalarType::Half) {
    launch_sparse_mqa_fp8_decode_impl<__half>(
        out, lse, partial_out, partial_lse, q, kv_u8, indices, topk_length,
        static_cast<float>(sm_scale), static_cast<int>(n_splits), stream);
  } else {
    STD_TORCH_CHECK(false,
                    "sparse_mqa_fp8_decode_sm120 only supports bf16/fp16");
  }
}

void mxfp4_swizzle_scales_sm120(torch::stable::Tensor& out_sf,
                                torch::stable::Tensor const& in_sf) {
  STD_TORCH_CHECK(out_sf.is_cuda() && in_sf.is_cuda(),
                  "mxfp4_swizzle_scales_sm120: tensors must be CUDA");
  const int E = static_cast<int>(in_sf.size(0));
  const int N = static_cast<int>(in_sf.size(1));
  const int K_blk = static_cast<int>(in_sf.size(2));
  const int N_pad = (N + 127) & ~127;
  const int K_blk_pad = (K_blk + 3) & ~3;
  const int num_k_tiles = K_blk_pad >> 2;
  const int64_t out_expert_bytes = static_cast<int64_t>(N_pad) * K_blk_pad;
  STD_TORCH_CHECK(out_sf.is_contiguous() && out_sf.numel() >= E * out_expert_bytes,
                  "mxfp4_swizzle_scales_sm120: out_sf too small");
  if (E == 0) return;

  torch::stable::accelerator::DeviceGuard dg(in_sf.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(in_sf.get_device_index());
  const int grid_x = static_cast<int>(min((out_expert_bytes + 255) / 256, int64_t(1024)));
  vllm::basalt_sm120::mxfp4_swizzle_scales_sm120_kernel
      <<<dim3(grid_x, E), 256, 0, stream>>>(
          static_cast<uint8_t*>(out_sf.data_ptr()),
          static_cast<const uint8_t*>(in_sf.data_ptr()), out_expert_bytes,
          in_sf.stride(0), in_sf.stride(1), N, K_blk, N_pad, K_blk_pad,
          num_k_tiles);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "mxfp4_swizzle_scales_sm120 launch failed");
}

void moe_build_grouped_meta_sm120(torch::stable::Tensor& expert_offsets,
                                  torch::stable::Tensor& sf_offsets,
                                  torch::stable::Tensor& problem_sizes,
                                  torch::stable::Tensor& active_expert_ids,
                                  torch::stable::Tensor const& sorted_e,
                                  int64_t num_experts, int64_t N, int64_t K) {
  STD_TORCH_CHECK(num_experts >= 1 && num_experts <= 2048,
                  "moe_build_grouped_meta_sm120 requires 1 <= E <= 2048");
  STD_TORCH_CHECK(sorted_e.is_cuda() && sorted_e.is_contiguous(),
                  "moe_build_grouped_meta_sm120: sorted_e must be CUDA contiguous");
  const int S = static_cast<int>(sorted_e.numel());
  const int E = static_cast<int>(num_experts);
  torch::stable::accelerator::DeviceGuard dg(sorted_e.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(sorted_e.get_device_index());
  vllm::basalt_sm120::moe_build_grouped_meta_sm120_kernel<<<1, 512, 0, stream>>>(
      static_cast<int32_t*>(expert_offsets.data_ptr()),
      static_cast<int32_t*>(sf_offsets.data_ptr()),
      static_cast<int32_t*>(problem_sizes.data_ptr()),
      static_cast<int32_t*>(active_expert_ids.data_ptr()),
      static_cast<const int32_t*>(sorted_e.data_ptr()), S, E,
      static_cast<int>(N), static_cast<int>(K));
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "moe_build_grouped_meta_sm120 launch failed");
}

void mxfp8_moe_gather_quant_swizzled_sm120(
    torch::stable::Tensor& out_fp8, torch::stable::Tensor& out_sf,
    torch::stable::Tensor const& x, torch::stable::Tensor const& sorted_tok,
    torch::stable::Tensor const& expert_offsets,
    torch::stable::Tensor const& sf_offsets,
    torch::stable::Tensor const& problem_sizes,
    torch::stable::Tensor const& row_to_expert) {
  using torch::headeronly::ScalarType;
  const int S = static_cast<int>(out_fp8.size(0));
  if (S == 0) return;
  const int K = static_cast<int>(x.size(1));
  STD_TORCH_CHECK(K % 32 == 0 && x.is_contiguous() && out_fp8.is_contiguous() &&
                      out_sf.is_contiguous(),
                  "mxfp8_moe_gather_quant_swizzled_sm120: bad shapes/contiguity");
  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int k_sf_padded = num_k_tiles * 4;
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7) == 0,
                  "mxfp8_moe_gather_quant_swizzled_sm120: misaligned pointer");
  torch::stable::accelerator::DeviceGuard dg(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  dim3 grid((k_sf_padded + 31) >> 5, min(S, 2048));
  if (sorted_tok.scalar_type() == ScalarType::Int) {
    vllm::basalt_sm120::mxfp8_moe_quant_swizzled_sm120_kernel<int32_t, false,
                                                              true>
        <<<grid, 128, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf.data_ptr()),
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const int32_t*>(sorted_tok.data_ptr()),
            static_cast<const int32_t*>(expert_offsets.data_ptr()),
            static_cast<const int32_t*>(sf_offsets.data_ptr()),
            static_cast<const int32_t*>(problem_sizes.data_ptr()),
            static_cast<const int32_t*>(row_to_expert.data_ptr()), S, K,
            num_k_blocks, num_k_tiles, 0.0f, 0.0f);
  } else {
    vllm::basalt_sm120::mxfp8_moe_quant_swizzled_sm120_kernel<int64_t, false,
                                                              true>
        <<<grid, 128, 0, stream>>>(
            static_cast<uint8_t*>(out_fp8.data_ptr()),
            static_cast<uint8_t*>(out_sf.data_ptr()),
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const int64_t*>(sorted_tok.data_ptr()),
            static_cast<const int32_t*>(expert_offsets.data_ptr()),
            static_cast<const int32_t*>(sf_offsets.data_ptr()),
            static_cast<const int32_t*>(problem_sizes.data_ptr()),
            static_cast<const int32_t*>(row_to_expert.data_ptr()), S, K,
            num_k_blocks, num_k_tiles, 0.0f, 0.0f);
  }
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "mxfp8_moe_gather_quant_swizzled_sm120 launch failed");
}

void clamped_relu2_mxfp8_moe_quant_swizzled_sm120(
    torch::stable::Tensor& out_fp8, torch::stable::Tensor& out_sf,
    torch::stable::Tensor const& h_bf16,
    torch::stable::Tensor const& expert_offsets,
    torch::stable::Tensor const& sf_offsets,
    torch::stable::Tensor const& problem_sizes,
    torch::stable::Tensor const& row_to_expert, double clamp_scale) {
  const int S = static_cast<int>(h_bf16.size(0));
  if (S == 0) return;
  const int K = static_cast<int>(h_bf16.size(1));
  STD_TORCH_CHECK(K % 32 == 0 && h_bf16.is_contiguous() &&
                      out_fp8.is_contiguous() && out_sf.is_contiguous(),
                  "clamped_relu2_mxfp8_moe_quant_swizzled_sm120: bad shape");
  STD_TORCH_CHECK((reinterpret_cast<uintptr_t>(h_bf16.data_ptr()) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7) == 0,
                  "clamped_relu2_mxfp8_moe_quant_swizzled_sm120: misaligned");
  const int num_k_blocks = K >> 5;
  const int num_k_tiles = (num_k_blocks + 3) >> 2;
  const int k_sf_padded = num_k_tiles * 4;
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;
  torch::stable::accelerator::DeviceGuard dg(h_bf16.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(h_bf16.get_device_index());
  dim3 grid((k_sf_padded + 31) >> 5, min(S, 2048));
  vllm::basalt_sm120::mxfp8_moe_quant_swizzled_sm120_kernel<int32_t, true,
                                                            false>
      <<<grid, 128, 0, stream>>>(
          static_cast<uint8_t*>(out_fp8.data_ptr()),
          static_cast<uint8_t*>(out_sf.data_ptr()),
          static_cast<const __nv_bfloat16*>(h_bf16.data_ptr()), nullptr,
          static_cast<const int32_t*>(expert_offsets.data_ptr()),
          static_cast<const int32_t*>(sf_offsets.data_ptr()),
          static_cast<const int32_t*>(problem_sizes.data_ptr()),
          static_cast<const int32_t*>(row_to_expert.data_ptr()), S, K,
          num_k_blocks, num_k_tiles, cs, inv_cs);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "clamped_relu2_mxfp8_moe_quant_swizzled_sm120 launch failed");
}

void moe_weighted_scatter_add_sm120(torch::stable::Tensor& out_bf16,
                                    torch::stable::Tensor& out_f32,
                                    torch::stable::Tensor const& y_bf16,
                                    torch::stable::Tensor const& sorted_tok,
                                    torch::stable::Tensor const& sorted_wts) {
  using torch::headeronly::ScalarType;
  const int M = static_cast<int>(out_bf16.size(0));
  const int K = static_cast<int>(out_bf16.size(1));
  const int S = static_cast<int>(y_bf16.size(0));
  if (M == 0) return;
  torch::stable::accelerator::DeviceGuard dg(out_bf16.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(out_bf16.get_device_index());
  cudaMemsetAsync(out_f32.data_ptr(), 0,
                  static_cast<size_t>(M) * K * sizeof(float), stream);
  if (S > 0) {
    dim3 grid(min(S, 4096), (K + 255) / 256);
    if (sorted_tok.scalar_type() == ScalarType::Int) {
      vllm::basalt_sm120::moe_weighted_scatter_add_sm120_kernel<int32_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<float*>(out_f32.data_ptr()),
              static_cast<const __nv_bfloat16*>(y_bf16.data_ptr()),
              static_cast<const int32_t*>(sorted_tok.data_ptr()),
              static_cast<const float*>(sorted_wts.data_ptr()), S, K);
    } else {
      vllm::basalt_sm120::moe_weighted_scatter_add_sm120_kernel<int64_t>
          <<<grid, 256, 0, stream>>>(
              static_cast<float*>(out_f32.data_ptr()),
              static_cast<const __nv_bfloat16*>(y_bf16.data_ptr()),
              static_cast<const int64_t*>(sorted_tok.data_ptr()),
              static_cast<const float*>(sorted_wts.data_ptr()), S, K);
    }
  }
  vllm::basalt_sm120::mxfp4_moe_f32_to_act_kernel<__nv_bfloat16>
      <<<(M * K + 255) / 256, 256, 0, stream>>>(
          static_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
          static_cast<const float*>(out_f32.data_ptr()), M * K);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "moe_weighted_scatter_add_sm120 launch failed");
}

void moe_count_sort_meta_sm120(
    torch::stable::Tensor& sorted_e, torch::stable::Tensor& sorted_tok,
    torch::stable::Tensor& sorted_wts, torch::stable::Tensor& expert_offsets,
    torch::stable::Tensor& sf_offsets, torch::stable::Tensor& problem_sizes1,
    torch::stable::Tensor& problem_sizes2,
    torch::stable::Tensor& active_expert_ids, torch::stable::Tensor& block_hist,
    torch::stable::Tensor const& topk_ids,
    torch::stable::Tensor const& topk_weights, int64_t num_experts, int64_t N,
    int64_t K) {
  using torch::headeronly::ScalarType;
  const int E = static_cast<int>(num_experts);
  const int S = static_cast<int>(topk_ids.numel());
  const int topk = (topk_ids.dim() == 2) ? static_cast<int>(topk_ids.size(1)) : 1;
  STD_TORCH_CHECK(E > 0 && E <= 2048,
                  "moe_count_sort_meta_sm120: E must be in [1, 2048]");
  STD_TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous() &&
                      block_hist.is_contiguous(),
                  "moe_count_sort_meta_sm120: inputs must be contiguous");
  STD_TORCH_CHECK(
      block_hist.numel() >=
          static_cast<int64_t>(vllm::basalt_sm120::kMoeSortBlocks) * E,
      "moe_count_sort_meta_sm120: block_hist too small");
  STD_TORCH_CHECK(topk_weights.scalar_type() == ScalarType::Float,
                  "moe_count_sort_meta_sm120: topk_weights must be float32");
  STD_TORCH_CHECK(sorted_e.scalar_type() == ScalarType::Int &&
                      sorted_tok.scalar_type() == ScalarType::Int &&
                      sorted_wts.scalar_type() == ScalarType::Float,
                  "moe_count_sort_meta_sm120: bad output dtypes");

  torch::stable::accelerator::DeviceGuard dg(topk_ids.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(topk_ids.get_device_index());
  const int B = vllm::basalt_sm120::kMoeSortBlocks;
  const int chunk_size = (S + B - 1) / B;

  if (S == 0) {
    cudaMemsetAsync(block_hist.data_ptr(), 0,
                    static_cast<size_t>(B) * E * sizeof(int32_t), stream);
  } else if (topk_ids.scalar_type() == ScalarType::Int) {
    vllm::basalt_sm120::moe_count_hist_sm120_kernel<int32_t>
        <<<B, 256, 0, stream>>>(static_cast<int32_t*>(block_hist.data_ptr()),
                                static_cast<const int32_t*>(topk_ids.data_ptr()),
                                S, E, chunk_size);
  } else if (topk_ids.scalar_type() == ScalarType::Long) {
    vllm::basalt_sm120::moe_count_hist_sm120_kernel<int64_t>
        <<<B, 256, 0, stream>>>(static_cast<int32_t*>(block_hist.data_ptr()),
                                static_cast<const int64_t*>(topk_ids.data_ptr()),
                                S, E, chunk_size);
  } else {
    STD_TORCH_CHECK(false, "moe_count_sort_meta_sm120: topk_ids must be i32/i64");
  }

  vllm::basalt_sm120::moe_count_prefix_meta_sm120_kernel<<<1, 512, 0, stream>>>(
      static_cast<int32_t*>(block_hist.data_ptr()),
      static_cast<int32_t*>(expert_offsets.data_ptr()),
      static_cast<int32_t*>(sf_offsets.data_ptr()),
      static_cast<int32_t*>(problem_sizes1.data_ptr()),
      static_cast<int32_t*>(problem_sizes2.data_ptr()),
      static_cast<int32_t*>(active_expert_ids.data_ptr()), E,
      static_cast<int>(N), static_cast<int>(K));

  if (S > 0) {
    if (topk_ids.scalar_type() == ScalarType::Int) {
      vllm::basalt_sm120::moe_count_scatter_sm120_kernel<int32_t>
          <<<B, 256, 0, stream>>>(
              static_cast<int32_t*>(sorted_e.data_ptr()),
              static_cast<int32_t*>(sorted_tok.data_ptr()),
              static_cast<float*>(sorted_wts.data_ptr()),
              static_cast<const int32_t*>(block_hist.data_ptr()),
              static_cast<const int32_t*>(topk_ids.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()), S, E, topk,
              chunk_size);
    } else {
      vllm::basalt_sm120::moe_count_scatter_sm120_kernel<int64_t>
          <<<B, 256, 0, stream>>>(
              static_cast<int32_t*>(sorted_e.data_ptr()),
              static_cast<int32_t*>(sorted_tok.data_ptr()),
              static_cast<float*>(sorted_wts.data_ptr()),
              static_cast<const int32_t*>(block_hist.data_ptr()),
              static_cast<const int64_t*>(topk_ids.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()), S, E, topk,
              chunk_size);
    }
  }
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "moe_count_sort_meta_sm120 launch failed");
}

void gdp_conv1d_prep_prefill_sm120(
    torch::stable::Tensor& q_norm, torch::stable::Tensor& k_exp,
    torch::stable::Tensor& v_exp, torch::stable::Tensor& g_exp,
    torch::stable::Tensor& beta_exp, torch::stable::Tensor& conv_state,
    torch::stable::Tensor const& mixed_qkv,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& decay,
    torch::stable::Tensor const& beta_logits,
    torch::stable::Tensor const& a_log, torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& query_start_loc,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& has_initial_state, double lower_bound,
    bool has_lower_bound, int64_t num_k_heads, int64_t num_v_heads,
    int64_t head_k_dim, int64_t head_v_dim, int64_t num_householder,
    int64_t null_block_id) {
  using torch::headeronly::ScalarType;
  const int T = static_cast<int>(mixed_qkv.size(0));
  if (T == 0) return;
  const int H = static_cast<int>(num_v_heads);
  const int Hh = static_cast<int>(num_householder);
  const int num_seqs = static_cast<int>(query_start_loc.size(0)) - 1;
  STD_TORCH_CHECK(
      num_k_heads == num_v_heads && head_k_dim == 128 && head_v_dim == 64 &&
          Hh >= 1 && conv_weight.size(1) == 4 && mixed_qkv.stride(1) == 1 &&
          mixed_qkv.scalar_type() == ScalarType::BFloat16 &&
          conv_weight.scalar_type() == ScalarType::BFloat16 &&
          conv_state.scalar_type() == ScalarType::BFloat16 &&
          decay.scalar_type() == ScalarType::BFloat16 &&
          beta_logits.scalar_type() == ScalarType::BFloat16 &&
          q_norm.is_contiguous() && k_exp.is_contiguous() &&
          v_exp.is_contiguous() && g_exp.is_contiguous() &&
          beta_exp.is_contiguous() && a_log.is_contiguous() &&
          dt_bias.is_contiguous() && query_start_loc.is_contiguous() &&
          state_indices.is_contiguous() && has_initial_state.is_contiguous(),
      "gdp_conv1d_prep_prefill_sm120: unsupported shapes/dtypes/strides");
  STD_TORCH_CHECK(
      a_log.scalar_type() == ScalarType::Float &&
          dt_bias.scalar_type() == ScalarType::Float &&
          g_exp.scalar_type() == ScalarType::Float &&
          beta_exp.scalar_type() == ScalarType::Float &&
          query_start_loc.scalar_type() == ScalarType::Int &&
          state_indices.scalar_type() == ScalarType::Int &&
          has_initial_state.scalar_type() == ScalarType::Bool,
      "gdp_conv1d_prep_prefill_sm120: bad gate/meta dtypes");
  STD_TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) & 7) == 0 &&
          (mixed_qkv.stride(0) & 3) == 0 &&
          (reinterpret_cast<uintptr_t>(q_norm.data_ptr()) & 7) == 0 &&
          (reinterpret_cast<uintptr_t>(k_exp.data_ptr()) & 7) == 0 &&
          (reinterpret_cast<uintptr_t>(v_exp.data_ptr()) & 3) == 0,
      "gdp_conv1d_prep_prefill_sm120: misaligned buffers");

  torch::stable::accelerator::DeviceGuard dg(mixed_qkv.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(mixed_qkv.get_device_index());

  const int total_groups = H + 2 * H * Hh;
  dim3 grid_qkv((T + 31) >> 5, (total_groups + 3) >> 2);
  vllm::basalt_sm120::gdp_conv1d_qkv_prep_sm120_kernel<<<grid_qkv, 128, 0,
                                                         stream>>>(
      static_cast<__nv_bfloat16*>(q_norm.data_ptr()),
      static_cast<__nv_bfloat16*>(k_exp.data_ptr()),
      static_cast<__nv_bfloat16*>(v_exp.data_ptr()),
      static_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
      static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
      static_cast<const __nv_bfloat16*>(conv_weight.data_ptr()),
      static_cast<const int32_t*>(query_start_loc.data_ptr()),
      static_cast<const int32_t*>(state_indices.data_ptr()),
      static_cast<const bool*>(has_initial_state.data_ptr()),
      mixed_qkv.stride(0), conv_weight.stride(0), conv_weight.stride(1),
      conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), T,
      num_seqs, H, Hh, static_cast<int>(null_block_id));

  const int DIM = static_cast<int>(mixed_qkv.size(1));
  if (num_seqs > 0) {
    dim3 grid_cs((DIM + 255) >> 8, num_seqs);
    vllm::basalt_sm120::gdp_conv1d_state_write_sm120_kernel<<<grid_cs, 256, 0,
                                                              stream>>>(
        static_cast<__nv_bfloat16*>(conv_state.data_ptr()),
        static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        static_cast<const int32_t*>(query_start_loc.data_ptr()),
        static_cast<const int32_t*>(state_indices.data_ptr()),
        static_cast<const bool*>(has_initial_state.data_ptr()),
        mixed_qkv.stride(0), conv_state.stride(0), conv_state.stride(1),
        conv_state.stride(2), DIM, num_seqs, static_cast<int>(null_block_id));
  }

  const int64_t total_gates = static_cast<int64_t>(T) * H;
  vllm::basalt_sm120::gdp_gates_expand_sm120_kernel<<<
      static_cast<int>((total_gates + 255) >> 8), 256, 0, stream>>>(
      static_cast<float*>(g_exp.data_ptr()),
      static_cast<float*>(beta_exp.data_ptr()),
      static_cast<const __nv_bfloat16*>(decay.data_ptr()),
      static_cast<const __nv_bfloat16*>(beta_logits.data_ptr()),
      static_cast<const float*>(a_log.data_ptr()),
      static_cast<const float*>(dt_bias.data_ptr()), decay.stride(0),
      decay.stride(1), beta_logits.stride(0), beta_logits.stride(1),
      beta_logits.stride(2), static_cast<float>(lower_bound), has_lower_bound,
      T, H, Hh);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "gdp_conv1d_prep_prefill_sm120 launch failed");
}

template <typename ActT, int TILE_M, bool IS_SPEC>
static void launch_gdn_decode_prep_impl(
    torch::stable::Tensor& mixed_qkv, torch::stable::Tensor& conv_state,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& hidden_states,
    torch::stable::Tensor const& decay_beta_weight,
    torch::stable::Tensor& decay_beta_out,
    const int32_t* qsl_ptr, const int32_t* nacc_ptr, int num_seqs,
    int num_tokens, int DIM, int K, int num_rows, int null_block_id,
    cudaStream_t stream) {
  const int conv_blocks = (DIM + 127) / 128;
  const int num_conv_ctas = num_seqs * conv_blocks;
  const int num_gemv_ctas =
      ((num_rows + 3) / 4) * ((num_tokens + TILE_M - 1) / TILE_M);
  const size_t smem_bytes =
      static_cast<size_t>(TILE_M) * static_cast<size_t>(K) * sizeof(ActT);
  cudaError_t err;
  if (smem_bytes <= 32768) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::gdn_decode_prep_sm120_kernel<ActT, TILE_M, IS_SPEC,
                                                         true>,
        dim3(num_conv_ctas + num_gemv_ctas), dim3(128), smem_bytes, stream,
        static_cast<ActT*>(mixed_qkv.data_ptr()),
        static_cast<ActT*>(conv_state.data_ptr()),
        static_cast<const ActT*>(conv_weight.data_ptr()),
        static_cast<const int32_t*>(state_indices.data_ptr()),
        static_cast<const ActT*>(hidden_states.data_ptr()),
        static_cast<const ActT*>(decay_beta_weight.data_ptr()),
        static_cast<ActT*>(decay_beta_out.data_ptr()), qsl_ptr, nacc_ptr,
        mixed_qkv.stride(0), conv_state.stride(0), conv_state.stride(1),
        conv_state.stride(2), conv_weight.stride(0), conv_weight.stride(1),
        hidden_states.stride(0), decay_beta_weight.stride(0),
        decay_beta_out.stride(0), num_seqs, num_tokens, num_conv_ctas,
        conv_blocks, DIM, K, num_rows, null_block_id);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::gdn_decode_prep_sm120_kernel<ActT, TILE_M, IS_SPEC,
                                                         false>,
        dim3(num_conv_ctas + num_gemv_ctas), dim3(128), 0, stream,
        static_cast<ActT*>(mixed_qkv.data_ptr()),
        static_cast<ActT*>(conv_state.data_ptr()),
        static_cast<const ActT*>(conv_weight.data_ptr()),
        static_cast<const int32_t*>(state_indices.data_ptr()),
        static_cast<const ActT*>(hidden_states.data_ptr()),
        static_cast<const ActT*>(decay_beta_weight.data_ptr()),
        static_cast<ActT*>(decay_beta_out.data_ptr()), qsl_ptr, nacc_ptr,
        mixed_qkv.stride(0), conv_state.stride(0), conv_state.stride(1),
        conv_state.stride(2), conv_weight.stride(0), conv_weight.stride(1),
        hidden_states.stride(0), decay_beta_weight.stride(0),
        decay_beta_out.stride(0), num_seqs, num_tokens, num_conv_ctas,
        conv_blocks, DIM, K, num_rows, null_block_id);
  }
  STD_TORCH_CHECK(err == cudaSuccess, "gdn_decode_prep_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

template <typename ActT>
static void dispatch_gdn_decode_prep(
    torch::stable::Tensor& mixed_qkv, torch::stable::Tensor& conv_state,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& hidden_states,
    torch::stable::Tensor const& decay_beta_weight,
    torch::stable::Tensor& decay_beta_out,
    const int32_t* qsl_ptr, const int32_t* nacc_ptr, bool is_spec,
    int num_seqs, int num_tokens, int DIM, int K, int num_rows,
    int null_block_id, cudaStream_t stream) {
  if (is_spec) {
    if (num_tokens <= 1) {
      launch_gdn_decode_prep_impl<ActT, 1, true>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else if (num_tokens <= 2) {
      launch_gdn_decode_prep_impl<ActT, 2, true>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else if (num_tokens <= 4) {
      launch_gdn_decode_prep_impl<ActT, 4, true>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else {
      launch_gdn_decode_prep_impl<ActT, 8, true>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    }
  } else {
    if (num_tokens <= 1) {
      launch_gdn_decode_prep_impl<ActT, 1, false>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else if (num_tokens <= 2) {
      launch_gdn_decode_prep_impl<ActT, 2, false>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else if (num_tokens <= 4) {
      launch_gdn_decode_prep_impl<ActT, 4, false>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    } else {
      launch_gdn_decode_prep_impl<ActT, 8, false>(
          mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
          decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, num_seqs,
          num_tokens, DIM, K, num_rows, null_block_id, stream);
    }
  }
}

void gdn_decode_prep_sm120(
    torch::stable::Tensor& mixed_qkv, torch::stable::Tensor& conv_state,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& hidden_states,
    torch::stable::Tensor const& decay_beta_weight,
    torch::stable::Tensor& decay_beta_out,
    std::optional<torch::stable::Tensor> const& query_start_loc,
    std::optional<torch::stable::Tensor> const& num_accepted_tokens,
    int64_t null_block_id) {
  using torch::headeronly::ScalarType;
  const int num_tokens = static_cast<int>(mixed_qkv.size(0));
  if (num_tokens == 0) return;
  const int num_seqs = static_cast<int>(state_indices.size(0));
  const int DIM = static_cast<int>(mixed_qkv.size(1));
  const int K = static_cast<int>(hidden_states.size(1));
  const int num_rows = static_cast<int>(decay_beta_weight.size(0));
  STD_TORCH_CHECK(K % 8 == 0 && conv_weight.size(1) == 4 &&
                      mixed_qkv.stride(1) == 1 && hidden_states.stride(1) == 1 &&
                      decay_beta_weight.stride(1) == 1 &&
                      decay_beta_out.stride(1) == 1,
                  "gdn_decode_prep_sm120: unsupported shape/stride");
  const bool is_spec =
      query_start_loc.has_value() && num_accepted_tokens.has_value();
  const int32_t* qsl_ptr =
      is_spec ? static_cast<const int32_t*>(query_start_loc->data_ptr())
              : nullptr;
  const int32_t* nacc_ptr =
      is_spec ? static_cast<const int32_t*>(num_accepted_tokens->data_ptr())
              : nullptr;

  torch::stable::accelerator::DeviceGuard dg(mixed_qkv.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(mixed_qkv.get_device_index());
  if (mixed_qkv.scalar_type() == ScalarType::BFloat16) {
    dispatch_gdn_decode_prep<__nv_bfloat16>(
        mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
        decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, is_spec, num_seqs,
        num_tokens, DIM, K, num_rows, static_cast<int>(null_block_id), stream);
  } else if (mixed_qkv.scalar_type() == ScalarType::Half) {
    dispatch_gdn_decode_prep<__half>(
        mixed_qkv, conv_state, conv_weight, state_indices, hidden_states,
        decay_beta_weight, decay_beta_out, qsl_ptr, nacc_ptr, is_spec, num_seqs,
        num_tokens, DIM, K, num_rows, static_cast<int>(null_block_id), stream);
  } else {
    STD_TORCH_CHECK(false, "gdn_decode_prep_sm120 only supports bf16/fp16");
  }
}

template <int TILE_M, bool OUT_FP32>
static void launch_bf16_w16a16_gemv_impl(
    torch::stable::Tensor& out, torch::stable::Tensor const& x,
    torch::stable::Tensor const& weight, int M, int N, int K,
    cudaStream_t stream) {
  dim3 grid((N + 3) / 4, (M + TILE_M - 1) / TILE_M);
  const size_t smem_bytes =
      static_cast<size_t>(TILE_M) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
  cudaError_t err;
  if (smem_bytes <= 32768) {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TILE_M, true,
                                                          OUT_FP32>,
        grid, dim3(128), smem_bytes, stream, out.data_ptr(),
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(weight.data_ptr()), x.stride(0),
        weight.stride(0), out.stride(0), M, N, K);
  } else {
    err = vllm::pdl::launch_pdl(
        vllm::basalt_sm120::bf16_w16a16_gemv_sm120_kernel<TILE_M, false,
                                                          OUT_FP32>,
        grid, dim3(128), 0, stream, out.data_ptr(),
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(weight.data_ptr()), x.stride(0),
        weight.stride(0), out.stride(0), M, N, K);
  }
  STD_TORCH_CHECK(err == cudaSuccess, "bf16_w16a16_gemv_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

void bf16_w16a16_gemv_sm120(torch::stable::Tensor& out,
                            torch::stable::Tensor const& x,
                            torch::stable::Tensor const& weight,
                            bool out_fp32) {
  using torch::headeronly::ScalarType;
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16 &&
                      weight.scalar_type() == ScalarType::BFloat16 &&
                      K % 8 == 0 && x.stride(1) == 1 &&
                      weight.stride(1) == 1 && out.stride(1) == 1,
                  "bf16_w16a16_gemv_sm120: unsupported shape/dtype/stride");
  torch::stable::accelerator::DeviceGuard dg(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  if (out_fp32) {
    if (M == 1)
      launch_bf16_w16a16_gemv_impl<1, true>(out, x, weight, M, N, K, stream);
    else if (M <= 2)
      launch_bf16_w16a16_gemv_impl<2, true>(out, x, weight, M, N, K, stream);
    else if (M <= 4)
      launch_bf16_w16a16_gemv_impl<4, true>(out, x, weight, M, N, K, stream);
    else
      launch_bf16_w16a16_gemv_impl<8, true>(out, x, weight, M, N, K, stream);
  } else {
    if (M == 1)
      launch_bf16_w16a16_gemv_impl<1, false>(out, x, weight, M, N, K, stream);
    else if (M <= 2)
      launch_bf16_w16a16_gemv_impl<2, false>(out, x, weight, M, N, K, stream);
    else if (M <= 4)
      launch_bf16_w16a16_gemv_impl<4, false>(out, x, weight, M, N, K, stream);
    else
      launch_bf16_w16a16_gemv_impl<8, false>(out, x, weight, M, N, K, stream);
  }
}
