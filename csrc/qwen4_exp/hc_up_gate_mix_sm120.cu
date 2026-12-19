/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native SM120 Fused Qwen4Exp HyperConnection Up-Projection + Sigmoid Gate +
 * Mean Stream Mix (replaces SM100-only tcgen05/TMEM kernel on Blackwell SM120).
 *
 * Computes:
 *   gate[m, s*H + h] = sum_r lowrank[m, r] * w_up[s*H + h, r]   (in FP32)
 *   out[m, h]        = (1/4) * sum_{s=0..3} sigmoid(gate[m, s*H + h]) * xn[m, s*H + h]
 *
 * Eliminates materializing the [M, 4*H] intermediate gate tensor to HBM
 * (80 HBM round-trips saved per decode step on 40-layer Qwen4-Exp!).
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../torch_utils.h"
#include "../core/pdl.cuh"
#include <torch/csrc/stable/library.h>

namespace vllm::qwen4_sm120 {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}

// Each CTA has 4 warps (128 threads), handling 4 output hidden channels h
// across up to TILE_M tokens!
// For each h, loads lowrank[m, 0..R-1] into shared memory (only TILE_M * R * 2 B,
// e.g. 8 * 320 * 2 = 5 KB!), streams all 4 streams' w_up rows [s*H + h, 0..R-1]
// with L2 evict_first, computes sigmoid(gate) * xn in FP32, and writes out[m, h].
template <int TILE_M>
__global__ void __launch_bounds__(128)
    hc_up_gate_mix_sm120_kernel(__nv_bfloat16* __restrict__ out,
                                const __nv_bfloat16* __restrict__ lowrank,
                                const __nv_bfloat16* __restrict__ xn,
                                const __nv_bfloat16* __restrict__ w_up, int M,
                                int H, int R) {
  extern __shared__ __nv_bfloat16 s_lr[];  // [TILE_M, R]
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * 4 + warp;
  const int m0 = blockIdx.y * TILE_M;
  const int m_cnt = min(TILE_M, M - m0);

  vllm::pdl::pdl_wait();

  // Cooperatively load lowrank[m0 : m0+m_cnt, 0:R] into shared memory (uint4 = 8 bf16)
  const int total_u4 = (m_cnt * R) >> 3;
  for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
    int lm = (idx << 3) / R;
    int lr = (idx << 3) % R;
    reinterpret_cast<uint4*>(s_lr)[idx] = *reinterpret_cast<const uint4*>(
        lowrank + static_cast<int64_t>(m0 + lm) * R + lr);
  }
  __syncthreads();

  if (h >= H) return;

  float mix_acc[TILE_M];
#pragma unroll
  for (int m = 0; m < TILE_M; ++m) mix_acc[m] = 0.0f;

  // 4 HyperConnection streams
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int row = s * H + h;
    const __nv_bfloat16* w_row = w_up + static_cast<int64_t>(row) * R;
    float g_acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) g_acc[m] = 0.0f;

    // Each lane reads 8 bf16 weights (1 uint4) per step -> 1 warp = 256 elements/step
    for (int r = lane * 8; r < R; r += 256) {
      uint4 wr =
          vllm::pdl::ld_global_cs_u4(reinterpret_cast<const uint4*>(w_row + r));
      const uint32_t wp[4] = {wr.x, wr.y, wr.z, wr.w};
      float2 wf[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wf[i] = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&wp[i]));
      }
#pragma unroll
      for (int m = 0; m < TILE_M; ++m) {
        if (m < m_cnt) {
          uint4 lr_u4 = *reinterpret_cast<const uint4*>(s_lr + m * R + r);
          const uint32_t lp[4] = {lr_u4.x, lr_u4.y, lr_u4.z, lr_u4.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 lf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&lp[i]));
            g_acc[m] = fmaf(wf[i].x, lf.x, g_acc[m]);
            g_acc[m] = fmaf(wf[i].y, lf.y, g_acc[m]);
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      float gate = warp_reduce_sum(g_acc[m]);
      if (lane == 0 && m < m_cnt) {
        float xval = __bfloat162float(
            xn[static_cast<int64_t>(m0 + m) * (4 * H) + row]);
        mix_acc[m] = fmaf(sigmoid_f32(gate), xval, mix_acc[m]);
      }
    }
  }

  vllm::pdl::pdl_launch_dependents();

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
      if (m < m_cnt) {
        out[static_cast<int64_t>(m0 + m) * H + h] =
            __float2bfloat16(mix_acc[m] * 0.25f);
      }
    }
  }
}

}  // namespace vllm::qwen4_sm120

template <int TILE_M>
static void launch_hc_up_gate_mix_impl(torch::stable::Tensor& out,
                                       torch::stable::Tensor const& lowrank,
                                       torch::stable::Tensor const& xn,
                                       torch::stable::Tensor const& w_up, int M,
                                       int H, int R, cudaStream_t stream) {
  dim3 grid((H + 3) / 4, (M + TILE_M - 1) / TILE_M);
  dim3 block(128);
  size_t smem = static_cast<size_t>(TILE_M) * R * sizeof(__nv_bfloat16);
  cudaError_t err = vllm::pdl::launch_pdl(
      vllm::qwen4_sm120::hc_up_gate_mix_sm120_kernel<TILE_M>, grid, block, smem,
      stream, static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const __nv_bfloat16*>(lowrank.data_ptr()),
      static_cast<const __nv_bfloat16*>(xn.data_ptr()),
      static_cast<const __nv_bfloat16*>(w_up.data_ptr()), M, H, R);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "qwen4_exp_hc_up_gate_mix_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

void qwen4_exp_hc_up_gate_mix_sm120(torch::stable::Tensor& out,
                                    torch::stable::Tensor const& lowrank,
                                    torch::stable::Tensor const& xn,
                                    torch::stable::Tensor const& w_up) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(out.is_cuda() && lowrank.is_cuda() && xn.is_cuda() &&
                      w_up.is_cuda(),
                  "qwen4_exp_hc_up_gate_mix_sm120: tensors must be CUDA");
  STD_TORCH_CHECK(lowrank.scalar_type() == ScalarType::BFloat16 &&
                      xn.scalar_type() == ScalarType::BFloat16 &&
                      w_up.scalar_type() == ScalarType::BFloat16 &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "qwen4_exp_hc_up_gate_mix_sm120: expected bfloat16");
  const int M = static_cast<int>(xn.size(0));
  const int D = static_cast<int>(xn.size(1));
  const int R = static_cast<int>(lowrank.size(1));
  STD_TORCH_CHECK(D % 4 == 0 && R % 8 == 0,
                  "qwen4_exp_hc_up_gate_mix_sm120: D%4==0 and R%8==0 required");
  const int H = D / 4;
  STD_TORCH_CHECK(w_up.size(0) == D && w_up.size(1) == R && out.size(0) == M &&
                      out.size(1) == H,
                  "qwen4_exp_hc_up_gate_mix_sm120: shape mismatch");
  if (M == 0) return;

  torch::stable::accelerator::DeviceGuard dg(xn.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(xn.get_device_index());

  if (M == 1) {
    launch_hc_up_gate_mix_impl<1>(out, lowrank, xn, w_up, M, H, R, stream);
  } else if (M <= 2) {
    launch_hc_up_gate_mix_impl<2>(out, lowrank, xn, w_up, M, H, R, stream);
  } else if (M <= 4) {
    launch_hc_up_gate_mix_impl<4>(out, lowrank, xn, w_up, M, H, R, stream);
  } else if (M <= 8) {
    launch_hc_up_gate_mix_impl<8>(out, lowrank, xn, w_up, M, H, R, stream);
  } else {
    launch_hc_up_gate_mix_impl<16>(out, lowrank, xn, w_up, M, H, R, stream);
  }
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_hc_up_gate_mix_sm120",
         TORCH_BOX(&qwen4_exp_hc_up_gate_mix_sm120));
}
