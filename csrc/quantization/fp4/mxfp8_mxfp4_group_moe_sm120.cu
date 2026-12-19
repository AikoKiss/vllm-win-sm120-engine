#include <cmath>  // NAN for CUTLASS tensor_fill.h on MSVC
/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native Blackwell SM120a CUTLASS MXFP8 x MXFP4 Block-Scaled Grouped GEMM
 * for Mistral Large 5 (NemoChonk-Nano-95B-A7B-Preview) MoE prefill.
 *
 * Operands:
 *   A: MXFP8 E4M3FN  [S, K] RowMajor + UE8M0 F8_128x4 swizzled scales
 *   B: MXFP4 E2M1x2  [E, N, K/2] RowMajor (= [N, K] ColMajor) + UE8M0 F8_128x4
 *      swizzled scales (shared in-place with SM120a decode W4A16 kernels!)
 *   D: BF16          [S, N] RowMajor, FP32 accumulation, alpha=1, beta=0
 *
 * Supports active_expert_ids indirection, m_e == 0 empty experts, and caches
 * per-device pointer/layout/workspace buffers to avoid per-layer mallocs.
 */

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include "torch_utils.h"

#include <cutlass/arch/arch.h>

#include "cutlass_extensions/common.hpp"

#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#if defined(ENABLE_NVFP4_SM120) && ENABLE_NVFP4_SM120

namespace mxfp8_mxfp4_sm120_detail {

using namespace cute;

template <typename ElementA, typename ElementB, typename ElementC,
          typename ElementSF, typename LayoutSFA, typename LayoutSFB,
          typename ScaleConfig>
__global__ void __mxfp8_mxfp4_get_group_gemm_starts(
    ElementA** a_offsets, ElementB** b_offsets, ElementC** out_offsets,
    ElementSF** a_scales_offsets, ElementSF** b_scales_offsets,
    LayoutSFA* layout_sfa_base, LayoutSFB* layout_sfb_base,
    ElementA* a_base, ElementB* b_base, ElementC* out_base,
    ElementSF* a_scales_base, ElementSF* b_scales_base,
    const int32_t* expert_offsets, const int32_t* sf_offsets,
    const int32_t* problem_sizes, const int32_t* active_expert_ids,
    int64_t* a_strides, int64_t* b_strides, int64_t* c_strides,
    int64_t a_stride_val, int64_t b_stride_val, int64_t c_stride_val,
    int64_t b_expert_bytes, int64_t b_sf_expert_bytes, int num_groups, int N,
    int K, int k_sf_padded) {
  int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;

  const int64_t e = static_cast<int64_t>(active_expert_ids[g]);
  const int64_t expert_offset = static_cast<int64_t>(expert_offsets[g]);
  const int64_t sf_offset = static_cast<int64_t>(sf_offsets[g]);
  const int32_t m = problem_sizes[g * 3 + 0];
  const int32_t n = problem_sizes[g * 3 + 1];
  const int32_t k = problem_sizes[g * 3 + 2];

  // Safe pointers even when m == 0 (base pointers remain 128B-aligned)
  a_offsets[g] =
      (m > 0) ? (a_base + expert_offset * static_cast<int64_t>(K)) : a_base;
  b_offsets[g] = b_base + e * b_expert_bytes;
  out_offsets[g] =
      (m > 0) ? (out_base + expert_offset * static_cast<int64_t>(N)) : out_base;
  a_scales_offsets[g] =
      (m > 0) ? (a_scales_base + sf_offset * static_cast<int64_t>(k_sf_padded))
              : a_scales_base;
  b_scales_offsets[g] = b_scales_base + e * b_sf_expert_bytes;

  a_strides[g] = a_stride_val;
  b_strides[g] = b_stride_val;
  c_strides[g] = c_stride_val;

  layout_sfa_base[g] = ScaleConfig::tile_atom_to_shape_SFA(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), 1));
  layout_sfb_base[g] = ScaleConfig::tile_atom_to_shape_SFB(
      cute::make_shape(static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), 1));
}

struct CachedGroupGemmBuffers {
  int max_groups = 0;
  int64_t layout_sfa_qwords = 0;
  int64_t layout_sfb_qwords = 0;
  size_t max_workspace_bytes = 0;

  torch::stable::Tensor a_ptrs;
  torch::stable::Tensor b_ptrs;
  torch::stable::Tensor out_ptrs;
  torch::stable::Tensor a_scales_ptrs;
  torch::stable::Tensor b_scales_ptrs;
  torch::stable::Tensor layout_sfa;
  torch::stable::Tensor layout_sfb;
  torch::stable::Tensor a_strides;
  torch::stable::Tensor b_strides;
  torch::stable::Tensor c_strides;
  torch::stable::Tensor workspace;
};

static CachedGroupGemmBuffers& get_cached_buffers(int device_idx,
                                                  int num_groups,
                                                  int64_t sfa_qwords,
                                                  int64_t sfb_qwords,
                                                  size_t ws_bytes,
                                                  torch::stable::Device dev) {
  static std::mutex mu;
  static std::unordered_map<int, CachedGroupGemmBuffers> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto& buf = cache[device_idx];
  if (num_groups > buf.max_groups || sfa_qwords != buf.layout_sfa_qwords ||
      sfb_qwords != buf.layout_sfb_qwords) {
    int cap = std::max(num_groups, std::max(buf.max_groups, 512));
    buf.a_ptrs = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.b_ptrs = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.out_ptrs = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.a_scales_ptrs = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.b_scales_ptrs = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.layout_sfa = torch::stable::empty(
        {cap, sfa_qwords}, torch::headeronly::ScalarType::Long, std::nullopt,
        dev);
    buf.layout_sfb = torch::stable::empty(
        {cap, sfb_qwords}, torch::headeronly::ScalarType::Long, std::nullopt,
        dev);
    buf.a_strides = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.b_strides = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.c_strides = torch::stable::empty(
        cap, torch::headeronly::ScalarType::Long, std::nullopt, dev);
    buf.max_groups = cap;
    buf.layout_sfa_qwords = sfa_qwords;
    buf.layout_sfb_qwords = sfb_qwords;
  }
  if (ws_bytes > buf.max_workspace_bytes || !buf.workspace.defined()) {
    size_t cap_ws = std::max(ws_bytes, std::max(buf.max_workspace_bytes,
                                                static_cast<size_t>(4 * 1024 * 1024)));
    buf.workspace = torch::stable::empty(
        static_cast<int64_t>(cap_ws), torch::headeronly::ScalarType::Byte,
        std::nullopt, dev);
    buf.max_workspace_bytes = cap_ws;
  }
  return buf;
}

template <typename TileShape, typename ScheduleTag,
          cutlass::gemm::kernel::detail::RasterOrderOptions RasterOrder>
void run_mxfp8_mxfp4_group_mm_sm120_typed(
    int variant_id, torch::stable::Tensor& output,
    const torch::stable::Tensor& a_fp8, const torch::stable::Tensor& b_fp4,
    const torch::stable::Tensor& a_blockscale,
    const torch::stable::Tensor& b_blockscales,
    const torch::stable::Tensor& problem_sizes,
    const torch::stable::Tensor& expert_offsets,
    const torch::stable::Tensor& sf_offsets,
    const torch::stable::Tensor& active_expert_ids) {
  const int dev_idx = a_fp8.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev_idx);

  using ProblemShape =
      cutlass::gemm::GroupProblemShape<Shape<int32_t, int32_t, int32_t>>;
  using ElementAData = cutlass::float_e4m3_t;
  using ElementBData = cutlass::float_e2m1_t;
  using ElementSFType = cutlass::float_ue8m0_t;
  using ElementA = cutlass::mx_float8_t<ElementAData>;
  using ElementB = cutlass::mx_float4_t<ElementBData>;

  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using ElementAccumulator = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = LayoutC;

  static constexpr int AlignmentA = 16;  // 16 * 8b = 16B
  static constexpr int AlignmentB = 32;  // 32 * 4b = 16B
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using ClusterShape = Shape<_1, _1, _1>;
  using MmaTileShape = TileShape;

  using FusionOperation = cutlass::epilogue::fusion::LinearCombination<
      ElementD, ElementAccumulator, ElementC, ElementAccumulator>;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, OperatorClass, MmaTileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
          ElementAccumulator, ElementC, LayoutC*, AlignmentC, ElementD,
          LayoutD*, AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto,
          FusionOperation>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementA, LayoutA*, AlignmentA, ElementB,
          LayoutB*, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          ScheduleTag>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop,
                                           CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideC = typename Gemm::GemmKernel::InternalStrideC;
  using LayoutSFA =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB =
      typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
  using ScaleConfig =
      typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using UnderlyingProblemShape = ProblemShape::UnderlyingProblemShape;

  const int num_groups = static_cast<int>(expert_offsets.size(0));
  if (num_groups == 0) return;
  const int M = static_cast<int>(a_fp8.size(0));
  if (M == 0) return;
  const int N = static_cast<int>(b_fp4.size(1));
  const int K = static_cast<int>(b_fp4.size(2)) * 2;
  const int k_sf_padded = (((K >> 5) + 3) & ~3);

  STD_TORCH_CHECK(a_fp8.size(1) == K && output.size(0) == M &&
                      output.size(1) == N,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: shape mismatch");
  STD_TORCH_CHECK((K % 128 == 0) && (N % 128 == 0),
                  "cutlass_mxfp8_mxfp4_group_mm_sm120 requires N, K % 128 == 0");

  const int64_t b_expert_bytes = b_fp4.stride(0);
  const int64_t b_sf_expert_bytes = b_blockscales.stride(0);
  STD_TORCH_CHECK(
      (b_expert_bytes % 128) == 0 && (b_sf_expert_bytes % 128) == 0,
      "cutlass_mxfp8_mxfp4_group_mm_sm120 requires 128B-aligned expert strides");
  STD_TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(a_blockscale.data_ptr()) % 128) == 0 &&
          (reinterpret_cast<uintptr_t>(b_blockscales.data_ptr()) % 128) == 0,
      "cutlass_mxfp8_mxfp4_group_mm_sm120 requires 128B-aligned scale bases");

  const int64_t sfa_qwords =
      static_cast<int64_t>((sizeof(LayoutSFA) + 7) / 8);
  const int64_t sfb_qwords =
      static_cast<int64_t>((sizeof(LayoutSFB) + 7) / 8);

  cutlass::KernelHardwareInfo hw_info;
  typename Gemm::GemmKernel::TileSchedulerArguments scheduler;
  scheduler.raster_order = RasterOrder;
  hw_info.device_id = dev_idx;
  static std::unordered_map<int, int> cached_sm_counts;
  auto it_sm = cached_sm_counts.find(dev_idx);
  if (it_sm == cached_sm_counts.end()) {
    int sm = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
        dev_idx);
    cached_sm_counts[dev_idx] = sm;
    hw_info.sm_count = sm;
  } else {
    hw_info.sm_count = it_sm->second;
  }

  const int cache_key = dev_idx * 16 + variant_id;
  auto& bufs = get_cached_buffers(cache_key, num_groups, sfa_qwords, sfb_qwords,
                                  0, a_fp8.device());

  const cudaStream_t stream = get_current_cuda_stream(dev_idx);
  const int blocks = (num_groups + 255) / 256;
  __mxfp8_mxfp4_get_group_gemm_starts<ElementAData, ElementBData, ElementC,
                                      ElementSFType, LayoutSFA, LayoutSFB,
                                      ScaleConfig>
      <<<blocks, 256, 0, stream>>>(
          static_cast<ElementAData**>(bufs.a_ptrs.data_ptr()),
          static_cast<ElementBData**>(bufs.b_ptrs.data_ptr()),
          static_cast<ElementC**>(bufs.out_ptrs.data_ptr()),
          static_cast<ElementSFType**>(bufs.a_scales_ptrs.data_ptr()),
          static_cast<ElementSFType**>(bufs.b_scales_ptrs.data_ptr()),
          reinterpret_cast<LayoutSFA*>(bufs.layout_sfa.data_ptr()),
          reinterpret_cast<LayoutSFB*>(bufs.layout_sfb.data_ptr()),
          static_cast<ElementAData*>(a_fp8.data_ptr()),
          static_cast<ElementBData*>(b_fp4.data_ptr()),
          static_cast<ElementC*>(output.data_ptr()),
          static_cast<ElementSFType*>(a_blockscale.data_ptr()),
          static_cast<ElementSFType*>(b_blockscales.data_ptr()),
          static_cast<const int32_t*>(expert_offsets.data_ptr()),
          static_cast<const int32_t*>(sf_offsets.data_ptr()),
          static_cast<const int32_t*>(problem_sizes.data_ptr()),
          static_cast<const int32_t*>(active_expert_ids.data_ptr()),
          static_cast<int64_t*>(bufs.a_strides.data_ptr()),
          static_cast<int64_t*>(bufs.b_strides.data_ptr()),
          static_cast<int64_t*>(bufs.c_strides.data_ptr()),
          static_cast<int64_t>(a_fp8.stride(0)),
          static_cast<int64_t>(b_fp4.stride(1)) * 2,
          static_cast<int64_t>(output.stride(0)), b_expert_bytes,
          b_sf_expert_bytes, num_groups, N, K, k_sf_padded);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "__mxfp8_mxfp4_get_group_gemm_starts launch failed");

  UnderlyingProblemShape* problem_sizes_as_shapes =
      static_cast<UnderlyingProblemShape*>(problem_sizes.data_ptr());

  typename GemmKernel::MainloopArguments mainloop_args{
      static_cast<const ElementAData**>(bufs.a_ptrs.data_ptr()),
      static_cast<StrideA*>(bufs.a_strides.data_ptr()),
      static_cast<const ElementBData**>(bufs.b_ptrs.data_ptr()),
      static_cast<StrideB*>(bufs.b_strides.data_ptr()),
      static_cast<const ElementSFType**>(bufs.a_scales_ptrs.data_ptr()),
      reinterpret_cast<LayoutSFA*>(bufs.layout_sfa.data_ptr()),
      static_cast<const ElementSFType**>(bufs.b_scales_ptrs.data_ptr()),
      reinterpret_cast<LayoutSFB*>(bufs.layout_sfb.data_ptr())};

  typename GemmKernel::EpilogueArguments epilogue_args{
      {},  // epilogue.thread
      nullptr,
      static_cast<StrideC*>(bufs.c_strides.data_ptr()),
      static_cast<ElementD**>(bufs.out_ptrs.data_ptr()),
      static_cast<StrideC*>(bufs.c_strides.data_ptr())};
  auto& fusion_args = epilogue_args.thread;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha = 1.0f;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.dAlpha = {_0{}, _0{}, 0};
  fusion_args.beta = 0.0f;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dBeta = {_0{}, _0{}, 0};

  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {num_groups, problem_sizes_as_shapes, nullptr},
      mainloop_args,
      epilogue_args,
      hw_info,
      scheduler};

  size_t ws_size = Gemm::get_workspace_size(args);
  if (ws_size > bufs.max_workspace_bytes) {
    (void)get_cached_buffers(cache_key, num_groups, sfa_qwords, sfb_qwords,
                             ws_size, a_fp8.device());
  }

  Gemm gemm_op;
  auto can_impl = gemm_op.can_implement(args);
  STD_TORCH_CHECK(can_impl == cutlass::Status::kSuccess,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120 can_implement failed: ",
                  static_cast<int>(can_impl), " variant=", variant_id);

  auto status = gemm_op.initialize(args, bufs.workspace.data_ptr(), stream);
  STD_TORCH_CHECK(status == cutlass::Status::kSuccess,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120 initialize failed: ",
                  static_cast<int>(status), " variant=", variant_id,
                  " ws_size=", ws_size, " num_groups=", num_groups, " M=", M,
                  " N=", N, " K=", K);

  status = gemm_op.run(args, bufs.workspace.data_ptr(), stream);
  STD_TORCH_CHECK(status == cutlass::Status::kSuccess,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120 run failed: ",
                  static_cast<int>(status), " variant=", variant_id);
}

void run_mxfp8_mxfp4_group_mm_sm120_impl(
    torch::stable::Tensor& output, const torch::stable::Tensor& a_fp8,
    const torch::stable::Tensor& b_fp4,
    const torch::stable::Tensor& a_blockscale,
    const torch::stable::Tensor& b_blockscales,
    const torch::stable::Tensor& problem_sizes,
    const torch::stable::Tensor& expert_offsets,
    const torch::stable::Tensor& sf_offsets,
    const torch::stable::Tensor& active_expert_ids) {
  using RasterOrderOptions = cutlass::gemm::kernel::detail::RasterOrderOptions;
  using SchedAuto = cutlass::gemm::collective::KernelScheduleAuto;
  using SchedPingpong =
      cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;

  const char* forced = std::getenv("VLLM_SM120_CUTLASS_MOE_VARIANT");
  int variant = 0;
  if (forced != nullptr && forced[0] != '\0') {
    variant = std::atoi(forced);
  } else {
    static const bool tuned = []() {
      const char* v = std::getenv("VLLM_SM120_CUTLASS_MOE_TUNED");
      return (v == nullptr || v[0] != '0');
    }();
    // Measured on RTX PRO 6000 Blackwell (188 SMs, 96 GB, cos=1.0000000):
    //   gmm1 (N >= K, e.g. 4096x768): v=2 Pingpong/AlongN (-7.8% @4K, -15.9% @8K)
    //   gmm2 (N <  K, e.g. 768x4096): v=1 Pingpong/AlongM (-2.9% @4K,  -4.4% @8K)
    const int64_t n_dim = b_fp4.size(1);
    const int64_t k_dim = b_fp4.size(2) * 2;
    variant = tuned ? ((n_dim >= k_dim) ? 2 : 1) : 0;
  }

  if (variant == 1) {
    run_mxfp8_mxfp4_group_mm_sm120_typed<Shape<_128, _128, _128>, SchedPingpong,
                                         RasterOrderOptions::AlongM>(
        1, output, a_fp8, b_fp4, a_blockscale, b_blockscales, problem_sizes,
        expert_offsets, sf_offsets, active_expert_ids);
  } else if (variant == 2) {
    run_mxfp8_mxfp4_group_mm_sm120_typed<Shape<_128, _128, _128>, SchedPingpong,
                                         RasterOrderOptions::AlongN>(
        2, output, a_fp8, b_fp4, a_blockscale, b_blockscales, problem_sizes,
        expert_offsets, sf_offsets, active_expert_ids);
  } else if (variant == 3) {
    run_mxfp8_mxfp4_group_mm_sm120_typed<Shape<_128, _128, _128>, SchedAuto,
                                         RasterOrderOptions::AlongN>(
        3, output, a_fp8, b_fp4, a_blockscale, b_blockscales, problem_sizes,
        expert_offsets, sf_offsets, active_expert_ids);
  } else {
    run_mxfp8_mxfp4_group_mm_sm120_typed<Shape<_128, _128, _128>, SchedAuto,
                                         RasterOrderOptions::AlongM>(
        0, output, a_fp8, b_fp4, a_blockscale, b_blockscales, problem_sizes,
        expert_offsets, sf_offsets, active_expert_ids);
  }
}

}  // namespace mxfp8_mxfp4_sm120_detail

#endif  // ENABLE_NVFP4_SM120

void cutlass_mxfp8_mxfp4_group_mm_sm120(
    torch::stable::Tensor& output, const torch::stable::Tensor& a_fp8,
    const torch::stable::Tensor& b_fp4,
    const torch::stable::Tensor& a_blockscale,
    const torch::stable::Tensor& b_blockscales,
    const torch::stable::Tensor& problem_sizes,
    const torch::stable::Tensor& expert_offsets,
    const torch::stable::Tensor& sf_offsets,
    const torch::stable::Tensor& active_expert_ids) {
#if defined(ENABLE_NVFP4_SM120) && ENABLE_NVFP4_SM120
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(a_fp8.is_cuda() && b_fp4.is_cuda() &&
                      a_blockscale.is_cuda() && b_blockscales.is_cuda() &&
                      output.is_cuda(),
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: tensors must be CUDA");
  STD_TORCH_CHECK(a_fp8.is_contiguous() && b_fp4.is_contiguous() &&
                      a_blockscale.is_contiguous() &&
                      b_blockscales.is_contiguous() && output.is_contiguous(),
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: tensors must be contiguous");
  STD_TORCH_CHECK(output.scalar_type() == ScalarType::BFloat16,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: output must be bfloat16");
  STD_TORCH_CHECK(a_fp8.scalar_type() == ScalarType::Float8_e4m3fn ||
                      a_fp8.scalar_type() == ScalarType::Byte,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: a_fp8 must be e4m3/uint8");
  STD_TORCH_CHECK(b_fp4.scalar_type() == ScalarType::Byte,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: b_fp4 must be uint8");
  STD_TORCH_CHECK(a_blockscale.scalar_type() == ScalarType::Byte ||
                      a_blockscale.scalar_type() == ScalarType::Float8_e8m0fnu,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: a_blockscale must be uint8/e8m0");
  STD_TORCH_CHECK(b_blockscales.scalar_type() == ScalarType::Byte ||
                      b_blockscales.scalar_type() == ScalarType::Float8_e8m0fnu,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: b_blockscales must be uint8/e8m0");
  STD_TORCH_CHECK(problem_sizes.scalar_type() == ScalarType::Int &&
                      expert_offsets.scalar_type() == ScalarType::Int &&
                      sf_offsets.scalar_type() == ScalarType::Int &&
                      active_expert_ids.scalar_type() == ScalarType::Int,
                  "cutlass_mxfp8_mxfp4_group_mm_sm120: metadata tensors must be int32");

  mxfp8_mxfp4_sm120_detail::run_mxfp8_mxfp4_group_mm_sm120_impl(
      output, a_fp8, b_fp4, a_blockscale, b_blockscales, problem_sizes,
      expert_offsets, sf_offsets, active_expert_ids);
#else
  STD_TORCH_CHECK_NOT_IMPLEMENTED(
      false,
      "cutlass_mxfp8_mxfp4_group_mm_sm120 requires ENABLE_NVFP4_SM120");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("cutlass_mxfp8_mxfp4_group_mm_sm120",
         TORCH_BOX(&cutlass_mxfp8_mxfp4_group_mm_sm120));
}
