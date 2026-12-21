/*
 * SPDX-License-Identifier: Apache-2.0
 * Programmatic Dependent Launch (PDL) helpers for Hopper/Blackwell (SM90+/SM120),
 * inspired by jesdga95/basalt's pdl.hpp.
 */
#pragma once

#include <cuda_runtime.h>

namespace vllm::pdl {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

inline bool device_supports_pdl() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static int major_cache[16] = {};
  if (dev < 16 && major_cache[dev] != 0) {
    return major_cache[dev] >= 9;
  }
  int maj = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) !=
      cudaSuccess) {
    return false;
  }
  if (dev < 16) major_cache[dev] = maj;
  return maj >= 9;
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_pdl(KernelFunc kernel, dim3 grid, dim3 block,
                              size_t smem_bytes, cudaStream_t stream,
                              Args... args) {
  if (!device_supports_pdl()) {
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
  }
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem_bytes;
  config.stream = stream;

  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 1;

  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace vllm::pdl
