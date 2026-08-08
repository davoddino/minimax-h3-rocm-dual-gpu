#include "kernels.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

template <typename T>
__device__ float as_float(T value) {
  return static_cast<float>(value);
}

template <>
__device__ float as_float(__half value) {
  return __half2float(value);
}

template <typename T>
__device__ T from_float(float value);

template <>
__device__ float from_float(float value) {
  return value;
}

template <>
__device__ __half from_float(float value) {
  return __float2half_rn(value);
}

template <>
__device__ hip_bfloat16 from_float(float value) {
  return hip_bfloat16::round_to_bfloat16(value);
}

template <typename T>
__global__ void gelu_kernel(
    T* output,
    const T* input,
    std::size_t elements,
    bool approximate_tanh) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float x = as_float(input[index]);
  const float value = approximate_tanh
      ? 0.5f * x *
          (1.0f + tanhf(0.7978845608028654f *
              (x + 0.044715f * x * x * x)))
      : 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  output[index] = from_float<T>(value);
}

template <typename T>
__global__ void unary_kernel(
    T* output,
    const T* input,
    std::size_t elements,
    int operation) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float x = as_float(input[index]);
  float value = 0.0f;
  switch (operation) {
    case KILO48_UNARY_EXP:
      value = expf(x);
      break;
    case KILO48_UNARY_SIN:
      value = sinf(x);
      break;
    case KILO48_UNARY_COS:
      value = cosf(x);
      break;
    case KILO48_UNARY_SILU:
      value = x / (1.0f + expf(-x));
      break;
  }
  output[index] = from_float<T>(value);
}

template <typename T>
hipError_t launch_unary(
    void* output,
    const void* input,
    std::size_t elements,
    int operation,
    hipStream_t stream) {
  constexpr unsigned int threads = 256;
  const auto blocks = static_cast<unsigned int>(
      (elements + threads - 1) / threads);
  hipLaunchKernelGGL(
      unary_kernel<T>,
      dim3(blocks),
      dim3(threads),
      0,
      stream,
      static_cast<T*>(output),
      static_cast<const T*>(input),
      elements,
      operation);
  return hipGetLastError();
}

template <typename T>
hipError_t launch_gelu(
    void* output,
    const void* input,
    std::size_t elements,
    bool approximate_tanh,
    hipStream_t stream) {
  constexpr unsigned int threads = 256;
  const auto blocks = static_cast<unsigned int>(
      (elements + threads - 1) / threads);
  hipLaunchKernelGGL(
      gelu_kernel<T>,
      dim3(blocks),
      dim3(threads),
      0,
      stream,
      static_cast<T*>(output),
      static_cast<const T*>(input),
      elements,
      approximate_tanh);
  return hipGetLastError();
}

extern "C" hipError_t kilo48_gelu_async(
    void* output,
    const void* input,
    std::size_t elements,
    int dtype,
    bool approximate_tanh,
    hipStream_t stream) {
  switch (dtype) {
    case KILO48_KERNEL_F16:
      return launch_gelu<__half>(
          output, input, elements, approximate_tanh, stream);
    case KILO48_KERNEL_BF16:
      return launch_gelu<hip_bfloat16>(
          output, input, elements, approximate_tanh, stream);
    case KILO48_KERNEL_F32:
      return launch_gelu<float>(
          output, input, elements, approximate_tanh, stream);
    default:
      return hipErrorInvalidValue;
  }
}

extern "C" hipError_t kilo48_unary_async(
    void* output,
    const void* input,
    std::size_t elements,
    int dtype,
    int operation,
    hipStream_t stream) {
  if (operation < KILO48_UNARY_EXP || operation > KILO48_UNARY_SILU) {
    return hipErrorInvalidValue;
  }
  switch (dtype) {
    case KILO48_KERNEL_F16:
      return launch_unary<__half>(
          output, input, elements, operation, stream);
    case KILO48_KERNEL_BF16:
      return launch_unary<hip_bfloat16>(
          output, input, elements, operation, stream);
    case KILO48_KERNEL_F32:
      return launch_unary<float>(
          output, input, elements, operation, stream);
    default:
      return hipErrorInvalidValue;
  }
}
