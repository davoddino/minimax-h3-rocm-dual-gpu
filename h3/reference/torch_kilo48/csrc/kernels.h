#pragma once

#include <cstddef>
#include <hip/hip_runtime_api.h>

enum Kilo48KernelDtype {
  KILO48_KERNEL_F16 = 0,
  KILO48_KERNEL_BF16 = 1,
  KILO48_KERNEL_F32 = 2,
};

enum Kilo48UnaryOperation {
  KILO48_UNARY_EXP = 0,
  KILO48_UNARY_SIN = 1,
  KILO48_UNARY_COS = 2,
  KILO48_UNARY_SILU = 3,
};

extern "C" hipError_t kilo48_unary_async(
    void* output,
    const void* input,
    std::size_t elements,
    int dtype,
    int operation,
    hipStream_t stream);

extern "C" hipError_t kilo48_gelu_async(
    void* output,
    const void* input,
    std::size_t elements,
    int dtype,
    bool approximate_tanh,
    hipStream_t stream);
