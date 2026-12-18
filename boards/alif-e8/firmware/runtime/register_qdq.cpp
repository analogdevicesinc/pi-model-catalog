/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Registers the two portable kernels Ethos-U programs keep outside the
 * delegate: quantized_decomposed::quantize_per_tensor.out and
 * dequantize_per_tensor.out. The wrappers unbox the argument stack the same
 * way ExecuTorch's generated RegisterCodegenUnboxedKernels does for these
 * schemas (quantized.yaml); registering by hand avoids the torchgen step.
 *
 * Float to int8 quantize, the input of every int8 Ethos-U program, runs a Helium
 * loop on the Cortex-M55: the portable kernel's vector path is NEON-only, and its
 * scalar fallback spends about 100 cycles an element (a float divide, double
 * conversions and a libm nearbyint per value). The Helium loop computes the same
 * values: inv_scale * x in float, rounded to nearest with ties to even (VCVTN, as
 * nearbyint in the default rounding mode), plus the zero point, clamped to
 * [quant_min, quant_max]. Int8 to float dequantize, every program's outputs, runs
 * the same way: (float)(q - zero_point) * (float)scale, the portable kernel's
 * arithmetic. Every other dtype pair takes the portable kernel.
 */
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/operator_registry.h>

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2)
#include <arm_mve.h>
#define E8FW_QUANTIZE_MVE 1
#endif

namespace torch {
namespace executor {
namespace native {
Tensor &quantize_per_tensor_out(KernelRuntimeContext &ctx, const Tensor &input, double scale,
                                int64_t zero_point, int64_t quant_min, int64_t quant_max,
                                ScalarType dtype, Tensor &out);
Tensor &dequantize_per_tensor_out(KernelRuntimeContext &ctx, const Tensor &input, double scale,
                                  int64_t zero_point, int64_t quant_min, int64_t quant_max,
                                  ScalarType dtype, std::optional<ScalarType> out_dtype,
                                  Tensor &out);
}  // namespace native
}  // namespace executor
}  // namespace torch

namespace {

using executorch::runtime::EValue;
using executorch::runtime::Kernel;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::Span;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;

#ifdef E8FW_QUANTIZE_MVE
/* Float to int8, four lanes at a time with tail predication. */
void quantize_f32_s8_mve(const float *x, int8_t *out, int32_t n, float inv_scale, int32_t zero_point,
                         int32_t quant_min, int32_t quant_max) {
    const int32x4_t lo = vdupq_n_s32(quant_min);
    const int32x4_t hi = vdupq_n_s32(quant_max);
    for (int32_t i = 0; i < n; i += 4) {
        const mve_pred16_t p = vctp32q((uint32_t)(n - i));
        const float32x4_t v = vmulq_n_f32(vldrwq_z_f32(x + i, p), inv_scale);
        int32x4_t q = vaddq_n_s32(vcvtnq_s32_f32(v), zero_point);
        q = vminq_s32(vmaxq_s32(q, lo), hi);
        vstrbq_p_s32(out + i, q, p);
    }
}

/* Int8 to float, four lanes at a time with tail predication. */
void dequantize_s8_f32_mve(const int8_t *q, float *out, int32_t n, float scale, int32_t zero_point) {
    for (int32_t i = 0; i < n; i += 4) {
        const mve_pred16_t p = vctp32q((uint32_t)(n - i));
        const int32x4_t v = vsubq_n_s32(vldrbq_z_s32(q + i, p), zero_point);
        vstrwq_p_f32(out + i, vmulq_n_f32(vcvtq_f32_s32(v), scale), p);
    }
}
#endif

/* quantize_per_tensor.out(Tensor input, float scale, int zero_point,
 *   int quant_min, int quant_max, ScalarType dtype, *, Tensor(a!) out) */
void quantize_per_tensor_out_boxed(KernelRuntimeContext &ctx, Span<EValue *> stack) {
    ET_KERNEL_CHECK_MSG(ctx, stack.size() == 8, InvalidProgram, , "quantize_per_tensor.out: %zu args",
                        (size_t)stack.size());
#ifdef E8FW_QUANTIZE_MVE
    {
        const Tensor &in = stack[0]->toTensor();
        Tensor &out = stack[6]->toTensor();
        const int64_t qmin = stack[3]->toInt();
        const int64_t qmax = stack[4]->toInt();
        if (in.scalar_type() == ScalarType::Float && stack[5]->toScalarType() == ScalarType::Char &&
            out.scalar_type() == ScalarType::Char && qmin >= -128 && qmax <= 127 && qmin <= qmax &&
            executorch::runtime::resize_tensor(out, in.sizes()) == executorch::runtime::Error::Ok &&
            out.numel() == in.numel()) {
            quantize_f32_s8_mve(in.const_data_ptr<float>(), out.mutable_data_ptr<int8_t>(), (int32_t)in.numel(),
                                1.0f / static_cast<float>(stack[1]->toDouble()), (int32_t)stack[2]->toInt(),
                                (int32_t)qmin, (int32_t)qmax);
            return;
        }
    }
#endif
    torch::executor::native::quantize_per_tensor_out(
        ctx, stack[0]->toTensor(), stack[1]->toDouble(), stack[2]->toInt(), stack[3]->toInt(),
        stack[4]->toInt(), stack[5]->toScalarType(), stack[6]->toTensor());
}

/* dequantize_per_tensor.out(Tensor input, float scale, int zero_point,
 *   int quant_min, int quant_max, ScalarType dtype, *,
 *   ScalarType? out_dtype=None, Tensor(a!) out) */
void dequantize_per_tensor_out_boxed(KernelRuntimeContext &ctx, Span<EValue *> stack) {
    ET_KERNEL_CHECK_MSG(ctx, stack.size() == 9, InvalidProgram, , "dequantize_per_tensor.out: %zu args",
                        (size_t)stack.size());
#ifdef E8FW_QUANTIZE_MVE
    {
        const Tensor &in = stack[0]->toTensor();
        Tensor &out = stack[7]->toTensor();
        const std::optional<ScalarType> out_dtype = stack[6]->toOptional<ScalarType>();
        if (in.scalar_type() == ScalarType::Char && stack[5]->toScalarType() == ScalarType::Char &&
            out.scalar_type() == ScalarType::Float && (!out_dtype.has_value() || *out_dtype == ScalarType::Float) &&
            executorch::runtime::resize_tensor(out, in.sizes()) == executorch::runtime::Error::Ok &&
            out.numel() == in.numel()) {
            dequantize_s8_f32_mve(in.const_data_ptr<int8_t>(), out.mutable_data_ptr<float>(), (int32_t)in.numel(),
                                  static_cast<float>(stack[1]->toDouble()), (int32_t)stack[2]->toInt());
            return;
        }
    }
#endif
    torch::executor::native::dequantize_per_tensor_out(
        ctx, stack[0]->toTensor(), stack[1]->toDouble(), stack[2]->toInt(), stack[3]->toInt(),
        stack[4]->toInt(), stack[5]->toScalarType(), stack[6]->toOptional<ScalarType>(),
        stack[7]->toTensor());
}

const Kernel kKernels[] = {
    Kernel("quantized_decomposed::quantize_per_tensor.out", quantize_per_tensor_out_boxed),
    Kernel("quantized_decomposed::dequantize_per_tensor.out", dequantize_per_tensor_out_boxed),
};

struct Registrar {
    Registrar() {
        (void)executorch::runtime::register_kernels(
            Span<const Kernel>(kKernels, sizeof kKernels / sizeof kKernels[0]));
    }
};
Registrar g_registrar;

}  // namespace

/* Referenced by the HAL so the registrar object is always linked. */
extern "C" int e8fw_qdq_registered(void) { return 2; }
