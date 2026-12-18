# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Register the ExecuTorch CPU kernels a program needs beyond quantize/dequantize.

Programs whose graph keeps operators outside the Ethos-U delegate (a
convolution the partitioner left out, a `where`, an `argmax`) need those
kernels in the image. ExecuTorch normally generates their registration with
torchgen; this builds it without torchgen:

  1. the kernel's C++ function comes from the op's entry in
     kernels/portable/functions.yaml (or quantized.yaml / custom_ops.yaml), or
     from the naming rule `<name>_<overload>`;
  2. its definition is found in kernels/portable/cpu/op_*.cpp or
     kernels/quantized/cpu/*.cpp, and its parameter list is parsed;
  3. a boxed wrapper per op unboxes the EValue stack in parameter order (the
     schema order, which is the order the generated code uses too), and one
     static registrar registers them all.

generate(ops, out_cpp) writes the registration file and returns the extra
kernel sources to compile (the op files; the portable util and pattern
sources are compiled once with the runtime by build.py).
"""
from __future__ import annotations

import re
from pathlib import Path

BUILTIN = {"quantized_decomposed::quantize_per_tensor.out",
           "quantized_decomposed::dequantize_per_tensor.out"}

YAMLS = ["kernels/portable/functions.yaml", "kernels/portable/custom_ops.yaml",
         "kernels/quantized/quantized.yaml"]
SRC_GLOBS = ["kernels/portable/cpu/op_*.cpp", "kernels/quantized/cpu/op_*.cpp"]


def kernel_names(et_src: Path) -> dict[str, str]:
    """op name (without namespace) -> C++ kernel function name, from the yaml files."""
    out = {}
    for y in YAMLS:
        p = et_src / y
        if not p.exists():
            continue
        cur = None
        for line in p.read_text().splitlines():
            m = re.match(r"^- (?:op|func):\s*([\w.]+)", line)
            if m:
                cur = m.group(1).split("(")[0]
                continue
            m = re.match(r"^\s+kernel_name:\s*([\w:]+)", line)
            if m and cur:
                out.setdefault(cur, m.group(1).split("::")[-1])
    return out


def split_params(s: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def find_definition(et_src: Path, fn: str) -> tuple[Path, list[str]]:
    """(source file, parameter type strings after the context) of `fn`."""
    pat = re.compile(r"Tensor\s*&\s*" + re.escape(fn) + r"\s*\(\s*(?:[\w:]+::)?KernelRuntimeContext\s*&\s*\w*\s*,(.*?)\)\s*\{",
                     re.S)
    for g in SRC_GLOBS:
        for f in sorted(et_src.glob(g)):
            m = pat.search(f.read_text())
            if m:
                params = split_params(re.sub(r"//.*", "", m.group(1)))
                types = [re.sub(r"\s+\w+$", "", p.strip()) for p in params]
                return f, types
    raise SystemExit(f"no kernel definition {fn}(KernelRuntimeContext&, ...) in the ExecuTorch tree")


def unbox(t: str, i: int) -> str:
    """The expression that turns stack[i] into a parameter of type t."""
    b = re.sub(r"\b(const|executorch::aten::|exec_aten::|std::|torch::executor::|executorch::runtime::)", "", t)
    b = b.replace("&", "").replace(" ", "")
    s = f"stack[{i}]"
    table = {
        "Tensor": f"{s}->toTensor()",
        "Scalar": f"{s}->toScalar()",
        "int64_t": f"{s}->toInt()",
        "double": f"{s}->toDouble()",
        "bool": f"{s}->toBool()",
        "ScalarType": f"{s}->toScalarType()",
        "IntArrayRef": f"{s}->toIntList()",
        "ArrayRef<int64_t>": f"{s}->toIntList()",
        "ArrayRef<double>": f"{s}->toDoubleList()",
        "ArrayRef<bool>": f"{s}->toBoolList()",
        "TensorList": f"{s}->toTensorList()",
        "ArrayRef<Tensor>": f"{s}->toTensorList()",
        "string_view": f"{s}->toString()",
        "optional<Tensor>": f"{s}->toOptional<executorch::aten::Tensor>()",
        "optional<Scalar>": f"{s}->toOptional<executorch::aten::Scalar>()",
        "optional<ScalarType>": f"{s}->toOptional<executorch::aten::ScalarType>()",
        "optional<int64_t>": f"{s}->toOptional<int64_t>()",
        "optional<double>": f"{s}->toOptional<double>()",
        "optional<bool>": f"{s}->toOptional<bool>()",
        "optional<IntArrayRef>": f"{s}->toOptional<executorch::aten::ArrayRef<int64_t>>()",
        "optional<ArrayRef<int64_t>>": f"{s}->toOptional<executorch::aten::ArrayRef<int64_t>>()",
        "OptionalArrayRef<int64_t>": f"executorch::aten::OptionalArrayRef<int64_t>({s}->toOptional<executorch::aten::ArrayRef<int64_t>>())",
        "OptionalIntArrayRef": f"executorch::aten::OptionalArrayRef<int64_t>({s}->toOptional<executorch::aten::ArrayRef<int64_t>>())",
        "ArrayRef<optional<Tensor>>": f"{s}->toListOptionalTensor()",
    }
    if b not in table:
        raise SystemExit(f"gen_kernels: no unboxing rule for parameter type {t!r}")
    return table[b]


# The portable dequantize_per_channel kernel accepts int32 zero points (it checks for
# Int or Long) and then reads them as int64, so an int32 zero-point tensor (the
# quantizer's choice for an int32 bias) dequantizes with the wrong zero points, half of
# them read past the tensor. The wrapper hands the kernel an int64 copy of int32 zero
# points; int64 ones pass through untouched.
WIDEN_ZERO_POINTS = {
    "quantized_decomposed::dequantize_per_channel.out": """\
void {w}(KernelRuntimeContext &ctx, Span<EValue *> stack) {{
    ET_KERNEL_CHECK_MSG(ctx, stack.size() == {n1}, InvalidProgram, , "{op}: %zu args", (size_t)stack.size());
    using executorch::aten::TensorImpl;
    std::optional<executorch::aten::Tensor> zp = stack[2]->toOptional<executorch::aten::Tensor>();
    static int64_t wide[4096];
    if (zp.has_value() && zp->scalar_type() == executorch::aten::ScalarType::Int) {{
        const executorch::aten::Tensor &z = zp.value();
        const size_t n = static_cast<size_t>(z.numel());
        ET_KERNEL_CHECK_MSG(ctx, n <= sizeof wide / sizeof wide[0], NotSupported, , "{op}: %zu zero points", n);
        const int32_t *src = z.const_data_ptr<int32_t>();
        for (size_t i = 0; i < n; i++) wide[i] = src[i];
        TensorImpl impl(executorch::aten::ScalarType::Long, z.dim(), const_cast<TensorImpl::SizesType *>(z.sizes().data()), wide,
                        const_cast<TensorImpl::DimOrderType *>(z.dim_order().data()),
                        const_cast<TensorImpl::StridesType *>(z.strides().data()));
        torch::executor::native::{fn}(ctx, stack[0]->toTensor(), stack[1]->toTensor(),
            std::optional<executorch::aten::Tensor>(executorch::aten::Tensor(&impl)), stack[3]->toInt(), stack[4]->toInt(),
            stack[5]->toInt(), stack[6]->toScalarType(), stack[7]->toOptional<executorch::aten::ScalarType>(),
            stack[8]->toTensor());
        return;
    }}
    torch::executor::native::{fn}(ctx, stack[0]->toTensor(), stack[1]->toTensor(), zp, stack[3]->toInt(),
        stack[4]->toInt(), stack[5]->toInt(), stack[6]->toScalarType(),
        stack[7]->toOptional<executorch::aten::ScalarType>(), stack[8]->toTensor());
}}
""",
}


def generate(et_src: Path, ops: list[str], out_cpp: Path) -> list[Path]:
    """Write the registration for `ops` (minus the built-in q/dq) to out_cpp and
    return the kernel source files to compile."""
    names = kernel_names(et_src)
    ops = sorted(set(ops) - BUILTIN)
    files: list[Path] = []
    decls, wrappers, entries = [], [], []
    for op in ops:
        short = op.split("::", 1)[1]                       # e.g. where.self_out
        base, _, overload = short.partition(".")
        fn = names.get(short)
        if fn is None:
            fn = f"{base}_out" if overload in ("out", "") else f"{base}_{overload}"
        f, types = find_definition(et_src, fn)
        if f not in files:
            files.append(f)
        w = re.sub(r"\W", "_", op)
        n = len(types)
        decls.append(f"Tensor &{fn}(KernelRuntimeContext &ctx, {', '.join(types)});")
        args = ", ".join(unbox(t, i) for i, t in enumerate(types))
        if op in WIDEN_ZERO_POINTS:
            wrappers.append(WIDEN_ZERO_POINTS[op].format(w=w, fn=fn, n1=n + 1, op=op))
            entries.append(f'    Kernel("{op}", {w}),')
            continue
        wrappers.append(
            f"void {w}(KernelRuntimeContext &ctx, Span<EValue *> stack) {{\n"
            f"    ET_KERNEL_CHECK_MSG(ctx, stack.size() == {n + 1}, InvalidProgram, , \"{op}: %zu args\", (size_t)stack.size());\n"
            f"    torch::executor::native::{fn}(ctx, {args});\n"
            f"}}\n")
        entries.append(f'    Kernel("{op}", {w}),')
    text = [
        "/* Generated by boards/alif-e8/gen_kernels.py: CPU kernels this program keeps",
        " * outside the Ethos-U delegate, registered without torchgen. */",
        "#include <optional>",
        "#include <executorch/runtime/core/evalue.h>",
        "#include <executorch/runtime/kernel/kernel_includes.h>",
        "#include <executorch/runtime/kernel/operator_registry.h>",
        "",
        "namespace torch {", "namespace executor {", "namespace native {",
        "using executorch::aten::ArrayRef;", "using executorch::aten::IntArrayRef;",
        "using executorch::aten::OptionalArrayRef;", "using executorch::aten::Scalar;",
        "using executorch::aten::ScalarType;", "using executorch::aten::Tensor;",
        "using executorch::aten::TensorList;", "using executorch::runtime::KernelRuntimeContext;",
        "using std::optional;", "using executorch::aten::string_view;",
        *decls,
        "}  // namespace native", "}  // namespace executor", "}  // namespace torch",
        "",
        "namespace {",
        "using executorch::runtime::EValue;", "using executorch::runtime::Kernel;",
        "using executorch::runtime::KernelRuntimeContext;", "using executorch::runtime::Span;",
        "",
        *wrappers,
        "const Kernel kExtraKernels[] = {", *entries, "};",
        "",
        "struct ExtraRegistrar {",
        "    ExtraRegistrar() {",
        "        (void)executorch::runtime::register_kernels(",
        "            Span<const Kernel>(kExtraKernels, sizeof kExtraKernels / sizeof kExtraKernels[0]));",
        "    }",
        "};",
        "ExtraRegistrar g_extra_registrar;",
        "}  // namespace",
        "",
        f"extern \"C\" int e8fw_extra_kernels_registered(void) {{ return {len(entries)}; }}",
        "",
    ]
    out_cpp.write_text("\n".join(text))
    return files
