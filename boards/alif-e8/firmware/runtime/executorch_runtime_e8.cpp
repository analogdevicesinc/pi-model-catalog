/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * The executorch_runtime.h C API (the surface every catalog arm/app.c uses),
 * implemented over the ExecuTorch runtime for sample-mode images.
 *
 * One program and one method at a time, which is all a catalog app loads.
 * The method pool (runtime structures and memory-planned tensors) and the
 * temp pool (the Ethos-U scratch the delegate asks for per call) come from
 * SRAM0 zone B; see e8fw_pools(). A failure is fatal in sample mode: it ends
 * the run with an error code in the mailbox instead of returning to an app
 * loop that would retry forever.
 *
 * The first execute of a run is timed twice over: once as it runs (cold), and
 * then E8FW_WARM_CALLS more times on the same inputs (warm), each repeat
 * after restoring the inputs from the app's own buffers. The warm median is
 * the steady-state cost of a call; the cold call is kept beside it. A repeat
 * must write the cold call's outputs bit for bit, so the app reads the same
 * answer either way; when it does not, or an input cannot be restored, the
 * repeats stop and the mailbox says why.
 */
#include <cstdint>
#include <cstring>
#include <new>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>

extern "C" {
#include "board_hal.h"
#include "executorch_runtime.h"
#include "e8fw_internal.h"
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
}

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::extension::BufferDataLoader;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Method;
using executorch::runtime::MethodMeta;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;

namespace {

constexpr size_t kMaxPlanned = 8;
constexpr size_t kMaxInputs = 16;

/* Timed repeats of the first execute, and the CPU-cycle budget after which
 * they stop once at least E8FW_WARM_MIN of them have run. */
#ifndef E8FW_WARM_CALLS
#define E8FW_WARM_CALLS 10u
#endif
#ifndef E8FW_WARM_MAX
#define E8FW_WARM_MAX 32u
#endif
#ifndef E8FW_WARM_MIN
#define E8FW_WARM_MIN 3u
#endif
#ifndef E8FW_WARM_BUDGET_CYCLES
#define E8FW_WARM_BUDGET_CYCLES 800000000ull
#endif

template <typename T>
struct Slot {
    alignas(T) unsigned char bytes[sizeof(T)];
    T *get() { return reinterpret_cast<T *>(bytes); }
};

Slot<BufferDataLoader> g_loader;
Slot<Program> g_program;
Slot<MemoryAllocator> g_method_alloc;
Slot<MemoryAllocator> g_temp_alloc;
Slot<HierarchicalAllocator> g_planned;
Slot<MemoryManager> g_mm;
Slot<Method> g_method;
Span<uint8_t> g_planned_spans[kMaxPlanned];
void *g_input_buf[kMaxInputs];   /* our copy for inputs that are not memory planned */
bool g_have_program = false;
bool g_have_method = false;

/* What the app last handed set_input, so the first call can be repeated. */
struct InputSrc {
    const void *data;
    uint32_t n;
    ScalarType type;
    bool set;
    uint32_t hash;   /* of the app's bytes when it set them, before the first execute */
};
InputSrc g_src[kMaxInputs];
bool g_first_done = false;

/* FNV-1a over 32-bit words: a change detector, not a checksum anyone stores. */
uint32_t hash_bytes(const void *p, size_t n, uint32_t h = 0x811C9DC5u) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w;
        std::memcpy(&w, b + i, 4);
        h = (h ^ w) * 0x01000193u;
    }
    for (; i < n; i++) h = (h ^ b[i]) * 0x01000193u;
    return h;
}

[[noreturn]] void fatal(uint32_t code, Error err, const char *msg) {
    e8fw_fail(code, static_cast<uint32_t>(err), msg);
}

Method &method_of(et_method_t *m) {
    if (m == nullptr || !g_have_method) fatal(E8FW_ERR_METHOD, Error::InvalidState, "no method");
    return *g_method.get();
}

Tensor input_tensor(Method &m, int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= m.inputs_size())
        fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input index out of range");
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const EValue &ev = m.get_input(static_cast<size_t>(idx));
#pragma GCC diagnostic pop
    if (!ev.isTensor()) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input is not a tensor");
    return ev.toTensor();
}

et_status_t set_input(et_method_t *mh, int idx, const void *data, uint32_t n, ScalarType want) {
    Method &m = method_of(mh);
    Tensor dst = input_tensor(m, idx);
    if (dst.scalar_type() != want) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input dtype differs from the program");
    if (static_cast<size_t>(dst.numel()) != n) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input element count differs from the program");
    const size_t nbytes = dst.nbytes();
    void *src = const_cast<void *>(data);
    if (g_input_buf[idx] != nullptr) {          /* not memory planned: share our copy */
        std::memcpy(g_input_buf[idx], data, nbytes);
        src = g_input_buf[idx];
    }
    TensorImpl impl(want, dst.dim(),
                    const_cast<TensorImpl::SizesType *>(dst.sizes().data()), src,
                    const_cast<TensorImpl::DimOrderType *>(dst.dim_order().data()),
                    const_cast<TensorImpl::StridesType *>(dst.strides().data()));
    Error e = m.set_input(EValue(Tensor(&impl)), static_cast<size_t>(idx));
    if (e != Error::Ok) fatal(E8FW_ERR_METHOD, e, "set_input failed");
    /* Before the first execute only: where the app's bytes are and their hash,
     * so the repeats can put them back and tell whether the app's buffer still
     * holds them. Reading them again right after the copy leaves the caches as
     * the copy did. The repeats' own set_input calls leave this alone. */
    if (!g_first_done) g_src[idx] = InputSrc{data, n, want, true, hash_bytes(data, nbytes)};
    return ET_OK;
}

et_status_t get_output(et_method_t *mh, int idx, void *out, uint32_t n, ScalarType want) {
    Method &m = method_of(mh);
    if (idx < 0 || static_cast<size_t>(idx) >= m.outputs_size())
        fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output index out of range");
    const EValue &ev = m.get_output(static_cast<size_t>(idx));
    if (!ev.isTensor()) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output is not a tensor");
    Tensor t = ev.toTensor();
    if (t.scalar_type() != want) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output dtype differs from the app");
    if (static_cast<size_t>(t.numel()) != n) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output element count differs from the app");
    std::memcpy(out, t.const_data_ptr(), t.nbytes());
    return ET_OK;
}

}  // namespace

extern "C" {

et_program_t *et_program_load(const uint8_t *buf, uint32_t size) {
    executorch::runtime::runtime_init();
    new (g_loader.get()) BufferDataLoader(buf, size);
    Result<Program> p = Program::load(g_loader.get(), Program::Verification::Minimal);
    if (!p.ok()) fatal(E8FW_ERR_PTE_LOAD, p.error(), "Program::load failed");
    new (g_program.get()) Program(std::move(p.get()));
    g_have_program = true;
    return reinterpret_cast<et_program_t *>(g_program.get());
}

et_method_t *et_program_method(et_program_t *program, const char *name) {
    if (program == nullptr || !g_have_program) fatal(E8FW_ERR_METHOD, Error::InvalidState, "no program");
    Program &prog = *g_program.get();

    uint8_t *mpool, *tpool;
    size_t mpool_n, tpool_n;
    e8fw_pools(&mpool, &mpool_n, &tpool, &tpool_n);
    MemoryAllocator *ma = new (g_method_alloc.get()) MemoryAllocator(static_cast<uint32_t>(mpool_n), mpool);
    MemoryAllocator *ta = new (g_temp_alloc.get()) MemoryAllocator(static_cast<uint32_t>(tpool_n), tpool);

    Result<MethodMeta> meta = prog.method_meta(name);
    if (!meta.ok()) fatal(E8FW_ERR_METHOD, meta.error(), "method_meta failed");
    size_t n_planned = meta->num_memory_planned_buffers();
    if (n_planned > kMaxPlanned) fatal(E8FW_ERR_METHOD, Error::NotSupported, "too many planned buffers");
    for (size_t i = 0; i < n_planned; i++) {
        size_t sz = static_cast<size_t>(meta->memory_planned_buffer_size(i).get());
        uint8_t *b = static_cast<uint8_t *>(ma->allocate(sz, 16));
        if (b == nullptr) fatal(E8FW_ERR_METHOD, Error::MemoryAllocationFailed, "method pool too small for planned memory");
        g_planned_spans[i] = Span<uint8_t>(b, sz);
    }
    HierarchicalAllocator *planned = new (g_planned.get())
        HierarchicalAllocator(Span<Span<uint8_t>>(g_planned_spans, n_planned));
    MemoryManager *mm = new (g_mm.get()) MemoryManager(ma, planned, ta);

    Result<Method> m = prog.load_method(name, mm);
    if (!m.ok()) fatal(E8FW_ERR_METHOD, m.error(), "load_method failed");
    new (g_method.get()) Method(std::move(m.get()));
    g_have_method = true;
    Method &method = *g_method.get();

    /* Inputs the planner left unplanned get a buffer of their own. */
    size_t n_in = method.inputs_size();
    if (n_in > kMaxInputs) fatal(E8FW_ERR_METHOD, Error::NotSupported, "too many inputs");
    for (size_t i = 0; i < n_in; i++) {
        g_input_buf[i] = nullptr;
        auto tm = meta->input_tensor_meta(i);
        if (!tm.ok() || tm->is_memory_planned()) continue;
        g_input_buf[i] = ma->allocate(tm->nbytes(), 16);
        if (g_input_buf[i] == nullptr) fatal(E8FW_ERR_METHOD, Error::MemoryAllocationFailed, "no room for an input buffer");
    }
    uint8_t *mark = static_cast<uint8_t *>(ma->allocate(1, 1));
    board_uart_printf("e8fw: method %s loaded, %u planned buffer(s), method pool used %lu B\r\n",
                      name, (unsigned)n_planned, (unsigned long)(mark ? mark - mpool : -1));
    return reinterpret_cast<et_method_t *>(g_method.get());
}

uint32_t et_method_input_numel(et_method_t *mh, int idx) {
    return static_cast<uint32_t>(input_tensor(method_of(mh), idx).numel());
}

uint32_t et_method_output_numel(et_method_t *mh, int idx) {
    Method &m = method_of(mh);
    if (idx < 0 || static_cast<size_t>(idx) >= m.outputs_size()) return 0;
    const EValue &ev = m.get_output(static_cast<size_t>(idx));
    return ev.isTensor() ? static_cast<uint32_t>(ev.toTensor().numel()) : 0u;
}

float *et_method_input_float_buffer(et_method_t *mh, int idx, uint32_t n) {
    Method &m = method_of(mh);
    Tensor t = input_tensor(m, idx);
    if (t.scalar_type() != ScalarType::Float) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input dtype differs from the program");
    if (static_cast<size_t>(t.numel()) != n) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "input element count differs from the program");
    if (g_input_buf[idx] != nullptr) return static_cast<float *>(g_input_buf[idx]);
    return t.mutable_data_ptr<float>();         /* memory planned: the planned buffer */
}

et_status_t et_method_commit_input_float(et_method_t *mh, int idx, uint32_t n) {
    /* set_input without its copy: the app wrote the elements into
     * et_method_input_float_buffer's storage, which is the data pointer. */
    float *buf = et_method_input_float_buffer(mh, idx, n);
    Method &m = method_of(mh);
    Tensor dst = input_tensor(m, idx);
    TensorImpl impl(ScalarType::Float, dst.dim(),
                    const_cast<TensorImpl::SizesType *>(dst.sizes().data()), buf,
                    const_cast<TensorImpl::DimOrderType *>(dst.dim_order().data()),
                    const_cast<TensorImpl::StridesType *>(dst.strides().data()));
    Error e = m.set_input(EValue(Tensor(&impl)), static_cast<size_t>(idx));
    if (e != Error::Ok) fatal(E8FW_ERR_METHOD, e, "set_input failed");
    if (!g_first_done) g_src[idx] = InputSrc{buf, n, ScalarType::Float, true, hash_bytes(buf, dst.nbytes())};
    return ET_OK;
}

const float *et_method_output_float_data(et_method_t *mh, int idx, uint32_t n) {
    Method &m = method_of(mh);
    if (idx < 0 || static_cast<size_t>(idx) >= m.outputs_size())
        fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output index out of range");
    const EValue &ev = m.get_output(static_cast<size_t>(idx));
    if (!ev.isTensor()) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output is not a tensor");
    Tensor t = ev.toTensor();
    if (t.scalar_type() != ScalarType::Float) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output dtype differs from the app");
    if (static_cast<size_t>(t.numel()) != n) fatal(E8FW_ERR_METHOD, Error::InvalidArgument, "output element count differs from the app");
    return t.const_data_ptr<float>();
}

et_status_t et_method_set_input_float(et_method_t *m, int idx, const float *data, uint32_t n) {
    return set_input(m, idx, data, n, ScalarType::Float);
}

et_status_t et_method_set_input_int64(et_method_t *m, int idx, const int64_t *data, uint32_t n) {
    return set_input(m, idx, data, n, ScalarType::Long);
}

et_status_t et_method_set_input_int8(et_method_t *m, int idx, const int8_t *data, uint32_t n) {
    return set_input(m, idx, data, n, ScalarType::Char);
}

}  // extern "C"

namespace {

/* The whole call: CPU cycles from the start of execute to its end, so the
 * input quantize, the output dequantize, any operator off the NPU and the NPU
 * jobs themselves are all inside it. */
uint32_t timed_execute(Method &m) {
    uint64_t t0 = e8fw_cycles();
    Error e = m.execute();
    uint64_t t1 = e8fw_cycles();
    if (e != Error::Ok) fatal(E8FW_ERR_EXECUTE, e, "execute failed");
    /* A call longer than 2^32 cycles (10.7 s at 400 MHz) saturates, and says so. */
    uint64_t d = t1 - t0;
    uint32_t c = d > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(d);
    if (d > 0xFFFFFFFFull) e8fw_mailbox.timing = e8fw_mailbox.timing | E8FW_TIMING_SATURATED;
    e8fw_exec_record(c);
    return c;
}

uint32_t hash_outputs(Method &m) {
    uint32_t h = 0x811C9DC5u;
    for (size_t i = 0; i < m.outputs_size(); i++) {
        const EValue &ev = m.get_output(i);
        if (ev.isTensor()) h = hash_bytes(ev.toTensor().const_data_ptr(), ev.toTensor().nbytes(), h);
    }
    return h;
}

/* Every tensor input was set by the app, so set_input from the app's buffer can
 * put it back. Reads no tensor data: the first call runs on the caches the app
 * left. A buffer the app changed after set_input is caught before a repeat
 * (its hash differs) or by the output comparison after it. */
bool inputs_restorable(Method &m) {
    size_t n = m.inputs_size();
    if (n > kMaxInputs) return false;
    for (size_t i = 0; i < n; i++) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        const EValue &ev = m.get_input(i);
#pragma GCC diagnostic pop
        if (ev.isTensor() && !g_src[i].set) return false;
    }
    return true;
}

uint32_t warm_wanted() {
    uint32_t req = e8fw_mailbox.warm_req;
    if (req == E8FW_WARM_OFF) return 0;
    if (req == 0) req = E8FW_WARM_CALLS;
    return req > E8FW_WARM_MAX ? E8FW_WARM_MAX : req;
}

void time_first_call(et_method_t *mh, Method &m) {
    bool restorable = inputs_restorable(m);
    uint32_t want = warm_wanted();
    uint32_t cold = timed_execute(m);
    e8fw_mailbox.exec_cold_cycles = cold;
    if (want == 0) return;
    e8fw_mailbox.timing = e8fw_mailbox.timing | E8FW_TIMING_WARM;
    if (!restorable) {
        e8fw_mailbox.timing = e8fw_mailbox.timing | E8FW_TIMING_NO_INPUT;
        return;
    }
    uint32_t ref = hash_outputs(m);
    uint32_t warm[E8FW_WARM_MAX];
    uint32_t n = 0, flags = E8FW_TIMING_SAME_OUT;
    uint64_t spent = 0;
    uint32_t npu0 = e8fw_mailbox.npu_invocations;
    uint64_t npu_cyc0 = e8fw_mailbox.npu_cycles_total;
    while (n < want) {
        if (n >= E8FW_WARM_MIN && spent >= E8FW_WARM_BUDGET_CYCLES) { flags |= E8FW_TIMING_BUDGET; break; }
        bool same = true;
        for (size_t i = 0; i < m.inputs_size(); i++) {
            if (!g_src[i].set) continue;
            Tensor t = input_tensor(m, static_cast<int>(i));
            if (hash_bytes(g_src[i].data, t.nbytes()) != g_src[i].hash) { same = false; break; }
            set_input(mh, static_cast<int>(i), g_src[i].data, g_src[i].n, g_src[i].type);
        }
        if (!same) { flags = (flags & ~E8FW_TIMING_SAME_OUT) | E8FW_TIMING_NO_INPUT; break; }
        warm[n] = timed_execute(m);
        spent += warm[n];
        n++;
        if (hash_outputs(m) != ref) { flags = (flags & ~E8FW_TIMING_SAME_OUT) | E8FW_TIMING_OUT_DIFF; break; }
    }
    /* median by insertion sort (n is at most E8FW_WARM_MAX) */
    for (uint32_t i = 1; i < n; i++) {
        uint32_t v = warm[i], j = i;
        while (j > 0 && warm[j - 1] > v) { warm[j] = warm[j - 1]; j--; }
        warm[j] = v;
    }
    e8fw_mailbox.warm_calls = n;
    if (n) {
        e8fw_mailbox.warm_cycles_p50 = (n & 1u) ? warm[n / 2]
            : static_cast<uint32_t>((static_cast<uint64_t>(warm[n / 2 - 1]) + warm[n / 2]) / 2u);
        e8fw_mailbox.warm_cycles_min = warm[0];
        e8fw_mailbox.warm_cycles_max = warm[n - 1];
    }
    e8fw_mailbox.warm_npu_calls = e8fw_mailbox.npu_invocations - npu0;
    e8fw_mailbox.warm_npu_cycles_total = e8fw_mailbox.npu_cycles_total - npu_cyc0;
    e8fw_mailbox.timing = e8fw_mailbox.timing | flags;
    board_uart_printf("e8fw: first call %lu cycles cold, %lu warm repeat(s), median %lu, timing 0x%lx\r\n",
                      (unsigned long)cold, (unsigned long)n, (unsigned long)e8fw_mailbox.warm_cycles_p50,
                      (unsigned long)e8fw_mailbox.timing);
}

}  // namespace

extern "C" {

et_status_t et_method_execute(et_method_t *mh) {
    Method &m = method_of(mh);
    if (!g_first_done) {
        g_first_done = true;
        time_first_call(mh, m);
    } else {
        (void)timed_execute(m);
    }
    return ET_OK;
}

et_status_t et_method_get_output_float(et_method_t *m, int idx, float *out, uint32_t n) {
    return get_output(m, idx, out, n, ScalarType::Float);
}

et_status_t et_method_get_output_int8(et_method_t *m, int idx, int8_t *out, uint32_t n) {
    return get_output(m, idx, out, n, ScalarType::Char);
}

}  // extern "C"
