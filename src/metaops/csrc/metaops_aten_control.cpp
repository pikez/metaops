/*
 * metaops_aten_control.cpp: Generic C++ c10::Dispatcher control-plane interposer.
 *
 * Intercepts small integer/boolean CUDA tensors (<= 64 KiB by default) for a
 * targeted whitelist of ATen control-plane operators at the global
 * `c10::Dispatcher` boundary, executing them on CPU and materializing the
 * results back into the RAM-backed CUDA buffers provided by `libmetaops_cuda.so`.
 *
 * Because this operates inside `libtorch_cpu.so`'s global operator dispatch
 * table, it uniformly covers Python (`torch.*`), C++ (`at::*`), and FFI/Rust
 * (`tch-rs`) callers across all threads without modifying framework code or
 * touching heavy compute / custom operators.
 */

#include <ATen/ATen.h>
#include <ATen/core/boxing/KernelFunction.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/Device.h>
#include <c10/core/DispatchKey.h>
#include <c10/core/ScalarType.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using HostAccessibleFn = int (*)(const void*, size_t);

constexpr size_t kDefaultMaxBytes = 65536;  // 64 KiB

struct AtenState {
    std::mutex mu;
    std::vector<c10::RegistrationHandleRAII> registrations;
    std::unordered_set<std::string> installed_ops;
};

// Construct-on-first-use (intentionally immortal) to avoid both static
// initialization order fiasco when libtorch_cuda runs constructors before
// libmetaops_aten, and static destruction order fiasco against c10::Dispatcher.
AtenState& aten_state() {
    static auto* state = new AtenState();
    return *state;
}

std::atomic<int> g_aten_active{0};
std::atomic<uint64_t> g_intercept_hits{0};

thread_local bool t_in_control_plane = false;

struct ReentryGuard {
    bool prev;
    ReentryGuard() : prev(t_in_control_plane) { t_in_control_plane = true; }
    ~ReentryGuard() { t_in_control_plane = prev; }
};

size_t get_max_bytes() {
    static size_t limit = []() -> size_t {
        const char* env = std::getenv("METAOPS_CUDA_CONTROL_PLANE_MAX_BYTES");
        if (env && env[0] != '\0') {
            char* end = nullptr;
            unsigned long long v = std::strtoull(env, &end, 10);
            if (end != env && *end == '\0' && v > 0) {
                return static_cast<size_t>(v);
            }
        }
        return kDefaultMaxBytes;
    }();
    return limit;
}

bool trace_enabled() {
    static bool enabled = []() -> bool {
        const char* env = std::getenv("METAOPS_ATEN_TRACE");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool aten_disabled_by_env() {
    const char* env = std::getenv("METAOPS_ATEN_CONTROL_PLANE");
    if (env && std::strcmp(env, "0") == 0) {
        return true;
    }
    return false;
}

HostAccessibleFn resolve_host_accessible() {
    static std::atomic<int> init_state{0};
    static HostAccessibleFn cached = nullptr;
    if (init_state.load(std::memory_order_acquire) == 0) {
        void* sym = dlsym(RTLD_DEFAULT, "metaops_cuda_is_host_accessible");
        if (sym) {
            cached = reinterpret_cast<HostAccessibleFn>(sym);
        }
        init_state.store(1, std::memory_order_release);
    }
    return cached;
}

bool is_host_accessible(const void* ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) {
        return false;
    }
    auto fn = resolve_host_accessible();
    return fn != nullptr && fn(ptr, nbytes) != 0;
}

bool is_int_or_bool_dtype(c10::ScalarType st) {
    switch (st) {
        case c10::ScalarType::Bool:
        case c10::ScalarType::Byte:
        case c10::ScalarType::Char:
        case c10::ScalarType::Short:
        case c10::ScalarType::Int:
        case c10::ScalarType::Long:
            return true;
        default:
            return false;
    }
}

bool is_control_op_name(const std::string& full_name) {
    // Strip "aten::" namespace prefix; ignore non-aten namespaces completely.
    constexpr const char* kPrefix = "aten::";
    if (full_name.compare(0, 6, kPrefix) != 0) {
        return false;
    }
    static const std::unordered_set<std::string> kOps = {
        "arange",
        "linspace",
        "full",
        "fill_",
        "zero_",
        "zeros",
        "ones",
        "cat",
        "stack",
        "sum",
        "cumsum",
        "prod",
        "any",
        "all",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_not",
        "logical_xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_not",
        "bitwise_xor",
        "where",
        "nonzero",
        "masked_select",
        "masked_fill",
        "masked_fill_",
        "index",
        "index_select",
        "index_put",
        "index_put_",
        "index_copy",
        "index_copy_",
        "index_add",
        "index_add_",
        "index_fill",
        "index_fill_",
        "gather",
        "scatter",
        "scatter_",
        "argmax",
        "argmin",
        "max",
        "min",
        "maximum",
        "minimum",
        "clamp",
        "clamp_min",
        "clamp_max",
        "add",
        "add_",
        "sub",
        "sub_",
        "mul",
        "mul_",
        "div",
        "div_",
        "floor_divide",
        "remainder",
        "neg",
        "abs",
        "sort",
        "topk",
        "bincount",
        "_to_copy",
        "copy_",
        "tril",
        "triu",
    };
    return kOps.find(full_name.substr(6)) != kOps.end();
}

at::Tensor cuda_to_cpu_fast(const at::Tensor& t) {
    if (!t.defined() || !t.is_cuda()) {
        return t;
    }
    if (t.numel() == 0) {
        return at::empty(t.sizes(), t.options().device(at::kCPU));
    }
    if (t.is_contiguous()) {
        const size_t nbytes = static_cast<size_t>(t.numel()) * t.element_size();
        const void* ptr = t.const_data_ptr();
        if (is_host_accessible(ptr, nbytes)) {
            at::Tensor out = at::empty(t.sizes(), t.options().device(at::kCPU));
            std::memcpy(out.data_ptr(), ptr, nbytes);
            return out;
        }
    }
    return t.detach().to(at::kCPU, /*non_blocking=*/false, /*copy=*/true);
}

void copy_cpu_into_cuda_fast(at::Tensor& dst_cuda, const at::Tensor& src_cpu) {
    if (!dst_cuda.defined() || !src_cpu.defined()) {
        return;
    }
    if (dst_cuda.sizes() != src_cpu.sizes()) {
        dst_cuda.resize_(src_cpu.sizes());
    }
    if (dst_cuda.numel() == 0) {
        return;
    }
    if (dst_cuda.is_contiguous() && dst_cuda.scalar_type() == src_cpu.scalar_type() &&
        dst_cuda.sizes() == src_cpu.sizes()) {
        at::Tensor src_contig = src_cpu.is_contiguous() ? src_cpu : src_cpu.contiguous();
        const size_t nbytes = static_cast<size_t>(dst_cuda.numel()) * dst_cuda.element_size();
        void* dst_ptr = dst_cuda.data_ptr();
        if (is_host_accessible(dst_ptr, nbytes)) {
            std::memcpy(dst_ptr, src_contig.const_data_ptr(), nbytes);
            return;
        }
    }
    dst_cuda.detach().copy_(src_cpu, /*non_blocking=*/false);
}

at::Tensor cpu_to_cuda_fast(const at::Tensor& src_cpu, c10::Device target_dev) {
    if (!src_cpu.defined()) {
        return src_cpu;
    }
    at::Tensor out = at::empty(src_cpu.sizes(), src_cpu.options().device(target_dev));
    if (src_cpu.numel() > 0) {
        copy_cpu_into_cuda_fast(out, src_cpu);
    }
    return out;
}

struct ScanResult {
    bool eligible = true;
    bool has_cuda_tensor = false;
    bool has_cpu_tensor = false;
    c10::Device cuda_device{c10::kCUDA, 0};
};

void scan_tensor(const at::Tensor& t, size_t max_bytes, ScanResult& res) {
    if (!t.defined()) {
        return;
    }
    if (t.is_cuda()) {
        res.has_cuda_tensor = true;
        res.cuda_device = t.device();
        if (!is_int_or_bool_dtype(t.scalar_type())) {
            res.eligible = false;
            return;
        }
        const size_t nbytes = static_cast<size_t>(t.numel()) * t.element_size();
        if (nbytes > max_bytes) {
            res.eligible = false;
            return;
        }
        if (t.is_sparse() || t.is_nested() || t.is_quantized() || t.is_mkldnn()) {
            res.eligible = false;
            return;
        }
    } else if (t.is_cpu()) {
        res.has_cpu_tensor = true;
    } else {
        // Meta / FakeTensor / other backends must never be intercepted.
        res.eligible = false;
    }
}

void scan_ivalue(const c10::IValue& iv, size_t max_bytes, ScanResult& res) {
    if (!res.eligible) {
        return;
    }
    if (iv.isTensor()) {
        scan_tensor(iv.toTensor(), max_bytes, res);
    } else if (iv.isTensorList()) {
        for (const at::Tensor& t : iv.toTensorVector()) {
            scan_tensor(t, max_bytes, res);
            if (!res.eligible) return;
        }
    } else if (iv.isList()) {
        auto list = iv.toListRef();
        for (const c10::IValue& elem : list) {
            if (elem.isTensor()) {
                scan_tensor(elem.toTensor(), max_bytes, res);
                if (!res.eligible) return;
            }
        }
    }
}

c10::IValue convert_ivalue_to_cpu(const c10::IValue& iv) {
    if (iv.isTensor()) {
        return c10::IValue(cuda_to_cpu_fast(iv.toTensor()));
    }
    if (iv.isTensorList()) {
        c10::List<at::Tensor> out;
        for (const at::Tensor& t : iv.toTensorVector()) {
            out.push_back(cuda_to_cpu_fast(t));
        }
        return c10::IValue(std::move(out));
    }
    if (iv.isList()) {
        auto orig = iv.toList();
        auto elem_type = orig.elementType();
        if (elem_type->kind() == c10::TypeKind::OptionalType) {
            auto inner = elem_type->expect<c10::OptionalType>()->getElementType();
            if (inner->kind() == c10::TypeKind::TensorType) {
                c10::List<std::optional<at::Tensor>> out;
                for (size_t i = 0; i < orig.size(); ++i) {
                    const c10::IValue& item = orig.get(i);
                    if (item.isTensor()) {
                        out.push_back(cuda_to_cpu_fast(item.toTensor()));
                    } else {
                        out.push_back(std::nullopt);
                    }
                }
                return c10::IValue(std::move(out));
            }
        }
    }
    if (iv.isDevice()) {
        c10::Device d = iv.toDevice();
        if (d.is_cuda()) {
            return c10::IValue(c10::Device(c10::kCPU));
        }
    }
    return iv;
}

bool should_skip_for_op_semantics(
    const c10::FunctionSchema& schema,
    const torch::jit::Stack* stack,
    size_t base,
    size_t n_args,
    const ScanResult& scan) {
    // Only handle same-device CUDA-only ops; mixed CPU/CUDA (e.g. H2D/D2H copy_ or _to_copy)
    // already go through cudaMemcpyAsync / smart_memcpy in libmetaops_cuda.so.
    if ((schema.name() == "aten::copy_" || schema.name() == "aten::_to_copy") &&
        scan.has_cpu_tensor) {
        return true;
    }
    const auto& args = schema.arguments();
    for (size_t i = 0; i < n_args; ++i) {
        const c10::IValue& iv = (*stack)[base + i];
        if (args[i].name() == "device" && iv.isDevice() && !iv.toDevice().is_cuda()) {
            return true;
        }
        // Check explicit output dtype arguments (e.g. sum(dtype=float32)) and skip
        // if the caller explicitly requests a non-integer/bool output dtype.
        if (args[i].name() == "dtype" && iv.isInt()) {
            auto st = static_cast<c10::ScalarType>(iv.toInt());
            if (!is_int_or_bool_dtype(st)) {
                return true;
            }
        }
    }
    return false;
}

class MetaOpsAtenFunctor final : public c10::OperatorKernel {
public:
    explicit MetaOpsAtenFunctor(
        c10::SafeKernelFunction orig_cuda,
        c10::SafeKernelFunction cpu_kernel,
        bool is_copy_op)
        : orig_cuda_(std::move(orig_cuda)),
          cpu_kernel_(std::move(cpu_kernel)),
          is_copy_op_(is_copy_op) {}

    void operator()(
        const c10::OperatorHandle& op,
        c10::DispatchKeySet ks,
        torch::jit::Stack* stack) {
        if (t_in_control_plane || g_aten_active.load(std::memory_order_relaxed) == 0) {
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        }

        const auto& schema = op.schema();
        const size_t n_args = schema.arguments().size();
        if (stack->size() < n_args) {
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        }
        const size_t base = stack->size() - n_args;
        const size_t max_bytes = get_max_bytes();

        ScanResult scan;
        for (size_t i = 0; i < n_args; ++i) {
            scan_ivalue((*stack)[base + i], max_bytes, scan);
            if (!scan.eligible) {
                break;
            }
        }
        // For aten::copy_, both dst and src must be small CUDA int/bool tensors.
        if (is_copy_op_ && (scan.has_cpu_tensor || !scan.has_cuda_tensor)) {
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        }
        if (!scan.eligible || !scan.has_cuda_tensor ||
            should_skip_for_op_semantics(schema, stack, base, n_args, scan)) {
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        }

        ReentryGuard guard;

        // Snapshot original arguments before converting for CPU execution.
        std::vector<c10::IValue> orig_args(n_args);
        torch::jit::Stack cpu_stack;
        cpu_stack.reserve(n_args);
        for (size_t i = 0; i < n_args; ++i) {
            orig_args[i] = (*stack)[base + i];
            cpu_stack.push_back(convert_ivalue_to_cpu(orig_args[i]));
        }

        // Remember CPU tensor handles for any mutated (in-place / out=) inputs.
        std::vector<std::pair<size_t, at::Tensor>> mutated_inputs;
        const auto& schema_args = schema.arguments();
        for (size_t i = 0; i < n_args; ++i) {
            if (schema_args[i].alias_info() != nullptr &&
                schema_args[i].alias_info()->isWrite() &&
                orig_args[i].isTensor() && orig_args[i].toTensor().is_cuda() &&
                cpu_stack[i].isTensor()) {
                mutated_inputs.emplace_back(i, cpu_stack[i].toTensor());
            }
        }

        // Execute the exact same ATen operator on CPU using its computed CPU kernel
        // (supports both direct CPU kernels and CompositeExplicitAutograd ops like _to_copy).
        try {
            cpu_kernel_.callBoxed(op, c10::DispatchKeySet(c10::DispatchKey::CPU), &cpu_stack);
        } catch (const std::exception& e) {
            if (trace_enabled()) {
                std::fprintf(
                    stderr,
                    "[metaops_aten] cpu_exec ERROR %s.%s: %s\n",
                    op.operator_name().name.c_str(),
                    op.operator_name().overload_name.c_str(),
                    e.what());
            }
            // Fall back cleanly to original CUDA kernel on any unexpected CPU dispatch error.
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        } catch (...) {
            orig_cuda_.callBoxed(op, ks, stack);
            return;
        }

        g_intercept_hits.fetch_add(1, std::memory_order_relaxed);
        if (trace_enabled()) {
            std::fprintf(
                stderr,
                "[metaops_aten] cpu_exec %s.%s\n",
                op.operator_name().name.c_str(),
                op.operator_name().overload_name.c_str());
        }

        // Materialize any mutated in-place / out= inputs back to their original CUDA tensors.
        for (const auto& entry : mutated_inputs) {
            at::Tensor dst = orig_args[entry.first].toTensor();
            copy_cpu_into_cuda_fast(dst, entry.second);
        }

        // Build return values on the original stack, preserving aliases to mutated inputs.
        const auto& schema_rets = schema.returns();
        const size_t n_rets = schema_rets.size();
        stack->resize(base);
        for (size_t r = 0; r < n_rets; ++r) {
            const c10::IValue& cpu_ret = cpu_stack[r];
            // If this return aliases a mutated CUDA input tensor, return that exact input tensor.
            bool aliased_to_input = false;
            const auto* ret_alias = schema_rets[r].alias_info();
            if (ret_alias != nullptr && !ret_alias->beforeSets().empty()) {
                for (const auto& entry : mutated_inputs) {
                    const auto* arg_alias = schema_args[entry.first].alias_info();
                    if (arg_alias != nullptr) {
                        for (const auto& s : ret_alias->beforeSets()) {
                            if (arg_alias->beforeSets().count(s) > 0) {
                                stack->push_back(orig_args[entry.first]);
                                aliased_to_input = true;
                                break;
                            }
                        }
                    }
                    if (aliased_to_input) break;
                }
            }
            if (aliased_to_input) {
                continue;
            }
            if (cpu_ret.isTensor()) {
                stack->push_back(c10::IValue(cpu_to_cuda_fast(cpu_ret.toTensor(), scan.cuda_device)));
            } else if (cpu_ret.isTensorList()) {
                c10::List<at::Tensor> out_list;
                for (const at::Tensor& t : cpu_ret.toTensorVector()) {
                    out_list.push_back(cpu_to_cuda_fast(t, scan.cuda_device));
                }
                stack->push_back(c10::IValue(std::move(out_list)));
            } else {
                stack->push_back(cpu_ret);
            }
        }
    }

private:
    c10::SafeKernelFunction orig_cuda_;
    c10::SafeKernelFunction cpu_kernel_;
    bool is_copy_op_;
};

}  // namespace

extern "C" {

int metaops_aten_install(void) {
    if (aten_disabled_by_env()) {
        return 0;
    }
    auto& state = aten_state();
    std::lock_guard<std::mutex> lock(state.mu);

    auto& disp = c10::Dispatcher::singleton();
    auto probe_op = disp.findSchema({"aten::index_select", ""});
    if (!probe_op.has_value() || !probe_op->hasKernelForDispatchKey(c10::DispatchKey::CUDA)) {
        // libtorch_cuda.so has not finished registering ATen CUDA kernels yet.
        return 0;
    }

    auto cuda_ops = disp.getAllOpNamesForDispatchKey(c10::DispatchKey::CUDA);
    if (cuda_ops.empty()) {
        return 0;
    }

    // Include aten::copy_ and aten::_to_copy explicitly because they register under
    // CompositeExplicitAutograd rather than DispatchKey::CUDA directly, yet handle
    // same-device CUDA dtype casts (e.g. bool -> int32) and strided copies.
    cuda_ops.emplace_back("aten::copy_", "");
    cuda_ops.emplace_back("aten::_to_copy", "");

    int newly_installed = 0;
    for (const auto& op_name : cuda_ops) {
        if (!is_control_op_name(op_name.name)) {
            continue;
        }
        std::string key = op_name.name + "." + op_name.overload_name;
        if (state.installed_ops.count(key) > 0) {
            continue;
        }
        auto op = disp.findSchema(op_name);
        if (!op.has_value() || !op->hasSchema()) {
            continue;
        }
        if (!op->hasComputedKernelForDispatchKey(c10::DispatchKey::CUDA) ||
            !op->hasComputedKernelForDispatchKey(c10::DispatchKey::CPU)) {
            continue;
        }
        c10::SafeKernelFunction orig_cuda =
            op->getComputedKernelForDispatchKey(c10::DispatchKey::CUDA);
        c10::SafeKernelFunction cpu_kernel =
            op->getComputedKernelForDispatchKey(c10::DispatchKey::CPU);
        bool is_copy = (op_name.name == "aten::copy_");
        auto kernel = c10::KernelFunction::makeFromBoxedFunctor(
            std::make_unique<MetaOpsAtenFunctor>(
                std::move(orig_cuda), std::move(cpu_kernel), is_copy));
        state.registrations.push_back(disp.registerImpl(
            op_name,
            c10::DispatchKey::CUDA,
            std::move(kernel),
            /*cpp_signature=*/std::nullopt,
            /*inferred_function_schema=*/nullptr,
            "metaops_aten_control"));
        state.installed_ops.insert(std::move(key));
        ++newly_installed;
    }

    if (state.installed_ops.size() >= 20) {
        g_aten_active.store(1, std::memory_order_release);
        if (trace_enabled() && newly_installed > 0) {
            std::fprintf(
                stderr,
                "[metaops_aten] installed %d CUDA control-plane dispatcher hooks (total=%zu)\n",
                newly_installed,
                state.installed_ops.size());
        }
        return static_cast<int>(state.installed_ops.size());
    }
    return 0;
}

int metaops_aten_is_active(void) {
    return g_aten_active.load(std::memory_order_acquire);
}

uint64_t metaops_aten_get_intercept_count(void) {
    return g_intercept_hits.load(std::memory_order_relaxed);
}

void metaops_aten_reset_intercept_count(void) {
    g_intercept_hits.store(0, std::memory_order_relaxed);
}

}  // extern "C"
