#pragma once

#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/utils/exception.hpp>

#include <format>

namespace deep_gemm {

using AscendJIT = deep_jit::Runtime<deep_jit::Ascend>;

inline deep_jit::LazyInit<AscendJIT> jit(nullptr);

class Runtime
{
    int num_sms = 0;
    bool dry_run = false;

public:
    int get_num_sms() const
    {
        return num_sms == 0 ? jit->device.get_num_sms() : num_sms;
    }

    void set_num_sms(const int &n)
    {
        DJ_HOST_ASSERT(n > 0 and n <= jit->device.get_num_sms());
        num_sms = n;
    }

    void set_dry_run(const bool value)
    {
        dry_run = value;
    }

    bool get_dry_run() const
    {
        return dry_run;
    }
};

inline auto runtime = deep_jit::LazyInit<Runtime>([] { return std::make_shared<Runtime>(); });

inline void init_jit(const std::string &version, const std::string &library_root_path)
{
    const auto library_root = std::filesystem::absolute(library_root_path).lexically_normal();
    const auto include_dir = library_root / "include";
    const deep_jit::Config config(library_root, "DG", version, {include_dir}, {"deep_gemm/"});

    jit = deep_jit::LazyInit<AscendJIT>([config] {
        auto jit_runtime = std::make_shared<AscendJIT>(config);
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back("--cce-disable-vf-stack-reserved-ubuf");
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
        if (deep_jit::get_env<bool>("DG_JIT_WITH_LINEINFO")) jit_runtime->default_compiler_options.debug_info = true;
        return jit_runtime;
    });
}

aclrtStream get_current_npu_stream();

// Replicate compact kernel arguments across kNumArgCopies x kArgCopyStrideBytes slices to avoid 96-core cold-L2
// contention.
template <typename KernelPtr, typename Args>
inline void launch_replicated(const KernelPtr &kernel, const deep_jit::ascend::LaunchOptions &options, const Args &args)
{
    static_assert(std::is_trivially_copyable_v<Args> and sizeof(Args) <= kArgCopyStrideBytes and
                  alignof(Args) <= kArgCopyStrideBytes);
    struct alignas(kArgCopyStrideBytes) Slot {
        uint8_t bytes[kArgCopyStrideBytes];
    };
    Slot slot{};
    std::memcpy(slot.bytes, &args, sizeof(args));
    std::array<Slot, kNumArgCopies> replicated;
    replicated.fill(slot);
    jit->launch(kernel, options, replicated);
}

}  // namespace deep_gemm
