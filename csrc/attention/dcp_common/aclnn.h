#pragma once

#include "aclnn_runtime.h"
#include <limits>
#include <vector>

namespace dcp {
// ACLNN queries are synchronous. The queued launch must retain the tensors,
// their descriptors and the optional HCCL group name until the host call runs.
struct AclnnCall {
    std::vector<std::pair<at::Tensor, std::shared_ptr<aclTensor>>> tensors;
    std::shared_ptr<std::string> group;

    aclTensor *tensor(const at::Tensor &value, aclDataType type)
    {
        tensors.emplace_back(value, sgl_cann::tensor_descriptor(value, type));
        return tensors.back().second.get();
    }

    template <typename Query, typename Execute, typename... Args>
    void run(const char *name, Query query, Execute execute, Args... args)
    {
        uint64_t size = 0;
        aclOpExecutor *executor = nullptr;
        TORCH_CHECK(query(args..., &size, &executor) == ACL_SUCCESS, name,
                    " workspace query failed: ", aclGetRecentErrMsg());
        TORCH_CHECK(size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "ACLNN workspace too large");
        auto workspace = at::empty({static_cast<int64_t>(size)}, tensors.front().first.options().dtype(at::kByte));
        auto stream = c10_npu::getCurrentNPUStream();
        for (auto &entry : tensors)
            entry.first.record_stream(stream);
        workspace.record_stream(stream);
        auto launch = [name, execute, size, executor, workspace, acl_stream = stream.stream(false),
                       keep_alive = std::move(*this)]() -> int {
            const auto rc = execute(size ? workspace.data_ptr() : nullptr, size, executor, acl_stream);
            TORCH_CHECK(rc == ACL_SUCCESS, name, " execution failed: ", aclGetRecentErrMsg());
            return rc;
        };
        at_npu::native::OpCommand::RunOpApi(name, launch);
    }
};
}  // namespace dcp
