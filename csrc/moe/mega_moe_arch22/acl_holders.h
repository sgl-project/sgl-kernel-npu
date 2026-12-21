// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl.h>
#include <torch/library.h>

#include <memory>
#include <utility>
#include <vector>

namespace sgl_mega_moe_arch22 {

struct AclTensorDeleter {
    void operator()(aclTensor *value) const noexcept
    {
        if (value != nullptr) {
            aclDestroyTensor(value);
        }
    }
};

using AclTensorPtr = std::unique_ptr<aclTensor, AclTensorDeleter>;

class TensorListHolder
{
public:
    TensorListHolder() = default;

    template <typename MakeDesc>
    TensorListHolder(const std::vector<at::Tensor> &tensors, aclDataType placeholder_dtype,
                     aclFormat placeholder_format, MakeDesc make_desc)
    {
        init(tensors, placeholder_dtype, placeholder_format, std::move(make_desc));
    }

    ~TensorListHolder()
    {
        reset();
    }

    TensorListHolder(const TensorListHolder &) = delete;
    TensorListHolder &operator=(const TensorListHolder &) = delete;

    TensorListHolder(TensorListHolder &&other) noexcept
        : raw_(std::move(other.raw_)), list_(std::exchange(other.list_, nullptr))
    {}

    TensorListHolder &operator=(TensorListHolder &&other) noexcept
    {
        if (this != &other) {
            reset();
            raw_ = std::move(other.raw_);
            list_ = std::exchange(other.list_, nullptr);
        }
        return *this;
    }

    const aclTensorList *get() const
    {
        return list_;
    }

private:
    template <typename MakeDesc>
    void init(const std::vector<at::Tensor> &tensors, aclDataType placeholder_dtype, aclFormat placeholder_format,
              MakeDesc make_desc)
    {
        std::vector<AclTensorPtr> pending;
        if (tensors.empty()) {
            const int64_t zero = 0;
            const int64_t one = 1;
            auto *placeholder =
                aclCreateTensor(&zero, 1, placeholder_dtype, &one, 0, placeholder_format, &zero, 1, nullptr);
            TORCH_CHECK(placeholder != nullptr, "MegaMoE placeholder aclCreateTensor failed: ", aclGetRecentErrMsg());
            pending.emplace_back(placeholder);
            raw_.push_back(placeholder);
        } else {
            pending.reserve(tensors.size());
            raw_.reserve(tensors.size());
            for (const auto &tensor : tensors) {
                pending.push_back(make_desc(tensor));
                TORCH_CHECK(pending.back() != nullptr,
                            "MegaMoE list element aclCreateTensor failed: ", aclGetRecentErrMsg());
                raw_.push_back(pending.back().get());
            }
        }
        list_ = aclCreateTensorList(raw_.data(), raw_.size());
        TORCH_CHECK(list_ != nullptr, "MegaMoE aclCreateTensorList failed: ", aclGetRecentErrMsg());
        for (auto &desc : pending) {
            desc.release();
        }
    }

    void reset() noexcept
    {
        if (list_ != nullptr) {
            aclDestroyTensorList(list_);
            list_ = nullptr;
        }
        raw_.clear();
    }

    std::vector<const aclTensor *> raw_;
    aclTensorList *list_ = nullptr;
};

struct MegaMoeResources {
    std::shared_ptr<aclTensor> context_d;
    std::shared_ptr<aclTensor> x_d;
    std::shared_ptr<aclTensor> ids_d;
    std::shared_ptr<aclTensor> weights_d;
    TensorListHolder w1;
    TensorListHolder w2;
    TensorListHolder s1;
    TensorListHolder s2;
    TensorListHolder b1;
    TensorListHolder b2;
    std::shared_ptr<aclTensor> mask_d;
    TensorListHolder sw1;
    TensorListHolder sw2;
    TensorListHolder ss1;
    TensorListHolder ss2;
    TensorListHolder sb1;
    TensorListHolder sb2;
    std::shared_ptr<aclTensor> rank_mask_d;
    std::shared_ptr<aclTensor> y_d;
    std::shared_ptr<aclTensor> counts_d;
    std::shared_ptr<aclFloatArray> params_guard;
};

inline std::shared_ptr<aclFloatArray> make_float_array(const std::vector<float> &values)
{
    auto *array = aclCreateFloatArray(values.data(), values.size());
    TORCH_CHECK(array != nullptr, "MegaMoE aclCreateFloatArray failed: ", aclGetRecentErrMsg());
    return {array, [](aclFloatArray *value) { aclDestroyFloatArray(value); }};
}

}  // namespace sgl_mega_moe_arch22
