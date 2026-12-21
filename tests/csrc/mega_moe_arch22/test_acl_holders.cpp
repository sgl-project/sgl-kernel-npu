// SPDX-License-Identifier: Apache-2.0
#include "acl_holders.h"

#include <ATen/Functions.h>
#include <torch/library.h>

#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
int next_id = 1;
bool fail_next_list_create = false;
int fail_element_at = -1;
std::unordered_set<const void *> live_tensors;
std::unordered_set<const void *> live_lists;
std::unordered_set<const void *> live_arrays;
std::unordered_map<std::string, int> destroyed_order;
int destroy_seq = 0;

void check(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    std::exit(1);
  }
}

void reset_mock_state() {
  check(live_tensors.empty() && live_lists.empty() && live_arrays.empty(),
        "previous test leaked ACL objects");
  destroyed_order.clear();
  fail_next_list_create = false;
  fail_element_at = -1;
}

const std::vector<at::Tensor> &no_tensors() {
  static const std::vector<at::Tensor> empty;
  return empty;
}

sgl_mega_moe_arch22::AclTensorPtr make_desc(int64_t rows, aclDataType dtype,
                                            aclFormat format = ACL_FORMAT_ND) {
  const int64_t stride = 1;
  auto *desc =
      aclCreateTensor(&rows, 1, dtype, &stride, 0, format, &rows, 1, nullptr);
  return sgl_mega_moe_arch22::AclTensorPtr(desc);
}

int mock_execute(const sgl_mega_moe_arch22::MegaMoeResources *res) {
  const std::shared_ptr<aclTensor> *tensors[] = {
      &res->context_d, &res->x_d,         &res->ids_d, &res->weights_d,
      &res->mask_d,    &res->rank_mask_d, &res->y_d,   &res->counts_d,
  };
  for (const auto *tensor : tensors) {
    if (*tensor != nullptr) {
      check(live_tensors.count(tensor->get()) == 1,
            "tensor descriptor freed before async execute");
    }
  }
  const sgl_mega_moe_arch22::TensorListHolder *lists[] = {
      &res->w1,  &res->w2,  &res->s1,  &res->s2,  &res->b1,  &res->b2,
      &res->sw1, &res->sw2, &res->ss1, &res->ss2, &res->sb1, &res->sb2,
  };
  for (const auto *list : lists) {
    check(list->get() != nullptr && live_lists.count(list->get()) == 1,
          "tensor list freed before async execute");
    const auto *raw = reinterpret_cast<const aclTensorList *>(list->get());
    for (uint64_t i = 0; i < raw->size; ++i) {
      check(live_tensors.count(raw->items[i]) == 1,
            "list element freed before async execute");
    }
  }
  check(live_arrays.count(res->params_guard.get()) == 1,
        "float array freed before async execute");
  check(res->params_guard->size == 2 && res->params_guard->first == 1.5f,
        "float array payload mismatch");
  return 0;
}

void test_empty_placeholder() {
  reset_mock_state();
  const std::vector<at::Tensor> no_tensors;
  int list_id = 0;
  int tensor_id = 0;
  {
    sgl_mega_moe_arch22::TensorListHolder holder(
        no_tensors, ACL_UINT64, ACL_FORMAT_ND,
        [](const at::Tensor &) -> sgl_mega_moe_arch22::AclTensorPtr {
          check(false, "make_desc must not be called for empty list");
          return {};
        });
    const auto *list = reinterpret_cast<const aclTensorList *>(holder.get());
    check(list != nullptr && list->size == 1,
          "empty list must hold one placeholder");
    check(list->items[0]->dim_count == 1 && list->items[0]->first_dim == 0,
          "placeholder shape must be {0}");
    check(list->items[0]->dtype == ACL_UINT64 &&
              list->items[0]->format == ACL_FORMAT_ND,
          "placeholder dtype/format mismatch");
    check(list->items[0]->data == nullptr, "placeholder data must be null");
    list_id = list->id;
    tensor_id = list->items[0]->id;
    check(destroyed_order.empty(),
          "nothing destroyed before holder goes out of scope");
  }
  check(live_tensors.empty() && live_lists.empty() && live_arrays.empty(),
        "placeholder leaked or double-freed");
  check(destroyed_order.count("list:" + std::to_string(list_id)) == 1 &&
            destroyed_order.count("tensor:" + std::to_string(tensor_id)) == 1,
        "placeholder and its list must each be destroyed exactly once");
}

void test_move_semantics() {
  reset_mock_state();
  const std::vector<at::Tensor> empty;
  auto make = [](const at::Tensor &) {
    return make_desc(4, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
  };
  sgl_mega_moe_arch22::TensorListHolder first(empty, ACL_INT8,
                                              ACL_FORMAT_FRACTAL_NZ, make);
  sgl_mega_moe_arch22::TensorListHolder second(std::move(first));
  check(first.get() == nullptr && second.get() != nullptr,
        "move ctor must transfer list ownership");

  sgl_mega_moe_arch22::TensorListHolder third(empty, ACL_FLOAT, ACL_FORMAT_ND,
                                              make);
  third = std::move(second);
  check(second.get() == nullptr && third.get() != nullptr,
        "move assign must transfer list ownership");
  check(live_lists.size() == 1 && live_tensors.size() == 1,
        "move assign leaked or double-freed");
  third = std::move(third);
  check(third.get() != nullptr, "self move assign must keep ownership");
}

void test_failed_construction() {
  reset_mock_state();
  const auto x = at::empty({2, 4}, at::TensorOptions().dtype(at::kChar));
  const std::vector<at::Tensor> two_tensors{x, x};
  auto make = [](const at::Tensor &) {
    return make_desc(4, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
  };

  fail_element_at = 1;
  bool threw = false;
  try {
    sgl_mega_moe_arch22::TensorListHolder holder(
        two_tensors, ACL_INT8, ACL_FORMAT_FRACTAL_NZ,
        [](const at::Tensor &) -> sgl_mega_moe_arch22::AclTensorPtr {
          if (fail_element_at == 1) {
            fail_element_at = -1;
            return {};
          }
          return make_desc(4, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
        });
  } catch (const c10::Error &) {
    threw = true;
  }
  check(threw && live_tensors.empty() && live_lists.empty(),
        "null element descriptor must clean up prior elements");

  reset_mock_state();
  fail_next_list_create = true;
  threw = false;
  try {
    sgl_mega_moe_arch22::TensorListHolder holder(two_tensors, ACL_INT8,
                                                 ACL_FORMAT_FRACTAL_NZ, make);
  } catch (const c10::Error &) {
    threw = true;
  }
  check(threw && live_tensors.empty() && live_lists.empty(),
        "failed aclCreateTensorList must clean up all element descriptors");
}

void test_deferred_launch_lifetime() {
  reset_mock_state();
  const auto x = at::empty({2, 4}, at::TensorOptions().dtype(at::kBFloat16));
  const std::vector<at::Tensor> two_tensors{x, x};
  auto nd_make = [](const at::Tensor &) { return make_desc(8, ACL_INT8); };
  auto w_make = [](const at::Tensor &) {
    return make_desc(16, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
  };
  auto float_make = [](const at::Tensor &) { return make_desc(4, ACL_FLOAT); };

  auto resources = std::make_shared<sgl_mega_moe_arch22::MegaMoeResources>();
  resources->context_d = make_desc(4, ACL_INT32);
  resources->x_d = make_desc(8, ACL_BF16);
  resources->w1 = sgl_mega_moe_arch22::TensorListHolder(
      two_tensors, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, w_make);
  resources->w2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_INT8, ACL_FORMAT_FRACTAL_NZ, w_make);
  resources->s1 = sgl_mega_moe_arch22::TensorListHolder(two_tensors, ACL_UINT64,
                                                        ACL_FORMAT_ND, nd_make);
  resources->s2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_UINT64, ACL_FORMAT_ND, nd_make);
  resources->b1 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_FLOAT, ACL_FORMAT_ND, float_make);
  resources->b2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_FLOAT, ACL_FORMAT_ND, float_make);
  resources->sw1 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_INT8, ACL_FORMAT_FRACTAL_NZ, w_make);
  resources->sw2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_INT8, ACL_FORMAT_FRACTAL_NZ, w_make);
  resources->ss1 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_UINT64, ACL_FORMAT_ND, nd_make);
  resources->ss2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_UINT64, ACL_FORMAT_ND, nd_make);
  resources->sb1 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_FLOAT, ACL_FORMAT_ND, float_make);
  resources->sb2 = sgl_mega_moe_arch22::TensorListHolder(
      no_tensors(), ACL_FLOAT, ACL_FORMAT_ND, float_make);
  resources->y_d = make_desc(8, ACL_BF16);
  resources->params_guard =
      sgl_mega_moe_arch22::make_float_array({1.5f, 0.25f});

  auto keep_alive =
      std::make_shared<std::vector<at::Tensor>>(std::vector<at::Tensor>{x});

  std::function<int()> launch = [keep_alive, resources]() -> int {
    return mock_execute(resources.get());
  };
  resources.reset();
  keep_alive.reset();

  check(live_tensors.size() == 17 && live_lists.size() == 12 &&
            live_arrays.size() == 1,
        "descriptors must stay alive after op returns and before async launch");
  check(launch() == 0, "deferred execute failed");

  launch = nullptr;
  check(live_tensors.empty() && live_lists.empty() && live_arrays.empty(),
        "descriptors must be released once after async launch is destroyed");
}
} // namespace

extern "C" {
aclTensor *aclCreateTensor(const int64_t *dims, uint64_t dim_count,
                           aclDataType dtype, const int64_t *strides,
                           int64_t offset, aclFormat format,
                           const int64_t *storage_dims,
                           uint64_t storage_dim_count, void *data) {
  (void)strides;
  (void)offset;
  (void)storage_dims;
  (void)storage_dim_count;
  auto *tensor = new aclTensor{
      next_id++, dim_count, dim_count > 0 ? dims[0] : 0, dtype, format, data};
  live_tensors.insert(tensor);
  return tensor;
}

int aclDestroyTensor(const aclTensor *tensor) {
  if (tensor != nullptr) {
    check(live_tensors.erase(tensor) == 1, "double destroy or invalid tensor");
    destroyed_order["tensor:" + std::to_string(tensor->id)] = ++destroy_seq;
    delete tensor;
  }
  return 0;
}

aclTensorList *aclCreateTensorList(const aclTensor *const *value,
                                   uint64_t size) {
  if (fail_next_list_create) {
    fail_next_list_create = false;
    return nullptr;
  }
  auto *list = new aclTensorList{next_id++, value, size};
  live_lists.insert(list);
  return list;
}

int aclDestroyTensorList(const aclTensorList *list) {
  if (list != nullptr) {
    check(live_lists.erase(list) == 1, "double destroy or invalid tensor list");
    for (uint64_t i = 0; i < list->size; ++i) {
      aclDestroyTensor(list->items[i]);
    }
    destroyed_order["list:" + std::to_string(list->id)] = ++destroy_seq;
    delete list;
  }
  return 0;
}

aclFloatArray *aclCreateFloatArray(const float *value, uint64_t size) {
  auto *array = new aclFloatArray{next_id++, size, size > 0 ? value[0] : 0.0f};
  live_arrays.insert(array);
  return array;
}

int aclDestroyFloatArray(const aclFloatArray *array) {
  if (array != nullptr) {
    check(live_arrays.erase(array) == 1,
          "double destroy or invalid float array");
    delete array;
  }
  return 0;
}

const char *aclGetRecentErrMsg(void) { return "mock error"; }
}

int main() {
  test_empty_placeholder();
  test_move_semantics();
  test_failed_construction();
  test_deferred_launch_lifetime();
  std::cout << "test_acl_holders OK" << std::endl;
  return 0;
}
