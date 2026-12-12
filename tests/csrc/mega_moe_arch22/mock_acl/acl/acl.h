// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

extern "C" {
typedef enum aclDataType {
  ACL_FLOAT = 0,
  ACL_FLOAT16 = 1,
  ACL_INT8 = 2,
  ACL_INT32 = 3,
  ACL_UINT64 = 9,
  ACL_BF16 = 27,
} aclDataType;

typedef enum aclFormat {
  ACL_FORMAT_ND = 2,
  ACL_FORMAT_FRACTAL_NZ = 29,
} aclFormat;

typedef struct aclTensor {
  int id;
  uint64_t dim_count;
  int64_t first_dim;
  aclDataType dtype;
  aclFormat format;
  void *data;
} aclTensor;

typedef struct aclTensorList {
  int id;
  const aclTensor *const *items;
  uint64_t size;
} aclTensorList;

typedef struct aclFloatArray {
  int id;
  uint64_t size;
  float first;
} aclFloatArray;

aclTensor *aclCreateTensor(const int64_t *dims, uint64_t dim_count,
                           aclDataType dtype, const int64_t *strides,
                           int64_t offset, aclFormat format,
                           const int64_t *storage_dims,
                           uint64_t storage_dim_count, void *data);
int aclDestroyTensor(const aclTensor *tensor);
aclTensorList *aclCreateTensorList(const aclTensor *const *value,
                                   uint64_t size);
int aclDestroyTensorList(const aclTensorList *list);
aclFloatArray *aclCreateFloatArray(const float *value, uint64_t size);
int aclDestroyFloatArray(const aclFloatArray *array);
const char *aclGetRecentErrMsg(void);
}
