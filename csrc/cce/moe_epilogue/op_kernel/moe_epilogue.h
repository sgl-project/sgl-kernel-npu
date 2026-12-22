#pragma once
#include <acl/acl.h>
#include <stdint.h>

extern "C" aclError cce_launch_swiglu_bf16(
    const void *input,
    void *output,
    int64_t rows,
    int half_dim,
    aclrtStream stream);

extern "C" aclError cce_launch_fused_gate_sigmoid_mul_add_bf16(
    const void *hidden_states,
    const void *gate_weight,
    const void *shared_output,
    void *final_hidden_states,
    int64_t rows,
    int hidden_dim,
    aclrtStream stream);
