#pragma once
#include <acl/acl.h>

extern "C" aclError cce_launch_mhc_post(
    void *x, void *residual, void *post, void *comb, void *out,
    int tokens, int hidden, aclrtStream stream);
