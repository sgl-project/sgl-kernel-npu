#pragma once
#include <acl/acl.h>

extern "C" aclError cce_launch_dsk_compressor(
    void *rows, void *cache, void *blocks, void *starts, void *gamma, void *out,
    int batch, int length, int capacity, int ratio, float eps, aclrtStream stream);
