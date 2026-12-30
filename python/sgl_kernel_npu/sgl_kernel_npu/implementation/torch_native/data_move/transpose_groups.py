# SPDX-License-Identifier: Apache-2.0


def transpose_groups(x, *, out):
    return out.copy_(x.transpose(0, 1))
