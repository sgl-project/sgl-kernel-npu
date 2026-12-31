# SPDX-License-Identifier: Apache-2.0

import torch


def resample_rows_u8(x, indices, weights, *, precision_bits):
    acc = x.new_full(
        (indices.shape[1], x.shape[1]), 1 << (precision_bits - 1), dtype=torch.int32
    )
    for index, weight in zip(indices.clamp(0, x.shape[0] - 1), weights):
        acc.addcmul_(x.index_select(0, index), weight[:, None])
    return (acc >> precision_bits).clamp_(0, 255).to(torch.uint8)
