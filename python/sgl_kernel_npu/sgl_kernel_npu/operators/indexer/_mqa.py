# SPDX-License-Identifier: Apache-2.0

import torch


def check_packed_query(q, scales):
    if (
        q.ndim != 3
        or q.size(2) != 64
        or q.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or scales.shape != (*q.shape[:2], 2, 2)
    ):
        raise ValueError("expected packed uint8 q[R,H,64] and scales[R,H,2,2]")
