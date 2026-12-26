import torch

from ..mx import unpack_mx


def _output(result, a):
    data = a if isinstance(a, torch.Tensor) else a[0]
    return result.to(device=data.device, dtype=torch.bfloat16)


def gemm_nt(a, b, group_ends):
    x, weight = unpack_mx(a), unpack_mx(b)
    if group_ends is None:
        result = x @ weight.T
    else:
        result = x.new_empty((x.size(0), weight.size(1)))
        start = 0
        for end, w in zip(group_ends.tolist(), weight):
            result[start:end] = x[start:end] @ w.T
            start = end
    return _output(result, a)


def einsum_bhr_hdr(a, b):
    result = torch.einsum("bhr,hdr->bhd", unpack_mx(a), unpack_mx(b))
    return _output(result, a)
