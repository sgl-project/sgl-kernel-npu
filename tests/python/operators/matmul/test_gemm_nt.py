import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.deep_gemm import operand, require_arch35, require_deep_gemm
from tests.python.utils.performance import check_performance

# Dense projection and two expert groups after token dispatch.
perf_shape = [(256, 1024, 512, 0), (512, 1024, 512, 2)]
einsum_perf_shape = [(32, 128, 512, 128)]


def generate_gemm_data(shape, kind_a, kind_b):
    m, n, k, groups = shape
    torch.manual_seed(42)
    a = operand((m, k), kind_a)
    b = operand((groups, n, k) if groups else (n, k), kind_b)
    ends = (
        torch.arange(1, groups + 1, dtype=torch.int32) * (m // groups)
        if groups
        else None
    )
    return a, b, ends


@pytest.mark.parametrize(
    "kind_a,kind_b", [("bf16", "bf16"), ("fp8", "fp8"), ("fp8", "fp4"), ("fp4", "fp4")]
)
@pytest.mark.parametrize("shape", [(1, 128, 256, 0), *perf_shape])
def test_gemm_nt(require_deep_gemm, shape, kind_a, kind_b):
    from sgl_kernel_npu.operators.matmul import gemm_nt

    executor = check_accuracy(gemm_nt, args=generate_gemm_data(shape, kind_a, kind_b))
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("shape", [(1, 8, 512, 128), *einsum_perf_shape])
@pytest.mark.parametrize("kind", ["bf16", "fp8"])
def test_einsum_bhr_hdr(require_deep_gemm, shape, kind):
    from sgl_kernel_npu.operators.matmul import einsum_bhr_hdr

    torch.manual_seed(27)
    batch, heads, rank, dim = shape
    a = operand((batch, heads, rank), kind)
    b = operand((heads, dim, rank), kind)
    executor = check_accuracy(einsum_bhr_hdr, args=(a, b))
    check_performance(executor, enable_perf=shape in einsum_perf_shape)


def test_gemm_invalid_group_layout(require_arch35):
    from sgl_kernel_npu.operators.matmul import gemm_nt

    a, b, ends = generate_gemm_data((512, 128, 256, 2), "bf16", "bf16")
    with pytest.raises(ValueError, match="multiple of 256"):
        gemm_nt(a[:-1], b, ends)
    with pytest.raises(ValueError, match="int32 group_ends"):
        gemm_nt(a, b, ends.long())


def test_gemm_invalid_scales(require_arch35):
    from sgl_kernel_npu.operators.matmul import gemm_nt

    a = operand((1, 256), "fp8")
    b, scales = operand((128, 256), "fp4")
    with pytest.raises(ValueError, match="one FP32 scale"):
        gemm_nt(a, (b, scales[:, :4]))


def test_fp4_reference(require_arch35):
    from sgl_kernel_npu.operators.matmul import gemm_nt

    # 0xA1 encodes (+0.5, -1). Select each nibble with a separate FP8 row.
    rows = torch.eye(2, device="cpu").repeat(1, 32).to(torch.float8_e4m3fn).npu()
    a = (rows, torch.tensor([[1.0, 2.0], [1.0, 2.0]]))
    b = (torch.full((1, 32), -95, dtype=torch.int8), torch.tensor([[2.0, 1.0]]))
    assert gemm_nt(a, b, impl="torch_native").tolist() == [[32.0], [-64.0]]
