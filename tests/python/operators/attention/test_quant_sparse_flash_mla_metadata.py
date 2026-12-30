"""Check each plan with its paired reader, then profile only the producer."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators import attention

from tests.python.operators.attention.test_quant_sparse_flash_mla import (
    generate_data,
    perf_shape,
    shapes,
    standard,
)
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance


@pytest.mark.parametrize("shape", shapes)
def test_quant_sparse_flash_mla_metadata(shape):
    impl, impl_ref = get_test_impls()
    producer = attention.quant_sparse_flash_mla_metadata
    require_test_impl(producer, impl)
    q, metadata_kwargs, kwargs = generate_data(*shape)

    def read_plan(plan):
        # Compare attention outputs rather than SDK-dependent tiling bytes.
        if isinstance(plan, torch.Tensor):
            assert plan.dtype == torch.int32 and plan.is_contiguous()
            size = attention.get_quant_sparse_flash_mla_metadata_size(q.device)
            assert plan.shape == (size,)
            reader = impl_ref if impl == "torch_native" else impl
        else:
            reader = "torch_native"
        return attention.quant_sparse_flash_mla(
            q, metadata=plan, impl=reader, **kwargs
        )[0]

    executor = check_accuracy(
        producer, kwargs=metadata_kwargs, standard=standard, result_transform=read_plan
    )
    check_performance(executor, enable_perf=shape in perf_shape)
