# SPDX-License-Identifier: Apache-2.0
"""Compare opaque MQA schedules through the scores they produce."""

import torch

from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance


def check_scheduled_logits(operator, inputs, metadata, meta_args, visible, enable_perf):
    impl, ref = get_test_impls()
    checked = not get_skip_acc_check()
    for op in (metadata, operator):
        if checked:
            require_distinct_impls(op, impl, ref)
        else:
            require_test_impl(op, impl)

    # Each backend must consume its own metadata. Only the valid prefix
    # has defined scores, including when the last selected block is partial.
    args = (*inputs, metadata(*meta_args, impl=impl))
    if checked:
        expected = operator(*inputs, metadata(*meta_args, impl=ref), impl=ref)
        actual = operator(*args, impl=impl)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        mask = torch.arange(actual.size(1), device="cpu") < visible.cpu().reshape(-1, 1)
        torch.testing.assert_close(
            actual.cpu()[mask], expected.cpu()[mask], rtol=0, atol=0
        )

    for op, op_args in ((metadata, meta_args), (operator, args)):
        executor = make_executor(
            op, op_args, impl=impl, impl_ref=ref, accuracy_checked=checked
        )
        check_performance(executor, enable_perf=enable_perf)
