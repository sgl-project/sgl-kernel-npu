"""Model-shaped chain sampling and in-place outputs through the public API.

The probability tensors at this operator boundary are always FP32.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.operators.speculative.speculative_utils import make_sparse_tail_case
from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

# Group shape ownership by model.
model_cases = {
    "glm-4-7-flash": [(batch, 4, 3, 154880) for batch in (1, 2, 4, 8, 16, 32)],
    "qwen3-5-9b": [(batch, 4, 3, 248320) for batch in (1, 2, 4, 8, 16)],
    "deepseek-v4-flash": [
        # Keep both verified candidate-width configurations under the same model.
        *[(batch, 6, 5, 129280) for batch in (1, 2, 4, 8)],
        *[(batch, 7, 6, 129280) for batch in (1, 2, 4, 6, 8, 10, 12)],
    ],
}

# One representative per vocabulary/candidate-width configuration; all other
# confirmed shapes remain available through extra_checks.
default_shapes = [
    (1, 4, 3, 154880),
    (16, 4, 3, 248320),
    (8, 6, 5, 129280),
    (12, 7, 6, 129280),
]

# Profiling selection remains independent of pytest's case selection.
perf_shape = [
    (1, 4, 3, 154880),
    (32, 4, 3, 154880),
    (1, 4, 3, 248320),
    (16, 4, 3, 248320),
    (1, 6, 5, 129280),
    (8, 6, 5, 129280),
    (1, 7, 6, 129280),
    (12, 7, 6, 129280),
    (2, 4, 3, 151552),
]


def generate_test_data(shape, acceptance, case="model"):
    """Preserve model, legacy and boundary inputs; only their test runner is shared.

    Legacy inputs: tests/python/sgl_kernel_npu/test_chain_speculative_sampling.py
    at sgl-project/sgl-kernel-npu commit 15ea25766eb0f9a30951d7d127af8600998272ea.
    """
    if case.startswith("block-verification"):
        with torch.device("cpu"):
            num_draft_tokens = 4
            large_vocab = case == "block-verification-large"
            batch_size = 2 if large_vocab else 4
            retrive_index = torch.arange(batch_size * num_draft_tokens).view(
                batch_size, num_draft_tokens
            )
            vocab_size = 151552 if large_vocab else 11
            if large_vocab:
                candidates = torch.tensor([[0, 11, 22, 33], [0, 44, 55, 66]])
                target_probs = torch.zeros(batch_size, num_draft_tokens, vocab_size)
                draft_probs = torch.zeros(batch_size, num_draft_tokens - 1, vocab_size)
                # req 0: mid-chain accept, residual mass at the last vocab entry.
                target_probs[0, 0, 11] = 0.25
                target_probs[0, 0, 0] = 0.75
                draft_probs[0, 0, 11] = 0.5
                draft_probs[0, 0, 0] = 0.5
                target_probs[0, 1, 22] = 0.05
                target_probs[0, 1, 0] = 0.05
                target_probs[0, 1, -1] = 0.9
                draft_probs[0, 1, 22] = 0.1
                draft_probs[0, 1, 0] = 0.4
                draft_probs[0, 1, -1] = 0.4
                target_probs[0, 2, 33] = 0.25
                target_probs[0, 2, 0] = 0.75
                draft_probs[0, 2, 33] = 0.5
                draft_probs[0, 2, 0] = 0.5
                # req 1: p == q on every proposal, all accepted.
                for row, token in enumerate([44, 55, 66]):
                    target_probs[1, row, token] = 0.5
                    target_probs[1, row, 0] = 0.5
                    draft_probs[1, row, token] = 0.5
                    draft_probs[1, row, 0] = 0.5
                target_probs[1, 3, 66] = 0.7
                target_probs[1, 3, 0] = 0.3
                uniforms = torch.tensor([[0.04, 0.9, 0.9, 0.0], [0.3, 0.3, 0.3, 0.0]])
                final_uniforms = torch.tensor([0.5, 0.5])
            else:
                candidates = torch.tensor(
                    [[0, 2, 3, 4], [0, 5, 6, 7], [0, 8, 9, 10], [0, 1, 2, 3]]
                )
                target_probs = torch.zeros(batch_size, num_draft_tokens, vocab_size)
                draft_probs = torch.zeros(batch_size, num_draft_tokens - 1, vocab_size)
                # req 0: mid-chain accept through the residual-mass path.
                target_probs[0, 0, 2] = 0.2
                target_probs[0, 0, 0] = 0.8
                draft_probs[0, 0, 2] = 0.4
                draft_probs[0, 0, 0] = 0.6
                target_probs[0, 1, 3] = 0.3
                target_probs[0, 1, 0] = 0.7
                draft_probs[0, 1, 3] = 0.1
                draft_probs[0, 1, 0] = 0.9
                target_probs[0, 2, 4] = 0.05
                target_probs[0, 2, 0] = 0.95
                draft_probs[0, 2, 4] = 0.1
                draft_probs[0, 2, 0] = 0.9
                # req 1: invalid q collapses the prefix from step 2 on.
                target_probs[1, 0, 5] = 0.3
                target_probs[1, 0, 0] = 0.7
                draft_probs[1, 0, 5] = 0.6
                draft_probs[1, 0, 0] = 0.4
                target_probs[1, 1, 6] = 0.5
                target_probs[1, 1, 0] = 0.5
                draft_probs[1, 1, 6] = 0.0
                draft_probs[1, 1, 0] = 1.0
                # req 2: p == q everywhere, all accepted.
                for row, token in enumerate([8, 9, 10]):
                    target_probs[2, row, token] = 0.4
                    target_probs[2, row, 0] = 0.6
                    draft_probs[2, row, token] = 0.4
                    draft_probs[2, row, 0] = 0.6
                target_probs[2, 3, 0] = 0.6
                target_probs[2, 3, 10] = 0.4
                # req 3: every step rejected.
                for row, token in enumerate([1, 2, 3]):
                    target_probs[3, row, token] = 0.1
                    target_probs[3, row, 0] = 0.9
                    draft_probs[3, row, token] = 0.2
                    draft_probs[3, row, 0] = 0.8
                uniforms = torch.tensor(
                    [
                        [0.02, 0.9, 0.9, 0.0],
                        [0.3, 0.1, 0.05, 0.0],
                        [0.2, 0.2, 0.2, 0.0],
                        [0.99, 0.99, 0.99, 0.0],
                    ]
                )
                final_uniforms = torch.tensor([0.5, 0.5, 0.4, 0.5])
            inputs = {
                "candidates": candidates,
                "retrive_index": retrive_index,
                "retrive_next_token": torch.full_like(candidates, -1),
                "retrive_next_sibling": torch.full_like(candidates, -1),
                "uniform_samples": uniforms,
                "uniform_samples_for_final_sampling": final_uniforms,
                "target_probs": target_probs,
                "draft_probs": draft_probs,
                "block_verification": True,
            }
        return {
            name: value.npu() if isinstance(value, torch.Tensor) else value
            for name, value in inputs.items()
        }

    if case.startswith("legacy"):
        large_vocab = case == "legacy-large"
        with torch.device("cpu"):
            batch_size, num_draft_tokens = 2, 4
            retrive_index = torch.arange(batch_size * num_draft_tokens).view(
                batch_size, num_draft_tokens
            )
            if large_vocab:
                vocab_size = 151552
                candidates = torch.tensor([[0, 11, 22, 33], [0, 44, 55, 66]])
                target_probs = torch.zeros(batch_size, num_draft_tokens, vocab_size)
                draft_probs = torch.zeros(batch_size, num_draft_tokens - 1, vocab_size)
                for row, token in enumerate(candidates[0, 1:]):
                    target_probs[0, row, token] = 0.8
                    target_probs[0, row, 0] = 0.2
                    draft_probs[0, row, token] = 0.5
                    draft_probs[0, row, 0] = 0.5
                target_probs[0, -1, 0] = 0.25
                target_probs[0, -1, -1] = 0.75
                target_probs[1, 0, candidates[1, 1]] = 0.1
                target_probs[1, 0, -1] = 0.9
                draft_probs[1, 0, candidates[1, 1]] = 0.9
                draft_probs[1, 0, -1] = 0.1
                for row, token in enumerate(candidates[1, 2:], start=1):
                    target_probs[1, row, token] = 1.0
                    draft_probs[1, row, token] = 1.0
                target_probs[1, -1, -1] = 1.0
                uniforms = torch.tensor([[0.1, 0.1, 0.1, 0.0], [0.9, 0.0, 0.0, 0.0]])
                final_uniforms = torch.tensor([0.5, 0.5])
            else:
                vocab_size = 11
                candidates = torch.tensor([[0, 2, 3, 4], [0, 5, 6, 7]])
                target_probs = torch.softmax(
                    torch.tensor(
                        [
                            [
                                [0.1, 0.2, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                                [0.1, 0.2, 0.1, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                                [0.1, 0.2, 0.1, 0.1, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                                [0.1, 0.2, 0.1, 0.1, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                            ],
                            [
                                [0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 2.0, 0.1, 0.1, 0.1],
                                [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 2.0, 0.2, 0.1, 0.1, 0.1],
                                [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 2.0, 0.1, 0.1, 0.1],
                                [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 2.0, 0.1, 0.1, 0.1],
                            ],
                        ],
                        dtype=torch.float32,
                    ),
                    dim=-1,
                )
                draft_probs = torch.softmax(
                    torch.tensor(
                        [
                            [
                                [0.1] * vocab_size,
                                [0.1] * vocab_size,
                                [0.1] * vocab_size,
                            ],
                            [
                                [0.1] * vocab_size,
                                [0.1] * vocab_size,
                                [0.1] * vocab_size,
                            ],
                        ],
                        dtype=torch.float32,
                    ),
                    dim=-1,
                )
                draft_probs[1, 0, 5] = 0.9
                draft_probs[1, 0] /= draft_probs[1, 0].sum()
                uniforms = torch.tensor([[0.1, 0.1, 0.1, 0.0], [0.99, 0.0, 0.0, 0.0]])
                final_uniforms = torch.tensor([0.37, 0.61])
            inputs = {
                "candidates": candidates,
                "retrive_index": retrive_index,
                "retrive_next_token": torch.full_like(candidates, -1),
                "retrive_next_sibling": torch.full_like(candidates, -1),
                "uniform_samples": uniforms,
                "uniform_samples_for_final_sampling": final_uniforms,
                "target_probs": target_probs,
                "draft_probs": draft_probs,
            }
        return {name: value.npu() for name, value in inputs.items()}

    batch, draft_tokens, draft_rows, vocab = shape
    candidates = (
        torch.arange(batch * draft_tokens, dtype=torch.int64).reshape(
            batch, draft_tokens
        )
        % vocab
    )
    retrive_index = torch.arange(batch * draft_tokens, dtype=torch.int64).reshape(
        batch, draft_tokens
    )
    target_probs = torch.full(
        (batch, draft_tokens, vocab), 1.0 / vocab, dtype=torch.float32
    )
    draft_probs = torch.full(
        (batch, draft_rows, vocab), 0.5 / vocab, dtype=torch.float32
    )
    request_indices = torch.arange(batch)
    for step in range(draft_tokens - 1):
        draft_probs[request_indices, step, candidates[:, step + 1]] += 0.5
    # Extra, unused draft rows still contain valid probability distributions.
    draft_probs[:, draft_tokens - 1 :, :] = 1.0 / vocab
    uniform_samples = torch.full(
        (batch, draft_tokens), 0.5 / vocab, dtype=torch.float32
    )
    if acceptance == "reject-first":
        uniform_samples[:, 0] = 0.5
    elif acceptance == "reject-partial":
        uniform_samples[:, 1] = 0.5
    inputs = {
        "candidates": candidates,
        "retrive_index": retrive_index,
        "retrive_next_token": torch.full_like(candidates, -1),
        "retrive_next_sibling": torch.full_like(candidates, -1),
        "uniform_samples": uniform_samples,
        "uniform_samples_for_final_sampling": torch.full(
            (batch,), 0.37, dtype=torch.float32
        ),
        "target_probs": target_probs,
        "draft_probs": draft_probs,
    }
    if case in ("block-tail", "permuted-slots"):
        inputs["uniform_samples_for_final_sampling"].fill_(0.9999)
    if case == "permuted-slots":
        inputs["retrive_index"] = (
            inputs["retrive_index"].flatten().flip(0).reshape(shape[0], shape[1])
        )
    elif case == "strict-acceptance":
        inputs["target_probs"][0, 0] = torch.tensor([0.25, 0.25, 0.25, 0.25])
        inputs["draft_probs"][0, 0] = torch.tensor([0.25, 0.5, 0.25, 0.0])
        # candidate=1, p=.25, q=.5 and u=.5: strict '<' rejects equality.
        inputs["uniform_samples"][0, 0] = 0.5
    elif case == "cdf-plateau":
        inputs["target_probs"][0, 0] = torch.tensor([0.25, 0.0, 0.75, 0.0, 0.0])
        inputs["uniform_samples_for_final_sampling"][0] = 0.25
    return inputs


@pytest.mark.parametrize(
    "shape,acceptance,case",
    [
        pytest.param(
            shape,
            acceptance,
            "model",
            id=f"{model}-{acceptance}",
            marks=() if shape in default_shapes else pytest.mark.extra_checks,
        )
        for model, shapes in model_cases.items()
        for shape in shapes
        for acceptance in ("all-accepted", "reject-first", "reject-partial")
    ]
    + [
        pytest.param(
            shape, "all-accepted", case, id=case, marks=pytest.mark.extra_checks
        )
        for shape, case in [
            ((2, 4, 3, 11), "legacy-small"),
            ((2, 4, 3, 151552), "legacy-large"),
            ((2, 4, 3, 151552), "block-verification-large"),
            ((0, 4, 3, 11), "empty-batch"),
            ((1, 1, 1, 1), "root-only-one-token-vocab"),
            ((2, 4, 4, 2049), "block-tail"),
            ((2, 4, 3, 4097), "permuted-slots"),
            ((1, 2, 1, 4), "strict-acceptance"),
            ((1, 1, 1, 5), "cdf-plateau"),
        ]
    ]
    + [
        pytest.param(
            (4, 4, 3, 11),
            "all-accepted",
            "block-verification-small",
            id="block-verification-small",
        )
    ],
)
def test_chain_speculative_sampling(shape, acceptance, case):
    from sgl_kernel_npu.operators.speculative import chain_speculative_sampling

    inputs = generate_test_data(shape, acceptance, case)
    candidates = inputs["candidates"]
    outputs = {
        "predicts": torch.full((candidates.numel(),), -1, dtype=torch.int32),
        "accept_index": torch.full_like(candidates, -1, dtype=torch.int32),
        "accept_token_num": torch.zeros(candidates.shape[0], dtype=torch.int32),
    }
    impl, impl_ref = get_test_impls()
    skip_accuracy = bool(get_skip_acc_check())
    if skip_accuracy:
        require_test_impl(chain_speculative_sampling, impl)
    else:
        require_distinct_impls(chain_speculative_sampling, impl, impl_ref)
        snapshots = {
            name: value.clone()
            for name, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        reference = {name: value.clone() for name, value in outputs.items()}
        for backend, buffers in ((impl_ref, reference), (impl, outputs)):
            result = chain_speculative_sampling(
                **buffers,
                **inputs,
                impl=backend,
            )
            assert result is None
            for name, value in snapshots.items():
                assert torch.equal(inputs[name], value), f"{backend} modified {name}"
        assert_accuracy(outputs, reference)
        del snapshots, reference

    executor = make_executor(
        chain_speculative_sampling,
        kwargs={**outputs, **inputs},
        impl=impl,
        impl_ref=impl_ref,
        accuracy_checked=not skip_accuracy,
    )
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("invalid_input", ["probability-dtype", "candidate-stride"])
def test_chain_speculative_sampling_invalid_inputs(invalid_input):
    from sgl_kernel_npu.operators.speculative import chain_speculative_sampling

    require_test_impl(chain_speculative_sampling, "triton")
    inputs = generate_test_data((1, 4, 3, 11), "all-accepted")
    if invalid_input == "probability-dtype":
        inputs["target_probs"] = inputs["target_probs"].to(torch.float16)
        error, message = TypeError, "target_probs and draft_probs must be torch.float32"
    else:
        storage = torch.zeros((1, 8), dtype=torch.int64)
        storage[:, ::2] = inputs["candidates"]
        inputs["candidates"] = storage[:, ::2]
        error, message = ValueError, "all tensors must be contiguous"
    outputs = {
        "predicts": torch.full((4,), -1, dtype=torch.int32),
        "accept_index": torch.full((1, 4), -1, dtype=torch.int32),
        "accept_token_num": torch.zeros(1, dtype=torch.int32),
    }
    with pytest.raises(error, match=message):
        chain_speculative_sampling(**outputs, **inputs, impl="triton")


@pytest.mark.extra_checks
def test_chain_speculative_sampling_block_invalid_bonus_q():
    """Non-probability bonus-row q must not inflate backward acceptance.

    The block sum, sampler and final residual treat NaN, negative and
    out-of-range draft values as zero; the backward-scan accept_prob must
    apply the same policy, or the acceptance probability and the residual
    actually sampled disagree.
    """
    from sgl_kernel_npu.operators.speculative import chain_speculative_sampling

    require_test_impl(chain_speculative_sampling, "triton")
    require_test_impl(chain_speculative_sampling, "torch_native")
    with torch.device("cpu"):
        num_draft_tokens, vocab_size = 4, 11
        candidates = torch.tensor([[0, 2, 3, 4], [0, 2, 3, 4]])
        retrive_index = torch.arange(2 * num_draft_tokens).view(2, num_draft_tokens)
        target_probs = torch.zeros(2, num_draft_tokens, vocab_size)
        draft_probs = torch.zeros(2, num_draft_tokens - 1, vocab_size)
        # Prefix acceptance products per step: [1.0, 0.5, 0.0]; the row-2
        # candidate q is NaN, so the longest prefix collapses at step 3.
        target_probs[:, 0, 2] = 0.5
        target_probs[:, 0, 0] = 0.5
        draft_probs[:, 0, 2] = 0.5
        draft_probs[:, 0, 0] = 0.5
        target_probs[:, 1, 3] = 0.4
        target_probs[:, 1, 0] = 0.6
        draft_probs[:, 1, 3] = 0.8
        draft_probs[:, 1, 0] = 0.2
        target_probs[:, 2, 4] = 0.3
        target_probs[:, 2, 0] = 0.7
        draft_probs[:, 2, 0] = 0.2
        # Bonus row 2 also carries non-probability entries (NaN, negative, > 1).
        draft_probs[:, 2, 4] = float("nan")
        draft_probs[:, 2, 7] = -0.5
        draft_probs[:, 2, 9] = 2.0
        # Cleaned residual mass for step 2 is 0.3 -> accept_prob = 0.375; an
        # uncleaned -0.5 inflates the mass to 0.8 -> accept_prob = 0.615.
        # req 0 (coin 0.45) accepts step 2 only without the policy fix, while
        # req 1 (coin 0.3) accepts step 2 either way (NaN must not poison it).
        inputs = {
            "candidates": candidates,
            "retrive_index": retrive_index,
            "retrive_next_token": torch.full_like(candidates, -1),
            "retrive_next_sibling": torch.full_like(candidates, -1),
            "uniform_samples": torch.tensor(
                [[0.9, 0.45, 0.4, 0.0], [0.9, 0.3, 0.4, 0.0]]
            ),
            "uniform_samples_for_final_sampling": torch.tensor([0.5, 0.9]),
            "target_probs": target_probs,
            "draft_probs": draft_probs,
        }
    inputs = {name: value.npu() for name, value in inputs.items()}
    inputs["block_verification"] = True

    expected_token_nums = [1, 2]
    results = {}
    for impl in ("torch_native", "triton"):
        outputs = {
            "predicts": torch.full((8,), -1, dtype=torch.int32),
            "accept_index": torch.full((2, num_draft_tokens), -1, dtype=torch.int32),
            "accept_token_num": torch.zeros(2, dtype=torch.int32),
        }
        chain_speculative_sampling(**outputs, **inputs, impl=impl)
        assert outputs["accept_token_num"].cpu().tolist() == expected_token_nums, impl
        results[impl] = {name: value.cpu() for name, value in outputs.items()}
    for name, value in results["triton"].items():
        assert value.tolist() == results["torch_native"][name].tolist(), name


@pytest.mark.extra_checks
@pytest.mark.parametrize("block_verification", [False, True])
def test_chain_sparse_tail(block_verification):
    from sgl_kernel_npu.operators.speculative import chain_speculative_sampling

    require_test_impl(chain_speculative_sampling, "triton")
    inputs, expected = make_sparse_tail_case()
    draft = torch.zeros_like(inputs["target_probs"][:, :1])
    draft[:, 0, 1] = 1.0
    chain_speculative_sampling(
        **inputs,
        draft_probs=draft,
        block_verification=block_verification,
        impl="triton",
    )
    assert inputs["accept_token_num"].cpu().eq(0).all()
    assert inputs["predicts"][::2].cpu().eq(expected).all()
