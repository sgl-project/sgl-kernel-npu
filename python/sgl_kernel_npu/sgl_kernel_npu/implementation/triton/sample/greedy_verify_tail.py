"""Resolve the first mismatch and all greedy block outputs in one launch."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["batch"])
def _greedy_verify_tail_kernel(
    candidates,
    target,
    drafts,
    prefixes,
    correct_out,
    bonus_out,
    trim_out,
    accepted_out,
    updated_out,
    tokens_out,
    batch,
    candidate_stride,
    target_stride,
    draft_stride,
    prefix_stride,
    WIDTH: tl.constexpr,
):
    columns = tl.arange(0, 16)
    draft_mask = columns < WIDTH - 1
    for request in range(tl.program_id(0), batch, tl.num_programs(0)):
        row = request.to(tl.int64)
        predictions = target + row * target_stride
        proposed = tl.load(
            candidates + row * candidate_stride + 1 + columns, draft_mask, other=0
        )
        predicted = tl.load(predictions + columns, draft_mask, other=0)
        matches = draft_mask & (proposed == predicted)
        correct = tl.min(tl.where(matches, 16, columns), axis=0)
        bonus = tl.load(predictions + correct)
        accepted = correct + 1
        prefix = tl.load(prefixes + row * prefix_stride)
        tl.store(correct_out + row, correct)
        tl.store(bonus_out + row, bonus)
        tl.store(trim_out + row, 0)
        tl.store(accepted_out + row, accepted)
        tl.store(updated_out + row, prefix + accepted)
        kept = tl.load(
            drafts + row * draft_stride + columns, columns < correct, other=0
        )
        bonus_mask = -(columns == correct).to(tl.int64)
        tokens = kept | (bonus_mask & bonus)
        tl.store(tokens_out + row * WIDTH + columns, tokens, columns < WIDTH)


def greedy_verify_tail(candidates, target_predict, draft_tokens, prefix_lens):
    if candidates.device.type != "npu":
        raise ValueError("Triton greedy verification requires an NPU")
    batch, width = candidates.shape
    outputs = (
        prefix_lens.new_empty(batch, dtype=torch.int32),
        candidates.new_empty(batch),
        prefix_lens.new_empty(batch, dtype=torch.int32),
        prefix_lens.new_empty(batch, dtype=torch.int32),
        prefix_lens.new_empty(batch),
        candidates.new_empty((batch, width)),
    )
    if batch:
        with torch.npu.device(candidates.device):
            _, cores = get_device_properties()
            _greedy_verify_tail_kernel[(min(batch, cores),)](
                candidates,
                target_predict,
                draft_tokens,
                prefix_lens,
                *outputs,
                batch,
                candidates.stride(0),
                target_predict.stride(0),
                draft_tokens.stride(0),
                prefix_lens.stride(0),
                WIDTH=width,
            )
    return outputs
