"""Direct-launch CCE operators for DFlash2 speculative decoding on Ascend NPU.

Provides:
  - ``vocab_topk``: Single-pass HBM-saturated Top-K along the last dimension
    for large vocabularies (e.g. 248K vocab, K=16) on Ascend 950 (arch 3510)
    and Ascend 910C/910B (arch 2201).
  - ``dflash_selector_walk``: Fused single-kernel lattice walk for
    ``DFlash2DraftModel.candidate_selector.sample_path`` (greedy & sampling).
  - ``install_sglang_dflash_cce_hooks``: Optional runtime hook wiring
    SGLang's ``radix_topk`` and ``CandidateSelector.sample_path`` to CCE.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl("speculative.vocab_topk", "cce")
def _cce_vocab_topk(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.cce.vocab_topk(scores, int(k))


@register_impl("speculative.vocab_topk", "torch_native")
def _torch_vocab_topk(
    scores: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.topk(scores, int(k), dim=-1)


@register_impl("speculative.vocab_topk", "auto")
def _auto_vocab_topk(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    k_int = int(k)
    if (
        hasattr(torch.ops.cce, "vocab_topk")
        and scores.device.type == "npu"
        and scores.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= k_int <= 64
        and scores.size(-1) >= k_int
    ):
        return torch.ops.cce.vocab_topk(scores, k_int)
    return torch.topk(scores, k_int, dim=-1)


@register_operator("speculative.vocab_topk")
def vocab_topk(
    scores: torch.Tensor,
    k: int,
    *,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-wise exact top-k values and int64 indices, sorted descending."""
    return get_impl_by_name("speculative.vocab_topk", impl)(scores, k)


@register_impl("speculative.dflash_selector_walk", "cce")
def _cce_dflash_selector_walk(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.cce.dflash_selector_walk(
        scores, candidate_ids, uniforms, temperatures, greedy_mask
    )


@register_impl("speculative.dflash_selector_walk", "auto")
def _auto_dflash_selector_walk(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if (
        hasattr(torch.ops.cce, "dflash_selector_walk")
        and scores.device.type == "npu"
        and scores.dim() == 4
        and 1 <= scores.size(1) <= 32
        and 1 <= scores.size(2) <= 64
        and scores.size(2) == scores.size(3)
    ):
        return torch.ops.cce.dflash_selector_walk(
            scores, candidate_ids, uniforms, temperatures, greedy_mask
        )
    # PyTorch reference fallback
    top_k = int(scores.size(-1))
    temps = temperatures.view(-1, 1)
    initial_probs = torch.softmax(scores[:, 0, 0].float() / temps, dim=-1)
    initial_indices = (
        uniforms[:, :1]
        .ge(initial_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    transition_probs = torch.softmax(
        scores[:, 1:].float() / temps[:, :, None, None], dim=-1
    )
    local_maps = (
        uniforms[:, 1:, None, None]
        .ge(transition_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    initial_indices = torch.where(
        greedy_mask, scores[:, 0, 0].argmax(dim=-1), initial_indices
    )
    local_maps = torch.where(
        greedy_mask[:, None, None], scores[:, 1:].argmax(dim=-1), local_maps
    )
    idx = initial_indices
    path = [idx]
    for edge in range(int(scores.shape[1]) - 1):
        idx = local_maps[:, edge].gather(-1, idx[:, None])[:, 0]
        path.append(idx)
    path_indices = torch.stack(path, dim=1)
    tokens = candidate_ids.gather(-1, path_indices.unsqueeze(-1))[:, :, 0]
    realized_rows = transition_probs.gather(
        2, path_indices[:, :-1, None, None].expand(-1, -1, 1, top_k)
    )[:, :, 0]
    q_rows = torch.cat((initial_probs.unsqueeze(1), realized_rows), dim=1)
    q_rows = torch.where(
        greedy_mask[:, None, None],
        torch.nn.functional.one_hot(path_indices, top_k).float(),
        q_rows,
    )
    return tokens, q_rows


@register_operator("speculative.dflash_selector_walk")
def dflash_selector_walk(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    *,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused DFlash2 CandidateSelector.sample_path lattice walk."""
    return get_impl_by_name("speculative.dflash_selector_walk", impl)(
        scores, candidate_ids, uniforms, temperatures, greedy_mask
    )


def install_sglang_dflash_cce_hooks() -> bool:
    """Wire SGLang's DFlash2 radix_topk and CandidateSelector.sample_path to CCE."""
    if os.environ.get("SGL_DISABLE_CCE_DFLASH", "0") == "1":
        return False
    if not (
        hasattr(torch.ops.cce, "vocab_topk")
        and hasattr(torch.ops.cce, "dflash_selector_walk")
    ):
        return False
    try:
        import sglang.kernels.ops.sampling.topk as topk_mod
        import sglang.srt.models.dflash as dflash_mod
    except Exception:
        return False

    def _cce_radix_topk(scores: torch.Tensor, k: int):
        return vocab_topk(scores, k)

    topk_mod.radix_topk = _cce_radix_topk
    dflash_mod.radix_topk = _cce_radix_topk

    orig_sample_path = dflash_mod.CandidateSelector.sample_path

    def _cce_sample_path(
        self,
        *,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        uniforms: torch.Tensor,
        temperatures: torch.Tensor,
        greedy_mask: torch.Tensor,
    ):
        if (
            scores.device.type == "npu"
            and scores.dim() == 4
            and 1 <= scores.size(1) <= 32
            and 1 <= scores.size(2) <= 64
        ):
            return dflash_selector_walk(
                scores, candidate_ids, uniforms, temperatures, greedy_mask
            )
        return orig_sample_path(
            self,
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=uniforms,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
        )

    dflash_mod.CandidateSelector.sample_path = _cce_sample_path
    return True


__all__ = [
    "vocab_topk",
    "dflash_selector_walk",
    "install_sglang_dflash_cce_hooks",
]
