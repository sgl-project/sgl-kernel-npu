"""Autograd-metadata handling for inference-only operators."""


def detach_inference_inputs(*tensors):
    """Strip autograd tracking from operator inputs, preserving ``None`` slots.

    Vendored CANN wrappers select their training path from ``.requires_grad``
    alone, so ``nn.Parameter`` weights would trigger backward-saving outputs
    even under ``torch.inference_mode()``. These operators are inference only;
    tensors without grad pass through unchanged.
    """
    return tuple(
        t.detach() if t is not None and t.requires_grad else t for t in tensors
    )
