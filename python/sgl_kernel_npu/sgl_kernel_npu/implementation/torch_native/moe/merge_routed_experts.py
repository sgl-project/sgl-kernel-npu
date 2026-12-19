"""BF16 reference with separate scalar, multiply and add rounding."""


def merge_routed_experts_(shared, routed, scale):
    if shared.numel():
        shared.add_(routed * scale)
