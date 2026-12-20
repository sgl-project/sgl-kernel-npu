from . import kernel


def bf16_mega_gate(x, weight, topk, bias, routed_scaling_factor):
    # Return logical expert IDs. Shared experts run outside the router.
    return kernel("bf16_mega_gate")(
        x,
        weight,
        topk,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=routed_scaling_factor,
        ep_rank=0,
        bias=bias,
    )
