"""Low-latency MegaMoE for DeepGEMM's symmetric buffer ABI."""

from functools import lru_cache

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = frozenset({Generation.ARCH35})


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from deep_gemm import fp8_fp4_mega_moe
    except ModuleNotFoundError as exc:
        if exc.name != "deep_gemm":
            raise
        raise ImportError(
            "Install DeepGEMM-Ascend or build the EP8 provider with bash build.sh -a deepgemm"
        ) from exc
    return fp8_fp4_mega_moe


@register_impl("moe.fp8_fp4_mega_moe", "auto", supported_generations=_ARCH35)
@register_impl("moe.fp8_fp4_mega_moe", "deep_gemm", supported_generations=_ARCH35)
def _deep_gemm_impl(*args, **kwargs):
    return _load_kernel()(*args, low_latency=True, **kwargs)


@register_operator("moe.fp8_fp4_mega_moe")
def fp8_fp4_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights,
    shared_l2_weights,
    activation_clamp=None,
    shared_routed_post_scale=None,
    num_ai_cores=None,
    impl="auto",
):
    """Run low-latency EP8 MegaMoE and write the result into y. Returns None.

    y is a contiguous BF16 or FP32 NPU tensor [T, H]. sym_buffer is a live
    deep_gemm.SymmBuffer with FP8 inputs, scales and top-k routes for T rows.
    Pass transformed (weight, int16 scale) tensor pairs. Logical weight shapes
    for l1_weights and l2_weights are [E, 2I, H] and [E, H, I] for E local
    FP4 experts packed in int8. shared_l1_weights and shared_l2_weights use
    FP8 E4M3 with shapes [2I, H] and [H, I]. I is the intermediate size.

    activation_clamp is an optional nonnegative float limiting SwiGLU.
    The next two options require an extended DeepGEMM backend.
    shared_routed_post_scale is an optional float applied after BF16 rounding
    of the routed sum. num_ai_cores optionally sets an even integer launch
    size. All ranks must agree on scale and core count. impl is a string,
    either "auto" (selects "deep_gemm" on arch35) or "deep_gemm".
    """
    # Upstream has neither keyword. A scale of 1.0 still changes rounding.
    options = {}
    if shared_routed_post_scale is not None:
        options["shared_routed_post_scale"] = shared_routed_post_scale
    if num_ai_cores is not None:
        options["num_ai_cores"] = num_ai_cores
    return get_impl_by_name("moe.fp8_fp4_mega_moe", impl)(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        activation_clamp=activation_clamp,
        **options,
    )
