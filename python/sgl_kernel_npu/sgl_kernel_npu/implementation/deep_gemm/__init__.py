"""Lazy access to the bundled arch35 DeepGEMM kernels."""

from functools import lru_cache


@lru_cache(maxsize=None)
def kernel(name):
    try:
        import deep_gemm
    except ModuleNotFoundError as exc:
        if exc.name != "deep_gemm":
            raise
        raise ImportError(
            "Install the wheel built by bash build.sh -a deepgemm"
        ) from exc
    ops = getattr(deep_gemm._C, "ops", None)
    if ops is None:
        raise ImportError(
            "This deep_gemm build lacks the operator bindings. "
            "Rebuild from the same checkout with bash build.sh -a deepgemm"
        )
    return getattr(ops, name)
