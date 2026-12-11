import functools
import inspect
import logging
import os
from typing import Optional, Tuple

import torch
import torch_npu
from deep_ep_cpp import Config, EventHandle

from .device_info import DEVICE_VERSION_TABLE, QUANT_MODE_TABLE, get_device_version


class EventOverlap:

    def __init__(
        self,
        event: Optional[EventHandle] = None,
        extra_tensors: Optional[Tuple[torch.Tensor]] = None,
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the CUDA event captured.
            extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
        """
        self.event = event

        # NOTES: we use extra tensors to achieve stream recording, otherwise,
        # stream recording will be incompatible with CUDA graph.
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        pass


logger = logging.getLogger()


def _resolve_quant_mode(
    use_fp8: bool,
    use_mxfp4: bool,
    use_mxfp8: bool,
) -> Optional[str]:
    """Resolve the effective ``quant_mode`` from bool flags and device architecture.

    Looks up ``QUANT_MODE_TABLE[(param_type, version_code)]`` for the first
    active bool flag.  ``None`` in the table means the combination is not
    supported on that hardware.

    Priority:
    1. ``use_mxfp4`` / ``use_mxfp8`` / ``use_fp8`` bool flags (table lookup).
    2. ``None`` (BF16, no quantization).
    """
    if sum([use_fp8, use_mxfp8, use_mxfp4]) > 1:
        raise ValueError("at most one of use_mxfp8, use_mxfp4, use_fp8 can be True")

    try:
        version_code = get_device_version()
    except Exception:
        version_code = None

    for param_type, flag in (
        ("use_mxfp4", use_mxfp4),
        ("use_mxfp8", use_mxfp8),
        ("use_fp8", use_fp8),
    ):
        if not flag:
            continue
        quant_mode = QUANT_MODE_TABLE.get((param_type, version_code))
        if quant_mode is not None:
            return quant_mode
        raise NotImplementedError(
            f"{param_type} is not supported on device version {version_code} "
            f"({DEVICE_VERSION_TABLE.get(version_code, 'unknown')})."
        )

    return None


def get_simplify_tensor(arg):
    if type(arg) in (tuple, list):
        return ", ".join([get_simplify_tensor(a) for a in arg])
    elif isinstance(arg, torch.Tensor):
        return str((arg.dtype, arg.shape))
    return str(arg)


def get_limited_tensor(arg, max_elements=32):
    if type(arg) in (tuple, list):
        return ", ".join([get_limited_tensor(a, max_elements) for a in arg])
    elif isinstance(arg, torch.Tensor):
        flat = arg.flatten()
        if flat.numel() > max_elements:
            return (
                f"{str(flat[:max_elements])[:-1]} ...] (total {flat.numel()} elements)"
            )
        return str(arg)
    return str(arg)


def log_parameters(input_name_full_tensor=None, output_idx_full_tensor=None):
    """
    A decorator for printing the input and output of functions.
    By default, tensors print dtype and shape.

    Arguments:
        input_name_full_tensor: input names of tensors that need to be fully printed.
        output_idx_full_tensor: output indexes of the tensor that needs to be fully printed.
    """
    if input_name_full_tensor is None:
        input_name_full_tensor = []
    if output_idx_full_tensor is None:
        output_idx_full_tensor = []

    def log_parameters_decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            rank_info = "unknown"
            if logger.isEnabledFor(logging.DEBUG):
                sig = inspect.signature(func)
                bound_args = sig.bind(*args, **kwargs)
                bound_args.apply_defaults()

                self_instance = bound_args.arguments.get("self")
                if self_instance is not None and hasattr(self_instance, "rank"):
                    rank_info = str(self_instance.rank)

                param_str = "\n".join(
                    [
                        f"{k}: {get_limited_tensor(v) if k in input_name_full_tensor else get_simplify_tensor(v)}"
                        for k, v in bound_args.arguments.items()
                        if k not in ("self", "cls")
                    ]
                )
                logger.debug(
                    "[rank %s]" % rank_info
                    + f"Calling {func.__name__} with parameters:\n{param_str}"
                )

            result = func(*args, **kwargs)

            if logger.isEnabledFor(logging.DEBUG):
                if isinstance(result, tuple):
                    result_str_list = []
                    for idx, v in enumerate(result):
                        if idx in output_idx_full_tensor:
                            result_str_list.append(str(v))
                        else:
                            result_str_list.append(get_simplify_tensor(v))
                    result_str = "\n".join(result_str_list)
                else:
                    if 0 in output_idx_full_tensor:
                        result_str = str(result)
                    else:
                        result_str = get_simplify_tensor(result)

                logger.debug(
                    "[rank %s]" % rank_info
                    + f"Function {func.__name__} returned:\n{result_str}\n{func.__name__} returned value finish."
                )

            return result

        return wrapper

    return log_parameters_decorator
