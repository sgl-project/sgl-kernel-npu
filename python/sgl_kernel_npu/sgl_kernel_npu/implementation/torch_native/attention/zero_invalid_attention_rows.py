"""Torch reference for in-place invalid row clearing."""


def zero_invalid_attention_rows_(output, row_status, min_valid_slot):
    if output.numel():
        live = row_status if min_valid_slot is None else row_status >= min_valid_slot
        output.masked_fill_(~live[:, None, None], 0)
