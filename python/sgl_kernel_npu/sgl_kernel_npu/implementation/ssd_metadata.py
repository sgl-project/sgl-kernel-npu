"""Packed request metadata shared by the SSD scan backends."""


def packed_request_start_rows(cu_seqlens):
    """Map later nonempty request starts to their initial-state rows.

    Chunk-entry states already contain the initial state of the first
    request at token zero. Empty requests have no pseudo chunk to scan.
    """
    boundaries = cu_seqlens.tolist()
    return {
        start: row
        for row, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
        if row > 0 and start < end
    }
