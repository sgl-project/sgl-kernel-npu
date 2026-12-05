"""Torch-native reference for looplm_dual_bank_sparse_attention.

Staged delivery (plan v3.1):
- V1.3: logical -> physical index resolution over a paged KV pool (PA_BSND).
- V1.4: TND row -> request mapping b(t) from the query-length prefix sum.
- V1.5: page-count formula and 1M-scale boundary coverage.
- V2.1-V2.3: single-bank and dual-bank attention references (fp32, LSE merge).

This module is an accuracy reference, not a graph-compatible fallback.
"""

import torch


def pages_for_length(kv_len: int, page_size: int) -> int:
    """Number of block_table entries a request of ``kv_len`` tokens occupies.

    The tail page is partially filled when ``kv_len`` is not a multiple of
    ``page_size``; positions in it at or beyond ``kv_len`` are masked by
    ``resolve_paged_indices``. At the GLM-5.4 ceiling (1M tokens, Bs=128)
    this is 8192 pages, and physical row ids stay far below int32 limits.
    """
    return (kv_len + page_size - 1) // page_size


def build_q_prefix(actual_seq_qlen: torch.Tensor) -> torch.Tensor:
    """[B] per-request RAW query lengths -> [B+1] prefix sum with a zero head.

    Helper for callers that hold raw lengths. Row t belongs to request b iff
    ``q_prefix[b] <= t < q_prefix[b + 1]``.
    """
    zero = torch.zeros(1, dtype=actual_seq_qlen.dtype, device=actual_seq_qlen.device)
    return torch.cat([zero, actual_seq_qlen.long()]).cumsum(0)


def q_prefix_from_ends(actual_seq_qlen: torch.Tensor) -> torch.Tensor:
    """[B] CUMULATIVE query lengths -> [B+1] prefix sum with a zero head.

    The operator contract: ``actual_seq_qlen[b]`` is the inclusive end of
    request b's rows in the flattened TND buffer (the Ascend
    ``actual_seq_lengths_query`` convention, what SGLang's attention metadata
    already holds), so request b owns ``[ends[b - 1], ends[b])`` and rows at or
    past ``ends[B - 1]`` are padding. ``q_prefix_from_ends(ends)`` equals
    ``build_q_prefix(raw)`` whenever ``ends == cumsum(raw)``: the fused kernel
    reads the ends directly and runs no metadata op on them.
    """
    zero = torch.zeros(1, dtype=torch.int64, device=actual_seq_qlen.device)
    return torch.cat([zero, actual_seq_qlen.long()])


def request_of_row_from_prefix(
    q_prefix: torch.Tensor, total_tokens: int
) -> torch.Tensor:
    """[B+1] query prefix sum -> [T] request id per flattened TND row.

    Row t maps to the b with ``q_prefix[b] <= t < q_prefix[b + 1]``. Padding
    rows past ``q_prefix[-1]`` (DP padding) clamp to the last request; their
    outputs are discarded by the caller, so the mapping only needs to keep
    reads in range, not to be meaningful.
    """
    rows = torch.arange(total_tokens, device=q_prefix.device)
    request = torch.searchsorted(q_prefix[1:], rows, right=True)
    return request.clamp(max=q_prefix.numel() - 2)


def resolve_paged_indices(
    indices: torch.Tensor,
    block_table: torch.Tensor,
    request_of_row: torch.Tensor,
    kv_lens: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve logical token positions to physical KV-pool rows.

    Args:
        indices: [T, K] int32 logical positions inside each row's request;
            ``-1`` marks a masked candidate.
        block_table: [B, max_pages] int32 request -> physical page ids.
        request_of_row: [T] int64 b(t), the request each query row belongs to
            (from the TND query prefix sums, frozen in V1.4).
        kv_lens: [B] int64 per-request KV length; positions at or beyond it
            are out of range.
        page_size: KV page size ``Bs``.

    Returns:
        ``(rows, valid)``: ``rows`` [T, K] int64 physical pool rows
        ``block_table[b, i // Bs] * Bs + (i % Bs)`` for valid positions and 0
        (the reserved dummy slot) otherwise; ``valid`` [T, K] bool.
    """
    logical = indices.long()
    table = block_table.long()[request_of_row]  # [T, max_pages]
    page = logical.clamp(min=0).div(page_size, rounding_mode="floor")
    page = page.clamp(max=table.shape[1] - 1)
    # remainder() matches the kernel's C-style `%` for non-negative indices;
    # negative indices are masked out below, so the sign convention is moot.
    physical = table.gather(1, page) * page_size + logical.remainder(page_size)
    in_range = (logical >= 0) & (logical < kv_lens.long()[request_of_row].unsqueeze(1))
    return torch.where(in_range, physical, torch.zeros_like(physical)), in_range


def _single_bank_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    kv_flat: torch.Tensor,
    kr_flat: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    request_of_row: torch.Tensor,
    kv_lens: torch.Tensor,
    page_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One bank's partial attention in fp32: (out [T,H,D], max [T,H], sum [T,H]).

    ``kv_flat``/``kr_flat`` are the flattened physical pools [P*Bs, D/Dr].
    Fully-masked rows return out=0, max=-inf, sum=0.
    """
    rows, valid = resolve_paged_indices(
        indices, block_table, request_of_row, kv_lens, page_size
    )
    k_nope = kv_flat.float()[rows]  # [T,K,D]
    q = torch.cat([query.float(), query_rope.float()], dim=-1)  # [T,H,D+Dr]
    k = torch.cat([k_nope, kr_flat.float()[rows]], dim=-1)  # [T,K,D+Dr]
    scores = torch.einsum("thd,tkd->thk", q, k) * scale  # [T,H,K]
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    m = scores.amax(dim=-1)  # [T,H]; -inf when the row is fully masked
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    p = torch.exp(scores - m_safe.unsqueeze(-1))  # masked entries -> exp(-inf)=0
    s = p.sum(dim=-1)  # [T,H]
    pv = torch.einsum("thk,tkd->thd", p, k_nope)  # V is the latent (absorbed MLA)
    denom = torch.where(s > 0, s, torch.ones_like(s))
    return pv / denom.unsqueeze(-1), m, s


def _mask_padding_rows(
    out: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
    q_prefix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask trailing padding rows (t >= q_prefix[-1]) to the empty-row values.

    DP/graph-padded TND buffers append rows that belong to no request. They
    are computed with clamped reads (memory-safe) and masked here, matching
    the fused kernel's forced-fully-masked bias: out=0, max=-inf, sum=0.
    The mask is built on device; no host sync.
    """
    tokens = out.shape[0]
    real = torch.arange(tokens, device=out.device) < q_prefix[-1]
    out = torch.where(real.view(-1, 1, 1), out, torch.zeros_like(out))
    m = torch.where(real.view(-1, 1), m, torch.full_like(m, float("-inf")))
    s = torch.where(real.view(-1, 1), s, torch.zeros_like(s))
    return out, m, s


def looplm_single_bank_sparse_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    kv: torch.Tensor,
    kr: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    scale: float,
    return_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
    """Single-bank reference over a PA_BSND pool: (out, max, sum).

    Pools are [P, Bs, 1, D/Dr]; ``indices`` is [T, K] logical positions.
    ``actual_seq_qlen`` holds CUMULATIVE query lengths (inclusive row ends).
    Output dtype follows the query; max/sum are fp32. Trailing padding rows
    (t >= actual_seq_qlen[-1]) are masked to out=0 / max=-inf / sum=0.
    """
    q_prefix = q_prefix_from_ends(actual_seq_qlen)
    request_of_row = request_of_row_from_prefix(q_prefix, query.shape[0])
    out, m, s = _single_bank_attention(
        query,
        query_rope,
        kv.reshape(-1, kv.shape[-1]),
        kr.reshape(-1, kr.shape[-1]),
        indices.reshape(query.shape[0], indices.shape[-1]),
        block_table,
        request_of_row,
        actual_seq_lengths_kv.long(),
        kv.shape[1],
        float(scale),
    )
    if not return_stats:
        real = torch.arange(out.shape[0], device=out.device) < q_prefix[-1]
        return torch.where(real.view(-1, 1, 1), out, torch.zeros_like(out)).to(
            query.dtype
        )
    out, m, s = _mask_padding_rows(out, m, s, q_prefix)
    return out.to(query.dtype), m, s


FP8_RECORD_BYTES = 656
# E4M3FN subnormals (m = 1..7, value = m * 2**-9) as FP32 bit patterns.
_E4M3_SUBNORMAL_BITS = (
    0x00000000,
    0x3B000000,
    0x3B800000,
    0x3BC00000,
    0x3C000000,
    0x3C200000,
    0x3C400000,
    0x3C600000,
)


def _e4m3_to_float(codes: torch.Tensor) -> torch.Tensor:
    """uint8 E4M3FN codes -> fp32, exact, with integer ops only.

    Avoids a float8 -> float32 cast, which is not guaranteed on every
    backend; the decode is the same one the kernel performs.
    """
    u = codes.to(torch.int32)
    sign = (u >> 7) & 1
    exponent = (u >> 3) & 0xF
    mantissa = u & 7
    normal = ((exponent + 120) << 23) | (mantissa << 20)
    table = torch.tensor(
        _E4M3_SUBNORMAL_BITS, dtype=torch.int32, device=codes.device
    )
    subnormal = table[mantissa]
    bits = torch.where(exponent == 0, subnormal, normal)
    bits = bits | (sign << 31)
    nan = (exponent == 15) & (mantissa == 7)
    bits = torch.where(nan, 0x7FC00000 | (sign << 31), bits)
    return bits.view(torch.float32)


def _dequant_fp8_record(record: torch.Tensor):
    """Unpack the arch35 fp8 KV record into ``(latent bf16, rope bf16)``.

    One record per token: ``[latent 512B e4m3 | rope 128B bf16 | 4 x fp32
    scale]``, one scale per 128 latent elements. This is the reference
    dequantization the fused fp8 kernel reproduces in the vector pipe; it is
    fp32 here and casts once at the end.
    """
    raw = record.view(torch.uint8)
    latent = _e4m3_to_float(raw[..., :512])
    scales = raw[..., 640:656].view(torch.float32)  # [..., 4] per 128 elements
    latent = latent * scales.repeat_interleave(128, dim=-1)
    rope = raw[..., 512:640].view(torch.bfloat16)
    return latent.to(torch.bfloat16), rope


def looplm_dual_bank_sparse_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    prefix_kv: torch.Tensor,
    prefix_kr: torch.Tensor,
    current_kv: torch.Tensor,
    current_kr: torch.Tensor,
    topk_indices: torch.Tensor,
    window_indices: torch.Tensor,
    block_table: torch.Tensor,
    actual_seq_qlen: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    scale: float,
    current_block_table: torch.Tensor | None = None,
    return_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
    """Dual-bank reference: two partial attentions merged by their LSE.

    Mathematically the union softmax over both banks' selected KV. The merge
    stays in fp32 and the output is cast once, matching the fused kernel's
    single normalization. Returns (out, merged max, merged sum), or ``out``
    alone when ``return_stats`` is false (identical ``out``). ``actual_seq_qlen``
    holds CUMULATIVE query lengths (inclusive row ends); trailing padding rows
    (t >= actual_seq_qlen[-1]) are masked to out=0 / max=-inf / sum=0.

    ``current_block_table`` is the current bank's own page table (the window
    sub-pool table under hybrid SWA); it defaults to ``block_table``.
    """
    q_prefix = q_prefix_from_ends(actual_seq_qlen)
    request_of_row = request_of_row_from_prefix(q_prefix, query.shape[0])
    kv_lens = actual_seq_lengths_kv.long()
    tokens = query.shape[0]
    if current_block_table is None:
        current_block_table = block_table
    if prefix_kv.dtype in (torch.uint8, torch.float8_e4m3fn):
        prefix_kv, prefix_kr = _dequant_fp8_record(prefix_kv)
        current_kv, current_kr = _dequant_fp8_record(current_kv)
    o1, m1, s1 = _single_bank_attention(
        query,
        query_rope,
        prefix_kv.reshape(-1, prefix_kv.shape[-1]),
        prefix_kr.reshape(-1, prefix_kr.shape[-1]),
        topk_indices.reshape(tokens, topk_indices.shape[-1]),
        block_table,
        request_of_row,
        kv_lens,
        prefix_kv.shape[1],
        float(scale),
    )
    o2, m2, s2 = _single_bank_attention(
        query,
        query_rope,
        current_kv.reshape(-1, current_kv.shape[-1]),
        current_kr.reshape(-1, current_kr.shape[-1]),
        window_indices.reshape(tokens, window_indices.shape[-1]),
        current_block_table,
        request_of_row,
        kv_lens,
        current_kv.shape[1],
        float(scale),
    )
    m = torch.maximum(m1, m2)  # union max; -inf only when both banks are empty
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    a1 = s1 * torch.exp(m1 - m_safe)  # empty bank -> weight 0
    a2 = s2 * torch.exp(m2 - m_safe)
    s = a1 + a2
    denom = torch.where(s > 0, s, torch.ones_like(s))
    out = (a1.unsqueeze(-1) * o1 + a2.unsqueeze(-1) * o2) / denom.unsqueeze(-1)
    if not return_stats:
        real = torch.arange(tokens, device=out.device) < q_prefix[-1]
        return torch.where(real.view(-1, 1, 1), out, torch.zeros_like(out)).to(
            query.dtype
        )
    out, m, s = _mask_padding_rows(out, m, s, q_prefix)
    return out.to(query.dtype), m, s
