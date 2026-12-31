"""Independent eager reference for mHC pre-mix stream collapse."""


def mhc_pre_apply_mix(streams, mix):
    return (streams.float() * mix.float().unsqueeze(-1)).sum(dim=1).to(streams.dtype)
