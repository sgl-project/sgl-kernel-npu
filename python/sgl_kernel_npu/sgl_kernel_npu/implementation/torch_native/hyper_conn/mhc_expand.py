"""Independent eager reference for mHC stream expansion."""


def mhc_expand(x, hc_mult):
    return x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
