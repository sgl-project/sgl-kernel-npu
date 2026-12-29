import pytest
import torch

from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.cce, "mhc_post"), reason="requires cce_mhc_post"
)


@pytest.mark.parametrize(
    "tokens,hidden", [(0, 128), (1, 4096), (3, 320), (16, 4096), (65, 7168), (2, 16384)]
)
def test_mhc_post_cce(tokens, hidden):
    torch.manual_seed(21)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16)
    post = 2 * torch.randn(tokens, 4).sigmoid()
    comb = torch.randn(tokens, 4, 4).softmax(-1)
    ref = mhc_post_dpskv4(x, residual, post, comb, impl="torch_native")
    result = mhc_post_dpskv4(x.npu(), residual.npu(), post.npu(), comb.npu(), impl="cce")
    torch.testing.assert_close(result.cpu(), ref, atol=1e-3, rtol=8e-3)


def test_mhc_post_cce_rejects_invalid_shape():
    x = torch.zeros(1, 128, dtype=torch.bfloat16, device="npu")
    with pytest.raises(RuntimeError, match="four streams"):
        mhc_post_dpskv4(x, x[:, None], x, x, impl="cce")
