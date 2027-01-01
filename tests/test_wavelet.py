from __future__ import annotations

import pytest
import torch

from haar_bias_dit.wavelet import HaarDWT2D, HaarIDWT2D


@pytest.mark.parametrize("shape", [(2, 1, 28, 28), (2, 3, 32, 32)])
def test_haar_dwt_idwt_invertible(shape: tuple[int, int, int, int]) -> None:
    torch.manual_seed(0)
    x = torch.randn(*shape)
    dwt = HaarDWT2D()
    idwt = HaarIDWT2D()

    ll, lh, hl, hh = dwt(x)
    b, c, h, w = shape
    for band in (ll, lh, hl, hh):
        assert band.shape == (b, c, h // 2, w // 2)

    recon = idwt(ll, lh, hl, hh)
    assert recon.shape == shape
    assert (recon - x).abs().max().item() < 1e-6


def test_haar_dwt_rejects_odd_spatial_dims() -> None:
    dwt = HaarDWT2D()
    with pytest.raises(ValueError, match="even spatial dimensions"):
        dwt(torch.randn(1, 1, 27, 28))
