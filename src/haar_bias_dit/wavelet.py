from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _haar_kernels() -> Tensor:
    # Orthonormal 2x2 Haar basis (scale 0.5 ensures exact IDWT(DWT(x)) == x).
    ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32) * 0.5
    lh = torch.tensor([[-1.0, -1.0], [1.0, 1.0]], dtype=torch.float32) * 0.5
    hl = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]], dtype=torch.float32) * 0.5
    hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32) * 0.5
    return torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)


class HaarDWT2D(nn.Module):
    kernels: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("kernels", _haar_kernels())

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(f"HaarDWT2D requires even spatial dimensions, got ({h}, {w})")
        k = self.kernels.to(dtype=x.dtype).repeat(c, 1, 1, 1)
        out = F.conv2d(x, k, stride=2, groups=c).view(b, c, 4, h // 2, w // 2)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class HaarIDWT2D(nn.Module):
    kernels: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("kernels", _haar_kernels())

    def forward(self, ll: Tensor, lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        b, c, hs, ws = ll.shape
        stacked = torch.stack([ll, lh, hl, hh], dim=2).reshape(b, 4 * c, hs, ws)
        k = self.kernels.to(dtype=ll.dtype).repeat(c, 1, 1, 1)
        return F.conv_transpose2d(stacked, k, stride=2, groups=c)
