from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VALID_BIAS_MODES = {"contrast", "barrier"}
VALID_POOL_MODES = {"avg", "max"}


class EdgeBiasBuilder(nn.Module):
    """Builds a broadcastable (B, 1, N, N) attention bias from Haar detail bands."""

    def __init__(
        self,
        mode: str = "contrast",
        pool: str = "avg",
        gamma: float = 1.0,
        clamp_min: float = -5.0,
        clamp_max: float = 0.0,
        normalize: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in VALID_BIAS_MODES:
            raise ValueError(f"Unsupported bias mode '{mode}', expected one of {VALID_BIAS_MODES}")
        if pool not in VALID_POOL_MODES:
            raise ValueError(f"Unsupported pool mode '{pool}', expected one of {VALID_POOL_MODES}")
        self.mode = mode
        self.pool = pool
        self.gamma = gamma
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.normalize = normalize
        self.eps = eps

    def compute_edge_map(self, lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        return torch.sqrt(lh.square() + hl.square() + hh.square() + self.eps).mean(
            dim=1, keepdim=True
        )

    def _downsample(self, edge_map: Tensor, grid_h: int, grid_w: int) -> Tensor:
        if self.pool == "avg":
            pooled = F.adaptive_avg_pool2d(edge_map, (grid_h, grid_w))
        else:
            pooled = F.adaptive_max_pool2d(edge_map, (grid_h, grid_w))
        return pooled.flatten(1)

    def _pairwise_distances(
        self, grid_h: int, grid_w: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        ys = torch.linspace(0.0, 1.0, grid_h, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, grid_w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy, xx], dim=-1).reshape(-1, 2)
        # Avoid matmul-based Euclidean norm cancellation error on the diagonal in fp32.
        return torch.cdist(coords, coords, p=2, compute_mode="donot_use_mm_for_euclid_dist").unsqueeze(0)

    def forward(
        self, lh: Tensor, hl: Tensor, hh: Tensor, grid_h: int, grid_w: int
    ) -> tuple[Tensor, Tensor]:
        edge_map = self.compute_edge_map(lh, hl, hh)
        e_tok = self._downsample(edge_map, grid_h, grid_w)
        if self.mode == "contrast":
            bias = -(e_tok.unsqueeze(2) - e_tok.unsqueeze(1)).abs()
        else:
            e_avg = 0.5 * (e_tok.unsqueeze(2) + e_tok.unsqueeze(1))
            dist = self._pairwise_distances(grid_h, grid_w, e_tok.device, e_tok.dtype)
            bias = -self.gamma * e_avg * dist
        if self.normalize:
            scale = bias.abs().amax(dim=(1, 2), keepdim=True).clamp(min=self.eps)
            bias = bias / scale * abs(self.clamp_min)
        bias = bias.clamp(min=self.clamp_min, max=self.clamp_max).unsqueeze(1)
        return edge_map, bias
