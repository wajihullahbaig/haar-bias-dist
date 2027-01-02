from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from haar_bias_dit.blocks import (
    HighFreqBranch,
    LoopedTransformerCore,
    PatchEmbed,
    TransformerBlock,
)
from haar_bias_dit.config import DataConfig, ModelConfig
from haar_bias_dit.edge_bias import EdgeBiasBuilder
from haar_bias_dit.wavelet import HaarDWT2D


class BaselineViT(nn.Module):
    """Variant A: standard ViT with unique transformer blocks on raw patches."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int,
        grid_h: int,
        grid_w: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size, grid_h, grid_w)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        z = self.patch_embed(x)
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z).mean(dim=1))

    def alpha_matrix(self) -> list[list[float]] | None:
        return None


class HaarLoopedViT(nn.Module):
    """Variants B & C: Haar DWT split with looped transformer core and optional edge bias."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int,
        grid_h: int,
        grid_w: int,
        embed_dim: int,
        num_heads: int,
        num_loops: int,
        mlp_ratio: float,
        dropout: float,
        high_freq_dim: int,
        input_injection_beta: float,
        edge_bias: EdgeBiasBuilder | None,
        alpha_init: str,
        alpha_start: float,
        alpha_end: float,
        alpha_const: float,
        dwt_levels: int = 1,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.dwt_levels = dwt_levels
        self.dwt = HaarDWT2D()
        self.edge_bias = edge_bias
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size, grid_h, grid_w)
        shared_block = TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
        self.core = LoopedTransformerCore(
            block=shared_block,
            num_loops=num_loops,
            num_heads=num_heads,
            use_bias=edge_bias is not None,
            alpha_init=alpha_init,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            alpha_const=alpha_const,
            input_injection_beta=input_injection_beta,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.high_freq = HighFreqBranch(3 * in_channels, high_freq_dim)
        self.head = nn.Linear(embed_dim + high_freq_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        ll, lh, hl, hh = self.dwt(x)
        for _ in range(self.dwt_levels - 1):
            ll, lh, hl, hh = self.dwt(ll)
        static_bias = None
        if self.edge_bias is not None:
            _, static_bias = self.edge_bias(lh, hl, hh, self.grid_h, self.grid_w)
        z = self.core(self.patch_embed(ll), static_bias=static_bias)
        z_pool = self.norm(z).mean(dim=1)
        h_band = torch.cat([lh, hl, hh], dim=1)
        h_pool = self.high_freq(h_band).mean(dim=(2, 3))
        return self.head(torch.cat([z_pool, h_pool], dim=1))

    def alpha_matrix(self) -> list[list[float]] | None:
        return self.core.alpha_matrix()


def _check_divisible(size: int, divisor: int, label: str) -> int:
    if size % divisor != 0:
        raise ValueError(f"{label} ({size}) must be divisible by {divisor}")
    return size // divisor


def build_model(model_cfg: ModelConfig, data_cfg: DataConfig) -> nn.Module:
    if model_cfg.variant == "baseline":
        grid = _check_divisible(data_cfg.image_size, model_cfg.patch_size, "image_size")
        return BaselineViT(
            in_channels=data_cfg.in_channels,
            num_classes=data_cfg.num_classes,
            patch_size=model_cfg.patch_size,
            grid_h=grid,
            grid_w=grid,
            embed_dim=model_cfg.embed_dim,
            num_heads=model_cfg.num_heads,
            num_layers=model_cfg.num_loops,
            mlp_ratio=model_cfg.mlp_ratio,
            dropout=model_cfg.dropout,
        )
    sub_size = _check_divisible(data_cfg.image_size, 2 ** model_cfg.dwt_levels, "image_size")
    grid = _check_divisible(sub_size, model_cfg.patch_size, "DWT sub-band size")
    bias_cfg = model_cfg.bias
    edge_bias = (
        EdgeBiasBuilder(
            mode=bias_cfg.mode,
            pool=bias_cfg.pool,
            gamma=bias_cfg.gamma,
            clamp_min=bias_cfg.clamp_min,
            clamp_max=bias_cfg.clamp_max,
            normalize=bias_cfg.normalize,
        )
        if model_cfg.variant == "haar_bias"
        else None
    )
    return HaarLoopedViT(
        in_channels=data_cfg.in_channels,
        num_classes=data_cfg.num_classes,
        patch_size=model_cfg.patch_size,
        grid_h=grid,
        grid_w=grid,
        embed_dim=model_cfg.embed_dim,
        num_heads=model_cfg.num_heads,
        num_loops=model_cfg.num_loops,
        mlp_ratio=model_cfg.mlp_ratio,
        dropout=model_cfg.dropout,
        high_freq_dim=model_cfg.high_freq_dim,
        input_injection_beta=model_cfg.input_injection_beta,
        edge_bias=edge_bias,
        alpha_init=bias_cfg.alpha_init,
        alpha_start=bias_cfg.alpha_start,
        alpha_end=bias_cfg.alpha_end,
        alpha_const=bias_cfg.alpha_const,
        dwt_levels=model_cfg.dwt_levels,
    )
