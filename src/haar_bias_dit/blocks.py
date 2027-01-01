from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int,
        grid_h: int,
        grid_w: int,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_h * grid_w, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        return tokens + self.pos_embed


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def _attend(self, x: Tensor, attn_bias: Tensor | None) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # SDPA requires float attn_mask dtype to match q under AMP autocast.
        mask = attn_bias.to(dtype=q.dtype) if attn_bias is not None else None
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p)
        return self.proj_drop(self.attn_proj(out.transpose(1, 2).reshape(b, n, d)))

    def forward(self, x: Tensor, attn_bias: Tensor | None = None) -> Tensor:
        x = x + self._attend(self.norm1(x), attn_bias)
        return x + self.mlp(self.norm2(x))


class LoopedTransformerCore(nn.Module):
    def __init__(
        self,
        block: TransformerBlock,
        num_loops: int,
        num_heads: int,
        use_bias: bool,
        alpha_init: str = "decay",
        alpha_start: float = 1.0,
        alpha_end: float = 0.1,
        alpha_const: float = 0.5,
        input_injection_beta: float = 0.0,
    ) -> None:
        super().__init__()
        self.block = block
        self.num_loops = num_loops
        self.input_injection_beta = input_injection_beta
        if use_bias:
            if alpha_init == "decay":
                init_vals = torch.linspace(alpha_start, alpha_end, num_loops)
            else:
                init_vals = torch.full((num_loops,), alpha_const)
            alpha_tensor = init_vals.view(num_loops, 1, 1, 1).expand(-1, num_heads, -1, -1).clone()
            self.alpha: nn.Parameter | None = nn.Parameter(alpha_tensor)
        else:
            self.alpha = None

    def forward(self, z0: Tensor, static_bias: Tensor | None = None) -> Tensor:
        z = z0
        for loop_idx in range(self.num_loops):
            z_in = z + self.input_injection_beta * z0 if loop_idx > 0 else z
            attn_bias = None
            if self.alpha is not None and static_bias is not None:
                attn_bias = self.alpha[loop_idx] * static_bias
            z = self.block(z_in, attn_bias=attn_bias)
        return z

    def alpha_matrix(self) -> list[list[float]] | None:
        if self.alpha is None:
            return None
        return self.alpha.detach().cpu().squeeze(-1).squeeze(-1).tolist()


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class HighFreqBranch(nn.Module):
    def __init__(self, in_channels: int, out_dim: int) -> None:
        super().__init__()
        mid_dim = max(in_channels, out_dim // 2)
        self.net = nn.Sequential(
            DepthwiseSeparableBlock(in_channels, mid_dim),
            DepthwiseSeparableBlock(mid_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
