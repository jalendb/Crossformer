from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Always computed in FP32 for numerical stability under mixed precision.
    """

    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x / rms * self.weight.float()
        return x.to(input_dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block: gate(x) * up(x) projected down."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class FieldTransformerBlock(nn.Module):
    """Transformer block applying full attention over the field dimension.

    For each transaction position independently, fields attend to all other
    fields using full (non-causal) multi-head attention.

    Input/Output shape: [B, S, F, E]
    Internally reshapes to [B*S, F, E] for attention.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            causal=False,
            use_rope=False,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, F, E = x.shape
        # Merge batch and sequence dims: each transaction is independent
        h = x.reshape(B * S, F, E)
        h = h + self.attn(self.norm1(h))
        h = h + self.ffn(self.norm2(h))
        return h.reshape(B, S, F, E)


class SequenceTransformerBlock(nn.Module):
    """Transformer block applying causal attention over the sequence dimension.

    For each field independently, sequence positions attend to past positions
    using causal multi-head attention with Rotary Position Embeddings (RoPE).

    Input/Output shape: [B, S, F, E]
    Internally reshapes to [B*F, S, E] for attention.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        max_seq_len: int = 1024,
        window_size: Optional[int] = None,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            causal=True,
            use_rope=True,
            max_seq_len=max_seq_len,
            window_size=window_size,
            rope_theta=rope_theta,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, F, E = x.shape
        # Merge batch and field dims: each field stream is independent
        h = x.permute(0, 2, 1, 3).reshape(B * F, S, E)
        h = h + self.attn(self.norm1(h))
        h = h + self.ffn(self.norm2(h))
        return h.reshape(B, F, S, E).permute(0, 2, 1, 3)
