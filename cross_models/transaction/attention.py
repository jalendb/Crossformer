import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_frequencies(
    dim: int, max_seq_len: int, theta: float = 10000.0
) -> torch.Tensor:
    """Precompute complex-valued rotary frequencies for RoPE.

    Returns a tensor of shape [max_seq_len, dim // 2] as complex64.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # [max_seq_len, dim//2]


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple:
    """Apply rotary positional embeddings to query and key tensors.

    Args:
        xq: [..., seq_len, head_dim]
        xk: [..., seq_len, head_dim]
        freqs_cis: [seq_len, head_dim // 2] complex tensor
    """
    seq_len = xq.shape[-2]
    freqs = freqs_cis[:seq_len]

    # Reshape: view pairs of consecutive dimensions as complex numbers
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Broadcast freqs to match batch dims
    while freqs.dim() < xq_complex.dim():
        freqs = freqs.unsqueeze(0)

    xq_out = torch.view_as_real(xq_complex * freqs).flatten(-2)
    xk_out = torch.view_as_real(xk_complex * freqs).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def build_causal_mask(
    seq_len: int, window_size: Optional[int] = None, device: torch.device = None
) -> torch.Tensor:
    """Build a causal attention mask, optionally with bounded window.

    Returns a boolean mask of shape [seq_len, seq_len] where True = allowed.
    Position i can attend to position j if j <= i (causal) and
    j >= i - window_size + 1 (windowed, when window_size is set).
    """
    row = torch.arange(seq_len, device=device).unsqueeze(1)
    col = torch.arange(seq_len, device=device).unsqueeze(0)
    mask = col <= row  # causal: attend to past and current
    if window_size is not None:
        mask = mask & (col >= row - window_size + 1)
    return mask


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Supports:
        - Full attention (field dimension)
        - Causal attention with RoPE (sequence dimension)
        - Optional bounded window for causal attention
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        causal: bool = False,
        use_rope: bool = False,
        max_seq_len: int = 1024,
        window_size: Optional[int] = None,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.use_rope = use_rope
        self.window_size = window_size

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

        if use_rope:
            freqs_cis = precompute_rope_frequencies(self.head_dim, max_seq_len, rope_theta)
            self.register_buffer("freqs_cis", freqs_cis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., seq_len, embed_dim]  (self-attention only)
        Returns:
            [..., seq_len, embed_dim]
        """
        *batch_dims, S, _ = x.shape
        B_flat = 1
        for d in batch_dims:
            B_flat *= d

        # Project Q, K, V and reshape to [B_flat, num_heads, S, head_dim]
        q = self.q_proj(x).view(B_flat, S, self.num_heads, self.head_dim).transpose(-3, -2)
        k = self.k_proj(x).view(B_flat, S, self.num_heads, self.head_dim).transpose(-3, -2)
        v = self.v_proj(x).view(B_flat, S, self.num_heads, self.head_dim).transpose(-3, -2)

        if self.use_rope:
            q, k = apply_rotary_emb(q, k, self.freqs_cis)

        # Scaled dot-product attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, S, S]

        if self.causal:
            mask = build_causal_mask(S, self.window_size, device=x.device)
            attn_weights = attn_weights.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Softmax always in FP32 for stability
        attn_weights = F.softmax(attn_weights.float(), dim=-1).type_as(q)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)  # [B_flat, H, S, head_dim]
        out = out.transpose(-3, -2).contiguous().view(B_flat, S, self.embed_dim)

        # Restore batch dims
        out = out.view(*batch_dims, S, self.embed_dim)
        return self.out_proj(out)
