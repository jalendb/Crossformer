"""
Optimized CrossFormer encoder for latency benchmarking.

Key optimizations over baseline:
  1. PyTorch SDPA (F.scaled_dot_product_attention) — auto-dispatches to
     FlashAttention v2 on A100 under BF16, memory-efficient under FP32.
  2. Single fused embedding table with offsets (1 kernel vs 14+stack).
  3. Compile-friendly RoPE using sin/cos (no complex number ops).
  4. torch.rsqrt in RMSNorm for fused reciprocal sqrt.
  5. Designed for torch.compile(fullgraph=True, mode="reduce-overhead")
     which captures the entire forward pass as a single CUDA graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .config import CrossFormerConfig, FieldConfig


# ---------------------------------------------------------------------------
# Compile-friendly RoPE (no complex numbers)
# ---------------------------------------------------------------------------

def precompute_rope_cos_sin(dim: int, max_seq_len: int, theta: float = 10000.0):
    """Precompute cos/sin tables for rotary embeddings."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # [max_seq_len, dim//2]
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(q, k, cos, sin):
    """Apply rotary positional embeddings using real-valued sin/cos.

    Splits head_dim into first half and second half (LLaMA convention),
    avoiding complex number operations for torch.compile compatibility.
    """
    S = q.shape[-2]
    cos = cos[:S].unsqueeze(0).unsqueeze(0)  # [1, 1, S, D//2]
    sin = sin[:S].unsqueeze(0).unsqueeze(0)

    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]

    rq = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    rk = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return rq, rk


# ---------------------------------------------------------------------------
# Fused single-table embedding preprocessor
# ---------------------------------------------------------------------------

class FusedPreprocessor(nn.Module):
    """Single embedding table with per-field offsets.

    Instead of 14 separate nn.Embedding lookups + torch.stack (15 kernels),
    offsets each field's IDs into a contiguous region of one large table,
    producing [B, S, F, E] in a single embedding lookup.
    """

    def __init__(self, field_configs: List[FieldConfig], embed_dim: int):
        super().__init__()
        self.num_fields = len(field_configs)
        self.embed_dim = embed_dim

        offsets = []
        total = 0
        for fc in field_configs:
            offsets.append(total)
            total += fc.num_categories

        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.embedding = nn.Embedding(total, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, S, F] integer IDs -> [B, S, F, E] embeddings."""
        return self.embedding(x + self.offsets)


# ---------------------------------------------------------------------------
# RMSNorm with torch.rsqrt
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(input_dtype)


# ---------------------------------------------------------------------------
# SwiGLU (same as baseline, already compile-friendly)
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# SDPA-based attention
# ---------------------------------------------------------------------------

class SDPAttention(nn.Module):
    """Multi-head attention using F.scaled_dot_product_attention.

    On A100 with BF16: dispatches to FlashAttention v2 (fused kernel).
    On FP32: dispatches to memory-efficient or math backend.
    Causal masking is handled natively by SDPA (no mask construction).
    """

    def __init__(self, embed_dim: int, num_heads: int, causal: bool = False,
                 use_rope: bool = False, max_seq_len: int = 1024,
                 rope_theta: float = 10000.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.causal = causal
        self.use_rope = use_rope

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        if use_rope:
            cos, sin = precompute_rope_cos_sin(self.head_dim, max_seq_len, rope_theta)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = apply_rotary_emb(q, k, self.rope_cos, self.rope_sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)

        out = out.transpose(1, 2).contiguous().view(B, S, self.embed_dim)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------

class FieldTransformerBlock(nn.Module):
    """Full attention over field dimension. Input: [B*S, F, E]."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_hidden_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = SDPAttention(embed_dim, num_heads, causal=False)
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SequenceTransformerBlock(nn.Module):
    """Causal attention with RoPE over sequence dimension. Input: [B*F, S, E]."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_hidden_dim: int,
                 max_seq_len: int = 1024, rope_theta: float = 10000.0):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = SDPAttention(embed_dim, num_heads, causal=True,
                                 use_rope=True, max_seq_len=max_seq_len,
                                 rope_theta=rope_theta)
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------------

class OptimizedCrossFormerEncoder(nn.Module):
    """CrossFormer encoder optimized for inference latency.

    Designed for torch.compile(fullgraph=True, mode="reduce-overhead")
    which captures the entire forward pass as a single CUDA graph.
    """

    def __init__(self, config: CrossFormerConfig):
        super().__init__()
        self.num_fields = config.num_fields
        self.embed_dim = config.embed_dim

        self.preprocessor = FusedPreprocessor(config.field_configs, config.embed_dim)

        self.field_blocks = nn.ModuleList()
        self.seq_blocks = nn.ModuleList()
        for _ in range(config.num_layers):
            self.field_blocks.append(FieldTransformerBlock(
                config.embed_dim, config.field_num_heads, config.field_ffn_hidden_dim))
            self.seq_blocks.append(SequenceTransformerBlock(
                config.embed_dim, config.seq_num_heads, config.seq_ffn_hidden_dim,
                config.max_seq_len, config.rope_theta))

        self.final_norm = RMSNorm(config.embed_dim)
        self.projection = nn.Linear(
            config.num_fields * config.embed_dim, config.final_embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, F = x.shape
        E = self.embed_dim

        h = self.preprocessor(x)  # [B, S, F, E]

        for field_block, seq_block in zip(self.field_blocks, self.seq_blocks):
            h = field_block(h.reshape(B * S, F, E)).reshape(B, S, F, E)
            h = seq_block(
                h.permute(0, 2, 1, 3).reshape(B * F, S, E)
            ).reshape(B, F, S, E).permute(0, 2, 1, 3)

        h = self.final_norm(h)
        return self.projection(h.reshape(B, S, F * E))

    @torch.no_grad()
    def count_parameters(self) -> dict:
        counts = {}
        counts["preprocessor"] = sum(p.numel() for p in self.preprocessor.parameters())
        counts["field_transformer_blocks"] = sum(
            p.numel() for b in self.field_blocks for p in b.parameters())
        counts["sequence_transformer_blocks"] = sum(
            p.numel() for b in self.seq_blocks for p in b.parameters())
        counts["final_norm"] = sum(p.numel() for p in self.final_norm.parameters())
        counts["projection"] = sum(p.numel() for p in self.projection.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
