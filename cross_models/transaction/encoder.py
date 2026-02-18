import torch
import torch.nn as nn

from .config import CrossFormerConfig
from .preprocessor import TransactionPreprocessor
from .layers import FieldTransformerBlock, SequenceTransformerBlock, RMSNorm


class CrossFormerEncoder(nn.Module):
    """CrossFormer encoder for transaction sequence embedding.

    Architecture:
        Preprocessor -> N x (Field Transformer + Sequence Transformer)
                     -> Reshape [B,S,F,E] to [B,S,F*E]
                     -> Linear projection to [B,S,E']

    The Field transformer blocks use full attention over all fields within each
    transaction, while the Sequence transformer blocks use causal attention with
    RoPE over the temporal sequence dimension independently per field.
    """

    def __init__(self, config: CrossFormerConfig):
        super().__init__()
        self.config = config

        self.preprocessor = TransactionPreprocessor(
            config.field_configs, config.embed_dim
        )

        self.blocks = nn.ModuleList()
        for _ in range(config.num_layers):
            self.blocks.append(
                FieldTransformerBlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.field_num_heads,
                    ffn_hidden_dim=config.field_ffn_hidden_dim,
                    dropout=config.dropout,
                )
            )
            self.blocks.append(
                SequenceTransformerBlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.seq_num_heads,
                    ffn_hidden_dim=config.seq_ffn_hidden_dim,
                    max_seq_len=config.max_seq_len,
                    window_size=config.causal_window_size,
                    rope_theta=config.rope_theta,
                    dropout=config.dropout,
                )
            )

        self.final_norm = RMSNorm(config.embed_dim)
        self.projection = nn.Linear(
            config.num_fields * config.embed_dim, config.final_embed_dim, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, F] integer tensor of category/bucket IDs.
        Returns:
            [B, S, E'] transaction embeddings.
        """
        h = self.preprocessor(x)  # [B, S, F, E]

        for block in self.blocks:
            h = block(h)  # [B, S, F, E]

        h = self.final_norm(h)  # [B, S, F, E]

        B, S, F, E = h.shape
        h = h.reshape(B, S, F * E)  # [B, S, F*E]
        h = self.projection(h)  # [B, S, E']
        return h

    @torch.no_grad()
    def count_parameters(self) -> dict:
        """Count trainable parameters by component."""
        counts = {}
        counts["preprocessor"] = sum(p.numel() for p in self.preprocessor.parameters())
        field_params = 0
        seq_params = 0
        for block in self.blocks:
            if isinstance(block, FieldTransformerBlock):
                field_params += sum(p.numel() for p in block.parameters())
            else:
                seq_params += sum(p.numel() for p in block.parameters())
        counts["field_transformer_blocks"] = field_params
        counts["sequence_transformer_blocks"] = seq_params
        counts["final_norm"] = sum(p.numel() for p in self.final_norm.parameters())
        counts["projection"] = sum(p.numel() for p in self.projection.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
