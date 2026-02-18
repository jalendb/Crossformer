import torch
import torch.nn as nn
from typing import List

from .config import FieldConfig


class TransactionPreprocessor(nn.Module):
    """Embeds each field of a transaction into a shared embedding space.

    Categorical fields are embedded directly. Numerical fields are assumed to be
    pre-discretized into bucket IDs externally, then embedded identically to
    categorical fields. All embedding layers output the same dimension so the
    encoder receives a uniform [B, S, F, E] tensor.
    """

    def __init__(self, field_configs: List[FieldConfig], embed_dim: int):
        super().__init__()
        self.num_fields = len(field_configs)
        self.embed_dim = embed_dim

        self.embeddings = nn.ModuleList([
            nn.Embedding(fc.num_categories, embed_dim)
            for fc in field_configs
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, F] tensor of integer category/bucket IDs per field.
        Returns:
            [B, S, F, E] tensor of field embeddings.
        """
        B, S, F = x.shape
        assert F == self.num_fields

        field_embeds = [self.embeddings[f](x[:, :, f]) for f in range(F)]  # each [B, S, E]
        return torch.stack(field_embeds, dim=2)  # [B, S, F, E]
