from dataclasses import dataclass
from typing import List, Optional


@dataclass
class FieldConfig:
    """Configuration for a single transaction field."""
    name: str
    num_categories: int  # Number of distinct categories (or buckets for numerical)
    is_numerical: bool = False


@dataclass
class CrossFormerConfig:
    """Configuration for the CrossFormer transaction encoder.

    Field and sequence transformer blocks have independently configurable
    attention heads and FFN hidden dimensions, matching the spec table.
    """
    field_configs: List[FieldConfig]
    embed_dim: int = 384  # Internal representation size
    final_embed_dim: int = 256
    num_layers: int = 6  # Number of (Field + Sequence) block pairs

    # Field transformer settings
    field_num_heads: int = 12
    field_ffn_hidden_dim: int = 768

    # Sequence transformer settings
    seq_num_heads: int = 12
    seq_ffn_hidden_dim: int = 768

    max_seq_len: int = 512
    dropout: float = 0.0
    causal_window_size: Optional[int] = None  # None = unbounded causal attention
    use_mixed_precision: bool = False  # BF16 mixed precision
    rope_theta: float = 10000.0

    @property
    def num_fields(self) -> int:
        return len(self.field_configs)

    @property
    def field_head_dim(self) -> int:
        return self.embed_dim // self.field_num_heads

    @property
    def seq_head_dim(self) -> int:
        return self.embed_dim // self.seq_num_heads


# Default 14 fields as specified:
#   2 categorical x 300, 2 categorical x 30,
#   2 numerical x 200 buckets, 8 numerical x 20 buckets
DEFAULT_FIELD_CONFIGS = [
    FieldConfig("cat_large_1", 300),
    FieldConfig("cat_large_2", 300),
    FieldConfig("cat_small_1", 30),
    FieldConfig("cat_small_2", 30),
    FieldConfig("num_large_1", 200, is_numerical=True),
    FieldConfig("num_large_2", 200, is_numerical=True),
    FieldConfig("num_small_1", 20, is_numerical=True),
    FieldConfig("num_small_2", 20, is_numerical=True),
    FieldConfig("num_small_3", 20, is_numerical=True),
    FieldConfig("num_small_4", 20, is_numerical=True),
    FieldConfig("num_small_5", 20, is_numerical=True),
    FieldConfig("num_small_6", 20, is_numerical=True),
    FieldConfig("num_small_7", 20, is_numerical=True),
    FieldConfig("num_small_8", 20, is_numerical=True),
]
