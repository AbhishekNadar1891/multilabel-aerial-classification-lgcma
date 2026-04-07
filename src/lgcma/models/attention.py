import torch
import torch.nn as nn


class LabelSemanticMutualAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, word_features: torch.Tensor, sentence_features: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attn(word_features, sentence_features, sentence_features)
        return self.norm(word_features + self.dropout(attended))


class CrossModalAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_features: torch.Tensor, vision_features: torch.Tensor) -> torch.Tensor:
        attended, weights = self.attn(text_features, vision_features, vision_features)
        fused = self.norm(text_features + self.dropout(attended))
        return fused, weights
