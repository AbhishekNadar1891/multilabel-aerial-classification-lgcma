import torch
import torch.nn as nn

from lgcma.config import ModelConfig
from lgcma.models.attention import CrossModalAttention, LabelSemanticMutualAttention
from lgcma.models.text import TextLabelEncoder
from lgcma.models.vision import VisionEncoder


class LGCMA(nn.Module):
    def __init__(self, label_names, config: ModelConfig) -> None:
        super().__init__()
        self.label_names = list(label_names)
        self.vision_encoder = VisionEncoder(config)
        self.text_encoder = TextLabelEncoder(label_names, config)
        self.lsma = LabelSemanticMutualAttention(config.hidden_size, config.num_heads, config.dropout)
        self.cross_attention = CrossModalAttention(config.hidden_size, config.num_heads, config.dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, images):
        vision_features = self.vision_encoder(images)
        word_features, sentence_features = self.text_encoder()

        batch_size = images.size(0)
        text_features = self.lsma(word_features, sentence_features).expand(batch_size, -1, -1)
        fused_features, attn_weights = self.cross_attention(text_features, vision_features)

        logits = self.classifier(fused_features).squeeze(-1)
        return {
            "logits": logits,
            "vision_features": vision_features,
            "text_features": text_features,
            "fused_features": fused_features,
            "attention_weights": attn_weights,
        }
