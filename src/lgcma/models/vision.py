import torch.nn as nn
from transformers import ViTModel

from lgcma.config import ModelConfig


class VisionEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.vit = ViTModel.from_pretrained(config.vit_name)

    def forward(self, images):
        outputs = self.vit(pixel_values=images, interpolate_pos_encoding=True, return_dict=True)
        return outputs.last_hidden_state[:, 1:, :]
