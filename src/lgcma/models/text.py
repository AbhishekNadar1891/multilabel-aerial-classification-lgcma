from typing import Sequence

import torch
import torch.nn as nn
from transformers import AutoTokenizer, BertModel

from lgcma.config import ModelConfig
from lgcma.utils.prompts import build_class_prompts


def masked_mean(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


class TextLabelEncoder(nn.Module):
    def __init__(self, label_names: Sequence[str], config: ModelConfig) -> None:
        super().__init__()
        self.label_names = list(label_names)
        self.prompt_template = config.prompt_template
        self.max_text_length = config.max_text_length

        self.tokenizer = AutoTokenizer.from_pretrained(config.bert_name)
        self.bert = BertModel.from_pretrained(config.bert_name)

        word_inputs = self.tokenizer(
            self.label_names,
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        prompt_inputs = self.tokenizer(
            build_class_prompts(self.label_names, self.prompt_template),
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )

        self.register_buffer("word_input_ids", word_inputs["input_ids"], persistent=False)
        self.register_buffer("word_attention_mask", word_inputs["attention_mask"], persistent=False)
        self.register_buffer("prompt_input_ids", prompt_inputs["input_ids"], persistent=False)
        self.register_buffer("prompt_attention_mask", prompt_inputs["attention_mask"], persistent=False)

    def forward(self):
        word_embeddings = self.bert.embeddings.word_embeddings(self.word_input_ids)
        word_features = masked_mean(word_embeddings, self.word_attention_mask)

        sentence_outputs = self.bert(
            input_ids=self.prompt_input_ids,
            attention_mask=self.prompt_attention_mask,
            return_dict=True,
        )
        sentence_features = masked_mean(sentence_outputs.last_hidden_state, self.prompt_attention_mask)
        return word_features.unsqueeze(0), sentence_features.unsqueeze(0)
