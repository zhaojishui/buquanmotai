import logging

import torch
import torch.nn as nn

logger = logging.getLogger("MMSA")

try:
    from transformers import BertModel

    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

__all__ = ["BertTextEncoder"]


class BertTextEncoder(nn.Module):
    """
    Input text shape: [B, 3, L], where channels are
    [input_ids, attention_mask, token_type_ids].
    Output shape: [B, L, D].
    """

    def __init__(
        self,
        use_finetune: bool = False,
        pretrained: str = "bert-base-uncased",
        hidden_size: int = 768,
    ):
        super().__init__()
        self.use_finetune = use_finetune
        self.hidden_size = hidden_size

        if _HAS_TRANSFORMERS:
            try:
                self.model = BertModel.from_pretrained(pretrained, local_files_only=True)
                self.hidden_size = self.model.config.hidden_size
                self.fallback_embedding = None
            except Exception as exc:
                logger.warning(
                    "Failed to load pretrained BERT locally (%s), fallback to trainable embedding.",
                    exc,
                )
                self.model = None
                self.fallback_embedding = nn.Embedding(30522, hidden_size)
        else:
            self.model = None
            self.fallback_embedding = nn.Embedding(30522, hidden_size)

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        input_ids = text[:, 0, :].long()
        input_mask = text[:, 1, :].float()
        token_type_ids = text[:, 2, :].long()

        if self.model is not None:
            if self.use_finetune:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=input_mask,
                    token_type_ids=token_type_ids,
                )
            else:
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=input_mask,
                        token_type_ids=token_type_ids,
                    )
            return outputs.last_hidden_state

        return self.fallback_embedding(input_ids)
