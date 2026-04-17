from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Utility.position_embedding import SinusoidalPositionalEmbedding
from Utility.utils import (
    InputProjector,
    ModalityMasker,
    ReconstructionHead,
    TaskHead,
    TransformerEncoder,
    lengths_to_mask,
    masked_mean,
)
from model.almt import ALMTFusion
from model.bert import BertTextEncoder


class M3AE_TAV(nn.Module):
    """
    Pipeline:
    1) tri-modal completion (M3AE-style masking + reconstruction)
    2) ALMT fusion over completed modalities
    3) final sentiment prediction
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim

        self.text_encoder = BertTextEncoder(
            use_finetune=config.use_finetune, pretrained=config.pretrained
        )

        text_in_dim = self.text_encoder.hidden_size
        audio_in_dim = config.audio_input_dim
        vision_in_dim = config.vision_input_dim

        self.text_proj = InputProjector(text_in_dim, hidden_dim, config.dropout)
        self.audio_proj = InputProjector(audio_in_dim, hidden_dim, config.dropout)
        self.vision_proj = InputProjector(vision_in_dim, hidden_dim, config.dropout)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.cls_token = None
        if config.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.normal_(self.cls_token, std=0.02)

        self.modality_embed = nn.Embedding(4, hidden_dim)
        self.text_pos_enc = SinusoidalPositionalEmbedding(hidden_dim, config.max_text_len + 1)
        self.audio_pos_enc = SinusoidalPositionalEmbedding(hidden_dim, config.max_audio_len + 1)
        self.vision_pos_enc = SinusoidalPositionalEmbedding(hidden_dim, config.max_vision_len + 1)

        self.completion_encoder = TransformerEncoder(
            hidden_dim=hidden_dim,
            num_heads=config.num_heads,
            ff_dim=config.ff_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )

        self.text_recon_head = ReconstructionHead(hidden_dim, text_in_dim)
        self.audio_recon_head = ReconstructionHead(hidden_dim, audio_in_dim)
        self.vision_recon_head = ReconstructionHead(hidden_dim, vision_in_dim)

        self.almt_text_proj = InputProjector(text_in_dim, hidden_dim, config.dropout)
        self.almt_audio_proj = InputProjector(audio_in_dim, hidden_dim, config.dropout)
        self.almt_vision_proj = InputProjector(vision_in_dim, hidden_dim, config.dropout)
        self.almt = ALMTFusion(
            hidden_dim=hidden_dim,
            num_heads=config.num_heads,
            num_layers=config.almt_layers,
            dropout=config.dropout,
        )
        self.task_head = TaskHead(hidden_dim, config)

        self.masker = ModalityMasker(
            config.text_mask_ratio, config.audio_mask_ratio, config.vision_mask_ratio
        )

    @staticmethod
    def _apply_mask_token(
        x: torch.Tensor, mask_positions: torch.Tensor, mask_token: torch.Tensor
    ) -> torch.Tensor:
        expanded_token = mask_token.expand(x.size(0), x.size(1), -1)
        return torch.where(mask_positions.unsqueeze(-1), expanded_token, x)

    def _add_type_embedding(self, x: torch.Tensor, modality_id: int) -> torch.Tensor:
        type_emb = self.modality_embed.weight[modality_id].view(1, 1, -1)
        return x + type_emb

    @staticmethod
    def _split_modalities(
        fused: torch.Tensor,
        text_len: int,
        audio_len: int,
        vision_len: int,
        has_cls: bool,
    ):
        idx = 0
        cls_feat = None
        if has_cls:
            cls_feat = fused[:, 0]
            idx = 1
        text_feat = fused[:, idx : idx + text_len]
        idx += text_len
        audio_feat = fused[:, idx : idx + audio_len]
        idx += audio_len
        vision_feat = fused[:, idx : idx + vision_len]
        return cls_feat, text_feat, audio_feat, vision_feat

    @staticmethod
    def _reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        mask_positions: torch.Tensor,
        loss_type: str = "mse",
    ) -> torch.Tensor:
        if mask_positions.sum() == 0:
            return recon.new_tensor(0.0)
        mask = mask_positions.unsqueeze(-1).float()
        if loss_type == "mse":
            diff = (recon - target) ** 2
        elif loss_type == "l1":
            diff = torch.abs(recon - target)
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        return (diff * mask).sum() / (mask.sum() * recon.size(-1) + 1e-8)

    def _task_loss(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.config.task_type == "regression":
            if labels.dim() == 1:
                labels = labels.unsqueeze(-1)
            return F.mse_loss(pred, labels)
        return F.cross_entropy(pred, labels.long())

    def _compute_losses(self, output: dict, labels: torch.Tensor) -> dict:
        text_recon_loss = self._reconstruction_loss(
            output["text_recon"],
            output["text_target"],
            output["text_mask_positions"],
            loss_type="mse",
        )
        audio_recon_loss = self._reconstruction_loss(
            output["audio_recon"],
            output["audio_target"],
            output["audio_mask_positions"],
            loss_type="mse",
        )
        vision_recon_loss = self._reconstruction_loss(
            output["vision_recon"],
            output["vision_target"],
            output["vision_mask_positions"],
            loss_type="mse",
        )
        downstream_loss = self._task_loss(output["pred"], labels)
        total_loss = (
            self.config.task_weight * downstream_loss
            + self.config.text_recon_weight * text_recon_loss
            + self.config.audio_recon_weight * audio_recon_loss
            + self.config.vision_recon_weight * vision_recon_loss
        )
        return {
            "loss": total_loss,
            "task_loss": downstream_loss,
            "text_recon_loss": text_recon_loss,
            "audio_recon_loss": audio_recon_loss,
            "vision_recon_loss": vision_recon_loss,
        }

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
        text_full: torch.Tensor | None = None,
        audio_full: torch.Tensor | None = None,
        vision_full: torch.Tensor | None = None,
        text_lengths: torch.Tensor | None = None,
        audio_lengths: torch.Tensor | None = None,
        vision_lengths: torch.Tensor | None = None,
        text_missing_mask: torch.Tensor | None = None,
        audio_missing_mask: torch.Tensor | None = None,
        vision_missing_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        do_random_mask: bool = True,
    ) -> dict:
        text_input = self.text_encoder(text)
        text_target = self.text_encoder(text_full) if text_full is not None else text_input
        audio_input = audio
        vision_input = vision
        audio_target = audio_full if audio_full is not None else audio_input
        vision_target = vision_full if vision_full is not None else vision_input

        bsz, lt, _ = text_target.shape
        _, la, _ = audio_input.shape
        _, lv, _ = vision_input.shape
        device = text_target.device

        if text_lengths is None:
            text_lengths = torch.full((bsz,), lt, dtype=torch.long, device=device)
        if audio_lengths is None:
            audio_lengths = torch.full((bsz,), la, dtype=torch.long, device=device)
        if vision_lengths is None:
            vision_lengths = torch.full((bsz,), lv, dtype=torch.long, device=device)

        text_valid_mask = lengths_to_mask(text_lengths, lt)
        audio_valid_mask = lengths_to_mask(audio_lengths, la)
        vision_valid_mask = lengths_to_mask(vision_lengths, lv)

        if text_missing_mask is None:
            text_missing_mask = torch.zeros(bsz, lt, dtype=torch.bool, device=device)
        if audio_missing_mask is None:
            audio_missing_mask = torch.zeros(bsz, la, dtype=torch.bool, device=device)
        if vision_missing_mask is None:
            vision_missing_mask = torch.zeros(bsz, lv, dtype=torch.bool, device=device)

        text_missing_mask = text_missing_mask & text_valid_mask
        audio_missing_mask = audio_missing_mask & audio_valid_mask
        vision_missing_mask = vision_missing_mask & vision_valid_mask

        if do_random_mask and self.training:
            rand_masks = self.masker(text_valid_mask, audio_valid_mask, vision_valid_mask)
            text_rand_mask = rand_masks["text_mask_positions"]
            audio_rand_mask = rand_masks["audio_mask_positions"]
            vision_rand_mask = rand_masks["vision_mask_positions"]
        else:
            text_rand_mask = torch.zeros_like(text_valid_mask)
            audio_rand_mask = torch.zeros_like(audio_valid_mask)
            vision_rand_mask = torch.zeros_like(vision_valid_mask)

        text_final_mask = (text_missing_mask | text_rand_mask) & text_valid_mask
        audio_final_mask = (audio_missing_mask | audio_rand_mask) & audio_valid_mask
        vision_final_mask = (vision_missing_mask | vision_rand_mask) & vision_valid_mask

        text_h = self.text_proj(text_input)
        audio_h = self.audio_proj(audio_input)
        vision_h = self.vision_proj(vision_input)

        text_h = self._apply_mask_token(text_h, text_final_mask, self.mask_token)
        audio_h = self._apply_mask_token(audio_h, audio_final_mask, self.mask_token)
        vision_h = self._apply_mask_token(vision_h, vision_final_mask, self.mask_token)

        text_h = self._add_type_embedding(self.text_pos_enc(text_h), modality_id=0)
        audio_h = self._add_type_embedding(self.audio_pos_enc(audio_h), modality_id=1)
        vision_h = self._add_type_embedding(self.vision_pos_enc(vision_h), modality_id=2)

        seq_list = []
        valid_list = []
        if self.config.use_cls_token:
            cls = self.cls_token.expand(bsz, 1, -1)
            cls = cls + self.modality_embed.weight[3].view(1, 1, -1)
            seq_list.append(cls)
            valid_list.append(torch.ones(bsz, 1, dtype=torch.bool, device=device))
        seq_list.extend([text_h, audio_h, vision_h])
        valid_list.extend([text_valid_mask, audio_valid_mask, vision_valid_mask])

        fused_in = torch.cat(seq_list, dim=1)
        fused_valid = torch.cat(valid_list, dim=1)
        fused_out = self.completion_encoder(fused_in, key_padding_mask=~fused_valid)

        cls_feat, text_feat, audio_feat, vision_feat = self._split_modalities(
            fused_out, lt, la, lv, self.config.use_cls_token
        )

        text_recon = self.text_recon_head(text_feat)
        audio_recon = self.audio_recon_head(audio_feat)
        vision_recon = self.vision_recon_head(vision_feat)

        completed_text = torch.where(text_missing_mask.unsqueeze(-1), text_recon, text_input)
        completed_audio = torch.where(audio_missing_mask.unsqueeze(-1), audio_recon, audio_input)
        completed_vision = torch.where(vision_missing_mask.unsqueeze(-1), vision_recon, vision_input)

        text_almt = self.almt_text_proj(completed_text)
        audio_almt = self.almt_audio_proj(completed_audio)
        vision_almt = self.almt_vision_proj(completed_vision)

        almt_lang = self.almt(
            language_feat=text_almt,
            audio_feat=audio_almt,
            vision_feat=vision_almt,
            language_padding_mask=~text_valid_mask,
            audio_padding_mask=~audio_valid_mask,
            vision_padding_mask=~vision_valid_mask,
        )
        pooled = masked_mean(almt_lang, text_valid_mask)
        pred = self.task_head(pooled)

        output = {
            "pred": pred,
            "pooled_feat": pooled,
            "completion_cls_feat": cls_feat,
            "completion_text_feat": text_feat,
            "completion_audio_feat": audio_feat,
            "completion_vision_feat": vision_feat,
            "text_recon": text_recon,
            "audio_recon": audio_recon,
            "vision_recon": vision_recon,
            "completed_text": completed_text,
            "completed_audio": completed_audio,
            "completed_vision": completed_vision,
            "text_mask_positions": text_final_mask,
            "audio_mask_positions": audio_final_mask,
            "vision_mask_positions": vision_final_mask,
            "text_valid_mask": text_valid_mask,
            "audio_valid_mask": audio_valid_mask,
            "vision_valid_mask": vision_valid_mask,
            "text_target": text_target,
            "audio_target": audio_target,
            "vision_target": vision_target,
        }

        if labels is not None:
            output.update(self._compute_losses(output, labels))
        return output
