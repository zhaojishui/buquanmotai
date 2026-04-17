import logging
import random
from typing import Dict

import numpy as np
import torch
from torch import nn

logger = logging.getLogger("MMSA")


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Return [B, max_len] bool mask, True means valid position."""
    device = lengths.device
    arange = torch.arange(max_len, device=device).unsqueeze(0)
    return arange < lengths.unsqueeze(1)


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_mean(
    x: torch.Tensor, mask: torch.Tensor, dim: int = 1, eps: float = 1e-8
) -> torch.Tensor:
    mask = mask.unsqueeze(-1).float()
    numerator = (x * mask).sum(dim=dim)
    denominator = mask.sum(dim=dim).clamp(min=eps)
    return numerator / denominator


class ReconstructionHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def dict_to_str(src_dict) -> str:
    return " ".join([f"{key}: {float(value):.4f}" for key, value in src_dict.items()])


def assign_gpu(gpu_ids, memory_limit=1e16):
    if gpu_ids is None:
        gpu_ids = []
    using_cuda = len(gpu_ids) > 0 and torch.cuda.is_available()
    return torch.device(f"cuda:{int(gpu_ids[0])}" if using_cuda else "cpu")


class InputProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoder(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim, num_layers, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


class TaskHead(nn.Module):
    def __init__(self, hidden_dim: int, cfg):
        super().__init__()
        if cfg.task_type == "regression":
            out_dim = cfg.output_dim
        else:
            out_dim = cfg.num_classes
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ModalityMasker(nn.Module):
    def __init__(self, text_ratio=0.15, audio_ratio=0.2, vision_ratio=0.2):
        super().__init__()
        self.text_ratio = text_ratio
        self.audio_ratio = audio_ratio
        self.vision_ratio = vision_ratio

    @staticmethod
    def random_mask(valid_mask: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        """Sample random positions only from valid tokens."""
        bsz, seq_len = valid_mask.shape
        device = valid_mask.device
        mask_positions = torch.zeros(bsz, seq_len, dtype=torch.bool, device=device)
        for b in range(bsz):
            valid_indices = torch.where(valid_mask[b])[0]
            n_valid = len(valid_indices)
            if n_valid == 0:
                continue
            n_mask = max(1, int(n_valid * mask_ratio))
            perm = torch.randperm(n_valid, device=device)[:n_mask]
            selected = valid_indices[perm]
            mask_positions[b, selected] = True
        return mask_positions

    def forward(
        self,
        text_valid_mask: torch.Tensor,
        audio_valid_mask: torch.Tensor,
        vision_valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return {
            "text_mask_positions": self.random_mask(text_valid_mask, self.text_ratio),
            "audio_mask_positions": self.random_mask(audio_valid_mask, self.audio_ratio),
            "vision_mask_positions": self.random_mask(vision_valid_mask, self.vision_ratio),
        }
