import torch
from torch import nn


class ALMTBlock(nn.Module):
    """
    Language-guided adaptive hyper-modality fusion block.
    Language features query the hyper-modality memory built from audio/vision.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.lang_to_hyper = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.hyper_to_lang = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_l1 = nn.LayerNorm(hidden_dim)
        self.norm_l2 = nn.LayerNorm(hidden_dim)
        self.norm_h1 = nn.LayerNorm(hidden_dim)
        self.ffn_l = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        lang_feat: torch.Tensor,
        hyper_feat: torch.Tensor,
        lang_padding_mask: torch.Tensor | None = None,
        hyper_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lang_ctx, _ = self.lang_to_hyper(
            query=lang_feat,
            key=hyper_feat,
            value=hyper_feat,
            key_padding_mask=hyper_padding_mask,
        )
        lang_feat = self.norm_l1(lang_feat + lang_ctx)
        lang_ffn = self.ffn_l(lang_feat)
        lang_feat = self.norm_l2(lang_feat + lang_ffn)

        hyper_ctx, _ = self.hyper_to_lang(
            query=hyper_feat,
            key=lang_feat,
            value=lang_feat,
            key_padding_mask=lang_padding_mask,
        )
        hyper_feat = self.norm_h1(hyper_feat + hyper_ctx)

        hyper_summary = hyper_feat.mean(dim=1, keepdim=True).expand_as(lang_feat)
        alpha = self.gate(torch.cat([lang_feat, hyper_summary], dim=-1))
        fused_lang = alpha * lang_feat + (1.0 - alpha) * hyper_summary
        return fused_lang


class ALMTFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [ALMTBlock(hidden_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        language_feat: torch.Tensor,
        audio_feat: torch.Tensor,
        vision_feat: torch.Tensor,
        language_padding_mask: torch.Tensor | None = None,
        audio_padding_mask: torch.Tensor | None = None,
        vision_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hyper_feat = torch.cat([audio_feat, vision_feat], dim=1)
        hyper_mask = None
        if audio_padding_mask is not None and vision_padding_mask is not None:
            hyper_mask = torch.cat([audio_padding_mask, vision_padding_mask], dim=1)

        out = language_feat
        for layer in self.layers:
            out = layer(
                lang_feat=out,
                hyper_feat=hyper_feat,
                lang_padding_mask=language_padding_mask,
                hyper_padding_mask=hyper_mask,
            )
        return self.output_norm(out)
