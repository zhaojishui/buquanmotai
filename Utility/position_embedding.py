import math

import torch
import torch.nn as nn


def make_positions(tensor: torch.Tensor, padding_idx: int, left_pad: bool):
    max_pos = padding_idx + 1 + tensor.size(1)
    range_buf = torch.arange(padding_idx + 1, max_pos, device=tensor.device).type_as(tensor)
    mask = tensor.ne(padding_idx)
    positions = range_buf[: tensor.size(1)].expand_as(tensor)
    if left_pad:
        positions = positions - mask.size(1) + mask.long().sum(dim=1).unsqueeze(1)
    new_tensor = tensor.clone()
    return new_tensor.masked_scatter_(mask, positions[mask]).long()


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim, padding_idx=0, left_pad=False):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.left_pad = left_pad
        self.weights = {}
        self.register_buffer("_float_tensor", torch.FloatTensor(1))

    @staticmethod
    def get_embedding(num_embeddings, embedding_dim, padding_idx=None):
        half_dim = embedding_dim // 2
        emb = math.log(10000) / max(1, half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float) * -emb)
        emb = torch.arange(num_embeddings, dtype=torch.float).unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1).view(num_embeddings, -1)
        if embedding_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(num_embeddings, 1)], dim=1)
        if padding_idx is not None:
            emb[padding_idx, :] = 0
        return emb

    def forward(self, x):
        if x.dim() == 3:
            pos_input = x[:, :, 0]
        else:
            pos_input = x
        bsz, seq_len = pos_input.size()
        max_pos = self.padding_idx + 1 + seq_len
        device = pos_input.device
        if device not in self.weights or max_pos > self.weights[device].size(0):
            self.weights[device] = self.get_embedding(max_pos, self.embedding_dim, self.padding_idx)
        self.weights[device] = self.weights[device].type_as(self._float_tensor).to(device)
        positions = make_positions(pos_input, self.padding_idx, self.left_pad)
        pos_emb = self.weights[device].index_select(0, positions.contiguous().view(-1))
        return pos_emb.view(bsz, seq_len, -1).detach()
