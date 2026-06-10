# model.py
import torch
import math
import torch.nn as nn
from embedders import Embedder
from .liquid_mixer import LiquidMixer
from predictors import Predictor


def max_len_buffer_size(seq_len):
    return max(5000, seq_len + 100)


class ContinuousTimeEmbedder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        pe = torch.zeros(t.size(0), t.size(1), self.d_model, device=t.device)
        pe[..., 0::2] = torch.sin(t * self.div_term)
        pe[..., 1::2] = torch.cos(t * self.div_term)
        return pe


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        return x + self.pe[:, :n, :]

class LFormer(nn.Module):
    def __init__(self, config):
        super(LFormer, self).__init__()
        self.config = config
        self.embedder = Embedder(config.task, config.n_features, config.d_model)
        self.time_embedder = ContinuousTimeEmbedder(config.d_model)

        if self.config.task in ['2d_spiral_interpolation_and_extrapolation']:
            self.mask_token = nn.Parameter(torch.randn(1, 1, config.d_model))
        else:
            self.mask_token = None

        self.add_explicit_pe = config.add_explicit_pe
        if self.add_explicit_pe:
            self.pe = PositionalEncoding(config.d_model, max_len=max_len_buffer_size(config.seq_len))

        self.liquid_mixer = LiquidMixer(config)
        self.predictor = Predictor(config.task, config.n_classes, config.d_model)

    def forward(self, x, t, key_padding_mask=None):
        x = self.embedder(x)
        if self.mask_token is not None and key_padding_mask is not None:
            expanded_mask = key_padding_mask.unsqueeze(-1).expand_as(x)
            x = torch.where(expanded_mask, self.mask_token, x)
            x = x + self.time_embedder(t)

        if self.add_explicit_pe:
            x = self.pe(x)

        delta_t = torch.zeros_like(t)
        delta_t[:, 1:, :] = t[:, 1:, :] - t[:, :-1, :]
        delta_t = delta_t.transpose(-2, -1)

        x = self.liquid_mixer(x, delta_t, key_padding_mask=key_padding_mask)
        x = self.predictor(x)
        return x
