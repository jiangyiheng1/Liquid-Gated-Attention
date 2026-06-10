import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, requires_grad=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (x * rms) * self.weight


class ResConnect(nn.Module):
    def __init__(
            self,
            d_model: int,
            t_mixer: nn.Module,
            c_mixer: nn.Module,
            norm_type: str = 'rms_norm',
            norm_pos: str = 'pre_norm'
    ):
        super().__init__()
        self.t_mixer = t_mixer
        self.c_mixer = c_mixer
        self.is_pre_norm = (norm_pos == 'pre_norm')

        if norm_type == 'rms_norm':
            self.norm_1 = RMSNorm(d_model)
            self.norm_2 = RMSNorm(d_model)
        elif norm_type == 'layer_norm':
            self.norm_1 = nn.LayerNorm(d_model)
            self.norm_2 = nn.LayerNorm(d_model)
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")

    def forward(self, x: torch.Tensor, delta_t: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        if self.is_pre_norm:
            x = x + self.t_mixer(self.norm_1(x), delta_t, key_padding_mask=key_padding_mask)
            x = x + self.c_mixer(self.norm_2(x))
        else:
            x = self.norm_1(x + self.t_mixer(x, delta_t, key_padding_mask=key_padding_mask))
            x = self.norm_2(x + self.c_mixer(x))

        return x
