import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelMixer(nn.Module):
    def __init__(self, d_model: int, channel_mixer_type: str = 'swiglu', multiple_of: int = 16):
        super().__init__()
        if channel_mixer_type == 'swiglu':
            self.mixer = SwiGLU(d_model=d_model, multiple_of=multiple_of)
        else:
            self.mixer = StandardFFN(d_model=d_model, multiple_of=multiple_of)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mixer(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, multiple_of: int = 16):
        super().__init__()
        hidden_dim = int(8 * d_model / 3)
        self.hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w_12 = nn.Linear(d_model, self.hidden_dim * 2, bias=False)
        self.w_3 = nn.Linear(self.hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x12 = self.w_12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        return self.w_3(F.silu(x1) * x2)


class StandardFFN(nn.Module):
    def __init__(self, d_model: int, expansion_factor: int = 4, multiple_of: int = 16):
        super().__init__()
        hidden_dim = expansion_factor * d_model
        self.hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w_1 = nn.Linear(d_model, self.hidden_dim, bias=False)
        self.w_2 = nn.Linear(self.hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.gelu(self.w_1(x)))
