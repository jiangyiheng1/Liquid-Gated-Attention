import torch
import torch.nn as nn
import torch.nn.functional as F


class Theta(nn.Module):
    def __init__(self, d_model: int, n_head: int, input_aware: bool = True):
        super().__init__()
        self.input_aware = input_aware
        self.f = nn.Sigmoid()

        if self.input_aware:
            self.w = nn.Linear(d_model, n_head)
        else:
            self.static_w = nn.Parameter(torch.zeros(n_head), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_aware:
            return self.f(self.w(x))
        else:
            b, n, _ = x.shape
            w_expanded = self.static_w.unsqueeze(0).unsqueeze(0).expand(b, n, -1)
            return self.f(w_expanded)


class AdaLerp(nn.Module):
    def __init__(self, d_model: int, n_head: int, adaptive_mu: bool = True, mu_val: float = 0.5,
                 head_decoupled: bool = True, input_aware_theta: bool = True):
        super().__init__()
        self.theta = Theta(d_model, n_head, input_aware=input_aware_theta)

        mu_shape = [n_head] if head_decoupled else [1]
        init_mu = mu_val * torch.ones(mu_shape)

        self.adaptive_mu = adaptive_mu
        if self.adaptive_mu:
            self.mu = nn.Parameter(init_mu, requires_grad=True)
        else:
            self.register_buffer('mu', init_mu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_crt = self.theta(x)
        x_prv = F.pad(x_crt, (0, 0, 1, 0))[:, :-1, :]
        x = x_prv * self.mu + x_crt * (1 - self.mu)
        return x.transpose(-2, -1)
