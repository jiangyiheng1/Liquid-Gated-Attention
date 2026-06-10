import math
import torch
import torch.nn as nn
from .ada_lerp import AdaLerp


class TemporalMixer(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            max_len: int,
            causal: bool = False,
            scan: bool = False,
            temporal_mixer_type: str = 'liquid',
            use_output_gate: bool = True,
            norm_gate: bool = True,
            adaptive_mu: bool = True,

            # 🌟 接收上层传来的 mu_val
            mu_val: float = 0.5,

            head_decoupled: bool = True,
            input_aware_theta: bool = True,
            time_aware_gate: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.scale_factor = 1.0 / math.sqrt(d_model)
        self.causal = causal

        self.time_aware_gate = time_aware_gate

        self.temporal_mixer_type = temporal_mixer_type
        self.use_output_gate = use_output_gate
        self.norm_gate = norm_gate

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.merge_heads = nn.Linear(d_model, d_model)

        if self.temporal_mixer_type == 'liquid':
            self.lerp = AdaLerp(
                d_model=d_model,
                n_head=n_head,
                adaptive_mu=adaptive_mu,
                mu_val=mu_val,
                head_decoupled=head_decoupled,
                input_aware_theta=input_aware_theta
            )

        if self.use_output_gate:
            self.o_gate = nn.Sequential(
                nn.Linear(self.d_head, self.d_head),
                nn.Sigmoid()
            )

        if self.causal:
            mask = torch.tril(torch.ones(max_len, max_len))
            self.register_buffer("causal_mask", mask)
        self.scan = scan

    def forward(self, x: torch.Tensor, delta_t: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv_proj_split(x)

        if key_padding_mask is not None:
            valid_mask = (~key_padding_mask).to(x.dtype)
            valid_mask = valid_mask.unsqueeze(1).unsqueeze(-1)
            k = k * valid_mask
            v = v * valid_mask

        if self.temporal_mixer_type == 'liquid':
            q_coef, k_coef, v_coef = self.qkv_coef(x, delta_t)
            q, k, v = q_coef * q, k_coef * k, v_coef * v

        if self.causal:
            if self.scan:
                y = self._forward_w_causal_scan(q, k, v)
            else:
                mask = self.causal_mask[:n, :n].unsqueeze(0).unsqueeze(0)
                y = self._forward_w_causal_mask(q, k, v, mask)
        else:
            y = self._forward_wo_causal_mask(q, k, v)

        if self.use_output_gate:
            o_gate_val = self.o_gate(x.view(b, n, self.n_head, -1)).transpose(1, 2)
            y = o_gate_val * y

        y = y.transpose(1, 2).reshape(b, n, -1)
        y = self.merge_heads(y)

        return y

    @staticmethod
    def _forward_wo_causal_mask(q, k, v):
        kv_cache = k.transpose(-2, -1) @ v
        return q @ kv_cache

    @staticmethod
    def _forward_w_causal_mask(q, k, v, mask):
        p_attn = (q @ k.transpose(-2, -1)) * mask
        return p_attn @ v

    @staticmethod
    def _forward_w_causal_scan(q, k, v):
        kv_states = k.unsqueeze(-1) @ v.unsqueeze(-2)
        kv_cumsum = kv_states.cumsum(dim=2)
        return (q.unsqueeze(-2) @ kv_cumsum).squeeze(-2)

    def qkv_proj_split(self, x):
        b, n, _ = x.shape
        qkv = self.qkv_proj(x).view(b, n, self.n_head, -1).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        k = k * self.scale_factor
        return q, k, v

    def qkv_coef(self, x, delta_t):
        x_lerp = self.lerp(x)
        if self.time_aware_gate:
            f_pre_act = delta_t * x_lerp
        else:
            f_pre_act = x_lerp

        if self.norm_gate:
            norm_term = f_pre_act.sum(dim=-1, keepdim=True) + 1e-5
            f_pre_act = f_pre_act / norm_term

        f_pre_act_cumsum = f_pre_act.cumsum(dim=-1)
        exp_cumsum = torch.exp(f_pre_act_cumsum)

        q_coef = 1.0 / exp_cumsum.unsqueeze(-1)
        k_coef = 1.0 - torch.exp(- f_pre_act).unsqueeze(-1)
        v_coef = exp_cumsum.unsqueeze(-1)

        return q_coef, k_coef, v_coef
