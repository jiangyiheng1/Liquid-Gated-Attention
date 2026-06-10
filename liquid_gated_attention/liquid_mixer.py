import torch.nn as nn
from .c_mixer import ChannelMixer
from .t_mixer import TemporalMixer
from .norm import RMSNorm, ResConnect


class LiquidMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.depth = config.depth

        self.mixer = nn.ModuleList()

        for _ in range(self.depth):
            t_mixer = TemporalMixer(
                d_model=config.d_model,
                n_head=config.n_heads,
                max_len=config.seq_len,
                causal=getattr(config, 'causal', False),
                scan= getattr(config, 'scan', False),
                temporal_mixer_type=getattr(config, 'temporal_mixer_type', 'liquid'),
                use_output_gate=getattr(config, 'use_output_gate', True),
                norm_gate=getattr(config, 'norm_gate', True),
                adaptive_mu=getattr(config, 'adaptive_mu', True),

                mu_val=getattr(config, 'mu_val', 0.5),

                head_decoupled=getattr(config, 'head_decoupled', True),
                input_aware_theta=getattr(config, 'input_aware_theta', True),
                time_aware_gate=getattr(config, 'time_aware_gate', True)
            )

            c_mixer = ChannelMixer(
                d_model=config.d_model,
                channel_mixer_type=getattr(config, 'channel_mixer_type', 'swiglu'),
                multiple_of=getattr(config, 'multiple_of', 16)
            )

            layer = ResConnect(
                d_model=config.d_model,
                t_mixer=t_mixer,
                c_mixer=c_mixer,
                norm_pos=getattr(config, 'norm_pos', 'pre_norm'),
                norm_type=getattr(config, 'norm_type', 'rms_norm'))

            self.mixer.append(layer)

        if getattr(config, 'norm_type', 'rms_norm') == 'rms_norm':
            self.norm = RMSNorm(config.d_model)
        else:
            self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x, delta_t, key_padding_mask=None):
        for layer in self.mixer:
            x = layer(x, delta_t, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x
