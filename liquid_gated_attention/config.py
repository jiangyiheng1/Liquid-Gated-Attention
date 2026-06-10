from dataclasses import dataclass



@dataclass
class LFormerConfig:
    task: str
    n_features: int
    seq_len: int
    n_classes: int
    lr: float = 0.001

    d_model: int = 64
    n_heads: int = 4
    depth: int = 2
    causal: bool = False
    scan: bool = False
    multiple_of: int = 16

    norm_pos: str = 'pre_norm'
    norm_type: str = 'layer_norm'

    temporal_mixer_type: str = 'liquid'
    channel_mixer_type: str = 'swiglu'

    input_aware_theta: bool = True
    adaptive_mu: bool = True
    mu_val: float = 0.5
    head_decoupled: bool = True
    norm_gate: bool = True
    use_output_gate: bool = True
    time_aware_gate: bool = True

    add_explicit_pe: bool = False
