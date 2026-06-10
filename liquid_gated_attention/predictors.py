import torch
import torch.nn as nn

class Predictor(nn.Module):
    def __init__(self, task: str, n_classes: int, d_model: int):
        super().__init__()
        self.task = task
        if task in [
            '2d_spiral_interpolation_and_extrapolation',
            'per_time_point_regression'
        ]:
            self.predictor = nn.Linear(d_model, n_classes)
        elif task == 'long_term_time_series_extrinsic_regression':
            self.predictor = nn.Linear(d_model, n_classes, bias=True)
        elif task in ['long_term_time_series_classification',
                      'per_time_point_classification']:
            self.predictor = nn.Linear(d_model, n_classes, bias=False)
        elif task in ['physionet_interpolation', 'physionet_extrapolation']:
            self.predictor = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, n_classes)
            )
        elif task in ['ushcn_interpolation', 'ushcn_extrapolation']:
            self.predictor = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, n_classes)
            )
        else:
            raise NotImplementedError(f"Task '{task}' is not supported in Predictor.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task in [
            'long_term_time_series_classification',
            'long_term_time_series_extrinsic_regression'
        ]:
            x = x.mean(dim=1)
        return self.predictor(x)
