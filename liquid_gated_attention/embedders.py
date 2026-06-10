import torch
import torch.nn as nn


class Embedder(nn.Module):
    def __init__(self, task: str, n_features: int, d_model: int):
        super().__init__()
        self.task = task

        if task == '2d_spiral_interpolation_and_extrapolation':
            self.embedder = nn.Linear(n_features, d_model)
        elif task == 'long_term_time_series_classification':
            self.embedder = nn.Sequential(
                nn.Linear(n_features, d_model),
                nn.ReLU()
            )
        elif task == 'per_time_point_classification':
            self.embedder = nn.Sequential(
                nn.Linear(n_features, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
            )
        elif task == 'per_time_point_regression':
            self.embedder = nn.Sequential(
                nn.Conv2d(in_channels=n_features, out_channels=12, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),

                nn.Conv2d(in_channels=12, out_channels=12, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),

                nn.Flatten(),
                nn.Linear(in_features=108, out_features=d_model),
                nn.ReLU()
            )
        elif task == 'long_term_time_series_extrinsic_regression':
            self.embedder = nn.Sequential(
                nn.Linear(n_features, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model)
            )
        elif task in ['physionet_interpolation', 'physionet_extrapolation']:
            self.embedder = nn.Sequential(
                # AdaptiveFeatureNorm(n_features),
                nn.Linear(n_features, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
            )
        elif task in ['ushcn_interpolation', 'ushcn_extrapolation']:
            self.embedder = nn.Sequential(
                nn.Linear(n_features, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model)
            )
        else:
            raise NotImplementedError(f"Task '{task}' is not supported in Embedder.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task == 'per_time_point_regression':
            b, n, c, h, w = x.shape
            x = x.view(b * n, c, h, w)
            x = self.embedder(x)
            x = x.view(b, n, -1)

        else:
            x = self.embedder(x)

        return x