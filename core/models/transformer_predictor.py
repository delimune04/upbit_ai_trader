from __future__ import annotations

from pathlib import Path

import numpy as np

from core.models.base_model import BaseModel, Prediction

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - exercised only in minimal deployments
    torch = None
    nn = None


class TransformerDirectionPredictor(nn.Module if nn else object):
    """Heteroscedastic Transformer that predicts future return mean and variance."""

    def __init__(
        self,
        n_features: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        seq_len: int = 120,
        horizon: int = 15,
        dropout: float = 0.2,
    ) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required for TransformerDirectionPredictor")
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)
        self.head_mu = nn.Linear(d_model, 1)
        self.head_log_var = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mu, log_var)` for input shaped `(batch, time, features)`."""

        h = self.input_proj(x) + self.pos_enc[:, : x.size(1)]
        h = self.encoder(h)
        h_last = h[:, -1, :]
        mu = self.head_mu(h_last).squeeze(-1)
        log_var = self.head_log_var(h_last).squeeze(-1)
        log_var = torch.clamp(log_var, min=-10.0, max=2.0)
        return mu, log_var

    @staticmethod
    def gaussian_nll_loss(
        mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Gaussian negative log-likelihood for mean and learned variance."""

        var = torch.exp(log_var)
        return 0.5 * (log_var + (target - mu) ** 2 / var).mean()


class TransformerInferenceWrapper(BaseModel):
    """TorchScript-backed production inference wrapper."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        horizon_minutes: int = 15,
        sequence_length: int = 120,
        feature_count: int = 32,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for TransformerInferenceWrapper")
        self.device = device
        self.model_path = Path(model_path)
        self.net = torch.jit.load(str(self.model_path), map_location=device).eval()
        self.version = self._extract_version(self.model_path)
        self.horizon_minutes = horizon_minutes
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self._healthy = True

    @torch.inference_mode() if torch else (lambda fn: fn)
    def predict(self, features: np.ndarray) -> Prediction:
        """Run a single prediction and mark the model unhealthy on bad outputs."""

        try:
            if features.shape[-2:] != (self.sequence_length, self.feature_count):
                raise ValueError(
                    f"expected features shape (*, {self.sequence_length}, {self.feature_count}), "
                    f"got {features.shape}"
                )
            if not np.isfinite(features).all():
                raise ValueError("features contain NaN or Inf")

            x = (
                torch.from_numpy(features.astype(np.float32, copy=False))
                .unsqueeze(0)
                .to(self.device)
            )
            mu, log_var = self.net(x)
            sigma = torch.exp(0.5 * log_var).item()
            mu_val = mu.item()
            if not np.isfinite([sigma, mu_val]).all():
                raise ValueError("model produced NaN or Inf")

            confidence = float(torch.sigmoid(torch.tensor(0.5 / (sigma + 1e-6) - 1.0)))
            direction = float(np.tanh(mu_val * 50.0))
            return Prediction(
                direction=direction,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                expected_return=float(mu_val),
                expected_vol=float(max(sigma, 0.0)),
                horizon_minutes=self.horizon_minutes,
                model_version=self.version,
            )
        except Exception:
            self._healthy = False
            raise

    def warmup(self) -> None:
        """Run several dummy passes to remove cold-start overhead."""

        dummy = np.zeros((self.sequence_length, self.feature_count), dtype=np.float32)
        for _ in range(3):
            self.predict(dummy)

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    @staticmethod
    def _extract_version(model_path: Path) -> str:
        return model_path.stem


def script_and_save(model: TransformerDirectionPredictor, output_path: str | Path) -> Path:
    """Save a production TorchScript artifact without serializing a Python object."""

    if torch is None:
        raise RuntimeError("PyTorch is required to script the model")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(model.eval())
    scripted.save(str(output))
    return output
