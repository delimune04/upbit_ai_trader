from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from core.models.base_model import BaseModel, Prediction

try:
    import torch
    from torch import nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch is an optional ML dependency
    torch = None
    nn = None
    _TORCH_AVAILABLE = False

# Bound predictive log-variance so training/inference stay numerically stable.
_MIN_LOG_VAR = -8.0
_MAX_LOG_VAR = 4.0


if _TORCH_AVAILABLE:

    class _PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.pe[:, : x.size(1)]

    class TransformerDirectionPredictor(nn.Module):
        """Encoder-only Transformer with a heteroscedastic (mu, log_var) return head."""

        def __init__(
            self,
            n_features: int,
            seq_len: int,
            d_model: int = 64,
            n_heads: int = 4,
            n_layers: int = 2,
            dim_feedforward: int = 128,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.input_proj = nn.Linear(n_features, d_model)
            self.pos_encoder = _PositionalEncoding(d_model, seq_len)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, 2)

        def forward(self, x: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            h = self.input_proj(x)
            h = self.pos_encoder(h)
            h = self.encoder(h)
            pooled = self.norm(h.mean(dim=1))
            out = self.head(pooled)
            mu = out[:, 0]
            log_var = torch.clamp(out[:, 1], _MIN_LOG_VAR, _MAX_LOG_VAR)
            return mu, log_var

        @staticmethod
        def gaussian_nll_loss(
            mu: "torch.Tensor", log_var: "torch.Tensor", target: "torch.Tensor"
        ) -> "torch.Tensor":
            """Mean Gaussian negative log-likelihood for heteroscedastic regression."""

            precision = torch.exp(-log_var)
            return torch.mean(0.5 * (precision * (target - mu) ** 2 + log_var))

else:  # pragma: no cover - exercised only when torch is absent

    class TransformerDirectionPredictor:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("PyTorch is required for TransformerDirectionPredictor")


def script_and_save(model: "TransformerDirectionPredictor", output_path: str | Path) -> Path:
    """TorchScript a trained model and persist it; production loads only scripted artifacts."""

    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to script and save a model")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save(str(output_path))
    return output_path


class TransformerInferenceWrapper(BaseModel):
    """Loads a TorchScript predictor and adapts its output to a Prediction."""

    def __init__(
        self,
        model_path: str | Path,
        sequence_length: int,
        feature_count: int,
        horizon_minutes: int,
    ) -> None:
        self.model_path = Path(model_path)
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.horizon_minutes = horizon_minutes
        self.version = self.model_path.stem
        self._model = None
        self._healthy = False

    def warmup(self) -> None:
        """Load the scripted model and run a dummy forward pass to surface load errors early."""

        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for TransformerInferenceWrapper")
        self._model = torch.jit.load(str(self.model_path), map_location="cpu")
        self._model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, self.sequence_length, self.feature_count)
            mu, log_var = self._model(dummy)
        self._healthy = bool(torch.isfinite(mu).all() and torch.isfinite(log_var).all())

    def predict(self, features: np.ndarray) -> Prediction:
        if self._model is None:
            raise RuntimeError("Model not loaded; call warmup() first")
        array = np.asarray(features, dtype=np.float32)
        tensor = torch.from_numpy(array).unsqueeze(0)
        with torch.no_grad():
            mu_t, log_var_t = self._model(tensor)
        mu = float(mu_t.item())
        vol = float(math.sqrt(math.exp(min(float(log_var_t.item()), _MAX_LOG_VAR))))
        vol = max(vol, 1e-4)
        snr = abs(mu) / vol
        confidence = float(1.0 - math.exp(-snr))
        direction = float(math.tanh(mu / vol))
        return Prediction(
            direction=direction,
            confidence=confidence,
            expected_return=mu,
            expected_vol=vol,
            horizon_minutes=self.horizon_minutes,
            model_version=self.version,
        )

    @property
    def is_healthy(self) -> bool:
        return self._healthy
