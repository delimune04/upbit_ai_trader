from __future__ import annotations

import importlib.util

import pytest

torch_available = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not torch_available, reason="torch not installed")
def test_transformer_forward_shapes() -> None:
    import torch

    from core.models.transformer_predictor import TransformerDirectionPredictor

    model = TransformerDirectionPredictor(n_features=32, seq_len=120)
    mu, log_var = model(torch.zeros(4, 120, 32))

    assert mu.shape == (4,)
    assert log_var.shape == (4,)
    assert torch.isfinite(log_var).all()
