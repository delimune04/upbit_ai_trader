from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.models.transformer_predictor import TransformerDirectionPredictor, script_and_save

try:
    import mlflow
    import torch
except ImportError:  # pragma: no cover
    mlflow = None
    torch = None


@dataclass(frozen=True)
class TrainerConfig:
    """Training hyperparameters for the Transformer predictor."""

    model: dict[str, object]
    lr: float = 1e-4
    weight_decay: float = 1e-2
    epochs: int = 50
    patience: int = 10
    seed: int = 42
    output_path: Path = Path("models/challenger.pt")


class TransformerTrainer:
    """Training-only wrapper; production inference loads only TorchScript artifacts."""

    def __init__(self, config: TrainerConfig) -> None:
        if torch is None or mlflow is None:
            raise RuntimeError("torch and mlflow are required for TransformerTrainer")
        self.cfg = config
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TransformerDirectionPredictor(**config.model).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.device.type == "cuda")

    def train(self, train_loader, val_loader) -> dict[str, object]:
        """Train with MLflow metrics, early stopping and TorchScript checkpointing."""

        with mlflow.start_run() as run:
            mlflow.log_params(
                {
                    "lr": self.cfg.lr,
                    "weight_decay": self.cfg.weight_decay,
                    "epochs": self.cfg.epochs,
                    "patience": self.cfg.patience,
                    **{f"model_{k}": v for k, v in self.cfg.model.items()},
                }
            )
            best_val = float("inf")
            patience_counter = 0
            best_path = self.cfg.output_path

            for epoch in range(self.cfg.epochs):
                train_loss = self._train_epoch(train_loader)
                val_loss, val_metrics = self._validate(val_loader)
                self.scheduler.step()

                mlflow.log_metrics(
                    {"train_loss": train_loss, "val_loss": val_loss, **val_metrics},
                    step=epoch,
                )

                if val_loss < best_val:
                    best_val = val_loss
                    patience_counter = 0
                    best_path = script_and_save(self.model, self.cfg.output_path)
                    mlflow.log_artifact(str(best_path))
                else:
                    patience_counter += 1
                    if patience_counter >= self.cfg.patience:
                        break

            return {
                "run_id": run.info.run_id,
                "best_val_loss": best_val,
                "artifact_path": str(best_path),
            }

    def _train_epoch(self, loader) -> float:
        self.model.train()
        total = 0.0
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=self.device.type == "cuda"):
                mu, log_var = self.model(x)
                loss = TransformerDirectionPredictor.gaussian_nll_loss(mu, log_var, y)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += float(loss.item())
        return total / max(len(loader), 1)

    def _validate(self, loader) -> tuple[float, dict[str, float]]:
        self.model.eval()
        losses: list[float] = []
        hit_count = 0
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                mu, log_var = self.model(x)
                losses.append(
                    float(TransformerDirectionPredictor.gaussian_nll_loss(mu, log_var, y).item())
                )
                hit_count += int(((mu * y) > 0).sum().item())
                total += int(y.size(0))
        return float(np.mean(losses)), {"hit_rate": hit_count / max(total, 1)}
