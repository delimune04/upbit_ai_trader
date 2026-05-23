from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriftResult:
    """Outcome of a distribution-drift check between reference and live data."""

    drifted: bool
    statistic: float
    threshold: float
    method: str = "psi"
    feature: str = ""


class DriftMonitor:
    """Population Stability Index monitor for input/feature distribution drift."""

    def __init__(self, threshold: float = 0.2, bins: int = 10) -> None:
        self.threshold = threshold
        self.bins = bins

    def psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """Return the PSI between a reference and current 1-D sample."""

        reference = np.asarray(reference, dtype=float)
        reference = reference[np.isfinite(reference)]
        current = np.asarray(current, dtype=float)
        current = current[np.isfinite(current)]
        if reference.size == 0 or current.size == 0:
            return 0.0

        quantiles = np.linspace(0, 1, self.bins + 1)
        edges = np.unique(np.quantile(reference, quantiles))
        if edges.size < 2:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf

        ref_pct = np.histogram(reference, bins=edges)[0] / reference.size
        cur_pct = np.histogram(current, bins=edges)[0] / current.size
        eps = 1e-6
        ref_pct = np.clip(ref_pct, eps, None)
        cur_pct = np.clip(cur_pct, eps, None)
        return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    def evaluate(
        self, reference: np.ndarray, current: np.ndarray, feature: str = ""
    ) -> DriftResult:
        """Compute PSI and flag drift when it exceeds the configured threshold."""

        statistic = self.psi(reference, current)
        return DriftResult(
            drifted=statistic >= self.threshold,
            statistic=statistic,
            threshold=self.threshold,
            method="psi",
            feature=feature,
        )
