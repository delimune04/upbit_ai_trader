from __future__ import annotations

from pathlib import Path

from ml_pipeline.evaluation.backtester import BacktestStats


class ReportGenerator:
    """Generate lightweight HTML backtest reports."""

    def write_html(self, stats: BacktestStats, output_path: str | Path) -> Path:
        """Write a compact HTML summary for backtest diagnostics."""

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "\n".join(
                [
                    "<html><body>",
                    "<h1>Backtest Report</h1>",
                    f"<p>Total return: {stats.total_return:.4f}</p>",
                    f"<p>Sharpe: {stats.sharpe:.4f}</p>",
                    f"<p>Max drawdown: {stats.max_drawdown:.4f}</p>",
                    f"<p>Win rate: {stats.win_rate:.4f}</p>",
                    "</body></html>",
                ]
            ),
            encoding="utf-8",
        )
        return output
