from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RegistryEntry:
    """Filesystem registry entry for production model discovery."""

    version: str
    path: Path
    stage: str
    metrics: dict[str, float]


class ModelRegistry:
    """Small filesystem registry used by the trader before MLflow is deployed."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.registry_dir / "index.json"

    def latest_production_path(self) -> Path | None:
        """Return the latest production model artifact path when one is registered."""

        entries = self._load_entries()
        production = [entry for entry in entries if entry.stage == "production"]
        if not production:
            return None
        return production[-1].path

    def has_new_version(self, current_version: str) -> bool:
        """Return whether the registered production version differs from current."""

        entries = self._load_entries()
        production = [entry for entry in entries if entry.stage == "production"]
        return bool(production and production[-1].version != current_version)

    def register(self, entry: RegistryEntry) -> None:
        """Append or replace a model registry entry."""

        entries = [item for item in self._load_entries() if item.version != entry.version]
        entries.append(entry)
        self.index_path.write_text(
            json.dumps(
                [
                    {
                        "version": item.version,
                        "path": str(item.path),
                        "stage": item.stage,
                        "metrics": item.metrics,
                    }
                    for item in entries
                ],
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def _load_entries(self) -> list[RegistryEntry]:
        if not self.index_path.exists():
            return []
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        return [
            RegistryEntry(
                version=item["version"],
                path=Path(item["path"]),
                stage=item["stage"],
                metrics=dict(item.get("metrics", {})),
            )
            for item in raw
        ]
