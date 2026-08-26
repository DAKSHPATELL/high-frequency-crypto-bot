"""On-disk response cache.

With a 25-requests/day budget, caching is not an optimisation -- it is what
makes iterative work possible at all. Frames are stored as CSV (no pyarrow
dependency) beside a JSON sidecar holding the fetch timestamp.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd


class DataFrameCache:
    """TTL cache mapping request parameters to an OHLCV frame."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def key(**params: object) -> str:
        """Stable hash of the request parameters, minus any secret."""
        safe = {k: v for k, v in sorted(params.items()) if k != "apikey"}
        blob = json.dumps(safe, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.csv", self.root / f"{key}.meta.json"

    def get(self, key: str, ttl: float) -> pd.DataFrame | None:
        """Return the cached frame if it exists and is younger than ``ttl``."""
        csv_path, meta_path = self._paths(key)
        if not csv_path.is_file() or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            age = time.time() - float(meta["fetched_at"])
        except (OSError, ValueError, KeyError):
            return None
        if age > ttl:
            return None
        try:
            frame = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        except (OSError, ValueError):
            return None
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize("UTC")
        frame.index.name = "timestamp"
        return frame

    def put(self, key: str, frame: pd.DataFrame, meta: dict | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        csv_path, meta_path = self._paths(key)
        frame.to_csv(csv_path)
        payload = {"fetched_at": time.time(), "rows": int(len(frame))}
        payload.update(meta or {})
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def clear(self) -> int:
        """Delete every cached frame. Returns how many entries were removed."""
        if not self.root.is_dir():
            return 0
        removed = 0
        for csv_path in self.root.glob("*.csv"):
            meta_path = csv_path.with_suffix("").with_suffix(".meta.json")
            csv_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            removed += 1
        return removed
