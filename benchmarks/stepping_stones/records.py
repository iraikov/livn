"""Append-only log of finished RPL records, one JSON object per line."""

import json
import os
from collections.abc import Iterable

from .rpl import RPLRecord


class RecordLog:
    """Records in a JSON lines file, appended by a single writer.

    Each append is flushed and synced, so a run stopped at any point leaves
    every finished record readable; a partly written last line is ignored on
    reading.

    Args:
        path: File of the log; created with its directory on first append.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = os.fspath(path)

    def append(self, record: RPLRecord) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="ascii") as f:
            f.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def extend(self, records: Iterable[RPLRecord]) -> None:
        for record in records:
            self.append(record)

    def read(self) -> list[RPLRecord]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="ascii") as f:
            for line in f:
                try:
                    out.append(RPLRecord.from_dict(json.loads(line)))
                except json.JSONDecodeError:
                    continue
        return out

    def keys(self) -> set[tuple[str, str, str, str, str]]:
        """Keys ``(dataset, surrogate, variant, family, target)`` already logged."""
        return {r.key for r in self.read()}
