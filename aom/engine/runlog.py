"""JSON-lines run log: every event and snapshot, one object per line.

A snapshot line lists only the flights whose view changed since the previous
snapshot (the first lists all of them). Replaying the lines in order rebuilds
every tick exactly, and a 300-flight day stays a few megabytes instead of
about a hundred.

Keys are sorted and line endings are always ``\\n``, so two runs with the same
seed produce byte-identical files on any machine.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import TracebackType
from typing import IO

from aom.model.entities import Event


def to_plain(value: object) -> object:
    """Turn records and read-only mappings back into dicts and lists. O(n)."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        return [to_plain(v) for v in value]
    return value


class RunLog:
    """Writes the log to a file."""

    def __init__(self, path: str | Path) -> None:
        """Open ``path`` for writing, creating parent folders."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = target.open("w", encoding="utf-8", newline="\n")
        self._last: dict[str, object] = {}

    def event(self, event: Event) -> None:
        """Record one processed event. O(size of its payload)."""
        self._write(
            {
                "kind": "event",
                "time": event.time,
                "type": event.type.value,
                "subject": event.subject,
                "detail": event.detail,
                "payload": event.payload,
                "seq": event.seq,
            }
        )

    def snapshot(self, snapshot: object) -> None:
        """Record one tick's snapshot, with only the flights that changed. O(f + modules)."""
        record = to_plain(snapshot)
        assert isinstance(record, dict)
        changed = []
        for view in record.pop("flights", []):
            if self._last.get(view["flight_id"]) != view:
                self._last[view["flight_id"]] = view
                changed.append(view)
        self._write({"kind": "snapshot", "flights_changed": changed, **record})

    def close(self) -> None:
        """Flush and close the file. O(1)."""
        self._file.close()

    def __enter__(self) -> RunLog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _write(self, record: dict[str, object]) -> None:
        line = json.dumps(to_plain(record), sort_keys=True, separators=(",", ":"))
        self._file.write(line + "\n")
