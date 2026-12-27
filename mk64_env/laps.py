from __future__ import annotations

from typing import Any


class LapTimer:
    """Record lap times from the info dicts. The lap count goes from -1 to 0 at the first line crossing (docs/ram_map.md)."""

    def __init__(self, info: dict[str, Any]):
        self.lap = info["lap"]
        self.start = info["timer"]
        self.times: list[float] = []

    def update(self, info: dict[str, Any]) -> None:
        if info["lap"] > self.lap:
            if info["lap"] >= 1:
                self.times.append(info["timer"] - self.start)
                self.start = info["timer"]
            self.lap = info["lap"]
