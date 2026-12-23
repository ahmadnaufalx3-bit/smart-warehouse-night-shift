"""Modul lingkungan gudang (grid berbobot, rintangan, titik awal & tujuan)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

Coord = Tuple[int, int]  # (row, col)


@dataclass(frozen=True)
class ItemTarget:
    item_id: str
    name: str
    pos: Coord
    deadline_sisa: float  # jam (0..24)
    sensitivitas: float   # skala 0..10 (kerapuhan/berat)


class WarehouseEnv:
    """Representasi denah gudang berbasis grid 2D dengan 4 arah gerak."""

    DIRECTIONS: Tuple[Coord, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, grid: List[List[int]], start: Coord, items: List[ItemTarget], name: str = ""):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if self.rows else 0
        self.start = start
        self.items = items
        self.name = name

        if self.rows < 15 or self.cols < 15:
            raise ValueError(f"Ukuran grid minimal 15x15, saat ini {self.rows}x{self.cols}.")

        positive_costs = [cell for row in grid for cell in row if cell > 0]
        if len(set(positive_costs)) < 3:
            raise ValueError("Grid harus memiliki minimal 3 tingkat biaya positif.")

        self.min_step_cost: int = min(positive_costs)

        if not self.is_walkable(self.start):
            raise ValueError(f"Titik awal {self.start} berada di rintangan atau di luar grid.")
        for item in self.items:
            if not self.is_walkable(item.pos):
                raise ValueError(f"Item {item.item_id} di {item.pos} berada di rintangan atau di luar grid.")

    def in_bounds(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_walkable(self, pos: Coord) -> bool:
        if not self.in_bounds(pos):
            return False
        return self.grid[pos[0]][pos[1]] > 0

    def step_cost(self, pos: Coord) -> int:
        return self.grid[pos[0]][pos[1]]

    def neighbors(self, pos: Coord) -> List[Coord]:
        r, c = pos
        result: List[Coord] = []
        for dr, dc in self.DIRECTIONS:
            nxt = (r + dr, c + dc)
            if self.is_walkable(nxt):
                result.append(nxt)
        return result

    @classmethod
    def from_json(cls, path: str | Path) -> Tuple["WarehouseEnv", dict]:
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as f:
            config = json.load(f)

        grid = config["grid"]
        start = tuple(config["start"]["pos"])
        items = [
            ItemTarget(
                item_id=entry["id"],
                name=entry["name"],
                pos=tuple(entry["pos"]),
                deadline_sisa=float(entry["deadline_sisa"]),
                sensitivitas=float(entry["sensitivitas"]),
            )
            for entry in config["items"]
        ]
        env = cls(grid=grid, start=start, items=items, name=config.get("warehouse_name", "Smart Warehouse"))
        return env, config
