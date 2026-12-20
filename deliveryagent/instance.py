"""Loading the group instance at run time.

The instance is never hard-coded: we call make_instance() from the instructor's
oel_instance.py with the CMS IDs in config.json, then apply any viva overrides.
"""
import copy
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import oel_instance  # noqa: E402  (instructor's generator, unmodified)

TERRAINS = oel_instance.TERRAINS            # ["road", "grass", "mud", "ford"]
BLOCKED = -1


@dataclass
class Instance:
    instance_id: str
    grid: np.ndarray                       # int8 terrain id per cell, -1 = blocked
    terrain_cost: dict                     # terrain name -> cost
    start: tuple
    stops: list                            # list of (r, c)
    twists: list                           # names of the two assigned twists
    members: list                          # [(name, cms), ...]
    config: dict
    raw: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.grid.shape[0]

    @property
    def stamp(self):
        return oel_instance.stamp(self.members)

    def cost_lut(self):
        """Lookup table terrain id -> cost (index 0..3)."""
        return np.array([self.terrain_cost[t] for t in TERRAINS], dtype=float)


def load_config(path=None, sets=None):
    path = path or os.path.join(ROOT, "config.json")
    with open(path) as f:
        cfg = json.load(f)
    for item in sets or []:                # --set twists.fog_partial_observability.radius=3
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = json.loads(val)
    return cfg


def stamp_of(cfg):
    return oel_instance.stamp([tuple(m) for m in cfg["members"]])


def load_instance(cfg):
    members = [tuple(m) for m in cfg["members"]]
    raw, grid = oel_instance.make_instance([cms for _, cms in members])
    grid = np.array(grid, dtype=np.int8)
    inst = Instance(instance_id=raw["instance_id"], grid=grid,
                    terrain_cost=dict(raw["terrain_cost"]), start=tuple(raw["start"]),
                    stops=[tuple(s) for s in raw["delivery_stops"]], twists=list(raw["twists"]),
                    members=members, config=cfg, raw=copy.deepcopy(raw))
    apply_overrides(inst, cfg.get("overrides", {}))
    return inst


def apply_overrides(inst, ov):
    """Viva changes. Every override is validated so a typo fails loudly."""
    if "terrain_cost" in ov:
        for k, v in ov["terrain_cost"].items():
            if k not in TERRAINS:
                raise ValueError(f"unknown terrain {k}")
            inst.terrain_cost[k] = int(v)
    for r, c in ov.get("blocked", []):
        inst.grid[r, c] = BLOCKED
    for r, c in ov.get("unblocked", []):
        if inst.grid[r, c] == BLOCKED:
            inst.grid[r, c] = 0             # becomes road
    for key, val in ov.get("terrain", {}).items():   # {"r,c": "mud"}
        r, c = map(int, key.split(","))
        inst.grid[r, c] = TERRAINS.index(val)
    if "start" in ov:
        inst.start = tuple(ov["start"])
    if "delivery_stops" in ov:
        inst.stops = [tuple(s) for s in ov["delivery_stops"]]
    if "twists" in ov:
        inst.twists = list(ov["twists"])
    for cell in [inst.start] + inst.stops:
        if inst.grid[cell] == BLOCKED:
            raise ValueError(f"cell {cell} is blocked; unblock it in overrides")
    if not oel_instance.reachable(inst.grid.tolist(), inst.start, inst.stops):
        raise ValueError("after overrides some stop is unreachable from the start")


# ---------------------------------------------------------------- Part A.1
def cost_map_vectorised(grid, lut):
    """Cost of entering each cell, np.inf where blocked. One fancy-indexing op."""
    cost = lut[np.clip(grid, 0, None)]
    return np.where(grid == BLOCKED, np.inf, cost)


def cost_map_loop(grid, lut):
    """Same result with a plain Python double loop (baseline for the speed test)."""
    n, m = grid.shape
    out = [[0.0] * m for _ in range(n)]
    g = grid.tolist()
    for r in range(n):
        for c in range(m):
            t = g[r][c]
            out[r][c] = float("inf") if t == BLOCKED else float(lut[t])
    return np.array(out)


def time_cost_maps(grid, lut, repeats=200):
    """Median wall time (s) of both versions."""
    res = {}
    for name, fn in (("vectorised", cost_map_vectorised), ("loop", cost_map_loop)):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(grid, lut)
            ts.append(time.perf_counter() - t0)
        res[name] = float(np.median(ts))
    return res
