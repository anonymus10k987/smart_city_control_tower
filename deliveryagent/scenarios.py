"""Random scenarios for Part C.2, seeded from the group's CMS IDs.

Scenario i uses the same city recipe as oel_instance.make_instance (terrain
mix, obstacle density 15-30%, distinct terrain costs from 1..9, solvable by
construction) with an RNG seeded by sha256(sorted CMS IDs | "scenario" | i).
Grid size and number of stops come from config.experiments so the uninformed
algorithms stay feasible.
"""
import copy
import hashlib

import numpy as np

from .instance import TERRAINS, Instance
import oel_instance


def make_scenario(cfg, i):
    ids = sorted(m[1].strip().upper() for m in cfg["members"])
    key = "|".join(ids) + f"|scenario|{i}"
    h = hashlib.sha256(key.encode()).hexdigest()
    rng = np.random.default_rng(int(h[:16], 16))
    ex = cfg["experiments"]
    lo, hi = ex["scenario_grid_size"]
    slo, shi = ex["scenario_stops"]
    n = int(rng.integers(lo, hi + 1))
    k = int(rng.integers(slo, shi + 1))
    costs = sorted(int(x) for x in rng.choice(np.arange(1, 10), 4, replace=False))
    density = float(rng.uniform(0.15, 0.30))
    while True:
        grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
        grid[rng.random((n, n)) < density] = -1
        free = np.argwhere(grid >= 0)
        pick = free[rng.choice(len(free), 1 + k, replace=False)]
        start, stops = tuple(map(int, pick[0])), [tuple(map(int, p)) for p in pick[1:]]
        if oel_instance.reachable(grid.tolist(), start, stops):
            break
    members = [tuple(m) for m in cfg["members"]]
    base_twists = ["fog_partial_observability", "wind_drift"]
    return Instance(instance_id=f"S{i:02d}-{h[:6]}", grid=grid.astype(np.int8),
                    terrain_cost=dict(zip(TERRAINS, costs)), start=start, stops=stops,
                    twists=list(cfg.get("_instance_twists", base_twists)), members=members,
                    config=copy.deepcopy(cfg), raw={"density": density})
