"""Shared context for every task: config, instance, project settings, planner.

The OEL code (package `deliveryagent`, copied unchanged from the OEL repo) is the
core. Everything here calls its two public functions:

    plan(start, goals) -> Route   (A* with our TRM heuristic, twists included)
    cost(a, b)         -> float   (cheapest travel cost from cell a to cell b)

`Context` loads config.json, runs the instructor's generator for the OEL city
and the project extension, applies viva overrides and builds the planner.
"""
import copy
import os
import random
import hashlib

import numpy as np

from deliveryagent.api import Planner, build_world
from deliveryagent.instance import ROOT, TERRAINS, load_config, load_instance
import oel_instance

ZONES = ("north", "south", "east", "west", "centre")


def seeded_rng(members, *parts):
    """Deterministic RNG from the sorted CMS IDs plus a label (same idea as the OEL)."""
    key = "|".join(sorted(cms for _, cms in members)) + "|" + "|".join(str(p) for p in parts)
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


class RiskPlanner(Planner):
    """The OEL planner with every cell-entry cost multiplied by a factor >= 1.

    Task 3.3: factor(cell) = 1 + lambda * P(delay | evidence of the cell's zone).
    Multiplying World.cost before any problem is built keeps the OEL heuristic
    admissible, because it reads its lower bounds from the same (scaled) map.
    """

    def __init__(self, inst, multiplier=None, **kw):
        super().__init__(inst, **kw)
        if multiplier is not None:
            mult = np.asarray(multiplier, dtype=float)
            assert mult.shape == self.world.cost.shape and np.all(mult[np.isfinite(mult)] >= 1.0)
            self.world.cost = self.world.cost * mult
            self.world.min_terrain_cost = float(self.world.cost[np.isfinite(self.world.cost)].min())
        self._route_cache = {}

    def leg(self, a, b, phase=0):
        """Route from a to b (cached). Returns the OEL Route object."""
        a, b = tuple(a), tuple(b)
        key = (a, b, phase)
        r = self._route_cache.get(key)
        if r is None:
            r = self.plan(a, [b], phase=phase)
            self._route_cache[key] = r
            self._cost_cache[key] = r.cost if a != b else 0.0
        return r


class WeightedCost:
    """Risk-weighted cost of the OEL route: sum of step cost x factor of the cell entered.
    Used by the CSP travel rule (d) in C2, where hundreds of pairs are checked per slot
    (cheaper than one risk-aware A* per pair; it is an upper bound of the risk-aware optimum)."""

    def __init__(self, ctx, multiplier):
        self.ctx, self.mult = ctx, multiplier
        self._c = {}

    def cost(self, a, b):
        k = (a, b)
        v = self._c.get(k)
        if v is None:
            v = self._c[k] = 0.0 if a == b else float(sum(c * self.mult[cell] for cell, c in self.ctx.leg_profile(a, b)))
        return v


class Context:
    def __init__(self, config_path=None, sets=None):
        self.cfg = load_config(config_path, sets)
        self.inst = load_instance(self.cfg)                       # OEL city + OEL overrides
        self.members = self.inst.members
        self.stamp = self.inst.stamp
        cms = [c for _, c in self.members]
        raw_ext = oel_instance.make_project_extension(cms)
        raw_oel = self.inst.raw
        pc = self.cfg["project"]
        self.ext = copy.deepcopy(raw_ext)
        self.ext["adversary"] = raw_oel["adversary"]
        self.ext["adversary_search_depth"] = raw_oel["adversary_search_depth"]
        self.ext["slip_probability"] = raw_oel["slip_probability"]
        for k, v in pc.get("overrides", {}).items():
            if k.startswith("_"):
                continue
            if k not in self.ext:
                raise ValueError(f"unknown project override {k}; known: {sorted(self.ext)}")
            self.ext[k] = v
        if len(self.ext["vehicle_capabilities"]) != self.ext["fleet_size"]:   # fleet size changed at viva
            caps = self.ext["vehicle_capabilities"]
            self.ext["vehicle_capabilities"] = [caps[i % len(caps)] for i in range(self.ext["fleet_size"])]
        self.pc = pc
        self.grid = self.inst.grid
        self.n = self.inst.n
        self.depot = tuple(pc["depot"]) if pc.get("depot") else tuple(self.inst.start)
        self.planner = RiskPlanner(self.inst)
        self.third = (self.cfg["twists"].get("third_twist") or {}).get("name")
        self.addresses = self._make_addresses(pc["n_addresses"])
        self._slot_budget = None

    # ------------------------------------------------------------ city
    def free_cells(self):
        return [tuple(map(int, p)) for p in np.argwhere(self.grid >= 0)]

    def _make_addresses(self, k):
        """Customer addresses: the OEL stops first, then seeded free cells reachable from the depot."""
        rng = seeded_rng(self.members, "addresses")
        addr = [tuple(s) for s in self.inst.stops]
        cand = [c for c in self.free_cells() if c != self.depot and c not in addr]
        order = rng.permutation(len(cand))
        for i in order:
            if len(addr) >= k:
                break
            c = cand[i]
            if oel_instance.reachable(self.grid.tolist(), self.depot, [c]):
                addr.append(c)
        return addr

    def zone_of(self, cell):
        r, c = cell
        m = (self.n - 1) / 2.0
        dr, dc = r - m, c - m
        if max(abs(dr), abs(dc)) <= self.n * 0.17:
            return "centre"
        if abs(dr) >= abs(dc):
            return "north" if dr < 0 else "south"
        return "west" if dc < 0 else "east"

    def zone_map(self):
        z = np.empty(self.grid.shape, dtype=object)
        for r in range(self.n):
            for c in range(self.n):
                z[r, c] = self.zone_of((r, c))
        return z

    def terrain_name(self, cell):
        t = self.grid[cell]
        return "blocked" if t < 0 else TERRAINS[t]

    # ------------------------------------------------------------ costs
    def cost(self, a, b):
        return float(self.planner.cost(a, b))

    @property
    def slot_budget(self):
        """Travel budget of one time slot, in cost units (ours: factor x the longest depot round
        trip, so every address can be served alone in one slot)."""
        if self._slot_budget is None:
            if self.pc.get("slot_budget"):
                self._slot_budget = float(self.pc["slot_budget"])
            else:
                rt = [self.cost(self.depot, a) + self.cost(a, self.depot) for a in self.addresses]
                self._slot_budget = round(float(max(rt)) * self.pc["slot_budget_factor"], 1)
        return self._slot_budget

    def risk_planner(self, multiplier):
        return RiskPlanner(self.inst, multiplier=multiplier)

    def leg_profile(self, a, b):
        """[(cell entered, step cost)] along the OEL planner's route a -> b (cached)."""
        cache = self.__dict__.setdefault("_profiles", {})
        key = (tuple(a), tuple(b))
        prof = cache.get(key)
        if prof is None:
            from deliveryagent.world import DeliveryProblem
            r = self.planner.leg(a, b)
            prob = DeliveryProblem(self.planner.world, a, [b])
            s = prob.initial()
            prof = []
            for act in r.actions:
                s, c = prob.step(s, act)
                prof.append((self.planner.world.cell(s[0]), c))
            cache[key] = prof
        return prof

    def weighted_cost(self, multiplier):
        return WeightedCost(self, multiplier)

    def describe(self):
        e = self.ext
        lines = [self.stamp,
                 f"Instance {self.inst.instance_id}: {self.n}x{self.n}, depot {self.depot}, "
                 f"terrain {self.inst.terrain_cost}, twists {self.inst.twists} + third: {self.third}",
                 f"Rival {e['adversary']} depth {e['adversary_search_depth']}, slip {e['slip_probability']}",
                 f"Fleet {e['fleet_size']} x capacity {e['vehicle_capacity']}, caps {e['vehicle_capabilities']}",
                 f"Parcels/day {e['parcels_per_day']}, stress {e['stress_test_parcels']}, horizon {e['horizon_slots']} "
                 f"slots, window {e['time_window_width_slots']}, charging bays {e['charging_bays']}, "
                 f"depot docks {self.pc['depot_docks']} (ours)",
                 f"BN extra causes {e['bn_extra_causes']}, lambda {e['risk_lambda']}, disruptions {e['disruptions']}",
                 f"{len(self.addresses)} addresses, slot budget {self.slot_budget} cost units"]
        return "\n".join(lines)


def results_dir(*parts):
    p = os.path.join(ROOT, "results", *parts)
    os.makedirs(p, exist_ok=True)
    return p


def py_rng(seed):
    return random.Random(seed)
