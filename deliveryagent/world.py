"""The grid world and the delivery search problem.

State = (cell, mask, phase, extra)
  cell   index r*n + c of the agent
  mask   bit i set when stop i is delivered
  phase  time step modulo the clock period the twists need (wind schedule ...)
  extra  tuple of slots owned by twists with has_extra=True
Goal: every bit of mask set. Actions: N, S, E, W.
"""
from math import gcd

import numpy as np

from .instance import BLOCKED, cost_map_vectorised
from .twists.base import Move

ACTIONS = (("N", -1, 0), ("S", 1, 0), ("E", 0, 1), ("W", 0, -1))


class World:
    def __init__(self, grid, lut, twists=(), terrain_cost=None):
        self.grid = np.asarray(grid)
        self.n = self.grid.shape[0]
        self.lut = np.asarray(lut, dtype=float)
        self.cost = cost_map_vectorised(self.grid, self.lut)     # Part A.1
        self._g = self.grid.tolist()
        self.terrain_cost = terrain_cost
        self.twists = [t.bind(self) for t in twists]
        self.static_twists = [t for t in self.twists if t.static]
        self.dynamic_twists = [t for t in self.twists if not t.static]
        self.extra_twists = [t for t in self.twists if t.has_extra]
        p = 1
        for t in self.twists:
            p = p * t.period // gcd(p, t.period)
        self.period = p
        self.min_cost_factor = 1.0
        for t in self.twists:
            self.min_cost_factor *= t.min_cost_factor
        free = self.grid != BLOCKED
        self.min_terrain_cost = float(self.cost[free].min())

    def free(self, cell):
        r, c = cell
        return 0 <= r < self.n and 0 <= c < self.n and self._g[r][c] != BLOCKED

    def terrain_at(self, cell):
        return self._g[cell[0]][cell[1]]

    def idx(self, cell):
        return cell[0] * self.n + cell[1]

    def cell(self, idx):
        return divmod(idx, self.n)

    def lower_bound_cost_map(self):
        """Cheapest possible cost of entering each cell under any twist (for heuristics)."""
        return self.cost * self.min_cost_factor


class DeliveryProblem:
    def __init__(self, world, start, stops, start_mask=0, start_phase=0, start_extra=None):
        self.world = world
        self.start = tuple(start)
        self.stops = [tuple(s) for s in stops]
        self.n_stops = len(self.stops)
        self.full = (1 << self.n_stops) - 1
        n = world.n
        self.stop_bit = [0] * (n * n)
        for i, s in enumerate(self.stops):
            self.stop_bit[world.idx(s)] |= 1 << i
        self.start_mask = start_mask | self.stop_bit[world.idx(self.start)]
        self.start_phase = start_phase % world.period
        if start_extra is None:
            start_extra = tuple(t.init_extra(self) for t in world.extra_twists)
        self.start_extra = tuple(start_extra)
        self._cache = {}
        self.h = lambda s: 0.0           # set by heuristics.attach()

    # ------------------------------------------------------------------
    def initial(self):
        return (self.world.idx(self.start), self.start_mask, self.start_phase, self.start_extra)

    def is_goal(self, s):
        return s[1] == self.full

    def _static_moves(self, idx, phase):
        key = idx * self.world.period + phase
        moves = self._cache.get(key)
        if moves is None:
            W = self.world
            r, c = W.cell(idx)
            moves = []
            for a, dr, dc in ACTIONS:
                to = (r + dr, c + dc)
                if not W.free(to):
                    continue
                mv = Move(a, (r, c), to, float(W.cost[to]), phase)
                if all(t.apply(mv) for t in W.static_twists):
                    moves.append(mv)
            self._cache[key] = moves
        return moves

    def successors(self, s):
        """Yield (action, next_state, step_cost)."""
        idx, mask, phase, extra = s
        W = self.world
        nphase = (phase + 1) % W.period
        bits = self.stop_bit
        for mv in self._static_moves(idx, phase):
            if W.dynamic_twists:
                mv = mv.copy()
                if not all(t.apply(mv, s, self) for t in W.dynamic_twists):
                    continue
            nmask = mask
            for cell in mv.cells:
                nmask |= bits[cell[0] * W.n + cell[1]]
            if W.extra_twists:
                new_extra = []
                for t, v in zip(W.extra_twists, extra):
                    nv = t.update_extra(v, mv, nmask, self)
                    if nv is None:
                        break
                    new_extra.append(nv)
                else:
                    yield mv.action, (W.idx(mv.landing), nmask, nphase, tuple(new_extra)), mv.cost
                continue
            yield mv.action, (W.idx(mv.landing), nmask, nphase, extra), mv.cost

    def step(self, s, action):
        for a, s2, c in self.successors(s):
            if a == action:
                return s2, c
        raise ValueError(f"action {action} not applicable in {s}")

    def path_cells(self, s0, actions):
        """Every cell visited by executing actions from s0 (drift cells included)."""
        W = self.world
        cells = [W.cell(s0[0])]
        s = s0
        for a in actions:
            for mv in self._static_moves(s[0], s[2]):
                if mv.action == a:
                    if W.dynamic_twists:
                        mv = mv.copy()
                        for t in W.dynamic_twists:
                            t.apply(mv, s, self)
                    cells.extend(mv.cells)
                    break
            s, _ = self.step(s, a)
        return cells

    def describe_state(self, s):
        r, c = self.world.cell(s[0])
        return f"pos=({r},{c}) delivered={bin(s[1])[2:].zfill(self.n_stops)[::-1]} phase={s[2]} extra={s[3]}"
