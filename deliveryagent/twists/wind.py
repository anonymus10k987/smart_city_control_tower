"""Twist: wind drift (assigned by the generator).

The wind blows in a direction that follows a repeating schedule, one entry per
time step (config: twists.wind_drift.schedule, e.g. E,E,S,S). For a move:
  * with the wind (tailwind):      cost x tailwind_factor  (cheaper)
  * against the wind (headwind):   cost x headwind_factor  (dearer)
  * across the wind (crosswind):   cost x crosswind_factor, and if the cell
    entered is exposed terrain (drift_terrains, e.g. grass and ford) the agent
    is pushed one more cell downwind, if that cell is free. The drift cell is
    entered too (a stop there is delivered) and costs its terrain cost x
    tailwind_factor.

Effect on the search problem: the state must hold the time phase (the wind
depends on it), costs depend on direction and time, and some moves land two
cells away, so the transition model itself changes.
"""
from .base import Twist

DIRS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


class WindDrift(Twist):
    name = "wind_drift"
    static = True

    def __init__(self, schedule, headwind_factor=1.5, tailwind_factor=0.75,
                 crosswind_factor=1.0, drift_terrains=("grass", "ford")):
        for w in schedule:
            if w not in DIRS:
                raise ValueError(f"wind direction must be one of N,S,E,W, got {w}")
        self.schedule = list(schedule)
        self.period = len(self.schedule)
        self.head, self.tail, self.cross = float(headwind_factor), float(tailwind_factor), float(crosswind_factor)
        self.drift_terrains = list(drift_terrains)
        self.min_cost_factor = min(self.head, self.tail, self.cross)

    def bind(self, world):
        super().bind(world)
        from ..instance import TERRAINS
        self.drift_ids = {TERRAINS.index(t) for t in self.drift_terrains}
        return self

    def wind_at(self, t):
        return self.schedule[t % self.period]

    def apply(self, move, state=None, problem=None):
        w = self.wind_at(move.t)
        if move.action == w:
            move.cost *= self.tail
        elif move.action == OPPOSITE[w]:
            move.cost *= self.head
        else:
            move.cost *= self.cross
            W = self.world
            if W.terrain_at(move.to) in self.drift_ids:
                dr, dc = DIRS[w]
                d = (move.to[0] + dr, move.to[1] + dc)
                if W.free(d):
                    dcost = W.cost[d] * self.tail
                    move.cells.append(d)
                    move.landing = d
                    move.cost += dcost
                    move.drift_cost, move.drifted = dcost, True
        return True

    def describe(self):
        return (f"wind schedule {''.join(self.schedule)} (period {self.period}), head x{self.head}, "
                f"tail x{self.tail}, cross x{self.cross}, drift on {', '.join(self.drift_terrains)}")
