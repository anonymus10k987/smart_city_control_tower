"""Candidate third twists (the group proposes one; the instructor approves it).

All three are implemented as plug-ins and are OFF by default. To switch one on,
set twists.third_twist.name in config.json (or run_all.py --third tidal_fords).
Each changes the state space or the cost function. None makes entering a cell
cheaper than w(v) = terrain cost x smallest wind factor (heavy_van can remove a
drift cell, but every cell still entered costs at least w), so every heuristic
in heuristics.py stays admissible.
"""
from .base import Twist


class TidalFords(Twist):
    """Ford cells flood at high tide. The tide follows its own cycle (period),
    and during the high-tide phases no move may enter a ford cell (including a
    drift into one). Shares the time phase with the wind, so the planner must
    time its river crossings against both cycles."""
    name = "tidal_fords"
    static = True

    def __init__(self, period=6, high_tide_phases=(3, 4, 5)):
        self.period = int(period)
        self.high = set(int(p) for p in high_tide_phases)

    def bind(self, world):
        super().bind(world)
        from ..instance import TERRAINS
        self.ford = TERRAINS.index("ford")
        return self

    def apply(self, move, state=None, problem=None):
        if move.t % self.period in self.high:
            for cell in move.cells:
                if self.world.terrain_at(cell) == self.ford:
                    return False
        return True

    def describe(self):
        return f"tidal fords: period {self.period}, flooded in phases {sorted(self.high)}"


class HeavyVan(Twist):
    """The van is heavy while it carries many parcels: every move costs
    x (1 + load_alpha * (parcels_left - 1)), and wind can only push the van when
    it carries at most drift_max_load parcels. Delivery order now changes both
    the cost and the drift behaviour."""
    name = "heavy_van"
    static = False

    def __init__(self, load_alpha=0.10, drift_max_load=1):
        self.alpha = float(load_alpha)
        self.drift_max_load = int(drift_max_load)

    def apply(self, move, state=None, problem=None):
        left = problem.n_stops - bin(state[1]).count("1")
        if move.drifted and left > self.drift_max_load:
            move.cells.pop()
            move.landing = move.to
            move.cost -= move.drift_cost
            move.drift_cost, move.drifted = 0.0, False
        move.cost *= 1.0 + self.alpha * max(left - 1, 0)
        return True

    def describe(self):
        return f"heavy van: cost x(1+{self.alpha}(load-1)), drift only when load <= {self.drift_max_load}"


class PriorityDeadline(Twist):
    """One parcel is urgent: it must be delivered within deadline_steps moves.
    The state keeps the number of steps used while it is undelivered."""
    name = "priority_deadline"
    static = False
    has_extra = True

    def __init__(self, stop_index=0, deadline_steps=15):
        self.idx = int(stop_index)
        self.deadline = int(deadline_steps)

    def init_extra(self, problem):
        return -1 if problem.start_mask >> self.idx & 1 else 0

    def update_extra(self, value, move, new_mask, problem):
        if value == -1 or new_mask >> self.idx & 1:
            return -1                      # delivered: slot collapses
        value += 1
        return None if value >= self.deadline else value

    def describe(self):
        return f"priority stop #{self.idx} within {self.deadline} steps"


OPTIONS = {"tidal_fords": TidalFords, "heavy_van": HeavyVan, "priority_deadline": PriorityDeadline}
