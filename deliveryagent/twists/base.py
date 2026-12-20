"""Plug-in interface for twists.

A twist can change the problem in three ways:
  * the transition model: apply() edits a proposed Move (its cost, the cells it
    passes through, where it lands) or forbids it by returning False;
  * the state: a twist with has_extra=True owns one slot of the state's `extra`
    tuple (init_extra / update_extra);
  * the clock: `period` > 1 asks the problem to keep the time phase t mod period
    in the state (the problem uses the lcm of all periods).

`static=True` means apply() looks only at the move and the phase, never at the
delivered set or the extra slots, so the problem can cache the result per
(cell, phase). `min_cost_factor` is the smallest factor the twist can multiply a
cell-entry cost by; heuristics use it to stay admissible.
"""


class Move:
    __slots__ = ("action", "frm", "to", "cells", "landing", "cost", "t", "drift_cost", "drifted")

    def __init__(self, action, frm, to, cost, t):
        self.action, self.frm, self.to, self.t = action, frm, to, t
        self.cells = [to]              # cells entered, in order (a stop in here is delivered)
        self.landing = to              # where the agent ends the move
        self.cost = cost
        self.drift_cost = 0.0
        self.drifted = False

    def copy(self):
        m = Move(self.action, self.frm, self.to, self.cost, self.t)
        m.cells, m.landing = list(self.cells), self.landing
        m.drift_cost, m.drifted = self.drift_cost, self.drifted
        return m


class Twist:
    name = "base"
    period = 1
    static = True
    has_extra = False
    min_cost_factor = 1.0

    def bind(self, world):
        self.world = world
        return self

    def apply(self, move, state=None, problem=None):
        return True

    def init_extra(self, problem):
        return None

    def update_extra(self, value, move, new_mask, problem):
        """Return the new slot value, or None to forbid the move."""
        return value

    def describe(self):
        return self.name
