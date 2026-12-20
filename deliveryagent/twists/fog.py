"""Twist: fog / partial observability (assigned by the generator).

The agent knows the stop locations (its delivery manifest) and its own position,
but sees terrain and obstacles only within `radius` cells (Chebyshev or
Manhattan). Everything else is unknown.

Effect on the problem:
  * State: the online agent's state also holds its knowledge map K (which
    cells it has seen). We do not search over all possible K (that would be a
    POMDP); instead the agent plans on a *belief world* built from K and
    replans when new observations invalidate its plan.
  * Cost function: an unknown cell is assumed free and costs `unknown_cost`
    ("optimistic" = cheapest terrain, "expected" = mean terrain cost of the
    cells seen so far, or a number). Unknown cells are assumed not to drift.
The realised cost of the online agent vs. the full-knowledge plan is the price
of fog, measured in experiments/exp_fog.py.
"""
import time

import numpy as np

from ..instance import BLOCKED

UNKNOWN = 4                       # terrain id used for unseen cells in the belief grid


class Fog:
    name = "fog_partial_observability"

    def __init__(self, radius=2, metric="chebyshev", unknown_cost="optimistic"):
        if int(radius) < 1:
            raise ValueError("fog radius must be >= 1 (the agent sees its neighbours)")
        self.radius, self.metric, self.unknown_cost = int(radius), metric, unknown_cost

    def visible(self, pos, n):
        r0, c0 = pos
        R = self.radius
        rr, cc = np.mgrid[max(0, r0 - R):min(n, r0 + R + 1), max(0, c0 - R):min(n, c0 + R + 1)]
        if self.metric == "manhattan":
            keep = np.abs(rr - r0) + np.abs(cc - c0) <= R
            rr, cc = rr[keep], cc[keep]
        return rr.ravel(), cc.ravel()

    def unknown_value(self, true_grid, lut, known):
        if isinstance(self.unknown_cost, (int, float)):
            return float(self.unknown_cost)
        if self.unknown_cost == "expected":
            seen = true_grid[known & (true_grid != BLOCKED)]
            return float(lut[seen].mean()) if seen.size else float(lut.mean())
        return float(lut.min())

    def describe(self):
        return f"fog radius {self.radius} ({self.metric}), unknown cells cost = {self.unknown_cost}"


def belief_grid(true_grid, known):
    g = np.where(known, true_grid, UNKNOWN).astype(np.int8)
    return g


def run_online(inst, fog, twists_factory, planner, max_steps=2000):
    """Execute the delivery under fog with replanning.

    twists_factory() -> fresh list of transition twists (wind, third twist).
    planner(problem) -> SearchResult (an algorithm with its heuristic attached).
    Returns dict with realised cost, steps, replans, nodes expanded, trajectory.
    """
    from ..world import World, DeliveryProblem
    true_grid = inst.grid
    n = true_grid.shape[0]
    lut = inst.cost_lut()
    truth = World(true_grid, lut, twists_factory(), inst.terrain_cost)
    true_prob = DeliveryProblem(truth, inst.start, inst.stops)
    known = np.zeros_like(true_grid, dtype=bool)

    def observe(cell):
        rr, cc = fog.visible(cell, n)
        newly = ~known[rr, cc]
        known[rr, cc] = True
        return set(zip(rr[newly].tolist(), cc[newly].tolist()))

    s = true_prob.initial()
    observe(inst.start)
    for st in inst.stops:              # stop cells themselves are known from the manifest
        known[st] = True
    total_cost, steps, replans, nodes, plan_time = 0.0, 0, 0, 0, 0.0
    traj = [inst.start]
    plan, plan_cells = [], []
    while not true_prob.is_goal(s) and steps < max_steps:
        if not plan:
            lut_b = np.append(lut, fog.unknown_value(true_grid, lut, known))
            bw = World(belief_grid(true_grid, known), lut_b, twists_factory(), inst.terrain_cost)
            bp = DeliveryProblem(bw, truth.cell(s[0]), inst.stops, start_mask=s[1],
                                 start_phase=s[2], start_extra=s[3])
            t0 = time.perf_counter()
            res = planner(bp)
            plan_time += time.perf_counter() - t0
            nodes += res.expanded
            replans += 1
            if not res.solved:
                break
            plan = list(res.actions)
            plan_cells = set(bp.path_cells(bp.initial(), plan))
            predicted = list(res.states[1:])
        a = plan.pop(0)
        exp_state = predicted.pop(0)
        s_new, c = true_prob.step(s, a)
        total_cost += c
        steps += 1
        traj.extend(true_prob.path_cells(s, [a])[1:])
        s = s_new
        newly = observe(truth.cell(s[0]))
        # replan if the world did not behave as predicted, or new cells touch the plan
        if s != exp_state or (newly & plan_cells):
            plan = []
    return {"solved": true_prob.is_goal(s), "cost": total_cost, "steps": steps,
            "replans": replans - 1 if replans else 0, "plans": replans, "expanded": nodes,
            "plan_time": plan_time, "trajectory": traj, "known_fraction": float(known.mean())}
