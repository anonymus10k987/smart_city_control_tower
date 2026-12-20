"""Public entry points, kept stable for the semester project.

    from deliveryagent.api import Planner
    P = Planner.from_config()           # reads config.json + the instance at run time
    route = P.plan((12, 10), [(11, 5), (6, 3)])
    P.cost((12, 10), (11, 5))

plan(start, goals) -> Route(cells, actions, cost, ...) visiting every goal,
cost(a, b)         -> travel cost of the cheapest path from cell a to cell b
                      (A* with our heuristic, twists included, cached).
"""
from dataclasses import dataclass, field

from . import heuristics, search
from .instance import load_config, load_instance
from .twists import build_twists, twist_factory
from .world import DeliveryProblem, World


@dataclass
class Route:
    cells: list
    actions: list
    cost: float
    expanded: int
    algorithm: str
    solved: bool = True
    states: list = field(default_factory=list)


ALGORITHMS = {
    "bfs": search.bfs, "ucs": search.ucs, "dls": search.dls, "ids": search.ids,
    "greedy": search.greedy, "astar": search.astar,
}


def build_world(inst, grid=None):
    trans, fog = build_twists(inst)
    W = World(inst.grid if grid is None else grid, inst.cost_lut(), trans, inst.terrain_cost)
    return W, fog


def build_problem(inst, start=None, stops=None, phase=0):
    W, fog = build_world(inst)
    P = DeliveryProblem(W, start or inst.start, stops if stops is not None else inst.stops, start_phase=phase)
    return P, fog


class Planner:
    def __init__(self, inst, algorithm="astar", heuristic="trm"):
        self.inst = inst
        self.world, self.fog = build_world(inst)
        self.algorithm, self.heuristic = algorithm, heuristic
        self._cost_cache = {}
        self.twists = twist_factory(inst)

    @classmethod
    def from_config(cls, path=None, **kw):
        return cls(load_instance(load_config(path)), **kw)

    def plan(self, start, goals, phase=0, algorithm=None, heuristic=None, **limits):
        P = DeliveryProblem(self.world, start, goals, start_phase=phase)
        heuristics.attach(P, heuristic or self.heuristic)
        alg = ALGORITHMS[algorithm or self.algorithm]
        res = alg(P, **limits)
        cells = P.path_cells(P.initial(), res.actions) if res.solved else []
        return Route(cells, res.actions, res.cost, res.expanded, res.algorithm, res.solved, res.states)

    def cost(self, a, b, phase=0):
        a, b = tuple(a), tuple(b)
        key = (a, b, phase)
        if key not in self._cost_cache:
            self._cost_cache[key] = 0.0 if a == b else self.plan(a, [b], phase=phase).cost
        return self._cost_cache[key]


def plan(start, goals, **kw):
    return Planner.from_config().plan(start, goals, **kw)


def cost(a, b, **kw):
    return Planner.from_config().cost(a, b, **kw)
