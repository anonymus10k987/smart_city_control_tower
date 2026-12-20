"""Search algorithms, written from scratch.

Every algorithm takes a problem with initial(), is_goal(s), successors(s)
(yielding (action, next_state, cost)) and, for the informed ones, h(s).
Each returns a SearchResult with the plan and the statistics used in the
report: nodes expanded/generated, peak number of nodes held in memory
(frontier + reached table, or recursion path + table for DLS/IDS), runtime.

Limits (all optional): node_budget (max expansions), time_budget (seconds),
memory_limit (max nodes held at once). Hitting one returns status
"node_budget" / "time_budget" / "memory_limit" instead of a plan.
"""
import heapq
import sys
import time
from collections import deque
from dataclasses import dataclass, field

sys.setrecursionlimit(20000)          # DLS recursion goes as deep as its limit


@dataclass
class SearchResult:
    algorithm: str
    solved: bool = False
    status: str = "no_solution"
    actions: list = field(default_factory=list)
    states: list = field(default_factory=list)
    cost: float = float("inf")
    expanded: int = 0
    generated: int = 0
    max_stored: int = 0
    runtime: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def depth(self):
        return len(self.actions)


class _Limits:
    def __init__(self, node_budget, time_budget, memory_limit):
        self.node_budget = node_budget or float("inf")
        self.time_budget = time_budget or float("inf")
        self.memory_limit = memory_limit or float("inf")
        self.t0 = time.perf_counter()

    def check(self, expanded, stored):
        if stored > self.memory_limit:
            return "memory_limit"
        if expanded > self.node_budget:
            return "node_budget"
        if expanded & 1023 == 0 and time.perf_counter() - self.t0 > self.time_budget:
            return "time_budget"
        return None


def _rebuild(parents, goal):
    """Follow parent links back from the goal: parents[s] = (prev_state, action, cost)."""
    actions, states, cost = [], [goal], 0.0
    s = goal
    while parents[s] is not None:
        prev, a, c = parents[s]
        actions.append(a)
        states.append(prev)
        cost += c
        s = prev
    return actions[::-1], states[::-1], cost


def _finish(res, t0):
    res.runtime = time.perf_counter() - t0
    return res


# ------------------------------------------------------------------ BFS
def bfs(problem, node_budget=None, time_budget=None, memory_limit=None):
    """Breadth-first graph search, goal test when a node is generated.
    Optimal in number of steps, not in cost."""
    t0 = time.perf_counter()
    lim = _Limits(node_budget, time_budget, memory_limit)
    res = SearchResult("BFS")
    s0 = problem.initial()
    parents = {s0: None}
    if problem.is_goal(s0):
        res.solved, res.status, res.states, res.cost = True, "ok", [s0], 0.0
        return _finish(res, t0)
    frontier = deque([s0])
    while frontier:
        s = frontier.popleft()
        res.expanded += 1
        for a, s2, c in problem.successors(s):
            res.generated += 1
            if s2 not in parents:
                parents[s2] = (s, a, c)
                if problem.is_goal(s2):
                    res.actions, res.states, res.cost = _rebuild(parents, s2)
                    res.solved, res.status = True, "ok"
                    res.max_stored = max(res.max_stored, len(frontier) + len(parents))
                    return _finish(res, t0)
                frontier.append(s2)
        stored = len(frontier) + len(parents)
        res.max_stored = max(res.max_stored, stored)
        stop = lim.check(res.expanded, stored)
        if stop:
            res.status = stop
            return _finish(res, t0)
    return _finish(res, t0)


# ------------------------------------------------------- best-first family
def _best_first(problem, name, priority, node_budget, time_budget, memory_limit):
    """Shared best-first graph search. priority(g, h) -> key to minimise.
    Uses lazy deletion: a stale heap entry is skipped when popped."""
    t0 = time.perf_counter()
    lim = _Limits(node_budget, time_budget, memory_limit)
    res = SearchResult(name)
    h = problem.h
    s0 = problem.initial()
    best_g = {s0: 0.0}
    parents = {s0: None}
    counter = 0                                 # FIFO tie-break, keeps heap entries comparable
    h0 = h(s0)
    frontier = [(priority(0.0, h0), h0, counter, 0.0, s0)]
    closed = set()
    while frontier:
        _, _, _, g, s = heapq.heappop(frontier)
        if s in closed or g > best_g[s]:
            continue                            # stale entry
        if problem.is_goal(s):
            res.actions, res.states, res.cost = _rebuild(parents, s)
            res.solved, res.status = True, "ok"
            return _finish(res, t0)
        closed.add(s)
        res.expanded += 1
        for a, s2, c in problem.successors(s):
            res.generated += 1
            g2 = g + c
            if s2 not in best_g or g2 < best_g[s2] - 1e-12:
                if s2 in closed and name.startswith("Greedy"):
                    continue                    # greedy never reopens
                closed.discard(s2)
                best_g[s2] = g2
                parents[s2] = (s, a, c)
                h2 = h(s2)
                counter += 1
                heapq.heappush(frontier, (priority(g2, h2), h2, counter, g2, s2))
        stored = len(frontier) + len(best_g)
        res.max_stored = max(res.max_stored, stored)
        stop = lim.check(res.expanded, stored)
        if stop:
            res.status = stop
            return _finish(res, t0)
    return _finish(res, t0)


def ucs(problem, node_budget=None, time_budget=None, memory_limit=None):
    """Uniform-cost search: expand the cheapest g first. Optimal."""
    return _best_first(problem, "UCS", lambda g, h: g, node_budget, time_budget, memory_limit)


def greedy(problem, node_budget=None, time_budget=None, memory_limit=None):
    """Greedy best-first: expand the smallest h first. Fast, not optimal."""
    return _best_first(problem, "Greedy", lambda g, h: h, node_budget, time_budget, memory_limit)


def astar(problem, weight=1.0, node_budget=None, time_budget=None, memory_limit=None):
    """A*: f = g + weight*h. Optimal for weight = 1 and an admissible h
    (with reopening, so consistency is not required for optimality)."""
    name = "A*" if weight == 1.0 else f"WA*(w={weight:g})"
    return _best_first(problem, name, lambda g, h: g + weight * h, node_budget, time_budget, memory_limit)


# ------------------------------------------------------------- DLS / IDS
class _DLS:
    """Depth-limited depth-first search.

    Cycle check on the current path always. Optionally a transposition table
    remembering the smallest depth at which each state was reached in this
    iteration (prunes revisits at equal or greater depth); `table_limit` caps
    its size so the memory use stays bounded (when full, new states are not
    added and the search falls back to path checking for them)."""

    def __init__(self, problem, limit, lim, use_table=True, table_limit=None):
        self.p, self.limit, self.lim = problem, limit, lim
        self.use_table = use_table
        self.table_limit = table_limit if table_limit is not None else float("inf")
        self.table = {}
        self.on_path = set()
        self.path_actions, self.path_states, self.path_costs = [], [], []
        self.expanded = self.generated = self.max_stored = 0
        self.cutoff = False
        self.stop = None

    def run(self, s0):
        self.path_states.append(s0)
        self.on_path.add(s0)
        return self._rec(s0, 0)

    def _rec(self, s, depth):
        if self.p.is_goal(s):
            return True
        if depth == self.limit:
            self.cutoff = True
            return False
        self.expanded += 1
        stored = len(self.path_states) + len(self.table)
        if stored > self.max_stored:
            self.max_stored = stored
        self.stop = self.lim.check(self.expanded, stored)
        if self.stop:
            return False
        for a, s2, c in self.p.successors(s):
            self.generated += 1
            if s2 in self.on_path:
                continue
            if self.use_table:
                seen = self.table.get(s2)
                if seen is not None and seen <= depth + 1:
                    continue
                if seen is not None or len(self.table) < self.table_limit:
                    self.table[s2] = depth + 1
            self.on_path.add(s2)
            self.path_states.append(s2)
            self.path_actions.append(a)
            self.path_costs.append(c)
            if self._rec(s2, depth + 1):
                return True
            if self.stop:
                return False
            self.on_path.discard(s2)
            self.path_states.pop()
            self.path_actions.pop()
            self.path_costs.pop()
        return False


def dls(problem, limit, use_table=True, table_limit=None, node_budget=None, time_budget=None,
        memory_limit=None, _lim=None, name="DLS"):
    t0 = time.perf_counter()
    lim = _lim or _Limits(node_budget, time_budget, memory_limit)
    res = SearchResult(f"{name}")
    d = _DLS(problem, limit, lim, use_table, table_limit)
    found = d.run(problem.initial())
    res.expanded, res.generated, res.max_stored = d.expanded, d.generated, d.max_stored
    res.extra["cutoff"] = d.cutoff
    res.extra["limit"] = limit
    if found:
        res.solved, res.status = True, "ok"
        res.actions, res.states = list(d.path_actions), list(d.path_states)
        res.cost = sum(d.path_costs)
    elif d.stop:
        res.status = d.stop
    else:
        res.status = "cutoff" if d.cutoff else "no_solution"
    return _finish(res, t0)


def ids(problem, max_depth=10000, use_table=True, table_limit=None, node_budget=None,
        time_budget=None, memory_limit=None):
    """Iterative deepening: DLS with limit 0, 1, 2, ... until a plan is found.
    Optimal in number of steps (like BFS), with memory linear in depth when
    use_table=False, or bounded by table_limit."""
    t0 = time.perf_counter()
    lim = _Limits(node_budget, time_budget, memory_limit)
    res = SearchResult("IDS")
    for limit in range(max_depth + 1):
        r = dls(problem, limit, use_table, table_limit, _lim=lim)
        res.expanded += r.expanded
        res.generated += r.generated
        res.max_stored = max(res.max_stored, r.max_stored)
        res.extra["iterations"] = limit + 1
        if r.solved:
            res.solved, res.status = True, "ok"
            res.actions, res.states, res.cost = r.actions, r.states, r.cost
            return _finish(res, t0)
        if r.status in ("node_budget", "time_budget", "memory_limit"):
            res.status = r.status
            return _finish(res, t0)
        if r.status == "no_solution":
            break
        # keep the budget counter global across iterations
        lim.node_budget -= r.expanded
    return _finish(res, t0)
