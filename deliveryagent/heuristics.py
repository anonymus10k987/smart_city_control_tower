"""Heuristics for the multi-stop delivery problem.

Notation: U = undelivered stops in state s, p = agent cell,
c_lb = cheapest terrain cost x smallest twist factor (wind tailwind), so every
cell the agent enters costs at least c_lb, and cell v costs at least
w(v) = cost(v) x min_cost_factor.

Baselines (textbook style)
  manhattan_nearest   c_lb * min_{u in U} |p-u|_1
  manhattan_farthest  c_lb * max_{u in U} |p-u|_1

Our heuristic: TRM, "Terrain-aware Relaxed MST"
  D(a->b) = cheapest path cost from a to b in the RELAXED grid: same
            obstacles, entering v costs w(v), no wind direction, no drift, no
            fog. Computed exactly by one backward Dijkstra per stop.
  h_TRM(s) = min_{u in U} D(p->u)  +  MST_D(U)
  where MST_D is a minimum spanning tree over U with edge weight
  min(D(a->b), D(b->a)). Proof of admissibility and consistency is in the
  report (Section IV) and is checked numerically by check_heuristic().

Inadmissible (for Part B.4)
  sum_relaxed  sum_{u in U} D(p->u): counts shared road several times.
"""
import heapq

import numpy as np


def relaxed_distances(world, target):
    """Backward Dijkstra (from scratch): dist[v] = min cost to go from v to target
    when entering a cell x costs w(x). Returns flat array, inf if unreachable."""
    n = world.n
    w = world.lower_bound_cost_map().ravel()
    dist = np.full(n * n, np.inf)
    t = world.idx(target)
    dist[t] = 0.0
    pq = [(0.0, t)]
    done = np.zeros(n * n, dtype=bool)
    while pq:
        d, v = heapq.heappop(pq)
        if done[v]:
            continue
        done[v] = True
        r, c = divmod(v, n)
        # predecessor u of v pays w(v) to enter v
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < n and 0 <= cc < n:
                u = rr * n + cc
                if not np.isfinite(w[u]):
                    continue
                nd = d + w[v]
                if nd < dist[u]:
                    dist[u] = nd
                    heapq.heappush(pq, (nd, u))
    return dist


def mst_weight(nodes, weight):
    """Prim's algorithm on a complete graph given by weight(i, j)."""
    nodes = list(nodes)
    if len(nodes) <= 1:
        return 0.0
    in_tree = {nodes[0]}
    best = {v: weight(nodes[0], v) for v in nodes[1:]}
    total = 0.0
    while best:
        v = min(best, key=best.get)
        total += best.pop(v)
        in_tree.add(v)
        for u in best:
            wv = weight(v, u)
            if wv < best[u]:
                best[u] = wv
    return total


class HeuristicSet:
    NAMES = ("zero", "manhattan_nearest", "manhattan_farthest", "trm",
             "trm_no_mst", "trm_manhattan", "sum_relaxed")

    def __init__(self, problem):
        self.p = problem
        W = problem.world
        self.n = W.n
        self.c_lb = W.min_terrain_cost * W.min_cost_factor
        self.stops = problem.stops
        self.k = len(self.stops)
        self.sr = np.array([s[0] for s in self.stops])
        self.sc = np.array([s[1] for s in self.stops])
        self.dist = [relaxed_distances(W, s) for s in self.stops]          # k x n^2
        self.D = np.array([[self.dist[i][W.idx(self.stops[j])] for i in range(self.k)]
                           for j in range(self.k)])                         # D[j, i] = D(s_j -> s_i)
        self.Dsym = np.minimum(self.D, self.D.T)
        man = np.abs(self.sr[:, None] - self.sr[None, :]) + np.abs(self.sc[:, None] - self.sc[None, :])
        self.Msym = man * self.c_lb
        self._mst_D, self._mst_M = {}, {}

    # helpers ---------------------------------------------------------
    def _undelivered(self, mask):
        return [i for i in range(self.k) if not mask >> i & 1]

    def _mst(self, mask, which):
        cache, Wm = (self._mst_D, self.Dsym) if which == "D" else (self._mst_M, self.Msym)
        v = cache.get(mask)
        if v is None:
            v = mst_weight(self._undelivered(mask), lambda i, j: Wm[i, j])
            cache[mask] = v
        return v

    def _manh(self, cell, U):
        r, c = divmod(cell, self.n)
        return [abs(r - self.sr[i]) + abs(c - self.sc[i]) for i in U]

    # heuristics ------------------------------------------------------
    def zero(self, s):
        return 0.0

    def manhattan_nearest(self, s):
        U = self._undelivered(s[1])
        return self.c_lb * min(self._manh(s[0], U)) if U else 0.0

    def manhattan_farthest(self, s):
        U = self._undelivered(s[1])
        return self.c_lb * max(self._manh(s[0], U)) if U else 0.0

    def trm(self, s):
        U = self._undelivered(s[1])
        if not U:
            return 0.0
        return min(self.dist[i][s[0]] for i in U) + self._mst(s[1], "D")

    def trm_no_mst(self, s):                      # ablation: drop the MST term
        U = self._undelivered(s[1])
        return min(self.dist[i][s[0]] for i in U) if U else 0.0

    def trm_manhattan(self, s):                   # ablation: drop terrain/obstacle awareness
        U = self._undelivered(s[1])
        if not U:
            return 0.0
        return self.c_lb * min(self._manh(s[0], U)) + self._mst(s[1], "M")

    def sum_relaxed(self, s):                     # inadmissible on purpose
        return float(sum(self.dist[i][s[0]] for i in self._undelivered(s[1])))

    def get(self, name):
        return getattr(self, name)


def attach(problem, name, hs=None):
    """Set problem.h to heuristic `name`. Returns the HeuristicSet (reuse it)."""
    hs = hs or HeuristicSet(problem)
    problem.h = hs.get(name)
    return hs


# ------------------------------------------------------------ verification
def explore_state_space(problem, cap=2_000_000):
    """All reachable states and edges (s, s2, cost) by BFS over the state graph."""
    s0 = problem.initial()
    seen = {s0}
    order = [s0]
    edges = []
    i = 0
    while i < len(order) and len(order) < cap:
        s = order[i]
        i += 1
        if problem.is_goal(s):
            continue                       # nothing happens after the goal
        for _, s2, c in problem.successors(s):
            edges.append((s, s2, c))
            if s2 not in seen:
                seen.add(s2)
                order.append(s2)
    return order, edges


def true_cost_to_go(states, edges, problem):
    """h*(s) for every state: multi-source Dijkstra from all goal states on the
    reversed state graph."""
    rev = {}
    for s, s2, c in edges:
        rev.setdefault(s2, []).append((s, c))
    hstar = {}
    pq = []
    for s in states:
        if problem.is_goal(s):
            hstar[s] = 0.0
            pq.append((0.0, id(s), s))
    heapq.heapify(pq)
    done = set()
    while pq:
        d, _, s = heapq.heappop(pq)
        if s in done:
            continue
        done.add(s)
        for p, c in rev.get(s, ()):
            nd = d + c
            if nd < hstar.get(p, float("inf")):
                hstar[p] = nd
                heapq.heappush(pq, (nd, id(p), p))
    return hstar


def check_heuristic(h, states, edges, hstar, tol=1e-9):
    """Admissibility (h <= h*) and consistency (h(s) <= c + h(s')) on every
    reachable state / edge. Returns a dict of counts and tightness."""
    adm_viol = cons_viol = 0
    ratios = []
    worst_adm = 0.0
    for s in states:
        hs, hst = h(s), hstar.get(s, float("inf"))
        if hst == float("inf"):
            continue
        if hs > hst + tol:
            adm_viol += 1
            worst_adm = max(worst_adm, hs - hst)
        if hst > 0:
            ratios.append(hs / hst)
    worst_cons = 0.0
    for s, s2, c in edges:
        gap = h(s) - c - h(s2)
        if gap > tol:
            cons_viol += 1
            worst_cons = max(worst_cons, gap)
    return {"states": len(states), "edges": len(edges), "admissibility_violations": adm_viol,
            "worst_overestimate": worst_adm, "consistency_violations": cons_viol,
            "worst_inconsistency": worst_cons, "mean_h_over_hstar": float(np.mean(ratios)) if ratios else 1.0}
