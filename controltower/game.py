"""Task 1: rival agent, Minimax and Alpha-Beta (from scratch).

The game is played in a w x w window (w = 7) of the city around our vehicle.
  * Our vehicle (MAX) and the rival (MIN) move in turns, vehicle first.
  * Vehicle moves N/S/E/W with the OEL transition model (terrain cost, wind drift,
    third twist) or waits (costs the cheapest terrain cost). It cannot enter the
    rival's cell or leave the window.
  * Rival moves N/S/E/W; it must keep moving (waits only when boxed in). Rival types:
        blocker      cannot enter the vehicle's cell; it wins by blocking until the fuel runs out
                     (it may stand on any road cell but not on the goal cell, the customer's door)
        chaser       wins by moving onto the vehicle's cell
        interceptor  like chaser, and also wins by reaching the goal cell first
  * Terminal: vehicle on goal -> WIN; fuel < 0 or caught -> LOSS; turn limit -> DRAW.
  * Fuel at the start = fuel_factor x OEL plan cost from start to goal (rival ignored).
Our evaluation (vehicle's view), features computed in `features()`:
  f1 progress   -D(v, goal) / D0      D = OEL relaxed (TRM) distance to the goal
  f2 rival      min(BFS(v, r), 6) / 6 distance to the rival inside the window
  f3 fuel       (fuel - D(v, goal)) / D0   fuel margin after the cheapest finish
  f4 ahead      1 if the rival is closer to the goal than we are (it can block), else 0
  f5 mobility   legal vehicle moves / 5
  eval = w . f   (weights tuned by experiment, see experiments/exp_rival.py)
Slip: after the vehicle picks a move, with probability p it slips to a random
perpendicular move (or stays if that is illegal) and then replans from the new cell.
"""
import math
import time
from collections import deque

import numpy as np

from deliveryagent.heuristics import relaxed_distances
from deliveryagent.world import DeliveryProblem

WIN, LOSS = 1e4, -1e4
DEFAULT_WEIGHTS = (10.0, 2.0, 4.0, -3.0, 1.0)
FEATURES = ("progress", "rival_distance", "fuel_margin", "rival_ahead", "mobility")
PERP = {"N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S")}
DIRS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def tuned_weights():
    """Weights chosen by experiments/exp_rival.py (results/tuned_weights.json), if present."""
    import json
    import os
    from deliveryagent.instance import ROOT
    p = os.path.join(ROOT, "results", "tuned_weights.json")
    if os.path.exists(p):
        with open(p) as f:
            return tuple(json.load(f)["weights"])
    return None


class Game:
    def __init__(self, ctx, vstart, rstart, goal, rival_type=None, fuel=None, weights=None,
                 window=None, max_turns=None, phase0=0, world=None):
        self.ctx = ctx
        rc = ctx.pc["rival"]
        self.w = window or rc["window"]
        self.max_turns = max_turns or rc["max_turns"]
        self.rival_type = rival_type or ctx.ext["adversary"]
        self.weights = tuple(weights or rc.get("weights") or tuned_weights() or DEFAULT_WEIGHTS)
        self.world = world or ctx.planner.world
        W = self.world
        h = self.w // 2
        n = ctx.n
        r0 = min(max(vstart[0] - h, 0), n - self.w)
        c0 = min(max(vstart[1] - h, 0), n - self.w)
        self.r0, self.c0 = r0, c0
        self.cells = [(r, c) for r in range(r0, r0 + self.w) for c in range(c0, c0 + self.w) if W.free((r, c))]
        self.inside = set(self.cells)
        self.vstart, self.rstart = tuple(vstart), tuple(rstart)
        self.goal = tuple(goal)
        assert self.vstart in self.inside and self.rstart in self.inside and self.goal in self.inside
        self.prob = DeliveryProblem(W, self.vstart, [self.goal])
        self.D = relaxed_distances(W, self.goal)
        self.D0 = max(float(self.D[W.idx(self.vstart)]), 1.0)
        self.idle = float(W.min_terrain_cost)
        self.bfs = {c: self._bfs(c) for c in self.cells}
        if fuel is None:
            route = ctx.planner.plan(self.vstart, [self.goal], phase=phase0)
            fuel = rc["fuel_factor"] * (route.cost if route.solved else self.D0 * 2)
        self.fuel0 = float(fuel)
        self.phase0 = phase0
        self.nodes = 0

    # ------------------------------------------------------------ geometry
    def _bfs(self, src):
        d = {src: 0}
        q = deque([src])
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS.values():
                nb = (r + dr, c + dc)
                if nb in self.inside and nb not in d:
                    d[nb] = d[(r, c)] + 1
                    q.append(nb)
        return d

    def dist(self, a, b):
        return self.bfs[a].get(b, 99)

    def dgoal(self, cell):
        return float(self.D[self.world.idx(cell)])

    # ------------------------------------------------------------ moves
    def initial(self):
        return (self.vstart, self.rstart, self.fuel0, 0)         # (vehicle, rival, fuel, ply)

    def vehicle_moves(self, s):
        v, r, fuel, ply = s
        phase = (self.phase0 + ply // 2) % self.world.period
        out = []
        for mv in self.prob._static_moves(self.world.idx(v), phase):
            if mv.landing not in self.inside or r in mv.cells:
                continue
            out.append((mv.action, mv.landing, mv.cost))
        out.append(("wait", v, self.idle))
        return out

    def rival_moves(self, s):
        v, r, fuel, ply = s
        out = []
        for a, (dr, dc) in DIRS.items():
            nb = (r[0] + dr, r[1] + dc)
            if nb not in self.inside:
                continue
            if nb == v and self.rival_type == "blocker":
                continue
            if nb == self.goal and self.rival_type != "interceptor":
                continue                      # the customer's doorstep cannot be occupied
            out.append((a, nb))
        return out or [("wait", r)]       # the rival must keep moving (it cannot park on the road)

    def result(self, s, move, who):
        v, r, fuel, ply = s
        if who == "vehicle":
            a, land, c = move
            return (land, r, fuel - c, ply + 1)
        return (v, move[1], fuel, ply + 1)

    def terminal(self, s):
        """Returns +1 win, -1 loss, 0 draw, None if not terminal."""
        v, r, fuel, ply = s
        if v == self.goal:
            return 1
        if fuel < 0:
            return -1
        if self.rival_type in ("chaser", "interceptor") and v == r:
            return -1
        if self.rival_type == "interceptor" and r == self.goal:
            return -1
        if ply >= 2 * self.max_turns:
            return 0
        return None

    # ------------------------------------------------------------ evaluation
    def features(self, s):
        v, r, fuel, ply = s
        dv = self.dgoal(v)
        return np.array([
            -dv / self.D0,
            min(self.dist(v, r), 6) / 6.0,
            (fuel - dv) / self.D0,
            1.0 if self.dist(r, self.goal) < self.dist(v, self.goal) else 0.0,
            len(self.vehicle_moves(s)) / 5.0,
        ])

    def evaluate(self, s):
        t = self.terminal(s)
        if t is not None:
            v, r, fuel, ply = s
            return WIN + fuel - ply if t == 1 else (LOSS + ply if t == -1 else 0.0)
        return float(np.dot(self.weights, self.features(s)))

    # ------------------------------------------------------------ search
    def children(self, s, maximizing, order=False):
        if maximizing:
            kids = [(m, self.result(s, m, "vehicle")) for m in self.vehicle_moves(s)]
            if order:
                kids.sort(key=lambda mk: self.dgoal(mk[1][0]))
        else:
            kids = [(m, self.result(s, m, "rival")) for m in self.rival_moves(s)]
            if order:
                kids.sort(key=lambda mk: self.dist(mk[1][1], mk[1][0]))
        return kids

    def minimax(self, s, depth, maximizing):
        self.nodes += 1
        if depth == 0 or self.terminal(s) is not None:
            return self.evaluate(s), None
        best_move = None
        if maximizing:
            best = -math.inf
            for m, c in self.children(s, True):
                val, _ = self.minimax(c, depth - 1, False)
                if val > best:
                    best, best_move = val, m
        else:
            best = math.inf
            for m, c in self.children(s, False):
                val, _ = self.minimax(c, depth - 1, True)
                if val < best:
                    best, best_move = val, m
        return best, best_move

    def alphabeta(self, s, depth, maximizing, alpha=-math.inf, beta=math.inf, order=True):
        self.nodes += 1
        if depth == 0 or self.terminal(s) is not None:
            return self.evaluate(s), None
        best_move = None
        if maximizing:
            best = -math.inf
            for m, c in self.children(s, True, order):
                val, _ = self.alphabeta(c, depth - 1, False, alpha, beta, order)
                if val > best:
                    best, best_move = val, m
                alpha = max(alpha, best)
                if alpha >= beta:
                    break                     # beta cut-off
        else:
            best = math.inf
            for m, c in self.children(s, False, order):
                val, _ = self.alphabeta(c, depth - 1, True, alpha, beta, order)
                if val < best:
                    best, best_move = val, m
                beta = min(beta, best)
                if alpha >= beta:
                    break                     # alpha cut-off
        return best, best_move

    def search(self, s, depth, maximizing, method="alphabeta"):
        self.nodes = 0
        if method == "minimax":
            val, m = self.minimax(s, depth, maximizing)
        else:
            val, m = self.alphabeta(s, depth, maximizing)
        return val, m, self.nodes

    # ------------------------------------------------------------ slip
    def apply_slip(self, s, move, rng, p):
        """With probability p the vehicle slips to a perpendicular direction."""
        if move[0] == "wait" or rng.random() >= p:
            return move, False
        side = PERP[move[0]][int(rng.integers(2))]
        for m in self.vehicle_moves(s):
            if m[0] == side:
                return m, True
        v = s[0]
        return ("wait", v, self.idle), True


def play(game, vehicle_depth=None, rival_depth=None, slip=None, seed=0, method="alphabeta", record=False):
    """Play one game. Returns a dict with outcome, turns, replans, nodes, trace."""
    ctx = game.ctx
    vd = vehicle_depth or ctx.pc["rival"]["vehicle_depth"]
    rd = rival_depth or ctx.ext["adversary_search_depth"]
    p = ctx.ext["slip_probability"] if slip is None else slip
    rng = np.random.default_rng(seed)
    s = game.initial()
    trace = [s] if record else None
    moves_log = []
    slips = replans = vnodes = rnodes = 0
    t0 = time.perf_counter()
    while game.terminal(s) is None:
        _, move, n = game.search(s, vd, True, method)
        vnodes += n
        planned = move
        move, slipped = game.apply_slip(s, move, rng, p)
        if record:
            moves_log.append({"turn": s[3] // 2 + 1, "planned": planned, "done": move, "slipped": bool(slipped)})
        if slipped:
            slips += 1
            replans += 1          # the plan was made for another cell: search again from the new one
        s = game.result(s, move, "vehicle")
        if record:
            trace.append(s)
        if game.terminal(s) is not None:
            break
        _, rmove, n = game.search(s, rd, False, method)
        rnodes += n
        s = game.result(s, rmove, "rival")
        if record:
            trace.append(s)
    t = game.terminal(s)
    return {"outcome": {1: "win", 0: "draw", -1: "loss"}[t], "turns": s[3] // 2 + s[3] % 2,
            "slips": slips, "replans": replans, "vehicle_nodes": vnodes, "rival_nodes": rnodes,
            "fuel_left": s[2], "runtime": time.perf_counter() - t0, "trace": trace,
            "moves": moves_log}


def random_setup(ctx, rng, min_goal_dist=4):
    """A seeded game start: vehicle on a random free cell, goal = the window cell closest
    (OEL relaxed distance) to a random customer address, rival somewhere in between."""
    W = ctx.planner.world
    free = ctx.free_cells()
    w = ctx.pc["rival"]["window"]
    for _ in range(500):
        v = free[int(rng.integers(len(free)))]
        g0 = Game.__new__(Game)
        h = w // 2
        r0 = min(max(v[0] - h, 0), ctx.n - w)
        c0 = min(max(v[1] - h, 0), ctx.n - w)
        cells = [(r, c) for r in range(r0, r0 + w) for c in range(c0, c0 + w) if W.free((r, c))]
        g0.inside = set(cells)
        reach = Game._bfs(g0, v)
        far = [c for c, d in reach.items() if d >= min_goal_dist]
        if not far:
            continue
        target = ctx.addresses[int(rng.integers(len(ctx.addresses)))]
        D = relaxed_distances(W, target)
        goal = min(far, key=lambda c: (D[W.idx(c)], c))
        mid = [c for c, d in reach.items() if 2 <= d and c != goal]
        if not mid:
            continue
        rival = mid[int(rng.integers(len(mid)))]
        return v, rival, goal
    raise RuntimeError("no game setup found")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(centre - half, 0.0), min(centre + half, 1.0)
