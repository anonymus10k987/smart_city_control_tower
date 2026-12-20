"""Task 2: fleet scheduling as a constraint satisfaction problem (from scratch).

Variables   X_p = (v, s) for every parcel p: vehicle v and time slot s.
Domains     all (v, s) left after the unary rules (a), (b) and (f-unary).
Rules
  (a) window      s lies in the parcel's time window [e_p, l_p]
  (b) class       class(p) is in the capabilities of v
  (c) capacity    |{p : X_p = (v, s)}| <= C  (a vehicle loads at the depot at the start of
                  each slot it works and carries that slot's parcels)
  (d) travel      the shortest tour depot -> parcels of (v, s) -> depot, with leg costs
                  cost(a, b) from the OEL planner, fits in the slot budget B (a single-address
                  tour is always allowed: with plain costs B fits every lone address; with
                  risk-aware costs a far address in a risky slot may not, and then it travels alone)
  (e) depot       at most `depot_docks` vehicles load at the depot in the same slot
  (f) twist rule  depends on the third twist (config twists.third_twist.name):
                  tidal_fords       a ford-dependent address is never served in a high-tide slot
                  heavy_van         each leg costs x (1 + 0.1 (parcels still on board - 1)) in (d)
                  priority_deadline urgent parcels must be delivered in the first slot of their window
                  null (wind_drift) hazmat parcels are never delivered to wind-exposed
                                    (grass/ford) addresses in a slot with south wind
Solvers
  backtracking with MRV (ties: most constrained by group load) + forward checking
  min-conflicts local search (with random restarts)
"""
import math
import time

import numpy as np

from .common import seeded_rng

CLASSES = ("standard", "cold_chain", "hazmat")
WIND_SLOT = ["E", "E", "S", "S"]          # slot-level wind (same schedule as the OEL wind twist)


# ======================================================================== instance
class Parcel:
    __slots__ = ("pid", "addr", "cls", "e", "l", "urgent")

    def __init__(self, pid, addr, cls, e, l, urgent=False):
        self.pid, self.addr, self.cls, self.e, self.l, self.urgent = pid, addr, cls, e, l, urgent

    def as_dict(self):
        return {"pid": self.pid, "addr": self.addr, "cls": self.cls, "window": (self.e, self.l),
                "urgent": self.urgent}


def make_parcels(ctx, n, label, start_slot=0, intake_check=True):
    """Seeded parcels for one day: address, class, time window of the given width.
    With intake_check, an order whose window can never be served under the unary rules
    (for example a ford address whose whole window is at high tide) gets a new window,
    as a shop would refuse that slot at checkout."""
    rng = seeded_rng(ctx.members, "parcels", label)
    H = ctx.ext["horizon_slots"]
    w = ctx.ext["time_window_width_slots"]
    mix = ctx.pc["class_mix"]
    allowed = ["standard"] + list(ctx.ext["special_parcel_classes"])
    probs = np.array([mix.get(c, 0.0) for c in allowed], dtype=float)
    probs /= probs.sum()
    out = []
    for i in range(n):
        a = ctx.addresses[int(rng.integers(len(ctx.addresses)))]
        cls = allowed[int(rng.choice(len(allowed), p=probs))]
        e = int(rng.integers(start_slot, H - w + 1))
        p = Parcel(i, a, cls, e, e + w - 1, urgent=bool(rng.random() < 0.1))
        if intake_check:
            chk = FleetCSP.__new__(FleetCSP)
            chk.ctx, chk.depot, chk.rule = ctx, ctx.depot, ctx.third or "wind_drift"
            chk._ford_dep = _FORD_CACHE.setdefault(id(ctx), {})
            tries = 0
            while not any(chk.unary_twist_ok(p, s) for s in range(p.e, p.l + 1)) and tries < 50:
                p.e = int(rng.integers(start_slot, H - w + 1))
                p.l = p.e + w - 1
                tries += 1
        out.append(p)
    return out


_FORD_CACHE = {}


class FleetCSP:
    def __init__(self, ctx, parcels, vehicles=None, slots=None, docks=None, budget=None, slot_planners=None):
        """slot_planners: optional {slot: planner} so rule (d) uses that slot's (risk-aware) costs (C2)."""
        self.ctx = ctx
        self.slot_planners = slot_planners
        self._cur = ctx.planner
        self.parcels = parcels
        self.P = len(parcels)
        ext = ctx.ext
        self.caps = ext["vehicle_capabilities"]
        self.vehicles = list(range(ext["fleet_size"])) if vehicles is None else list(vehicles)
        self.slots = list(range(ext["horizon_slots"])) if slots is None else list(slots)
        self.C = ext["vehicle_capacity"]
        D = ctx.pc["depot_docks"] if docks is None else docks
        self.docks = {s: (D[s] if isinstance(D, dict) else D) for s in self.slots}
        self.B = ctx.slot_budget if budget is None else budget
        self.depot = ctx.depot
        self.rule = ctx.third or "wind_drift"
        self.alpha = (ctx.cfg["twists"]["third_twist"].get("heavy_van", {}) or {}).get("load_alpha", 0.10)
        self._cost = {}
        self._ford_dep = {}
        self._tour_cache = {}
        self.domains = [self._unary_domain(p) for p in parcels]

    # ------------------------------------------------------------------ helpers
    def planner_for(self, s):
        if self.slot_planners and s in self.slot_planners:
            return self.slot_planners[s]
        return self.ctx.planner

    def cost(self, a, b):
        P = self._cur
        k = (id(P), a, b)
        v = self._cost.get(k)
        if v is None:
            v = self._cost[k] = float(P.cost(a, b))
        return v

    def high_tide(self, s):
        tf = self.ctx.cfg["twists"]["third_twist"].get("tidal_fords", {})
        period = tf.get("period", 6)
        high = set(tf.get("high_tide_phases", [3, 4, 5]))
        return s % period in high

    def ford_dependent(self, addr):
        """True if the cheapest depot round trip to addr uses a ford cell."""
        v = self._ford_dep.get(addr)
        if v is None:
            P = self.ctx.planner
            ford = 3
            cells = P.leg(self.depot, addr).cells + P.leg(addr, self.depot).cells
            v = self._ford_dep[addr] = any(self.ctx.grid[c] == ford for c in cells)
        return v

    def _unary_domain(self, p):
        dom = []
        for v in self.vehicles:
            if p.cls not in self.caps[v]:
                continue                                                   # (b)
            for s in self.slots:
                if not (p.e <= s <= p.l):
                    continue                                               # (a)
                if self.docks.get(s, 0) <= 0:
                    continue                                               # (e) depot closed
                if not self.unary_twist_ok(p, s):
                    continue                                               # (f)
                dom.append((v, s))
        return dom

    def unary_twist_ok(self, p, s):
        if self.rule == "tidal_fords":
            return not (self.high_tide(s) and self.ford_dependent(p.addr))
        if self.rule == "priority_deadline":
            return (not p.urgent) or s == p.e
        if self.rule == "wind_drift":
            if p.cls == "hazmat" and self.ctx.terrain_name(p.addr) in ("grass", "ford"):
                return WIND_SLOT[s % len(WIND_SLOT)] != "S"
            return True
        return True                                                        # heavy_van: in (d)

    # ------------------------------------------------------------------ tours (d)
    def tour_cost(self, addrs, s=None):
        """Shortest tour depot -> every address -> depot; returns (cost, order).
        Exact (Held-Karp dynamic programming) for up to 8 distinct addresses, so the
        result does not depend on the order in which parcels were assigned; cheapest
        insertion beyond that. Cached per address set."""
        self._cur = self.planner_for(s)
        key = (id(self._cur), tuple(sorted(set(addrs))))
        hit = self._tour_cache.get(key)
        if hit is not None:
            return hit
        key, ckey = key[1], key
        if len(key) <= 8:
            res = self._held_karp(key)
        else:
            order = []
            for a in key:
                order = self._insert(order, a)[1]
            res = (self.route_cost(order), order)
        self._tour_cache[ckey] = res
        return res

    def _leg(self, a, b, remaining):
        c = self.cost(a, b)
        if self.rule == "heavy_van":
            c *= 1 + self.alpha * max(remaining - 1, 0)
        return c

    def _held_karp(self, nodes):
        k = len(nodes)
        if k == 0:
            return 0.0, []
        full = (1 << k) - 1
        best = {}
        for i in range(k):
            best[(1 << i, i)] = (self._leg(self.depot, nodes[i], k), None)
        for mask in range(1, full + 1):
            visited = bin(mask).count("1")
            for j in range(k):
                if not mask >> j & 1 or (mask, j) not in best:
                    continue
                cj = best[(mask, j)][0]
                for t in range(k):
                    if mask >> t & 1:
                        continue
                    nm = mask | 1 << t
                    c = cj + self._leg(nodes[j], nodes[t], k - visited)
                    if (nm, t) not in best or c < best[(nm, t)][0]:
                        best[(nm, t)] = (c, j)
        tot, last = min((best[(full, j)][0] + self._leg(nodes[j], self.depot, 0), j) for j in range(k))
        order, mask, j = [], full, last
        while j is not None:
            order.append(nodes[j])
            pj = best[(mask, j)][1]
            mask ^= 1 << j
            j = pj
        return tot, order[::-1]

    def route_cost(self, order):
        seq = [self.depot] + list(order) + [self.depot]
        k = len(order)
        return sum(self._leg(seq[i], seq[i + 1], k - i) for i in range(len(seq) - 1))

    def _insert(self, order, a):
        best, best_order = math.inf, None
        for i in range(len(order) + 1):
            cand = order[:i] + [a] + order[i:]
            c = self.route_cost(cand)
            if c < best:
                best, best_order = c, cand
        return best, best_order

    def group_ok(self, addrs, s=None):
        if len(addrs) > self.C:
            return False                                                    # (c)
        if len(set(addrs)) <= 1:
            return True                                                     # (d) a lone stop always goes
        return self.tour_cost(addrs, s)[0] <= self.B + 1e-9                 # (d)

    # ------------------------------------------------------------------ check a full assignment
    def violations(self, assign):
        """List of (rule, detail) for a complete assignment {pid: (v, s)}."""
        out = []
        groups, active = {}, {}
        for p in self.parcels:
            vs = assign.get(p.pid)
            if vs is None:
                out.append(("unassigned", p.pid))
                continue
            v, s = vs
            if not (p.e <= s <= p.l):
                out.append(("a", p.pid))
            if p.cls not in self.caps[v]:
                out.append(("b", p.pid))
            if not self.unary_twist_ok(p, s):
                out.append(("f", p.pid))
            groups.setdefault((v, s), []).append(p)
            active.setdefault(s, set()).add(v)
        for (v, s), ps in groups.items():
            if len(ps) > self.C:
                out.append(("c", (v, s)))
            if len({p.addr for p in ps}) > 1 and self.tour_cost([p.addr for p in ps], s)[0] > self.B + 1e-9:
                out.append(("d", (v, s)))
        for s, vs in active.items():
            if len(vs) > self.docks.get(s, 0):
                out.append(("e", s))
        return out

    def tours(self, assign):
        groups = {}
        for p in self.parcels:
            if p.pid in assign:
                groups.setdefault(assign[p.pid], []).append(p)
        res = {}
        for vs, ps in groups.items():
            byaddr = {}
            for p in ps:
                byaddr.setdefault(p.addr, []).append(p)
            c, order = self.tour_cost(list(byaddr), vs[1])
            res[vs] = {"cost": c, "order": order, "parcels": [p.pid for a in order for p in byaddr[a]]}
        return res


# ======================================================================== backtracking
def backtracking(csp, time_limit=60.0, use_fc=True, use_mrv=True):
    """Recursive backtracking search with MRV and forward checking.
    Returns (assignment or None, stats)."""
    t0 = time.perf_counter()
    stats = {"assignments": 0, "backtracks": 0, "status": "solved"}
    P = csp.parcels
    pid_index = {p.pid: i for i, p in enumerate(P)}
    domains = [list(d) for d in csp.domains]
    group = {}                      # (v, s) -> list of addresses
    active = {}                     # s -> set of vehicles
    assign = {}

    def consistent(i, vs):
        v, s = vs
        g = group.get(vs, [])
        if not g and v not in active.get(s, ()) and len(active.get(s, ())) >= csp.docks[s]:
            return False                                                     # (e)
        return csp.group_ok(g + [P[i].addr], s)                              # (c), (d)

    def place(i, vs):
        group.setdefault(vs, []).append(P[i].addr)
        active.setdefault(vs[1], set()).add(vs[0])
        assign[P[i].pid] = vs

    def unplace(i, vs):
        group[vs].pop()
        if not group[vs]:
            del group[vs]
            active[vs[1]].discard(vs[0])
        del assign[P[i].pid]

    def select():
        best, bkey = None, None
        for i, p in enumerate(P):
            if p.pid in assign:
                continue
            if not use_mrv:
                return i
            key = (len(domains[i]), p.pid)                         # MRV, ties by id
            if bkey is None or key < bkey:
                best, bkey = i, key
                if key[0] <= 1:
                    break
        return best

    def order_values(i):
        # least-constraining-ish: prefer joining a group that already exists (cheap insertion)
        def score(vs):
            g = group.get(vs)
            if g:
                return (0, csp.tour_cost(g + [P[i].addr], vs[1])[0] - csp.tour_cost(g, vs[1])[0])
            return (1, vs[1], vs[0])
        return sorted(domains[i], key=score)

    def forward_check(i, vs):
        """Prune values of unassigned parcels made inconsistent by X_i = vs. Returns removals or None."""
        removed = []
        v, s = vs
        for j, q in enumerate(P):
            if q.pid in assign:
                continue
            keep = []
            for w in domains[j]:
                if w[1] == s and (w == vs or w[0] not in active.get(s, ())):
                    if not consistent(j, w):
                        removed.append((j, w))
                        continue
                keep.append(w)
            if len(keep) != len(domains[j]):
                domains[j] = keep
                if not keep:
                    return removed, False
        return removed, True

    def restore(removed):
        for j, w in removed:
            domains[j].append(w)

    def rec():
        if len(assign) == len(P):
            return True
        if time.perf_counter() - t0 > time_limit:
            stats["status"] = "time_limit"
            return False
        i = select()
        for vs in order_values(i):
            if not consistent(i, vs):
                continue
            stats["assignments"] += 1
            place(i, vs)
            saved = domains[i]
            domains[i] = [vs]
            ok = True
            removed = []
            if use_fc:
                removed, ok = forward_check(i, vs)
            if ok and rec():
                return True
            restore(removed)
            domains[i] = saved
            unplace(i, vs)
            if stats["status"] == "time_limit":
                return False
        stats["backtracks"] += 1
        return False

    if any(not d for d in domains):
        stats["status"] = "empty_domain"
        sol = None
    else:
        sol = dict(assign) if rec() else None
        if sol is None and stats["status"] == "solved":
            stats["status"] = "unsatisfiable"
    stats["runtime"] = time.perf_counter() - t0
    return sol, stats


# ======================================================================== min-conflicts
def min_conflicts(csp, max_steps=20000, restarts=5, seed=0, time_limit=120.0, walk_prob=0.05):
    """Min-conflicts local search with random restarts.

    Conflict score of giving parcel i the value (v, s), the other parcels fixed:
        over-capacity of group (v, s)            (c), in parcels
      + tour excess of group (v, s) / B           (d), as a fraction of the slot budget
      + vehicles over the dock limit in slot s    (e)
    A graded score (not just 0/1 per rule) gives the search a slope to follow on the
    plateaus that rule (e) creates. With probability walk_prob the chosen conflicted
    parcel takes a random value (random walk) to leave local minima."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    P = csp.parcels
    stats = {"assignments": 0, "steps": 0, "restarts_used": 0, "status": "not_solved", "best_conflicts": None}
    if any(not d for d in csp.domains):
        stats["status"] = "empty_domain"
        stats["runtime"] = time.perf_counter() - t0
        return None, stats
    best_assign, best_c = None, math.inf

    def group_pen(addrs, s):
        if not addrs:
            return 0.0
        over = max(len(addrs) - csp.C, 0)
        if len(set(addrs)) <= 1:
            return over
        excess = max(csp.tour_cost(addrs, s)[0] - csp.B, 0.0) / csp.B
        return over + excess

    for r in range(restarts):
        stats["restarts_used"] = r + 1
        cur = [None] * len(P)
        groups, active = {}, {}

        def add(i, vs):
            groups.setdefault(vs, []).append(i)
            d = active.setdefault(vs[1], {})
            d[vs[0]] = d.get(vs[0], 0) + 1

        def remove(i, vs):
            groups[vs].remove(i)
            if not groups[vs]:
                del groups[vs]
            d = active[vs[1]]
            d[vs[0]] -= 1
            if not d[vs[0]]:
                del d[vs[0]]

        def score(i, vs):
            """Conflicts parcel i would be in with value vs (i must not be placed)."""
            g = [P[j].addr for j in groups.get(vs, [])] + [P[i].addr]
            c = group_pen(g, vs[1])
            n_act = len(active.get(vs[1], {})) + (0 if vs[0] in active.get(vs[1], {}) else 1)
            c += max(n_act - csp.docks[vs[1]], 0)
            return c

        def conflicted(i):
            vs = cur[i]
            g = [P[j].addr for j in groups[vs]]
            if group_pen(g, vs[1]) > 1e-9:
                return True
            return len(active[vs[1]]) > csp.docks[vs[1]]

        def pick(i):
            dom = csp.domains[i]
            if rng.random() < walk_prob:
                return dom[int(rng.integers(len(dom)))]
            scores = [score(i, vs) for vs in dom]
            m = min(scores)
            cands = [vs for vs, sc in zip(dom, scores) if sc <= m + 1e-9]
            return cands[int(rng.integers(len(cands)))]

        for i in rng.permutation(len(P)):          # greedy initial assignment in random order
            cur[i] = pick(i)
            stats["assignments"] += 1
            add(i, cur[i])

        for step in range(max_steps):
            stats["steps"] += 1
            conf = [i for i in range(len(P)) if conflicted(i)]
            if len(conf) < best_c:
                best_c = len(conf)
                best_assign = list(cur)
            if not conf:
                stats["status"] = "solved"
                break
            if time.perf_counter() - t0 > time_limit:
                stats["status"] = "time_limit"
                break
            i = conf[int(rng.integers(len(conf)))]
            remove(i, cur[i])
            cur[i] = pick(i)
            stats["assignments"] += 1
            add(i, cur[i])
        if stats["status"] in ("solved", "time_limit"):
            break
    stats["best_conflicts"] = best_c
    stats["runtime"] = time.perf_counter() - t0
    sol = {P[i].pid: best_assign[i] for i in range(len(P))} if best_assign else None
    if stats["status"] != "solved":
        return None, dict(stats, partial=sol)
    return sol, stats
