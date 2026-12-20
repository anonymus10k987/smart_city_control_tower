"""Task 4.1 and 4.3: the daily simulation loop (the control tower).

For each simulated day:
  1. parcels arrive (seeded), the day's situation is drawn (weather, roadworks per zone,
     events per zone and slot);
  2. the scheduler gives every parcel a vehicle and a slot
        C0  OEL planner only: greedy first-fit by count, no CSP rules beyond class/capacity
        C1  CSP (backtracking + MRV + forward checking; min-conflicts as fallback)
        C2  C1 + risk-aware costs (cost x (1 + lambda P(delay))) in the planner's routes
        C2+ (extra) C2 + the same costs inside the CSP travel rule (d): risky slots get shorter tours
  3. each slot, every vehicle with work leaves the depot (dock limit), drives its tour with
     the OEL planner, may slip (replan from the new cell), may meet the rival (alpha-beta
     game in a 7 x 7 window), and pays the real cost (with the delays that really happen);
  4. when a disruption event fires, the system schedules again (C1/C2: CSP on the
     parcels not yet delivered; C0: naive shift/hand-over).
Batteries: a vehicle drives at most battery_slots x B cost units between charges; a charge
takes one slot at the depot and only `charging_bays` vehicles can charge at the same time.
Metrics: on-time delivery rate, total real route cost, rival interceptions.
"""
import math
import time

import numpy as np

from deliveryagent.world import DeliveryProblem
from . import csp as K
from .common import seeded_rng
from .game import Game, PERP

CONFIGS = ("C0", "C1", "C2")
EXTRA_CONFIGS = ("C2+",)        # C2 + risk-aware costs also inside the CSP travel rule (d)


class DaySim:
    def __init__(self, ctx, rm, config="C2", day=0, disruptions_on=None, parcels=None, record=True,
                 rival_on=True, verbose=False):
        self.ctx, self.rm, self.config, self.day_idx = ctx, rm, config, day
        self.tour_events, self._game_cells = [], []
        self.rng = seeded_rng(ctx.members, "day", day, config)          # vehicle noise per config
        world_rng = seeded_rng(ctx.members, "world", day)               # same world for every config
        self.world_rng = world_rng
        self.situation = rm.sim.day(world_rng)
        self.delays = {}                                                 # (zone, slot) -> 0/1 actual
        for s in range(ctx.ext["horizon_slots"]):
            for z in ("north", "south", "east", "west", "centre"):
                self.delays[(z, s)] = rm.sim.actual_delay(world_rng, self.situation, z, s)
        self.parcels = parcels or K.make_parcels(ctx, ctx.ext["parcels_per_day"], f"day{day}")
        self.H = ctx.ext["horizon_slots"]
        self.B = ctx.slot_budget
        self.fleet = list(range(ctx.ext["fleet_size"]))
        self.caps = ctx.ext["vehicle_capabilities"]
        self.C = ctx.ext["vehicle_capacity"]
        on = ctx.pc["sim"]["disruptions_on"] if disruptions_on is None else disruptions_on
        self.events = list(ctx.ext["disruptions"]) if on else []
        self.docks = {s: ctx.pc["depot_docks"] for s in range(self.H)}
        self.broken = set()
        self.swarm_slots = set()
        self.swarm_k = 1
        self.rival_on = rival_on
        self.record = record
        self.verbose = verbose
        self.log = []
        self.zm = ctx.zone_map()
        self.base_planner = ctx.planner
        self._risk_planners = {}
        self.delivered = {}                      # pid -> (time, on_time, vehicle)
        self.assign = {}                         # pid -> (v, s)
        self.metrics = {"cost": 0.0, "interceptions": 0, "encounters": 0, "slips": 0, "replans": 0,
                        "reschedules": 0, "charges": 0, "csp_assignments": 0, "csp_time": 0.0}
        self.v_free = {v: 0.0 for v in self.fleet}       # time (in slots) when the vehicle is free
        self.battery_cap = ctx.pc["sim"]["battery_slots"] * self.B
        self.battery = {v: self.battery_cap for v in self.fleet}
        self.bay_free = [0.0] * ctx.ext["charging_bays"]
        self.rival = self._rival_start()
        self.trace = {"paths": [], "rival": [], "schedule": [], "risk": {}, "events": []}

    # ================================================================ helpers
    def say(self, msg):
        self.log.append(msg)
        if self.verbose:
            print(msg)

    def _rival_start(self):
        free = self.ctx.free_cells()
        far = [c for c in free if abs(c[0] - self.ctx.depot[0]) + abs(c[1] - self.ctx.depot[1]) >= 8]
        return far[int(self.world_rng.integers(len(far)))]

    def planner_for(self, slot):
        if self.config not in ("C2", "C2+"):
            return self.base_planner
        mult, zr = self.rm.multiplier(self.situation, slot)
        key = tuple(round(zr[z], 6) for z in sorted(zr))
        P = self._risk_planners.get(key)
        if P is None:
            P = self._risk_planners[key] = self.ctx.risk_planner(mult)
        return P

    def weighted_for(self, slot):
        mult, zr = self.rm.multiplier(self.situation, slot)
        key = ("w",) + tuple(round(zr[z], 6) for z in sorted(zr))
        P = self._risk_planners.get(key)
        if P is None:
            P = self._risk_planners[key] = self.ctx.weighted_cost(mult)
        return P

    def remaining(self):
        return [p for p in self.parcels if p.pid not in self.delivered]

    # ================================================================ scheduling
    def schedule(self, from_slot=0, reason="day start"):
        todo = [p for p in self.remaining()]
        if not todo:
            return
        vehicles = [v for v in self.fleet if v not in self.broken]
        slots = list(range(from_slot, self.H))
        if not slots:
            return
        t0 = time.perf_counter()
        if self.config == "C0":
            sol = self._greedy(todo, vehicles, slots)
            method = "greedy"
        else:
            sol, method = self._csp(todo, vehicles, slots)
        self.metrics["csp_time"] += time.perf_counter() - t0
        for pid in list(self.assign):
            if pid not in self.delivered:
                del self.assign[pid]
        self.assign.update(sol)
        if from_slot > 0:
            self.metrics["reschedules"] += 1
        self.say(f"[slot {from_slot}] schedule ({reason}) by {method}: {len(sol)} parcels")
        self.trace["events"].append({"slot": from_slot, "what": f"schedule: {reason} ({method})"})

    def _greedy(self, todo, vehicles, slots):
        """C0: first fit by window start, counting parcels only (no budget, docks or twist rule)."""
        load = {}
        sol = {}
        for p in sorted(todo, key=lambda p: (p.e, p.pid)):
            placed = False
            for s in [x for x in slots if x >= p.e] + [x for x in slots if x < p.e]:
                if self.docks.get(s, 0) <= 0:
                    continue
                for v in vehicles:
                    if p.cls in self.caps[v] and load.get((v, s), 0) < self.C:
                        sol[p.pid] = (v, s)
                        load[(v, s)] = load.get((v, s), 0) + 1
                        placed = True
                        break
                if placed:
                    break
        return sol

    def _csp(self, todo, vehicles, slots):
        """CSP on the parcels not yet delivered. Parcels whose window is already over get the
        window [now, end] (they will be late). If no solution is found, windows are widened
        one slot at a time (late deliveries) until the solver succeeds."""
        from_slot = slots[0]
        cfg = self.ctx.pc["csp"]
        for widen in range(0, self.H + 1):
            ps = []
            for p in todo:
                e, l = max(p.e, from_slot), max(p.l, from_slot)
                l = min(l + widen, self.H - 1)
                if e > l:
                    e = l
                ps.append(K.Parcel(p.pid, p.addr, p.cls, e, l, p.urgent))
            sp = {s: self.weighted_for(s) for s in slots} if self.config == "C2+" else None
            F = K.FleetCSP(self.ctx, ps, vehicles=vehicles, slots=slots,
                           docks={s: self.docks[s] for s in slots},
                           budget=self.B * self.ctx.pc["sim"]["plan_margin"], slot_planners=sp)
            if any(not d for d in F.domains):
                continue
            sol, st = K.backtracking(F, time_limit=min(5.0, cfg["bt_time_limit_s"]))
            self.metrics["csp_assignments"] += st["assignments"]
            if sol is not None:
                return sol, f"backtracking (widen {widen})"
            sol, st = K.min_conflicts(F, max_steps=4000, restarts=2, seed=self.day_idx, time_limit=10)
            self.metrics["csp_assignments"] += st["assignments"]
            if sol is not None:
                return sol, f"min-conflicts (widen {widen})"
        return self._greedy(todo, vehicles, slots), "greedy fallback"

    # ================================================================ disruptions
    def fire_events(self, slot):
        for ev in self.events:
            if ev["slot"] != slot:
                continue
            kind, tgt = ev["type"], ev["target"]
            if kind == "depot_outage":
                for s in range(slot, min(slot + tgt, self.H)):
                    self.docks[s] = 0
                msg = f"depot outage for {tgt} slots"
            elif kind == "vehicle_breakdown":
                v = tgt % len(self.fleet)
                self.broken.add(v)
                msg = f"vehicle {v} broke down"
            elif kind == "rival_swarm":
                self.swarm_slots |= set(range(slot, min(slot + 2, self.H)))
                self.swarm_k = max(int(tgt), 1)
                msg = f"rival swarm: rival makes {tgt} moves per vehicle move for 2 slots"
            elif kind == "road_closure":
                msg = f"road closure segment {tgt}"
            elif kind == "rush_parcel":
                base = len(self.parcels)
                extra = K.make_parcels(self.ctx, tgt, f"rush{self.day_idx}", start_slot=slot)
                for i, p in enumerate(extra):
                    p.pid = base + i
                self.parcels.extend(extra)
                msg = f"{tgt} rush parcels"
            else:
                msg = kind
            self.say(f"[slot {slot}] DISRUPTION: {msg}")
            self.trace["events"].append({"slot": slot, "what": f"disruption: {msg}"})
            self.handle_disruption(slot, kind, tgt)

    def handle_disruption(self, slot, kind, tgt):
        if self.config == "C0":
            # naive: parcels of a broken vehicle go to the first capable working vehicle, same slot;
            # tours in a closed depot slot move to the next open slot
            for pid, (v, s) in list(self.assign.items()):
                if pid in self.delivered:
                    continue
                p = self.parcels[pid]
                if v in self.broken and s >= slot:
                    for w in self.fleet:
                        if w not in self.broken and p.cls in self.caps[w]:
                            v = w
                            break
                while s < self.H - 1 and self.docks.get(s, 1) == 0:
                    s += 1
                self.assign[pid] = (v, s)
            return
        self.schedule(slot, reason=kind)

    # ================================================================ driving
    def drive_leg(self, v, a, b, planner, slot, phase=0):
        """Drive from a to b (the stop is served when the vehicle enters b). Returns
        (real cost, cells, end cell, phase). A slip triggers a replan from the new cell."""
        p_slip = self.ctx.ext["slip_probability"]
        W = self.base_planner.world
        pos = a
        cost = 0.0
        cells = [a]
        steps = 0
        cooldown = 0
        arrived = False
        while not arrived and pos != b and steps < 400:
            route = planner.leg(pos, b, phase=phase)
            if not route.solved:
                break
            prob = DeliveryProblem(W, pos, [b], start_phase=phase)
            s = prob.initial()
            for act in route.actions:
                steps += 1
                # ---- rival encounter (blocker inside our 7 x 7 window)
                if self.rival_on and cooldown == 0 and max(abs(self.rival[0] - pos[0]), abs(self.rival[1] - pos[1])) <= 3:
                    self._game_cells = []
                    gcost, pos, phase = self.encounter(pos, b, planner, phase, slot)
                    cost += gcost
                    if self._game_cells:
                        self.tour_events.append((cells[-1], "rival"))
                    cells.extend([c for c in self._game_cells[1:]] + ([pos] if not self._game_cells or self._game_cells[-1] != pos else []))
                    cooldown = 10
                    break                                   # replan from where the game ended
                cooldown = max(cooldown - 1, 0)
                # ---- slip
                if self.rng.random() < p_slip:
                    side = PERP[act][int(self.rng.integers(2))]
                    moves = {m[0]: m for m in prob.successors(s)}
                    self.metrics["slips"] += 1
                    if side in moves:
                        _, s2, c = moves[side]
                        cost += c * self.delay_factor(W.cell(s2[0]), slot)
                        pos = W.cell(s2[0])
                        cells.append(pos)
                        self.tour_events.append((pos, "slip"))
                        phase = s2[2]
                        self.move_rival(slot, pos, b)
                        if s2[1] & 1:                       # the slip (or its drift) passed the stop
                            arrived = True
                            break
                        self.metrics["replans"] += 1
                        break                               # replan from the new cell
                moves = {m[0]: m for m in prob.successors(s)}
                if act not in moves:
                    break
                _, s2, c = moves[act]
                cost += c * self.delay_factor(W.cell(s2[0]), slot)
                s = s2
                pos = W.cell(s[0])
                cells.append(pos)
                phase = s[2]
                self.move_rival(slot, pos, b)
                if s[1] & 1:                                # stop cell entered (wind drift may carry
                    arrived = True                          # the vehicle one cell further)
                    break
        return cost, cells, pos, phase

    def delay_factor(self, cell, slot):
        z = self.zm[cell]
        pen = self.ctx.pc["sim"].get("delay_penalty")
        pen = self.ctx.ext["risk_lambda"] if pen is None else pen
        return 1.0 + pen * self.delays[(z, min(slot, self.H - 1))]

    def move_rival(self, slot, vpos, target):
        """Blocker patrol: a random walk; when a vehicle is within 6 steps it heads for the
        vehicle with probability 0.6. In a swarm slot it makes k moves per vehicle move."""
        if not self.rival_on:
            return
        k = self.swarm_k if slot in self.swarm_slots else 1
        W = self.base_planner.world
        for _ in range(k):
            r = self.rival
            nbrs = [(r[0] + dr, r[1] + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            nbrs = [c for c in nbrs if W.free(c) and c != vpos]
            if not nbrs:
                break
            dist = abs(r[0] - vpos[0]) + abs(r[1] - vpos[1])
            if dist <= 6 and self.world_rng.random() < 0.6:
                self.rival = min(nbrs, key=lambda c: (abs(c[0] - vpos[0]) + abs(c[1] - vpos[1]), c))
            else:
                self.rival = nbrs[int(self.world_rng.integers(len(nbrs)))]
        if self.record:
            self.trace["rival"].append((slot, self.rival))

    def encounter(self, pos, target, planner, phase, slot):
        """Rival inside the window: play the adversarial game toward the farthest cell of our
        route that lies in the window. Interception = the game is lost or drawn."""
        self.metrics["encounters"] += 1
        route = planner.leg(pos, target, phase=phase)
        h = self.ctx.pc["rival"]["window"] // 2
        n = self.ctx.n
        r0 = min(max(pos[0] - h, 0), n - 2 * h - 1)
        c0 = min(max(pos[1] - h, 0), n - 2 * h - 1)
        inwin = [c for c in route.cells if r0 <= c[0] <= r0 + 2 * h and c0 <= c[1] <= c0 + 2 * h]
        goal = inwin[-1] if inwin else pos
        rival = self.rival
        if not (r0 <= rival[0] <= r0 + 2 * h and c0 <= rival[1] <= c0 + 2 * h) or goal == pos or rival == goal:
            return 0.0, pos, phase
        try:
            G = Game(self.ctx, pos, rival, goal, phase0=phase, max_turns=12)
        except AssertionError:
            return 0.0, pos, phase
        from .game import play
        out = play(G, seed=int(self.rng.integers(1 << 30)), record=True)
        self._game_cells = [tuple(st[0]) for st in out["trace"]]
        last = out["trace"][-1]
        cost = G.fuel0 - last[2]
        self.rival = last[1]
        if out["outcome"] != "win":
            self.metrics["interceptions"] += 1
            self.say(f"[slot {slot}] rival intercepted a vehicle near {pos} ({out['outcome']})")
        self.metrics["slips"] += out["slips"]
        self.metrics["replans"] += out["replans"]
        return cost * self.delay_factor(last[0], slot), last[0], (phase + last[3] // 2) % self.base_planner.world.period

    # ================================================================ charging
    def charge_if_needed(self, v, t, need):
        if self.battery[v] >= need:
            return t
        i = int(np.argmin(self.bay_free))
        start = max(t, self.bay_free[i])
        self.bay_free[i] = start + 1.0
        self.battery[v] = self.battery_cap
        self.metrics["charges"] += 1
        self.say(f"vehicle {v} charges in bay {i} at t={start:.2f}")
        return start + 1.0

    # ================================================================ main loop
    def run(self):
        t0 = time.perf_counter()
        self.schedule(0)
        for slot in range(self.H):
            self.fire_events(slot)
            if self.record:
                self.trace["risk"][slot] = self.rm.zone_risk(self.situation, slot)
            planner = self.planner_for(slot)
            groups = {}
            for pid, (v, s) in self.assign.items():
                if s == slot and pid not in self.delivered:
                    groups.setdefault(v, []).append(self.parcels[pid])
            order = [v for v in sorted(groups) if v not in self.broken]
            docks = self.docks.get(slot, 0)
            if docks <= 0 and slot + 1 < self.H:          # depot closed: the work waits a slot
                for v in order:
                    for p in groups[v]:
                        self.assign[p.pid] = (v, slot + 1)
                continue
            for k, v in enumerate(order):
                ps = groups[v]
                # dock limit: vehicles beyond the docks queue at the gate (only C0 schedules them)
                queue = max(k - max(docks, 1) + 1, 0)
                t_start = max(slot + 0.25 * queue, self.v_free[v])
                byaddr = {}
                for p in ps:
                    byaddr.setdefault(p.addr, []).append(p)
                tour = self._order(list(byaddr), planner)
                est = sum(planner.cost(a, b) for a, b in zip([self.ctx.depot] + tour, tour + [self.ctx.depot]))
                t_start = self.charge_if_needed(v, t_start, est)
                cum = 0.0
                seq = tour + [self.ctx.depot]
                path = []
                self.tour_events = []
                here, phase = self.ctx.depot, 0
                for b in seq:
                    c, cells, here, phase = self.drive_leg(v, here, b, planner, slot, phase)
                    cum += c
                    path.extend(cells)
                    if b in byaddr:
                        tdel = t_start + cum / self.B
                        for p in byaddr[b]:
                            ok = tdel < p.l + 1 - 1e-9
                            self.delivered[p.pid] = (tdel, ok, v)
                self.metrics["cost"] += cum
                self.battery[v] -= cum
                self.v_free[v] = t_start + cum / self.B
                if self.record:
                    self.trace["paths"].append({"vehicle": v, "slot": slot, "cells": path, "cost": cum,
                                                "parcels": [p.pid for p in ps], "start": t_start,
                                                "order": list(tour), "events": list(self.tour_events),
                                                "end": self.v_free[v]})
        n = len(self.parcels)
        on_time = sum(1 for p in self.parcels if self.delivered.get(p.pid, (0, False))[1])
        self.result = {"config": self.config, "day": self.day_idx, "parcels": n,
                       "delivered": len(self.delivered), "on_time": on_time, "on_time_rate": on_time / n,
                       "route_cost": self.metrics["cost"], "interceptions": self.metrics["interceptions"],
                       "encounters": self.metrics["encounters"], "slips": self.metrics["slips"],
                       "replans": self.metrics["replans"], "reschedules": self.metrics["reschedules"],
                       "charges": self.metrics["charges"], "runtime": time.perf_counter() - t0}
        if self.record:
            self.trace["schedule"] = [{"pid": p.pid, "addr": p.addr, "cls": p.cls, "window": (p.e, p.l),
                                       "vehicle": self.assign.get(p.pid, (None, None))[0],
                                       "slot": self.assign.get(p.pid, (None, None))[1],
                                       "delivered_at": round(self.delivered[p.pid][0], 2) if p.pid in self.delivered else None,
                                       "on_time": self.delivered.get(p.pid, (0, False))[1]} for p in self.parcels]
        return self.result

    def _order(self, addrs, planner):
        """Visiting order: exact shortest tour (Held-Karp in csp.FleetCSP) with this planner's costs."""
        if len(addrs) <= 1:
            return addrs
        F = K.FleetCSP.__new__(K.FleetCSP)
        F.ctx, F.depot, F.rule, F._cost, F._tour_cache = self.ctx, self.ctx.depot, self.ctx.third or "wind_drift", {}, {}
        F.slot_planners, F._cur = None, planner
        F.alpha = 0.1
        F.cost = lambda a, b: float(planner.cost(a, b))
        return F.tour_cost(addrs)[1]


def simulate_days(ctx, rm, config, days, disruptions_on=None, record=False):
    out = []
    for d in days:
        out.append(DaySim(ctx, rm, config, d, disruptions_on=disruptions_on, record=record).run())
    return out
