"""Task 3: delivery risk with a Bayesian network.

Graph (6 nodes; the two extra causes come from the instance):
    Weather ----------------\\
    RushHour  ----------> Congestion ---> Delay
    roadworks ----------/      ^           ^
    public_event ------/       |           |
    Weather -------------------+-----------/
  Weather -> Congestion, Weather -> Delay, RushHour/Roadworks/PublicEvent -> Congestion,
  Congestion -> Delay.

1. `CitySimulator` is our hidden "true" city. We run it n_sim (>= 2000) times and
   estimate every table by counting (Laplace smoothing for rare parent combinations).
2. Exact inference: pgmpy (allowed for building the network and exact inference only).
   Rejection sampling: written from scratch below.
3. Risk-aware costs: cost x (1 + lambda * P(delay | evidence in the cell's zone)).
"""
import itertools
import time

import numpy as np

from .common import ZONES, seeded_rng

STATES = {
    "Weather": ["clear", "rain", "storm"],
    "RushHour": ["no", "yes"],
    "Congestion": ["low", "medium", "high"],
    "Delay": ["no", "yes"],
}
YESNO = ["no", "yes"]


def node_names(ctx):
    a, b = ctx.ext["bn_extra_causes"]
    return {"cause1": _title(a), "cause2": _title(b)}


def _title(s):
    return "".join(w.capitalize() for w in s.split("_"))       # roadworks -> Roadworks


class CitySimulator:
    """Our ground-truth city model. The planner never sees these numbers; it only sees the
    tables learned from the simulator's output. Cause names come from the instance."""

    def __init__(self, ctx, seed_label="sim"):
        self.ctx = ctx
        nm = node_names(ctx)
        self.c1, self.c2 = nm["cause1"], nm["cause2"]
        self.order = ["Weather", "RushHour", self.c1, self.c2, "Congestion", "Delay"]
        self.states = dict(STATES, **{self.c1: YESNO, self.c2: YESNO})
        self.p_weather = np.array([0.6, 0.3, 0.1])
        self.p_c1 = 0.15            # roadworks in a zone today
        self.p_c2 = 0.10            # public event in a zone in a slot
        self.rush_slots = set(ctx.pc["risk"]["rush_slots"])
        self.H = ctx.ext["horizon_slots"]

    def congestion(self, rng, w, r, c1, c2):
        s = 1.2 * r + 1.0 * c1 + 1.4 * c2 + (0.4, 0.9)[w - 1] * (w > 0) + rng.normal(0, 0.6)
        return 0 if s < 0.8 else (1 if s < 1.9 else 2)

    def delay(self, rng, g, w):
        z = -2.3 + (0.0, 1.3, 2.7)[g] + (0.0, 0.5, 1.2)[w]
        return int(rng.random() < 1 / (1 + np.exp(-z)))

    def sample(self, rng, evidence=None):
        """One situation (zone, slot). evidence fixes some root variables (indices)."""
        e = evidence or {}
        w = e.get("Weather", int(rng.choice(3, p=self.p_weather)))
        r = e.get("RushHour", int(int(rng.integers(self.H)) in self.rush_slots))
        c1 = e.get(self.c1, int(rng.random() < self.p_c1))
        c2 = e.get(self.c2, int(rng.random() < self.p_c2))
        g = self.congestion(rng, w, r, c1, c2)
        d = self.delay(rng, g, w)
        return {"Weather": w, "RushHour": r, self.c1: c1, self.c2: c2, "Congestion": g, "Delay": d}

    def run(self, n, seed_label="train"):
        rng = seeded_rng(self.ctx.members, "bn", seed_label)
        return [self.sample(rng) for _ in range(n)]

    # ---- day situations for the integrated simulation
    def day(self, rng):
        """Weather for the day, roadworks per zone, events per (zone, slot)."""
        w = int(rng.choice(3, p=self.p_weather))
        rw = {z: int(rng.random() < self.p_c1) for z in ZONES}
        ev = {(z, s): int(rng.random() < self.p_c2) for z in ZONES for s in range(self.H)}
        return {"weather": w, self.c1: rw, self.c2: ev}

    def evidence(self, day, zone, slot):
        return {"Weather": day["weather"], "RushHour": int(slot in self.rush_slots),
                self.c1: day[self.c1][zone], self.c2: day[self.c2][(zone, slot)]}

    def actual_delay(self, rng, day, zone, slot):
        e = self.evidence(day, zone, slot)
        g = self.congestion(rng, e["Weather"], e["RushHour"], e[self.c1], e[self.c2])
        return self.delay(rng, g, e["Weather"])


class RiskModel:
    """Network learned by counting + pgmpy exact inference + our rejection sampler."""

    def __init__(self, ctx, data=None, n_sim=None):
        self.ctx = ctx
        self.sim = CitySimulator(ctx)
        self.c1, self.c2 = self.sim.c1, self.sim.c2
        self.order = self.sim.order
        self.states = self.sim.states
        self.parents = {"Weather": [], "RushHour": [], self.c1: [], self.c2: [],
                        "Congestion": ["Weather", "RushHour", self.c1, self.c2],
                        "Delay": ["Congestion", "Weather"]}
        self.alpha = ctx.pc["risk"]["laplace"]
        self.n_sim = n_sim or ctx.pc["risk"]["n_sim"]
        self.data = data if data is not None else self.sim.run(self.n_sim)
        self.cpt = self._count()
        self._ve = None
        self._cache = {}

    # ------------------------------------------------------------ learning
    def _count(self):
        """cpt[X] = array of shape (|parent1|, ..., |X|): P(X | parents), by counting."""
        cpt = {}
        for x in self.order:
            pa = self.parents[x]
            shape = [len(self.states[p]) for p in pa] + [len(self.states[x])]
            counts = np.full(shape, self.alpha, dtype=float)
            for row in self.data:
                counts[tuple(row[p] for p in pa) + (row[x],)] += 1
            cpt[x] = counts / counts.sum(axis=-1, keepdims=True)
        return cpt

    def parent_counts(self, x):
        pa = self.parents[x]
        shape = [len(self.states[p]) for p in pa]
        n = np.zeros(shape, dtype=int) if pa else np.zeros((), dtype=int)
        for row in self.data:
            n[tuple(row[p] for p in pa)] += 1
        return n

    # ------------------------------------------------------------ pgmpy
    def pgmpy_model(self):
        try:
            from pgmpy.models import DiscreteBayesianNetwork as BN
        except ImportError:                                    # older pgmpy
            from pgmpy.models import BayesianNetwork as BN
        from pgmpy.factors.discrete import TabularCPD
        edges = [(p, x) for x in self.order for p in self.parents[x]]
        m = BN(edges)
        for x in self.order:
            pa = self.parents[x]
            t = self.cpt[x]
            k = len(self.states[x])
            values = t.reshape(-1, k).T                        # pgmpy: rows = states of x
            m.add_cpds(TabularCPD(x, k, values, evidence=pa or None,
                                  evidence_card=[len(self.states[p]) for p in pa] or None,
                                  state_names={v: self.states[v] for v in [x] + pa}))
        assert m.check_model()
        return m

    @property
    def ve(self):
        if self._ve is None:
            from pgmpy.inference import VariableElimination
            self._ve = VariableElimination(self.pgmpy_model())
        return self._ve

    def exact(self, var, evidence):
        """P(var | evidence) by variable elimination; evidence uses state names or indices."""
        ev = {k: (self.states[k][v] if isinstance(v, (int, np.integer)) else v) for k, v in evidence.items()}
        q = self.ve.query([var], evidence=ev, show_progress=False)
        names = q.state_names[var]
        return {s: float(q.values[names.index(s)]) for s in self.states[var]}

    # ------------------------------------------------------------ rejection sampling (ours)
    def forward_sample(self, rng, n):
        """n joint samples from the learned network, in topological order (vectorised)."""
        out = {}
        for x in self.order:
            pa = self.parents[x]
            t = self.cpt[x]
            if pa:
                probs = t[tuple(out[p] for p in pa)]              # (n, k)
            else:
                probs = np.broadcast_to(t, (n, t.shape[-1]))
            u = rng.random((n, 1))
            out[x] = (u > np.cumsum(probs, axis=1)).sum(axis=1).clip(0, t.shape[-1] - 1)
        return out

    def rejection(self, var, evidence, n, seed=0):
        """Rejection sampling: draw n samples from the prior, keep those that match the
        evidence, return the normalised counts of var and the number accepted."""
        rng = np.random.default_rng(seed)
        ev = {k: (self.states[k].index(v) if isinstance(v, str) else int(v)) for k, v in evidence.items()}
        s = self.forward_sample(rng, n)
        keep = np.ones(n, dtype=bool)
        for k, v in ev.items():
            keep &= s[k] == v
        acc = int(keep.sum())
        k = len(self.states[var])
        if acc == 0:
            return {st: float("nan") for st in self.states[var]}, 0
        cnt = np.bincount(s[var][keep], minlength=k)
        return {st: float(cnt[i] / acc) for i, st in enumerate(self.states[var])}, acc

    # ------------------------------------------------------------ risk for planning
    def p_delay(self, evidence):
        key = tuple(sorted((k, int(v)) for k, v in evidence.items()))
        v = self._cache.get(key)
        if v is None:
            v = self._cache[key] = self.exact("Delay", evidence)["yes"]
        return v

    def zone_risk(self, day, slot):
        return {z: self.p_delay(self.sim.evidence(day, z, slot)) for z in ZONES}

    def multiplier(self, day, slot, lam=None):
        """Per-cell factor 1 + lambda * P(delay | evidence of that cell's zone)."""
        lam = self.ctx.ext["risk_lambda"] if lam is None else lam
        zr = self.zone_risk(day, slot)
        zm = self.ctx.zone_map()
        out = np.ones(zm.shape)
        for z, p in zr.items():
            out[zm == z] = 1.0 + lam * p
        return out, zr


QUERIES = [
    # (name, variable, evidence, why)
    ("Q1", "Delay", {"Weather": "rain", "RushHour": "yes"}, "delay on a rainy rush-hour slot"),
    ("Q2", "Delay", {"C1": "yes", "C2": "yes"}, "delay when both extra causes are present"),
    ("Q3", "Delay", {"Weather": "storm"}, "delay in a storm, congestion unobserved"),
    ("Q4a", "C1", {"Congestion": "high"}, "explaining away, step 1"),
    ("Q4b", "C1", {"Congestion": "high", "C2": "yes"}, "explaining away, step 2"),
    ("Q5", "C2", {"Delay": "yes"}, "diagnostic: event given a delay"),
]


def resolve_query(rm, var, ev):
    m = {"C1": rm.c1, "C2": rm.c2}
    return m.get(var, var), {m.get(k, k): v for k, v in ev.items()}


def all_evidence_combos(rm):
    roots = ["Weather", "RushHour", rm.c1, rm.c2]
    for vals in itertools.product(*[range(len(rm.states[r])) for r in roots]):
        yield dict(zip(roots, vals))


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0
