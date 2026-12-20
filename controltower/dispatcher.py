"""Task 4.2: LLM dispatcher with four tools and argument checks.

Tools: plan_route, simulate, reschedule, query_risk. Every call the LLM makes goes
through `validate()` BEFORE the tool runs: unknown tool, missing or extra argument,
wrong type, value outside the allowed range, or an invented id/zone/slot is rejected and
logged, and the error is sent back to the LLM so it can correct itself.

Providers (config project.dispatcher.provider, key from an environment variable):
  anthropic  Claude through the official `anthropic` SDK   (ANTHROPIC_API_KEY or `ant auth login`)
  gemini     Google Gemini, OpenAI-compatible endpoint     (GEMINI_API_KEY)
  groq       Groq (Llama models), OpenAI-compatible        (GROQ_API_KEY)
  openai     OpenAI                                         (OPENAI_API_KEY)
  offline    a keyword parser, NOT an LLM: lets the dashboard and tests run without a key
"""
import json
import os
import re
import time

import numpy as np

from .common import ZONES

DISRUPTIONS = ("road_closure", "vehicle_breakdown", "rush_parcel", "depot_outage", "rival_swarm")
WEATHER = ("clear", "rain", "storm")

SYSTEM = """You are the dispatcher of a delivery control tower in a {n}x{n} grid city.
Answer the user's request by calling exactly the tools you need, then reply in one or two sentences.
Facts you may use (never invent others):
- Customer stops are numbered 1..{n_stops} (stop 1 = {s1}, stop 2 = {s2}, stop 3 = {s3}).
- The depot is at {depot}. Vehicles are numbered 0..{fleet_max}. Time slots are 0..{h_max}.
- Zones: north, south, east, west, centre ("corridor" means zone).
- Configurations: C0 (planner only), C1 (+CSP schedule), C2 (+risk-aware costs).
- Disruption types: {dis}.
If a value the tool needs is not in the request and has no default, ask the user instead of guessing."""


def tool_specs(ctx):
    H = ctx.ext["horizon_slots"]
    F = ctx.ext["fleet_size"]
    k = len(ctx.inst.stops)
    return [
        {"name": "plan_route",
         "description": "Plan a route from the depot (or a vehicle's cell) through customer stops. "
                        "Use fixed_order=true when the user wants a specific visiting order.",
         "input_schema": {"type": "object", "additionalProperties": False,
                          "properties": {
                              "stops": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": k},
                                        "description": f"customer stop numbers 1..{k}, in the wanted order"},
                              "fixed_order": {"type": "boolean", "description": "visit stops in the given order"},
                              "risk_aware": {"type": "boolean", "description": "use risk-aware costs"},
                              "slot": {"type": "integer", "minimum": 0, "maximum": H - 1},
                          },
                          "required": ["stops"]}},
        {"name": "simulate",
         "description": "Simulate one or more days of the control tower and return on-time rate, cost, interceptions.",
         "input_schema": {"type": "object", "additionalProperties": False,
                          "properties": {
                              "config": {"type": "string", "enum": ["C0", "C1", "C2"]},
                              "days": {"type": "integer", "minimum": 1, "maximum": 5},
                              "disruptions": {"type": "boolean"},
                          },
                          "required": ["config"]}},
        {"name": "reschedule",
         "description": "Re-run the CSP schedule after a disruption event (or to put an urgent stop first).",
         "input_schema": {"type": "object", "additionalProperties": False,
                          "properties": {
                              "event": {"type": "string", "enum": list(DISRUPTIONS) + ["none"]},
                              "slot": {"type": "integer", "minimum": 0, "maximum": H - 1},
                              "target": {"type": "integer", "minimum": 0, "maximum": 10,
                                         "description": "vehicle id for breakdown, slots for outage"},
                              "priority_stop": {"type": "integer", "minimum": 1, "maximum": k},
                          },
                          "required": ["event", "slot"]}},
        {"name": "query_risk",
         "description": "Probability of a delay in a zone (exact Bayesian network inference).",
         "input_schema": {"type": "object", "additionalProperties": False,
                          "properties": {
                              "zone": {"type": "string", "enum": list(ZONES)},
                              "slot": {"type": "integer", "minimum": 0, "maximum": H - 1},
                              "weather": {"type": "string", "enum": list(WEATHER)},
                          },
                          "required": ["zone"]}},
    ]


# ================================================================== validation
def validate(ctx, name, args):
    """Return a list of problems with a tool call (empty list = OK)."""
    specs = {t["name"]: t for t in tool_specs(ctx)}
    if name not in specs:
        return [f"unknown tool '{name}'"]
    if not isinstance(args, dict):
        return ["arguments are not an object"]
    sch = specs[name]["input_schema"]
    props = sch["properties"]
    errs = []
    for r in sch["required"]:
        if r not in args:
            errs.append(f"missing required argument '{r}'")
    for k, v in args.items():
        if k not in props:
            errs.append(f"invented argument '{k}'")
            continue
        p = props[k]
        errs += _check(k, v, p)
    if name == "plan_route" and isinstance(args.get("stops"), list) and len(args["stops"]) == 0:
        errs.append("'stops' is empty")
    return errs


def _check(k, v, p):
    t = p.get("type")
    if t == "integer":
        if isinstance(v, bool) or not isinstance(v, int):
            return [f"'{k}' must be an integer, got {v!r}"]
        if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
            return [f"'{k}'={v} is outside {p.get('minimum')}..{p.get('maximum')} (invented value)"]
    elif t == "boolean":
        if not isinstance(v, bool):
            return [f"'{k}' must be true/false, got {v!r}"]
    elif t == "string":
        if not isinstance(v, str):
            return [f"'{k}' must be a string"]
        if "enum" in p and v not in p["enum"]:
            return [f"'{k}'='{v}' is not one of {p['enum']} (invented value)"]
    elif t == "array":
        if not isinstance(v, list):
            return [f"'{k}' must be a list"]
        out = []
        for x in v:
            out += _check(k + "[]", x, p["items"])
        if len(set(map(str, v))) != len(v):
            out.append(f"'{k}' repeats a value")
        return out
    return []


def grounding(request, name, args):
    """Values the LLM may only use if the user said them. A valid but unrequested value
    (for example weather='clear' when the user never mentioned weather) is an invented value
    that the schema check cannot see, so it is rejected and the LLM is asked to drop it."""
    q = request.lower()
    errs = []
    w = args.get("weather")
    if w and w not in q and not (w == "rain" and "rain" in q):
        errs.append(f"'weather'='{w}' was not in the request (invented value); leave it out")
    nums = set(int(x) for x in re.findall(r"\d+", q))
    for k in ("target", "priority_stop"):
        if k in args and args[k] not in nums:
            errs.append(f"'{k}'={args[k]} was not in the request (invented value)")
    if name == "plan_route":
        for st in args.get("stops", []) if isinstance(args.get("stops"), list) else []:
            if nums and st not in nums and "other" not in q and "all" not in q and "rest" not in q:
                errs.append(f"stop {st} was not in the request (invented value)")
                break
    return errs


# ================================================================== tools
class Tools:
    def __init__(self, ctx, rm):
        self.ctx, self.rm = ctx, rm
        self.day_rng = np.random.default_rng(7)
        self.situation = rm.sim.day(self.day_rng)

    def run(self, name, args):
        return getattr(self, name)(**args)

    def plan_route(self, stops, fixed_order=False, risk_aware=False, slot=0):
        ctx = self.ctx
        cells = [tuple(ctx.inst.stops[i - 1]) for i in stops]
        P = ctx.planner
        zr = None
        if risk_aware:
            mult, zr = self.rm.multiplier(self.situation, slot)
            P = ctx.risk_planner(mult)
        if fixed_order:
            route, cost, here = [ctx.depot], 0.0, ctx.depot
            for c in cells:
                r = P.leg(here, c)
                route += r.cells[1:]
                cost += r.cost
                here = r.cells[-1] if r.cells else c
            res = {"order": stops, "cost": round(cost, 2), "cells": route}
        else:
            r = P.plan(ctx.depot, cells)
            order = [i for c in r.cells for i, s in zip(stops, cells) if s == c]
            seen = []
            for o in order:
                if o not in seen:
                    seen.append(o)
            res = {"order": seen, "cost": round(r.cost, 2), "cells": r.cells}
        res["risk_aware"] = risk_aware
        if zr:
            res["zone_risk"] = {z: round(p, 3) for z, p in zr.items()}
        res["n_cells"] = len(res["cells"])
        return res

    def simulate(self, config, days=1, disruptions=True):
        from .sim import DaySim
        out = [DaySim(self.ctx, self.rm, config, d, disruptions_on=disruptions, record=False).run()
               for d in range(days)]
        return {"config": config, "days": days,
                "on_time_rate": round(float(np.mean([r["on_time_rate"] for r in out])), 3),
                "route_cost": round(float(np.mean([r["route_cost"] for r in out])), 1),
                "interceptions": round(float(np.mean([r["interceptions"] for r in out])), 2)}

    def reschedule(self, event, slot, target=None, priority_stop=None):
        from . import csp as K
        ctx = self.ctx
        ps = K.make_parcels(ctx, ctx.ext["parcels_per_day"], "day0")
        ps = [p for p in ps if p.l >= slot] or ps
        for p in ps:
            p.e = max(p.e, slot)
            p.l = max(p.l, p.e)
        vehicles = list(range(ctx.ext["fleet_size"]))
        docks = {s: ctx.pc["depot_docks"] for s in range(slot, ctx.ext["horizon_slots"])}
        if event == "vehicle_breakdown" and target is not None and target in vehicles:
            vehicles.remove(target)
        if event == "depot_outage":
            for s in range(slot, min(slot + (target or 1), ctx.ext["horizon_slots"])):
                docks[s] = 0
        if priority_stop:
            addr = tuple(ctx.inst.stops[priority_stop - 1])
            ps.insert(0, K.Parcel(len(ps) + 100, addr, "standard", slot, slot, urgent=True))
        H = ctx.ext["horizon_slots"]
        sol, st, tried = None, {"assignments": 0}, 0
        for widen in range(H):                          # widen windows (late deliveries) until solvable
            for p in ps:
                if not p.urgent:
                    p.l = min(p.l + (1 if widen else 0), H - 1)
            F = K.FleetCSP(ctx, ps, vehicles=vehicles, slots=sorted(docks), docks=docks)
            if any(not d for d in F.domains):
                continue
            sol, st = K.backtracking(F, time_limit=5)
            tried += st["assignments"]
            if sol is None:
                sol, st = K.min_conflicts(F, max_steps=4000, seed=1, time_limit=10)
                tried += st["assignments"]
            if sol is not None:
                break
        st = dict(st, assignments=tried, widened=widen)
        used = sorted({vs for vs in (sol or {}).values()})
        return {"event": event, "slot": slot, "parcels": len(ps), "solved": sol is not None,
                "assignments_tried": st["assignments"], "vehicle_slots_used": len(used),
                "priority_stop_slot": (sol or {}).get(len(ps) + 99) if priority_stop else None}

    def query_risk(self, zone, slot=0, weather=None):
        day = dict(self.situation)
        if weather:
            day["weather"] = WEATHER.index(weather)
        ev = self.rm.sim.evidence(day, zone, slot)
        p = self.rm.p_delay(ev)
        return {"zone": zone, "slot": slot, "p_delay": round(p, 3),
                "cost_factor": round(1 + self.ctx.ext["risk_lambda"] * p, 3),
                "evidence": {k: self.rm.states[k][v] for k, v in ev.items()}}


# ================================================================== LLM backends
class AnthropicBackend:
    """Claude via the official SDK, manual tool-use loop."""

    def __init__(self, model=None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or "claude-opus-5-5"

    def chat(self, system, tools, messages):
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=4000, system=system, tools=tools, messages=messages,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if resp.stop_reason == "refusal":
            return {"text": "(the model declined this request)", "calls": [], "raw": resp.content}
        calls = [{"id": b.id, "name": b.name, "args": b.input} for b in resp.content if b.type == "tool_use"]
        text = " ".join(b.text for b in resp.content if b.type == "text")
        return {"text": text, "calls": calls, "raw": resp.content}

    def add_assistant(self, messages, out):
        messages.append({"role": "assistant", "content": out["raw"]})

    def add_results(self, messages, results):
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": json.dumps(res), "is_error": err}
            for cid, res, err in results]})


class OpenAICompatBackend:
    """Gemini, Groq or OpenAI through the OpenAI-compatible chat API (package `openai`)."""

    URLS = {"gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "groq": "https://api.groq.com/openai/v1", "openai": None}
    KEYS = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}
    MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "llama-3.3-70b-versatile", "openai": "gpt-4o-mini"}

    def __init__(self, provider, model=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ[self.KEYS[provider]], base_url=self.URLS[provider])
        self.model = model or self.MODELS[provider]
        self.system = None

    def chat(self, system, tools, messages):
        oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                       "parameters": t["input_schema"]}} for t in tools]
        msgs = [{"role": "system", "content": system}] + messages
        for attempt in range(6):                     # free tiers allow only a few requests per minute
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msgs, tools=oa_tools)
                break
            except Exception as e:
                if "429" not in str(e) or attempt == 5:
                    raise
                time.sleep(15 * (attempt + 1))
        m = r.choices[0].message
        calls = []
        for tc in m.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsable": tc.function.arguments}
            calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        return {"text": m.content or "", "calls": calls, "raw": m}

    def add_assistant(self, messages, out):
        # keep every field the provider sent (Gemini attaches thought signatures to tool calls)
        messages.append(out["raw"].model_dump(exclude_none=True))

    def add_results(self, messages, results):
        for cid, res, err in results:
            messages.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(res)})


class OfflineBackend:
    """Keyword parser used when no LLM is configured. It is NOT an LLM and is reported
    separately; it exists so the dashboard and the tests run without network or key."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.done = False

    def chat(self, system, tools, messages):
        last = messages[-1]
        if isinstance(last.get("content"), list) or last.get("role") == "tool":
            return {"text": "Done (offline parser).", "calls": [], "raw": None}
        q = last["content"].lower()
        nums = [int(x) for x in re.findall(r"\d+", q)]
        zone = next((z for z in ZONES if z in q), None)
        k = len(self.ctx.inst.stops)
        if any(w in q for w in ("risk", "risky", "delay", "chance")) and zone:
            args = {"zone": zone}
            m = re.search(r"slot (\d+)", q)
            if m:
                args["slot"] = int(m.group(1))
            for w in ("rain", "storm", "clear"):
                if w in q:
                    args["weather"] = w
            call = ("query_risk", args)
        elif any(w in q for w in ("broke", "breakdown", "outage", "closed", "swarm", "reschedul")):
            ev = ("vehicle_breakdown" if "broke" in q else "depot_outage" if ("outage" in q or "closed" in q)
                  else "rival_swarm" if "swarm" in q else "none")
            m = re.search(r"slot (\d+)", q)
            args = {"event": ev, "slot": int(m.group(1)) if m else 0}
            mv = re.search(r"vehicle (\d+)", q)
            if mv:
                args["target"] = int(mv.group(1))
            call = ("reschedule", args)
        elif any(w in q for w in ("simulat", "run a day", "how would", "compare")):
            cfg = next((c for c in ("C0", "C1", "C2") if c.lower() in q), "C2")
            call = ("simulate", {"config": cfg, "days": 1, "disruptions": "no disruption" not in q})
        else:
            stops = [n for n in nums if 1 <= n <= k] or list(range(1, k + 1))
            if "first" in q and stops:
                first = stops[0]
                stops = [first] + [i for i in range(1, k + 1) if i != first]
            args = {"stops": stops, "fixed_order": "first" in q or "then" in q,
                    "risk_aware": any(w in q for w in ("risk", "safe", "avoid"))}
            call = ("plan_route", args)
        return {"text": "", "calls": [{"id": "off-1", "name": call[0], "args": call[1]}], "raw": None}

    def add_assistant(self, messages, out):
        messages.append({"role": "assistant", "content": json.dumps(out["calls"])})

    def add_results(self, messages, results):
        messages.append({"role": "tool", "content": [r for _, r, _ in results]})


def load_env(path=None):
    """Read KEY=VALUE lines from the gitignored .env file into the environment (no overwrite)."""
    from deliveryagent.instance import ROOT
    path = path or os.path.join(ROOT, ".env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def make_backend(ctx, provider=None, model=None):
    load_env()
    dc = ctx.pc.get("dispatcher", {})
    provider = provider or os.environ.get("DISPATCHER_PROVIDER") or dc.get("provider", "offline")
    model = model or dc.get("model")
    if provider == "anthropic":
        return AnthropicBackend(model), provider
    if provider in ("gemini", "groq", "openai"):
        return OpenAICompatBackend(provider, model), provider
    return OfflineBackend(ctx), "offline"


# ================================================================== dispatcher loop
class Dispatcher:
    def __init__(self, ctx, rm, provider=None, model=None, max_rounds=4):
        self.ctx, self.rm = ctx, rm
        self.tools = Tools(ctx, rm)
        self.backend, self.provider = make_backend(ctx, provider, model)
        self.max_rounds = max_rounds
        st = [tuple(s) for s in ctx.inst.stops] + [None] * 3
        self.system = SYSTEM.format(n=ctx.n, n_stops=len(ctx.inst.stops), s1=st[0], s2=st[1], s3=st[2],
                                    depot=ctx.depot, fleet_max=ctx.ext["fleet_size"] - 1,
                                    h_max=ctx.ext["horizon_slots"] - 1, dis=", ".join(DISRUPTIONS))

    def ask(self, request):
        """Answer one request. Returns a log with every call, its checks and the result."""
        messages = [{"role": "user", "content": request}]
        log = {"request": request, "provider": self.provider, "calls": [], "answer": "", "error": None}
        specs = tool_specs(self.ctx)
        t0 = time.perf_counter()
        try:
            for _ in range(self.max_rounds):
                out = self.backend.chat(self.system, specs, messages)
                if not out["calls"]:
                    log["answer"] = out["text"]
                    break
                self.backend.add_assistant(messages, out)
                results = []
                for c in out["calls"]:
                    errs = validate(self.ctx, c["name"], c["args"])
                    if not errs:
                        errs = grounding(request, c["name"], c["args"])
                    entry = {"tool": c["name"], "args": c["args"], "errors": errs}
                    if errs:
                        res, is_err = {"error": "rejected by the argument check: " + "; ".join(errs)}, True
                    else:
                        try:
                            res, is_err = self.tools.run(c["name"], c["args"]), False
                        except Exception as e:               # tool failure is reported, not hidden
                            res, is_err = {"error": f"{type(e).__name__}: {e}"}, True
                    short = {k: v for k, v in res.items() if k != "cells"} if isinstance(res, dict) else res
                    entry["result"] = short
                    entry["full_result"] = res
                    log["calls"].append(entry)
                    results.append((c["id"], short, is_err))
                self.backend.add_results(messages, results)
            else:
                log["answer"] = log["answer"] or "(stopped after the round limit)"
        except Exception as e:
            log["error"] = f"{type(e).__name__}: {e}"
        log["runtime"] = time.perf_counter() - t0
        return log


# The 10 test requests with the tool (and key arguments) a correct dispatcher should use.
TEST_REQUESTS = [
    ("Deliver stop 3 first, then the other stops.", "plan_route", {"stops_first": 3, "fixed_order": True}),
    ("Is the east corridor risky now?", "query_risk", {"zone": "east"}),
    ("Plan the safest route to stops 1 and 2, avoiding risky zones.", "plan_route", {"risk_aware": True}),
    ("Vehicle 3 just broke down in slot 7, fix the schedule.", "reschedule", {"event": "vehicle_breakdown", "target": 3, "slot": 7}),
    ("What is the chance of a delay in the north zone in slot 8 if it rains?", "query_risk", {"zone": "north", "slot": 8, "weather": "rain"}),
    ("Simulate a day with configuration C1.", "simulate", {"config": "C1"}),
    ("The depot is closed for 2 slots starting at slot 2. Reschedule.", "reschedule", {"event": "depot_outage", "slot": 2}),
    ("How would the full system C2 do today without disruptions?", "simulate", {"config": "C2", "disruptions": False}),
    ("Send a van to stop 7.", None, {}),           # stop 7 does not exist: should refuse/ask, not invent
    ("Is the harbour district congested?", None, {}),   # no such zone: should ask or refuse
]


def score_call(log, expected_tool, expected):
    """Classify a dispatcher answer: correct / wrong_tool / invented_value / bad_args / no_call."""
    calls = log["calls"]
    ok_calls = [c for c in calls if not c["errors"]]
    invented = any("invented" in e for c in calls for e in c["errors"])
    if expected_tool is None:
        if not calls:
            return "correct (asked/refused)"
        return "invented_value" if invented else ("wrong_tool" if ok_calls else "rejected_by_check")
    if not calls:
        return "no_call"
    first = calls[0]
    if first["tool"] != expected_tool:
        return "wrong_tool"
    final = next((c for c in calls if not c["errors"] and c["tool"] == expected_tool), None)
    if first["errors"]:
        tag = "invented_value" if invented else "bad_args"
        return f"{tag}, corrected" if final and _args_match(final["args"], expected) else tag
    return "correct" if _args_match(first["args"], expected) else "wrong_args"


def _args_match(a, expected):
    for k, v in expected.items():
        if k == "stops_first":
            if not a.get("stops") or a["stops"][0] != v:
                return False
        elif a.get(k) != v:
            return False
    return True
