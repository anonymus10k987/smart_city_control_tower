"""Task 2 experiments: rules table, solver comparison on the daily and stress instances,
tightness sweep, schedule figure."""
import numpy as np
import pandas as pd

from controltower import csp as K
from deliveryagent.stats import mean_ci
from experiments.common import log, plt, pm, save_fig, save_table

RULE_F = {
    "tidal_fords": "a ford-dependent address is never served in a high-tide slot (s mod 6 in {3,4,5})",
    "heavy_van": "leg cost x (1 + 0.1 (parcels on board - 1)) inside rule (d)",
    "priority_deadline": "an urgent parcel is delivered in the first slot of its window",
    "wind_drift": "hazmat parcels are not delivered to grass/ford addresses in a south-wind slot",
}


def rules_table(ctx, stamp):
    rule = ctx.third or "wind_drift"
    e = ctx.ext
    rows = [
        ("(a) window", "unary", f"e_p <= s_p <= l_p (width {e['time_window_width_slots']} slots)"),
        ("(b) class", "unary", "class(p) in caps(v_p); classes " + ", ".join(e["special_parcel_classes"])),
        ("(c) capacity", "global per (v,s)", f"|{{p : X_p = (v,s)}}| <= {e['vehicle_capacity']}"),
        ("(d) travel", "global per (v,s)", f"shortest tour depot-parcels-depot with OEL cost(a,b) <= B = {ctx.slot_budget}"),
        ("(e) depot", "global per slot", f"vehicles loading in slot s <= {ctx.pc['depot_docks']} docks"),
        (f"(f) twist: {rule}", "unary" if rule != "heavy_van" else "global per (v,s)", RULE_F[rule]),
    ]
    df = pd.DataFrame(rows, columns=["rule", "scope", "condition"])
    save_table(df, "t2_rules", "CSP rules (variables X_p = (vehicle, slot))", stamp, colfmt="llp{4.6cm}")


def run(ctx, quick=False):
    stamp = ctx.stamp
    log("\n=== Task 2: fleet scheduling CSP ===")
    rules_table(ctx, stamp)
    cfg = ctx.pc["csp"]
    tl = 20 if quick else cfg["bt_time_limit_s"]
    inst = {"daily": K.make_parcels(ctx, ctx.ext["parcels_per_day"], "day0"),
            "stress": K.make_parcels(ctx, ctx.ext["stress_test_parcels"], "stress")}
    rows = []
    schedules = {}
    for name, ps in inst.items():
        F = K.FleetCSP(ctx, ps)
        log(f"{name}: {len(ps)} parcels, mean domain {np.mean([len(d) for d in F.domains]):.2f}")
        for label, kw in (("BT + MRV + FC", dict(use_fc=True, use_mrv=True)),
                          ("BT + FC (no MRV)", dict(use_fc=True, use_mrv=False)),
                          ("BT plain", dict(use_fc=False, use_mrv=False))):
            sol, st = K.backtracking(F, time_limit=tl, **kw)
            ok = sol is not None and not F.violations(sol)
            rows.append({"instance": f"{name} ({len(ps)})", "method": label, "assignments": st["assignments"],
                         "backtracks": st["backtracks"], "runtime (s)": st["runtime"],
                         "result": "solved" if ok else st["status"]})
            if label == "BT + MRV + FC" and ok:
                schedules[name] = (F, sol)
        n_seeds = 3 if quick else 5
        a, t, solved = [], [], 0
        for seed in range(n_seeds):
            sol, st = K.min_conflicts(F, max_steps=cfg["mc_max_steps"], restarts=cfg["mc_restarts"], seed=seed)
            a.append(st["assignments"])
            t.append(st["runtime"])
            solved += sol is not None and not F.violations(sol)
            if sol is not None and name not in schedules:
                schedules[name] = (F, sol)
        ma, ha, _ = mean_ci(a)
        mt, ht, _ = mean_ci(t)
        rows.append({"instance": f"{name} ({len(ps)})", "method": f"min-conflicts ({n_seeds} seeds)",
                     "assignments": pm(ma, ha, 0), "backtracks": "-", "runtime (s)": pm(mt, ht, 2),
                     "result": f"solved {solved}/{n_seeds}"})
    df = pd.DataFrame(rows)
    df["runtime (s)"] = [f"{x:.2f}" if isinstance(x, float) else x for x in df["runtime (s)"]]
    save_table(df, "t2_solvers", f"Assignments tried and run time (backtracking limit {tl} s)", stamp)

    # ---- tightness sweep on the stress instance: smaller slot budget = harder
    ps = inst["stress"]
    rows = []
    factors = [1.1, 1.2, 1.25] if quick else [1.0, 1.1, 1.15, 1.2, 1.25, 1.4]
    base = ctx.slot_budget / ctx.pc["slot_budget_factor"]
    for fct in factors:
        B = round(base * fct, 1)
        F = K.FleetCSP(ctx, ps, budget=B)
        if any(not d for d in F.domains):
            continue
        sol, st = K.backtracking(F, time_limit=min(tl, 20))
        sol2, st2 = K.min_conflicts(F, max_steps=cfg["mc_max_steps"], restarts=2, seed=0, time_limit=60)
        rows.append({"budget factor": fct, "B": B,
                     "BT assignments": st["assignments"], "BT time (s)": st["runtime"],
                     "BT": "solved" if sol else st["status"],
                     "MC assignments": st2["assignments"], "MC time (s)": st2["runtime"],
                     "MC": "solved" if sol2 else f"{st2['best_conflicts']} conflicted"})
    df = pd.DataFrame(rows)
    save_table(df, "t2_tightness", "Stress instance: solvers as the slot budget B gets tighter", stamp)

    # ---- schedule figure (daily instance)
    if "daily" in schedules:
        F, sol = schedules["daily"]
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        tours = F.tours(sol)
        hatch = {"standard": "", "cold_chain": "///", "hazmat": "xxx"}
        for (v, s), t in tours.items():
            classes = [F.parcels[i].cls for i in t["parcels"]]
            frac = t["cost"] / F.B
            ax.barh(v, frac * 0.9, left=s, height=0.6, color="white", edgecolor="black", lw=0.6,
                    hatch=hatch["hazmat"] if "hazmat" in classes else hatch["cold_chain"] if "cold_chain" in classes else "")
            ax.text(s + 0.05, v, str(len(t["parcels"])), va="center", fontsize=6)
        ax.set_yticks(range(ctx.ext["fleet_size"]))
        ax.set_yticklabels([f"V{v}" for v in range(ctx.ext["fleet_size"])])
        ax.set_xticks(range(ctx.ext["horizon_slots"] + 1))
        ax.set_xlabel("time slot (bar length = tour cost / B; number = parcels)")
        ax.set_xlim(0, ctx.ext["horizon_slots"])
        ax.invert_yaxis()
        save_fig(fig, "fig_t2_schedule", stamp, y=-0.06)
