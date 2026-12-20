"""Task 2 experiments: rules table, solver comparison on the daily and stress instances,
tightness sweep, schedule figure."""
import numpy as np
import pandas as pd

from controltower import csp as K
from deliveryagent.stats import mean_ci
from experiments.common import log, plt, pm, save_fig, save_table

RULE_F_TEX = {
    "tidal_fords": r"address $a_p$ ford-dependent $\Rightarrow s_p \bmod 6 \notin \{3,4,5\}$ (no high-tide slot)",
    "heavy_van": r"leg cost $\times\,(1 + 0.1\,(n_{\text{on board}} - 1))$ inside rule (d)",
    "priority_deadline": r"urgent parcel: $s_p = e_p$ (first slot of its window)",
    "wind_drift": r"hazmat parcel not sent to a grass/ford address in a south-wind slot",
}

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
    # the report gets the same rules written as mathematics
    tex = [
        ("(a) window", "unary", rf"$e_p \le s_p \le l_p$ (window of {e['time_window_width_slots']} slots)"),
        ("(b) class", "unary", r"$\text{class}(p) \in \text{caps}(v_p)$; special classes: " + ", ".join(c.replace("_", " ") for c in e["special_parcel_classes"])),
        ("(c) capacity", r"per $(v,s)$", rf"$|G_{{vs}}| \le {e['vehicle_capacity']}$, with $G_{{vs}} = \{{p : X_p = (v,s)\}}$"),
        ("(d) travel", r"per $(v,s)$", rf"$\text{{TSP}}_{{\text{{cost}}}}(\text{{depot}}, G_{{vs}}) \le B = {ctx.slot_budget:.1f}$ (exact Held-Karp tour)"),
        ("(e) depot", r"per slot $s$", rf"$|\{{v : G_{{vs}} \ne \emptyset\}}| \le {ctx.pc['depot_docks']}$ loading docks"),
        (r"(f) twist: " + rule.replace("_", " "), "unary" if rule != "heavy_van" else r"per $(v,s)$", RULE_F_TEX[rule]),
    ]
    lines = [r"\begin{tabular}{@{}ll>{\raggedright\arraybackslash}p{9.5cm}@{}}", r"\toprule",
             r"\textbf{rule} & \textbf{scope} & \textbf{condition} \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in tex]
    lines += [r"\bottomrule", r"\end{tabular}"]
    import os
    from experiments.common import GEN
    with open(os.path.join(GEN, "t2_rules.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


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
        schedule_figure(ctx, *schedules["daily"], stamp)


def schedule_figure(ctx, F, sol, stamp):
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    tours = F.tours(sol)
    hatch = {"standard": "", "cold_chain": "////", "hazmat": "xxxx"}
    for (v, s), t in tours.items():
        classes = [F.parcels[i].cls for i in t["parcels"]]
        cls = "hazmat" if "hazmat" in classes else "cold_chain" if "cold_chain" in classes else "standard"
        frac = min(t["cost"] / F.B, 1.0)
        ax.barh(v, frac * 0.92, left=s + 0.04, height=0.55, color="white", edgecolor="black", lw=0.7,
                hatch=hatch[cls])
        ax.text(s + 0.5, v - 0.42, f"{len(t['parcels'])}", ha="center", va="bottom", fontsize=7)
    H = ctx.ext["horizon_slots"]
    for x in range(H + 1):
        ax.axvline(x, color="#cccccc", lw=0.4, zorder=0)
    ax.set_yticks(range(ctx.ext["fleet_size"]))
    ax.set_yticklabels([f"V{v}" for v in range(ctx.ext["fleet_size"])])
    ax.set_xticks([x + 0.5 for x in range(H)])
    ax.set_xticklabels(range(H))
    ax.set_xlim(0, H)
    ax.set_ylim(ctx.ext["fleet_size"] - 0.5, -0.75)
    ax.set_xlabel("time slot (bar length = tour cost / B; number above a bar = parcels in the tour)")
    ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=hatch[c], label=c.replace("_", " ") +
                             (" on board" if c != "standard" else " only")) for c in ("standard", "cold_chain", "hazmat")],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=7)
    save_fig(fig, "fig_t2_schedule", stamp)
