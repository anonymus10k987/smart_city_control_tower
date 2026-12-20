"""Task 3 experiments: network graph, learned tables, exact vs rejection sampling, route change."""
import numpy as np
import pandas as pd

from controltower.risk import QUERIES, RiskModel, resolve_query
from deliveryagent.viz import draw_grid, terrain_legend
import os

from experiments.common import GEN, log, plt, save_fig, save_table


def wide_table(df, path):
    """The 24-row congestion table as two 12-row blocks side by side (LaTeX)."""
    half = (len(df) + 1) // 2
    cols = list(df.columns)
    head = " & ".join(r"\textbf{" + c + "}" for c in cols)
    lines = [r"\begin{tabular}{" + "lcccrrrr" + "|" + "lcccrrrr" + "}", r"\toprule", head + " & " + head + r" \\",
             r"\midrule"]
    def cells(r):
        return [str(r[c]) if not isinstance(r[c], float) else f"{r[c]:.2f}" for c in cols]
    for i in range(half):
        a = cells(df.iloc[i])
        b = cells(df.iloc[half + i]) if half + i < len(df) else [""] * len(cols)
        lines.append(" & ".join(a + b) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines).replace("_", r"\_") + "\n")


def draw_graph(rm, stamp):
    pos = {"Weather": (0.0, 2.0), "RushHour": (0.65, 3.1), rm.c1: (1.95, 3.1), rm.c2: (2.6, 2.0),
           "Congestion": (1.3, 1.0), "Delay": (0.35, 0.0)}
    fig, ax = plt.subplots(figsize=(3.4, 3.7))
    boxes = {}
    for name, (x, y) in pos.items():
        states = "/".join(rm.states[name])
        boxes[name] = ax.text(x, y, f"{name}\n({states})", ha="center", va="center", fontsize=7.5, zorder=3,
                              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=0.8))
    fig.canvas.draw()
    for x, pa in rm.parents.items():
        for p in pa:
            ax.annotate("", xy=pos[x], xytext=pos[p], zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=10,
                                        patchA=boxes[p].get_bbox_patch(), patchB=boxes[x].get_bbox_patch(),
                                        shrinkA=1, shrinkB=1))
    ax.set_xlim(-0.8, 3.4)
    ax.set_ylim(-0.4, 3.5)
    ax.axis("off")
    save_fig(fig, "fig_t3_network", stamp)


def run(ctx, quick=False):
    stamp = ctx.stamp
    log("\n=== Task 3: delivery risk (Bayesian network) ===")
    rm = RiskModel(ctx)
    log(f"simulator runs used for counting: {len(rm.data)}; Laplace alpha {rm.alpha}")
    draw_graph(rm, stamp)

    # ---- learned tables
    rows = []
    for x in ("Weather", "RushHour", rm.c1, rm.c2):
        rows.append({"table": f"P({x})", "condition": "-",
                     **{s: rm.cpt[x][i] for i, s in enumerate(rm.states[x])}})
    df = pd.DataFrame(rows).fillna("")
    save_table(df, "t3_cpt_roots", "Root tables estimated by counting", stamp, floatfmt=".3f")
    rows = []
    n = rm.parent_counts("Congestion")
    for w in range(3):
        for r in range(2):
            for a in range(2):
                for b in range(2):
                    p = rm.cpt["Congestion"][w, r, a, b]
                    rows.append({"Weather": rm.states["Weather"][w], "Rush": "ny"[r], rm.c1[:9]: "ny"[a],
                                 rm.c2[:9]: "ny"[b], "N": int(n[w, r, a, b]),
                                 "low": p[0], "medium": p[1], "high": p[2]})
    df = pd.DataFrame(rows)
    wide_table(df, os.path.join(GEN, "t3_cpt_congestion_wide.tex"))
    save_table(df, "t3_cpt_congestion", "P(Congestion | Weather, RushHour, causes) by counting (N = samples)",
               stamp, floatfmt=".2f")
    rows = []
    n = rm.parent_counts("Delay")
    for g in range(3):
        for w in range(3):
            rows.append({"Congestion": rm.states["Congestion"][g], "Weather": rm.states["Weather"][w],
                         "N": int(n[g, w]), "P(delay=yes)": rm.cpt["Delay"][g, w][1]})
    save_table(pd.DataFrame(rows), "t3_cpt_delay", "P(Delay | Congestion, Weather) by counting", stamp,
               floatfmt=".3f")

    # ---- exact vs rejection sampling
    rows = []
    seeds = range(5 if quick else 20)
    for name, var, ev, why in QUERIES:
        v, e = resolve_query(rm, var, ev)
        target = "yes" if "yes" in rm.states[v] else rm.states[v][-1]
        ex = rm.exact(v, e)[target]
        row = {"query": name, "question": f"P({v}={target} | " + ", ".join(f"{k}={x}" for k, x in e.items()) + ")",
               "exact": ex}
        for N in (1000, 100000):
            est, acc, errs = [], [], []
            for sd in seeds:
                r, a = rm.rejection(v, e, N, seed=sd)
                if a:
                    est.append(r[target])
                    errs.append(abs(r[target] - ex))
                acc.append(a)
            row[f"RS {N // 1000}k"] = float(np.mean(est)) if est else float("nan")
            row[f"|err| {N // 1000}k"] = float(np.mean(errs)) if errs else float("nan")
            row[f"kept {N // 1000}k"] = int(round(float(np.mean(acc))))
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df, "t3_queries", f"Exact inference (pgmpy VE) vs our rejection sampling, mean over {len(seeds)} seeds",
               stamp, floatfmt=".3f", colfmt="llrrrrrrr")
    a, b = df.loc[df["query"] == "Q4a", "exact"].item(), df.loc[df["query"] == "Q4b", "exact"].item()
    log(f"explaining away: P({rm.c1}=yes | congestion high) = {a:.3f} -> {b:.3f} once {rm.c2}=yes is observed")

    # ---- route that changes because of risk
    example = route_change_example(ctx, rm)
    if example:
        base, risky, info = example
        from experiments import maps
        fig, ax = plt.subplots(figsize=(3.4, 3.7))
        maps.base_map(ax, ctx.grid)
        zm = ctx.zone_map()
        top = max(info["zone_risk"].values())
        hot = np.zeros(ctx.grid.shape)
        for z, p in info["zone_risk"].items():
            if p >= top - 1e-9:
                hot[zm == z] = 1.0
        maps.zone(ax, hot > 0.5)
        maps.route(ax, risky.cells, color="#9a9a9a", lw=4.2, z=3)
        maps.route(ax, base.cells, color="black", lw=1.4, z=4)
        maps.marker(ax, ctx.depot, "start", size=7)
        maps.marker(ax, info["goal"], "goal", size=6)
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_title(f"Slot {info['slot']}: riskiest zone {info['hot_zone']} (P(delay) = {top:.2f})", fontsize=8)
        from matplotlib.patches import Patch
        handles = [maps.line_handle(f"plain-cost route (cost {info['base_cost']:.1f})", lw=1.4),
                   maps.line_handle(f"risk-aware route ({info['risk_true_cost']:.1f} plain, {risky.cost:.1f} with risk)",
                                    color="#9a9a9a", lw=4.2),
                   Patch(facecolor="white", edgecolor="#4d4d4d", hatch="////", linewidth=0.8,
                         label="riskiest zone"),
                   maps.marker_handle("start", "depot"), maps.marker_handle("goal", "customer")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False,
                  fontsize=6.5, handlelength=2.2)
        save_fig(fig, "fig_t3_route_change", stamp)
        save_table(pd.DataFrame([{k: (str(v) if isinstance(v, (dict, tuple)) else v) for k, v in info.items()}]),
                   "t3_route_change", "Route change caused by risk-aware costs", stamp, tex=False)
    return rm


def route_change_example(ctx, rm):
    """Find a (day, slot, address) where the risk-aware route differs from the plain one."""
    for d in range(40):
        rng = np.random.default_rng(900 + d)
        day = rm.sim.day(rng)
        for slot in rm.sim.rush_slots:
            mult, zr = rm.multiplier(day, slot)
            if max(zr.values()) - min(zr.values()) < 0.2:
                continue
            P = ctx.risk_planner(mult)
            for a in ctx.addresses:
                base = ctx.planner.plan(ctx.depot, [a])
                risky = P.plan(ctx.depot, [a])
                if base.cells != risky.cells and len(base.cells) > 8:
                    true = 0.0
                    from deliveryagent.world import DeliveryProblem
                    prob = DeliveryProblem(ctx.planner.world, ctx.depot, [a])
                    s = prob.initial()
                    for act in risky.actions:
                        s, c = prob.step(s, act)
                        true += c
                    hot = max(zr, key=zr.get)
                    return base, risky, {"day": d, "slot": slot, "goal": a, "zone_risk": zr, "hot_zone": hot,
                                         "base_cost": base.cost, "risk_true_cost": true}
    return None
