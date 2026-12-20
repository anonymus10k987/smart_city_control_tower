"""Task 4 experiments: C0 / C1 / C2 over simulated days, the dispatcher's 10 requests, day figure."""
import json
import os

import numpy as np
import pandas as pd

from controltower.dispatcher import TEST_REQUESTS, Dispatcher, score_call
from controltower.sim import CONFIGS, EXTRA_CONFIGS, DaySim
from deliveryagent.stats import mean_ci
from deliveryagent.viz import draw_grid
from experiments.common import OUT, log, plt, pm, save_fig, save_table, fade_terrain


def run(ctx, rm, quick=False, provider=None):
    stamp = ctx.stamp
    log("\n=== Task 4: integrated control tower ===")
    n_days = 4 if quick else ctx.pc["sim"]["n_days"]
    allres = []
    for cfg in CONFIGS + EXTRA_CONFIGS:
        for d in range(n_days):
            r = DaySim(ctx, rm, cfg, d, record=False).run()
            allres.append(r)
        log(f"{cfg}: {n_days} days simulated")
    df = pd.DataFrame(allres)
    df.to_csv(os.path.join(OUT, "tables", "t4_days_raw.csv"), index=False)
    rows = []
    for cfg in CONFIGS + EXTRA_CONFIGS:
        sub = df[df["config"] == cfg]
        row = {"config": cfg}
        for col, name, dg in (("on_time_rate", "on-time rate (%)", 1), ("route_cost", "route cost", 0),
                              ("interceptions", "interceptions", 2), ("slips", "slips", 1),
                              ("reschedules", "reschedules", 1)):
            vals = sub[col] * (100 if col == "on_time_rate" else 1)
            m, h, _ = mean_ci(vals)
            row[name] = pm(m, h, dg)
        rows.append(row)
    save_table(pd.DataFrame(rows), "t4_configs",
               f"C0 / C1 / C2 over {n_days} simulated days with the three disruptions, mean ± 95% CI", stamp)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
    for ax, (col, lab, f) in zip(axes, (("on_time_rate", "on-time rate (%)", 100), ("route_cost", "route cost", 1),
                                        ("interceptions", "interceptions/day", 1))):
        ms, hs = [], []
        for cfg in CONFIGS:
            m, h, _ = mean_ci(df[df["config"] == cfg][col] * f)
            ms.append(m)
            hs.append(h)
        ax.bar(CONFIGS, ms, yerr=hs, color=["white", "#bdbdbd", "#525252"], edgecolor="black", lw=0.6,
               capsize=3, error_kw=dict(lw=0.7))
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout()
    save_fig(fig, "fig_t4_configs", stamp)

    day_figure(ctx, rm, stamp)

    # ---- dispatcher
    D = Dispatcher(ctx, rm, provider=provider)
    rows = []
    logs = []
    for i, (req, tool, exp) in enumerate(TEST_REQUESTS, 1):
        lg = D.ask(req)
        verdict = score_call(lg, tool, exp)
        first = lg["calls"][0] if lg["calls"] else None
        rows.append({"#": i, "request": req, "expected": tool or "ask/refuse",
                     "chosen": first["tool"] if first else "-",
                     "arguments": json.dumps(first["args"]) if first else "-",
                     "check": "; ".join(first["errors"]) if first and first["errors"] else ("ok" if first else "-"),
                     "verdict": verdict})
        logs.append({k: v for k, v in lg.items()})
    df = pd.DataFrame(rows)
    save_table(df, "t4_dispatcher", f"Dispatcher on 10 plain-language requests (provider: {D.provider})", stamp,
               colfmt="rp{5.6cm}llp{6.2cm}lp{3.0cm}")
    with open(os.path.join(OUT, f"dispatcher_log_{D.provider}.json"), "w") as f:
        json.dump({"stamp": stamp, "provider": D.provider,
                   "runs": [{k: v for k, v in l.items()} for l in logs]}, f, indent=1, default=str)
    return df


def day_figure(ctx, rm, stamp):
    """One recorded day (C2) for the figure; each tour drawn on its own."""
    S = DaySim(ctx, rm, "C2", 0, record=True)
    S.run()
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    draw_grid(ax, ctx.grid, ctx.depot, [], ctx.inst.terrain_cost, show_ids=False)
    n = ctx.grid.shape[0]
    fade_terrain(ax, ctx.grid)
    styles = ["-", "--", ":", "-."]
    seen = set()
    for p in S.trace["paths"]:
        v = p["vehicle"]
        cells = p["cells"]
        segs, cur = [], [cells[0]]
        for c0, c1 in zip(cells[:-1], cells[1:]):
            if abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) > 1:   # not a single step (rival game end, drift): new segment
                segs.append(cur)
                cur = []
            cur.append(c1)
        segs.append(cur)
        for k, sg in enumerate(segs):
            ax.plot([c for _, c in sg], [r for r, _ in sg], color="black", ls=styles[v % 4], lw=1.3, zorder=3,
                    label=f"vehicle {v}" if v not in seen else None)
            seen.add(v)
    rv = [c for _, c in S.trace["rival"]][::5]
    if rv:
        ax.plot([c for _, c in rv], [r for r, _ in rv], "x", color="#555555", ms=3, zorder=3, label="rival (sampled)")
    for a in ctx.addresses:
        ax.plot(a[1], a[0], "s", mfc="white", mec="black", ms=3, zorder=4)
    ax.set_title(f"Day 0, C2: on-time {S.result['on_time_rate'] * 100:.0f}%, {S.result['interceptions']} interceptions")
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: l[i])
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=3, frameon=False, fontsize=6.5)
    save_fig(fig, "fig_t4_day", stamp)
    with open(os.path.join(OUT, "day0_C2_log.txt"), "w") as f:
        f.write(stamp + "\n" + "\n".join(S.log) + "\n" + json.dumps(S.result, default=float) + "\n" + stamp + "\n")
