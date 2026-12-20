"""Task 4 experiments: C0 / C1 / C2 over simulated days, the dispatcher's 10 requests, day figure."""
import json
import os

import numpy as np
import pandas as pd

from controltower.dispatcher import TEST_REQUESTS, Dispatcher, score_call
from controltower.sim import CONFIGS, EXTRA_CONFIGS, DaySim
from deliveryagent.stats import mean_ci
from deliveryagent.viz import draw_grid
from experiments.common import OUT, log, plt, pm, save_fig, save_table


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
    from experiments import maps
    addr = {p.pid: p.addr for p in S.parcels}
    nv = ctx.ext["fleet_size"]
    fig, axes = plt.subplots(1, nv, figsize=(1.62 * nv, 2.15))
    for v, ax in enumerate(axes):
        maps.base_map(ax, ctx.grid)
        tours = [p for p in S.trace["paths"] if p["vehicle"] == v]
        stops = {addr[q] for p in tours for q in p["parcels"] if q in addr}
        for p in tours:
            maps.route(ax, p["cells"], color="black", lw=1.3)
        for st in stops:
            maps.marker(ax, st, "stop", size=4)
        maps.marker(ax, ctx.depot, "start", size=6)
        pl = lambda k, w: f"{k} {w}" + ("" if k == 1 else "s")
        ax.set_title(f"Vehicle {v}: {pl(len(tours), 'tour')}, {pl(len(stops), 'stop')}", fontsize=7.5, pad=3)
        if v:
            ax.set_yticklabels([])
    axes[0].set_ylabel("row", fontsize=7)
    handles = maps.terrain_handles(ctx.inst.terrain_cost) + [
        maps.line_handle("route", lw=1.3), maps.marker_handle("start", "depot"),
        maps.marker_handle("stop", "delivery address", size=4)]
    fig.text(0.5, 0.105, "column", ha="center", fontsize=7)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=8, frameon=False,
               fontsize=6.5, handlelength=1.4, columnspacing=1.0)
    fig.suptitle(f"Day 0 under C2: on-time {S.result['on_time_rate'] * 100:.0f}%, "
                 f"{S.result['interceptions']} rival interception(s)", fontsize=8, y=0.995)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.86, bottom=0.2, wspace=0.06)
    save_fig(fig, "fig_t4_day", stamp)
    with open(os.path.join(OUT, "day0_C2_log.txt"), "w") as f:
        f.write(stamp + "\n" + "\n".join(S.log) + "\n" + json.dumps(S.result, default=float) + "\n" + stamp + "\n")
