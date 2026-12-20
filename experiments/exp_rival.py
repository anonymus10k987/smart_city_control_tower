"""Task 1 experiments: node counts per depth, weight tuning, 30+ games with CIs, replanning."""
import json
import os

import numpy as np
import pandas as pd

from controltower.game import DEFAULT_WEIGHTS, FEATURES, Game, play, random_setup, wilson
from deliveryagent.stats import mean_ci
from deliveryagent.viz import draw_grid, terrain_legend
from experiments.common import OUT, log, plt, pm, save_fig, save_table

CANDIDATES = [
    DEFAULT_WEIGHTS,                 # our starting guess
    (10.0, 0.0, 0.0, 0.0, 0.0),      # progress only (ablation)
    (10.0, 4.0, 0.0, 0.0, 0.0),      # + keep away from the rival
    (10.0, 0.0, 4.0, 0.0, 0.0),      # + fuel margin
    (10.0, 2.0, 4.0, -6.0, 0.0),     # strong "rival ahead" penalty
    (10.0, 2.0, 4.0, -3.0, 3.0),     # + more mobility
    (6.0, 1.0, 8.0, -2.0, 1.0),      # fuel first
    (14.0, 3.0, 2.0, -3.0, 1.0),     # progress first
]


def run(ctx, quick=False):
    stamp = ctx.stamp
    log("\n=== Task 1: rival agent (" + ctx.ext["adversary"] + f", depth {ctx.ext['adversary_search_depth']}, "
        f"slip {ctx.ext['slip_probability']}) ===")
    rc = ctx.pc["rival"]

    # ---- 1. nodes searched per depth (same 10 positions for every method)
    pos = [random_setup(ctx, np.random.default_rng(500 + i)) for i in range(10)]
    max_d = 5 if quick else 6
    rows = []
    for d in range(1, max_d + 1):
        counts = {"minimax": [], "alphabeta": [], "alphabeta_noorder": []}
        for v, r, g in pos:
            G = Game(ctx, v, r, g)
            s = G.initial()
            vm, _, n1 = G.search(s, d, True, "minimax")
            va, _, n2 = G.search(s, d, True, "alphabeta")
            G.nodes = 0
            vn, _ = G.alphabeta(s, d, True, order=False)
            n3 = G.nodes
            assert abs(vm - va) < 1e-6 and abs(vm - vn) < 1e-6, "alpha-beta must return the minimax value"
            counts["minimax"].append(n1)
            counts["alphabeta"].append(n2)
            counts["alphabeta_noorder"].append(n3)
        mm, ab, an = (float(np.mean(counts[k])) for k in ("minimax", "alphabeta", "alphabeta_noorder"))
        rows.append({"depth (plies)": d, "Minimax nodes": mm, "Alpha-Beta nodes": ab,
                     "Alpha-Beta, no ordering": an, "saved (%)": 100 * (1 - ab / mm)})
    df = pd.DataFrame(rows)
    save_table(df, "t1_nodes_per_depth", "Mean nodes searched from 10 fixed positions (same value returned)", stamp,
               floatfmt=".0f")
    fig, ax = plt.subplots(figsize=(3.3, 3.5))
    ax.semilogy(df["depth (plies)"], df["Minimax nodes"], "k-o", ms=3.5, lw=1, label="Minimax")
    ax.semilogy(df["depth (plies)"], df["Alpha-Beta, no ordering"], "k:^", ms=3.5, lw=1, label="Alpha-Beta (no ordering)")
    ax.semilogy(df["depth (plies)"], df["Alpha-Beta nodes"], "k--s", ms=3.5, lw=1, label="Alpha-Beta (ordered)")
    ax.set_xlabel("search depth (plies)")
    ax.set_ylabel("nodes searched (log)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    save_fig(fig, "fig_t1_nodes", stamp)

    # ---- 2. weight tuning (vehicle depth 2, where the evaluation matters most)
    n_tune = 20 if quick else 30
    setups = [random_setup(ctx, np.random.default_rng(1000 + i)) for i in range(n_tune)]
    rows = []
    for w in CANDIDATES:
        res = {"win": 0, "draw": 0, "loss": 0}
        fuel = []
        for i, (v, r, g) in enumerate(setups):
            o = play(Game(ctx, v, r, g, weights=w), vehicle_depth=2, seed=i)
            res[o["outcome"]] += 1
            fuel.append(o["fuel_left"])
        rows.append({"weights (f1..f5)": "(" + ", ".join(f"{x:g}" for x in w) + ")", "wins": res["win"],
                     "draws": res["draw"], "losses": res["loss"], "score": res["win"] - res["loss"],
                     "mean fuel left": float(np.mean(fuel)), "_w": w})
    best = max(rows, key=lambda r: (r["score"], r["mean fuel left"]))
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_w"} for r in rows])
    save_table(df, "t1_weight_tuning", f"Weight tuning: {n_tune} games each, vehicle depth 2 vs rival depth "
               f"{ctx.ext['adversary_search_depth']}", stamp, floatfmt=".1f")
    weights = best["_w"]
    with open(os.path.join(OUT, "tuned_weights.json"), "w") as f:
        json.dump({"stamp": stamp, "features": FEATURES, "weights": weights}, f, indent=2)
    log(f"chosen weights {weights} (features {FEATURES})")

    # ---- 3. main games: tuned weights, vehicle depth from config, rival depth from the instance
    n_games = 30 if quick else rc["n_games"]
    rows = []
    games = []
    for slip in (0.0, ctx.ext["slip_probability"]):
        res = {"win": 0, "draw": 0, "loss": 0}
        rep, turns, rate = [], [], []
        for i in range(n_games):
            v, r, g = random_setup(ctx, np.random.default_rng(2000 + i))
            o = play(Game(ctx, v, r, g, weights=weights), slip=slip, seed=3000 + i, record=(i == 0))
            res[o["outcome"]] += 1
            rep.append(o["replans"])
            turns.append(o["turns"])
            rate.append(o["replans"] / max(o["turns"], 1))
            if slip > 0:
                games.append(o)
        for k in ("win", "draw", "loss"):
            p, lo, hi = wilson(res[k], n_games)
            rows.append({"slip": slip, "outcome": k, "games": res[k], "rate": p, "95% CI": f"[{lo:.2f}, {hi:.2f}]"})
        m, h, _ = mean_ci(rep)
        mt, ht, _ = mean_ci(turns)
        mr, hr, _ = mean_ci(rate)
        rows.append({"slip": slip, "outcome": "replans/game", "games": n_games, "rate": m, "95% CI": f"± {h:.2f}"})
        rows.append({"slip": slip, "outcome": "turns replanned (%)", "games": n_games, "rate": 100 * mr,
                     "95% CI": f"± {100 * hr:.1f}"})
        log(f"slip {slip}: mean turns {pm(mt, ht)}")
    df = pd.DataFrame(rows)
    save_table(df, "t1_games", f"{n_games} games per setting (tuned weights, vehicle depth {rc['vehicle_depth']}, "
               f"rival {ctx.ext['adversary']} depth {ctx.ext['adversary_search_depth']}); Wilson 95% CI", stamp,
               floatfmt=".2f")

    # ---- 4. figure: one game
    v, r, g = random_setup(ctx, np.random.default_rng(2000))
    G = Game(ctx, v, r, g, weights=weights)
    o = play(G, seed=3000, record=True)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from experiments import maps
    nfr = len(o["moves"]) + 1
    ncol = 4 if nfr <= 8 else 5
    nrow = -(-nfr // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.62 * ncol, 1.72 * nrow + 0.35))
    maps.game_strip(list(np.ravel(axes)), G, o)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", mfc="black", mec="black", ms=6, label="our vehicle"),
               Line2D([], [], ls="", marker="o", mfc="white", mec="#555555", ms=6, mew=1.3, label=f"rival ({G.rival_type})"),
               Line2D([], [], ls="", marker="s", mfc="none", mec="black", ms=7, mew=1.3, label="goal (customer)"),
               Line2D([], [], color="black", lw=1.2, label="vehicle move"),
               Line2D([], [], color="black", lw=1.2, ls=(0, (3, 2)), label="slipped move"),
               Line2D([], [], color="#808080", lw=1.1, label="rival move"),
               maps.terrain_handles()[-1]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=7, frameon=False,
               fontsize=6.3, handlelength=1.6, columnspacing=1.0)
    fig.suptitle(f"One game in the {G.w}x{G.w} window (rows {G.r0}-{G.r0 + G.w - 1}, columns {G.c0}-{G.c0 + G.w - 1}): "
                 f"{o['outcome']} in {o['turns']} turns with {o['slips']} slips", fontsize=7.8, y=0.995)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.9, bottom=0.1, wspace=0.12, hspace=0.32)
    story = []
    for m in o["moves"]:
        story.append(f"t{m['turn']}: planned {m['planned'][0]}, did {m['done'][0]}" + (" (slip)" if m["slipped"] else ""))
    log("game figure: " + "; ".join(story))
    save_fig(fig, "fig_t1_game", stamp)
    return {"weights": weights}
