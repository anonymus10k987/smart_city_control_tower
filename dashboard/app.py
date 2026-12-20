"""Smart City Delivery Control Tower: Streamlit dashboard.

    streamlit run dashboard/app.py

Tabs: Day (map, routes, rival, events), Schedule, Risk, Rival game, Dispatcher.
Every screen shows the member stamp at the top and the bottom.
"""
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from controltower.common import ZONES, Context  # noqa: E402
from controltower.dispatcher import Dispatcher  # noqa: E402
from controltower.game import Game, play, random_setup  # noqa: E402
from controltower.risk import RiskModel  # noqa: E402
from controltower.sim import CONFIGS, DaySim  # noqa: E402
from deliveryagent.viz import BLUE, draw_grid, plt, terrain_legend  # noqa: E402

st.set_page_config(page_title="Smart City Control Tower", layout="wide")


@st.cache_resource
def load(sets_json):
    ctx = Context(sets=json.loads(sets_json))
    rm = RiskModel(ctx)
    return ctx, rm


def stamp_bar(ctx):
    st.markdown(f"<div style='color:{BLUE};font-size:0.85rem;border-bottom:1px solid #ccc;padding:2px 0'>"
                f"{ctx.stamp}</div>", unsafe_allow_html=True)


def stamped(fig, ctx):
    fig.text(0.5, 0.0, ctx.stamp, ha="center", va="top", fontsize=6.5, color=BLUE)
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Control tower")
lam = st.sidebar.number_input("risk λ (instance value if 0)", 0.0, 5.0, 0.0, 0.1)
third = st.sidebar.selectbox("third twist", ["tidal_fords", "heavy_van", "priority_deadline", "none"])
sets = [f"twists.third_twist.name={json.dumps(None if third == 'none' else third)}"]
if lam > 0:
    sets.append(f'project.overrides={json.dumps({"risk_lambda": lam})}')
ctx, rm = load(json.dumps(sets))
day = st.sidebar.number_input("day", 0, 99, 0)
config = st.sidebar.selectbox("configuration", CONFIGS, index=2)
disrupt = st.sidebar.checkbox("disruptions on", True)
rival_on = st.sidebar.checkbox("rival on", True)

stamp_bar(ctx)
st.title("Smart City Delivery Control Tower")
st.caption(f"Instance {ctx.inst.instance_id} · {ctx.n}x{ctx.n} city · depot {ctx.depot} · fleet "
           f"{ctx.ext['fleet_size']} x {ctx.ext['vehicle_capacity']} · rival {ctx.ext['adversary']} · "
           f"λ = {ctx.ext['risk_lambda']} · third twist {ctx.third}")


@st.cache_data(show_spinner="Simulating the day...")
def run_day(sets_json, day, config, disrupt, rival_on):
    c, r = load(sets_json)
    S = DaySim(c, r, config, day, disruptions_on=disrupt, rival_on=rival_on, record=True)
    res = S.run()
    return res, S.trace, S.log, S.situation


res, trace, daylog, situation = run_day(json.dumps(sets), int(day), config, disrupt, rival_on)
tabs = st.tabs(["Day", "Schedule", "Risk", "Rival game", "Dispatcher"])

# ------------------------------------------------------------------ Day
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("on-time rate", f"{res['on_time_rate'] * 100:.0f}%")
    c2.metric("route cost", f"{res['route_cost']:.0f}")
    c3.metric("rival interceptions", res["interceptions"])
    c4.metric("reschedules", res["reschedules"])
    slot = st.slider("show slot", 0, ctx.ext["horizon_slots"] - 1, 0)
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(5, 5))
        draw_grid(ax, ctx.grid, ctx.depot, [], ctx.inst.terrain_cost, show_ids=False)
        styles = ["-", "--", ":", "-."]
        for p in trace["paths"]:
            if p["slot"] == slot:
                cells = p["cells"]
                v = p["vehicle"]
                off = 0.14 * (v - 1.5)   # small per-vehicle offset so shared streets show every route
                ax.plot([c + off for _, c in cells], [r + off for r, _ in cells], color=["#000000", "#5a5a5a", "#8f8f8f", "#2b2b2b"][v % 4],
                        ls="-", marker=["o", "s", "^", "D"][v % 4], ms=2.2, markevery=4, lw=1.4, label=f"V{p['vehicle']} ({len(p['parcels'])} parcels)")
        rv = [c for s, c in trace["rival"] if s == slot]
        if rv:
            ax.plot([c for _, c in rv], [r for r, _ in rv], "-", color="#9a9a9a", lw=0.9, label="rival trail (this slot)")
            ax.plot(rv[-1][1], rv[-1][0], "X", color="black", ms=9, label="rival now")
        for a in ctx.addresses:
            ax.plot(a[1], a[0], "s", mfc="white", mec="black", ms=3.5)
        terrain_legend(ax, ctx.inst.terrain_cost, loc="upper left", anchor=(1.01, 1.0))
        ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=7)
        st.pyplot(stamped(fig, ctx))
    with right:
        st.subheader("Events")
        st.dataframe(pd.DataFrame(trace["events"]), hide_index=True, width='stretch')
        st.subheader("Log")
        st.text("\n".join(daylog[-40:]))

# ------------------------------------------------------------------ Schedule
with tabs[1]:
    sched = pd.DataFrame(trace["schedule"])
    st.dataframe(sched, hide_index=True, width='stretch')
    fig, ax = plt.subplots(figsize=(7, 2.4))
    for p in trace["paths"]:
        ax.barh(p["vehicle"], p["end"] - p["start"], left=p["start"], height=0.6, color="white", edgecolor="black")
        ax.text(p["start"] + 0.05, p["vehicle"], str(len(p["parcels"])), va="center", fontsize=7)
    ax.set_yticks(range(ctx.ext["fleet_size"]))
    ax.set_yticklabels([f"V{v}" for v in range(ctx.ext["fleet_size"])])
    ax.set_xlabel("time (slots); number = parcels in the tour")
    ax.invert_yaxis()
    st.pyplot(stamped(fig, ctx))

# ------------------------------------------------------------------ Risk
with tabs[2]:
    rslot = st.slider("slot", 0, ctx.ext["horizon_slots"] - 1, 2, key="riskslot")
    zr = trace["risk"].get(rslot) or rm.zone_risk(situation, rslot)
    w = rm.states["Weather"][situation["weather"]]
    st.write(f"Weather today: **{w}**; {rm.c1} in zones: "
             f"{[z for z, v in situation[rm.c1].items() if v] or 'none'}; rush hour: {rslot in rm.sim.rush_slots}")
    df = pd.DataFrame([{"zone": z, "P(delay)": round(p, 3), "cost factor": round(1 + ctx.ext['risk_lambda'] * p, 3)}
                       for z, p in zr.items()])
    left, right = st.columns(2)
    left.dataframe(df, hide_index=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    zm = ctx.zone_map()
    m = np.zeros(ctx.grid.shape)
    for z, p in zr.items():
        m[zm == z] = p
    m[ctx.grid < 0] = np.nan
    im = ax.imshow(m, cmap="Greys", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, label="P(delay)")
    right.pyplot(stamped(fig, ctx))
    st.subheader("Ask the network")
    cols = st.columns(4)
    evs = {}
    for col, var in zip(cols, ["Weather", "RushHour", rm.c1, rm.c2]):
        choice = col.selectbox(var, ["(unknown)"] + rm.states[var], key=f"ev_{var}")
        if choice != "(unknown)":
            evs[var] = choice
    q = rm.exact("Delay", evs)
    st.write(f"P(Delay = yes | {evs or 'nothing'}) = **{q['yes']:.3f}**")

# ------------------------------------------------------------------ Rival game
with tabs[3]:
    seed = st.number_input("game seed", 0, 999, 0)
    depth = st.slider("vehicle depth (plies)", 1, 6, ctx.pc["rival"]["vehicle_depth"])
    v, r, g = random_setup(ctx, np.random.default_rng(2000 + int(seed)))
    G = Game(ctx, v, r, g)
    o = play(G, vehicle_depth=depth, seed=3000 + int(seed), record=True)
    st.write(f"Outcome: **{o['outcome']}** in {o['turns']} turns · slips {o['slips']} · replans {o['replans']} · "
             f"nodes searched {o['vehicle_nodes'] + o['rival_nodes']} · weights {G.weights}")
    nturn = len(o["moves"])
    k = st.slider("turn", 0, nturn, nturn)
    from experiments import maps
    fig, ax = plt.subplots(figsize=(3.6, 3.8))
    maps.game_strip([ax], G, o, only=k)
    ax.tick_params(labelsize=8)
    ax.set_xticks(range(G.w)); ax.set_yticks(range(G.w))
    ax.set_xticklabels(range(G.c0, G.c0 + G.w)); ax.set_yticklabels(range(G.r0, G.r0 + G.w))
    ax.title.set_fontsize(9)
    gcol, tcol = st.columns([1, 1])
    with gcol:
        st.pyplot(stamped(fig, ctx))
    with tcol:
        st.markdown("**Turns so far** (map: black dot = our vehicle, grey ring = rival, square = goal, dashed arrow = slip)")
        tr = o["trace"]
        rows = [{"turn": 0, "vehicle planned": "-", "vehicle did": "start", "slip": "",
                 "vehicle at": str(tr[0][0]), "rival at": str(tr[0][1])}]
        for m in o["moves"][:k]:
            t = m["turn"]
            vi, ri = 2 * t - 1, min(2 * t, len(tr) - 1)
            rows.append({"turn": t, "vehicle planned": m["planned"][0], "vehicle did": m["done"][0],
                         "slip": "yes" if m["slipped"] else "", "vehicle at": str(tr[vi][0]),
                         "rival at": str(tr[ri][1]) if 2 * t < len(tr) else "(game over)"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

# ------------------------------------------------------------------ Dispatcher
with tabs[4]:
    provider = st.selectbox("LLM provider", ["offline", "anthropic", "gemini", "groq", "openai"])
    st.caption("offline = keyword parser (not an LLM). Other providers read their API key from the environment.")
    req = st.text_input("Request", "Is the east corridor risky now?")
    if st.button("Send"):
        try:
            D = Dispatcher(ctx, rm, provider=provider)
            lg = D.ask(req)
        except Exception as e:
            lg = {"calls": [], "answer": "", "error": f"{type(e).__name__}: {e}"}
        if lg.get("answer"):
            st.info(lg["answer"])
        for c in lg["calls"]:
            st.write(f"**{c['tool']}** {json.dumps(c['args'])}")
            if c["errors"]:
                st.error("Rejected by the argument check: " + "; ".join(c["errors"]))
                continue
            st.success("Schema check and grounding check passed")
            full = c.get("full_result") or {}
            jcol, mcol = st.columns([1, 1])
            with jcol:
                st.json(c["result"], expanded=1)
            if isinstance(full, dict) and full.get("cells"):
                fig, ax = plt.subplots(figsize=(4, 4))
                draw_grid(ax, ctx.grid, ctx.depot, ctx.inst.stops, ctx.inst.terrain_cost)
                cells = full["cells"]
                ax.plot([c_[1] for c_ in cells], [c_[0] for c_ in cells], "k-", lw=1.5)
                with mcol:
                    st.pyplot(stamped(fig, ctx))
        if lg.get("error"):
            st.error(lg["error"])

stamp_bar(ctx)
