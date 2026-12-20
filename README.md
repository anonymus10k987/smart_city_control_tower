# Smart City Delivery Control Tower (CS-370 Semester Project)

Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)

Instance `692e1f34` (from `python oel_instance.py --project 503743 506156 505231`). OEL twists: fog, wind drift and the approved third twist, tidal fords.
The OEL delivery agent (package `deliveryagent`, copied unchanged from our OEL repo) is the core:
every task calls its `plan(start, goals)` and `cost(a, b)`.

| Task | Code | What it does |
|---|---|---|
| 1 Rival agent | `controltower/game.py` | 7x7 game window, Minimax and Alpha-Beta from scratch, our 5-feature evaluation, slip + replanning |
| 2 Fleet scheduling | `controltower/csp.py` | CSP with rules (a)-(f), backtracking + MRV + forward checking, min-conflicts |
| 3 Delivery risk | `controltower/risk.py` | city simulator, Bayesian network learned by counting, pgmpy exact inference, our rejection sampling, risk-aware costs |
| 4 Control tower | `controltower/sim.py`, `controltower/dispatcher.py` | daily loop with disruptions, rival, slips and charging; LLM dispatcher with 4 checked tools; C0/C1/C2 comparison |
| Dashboard | `dashboard/app.py` | Streamlit: map, routes, schedule, risk, rival game, dispatcher |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your Gemini key in .env (never commit .env)
```

The dispatcher uses Gemini (`gemini-3.5-flash-lite`, free tier) through the OpenAI-compatible API.
Other providers: set `DISPATCHER_PROVIDER` to `anthropic`, `groq`, `openai`, or `offline`
(a keyword parser, not an LLM, so everything runs without a key).

## One command

```bash
python run_all.py            # every table and figure (about 10 minutes)
python run_all.py --quick    # fewer games/days/seeds (about 2 minutes, for the viva)
python run_all.py --only csp # one task: rival | csp | risk | system
```

Outputs: `results/tables` (CSV + Markdown), `results/figures` (PNG + PDF), `report/generated`
(LaTeX tables), `results/console_log.txt`. Every output carries the member stamp.

## Viva: change a parameter and rerun

Everything is read from `config.json` at run time, and `--set` overrides any key:

```bash
python run_all.py --quick --set 'project.overrides={"fleet_size": 3}'
python run_all.py --quick --set 'project.overrides={"risk_lambda": 2.0, "slip_probability": 0.3}'
python run_all.py --quick --set 'overrides.start=[12,11]'          # OEL city change (depot)
python run_all.py --quick --set 'twists.wind_drift.schedule=["N","N","E","E"]'
python run_all.py --quick --third heavy_van                         # third twist (also CSP rule f)
```

## Dashboard

```bash
streamlit run dashboard/app.py
```

## Report

`report/Project_report_692e1f34.docx` is the submitted report (IEEE style, single column) and
`report/Project_report_692e1f34.pdf` is the same report exported to PDF. Every table and figure in it is
produced by `python run_all.py`.

## Repository layout

```
controltower/   Tasks 1-4 (game, csp, risk, sim, dispatcher) and the shared Context
deliveryagent/  OEL delivery agent (A* planner, twists), used through plan() and cost()
experiments/    one experiment script per task, called by run_all.py
dashboard/      Streamlit dashboard
tests_oel/      tests for the OEL core
results/        tables, figures and console logs from the last full run
report/         the report (Word + PDF) and generated LaTeX tables
config.json     every parameter; oel_instance.py is the instructor's instance generator
```

## Rules followed

All core algorithms are written from scratch (search, Minimax, Alpha-Beta, backtracking, forward
checking, min-conflicts, rejection sampling). pgmpy is used only to build the Bayesian network and
for exact inference.
