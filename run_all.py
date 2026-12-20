"""Reproduce every table and figure of the project report with one command.

    python run_all.py                    # everything (about 5-10 minutes)
    python run_all.py --quick            # fewer games/days/seeds (viva: about 1-2 minutes)
    python run_all.py --only csp         # one task: rival | csp | risk | system
    python run_all.py --set project.overrides='{"fleet_size": 3}'      # viva parameter change
    python run_all.py --set project.overrides='{"risk_lambda": 2.0}'
    python run_all.py --third heavy_van  # plug in another third twist (also changes CSP rule f)
    python run_all.py --provider anthropic   # dispatcher LLM (needs a key, see README)

Outputs: results/tables (CSV + Markdown), results/figures (PNG + PDF), report/generated
(LaTeX tables), results/console_log.txt. Every output carries the member stamp.
"""
import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
warnings.filterwarnings("ignore")

from controltower.common import Context  # noqa: E402
from experiments import exp_csp, exp_risk, exp_rival, exp_system  # noqa: E402
from experiments.common import flush_log, log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], help="key.path=JSON value")
    ap.add_argument("--third", default=None, help="tidal_fords | heavy_van | priority_deadline | none")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None, choices=["rival", "csp", "risk", "system"])
    ap.add_argument("--provider", default=None, help="dispatcher: offline | anthropic | gemini | groq | openai")
    args = ap.parse_args()
    sets = list(args.set)
    if args.third:
        sets.append(f"twists.third_twist.name={json.dumps(None if args.third == 'none' else args.third)}")
    t0 = time.time()
    ctx = Context(args.config, sets)
    log(ctx.describe())
    only = args.only
    if only in (None, "rival"):
        exp_rival.run(ctx, args.quick)
    if only in (None, "csp"):
        exp_csp.run(ctx, args.quick)
    rm = None
    if only in (None, "risk", "system"):
        rm = exp_risk.run(ctx, args.quick)
    if only in (None, "system"):
        exp_system.run(ctx, rm, args.quick, provider=args.provider)
    log(f"\nDone in {time.time() - t0:.1f} s")
    log(ctx.stamp)
    flush_log(ctx.stamp, suffix=f"_{only}" if only else "")


if __name__ == "__main__":
    main()
