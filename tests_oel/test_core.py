"""Quick correctness checks: python -m pytest -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deliveryagent import heuristics as H, search as S
from deliveryagent.api import Planner, build_problem
from deliveryagent.instance import load_config, load_instance

cfg = load_config()
inst = load_instance(cfg)


def test_instance_loaded_at_runtime():
    assert inst.instance_id == "692e1f34" and inst.n == 20 and inst.start == (12, 10)


def test_optimal_algorithms_agree():
    P, _ = build_problem(inst)
    H.attach(P, "trm")
    assert abs(S.ucs(P).cost - S.astar(P).cost) < 1e-9
    assert S.bfs(P).depth == S.ids(P).depth


def test_trm_admissible_and_consistent():
    P, _ = build_problem(inst)
    hs = H.HeuristicSet(P)
    st, ed = H.explore_state_space(P)
    hstar = H.true_cost_to_go(st, ed, P)
    c = H.check_heuristic(hs.trm, st, ed, hstar)
    assert c["admissibility_violations"] == 0 and c["consistency_violations"] == 0


def test_api_plan_and_cost():
    p = Planner(inst)
    r = p.plan(inst.start, inst.stops)
    assert r.solved and set(inst.stops) <= set(r.cells)
    assert p.cost(inst.start, inst.stops[0]) > 0
