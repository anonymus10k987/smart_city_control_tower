"""Builds the twist objects named by the instance and config.json."""
from .fog import Fog
from .third_options import OPTIONS as THIRD_OPTIONS
from .wind import WindDrift

TRANSITION_TWISTS = {"wind_drift": WindDrift}
OBSERVATION_TWISTS = {"fog_partial_observability": Fog}


def _params(cfg, name):
    return {k: v for k, v in cfg.get(name, {}).items() if not k.startswith("_")}


def build_twists(inst):
    """Return (transition_twists, fog_or_None) for the instance.

    Transition twists change costs/moves/state and go into the World; fog
    changes what the agent observes and is used by the online executor.
    """
    tcfg = inst.config.get("twists", {})
    trans, fog = [], None
    for name in inst.twists:
        if name in TRANSITION_TWISTS:
            trans.append(TRANSITION_TWISTS[name](**_params(tcfg, name)))
        elif name in OBSERVATION_TWISTS:
            fog = OBSERVATION_TWISTS[name](**_params(tcfg, name))
        else:
            raise NotImplementedError(f"twist {name} is not implemented in this repo")
    third = tcfg.get("third_twist", {}) or {}
    tname = third.get("name")
    if tname:
        if tname not in THIRD_OPTIONS:
            raise ValueError(f"unknown third twist {tname}; options: {list(THIRD_OPTIONS)}")
        trans.append(THIRD_OPTIONS[tname](**third.get(tname, {})))
    return trans, fog


def twist_factory(inst):
    """Callable returning fresh transition-twist objects (each World binds its own)."""
    return lambda: build_twists(inst)[0]
