"""
objectives.py - The objectives NSGA-II optimises (all are MAXIMISED) and the
playability constraint.

Constraint (must hold, handled by constrained domination in nsga2.py):
    playable:  the simulated Tux can reach the goal.
    violation = share of the level that cannot be reached (0 when playable).

Objectives (pick at least 2 in the app / experiments):
    challenge    - forced jumps on the easiest route + hazards (spikes, enemies)
                   right next to that route. A level where you can just walk
                   to the goal scores 0.
    exploration  - optional content: reachable places away from the easiest
                   route (side paths, platforms) + coins that are only
                   collectable by leaving that route.
    progression  - does the challenge increase along the level? Correlation
                   between position (5 segments) and local challenge, in [-1, 1].
    variety      - novelty: genome distance to the nearest other levels
                   (computed in nsga2.py because it depends on the population).
"""
import numpy as np
from level import SPIKE

OBJECTIVES = ("challenge", "exploration", "progression", "variety")
LABELS = {"challenge": "Challenge (forced jumps + hazards on route)",
          "exploration": "Exploration (off-route space + coins)",
          "progression": "Difficulty progression (correlation)",
          "variety": "Variety / novelty"}


def hazards_near(level, cells):
    """Hazard cells (spikes, enemies) within 1 tile of any of `cells`."""
    hz = {(c, r) for c, r in level.enemies}
    sr, sc = np.nonzero(level.tiles == SPIKE)
    hz |= set(zip(sc.tolist(), sr.tolist()))
    near = set()
    for c, r in cells:
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if (c + dc, r + dr) in hz:
                    near.add((c + dc, r + dr))
    return near


def evaluate(analysis):
    """Return (dict of objective values, constraint violation, extra info)."""
    lv = analysis.level
    if not analysis.feasible:
        violation = (lv.goal_col - analysis.max_col) / lv.goal_col
        zeros = {k: 0.0 for k in OBJECTIVES}
        return zeros, float(violation), {"playable": False, "max_col": analysis.max_col}

    route = analysis.route
    route_set = set(route)
    hz = hazards_near(lv, route)
    challenge = analysis.forced_jumps + len(hz)

    off_route = analysis.reachable - route_set
    coins_off = sum(1 for c in lv.coins if c in off_route)
    coins_on = sum(1 for c in lv.coins if c in route_set)
    exploration = len(off_route) / 10.0 + coins_off

    # progression: local challenge per fifth of the level
    seg = np.zeros(5)
    w = lv.width / 5
    for c, r in analysis.route_jumps:
        seg[min(4, int(c / w))] += 1
    for c, r in hz:
        seg[min(4, int(c / w))] += 1
    progression = 0.0 if seg.std() == 0 else float(np.corrcoef(np.arange(5), seg)[0, 1])

    obj = {"challenge": float(challenge), "exploration": float(exploration),
           "progression": progression, "variety": 0.0}
    info = {"playable": True, "forced_jumps": analysis.forced_jumps, "hazards_near_route": len(hz),
            "reachable_cells": len(analysis.reachable), "off_route_cells": len(off_route),
            "coins_off_route": coins_off, "coins_on_route": coins_on, "coins_total": len(lv.coins),
            "enemies": len(lv.enemies), "segment_challenge": seg.astype(int).tolist()}
    return obj, 0.0, info
