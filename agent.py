"""
agent.py - Simulated Tux: which places in a level can actually be reached?

This is the "simulation-based evaluation" of search-based PCG.

1. JUMP ARCS are precomputed once with SuperTux's own physics (physics.py).
   From standing on a tile we simulate jumps with
     * 3 take-off speeds: standing, walking speed (230 px/s), full run (320 px/s)
       - a faster take-off needs enough flat RUNWAY behind the tile,
     * 3 jump-button hold times (short tap, medium, full jump),
     * 3 ways of steering in the air (hold the direction, let go early, ...),
     * both directions,
   plus walking/running off a ledge. Every arc becomes a list of events
   relative to the starting tile:
       body (dc, dr): Tux's hitbox overlaps this cell -> it must be free and safe
       land (dc, dr): Tux's feet reach the top of this cell -> if solid, Tux lands
2. For a concrete level the REACHABILITY GRAPH is built:
       nodes = cells Tux can stand in
       edges = walk to a neighbour cell, or an arc that lands safely
   All arcs are checked for all nodes at once with NumPy.
3. A 0-1 breadth-first search finds the route to the goal with the FEWEST
   JUMPS (walking/falling costs 0, a jump costs 1) - the "easiest route".

Approximations (state them in the report): enemies are static hazards at their
spawn tile (in the game they walk and Tux can stomp them); an arc that bumps
into a wall is discarded instead of being continued; only small Tux.
"""
from collections import deque
import numpy as np

import physics as P
from level import SOLID, PLATFORM, SPIKE

PAD_TOP, PAD_BOTTOM, PAD_SIDE = 8, 3, 16
MAX_FRAMES = 200
EPS = 1e-3
HALF = P.TUX_W / 2

TAKEOFF_SPEEDS = (0.0, P.MAX_WALK_XM, P.MAX_RUN_XM)
HOLD_FRAMES = (2, 12, 999)                 # short tap, medium, full jump


def _cells(cx, feet):
    """Cells (dc, dr) overlapped by Tux's hitbox (feet centre at cx, feet)."""
    c0, c1 = int((cx - HALF + EPS) // P.TILE), int((cx + HALF - EPS) // P.TILE)
    r0, r1 = int((feet - P.TUX_H + EPS) // P.TILE), int((feet - EPS) // P.TILE)
    return [(c, r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]


def simulate_arc(direction, speed, hold, steer, jump=True):
    """
    Simulate one move starting in cell (0, 0) (feet on the top of row 1).
    steer(frame) -> horizontal input (-1, 0, +1) for that frame.
    Returns ordered, de-duplicated events (kind, dc, dr) with kind 0 = body,
    1 = land; the frame of each event; and Tux's path [(x, feet), ...] in pixels
    (used only to ANIMATE the simulated Tux in the app).
    """
    vx = direction * max(speed, P.WALK_SPEED if not jump else speed)
    if jump:
        cx, feet = P.TILE / 2, P.TILE
        vy = -(P.RUN_JUMP_SPEED if abs(vx) > P.MAX_WALK_XM else P.JUMP_SPEED)
    else:   # walking off the ledge: hitbox has just left the tile
        cx = P.TILE + HALF + 0.5 if direction > 0 else -HALF - 0.5
        feet, vy = P.TILE, 0.0
    events, seen, frames, path = [], set(), [], []

    def add(ev):
        if ev not in seen:
            seen.add(ev)
            events.append(ev)
            frames.append(len(path))      # number of frames simulated when this event happens

    released = False
    for f in range(MAX_FRAMES):
        vx = P.horizontal_step(vx, steer(f))
        if f >= hold and vy < 0:
            released = True
        g = P.GRAVITY * (P.EARLY_APEX_FACTOR if (released and vy < 0) else 1.0)
        vy += g * P.DT
        prev = feet
        cx += vx * P.DT
        feet += vy * P.DT
        path.append((cx, feet))
        if vy > 0:
            k = int((feet) // P.TILE)
            if (prev // P.TILE) < k or feet % P.TILE == 0:     # feet crossed the top of row k
                centre = int(cx // P.TILE)
                cols = {int((cx - HALF + EPS) // P.TILE), int((cx + HALF - EPS) // P.TILE)}
                for c in sorted(cols, key=lambda c: abs(c - centre)):
                    add((1, c, k))
        for c, r in _cells(cx, feet):
            add((0, c, r))
        if feet > (PAD_BOTTOM + 30) * P.TILE:
            break
    if not jump:   # the walk from the middle of the tile to the ledge, for drawing
        path[:0] = [(P.TILE / 2 + direction * (P.TILE / 2 + HALF) * t / 6, P.TILE) for t in range(6)]
        frames = [f + 6 for f in frames]
    return events, frames, path


def _build_arcs():
    arcs = []   # (is_jump, runway_needed, direction, kind, dc, dr)
    for d in (1, -1):
        for speed in TAKEOFF_SPEEDS:
            runway = P.runway_needed(speed)
            if speed == 0:
                steers = (lambda f, d=d: d, lambda f, d=d: d if f < 15 else 0,
                          lambda f, d=d: d if f >= 15 else 0)
            else:
                steers = (lambda f, d=d: d, lambda f, d=d: d if f < 15 else 0,
                          lambda f, d=d: d if f < 35 else 0)
            for hold in HOLD_FRAMES:
                for steer in steers:
                    arcs.append((True, runway, d, simulate_arc(d, speed, hold, steer)))
            arcs.append((False, runway, d, simulate_arc(d, speed, 0, lambda f, d=d: d, jump=False)))
    packed, paths = [], []
    for is_jump, runway, d, (ev, frames, path) in arcs:
        a = np.array(ev, dtype=np.int64)
        packed.append((is_jump, runway, d, a[:, 0], a[:, 1], a[:, 2]))
        paths.append((np.array(frames), path))
    return packed, paths


ARCS, ARC_PATHS = _build_arcs()


class Analysis:
    """Everything the objectives need to know about one level (filled by analyse)."""


def analyse(level):
    H, W = level.height, level.width
    solid = np.zeros((H + PAD_TOP + PAD_BOTTOM, W + 2 * PAD_SIDE), dtype=bool)
    hazard = np.zeros_like(solid)
    solid[:, :PAD_SIDE] = True               # level borders act as walls
    solid[:, PAD_SIDE + W:] = True
    inner = (slice(PAD_TOP, PAD_TOP + H), slice(PAD_SIDE, PAD_SIDE + W))
    solid[inner] = (level.tiles == SOLID) | (level.tiles == PLATFORM)
    hazard[inner] = level.tiles == SPIKE
    for c, r in level.enemies:
        hazard[r + PAD_TOP, c + PAD_SIDE] = True
    hazard[PAD_TOP + H:, :] = True           # falling out of the level = death

    free = ~solid & ~hazard
    stand = np.zeros_like(solid)
    stand[:-1] = free[:-1] & solid[1:]
    stand[:, :PAD_SIDE] = False
    stand[:, PAD_SIDE + W:] = False
    R, C = np.nonzero(stand)
    n = len(R)
    index = -np.ones(stand.shape, dtype=np.int64)
    index[R, C] = np.arange(n)

    # flat runway behind every node, for each direction (needed for running jumps)
    runway = {}
    for d in (1, -1):
        rw = np.zeros(stand.shape, dtype=np.int64)
        cols = range(stand.shape[1]) if d == 1 else range(stand.shape[1] - 1, -1, -1)
        prev = None
        for c in cols:
            rw[:, c] = np.where(stand[:, c], (rw[:, prev] + 1) if prev is not None else 1, 0)
            prev = c
        runway[d] = rw[R, C]

    edges = [[] for _ in range(n)]
    for dc in (1, -1):                        # walking to the neighbouring cell
        tgt = index[R, C + dc]
        for i in np.flatnonzero(tgt >= 0):
            edges[i].append((int(tgt[i]), 0, -1, 0))          # (target, cost, arc id, event index)
    for arc_id, (is_jump, need, d, kind, edc, edr) in enumerate(ARCS):
        ok = runway[d] >= need
        if not ok.any():
            continue
        src = np.flatnonzero(ok)
        rr = np.clip(R[src, None] + edr[None, :], 0, solid.shape[0] - 1)
        cc = np.clip(C[src, None] + edc[None, :], 0, solid.shape[1] - 1)
        s, h = solid[rr, cc], hazard[rr, cc]
        stop = np.where(kind[None, :] == 1, s, s | h)
        first = stop.argmax(axis=1)
        landed = stop.any(axis=1) & (kind[first] == 1)
        k = np.arange(len(src))
        tgt = index[rr[k, first] - 1, cc[k, first]]
        cost = 1 if is_jump else 0
        for i in np.flatnonzero(landed & (tgt >= 0)):
            if tgt[i] != src[i]:
                edges[src[i]].append((int(tgt[i]), cost, arc_id, int(first[i])))

    # 0-1 BFS: fewest jumps from the start to every node
    start = index[level.start[1] + PAD_TOP, level.start[0] + PAD_SIDE]
    INF = 10 ** 9
    dist = np.full(n, INF, dtype=np.int64)
    parent = -np.ones(n, dtype=np.int64)
    via = {}                                  # node -> (arc id, event index) used to reach it
    order = []                                # order in which nodes are finalised (for the flood animation)
    dist[start] = 0
    dq = deque([int(start)])
    done = np.zeros(n, dtype=bool)
    while dq:
        u = dq.popleft()
        if not done[u]:
            done[u] = True
            order.append(u)
        for v, w, arc_id, ev in edges[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                via[v] = (arc_id, ev)
                (dq.appendleft if w == 0 else dq.append)(v)

    a = Analysis()
    a.level = level
    cols, rows = C - PAD_SIDE, R - PAD_TOP
    reach = dist < INF
    a.n_standable = n
    a.reachable = set(zip(cols[reach].tolist(), rows[reach].tolist()))
    a.max_col = int(cols[reach].max())
    goal_nodes = np.flatnonzero(reach & (cols >= level.goal_col))
    a.feasible = len(goal_nodes) > 0
    a.flood = [(int(cols[u]), int(rows[u]), int(dist[u])) for u in order]
    a.route, a.route_jumps, a.route_moves, a.forced_jumps = [], [], [], None
    if a.feasible:
        g = int(goal_nodes[np.argmin(dist[goal_nodes])])
        a.forced_jumps = int(dist[g])
        while g >= 0:
            a.route.append((int(cols[g]), int(rows[g])))
            p = int(parent[g])
            if p >= 0:
                a.route_moves.append(((int(cols[p]), int(rows[p])), (int(cols[g]), int(rows[g])), via[g]))
                if dist[g] > dist[p]:
                    a.route_jumps.append((int(cols[p]), int(rows[p])))   # take-off points
            g = p
        a.route.reverse()
        a.route_jumps.reverse()
        a.route_moves.reverse()
    return a


def route_trajectory(a):
    """Pixel positions (x, feet) of Tux, frame by frame, along the easiest route.
    Used by the app to animate the simulated player with the real jump arcs."""
    T = P.TILE
    pts = []
    if not a.route:
        return pts
    (c0, r0) = a.route[0]
    pts.append((c0 * T + T / 2, (r0 + 1) * T))
    for (c, r), (c2, r2), (arc_id, ev) in a.route_moves:
        ox, oy = c * T, r * T
        if arc_id < 0:                                   # walking to the neighbour tile
            x0, x1 = ox + T / 2, c2 * T + T / 2
            steps = 9
            pts += [(x0 + (x1 - x0) * k / steps, (r + 1) * T) for k in range(1, steps + 1)]
        else:
            frames, path = ARC_PATHS[arc_id]
            end = max(1, int(frames[ev]) - 1)            # frames[ev] = frame count when Tux touched down
            for x, feet in path[:end]:
                pts.append((ox + x, oy + feet))
            lx = ox + path[min(end, len(path) - 1)][0]
            pts.append((lx, (r2 + 1) * T))               # snap onto the landing tile
            # shuffle to the middle of the landing tile
            mid = c2 * T + T / 2
            pts += [(lx + (mid - lx) * k / 4, (r2 + 1) * T) for k in range(1, 5)]
    return pts
