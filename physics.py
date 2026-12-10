"""
physics.py - Tux's movement in SuperTux, re-implemented for the simulated player.

All numbers are taken from the SuperTux source code (version 0.7.0):
    src/object/player.cpp   (walking, running, jumping, friction)
    src/supertux/physic.cpp (semi-implicit Euler integration)
    src/supertux/sector.cpp (gravity = 10 * 100 px/s^2)
    src/supertux/constants.hpp (LOGICAL_FPS = 66.67 updates per second)

Units are pixels and seconds; one tile is 32 px. y grows downwards.
Only "small Tux" without power-ups is modelled (the state a level starts in).
"""
TILE = 32.0
DT = 0.015                 # 1 / LOGICAL_FPS

GRAVITY = 1000.0           # px/s^2
EARLY_APEX_FACTOR = 3.0    # gravity multiplier after releasing jump while rising
JUMP_SPEED = 520.0         # px/s, normal jump
RUN_JUMP_SPEED = 580.0     # px/s, when |vx| > MAX_WALK_XM

WALK_SPEED = 100.0         # pressing a direction immediately gives this speed
WALK_ACCEL = 300.0         # acceleration until MAX_WALK_XM
RUN_ACCEL = 400.0          # acceleration from MAX_WALK_XM to MAX_RUN_XM
MAX_WALK_XM = 230.0
MAX_RUN_XM = 320.0
OVERSPEED_DECEL = 100.0
AIR_FRICTION = WALK_ACCEL * 1.5   # deceleration when no direction is held

TUX_W = 31.8               # small Tux hitbox
TUX_H = 30.8


def horizontal_step(vx, direction):
    """One frame of horizontal input handling (handle_horizontal_input + apply_friction)."""
    if direction != 0:
        if abs(vx) < WALK_SPEED:
            vx = direction * WALK_SPEED
        ax = direction * (WALK_ACCEL if vx * direction < MAX_WALK_XM else RUN_ACCEL)
        if vx * direction >= MAX_RUN_XM:
            ax = -direction * OVERSPEED_DECEL
        return vx + ax * DT
    # no input: friction towards 0 (in the air, Tux keeps drifting slowly)
    if vx == 0:
        return 0.0
    new = vx - (1 if vx > 0 else -1) * AIR_FRICTION * DT
    return 0.0 if new * vx < 0 else new


def runway_needed(start_speed):
    """Tiles of flat ground needed to accelerate from standing to `start_speed`."""
    if start_speed <= WALK_SPEED:
        return 0
    d = (min(start_speed, MAX_WALK_XM) ** 2 - WALK_SPEED ** 2) / (2 * WALK_ACCEL)
    if start_speed > MAX_WALK_XM:
        d += (start_speed ** 2 - MAX_WALK_XM ** 2) / (2 * RUN_ACCEL)
    return int(d // TILE) + 2

# For the report: a standing jump reaches 520^2/2000 = 135 px (4.2 tiles) high,
# a running jump 580^2/2000 = 168 px (5.3 tiles); a running jump covers about 10 tiles.
