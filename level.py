"""
level.py - Level representation for the platformer.

GENOME (what the evolutionary algorithm changes)
------------------------------------------------
A level is LENGTH columns wide (exported to SuperTux, see supertux_export.py). For every column c the genome stores 3 genes:

    ground[c]  0 = pit (no ground), 1..MAX_GROUND = height of the ground in tiles
    plat[c]    0 = no platform, otherwise the height (from the bottom) of a
               one-tile-thick floating platform
    item[c]    0 none, 1 coin on the ground, 2 coin on the platform,
               3 enemy (walks on the ground), 4 spike (on the ground)

So the genome is an integer array of shape (3, LENGTH). This column-based
encoding is natural for side-scrolling levels: crossover can swap whole
sections of a level, and every genome decodes to a level that can be drawn.

The first SAFE columns (start area) and last SAFE columns (goal area) are
fixed flat ground by the repair step, so the player always starts safely.

DECODED LEVEL (what the game and the evaluator use)
---------------------------------------------------
A 2D tile grid (rows x columns, row 0 is the top) plus lists of coins and
enemies, and the goal column.
"""
import numpy as np

LENGTH = 120          # columns (1 column = 1 SuperTux tile = 32 px)
HEIGHT = 20           # rows in the world
MAX_GROUND = 8
SAFE = 5              # flat columns at the start and at the end
MAX_COINS = 25        # coin budget (repair removes extra coins)

EMPTY, SOLID, PLATFORM, SPIKE = 0, 1, 2, 3
I_NONE, I_COIN_GROUND, I_COIN_PLAT, I_ENEMY, I_SPIKE = range(5)

# ---------------------------------------------------------------------------
# BIOMES: every level belongs to a biome. The biome decides how the level
# LOOKS (SuperTux tiles, background, music, enemy type, preview colours) and
# the STYLE of the random levels it starts from (pits, platforms, items),
# so the population contains visibly different kinds of levels.
# The biome is inherited from a parent and can mutate (see nsga2.py).
# ---------------------------------------------------------------------------
BIOMES = {
    "snow":         dict(label="Snow fields",   pit=0.20, step=2, plats=(2, 8),
                         items=[0.80, 0.06, 0.04, 0.05, 0.05],
                         sky=((120, 170, 235), (225, 238, 252)), ground=(111, 168, 220),
                         top=(250, 252, 255), plat=(61, 133, 198), spike=(200, 225, 245)),
    "forest":       dict(label="Green forest",  pit=0.15, step=1, plats=(5, 12),
                         items=[0.78, 0.08, 0.06, 0.05, 0.03],
                         sky=((150, 205, 150), (230, 245, 215)), ground=(122, 86, 52),
                         top=(76, 170, 50), plat=(176, 140, 60), spike=(60, 140, 50)),
    "crystal":      dict(label="Crystal cave",  pit=0.28, step=3, plats=(3, 9),
                         items=[0.76, 0.07, 0.05, 0.05, 0.07],
                         sky=((20, 30, 70), (70, 90, 150)), ground=(40, 60, 110),
                         top=(170, 215, 245), plat=(120, 180, 230), spike=(200, 230, 255)),
    "castle":       dict(label="Stone castle",  pit=0.12, step=1, plats=(4, 10),
                         items=[0.76, 0.05, 0.05, 0.06, 0.08],
                         sky=((60, 55, 75), (130, 120, 140)), ground=(120, 120, 128),
                         top=(190, 190, 198), plat=(150, 150, 160), spike=(220, 220, 220)),
    "ghostforest":  dict(label="Haunted forest", pit=0.22, step=2, plats=(3, 9),
                         items=[0.77, 0.07, 0.05, 0.07, 0.04],
                         sky=((25, 20, 45), (90, 70, 110)), ground=(70, 55, 45),
                         top=(90, 120, 60), plat=(130, 100, 50), spike=(150, 40, 40)),
}
BIOME_NAMES = list(BIOMES)


class Level:
    """Decoded level."""
    def __init__(self, genome, biome="snow"):
        self.genome = genome
        self.biome = biome
        ground, plat, item = genome
        W, H = genome.shape[1], HEIGHT
        self.width, self.height = W, H
        self.tiles = np.zeros((H, W), dtype=np.int8)
        self.coins, self.enemies = [], []
        for c in range(W):
            g = int(ground[c])
            if g > 0:
                self.tiles[H - g:, c] = SOLID
            p = int(plat[c])
            has_plat = p > 0 and p - g >= 3          # need head room above the ground
            if has_plat:
                self.tiles[H - p, c] = PLATFORM
            it = int(item[c])
            if g > 0 and it == I_SPIKE:
                self.tiles[H - g - 1, c] = SPIKE
            elif g > 0 and it == I_ENEMY:
                self.enemies.append((c, H - g - 1))        # (column, row) of spawn
            elif g > 0 and it == I_COIN_GROUND:
                self.coins.append((c, H - g - 1))
            elif has_plat and it == I_COIN_PLAT:
                self.coins.append((c, H - p - 1))
        self.start = (1, H - int(ground[1]) - 1)       # (column, row) where the player stands
        self.goal_col = W - 2

    def is_solid(self, c, r):
        """Solid for collisions (outside left/right is wall, above/below is open)."""
        if c < 0 or c >= self.width:
            return True
        if r < 0 or r >= self.height:
            return False
        return self.tiles[r, c] in (SOLID, PLATFORM)


def repair(genome, rng=None):
    """Enforce the hard structural rules on any genome (in place, also returned)."""
    ground, plat, item = genome
    np.clip(ground, 0, MAX_GROUND, out=ground)
    np.clip(plat, 0, HEIGHT - 4, out=plat)
    np.clip(item, 0, 4, out=item)
    # flat, empty start and goal areas, at the height of their neighbouring column
    for cols, neighbour in ((slice(0, SAFE), SAFE), (slice(-SAFE, None), -SAFE - 1)):
        ground[cols] = ground[neighbour] if ground[neighbour] > 0 else 2
        plat[cols] = 0
        item[cols] = I_NONE
    # coin budget
    coins = np.flatnonzero((item == I_COIN_GROUND) | (item == I_COIN_PLAT))
    if len(coins) > MAX_COINS:
        rng = rng or np.random.default_rng()
        drop = rng.choice(coins, size=len(coins) - MAX_COINS, replace=False)
        item[drop] = I_NONE
    return genome


def random_genome(rng, length=LENGTH, biome="snow"):
    """A random but 'plausible' level in the style of a biome:
    ground built from runs of equal height, some pits, floating platforms, items."""
    b = BIOMES[biome]
    ground = np.empty(length, dtype=np.int64)
    c, h = 0, 2
    while c < length:
        run = rng.integers(2, 8)
        r = rng.random()
        if r < b["pit"]:
            h_run = 0                                   # pit
            run = rng.integers(1, 4)
        else:
            h = int(np.clip(h + rng.integers(-b["step"], b["step"] + 1), 1, MAX_GROUND))
            h_run = h
        ground[c:c + run] = h_run
        c += run
    plat = np.zeros(length, dtype=np.int64)
    for _ in range(rng.integers(*b["plats"])):
        start = rng.integers(0, length)
        plat[start:start + rng.integers(2, 7)] = rng.integers(5, HEIGHT - 6)
    item = rng.choice(5, size=length, p=b["items"])
    return repair(np.stack([ground, plat, item]), rng)


def to_text(level):
    """ASCII picture: # ground, = platform, ^ spike, o coin, e enemy, S start, F goal."""
    rows = [[" "] * level.width for _ in range(level.height)]
    sym = {SOLID: "#", PLATFORM: "=", SPIKE: "^"}
    for r in range(level.height):
        for c in range(level.width):
            if level.tiles[r, c] in sym:
                rows[r][c] = sym[level.tiles[r, c]]
    for c, r in level.coins:
        rows[r][c] = "o"
    for c, r in level.enemies:
        rows[r][c] = "e"
    rows[level.start[1]][level.start[0]] = "S"
    gr = level.height - 1
    while gr > 0 and level.tiles[gr - 1, level.goal_col] != EMPTY:
        gr -= 1
    rows[gr - 1][level.goal_col] = "F"
    return "\n".join("".join(r) for r in rows)
