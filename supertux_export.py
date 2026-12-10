"""
supertux_export.py - Turn an evolved level into a real SuperTux level file (.stl).

Works with SuperTux 0.6.3 and 0.7.x (level format version 3). Only tile ids and
objects that exist in both versions are used. Each biome (BIOME_EXPORT below)
has its own ground tiles, platforms, spikes, enemy type, background, music and
sky colours. Coins are tile 44; the level ends at a sequencetrigger
"endsequence". All enemies used turn around at ledges ("smart" walkers).

How to play an exported level:
    * from SuperTux's menu: install_level() / export_levelset() write into
      SuperTux's user "levels" folder -> Start Game -> Contrib Levels.
      (Works on every OS and version; used by the app's "Play" button.)
    * on Linux/macOS also directly:  supertux2 path/to/level.stl
"""
import os
import numpy as np
from level import SOLID, PLATFORM, SPIKE

T = 32  # pixels per tile

# ---------------------------------------------------------------------------
# Per-biome SuperTux assets. Tile ids were looked up in SuperTux's tiles.strf
# and exist in both 0.6.3 and 0.7 (0.7 automatically falls back to the
# ".deprecated" copies of older background images).
#   cap    = decoration drawn ABOVE a walkable top (grass, snow), not solid
#   top    = walkable top tile [left edge, middle, right edge]
#   fill   = inside of the ground; a list of variants picked by position
#   bottom = decoration under floating platforms (optional)
#   plat   = tiles for floating platforms [left, middle, right]
# ---------------------------------------------------------------------------
COIN = 44
BIOME_EXPORT = {
    "snow": dict(cap=(7, 8, 9), top=(13, 14, 15), fill=((10, 11, 12),), bottom=(16, 17, 18),
                 plat=(13, 14, 15), spike=2178, enemy="smartball",
                 background="images/background/antarctic/arcticmountains.png",
                 bg_top="images/background/misc/transparent_up.png", bg_bottom="images/background/misc/transparent_up.png",
                 music="music/antarctic/chipdisko.ogg",
                 gradient=((0.45, 0.65, 0.95), (0.9, 0.95, 1.0)), light=(1, 1, 1)),
    "forest": dict(cap=(1000, 1001, 1003), top=(1004, 1005, 1007), fill=((1008, 1009, 1011),), bottom=None,
                   plat=(27, 28, 29), spike=1972, enemy="walkingleaf",
                   background="images/background/forest/forest_para3.png",
                   bg_top="images/background/misc/transparent_up.png", bg_bottom="images/background/forest/forest_para3_bottom.png",
                   music="music/forest/forest.ogg",
                   gradient=((0.55, 0.8, 0.95), (0.85, 0.95, 0.8)), light=(1, 1, 1)),
    "crystal": dict(cap=(2409, 2409, 2410), top=(2421, 2423, 2426), fill=((2451, 2452), (2465, 2466)),
                    bottom=None, plat=(2421, 2424, 2426), spike=2178, enemy="smartblock",
                    background="images/background/ice_cave/darkcave-background.png",
                    music="music/antarctic/cave.ogg",
                    gradient=((0.05, 0.08, 0.2), (0.2, 0.3, 0.5)), light=(0.85, 0.85, 1)),
    "castle": dict(cap=None, top=(65, 65, 65), fill=((64, 68),), bottom=None,
                   plat=(3279, 3279, 3279), spike=3446, enemy="mrbomb",
                   background="images/background/castle/snowcastle.png",
                   music="music/castle/fortress.ogg",
                   gradient=((0.25, 0.22, 0.3), (0.5, 0.47, 0.55)), light=(1, 1, 1)),
    "ghostforest": dict(cap=(1000, 1001, 1003), top=(1004, 1005, 1007), fill=((1008, 1009, 1011),), bottom=None,
                        plat=(27, 28, 29), spike=3446, enemy="snail",
                        background="images/background/ghostforest/ghostforest.jpg",
                        music="music/forest/ghostforest.ogg",
                        gradient=((0.08, 0.06, 0.15), (0.3, 0.22, 0.35)), light=(0.8, 0.75, 0.9)),
}


def _edge_index(left_open, right_open):
    if left_open and not right_open:
        return 0
    if right_open and not left_open:
        return 2
    return 1


def build_tilemaps(level):
    B = BIOME_EXPORT.get(getattr(level, "biome", "snow"), BIOME_EXPORT["snow"])
    H, W = level.height, level.width
    t = level.tiles
    solid = np.zeros((H, W), dtype=np.int64)
    deco = np.zeros((H, W), dtype=np.int64)
    is_block = (t == SOLID) | (t == PLATFORM)

    def blk(r, c):
        return 0 <= c < W and 0 <= r < H and is_block[r, c]

    for r in range(H):
        for c in range(W):
            if not is_block[r, c]:
                continue
            left_open, right_open = not blk(r, c - 1), not blk(r, c + 1)
            e = _edge_index(left_open, right_open)
            top_open = not blk(r - 1, c)
            if t[r, c] == PLATFORM:
                solid[r, c] = B["plat"][e]
            elif top_open:
                solid[r, c] = B["top"][e]
            else:
                fill = B["fill"]
                if len(fill[0]) == 3:                      # left / middle / right variants
                    solid[r, c] = fill[0][e]
                else:                                      # 2x2 repeating pattern
                    solid[r, c] = fill[r % len(fill)][c % len(fill[0])]
            if top_open and B["cap"] and r > 0 and t[r - 1, c] == 0 and t[r, c] == SOLID:
                deco[r - 1, c] = B["cap"][e]
            if t[r, c] == PLATFORM and B["bottom"] and r + 1 < H and not blk(r + 1, c):
                deco[r + 1, c] = B["bottom"][e]
    for r, c in zip(*np.nonzero(t == SPIKE)):
        solid[r, c] = B["spike"]
        deco[r, c] = 0
    for c, r in level.coins:
        solid[r, c] = COIN
    return solid, deco


def _tiles_text(arr, indent):
    rows = [" ".join(str(v) for v in row) for row in arr]
    return ("\n" + indent).join(rows)


def level_to_stl(level, name="Evolved level", info=""):
    H, W = level.height, level.width
    B = BIOME_EXPORT.get(getattr(level, "biome", "snow"), BIOME_EXPORT["snow"])
    solid, deco = build_tilemaps(level)
    sx, sr = level.start
    (t1, t2, t3), (b1, b2, b3) = B["gradient"]
    l1, l2, l3 = B["light"]
    # Scenery images (trees, mountains) must not repeat vertically: SuperTux draws
    # image-top above the middle row and image-bottom below it, so a transparent
    # top lets the sky gradient show and a matching bottom image fills the ground.
    # Seamless textures (cave rock, castle wall, ghost forest) may tile freely.
    bg_extra = ""
    if B.get("bg_top"):
        bg_extra += f'      (image-top "{B["bg_top"]}")\n'
    if B.get("bg_bottom"):
        bg_extra += f'      (image-bottom "{B["bg_bottom"]}")\n'
    enemies = "\n".join(
        f"""    ({B["enemy"]}
      (x {c * T})
      (y {r * T})
      (direction "left")
    )""" for c, r in level.enemies)
    # ground height at the goal column, for a decorative igloo-free end marker
    end_x = level.goal_col * T
    desc = info.replace('"', "'")
    return f"""(supertux-level
  (version 3)
  (name (_ "{name}"))
  (author "NSGA-II level generator")
  (contact "{desc}")
  (license "CC-BY-SA 4.0 International")
  (target-time 0)
  (sector
    (name "main")
    (music "{B["music"]}")
    (ambient-light
      (color {l1} {l2} {l3})
    )
    (gradient
      (top_color {t1} {t2} {t3})
      (bottom_color {b1} {b2} {b3})
    )
    (background
{bg_extra}      (image "{B["background"]}")
      (speed 0.5)
      (z-pos -200)
    )
    (camera
      (name "Camera")
      (mode "normal")
    )
    (spawnpoint
      (name "main")
      (x {sx * T})
      (y {(sr - 1) * T})
    )
    (tilemap
      (solid #f)
      (z-pos -50)
      (name "decoration")
      (width {W})
      (height {H})
      (tiles
        {_tiles_text(deco, "        ")}
      )
    )
    (tilemap
      (solid #t)
      (z-pos 0)
      (name "interactive")
      (width {W})
      (height {H})
      (tiles
        {_tiles_text(solid, "        ")}
      )
    )
{enemies}
    (sequencetrigger
      (x {end_x})
      (y 0)
      (width 32)
      (height {H * T})
      (sequence "endsequence")
    )
    (sequencetrigger
      (x {end_x + 2 * T})
      (y 0)
      (width 32)
      (height {H * T})
      (sequence "stoptux")
    )
  )
)
"""


def save_stl(level, path, name="Evolved level", info=""):
    with open(path, "w", encoding="utf-8") as f:
        f.write(level_to_stl(level, name, info))
    return path


def supertux_user_levels_dir():
    """Where SuperTux looks for user level sets (Windows / Linux / macOS)."""
    if os.name == "nt":
        return os.path.join(os.environ.get("APPDATA", ""), "SuperTux", "supertux2", "levels")
    mac = os.path.expanduser("~/Library/Application Support/SuperTux/supertux2/levels")
    if os.path.isdir(os.path.dirname(mac)):
        return mac
    return os.path.expanduser("~/.local/share/supertux2/levels")


def _write_info(folder, title):
    with open(os.path.join(folder, "info"), "w", encoding="utf-8") as f:
        f.write(f"""(supertux-level-subset
  (title "{title}")
  (description "Levels evolved with a multi-objective genetic algorithm (NSGA-II).")
  (levelset #t)
  (hide-from-contribs #f)
)
""")


def install_level(level, name, info="", folder_name="evolved", title="Evolved Levels (NSGA-II)", base=None):
    """Put one level into SuperTux's own level folder as '00_selected.stl'.

    Why: SuperTux 0.7 on Windows cannot open a level given on the command line
    as 'C:\\...\\level.stl' (its virtual file system rejects drive letters), the
    game just closes. Levels inside its user 'levels' folder always work:
    Start Game -> Contrib Levels -> Evolved Levels (NSGA-II)."""
    base = base or supertux_user_levels_dir()
    folder = os.path.join(base, folder_name)
    os.makedirs(folder, exist_ok=True)
    _write_info(folder, title)
    return save_stl(level, os.path.join(folder, "00_selected.stl"), name, info)


def export_levelset(levels, folder_name="evolved", title="Evolved Levels (NSGA-II)", base=None):
    """Write several levels as a SuperTux level set ("Contrib Levels" menu).
    `levels` is a list of (Level, name, info)."""
    base = base or supertux_user_levels_dir()
    folder = os.path.join(base, folder_name)
    os.makedirs(folder, exist_ok=True)
    _write_info(folder, title)
    for old in os.listdir(folder):           # remove levels of an older export
        if old.startswith("level") and old.endswith(".stl"):
            os.remove(os.path.join(folder, old))
    paths = []
    for i, (lv, name, info) in enumerate(levels, 1):
        paths.append(save_stl(lv, os.path.join(folder, f"level{i:02d}.stl"), name, info))
    return folder, paths
