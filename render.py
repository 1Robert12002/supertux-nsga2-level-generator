"""render.py - Level pictures for the report (matplotlib, no GUI needed)."""
import numpy as np
from matplotlib.colors import ListedColormap
from level import SOLID, PLATFORM, SPIKE

_CMAP = ListedColormap(["#dbe9f7", "#6fa8dc", "#3d85c6", "#cc0000"])


def draw_level(ax, ind, title=None, route=True):
    lv, a = ind.level, ind.analysis
    ax.imshow(lv.tiles, cmap=_CMAP, vmin=0, vmax=3, interpolation="nearest")
    if lv.coins:
        c, r = zip(*lv.coins); ax.scatter(c, r, s=10, c="#f1c232", edgecolors="#b8860b", linewidths=0.5, zorder=3)
    if lv.enemies:
        c, r = zip(*lv.enemies); ax.scatter(c, r, s=14, marker="s", c="#674ea7", zorder=3)
    if route and a.route:
        c, r = zip(*a.route); ax.plot(c, r, ".", color="#2ca02c", ms=3, zorder=4)
        if a.route_jumps:
            c, r = zip(*a.route_jumps); ax.scatter(c, r, s=18, facecolors="none", edgecolors="#ff7f0e", zorder=5)
    ax.axvline(lv.goal_col, color="#38761d", ls="--", lw=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
