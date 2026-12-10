"""
visuals.py - Pictures of levels for the app (Pillow, which comes with matplotlib).

    thumbnail(ind, px)   small, fast picture for the population gallery
    level_picture(level, px)  big, nicer picture (snow ground, spikes, platforms)
Coins, enemies and Tux are drawn by the app as canvas items so they can move.
"""
import numpy as np
from PIL import Image, ImageDraw
from level import SOLID, PLATFORM, SPIKE, BIOMES

COIN_C, ENEMY_C, ROUTE_C = (241, 194, 50), (220, 120, 170), (40, 220, 60)


def palette(level):
    """Colours of the level's biome (see BIOMES in level.py)."""
    b = BIOMES.get(getattr(level, "biome", "snow"), BIOMES["snow"])
    return b["sky"][0], b["sky"][1], b["ground"], b["top"], b["plat"], b["spike"]


def thumbnail(ind, px=2, route=True):
    """Fast numpy picture: px pixels per tile."""
    lv = ind.level
    sky_top, sky_bottom, ground, top, plat, spike = palette(lv)
    H, W = lv.height, lv.width
    img = np.empty((H, W, 3), dtype=np.uint8)
    grad = np.linspace(0, 1, H)[:, None]
    for k in range(3):
        img[:, :, k] = (sky_top[k] * (1 - grad) + sky_bottom[k] * grad).astype(np.uint8)
    solid = lv.tiles == SOLID
    img[solid] = ground
    surface = solid.copy(); surface[1:] &= ~solid[:-1]           # top row of the ground
    img[surface] = top
    img[lv.tiles == PLATFORM] = plat
    img[lv.tiles == SPIKE] = spike
    for c, r in lv.coins:
        img[r, c] = COIN_C
    for c, r in lv.enemies:
        img[r, c] = ENEMY_C
    if route and ind.analysis.route:
        for c, r in ind.analysis.route:
            img[r, c] = ROUTE_C
    big = np.kron(img, np.ones((px, px, 1), dtype=np.uint8))
    return Image.fromarray(big)


def level_picture(level, px=16):
    """Nicer picture in the biome's colours: sky gradient, ground with a cap, spikes."""
    SKY_TOP, SKY_BOTTOM, GROUND, CAP, PLAT, SPIKE_C = palette(level)
    H, W = level.height, level.width
    im = Image.new("RGB", (W * px, H * px))
    d = ImageDraw.Draw(im)
    for y in range(H * px):
        t = y / (H * px)
        d.line([(0, y), (W * px, y)], fill=tuple(int(SKY_TOP[k] * (1 - t) + SKY_BOTTOM[k] * t) for k in range(3)))
    t = level.tiles
    for r in range(H):
        for c in range(W):
            x0, y0 = c * px, r * px
            if t[r, c] in (SOLID, PLATFORM):
                col = GROUND if t[r, c] == SOLID else PLAT
                d.rectangle([x0, y0, x0 + px - 1, y0 + px - 1], fill=col)
                d.line([(x0, y0 + px - 1), (x0 + px - 1, y0 + px - 1)], fill=tuple(max(0, v - 25) for v in col))
                if (r * 7 + c * 3) % 5 == 0:                                   # a little texture
                    d.ellipse([x0 + px // 4, y0 + px // 3, x0 + px // 2, y0 + px // 2 + 2],
                              fill=tuple(max(0, v - 18) for v in col))
                if t[r, c] == SOLID and (r == 0 or t[r - 1, c] not in (SOLID, PLATFORM)):   # grass/snow cap
                    d.rectangle([x0, y0, x0 + px - 1, y0 + max(2, px // 4)], fill=CAP)
            elif t[r, c] == SPIKE:
                for k in range(2):
                    sx = x0 + k * px // 2
                    d.polygon([(sx, y0 + px), (sx + px // 4, y0 + 2), (sx + px // 2, y0 + px)], fill=SPIKE_C,
                              outline=(60, 60, 60))
    gx = level.goal_col * px + px // 2                                     # goal pole + flag
    ground = H - 1
    while ground > 0 and t[ground - 1, level.goal_col] != 0:
        ground -= 1
    d.line([(gx, ground * px), (gx, (ground - 5) * px)], fill=(80, 80, 80), width=2)
    d.polygon([(gx, (ground - 5) * px), (gx + px, int((ground - 4.5) * px)), (gx, (ground - 4) * px)], fill=(40, 160, 60))
    return im
