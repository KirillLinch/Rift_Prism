# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import numpy as np

from registry import BLOCKS


def _lerp3(a, b, t):
    t = max(0.0, min(1.0, float(t)))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def format_time(hours):
    h = int(hours) % 24
    m = int((hours - math.floor(hours)) * 60.0) % 60
    return f"{h:02d}:{m:02d}"


def compute_sky_and_light(time_of_day):
    """Возвращает словарь с направлением Солнца/Луны, цветами неба и освещения."""
    theta = ((float(time_of_day) - 6.0) / 24.0) * math.tau
    sx = math.cos(theta) * 0.88
    sy = 0.36
    sz = math.sin(theta)
    s_len = math.sqrt(sx * sx + sy * sy + sz * sz)
    sun_dir = (sx / s_len, sy / s_len, sz / s_len)
    moon_dir = (-sun_dir[0], -sun_dir[1], -sun_dir[2])

    sz_n = sun_dir[2]
    day_k = max(0.0, min(1.0, (sz_n + 0.14) / 0.38))
    sunset_k = max(0.0, 1.0 - abs(sz_n - 0.03) / 0.26) * 0.85
    night_k = max(0.0, min(1.0, (-sz_n + 0.05) / 0.35))

    day_hor = (0.37, 0.61, 0.84)
    day_zen = (0.10, 0.24, 0.52)
    night_hor = (0.06, 0.09, 0.17)
    night_zen = (0.02, 0.04, 0.09)
    dusk_hor = (0.88, 0.45, 0.26)
    dusk_zen = (0.18, 0.20, 0.40)

    sky_hor = _lerp3(_lerp3(night_hor, day_hor, day_k), dusk_hor, sunset_k)
    sky_zen = _lerp3(_lerp3(night_zen, day_zen, day_k), dusk_zen, sunset_k * 0.7)

    if sz_n >= -0.04:
        active_dir = sun_dir
        day_light = (1.06, 1.00, 0.92)
        dusk_light = (1.12, 0.64, 0.34)
        dir_col = _lerp3(day_light, dusk_light, sunset_k)
        fade = max(0.22, min(1.0, (sz_n + 0.08) / 0.22))
        dir_col = (dir_col[0] * fade, dir_col[1] * fade, dir_col[2] * fade)
    else:
        active_dir = moon_dir
        moon_fade = max(0.25, min(1.0, (-sz_n + 0.02) / 0.25))
        dir_col = (0.28 * moon_fade, 0.36 * moon_fade, 0.56 * moon_fade)

    day_amb = (0.42, 0.46, 0.54)
    night_amb = (0.10, 0.13, 0.22)
    dusk_amb = (0.34, 0.26, 0.32)
    amb_col = _lerp3(_lerp3(night_amb, day_amb, day_k), dusk_amb, sunset_k * 0.6)

    bounce_col = _lerp3((0.05, 0.07, 0.11), (0.20, 0.22, 0.18), day_k)

    return {
        "sun_dir": sun_dir,
        "moon_dir": moon_dir,
        "light_dir": active_dir,
        "sky_horizon": sky_hor,
        "sky_zenith": sky_zen,
        "dir_light_col": dir_col,
        "ambient_col": amb_col,
        "bounce_col": bounce_col,
        "night_factor": night_k,
        "day_factor": day_k,
    }


def scan_light_sources(world, center_x, center_y, max_lights=24):
    """Находит ближайшие светящиеся блоки в локальном окне вокруг игрока (локальные координаты)."""
    emit_defs = [(bid, b) for bid, b in BLOCKS.items() if b.emit_radius > 0.0 and 0 <= bid < 256]
    if not emit_defs:
        return [], []

    ox, oy = world.origin_x, world.origin_y
    cx_l = float(center_x) - ox
    cy_l = float(center_y) - oy
    lt = world.layer_thickness

    max_r = 45  # ceil(sqrt(2000.0))
    x0 = max(0, int(math.floor(cx_l)) - max_r)
    x1 = min(world.w, int(math.floor(cx_l)) + max_r + 1)
    y0 = max(0, int(math.floor(cy_l)) - max_r)
    y1 = min(world.h, int(math.floor(cy_l)) + max_r + 1)
    if x1 <= x0 or y1 <= y0:
        return [], []

    emit_lut = np.zeros(256, dtype=bool)
    emit_color = {}
    emit_rad = {}
    for bid, bdef in emit_defs:
        emit_lut[bid] = True
        er, eg, eb = bdef.emit_light
        emit_color[bid] = (float(er), float(eg), float(eb), 1.0)
        emit_rad[bid] = float(bdef.emit_radius)

    sub = world.block_ids[:, y0:y1, x0:x1]
    zs, ys, xs = np.nonzero(emit_lut[sub])
    if len(xs) == 0:
        return [], []

    wx = xs.astype(np.float32) + x0 + 0.5
    wy = ys.astype(np.float32) + y0 + 0.5
    d2 = (wx - cx_l) ** 2 + (wy - cy_l) ** 2
    keep = d2 <= 2000.0
    if not keep.any():
        return [], []

    xs, ys, zs, wx, wy, d2 = xs[keep], ys[keep], zs[keep], wx[keep], wy[keep], d2[keep]
    bids = sub[zs, ys, xs]

    if len(d2) > max_lights:
        part = np.argpartition(d2, max_lights)[:max_lights]
        xs, ys, zs, wx, wy, d2, bids = xs[part], ys[part], zs[part], wx[part], wy[part], d2[part], bids[part]

    order = np.argsort(d2)
    pt_pos = [(float(wx[i]), float(wy[i]), (float(zs[i]) + 0.5) * lt, emit_rad[int(bids[i])]) for i in order]
    pt_col = [emit_color[int(bids[i])] for i in order]
    return pt_pos, pt_col