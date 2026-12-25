# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import json
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from config import SAVES_DIR, atomic_write_npz
from registry import BLOCKS, build_block_luts

MAX_Z = 32

_FULL_BOX = ((0.0, 0.0, 0.0, 1.0, 1.0, 1.0),)

_SLAB_BOXES = (
    ((0.0, 0.0, 0.0, 1.0, 1.0, 0.5),),
    ((0.0, 0.0, 0.5, 1.0, 1.0, 1.0),),
    ((0.0, 0.0, 0.0, 0.5, 1.0, 1.0),),
    ((0.5, 0.0, 0.0, 1.0, 1.0, 1.0),),
    ((0.0, 0.0, 0.0, 1.0, 0.5, 1.0),),
    ((0.0, 0.5, 0.0, 1.0, 1.0, 1.0),),
)


def _build_stair_boxes(state):
    direction = state % 4
    upside_down = (state % 8) >= 4
    boxes = []
    for k in range(4):
        s0, s1 = k * 0.25, (k + 1) * 0.25
        if direction == 0:
            x0, x1, y0, y1 = s0, s1, 0.0, 1.0
        elif direction == 1:
            x0, x1, y0, y1 = 1.0 - s1, 1.0 - s0, 0.0, 1.0
        elif direction == 2:
            x0, x1, y0, y1 = 0.0, 1.0, s0, s1
        else:
            x0, x1, y0, y1 = 0.0, 1.0, 1.0 - s1, 1.0 - s0
        z0, z1 = (1.0 - s1, 1.0) if upside_down else (0.0, s1)
        boxes.append((x0, y0, z0, x1, y1, z1))
    return tuple(boxes)


_STAIR_BOXES = tuple(_build_stair_boxes(st) for st in range(8))


def voxel_boxes(shape, state):
    if shape == "slab":
        return _SLAB_BOXES[state % 6]
    if shape == "stairs":
        return _STAIR_BOXES[state % 8]
    if shape == "trunk":
        hw = min(0.50, max(0.18, 0.18 + (state % 6) * 0.06))
        return ((0.5 - hw, 0.5 - hw, 0.0, 0.5 + hw, 0.5 + hw, 1.0),)
    if shape == "sapling":
        return ((0.42, 0.42, 0.0, 0.58, 0.58, 0.36), (0.26, 0.26, 0.32, 0.74, 0.74, 0.66), (0.36, 0.36, 0.64, 0.64, 0.64, 0.88))
    if shape == "bush":
        return ((0.10, 0.10, 0.0, 0.90, 0.90, 0.38), (0.20, 0.20, 0.34, 0.80, 0.80, 0.58))
    return _FULL_BOX


def _ray_aabb(ox, oy, oz, dx, dy, dz, bx0, by0, bz0, bx1, by1, bz1):
    if abs(dx) > 1e-8:
        tx1, tx2 = (bx0 - ox) / dx, (bx1 - ox) / dx
        tmn_x, tmx_x = (tx1, tx2) if tx1 <= tx2 else (tx2, tx1)
        nx_c = -1 if dx > 0.0 else 1
    else:
        if ox < bx0 or ox > bx1:
            return None
        tmn_x, tmx_x, nx_c = -1e9, 1e9, 0

    if abs(dy) > 1e-8:
        ty1, ty2 = (by0 - oy) / dy, (by1 - oy) / dy
        tmn_y, tmx_y = (ty1, ty2) if ty1 <= ty2 else (ty2, ty1)
        ny_c = -1 if dy > 0.0 else 1
    else:
        if oy < by0 or oy > by1:
            return None
        tmn_y, tmx_y, ny_c = -1e9, 1e9, 0

    if abs(dz) > 1e-8:
        tz1, tz2 = (bz0 - oz) / dz, (bz1 - oz) / dz
        tmn_z, tmx_z = (tz1, tz2) if tz1 <= tz2 else (tz2, tz1)
        nz_c = -1 if dz > 0.0 else 1
    else:
        if oz < bz0 or oz > bz1:
            return None
        tmn_z, tmx_z, nz_c = -1e9, 1e9, 0

    t_near = max(tmn_x, tmn_y, tmn_z)
    t_far = min(tmx_x, tmx_y, tmx_z)
    if t_far < 0.0 or t_near > t_far:
        return None
    if t_near < 0.0:
        return 0.0, 0, 0, 1
    if tmn_x >= tmn_y and tmn_x >= tmn_z:
        return t_near, nx_c, 0, 0
    if tmn_y >= tmn_z:
        return t_near, 0, ny_c, 0
    return t_near, 0, 0, nz_c


def _render_2d_map_rgb(top_bid, top_z, top_lut):
    shade = np.clip(0.72 + top_z * 0.035, 0.72, 1.22)
    rgb = top_lut[top_bid] * shade[..., None]
    seam = np.zeros_like(top_bid, dtype=bool)
    seam[:, 1:] |= np.abs(top_z[:, 1:] - top_z[:, :-1]) > 0.05
    seam[1:, :] |= np.abs(top_z[1:, :] - top_z[:-1, :]) > 0.05
    rgb[seam] *= 0.68
    rgb[top_bid == 0] = (15, 20, 28)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_unique_save_id(name):
    os.makedirs(SAVES_DIR, exist_ok=True)
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    if not cleaned:
        cleaned = "world"
    candidate = cleaned
    idx = 2
    while os.path.exists(os.path.join(SAVES_DIR, candidate)):
        candidate = f"{cleaned}_{idx}"
        idx += 1
    return candidate


def make_grain_textures(seed):
    rng = np.random.default_rng(seed)
    grain_top = 1.0 + rng.normal(0, 0.065, (32, 32)).astype(np.float32)
    grain_top[0, :] *= 0.78; grain_top[-1, :] *= 0.78; grain_top[:, 0] *= 0.78; grain_top[:, -1] *= 0.78

    grain_side = 1.0 + rng.normal(0, 0.06, (32, 32)).astype(np.float32)
    grain_side[8, :] *= 0.90; grain_side[16, :] *= 0.88; grain_side[24, :] *= 0.90
    grain_side[0, :] *= 0.70; grain_side[-1, :] *= 0.70; grain_side[:, 0] *= 0.75; grain_side[:, -1] *= 0.75

    return np.clip(grain_top, 0.45, 1.35), np.clip(grain_side, 0.45, 1.35)


def _hash2d_float(gx, gy, seed):
    ux = gx.astype(np.int64).astype(np.uint32)
    uy = gy.astype(np.int64).astype(np.uint32)
    s_term = np.uint32(((int(seed) & 0xFFFFFFFF) * 1442695041) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = ux * np.uint32(374761393) + uy * np.uint32(668265263) + s_term
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFF)).astype(np.float32) / np.float32(65535.0)


def _value_noise_chunk(wx, wy, seed, period):
    gx0 = np.floor(wx / period).astype(np.int64)
    gy0 = np.floor(wy / period).astype(np.int64)
    tx = (wx / period) - gx0
    ty = (wy / period) - gy0
    ux = tx * tx * (3.0 - 2.0 * tx)
    uy = ty * ty * (3.0 - 2.0 * ty)

    v00 = _hash2d_float(gx0, gy0, seed)
    v10 = _hash2d_float(gx0 + 1, gy0, seed)
    v01 = _hash2d_float(gx0, gy0 + 1, seed)
    v11 = _hash2d_float(gx0 + 1, gy0 + 1, seed)
    return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + (v01 * (1.0 - ux) + v11 * ux) * uy


def _fill_3d_from_layers(layers, top_bids=None, top_states=None):
    h, w = layers.shape
    block_ids = np.zeros((MAX_Z, h, w), dtype=np.uint8)
    block_states = np.zeros((MAX_Z, h, w), dtype=np.uint8)
    zz = np.arange(MAX_Z, dtype=np.int32)[:, None, None]

    solid = zz < layers[None, :, :]
    is_top = zz == (layers[None, :, :] - 1)

    surf_bid = top_bids if top_bids is not None else np.where(
        layers <= 1, 1,
        np.where(layers <= 3, 2, np.where(layers <= 6, 3, 4))
    ).astype(np.uint8)

    sub_bid = np.where(
        zz == 0, 1,
        np.where(zz >= (layers[None, :, :] - 2), 2, 4)
    ).astype(np.uint8)

    block_ids[solid] = sub_bid[solid]
    block_ids[is_top] = surf_bid[None, :, :].repeat(MAX_Z, axis=0)[is_top]

    if top_states is not None:
        block_states[is_top] = top_states[None, :, :].repeat(MAX_Z, axis=0)[is_top]

    max_hp = np.ones((MAX_Z, h, w), dtype=np.float32)
    for bid, b in BLOCKS.items():
        if bid > 0:
            max_hp[block_ids == bid] = b.hp
    return block_ids, block_states, max_hp


def _fill_basins_3d(block_ids, max_hp, layers, water_level=4, lava_max_area=20):
    """Заполняет котлованы: крупные водой (8), маленькие замкнутые — лавой (9)."""
    has_water = 8 in BLOCKS
    has_lava = 9 in BLOCKS
    if not has_water and not has_lava:
        return
    h, w = layers.shape
    mask = layers < water_level
    if not mask.any():
        return
    visited = np.zeros((h, w), dtype=bool)
    water_hp = BLOCKS[8].hp if has_water else 0.5
    lava_hp = BLOCKS[9].hp if has_lava else 0.5
    ys_all, xs_all = np.nonzero(mask)
    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        comp = []
        touches_border = False
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            if x <= 1 or x >= w - 2 or y <= 1 or y >= h - 2:
                touches_border = True
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        is_lava = has_lava and (not touches_border) and (len(comp) <= lava_max_area)
        bid = 9 if is_lava else (8 if has_water else 0)
        if bid == 0:
            continue
        f_hp = lava_hp if is_lava else water_hp
        for y, x in comp:
            lz = int(layers[y, x])
            block_ids[lz:water_level, y, x] = bid
            max_hp[lz:water_level, y, x] = f_hp


def _place_pine_tree_3d(block_ids, block_states, max_hp, lx, ly, base_z, height):
    if 12 not in BLOCKS or 13 not in BLOCKS:
        return False
    mz, h, w = block_ids.shape
    if lx < 2 or lx >= w - 2 or ly < 2 or ly >= h - 2 or base_z < 1 or base_z + height + 1 >= mz:
        return False
    log_hp, leaf_hp = BLOCKS[12].hp, BLOCKS[13].hp
    for dz in range(height):
        gz = base_z + dz
        t = dz / max(1, height - 1)
        block_ids[gz, ly, lx] = 12
        block_states[gz, ly, lx] = 2 if t < 0.35 else (1 if t < 0.72 else 0)
        max_hp[gz, ly, lx] = log_hp
    crown_start = max(2, int(height * 0.42))
    for dz in range(crown_start, height + 2):
        gz = base_z + dz
        if gz >= mz:
            break
        rel, top_dist = dz - crown_start, (height + 1) - dz
        rad = 0 if top_dist <= 0 else ((1 if rel % 2 == 0 else 0) if top_dist <= 2 else (2 if rel % 2 == 0 else 1))
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if rad == 2 and abs(dx) == 2 and abs(dy) == 2:
                    continue
                nx, ny = lx + dx, ly + dy
                if 0 <= nx < w and 0 <= ny < h and block_ids[gz, ny, nx] == 0:
                    block_ids[gz, ny, nx] = 13
                    block_states[gz, ny, nx] = 0
                    max_hp[gz, ny, nx] = leaf_hp
    return True


def _populate_pine_forest(block_ids, block_states, max_hp, layers, seed, cx=0, cy=0):
    if 12 not in BLOCKS or 13 not in BLOCKS:
        return
    h, w = layers.shape
    xs = np.arange(cx * w, (cx + 1) * w, dtype=np.float32)[None, :]
    ys = np.arange(cy * h, (cy + 1) * h, dtype=np.float32)[:, None]
    forest = _value_noise_chunk(xs, ys, seed + 211, 56.0)
    rng = np.random.default_rng((int(seed) ^ (cx * 73856093) ^ (cy * 19349663)) & 0x7FFFFFFF)
    has_sap, has_bush = 14 in BLOCKS, 15 in BLOCKS
    sap_hp = BLOCKS[14].hp if has_sap else 0.3
    bush_hp = BLOCKS[15].hp if has_bush else 0.35
    placed = []
    for _ in range(max(12, (w * h) // 180)):
        lx, ly = int(rng.integers(3, w - 3)), int(rng.integers(3, h - 3))
        lz = int(layers[ly, lx])
        if lz not in (4, 5, 6) or (float(forest[ly, lx]) < 0.44 and float(rng.random()) > 0.14):
            continue
        if any((lx - px) ** 2 + (ly - py) ** 2 < 10 for px, py in placed) or block_ids[lz, ly, lx] != 0:
            continue
        if _place_pine_tree_3d(block_ids, block_states, max_hp, lx, ly, lz, int(rng.integers(7, 13))):
            placed.append((lx, ly))
    for _ in range(max(16, (w * h) // 120)):
        lx, ly = int(rng.integers(1, w - 1)), int(rng.integers(1, h - 1))
        lz = int(layers[ly, lx])
        if lz not in (4, 5, 6) or block_ids[lz, ly, lx] != 0:
            continue
        if float(forest[ly, lx]) < 0.38 and float(rng.random()) > 0.20:
            continue
        if has_bush and float(rng.random()) < 0.78:
            block_ids[lz, ly, lx], block_states[lz, ly, lx], max_hp[lz, ly, lx] = 15, 0, bush_hp
        elif has_sap:
            block_ids[lz, ly, lx], block_states[lz, ly, lx], max_hp[lz, ly, lx] = 14, 0, sap_hp


def grow_pine_tree_world(world, wx, wy, base_z, height=9):
    if not world.in_bounds(wx, wy) or base_z < 1 or base_z + height + 1 >= world.MAX_Z:
        return False
    world.set_block(wx, wy, 0, wz=base_z, state=0)
    for dz in range(height):
        t = dz / max(1, height - 1)
        world.set_block(wx, wy, 12, wz=base_z + dz, state=(2 if t < 0.35 else (1 if t < 0.72 else 0)))
    crown_start = max(2, int(height * 0.42))
    for dz in range(crown_start, height + 2):
        gz = base_z + dz
        if gz >= world.MAX_Z:
            break
        rel, top_dist = dz - crown_start, (height + 1) - dz
        rad = 0 if top_dist <= 0 else ((1 if rel % 2 == 0 else 0) if top_dist <= 2 else (2 if rel % 2 == 0 else 1))
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if rad == 2 and abs(dx) == 2 and abs(dy) == 2:
                    continue
                tx, ty = wx + dx, wy + dy
                if world.in_bounds(tx, ty) and int(world.get_block_id(tx, ty, wz=gz)) == 0:
                    world.set_block(tx, ty, 13, wz=gz, state=0)
    return True


def generate_chunk(seed, cx, cy, size=64):
    xs = np.arange(cx * size, (cx + 1) * size, dtype=np.float32)[None, :]
    ys = np.arange(cy * size, (cy + 1) * size, dtype=np.float32)[:, None]

    n_macro = _value_noise_chunk(xs, ys, seed + 11, 96.0)
    n_hills = _value_noise_chunk(xs, ys, seed + 37, 32.0)
    n_med = _value_noise_chunk(xs, ys, seed + 73, 14.0)
    n_fine = _value_noise_chunk(xs, ys, seed + 109, 6.0)

    hval = n_macro * 0.48 + n_hills * 0.28 + n_med * 0.16 + n_fine * 0.08
    h_shaped = np.clip((hval - 0.18) / 0.64, 0.0, 1.0)
    h_shaped = h_shaped * 0.7 + (h_shaped * h_shaped) * 0.3

    layers = np.clip(np.floor(h_shaped * 11.5) + 1, 1, 12).astype(np.int32)
    block_ids, block_states, max_hp = _fill_3d_from_layers(layers)
    _fill_basins_3d(block_ids, max_hp, layers, water_level=4, lava_max_area=20)
    _populate_pine_forest(block_ids, block_states, max_hp, layers, seed, cx, cy)
    return block_ids, block_states, max_hp


class BaseWorld:
    MAX_Z = MAX_Z

    def __init__(self, seed=1337, layer_thickness=1.0, save_dir=None, save_meta=None):
        self.seed = seed
        self.layer_thickness = float(layer_thickness)
        self.save_dir = save_dir
        self.save_meta = dict(save_meta) if save_meta else {}
        self.grain_top, self.grain_side = make_grain_textures(seed)
        self.top_lut, self.side_lut = build_block_luts()
        self.origin_x = 0
        self.origin_y = 0
        self.w = 1
        self.h = 1
        self.dirty = True
        self.gpu_dirty = True
        self.lut_dirty = True
        self.dirty_voxels = []
        self.explored_chunks = {}
        self._dirty_map_chunks = set()

    def refresh_luts(self):
        self.top_lut, self.side_lut = build_block_luts()
        self.lut_dirty = True

    def default_spawn(self):
        return 0.5, 0.5

    def export_meta(self):
        return {"mode": "base", "world_limit": 0, "disk_cache": True, "w": int(self.w), "h": int(self.h)}

    def get_explored_chunks(self):
        return []

    def _to_local_xy(self, wx, wy):
        lx = int(math.floor(wx)) - self.origin_x
        ly = int(math.floor(wy)) - self.origin_y
        if 0 <= lx < self.w and 0 <= ly < self.h:
            return lx, ly
        return None

    def _block_shape(self, bid):
        b = BLOCKS.get(int(bid))
        return b.shape if b is not None else "full"

    def _top_height_offset(self, bid, st):
        sh = self._block_shape(bid)
        if sh == "slab" and (st % 6) == 0:
            return 0.5
        return 1.0

    def _recompute_top_all(self):
        solid = self.block_ids > 0
        any_solid = solid.any(axis=0)
        rev_idx = np.argmax(solid[::-1], axis=0)
        top_gz = np.where(any_solid, (MAX_Z - 1) - rev_idx, -1)
        safe_gz = np.maximum(0, top_gz)
        yy, xx = np.ogrid[:self.h, :self.w]

        self.top_bid = np.where(any_solid, self.block_ids[safe_gz, yy, xx], 0).astype(np.int32)
        top_st = np.where(any_solid, self.block_states[safe_gz, yy, xx], 0)
        self.top_hp_ratio = np.where(
            any_solid,
            self.hp[safe_gz, yy, xx] / np.maximum(0.1, self.max_hp[safe_gz, yy, xx]),
            1.0,
        ).astype(np.float32)

        slab_low = np.zeros_like(self.top_bid, dtype=bool)
        for bid, b in BLOCKS.items():
            if b.shape == "slab":
                slab_low |= (self.top_bid == bid) & ((top_st % 6) == 0)

        self.top_z = np.where(
            any_solid,
            np.where(slab_low, top_gz + 0.5, top_gz + 1.0) * self.layer_thickness,
            0.0,
        ).astype(np.float32)
        self.max_world_z = float(self.top_z.max()) if self.top_z.size else 0.0

    def _recompute_top_col(self, lx, ly):
        col_bids = self.block_ids[:, ly, lx]
        nz = np.flatnonzero(col_bids > 0)
        if len(nz) == 0:
            self.top_bid[ly, lx] = 0
            self.top_hp_ratio[ly, lx] = 1.0
            self.top_z[ly, lx] = 0.0
            return
        gz = int(nz[-1])
        bid = int(col_bids[gz])
        st = int(self.block_states[gz, ly, lx])
        self.top_bid[ly, lx] = bid
        self.top_hp_ratio[ly, lx] = float(self.hp[gz, ly, lx]) / max(0.1, float(self.max_hp[gz, ly, lx]))
        nz_val = (gz + self._top_height_offset(bid, st)) * self.layer_thickness
        self.top_z[ly, lx] = nz_val
        if nz_val > self.max_world_z:
            self.max_world_z = float(nz_val)

    def get_voxel(self, wx, wy, wz):
        gz = int(wz)
        if gz < 0 or gz >= MAX_Z:
            return 0, 0
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return 0, 0
        lx, ly = loc
        return int(self.block_ids[gz, ly, lx]), int(self.block_states[gz, ly, lx])

    def height(self, wx, wy):
        loc = self._to_local_xy(wx, wy)
        if loc is not None:
            return float(self.top_z[loc[1], loc[0]])
        return 1.0 * self.layer_thickness

    def top_voxel_z(self, wx, wy):
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return 0
        nz = np.flatnonzero(self.block_ids[:, loc[1], loc[0]] > 0)
        return int(nz[-1]) if len(nz) > 0 else 0

    def ground_below(self, x, y, max_z):
        loc = self._to_local_xy(x, y)
        if loc is None:
            return 1.0 * self.layer_thickness
        lx, ly = loc
        lt = self.layer_thickness
        fx = x - math.floor(x)
        fy = y - math.floor(y)
        start_gz = min(MAX_Z - 1, max(0, int(math.floor(max_z / lt + 0.02))))
        best = 0.0
        for gz in range(start_gz, -1, -1):
            bid = int(self.block_ids[gz, ly, lx])
            bdef = BLOCKS.get(bid)
            if bid <= 0 or bdef is None or not bdef.solid:
                continue
            st = int(self.block_states[gz, ly, lx])
            sh = self._block_shape(bid)
            for x0, y0, z0, x1, y1, z1 in voxel_boxes(sh, st):
                if (x0 - 1e-4 <= fx <= x1 + 1e-4) and (y0 - 1e-4 <= fy <= y1 + 1e-4):
                    surf = (gz + z1) * lt
                    if surf <= max_z + 1e-4 and surf > best:
                        best = surf
            if best > 0.0:
                return best
        return best

    def column_overlaps(self, x, y, z_low, z_high):
        loc = self._to_local_xy(x, y)
        if loc is None:
            return False
        lx, ly = loc
        lt = self.layer_thickness
        fx = x - math.floor(x)
        fy = y - math.floor(y)
        gz0 = max(0, int(math.floor(z_low / lt)))
        gz1 = min(MAX_Z - 1, int(math.floor((z_high - 1e-4) / lt)))
        for gz in range(gz0, gz1 + 1):
            bid = int(self.block_ids[gz, ly, lx])
            bdef = BLOCKS.get(bid)
            if bid <= 0 or bdef is None or not bdef.solid:
                continue
            st = int(self.block_states[gz, ly, lx])
            sh = bdef.shape
            for x0, y0, z0, x1, y1, z1 in voxel_boxes(sh, st):
                if (x0 - 1e-4 <= fx <= x1 + 1e-4) and (y0 - 1e-4 <= fy <= y1 + 1e-4):
                    v_bot = (gz + z0) * lt
                    v_top = (gz + z1) * lt
                    if z_low < v_top - 1e-4 and z_high > v_bot + 1e-4:
                        return True
        return False

    def ceiling_above(self, x, y, z_low, z_high):
        loc = self._to_local_xy(x, y)
        if loc is None:
            return None
        lx, ly = loc
        lt = self.layer_thickness
        fx = x - math.floor(x)
        fy = y - math.floor(y)
        gz0 = max(0, int(math.floor(z_low / lt)))
        gz1 = min(MAX_Z - 1, int(math.floor(z_high / lt)))
        best_c = None
        for gz in range(gz0, gz1 + 1):
            bid = int(self.block_ids[gz, ly, lx])
            bdef = BLOCKS.get(bid)
            if bid <= 0 or bdef is None or not bdef.solid:
                continue
            st = int(self.block_states[gz, ly, lx])
            sh = bdef.shape
            for x0, y0, z0, x1, y1, z1 in voxel_boxes(sh, st):
                if (x0 - 1e-4 <= fx <= x1 + 1e-4) and (y0 - 1e-4 <= fy <= y1 + 1e-4):
                    v_bot = (gz + z0) * lt
                    if v_bot >= z_low - 1e-4 and v_bot <= z_high:
                        if best_c is None or v_bot < best_c:
                            best_c = v_bot
        return best_c

    def is_point_solid(self, px, py, pz):
        if pz < 0.0:
            return True
        lt = self.layer_thickness
        gz = int(math.floor(pz / lt))
        if gz >= MAX_Z:
            return False
        gx, gy = int(math.floor(px)), int(math.floor(py))
        bid, st = self.get_voxel(gx, gy, gz)
        bdef = BLOCKS.get(bid)
        if bid <= 0 or bdef is None or not bdef.solid:
            return False
        sh = self._block_shape(bid)
        if sh == "full":
            return True
        fx, fy, fz = px - gx, py - gy, pz / lt - gz
        for x0, y0, z0, x1, y1, z1 in voxel_boxes(sh, st):
            if (x0 - 1e-4 <= fx <= x1 + 1e-4) and (y0 - 1e-4 <= fy <= y1 + 1e-4) and (z0 - 1e-4 <= fz <= z1 + 1e-4):
                return True
        return False

    def get_fluid_at(self, px, py, pz):
        if pz < 0.0:
            return None
        gz = int(math.floor(pz / self.layer_thickness))
        if gz >= MAX_Z:
            return None
        gx, gy = int(math.floor(px)), int(math.floor(py))
        bid, st = self.get_voxel(gx, gy, gz)
        if bid <= 0:
            return None
        bdef = BLOCKS.get(bid)
        if bdef is not None and getattr(bdef, 'is_fluid', False):
            return (bid, bdef, st)
        return None

    def raycast(self, ox, oy, oz, dx, dy, dz, max_dist=28.0, include_fluids=False):
        lt = self.layer_thickness
        inv_lt = 1.0 / lt
        t_enter = 0.0

        if oz >= MAX_Z * lt:
            if dz >= -1e-6:
                return None
            t_enter = (MAX_Z * lt - 1e-4 - oz) / dz
            if t_enter > max_dist:
                return None
        elif oz < 0.0:
            if dz <= 1e-6:
                return None
            t_enter = (1e-4 - oz) / dz
            if t_enter > max_dist:
                return None

        px, py, pz = ox + t_enter * dx, oy + t_enter * dy, oz + t_enter * dz
        gx, gy, gz = int(math.floor(px)), int(math.floor(py)), int(math.floor(pz * inv_lt))

        sx = 1 if dx >= 0.0 else -1
        sy = 1 if dy >= 0.0 else -1
        sz = 1 if dz >= 0.0 else -1

        idx = 1.0 / max(1e-7, abs(dx))
        idy = 1.0 / max(1e-7, abs(dy))
        idz = lt / max(1e-7, abs(dz))

        tmx = t_enter + ((gx + 1.0 - px) * idx if dx >= 0.0 else (px - gx) * idx)
        tmy = t_enter + ((gy + 1.0 - py) * idy if dy >= 0.0 else (py - gy) * idy)
        tmz = t_enter + (((gz + 1.0) * lt - pz) / abs(dz) if dz >= 0.0 else (pz - gz * lt) / abs(dz)) if abs(dz) > 1e-7 else 1e9

        entered_axis = 2

        for _ in range(int(max_dist * 3.0) + 16):
            if t_enter > max_dist or gz < 0 or gz >= MAX_Z:
                break
            if not self.in_bounds(gx, gy):
                if t_enter > 0.5:
                    break
            else:
                bid, st = self.get_voxel(gx, gy, gz)
                bdef_rc = BLOCKS.get(bid) if bid > 0 else None
                if bid > 0 and (include_fluids or (bdef_rc is not None and not getattr(bdef_rc, 'is_fluid', False))):
                    sh = bdef_rc.shape if bdef_rc is not None else 'full'
                    if sh == "full":
                        hx, hy, hz = ox + t_enter * dx, oy + t_enter * dy, oz + t_enter * dz
                        nx = -sx if entered_axis == 0 else 0
                        ny = -sy if entered_axis == 1 else 0
                        nz = -sz if entered_axis == 2 else 0
                        return gx, gy, gz, t_enter, hx, hy, hz, nx, ny, nz, gx + nx, gy + ny, gz + nz
                    else:
                        lox = ox - gx
                        loy = oy - gy
                        loz = oz * inv_lt - gz
                        ldz = dz * inv_lt
                        best_res = None
                        for bx0, by0, bz0, bx1, by1, bz1 in voxel_boxes(sh, st):
                            res = _ray_aabb(lox, loy, loz, dx, dy, ldz, bx0, by0, bz0, bx1, by1, bz1)
                            if res is not None and res[0] <= max_dist:
                                if best_res is None or res[0] < best_res[0]:
                                    best_res = res
                        if best_res is not None:
                            t_hit, nx, ny, nz = best_res
                            hx, hy, hz = ox + t_hit * dx, oy + t_hit * dy, oz + t_hit * dz
                            return gx, gy, gz, t_hit, hx, hy, hz, nx, ny, nz, gx + nx, gy + ny, gz + nz

            if tmx <= tmy and tmx <= tmz:
                t_enter = tmx
                tmx += idx
                gx += sx
                entered_axis = 0
            elif tmy <= tmz:
                t_enter = tmy
                tmy += idy
                gy += sy
                entered_axis = 1
            else:
                t_enter = tmz
                tmz += idz
                gz += sz
                entered_axis = 2
        return None

    def get_block_id(self, wx, wy, wz=None):
        if wz is None:
            loc = self._to_local_xy(wx, wy)
            return int(self.top_bid[loc[1], loc[0]]) if loc is not None else 3
        return self.get_voxel(wx, wy, wz)[0]

    def get_block_state(self, wx, wy, wz=None):
        if wz is None:
            wz = self.top_voxel_z(wx, wy)
        return self.get_voxel(wx, wy, wz)[1]

    def set_block_state(self, wx, wy, state, wz=None):
        return False

    def set_block(self, wx, wy, block_id, wz=None, state=None):
        return False

    def place_block(self, wx, wy, wz, block_id, state=None):
        return False

    def in_bounds(self, wx, wy):
        return False

    def update(self, px, py):
        pass

    def save_world_data(self):
        pass

    def close(self):
        pass

    def status_text(self):
        return f"{self.w}x{self.h}x{MAX_Z}"


class ManualWorld(BaseWorld):
    """Фиксированный 3D-мир."""
    def __init__(self, w=96, h=96, seed=1337, layer_thickness=1.0, save_dir=None, save_meta=None, load_existing=False):
        super().__init__(seed, layer_thickness, save_dir=save_dir, save_meta=save_meta)
        self.w, self.h = w, h
        self.min_x, self.max_x = 1.0, float(w - 2)
        self.min_y, self.max_y = 1.0, float(h - 2)
        self._map_thumb = None

        if load_existing and self._load_world_data():
            return

        rng = np.random.default_rng(seed)
        ch, cw = max(4, h // 8), max(4, w // 8)
        c = rng.random((ch, cw), dtype=np.float32)
        yy = np.linspace(0, ch - 1, h, dtype=np.float32)
        xx = np.linspace(0, cw - 1, w, dtype=np.float32)
        y0, x0 = np.floor(yy).astype(np.int32), np.floor(xx).astype(np.int32)
        y1, x1 = np.minimum(y0 + 1, ch - 1), np.minimum(x0 + 1, cw - 1)
        wy, wx = (yy - y0)[:, None], (xx - x0)[None, :]
        base = (
            c[y0[:, None], x0[None, :]] * (1 - wy) * (1 - wx)
            + c[y0[:, None], x1[None, :]] * (1 - wy) * wx
            + c[y1[:, None], x0[None, :]] * wy * (1 - wx)
            + c[y1[:, None], x1[None, :]] * wy * wx
        )
        detail = rng.random((h, w), dtype=np.float32)
        for _ in range(3):
            detail = (detail * 2.0 + np.roll(detail, 1, 0) + np.roll(detail, -1, 0) + np.roll(detail, 1, 1) + np.roll(detail, -1, 1)) / 6.0

        comb = base * 0.72 + detail * 0.28
        cmin, cmax = float(comb.min()), float(comb.max())
        if cmax > cmin + 1e-5:
            comb = (comb - cmin) / (cmax - cmin)

        layers = np.clip(np.floor(comb * 8.5) + 1, 1, 9).astype(np.int32)
        self.block_ids, self.block_states, self.max_hp = _fill_3d_from_layers(layers)
        _fill_basins_3d(self.block_ids, self.max_hp, layers, water_level=4, lava_max_area=20)
        _populate_pine_forest(self.block_ids, self.block_states, self.max_hp, layers, seed, 0, 0)
        self.hp = self.max_hp.copy()
        self._recompute_top_all()
        self._map_dirty = True

    def default_spawn(self):
        return self.w / 2 + 0.5, self.h / 2 + 0.5

    def export_meta(self):
        return {"mode": "manual", "world_limit": 0, "disk_cache": True, "w": int(self.w), "h": int(self.h)}

    def get_explored_chunks(self):
        if self._map_thumb is None or getattr(self, "_map_dirty", True):
            self._map_thumb = _render_2d_map_rgb(self.top_bid, self.top_z, self.top_lut)
            self._map_dirty = False
        return [(0, 0, self.w, self.h, self._map_thumb)]

    def _map_path(self):
        return os.path.join(self.save_dir, "manual_map.npz") if self.save_dir else None

    def _load_world_data(self):
        path = self._map_path()
        if not path or not os.path.exists(path):
            return False
        try:
            with np.load(path, allow_pickle=False) as d:
                bids = d["block_ids"]
                if bids.ndim == 2:
                    layers = d["layers"].astype(np.int32)
                    top_st = d["block_states"].astype(np.uint8) if "block_states" in d else None
                    self.block_ids, self.block_states, self.max_hp = _fill_3d_from_layers(layers, bids.astype(np.uint8), top_st)
                    self.hp = self.max_hp.copy()
                else:
                    self.block_ids = bids.astype(np.uint8)
                    self.block_states = d["block_states"].astype(np.uint8)
                    self.hp = d["hp"].astype(np.float32)
                    self.max_hp = d["max_hp"].astype(np.float32)
            _, self.h, self.w = self.block_ids.shape
            self.min_x, self.max_x = 1.0, float(self.w - 2)
            self.min_y, self.max_y = 1.0, float(self.h - 2)
            self._recompute_top_all()
            self._map_dirty = True
            self.dirty = True
            self.gpu_dirty = True
            return True
        except Exception:
            return False

    def save_world_data(self):
        path = self._map_path()
        if not path:
            return
        try:
            atomic_write_npz(
                path,
                block_ids=self.block_ids,
                block_states=self.block_states,
                hp=self.hp,
                max_hp=self.max_hp,
            )
        except Exception:
            pass

    def in_bounds(self, wx, wy):
        return 1 <= wx < self.w - 1 and 1 <= wy < self.h - 1

    def set_block_state(self, wx, wy, state, wz=None):
        if not self.in_bounds(wx, wy):
            return False
        gz = self.top_voxel_z(wx, wy) if wz is None else int(wz)
        if gz < 0 or gz >= MAX_Z or self.block_ids[gz, wy, wx] <= 0:
            return False
        st = int(state) & 255
        self.block_states[gz, wy, wx] = st
        self._recompute_top_col(wx, wy)
        self._map_dirty = True
        self.dirty = True
        self.dirty_voxels.append((wx, wy, gz))
        return True

    def set_block(self, wx, wy, block_id, wz=None, state=None):
        if not self.in_bounds(wx, wy):
            return False
        gz = self.top_voxel_z(wx, wy) if wz is None else int(wz)
        if gz < 0 or gz >= MAX_Z:
            return False
        bdef = BLOCKS.get(int(block_id))
        if bdef is None:
            return False
        st = bdef.default_state if state is None else (int(state) & 255)
        if bdef.id <= 0:
            st = 0
        self.block_ids[gz, wy, wx] = bdef.id
        self.block_states[gz, wy, wx] = st
        nhp = bdef.hp if bdef.id > 0 else 2.0
        self.max_hp[gz, wy, wx] = nhp
        self.hp[gz, wy, wx] = nhp
        self._recompute_top_col(wx, wy)
        self._map_dirty = True
        self.dirty = True
        self.dirty_voxels.append((wx, wy, gz))
        return True

    def damage(self, wx, wy, wz, amount):
        if not self.in_bounds(wx, wy) or wz < 0 or wz >= MAX_Z:
            return None
        cur_bid = int(self.block_ids[wz, wy, wx])
        if cur_bid <= 0 or getattr(BLOCKS.get(cur_bid), 'is_fluid', False):
            return None
        self.hp[wz, wy, wx] -= amount
        self.dirty_voxels.append((wx, wy, wz))
        if self.hp[wz, wy, wx] <= 0:
            drop_id = BLOCKS[cur_bid].drop_item_id if cur_bid in BLOCKS else cur_bid
            self.block_ids[wz, wy, wx] = 0
            self.block_states[wz, wy, wx] = 0
            self.max_hp[wz, wy, wx] = 1.0
            self.hp[wz, wy, wx] = 1.0
            self._recompute_top_col(wx, wy)
            self._map_dirty = True
            self.dirty = True
            return drop_id
        return None

    def place_block(self, wx, wy, wz, block_id, state=None):
        if not self.in_bounds(wx, wy) or wz < 0 or wz >= MAX_Z:
            return False
        cur_occ = int(self.block_ids[wz, wy, wx])
        if cur_occ > 0 and not getattr(BLOCKS.get(cur_occ), 'is_fluid', False):
            return False
        bdef = BLOCKS.get(block_id)
        if bdef is None or (not bdef.solid and not getattr(bdef, "is_fluid", False) and bdef.shape not in ("sapling", "bush")):
            return False
        st = bdef.default_state if state is None else (int(state) & 255)
        self.block_ids[wz, wy, wx] = bdef.id
        self.block_states[wz, wy, wx] = st
        self.max_hp[wz, wy, wx] = bdef.hp
        self.hp[wz, wy, wx] = bdef.hp
        self._recompute_top_col(wx, wy)
        self._map_dirty = True
        self.dirty = True
        self.dirty_voxels.append((wx, wy, wz))
        return True


class ChunkWorld(BaseWorld):
    """Чанковый 3D-мир (64x64x32) с кэшированием на диск."""
    CHUNK_SIZE = 64

    def __init__(self, seed=1337, layer_thickness=1.0, world_limit=0, disk_cache=True, radius_chunks=3,
                 save_dir=None, save_meta=None, start_x=0.5, start_y=0.5):
        super().__init__(seed, layer_thickness, save_dir=save_dir, save_meta=save_meta)
        self.radius = radius_chunks
        self.grid_side = 2 * radius_chunks + 1
        self.w = self.grid_side * self.CHUNK_SIZE
        self.h = self.grid_side * self.CHUNK_SIZE

        if world_limit > 0:
            half = world_limit * 0.5
            self.min_x, self.max_x = -half + 1.0, half - 2.0
            self.min_y, self.max_y = -half + 1.0, half - 2.0
        else:
            self.min_x, self.max_x = -1e6, 1e6
            self.min_y, self.max_y = -1e6, 1e6
        self.world_limit = world_limit

        self.disk_cache = bool(disk_cache)
        if self.save_dir is None:
            self.save_dir = os.path.join(SAVES_DIR, f"seed_{seed}")
        self.cache_dir = os.path.join(self.save_dir, "chunks")
        os.makedirs(self.cache_dir, exist_ok=True)

        self.chunks = {}
        self.pending = {}
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="chunk")

        self.block_ids = np.zeros((MAX_Z, self.h, self.w), dtype=np.uint8)
        self.block_states = np.zeros((MAX_Z, self.h, self.w), dtype=np.uint8)
        self.hp = np.ones((MAX_Z, self.h, self.w), dtype=np.float32)
        self.max_hp = np.ones((MAX_Z, self.h, self.w), dtype=np.float32)

        self.top_bid = np.zeros((self.h, self.w), dtype=np.int32)
        self.top_hp_ratio = np.ones((self.h, self.w), dtype=np.float32)
        self.top_z = np.zeros((self.h, self.w), dtype=np.float32)
        self.max_world_z = 0.0

        self._load_map_cache()

        self.center_chunk = None
        self.loaded_count = 0
        start_cx = int(math.floor(start_x)) // self.CHUNK_SIZE
        start_cy = int(math.floor(start_y)) // self.CHUNK_SIZE
        self._load_window_sync(start_cx, start_cy)

    def default_spawn(self):
        return 0.5, 0.5

    def export_meta(self):
        return {
            "mode": "chunked",
            "world_limit": int(self.world_limit),
            "disk_cache": bool(self.disk_cache),
            "w": int(self.w),
            "h": int(self.h),
        }

    def _map_cache_path(self):
        return os.path.join(self.save_dir, "map_cache.npz")

    def _load_map_cache(self):
        path = self._map_cache_path()
        if not os.path.exists(path):
            return
        try:
            with np.load(path, allow_pickle=False) as d:
                keys = d["keys"]
                thumbs = d["thumbs"]
            for i in range(len(keys)):
                self.explored_chunks[(int(keys[i, 0]), int(keys[i, 1]))] = thumbs[i].astype(np.uint8)
        except Exception:
            pass

    def _save_map_cache(self):
        self._refresh_dirty_map_chunks()
        if not self.explored_chunks:
            return
        try:
            keys = np.array(list(self.explored_chunks.keys()), dtype=np.int32)
            thumbs = np.stack(list(self.explored_chunks.values()), axis=0).astype(np.uint8)
            atomic_write_npz(self._map_cache_path(), keys=keys, thumbs=thumbs)
        except Exception:
            pass

    def _refresh_dirty_map_chunks(self):
        if not self._dirty_map_chunks or self.center_chunk is None:
            return
        S = self.CHUNK_SIZE
        pcx, pcy = self.center_chunk
        for cx, cy in list(self._dirty_map_chunks):
            gx_c = cx - (pcx - self.radius)
            gy_c = cy - (pcy - self.radius)
            if 0 <= gx_c < self.grid_side and 0 <= gy_c < self.grid_side:
                x0, x1 = gx_c * S, (gx_c + 1) * S
                y0, y1 = gy_c * S, (gy_c + 1) * S
                self.explored_chunks[(cx, cy)] = _render_2d_map_rgb(
                    self.top_bid[y0:y1, x0:x1],
                    self.top_z[y0:y1, x0:x1],
                    self.top_lut,
                )
        self._dirty_map_chunks.clear()

    def get_explored_chunks(self):
        self._refresh_dirty_map_chunks()
        S = self.CHUNK_SIZE
        return [(cx * S, cy * S, S, S, img) for (cx, cy), img in self.explored_chunks.items()]

    def _chunk_path(self, cx, cy):
        return os.path.join(self.cache_dir, f"c_{cx}_{cy}.npz")

    def _make_or_load_chunk(self, cx, cy):
        path = self._chunk_path(cx, cy)
        if os.path.exists(path):
            try:
                with np.load(path, allow_pickle=False) as d:
                    bids = d["block_ids"]
                    if bids.ndim == 2:
                        layers = d["layers"].astype(np.int32)
                        top_st = d["block_states"].astype(np.uint8) if "block_states" in d else None
                        block_ids, block_states, max_hp = _fill_3d_from_layers(layers, bids.astype(np.uint8), top_st)
                        hp = max_hp.copy()
                    else:
                        block_ids = bids.astype(np.uint8)
                        block_states = d["block_states"].astype(np.uint8)
                        hp = d["hp"].astype(np.float32)
                        max_hp = d["max_hp"].astype(np.float32)
                return {
                    "block_ids": block_ids, "block_states": block_states,
                    "hp": hp, "max_hp": max_hp, "modified": False
                }
            except Exception:
                pass
        block_ids, block_states, max_hp = generate_chunk(self.seed, cx, cy, self.CHUNK_SIZE)
        return {
            "block_ids": block_ids, "block_states": block_states,
            "hp": max_hp.copy(), "max_hp": max_hp, "modified": False
        }

    def _save_chunk_if_needed(self, cx, cy, ch, force=False):
        if (self.disk_cache or force) and ch["modified"]:
            try:
                atomic_write_npz(
                    self._chunk_path(cx, cy),
                    block_ids=ch["block_ids"],
                    block_states=ch["block_states"],
                    hp=ch["hp"],
                    max_hp=ch["max_hp"],
                )
                ch["modified"] = False
            except Exception:
                pass

    def save_world_data(self):
        for (cx, cy), ch in list(self.chunks.items()):
            self._save_chunk_if_needed(cx, cy, ch, force=True)
        self._save_map_cache()

    def _load_window_sync(self, pcx, pcy):
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                key = (pcx + dx, pcy + dy)
                if key not in self.chunks:
                    self.chunks[key] = self._make_or_load_chunk(*key)
        self._rebuild_active_window(pcx, pcy)
        self._schedule_prefetch(pcx, pcy)

    def _schedule_prefetch(self, pcx, pcy):
        r = self.radius + 1
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                key = (pcx + dx, pcy + dy)
                if key not in self.chunks and key not in self.pending:
                    self.pending[key] = self.executor.submit(self._make_or_load_chunk, *key)

    def _collect_pending(self):
        done_keys = [k for k, fut in self.pending.items() if fut.done()]
        for k in done_keys:
            fut = self.pending.pop(k)
            try:
                self.chunks[k] = fut.result()
            except Exception:
                pass
        return len(done_keys) > 0

    def _evict_far_chunks(self, pcx, pcy):
        keep_r = self.radius + 3
        drop = [k for k in self.chunks if abs(k[0] - pcx) > keep_r or abs(k[1] - pcy) > keep_r]
        for k in drop:
            if not self.disk_cache and self.chunks[k]["modified"]:
                continue
            ch = self.chunks.pop(k)
            self._save_chunk_if_needed(k[0], k[1], ch)

    def _rebuild_active_window(self, pcx, pcy):
        S = self.CHUNK_SIZE
        self.origin_x = (pcx - self.radius) * S
        self.origin_y = (pcy - self.radius) * S
        for gy_c, cy in enumerate(range(pcy - self.radius, pcy + self.radius + 1)):
            y0, y1 = gy_c * S, (gy_c + 1) * S
            for gx_c, cx in enumerate(range(pcx - self.radius, pcx + self.radius + 1)):
                x0, x1 = gx_c * S, (gx_c + 1) * S
                ch = self.chunks[(cx, cy)]
                self.block_ids[:, y0:y1, x0:x1] = ch["block_ids"]
                self.block_states[:, y0:y1, x0:x1] = ch["block_states"]
                self.hp[:, y0:y1, x0:x1] = ch["hp"]
                self.max_hp[:, y0:y1, x0:x1] = ch["max_hp"]
        self._recompute_top_all()
        self.center_chunk = (pcx, pcy)
        self.loaded_count = len(self.chunks)
        for gy_c, cy in enumerate(range(pcy - self.radius, pcy + self.radius + 1)):
            y0, y1 = gy_c * S, (gy_c + 1) * S
            for gx_c, cx in enumerate(range(pcx - self.radius, pcx + self.radius + 1)):
                if (cx, cy) not in self.explored_chunks or (cx, cy) in self._dirty_map_chunks:
                    x0, x1 = gx_c * S, (gx_c + 1) * S
                    self.explored_chunks[(cx, cy)] = _render_2d_map_rgb(
                        self.top_bid[y0:y1, x0:x1],
                        self.top_z[y0:y1, x0:x1],
                        self.top_lut,
                    )
                    self._dirty_map_chunks.discard((cx, cy))
        self.dirty = True
        self.gpu_dirty = True
        self.dirty_voxels.clear()

    def update(self, px, py):
        self._collect_pending()
        pcx = int(math.floor(px)) // self.CHUNK_SIZE
        pcy = int(math.floor(py)) // self.CHUNK_SIZE
        if (pcx, pcy) != self.center_chunk:
            self._schedule_prefetch(pcx, pcy)
            ready = all(
                (pcx + dx, pcy + dy) in self.chunks
                for dy in range(-self.radius, self.radius + 1)
                for dx in range(-self.radius, self.radius + 1)
            )
            if ready:
                self._rebuild_active_window(pcx, pcy)
                self._evict_far_chunks(pcx, pcy)

    def in_bounds(self, wx, wy):
        return self.min_x <= wx <= self.max_x and self.min_y <= wy <= self.max_y

    def set_block_state(self, wx, wy, state, wz=None):
        if not self.in_bounds(wx, wy):
            return False
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return False
        lx, ly = loc
        gz = self.top_voxel_z(wx, wy) if wz is None else int(wz)
        if gz < 0 or gz >= MAX_Z or self.block_ids[gz, ly, lx] <= 0:
            return False
        cx, cy = wx // self.CHUNK_SIZE, wy // self.CHUNK_SIZE
        ch = self.chunks.get((cx, cy))
        if ch is None:
            return False
        sx, sy = wx - cx * self.CHUNK_SIZE, wy - cy * self.CHUNK_SIZE
        st = int(state) & 255
        ch["block_states"][gz, sy, sx] = st
        ch["modified"] = True
        self.block_states[gz, ly, lx] = st
        self._recompute_top_col(lx, ly)
        self._dirty_map_chunks.add((cx, cy))
        self.dirty = True
        self.dirty_voxels.append((lx, ly, gz))
        return True

    def set_block(self, wx, wy, block_id, wz=None, state=None):
        if not self.in_bounds(wx, wy):
            return False
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return False
        bdef = BLOCKS.get(int(block_id))
        if bdef is None:
            return False
        lx, ly = loc
        gz = self.top_voxel_z(wx, wy) if wz is None else int(wz)
        if gz < 0 or gz >= MAX_Z:
            return False
        cx, cy = wx // self.CHUNK_SIZE, wy // self.CHUNK_SIZE
        ch = self.chunks.get((cx, cy))
        if ch is None:
            return False
        sx, sy = wx - cx * self.CHUNK_SIZE, wy - cy * self.CHUNK_SIZE
        st = bdef.default_state if state is None else (int(state) & 255)
        if bdef.id <= 0:
            st = 0
        ch["block_ids"][gz, sy, sx] = bdef.id
        ch["block_states"][gz, sy, sx] = st
        nhp = bdef.hp if bdef.id > 0 else 2.0
        ch["max_hp"][gz, sy, sx] = nhp
        ch["hp"][gz, sy, sx] = nhp
        ch["modified"] = True

        self.block_ids[gz, ly, lx] = bdef.id
        self.block_states[gz, ly, lx] = st
        self.max_hp[gz, ly, lx] = nhp
        self.hp[gz, ly, lx] = nhp
        self._recompute_top_col(lx, ly)
        self._dirty_map_chunks.add((cx, cy))
        self.dirty = True
        self.dirty_voxels.append((lx, ly, gz))
        return True

    def damage(self, wx, wy, wz, amount):
        if not self.in_bounds(wx, wy) or wz < 0 or wz >= MAX_Z:
            return None
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return None
        lx, ly = loc
        cx, cy = wx // self.CHUNK_SIZE, wy // self.CHUNK_SIZE
        ch = self.chunks.get((cx, cy))
        if ch is None:
            return None
        sx, sy = wx - cx * self.CHUNK_SIZE, wy - cy * self.CHUNK_SIZE
        cur_bid = int(ch["block_ids"][wz, sy, sx])
        if cur_bid <= 0 or getattr(BLOCKS.get(cur_bid), "is_fluid", False):
            return None

        ch["hp"][wz, sy, sx] -= amount
        ch["modified"] = True
        self.hp[wz, ly, lx] = ch["hp"][wz, sy, sx]
        self.dirty_voxels.append((lx, ly, wz))

        if ch["hp"][wz, sy, sx] <= 0:
            drop_id = BLOCKS[cur_bid].drop_item_id if cur_bid in BLOCKS else cur_bid
            ch["block_ids"][wz, sy, sx] = 0
            ch["block_states"][wz, sy, sx] = 0
            ch["max_hp"][wz, sy, sx] = 1.0
            ch["hp"][wz, sy, sx] = 1.0

            self.block_ids[wz, ly, lx] = 0
            self.block_states[wz, ly, lx] = 0
            self.max_hp[wz, ly, lx] = 1.0
            self.hp[wz, ly, lx] = 1.0
            self._recompute_top_col(lx, ly)
            self._dirty_map_chunks.add((cx, cy))
            self.dirty = True
            return drop_id
        return None

    def place_block(self, wx, wy, wz, block_id, state=None):
        if not self.in_bounds(wx, wy) or wz < 0 or wz >= MAX_Z:
            return False
        loc = self._to_local_xy(wx, wy)
        if loc is None:
            return False
        lx, ly = loc
        cur_occ = int(self.block_ids[wz, ly, lx])
        if cur_occ > 0 and not getattr(BLOCKS.get(cur_occ), 'is_fluid', False):
            return False
        bdef = BLOCKS.get(block_id)
        if bdef is None or (not bdef.solid and not getattr(bdef, "is_fluid", False) and bdef.shape not in ("sapling", "bush")):
            return False
        cx, cy = wx // self.CHUNK_SIZE, wy // self.CHUNK_SIZE
        ch = self.chunks.get((cx, cy))
        if ch is None:
            return False
        sx, sy = wx - cx * self.CHUNK_SIZE, wy - cy * self.CHUNK_SIZE
        st = bdef.default_state if state is None else (int(state) & 255)

        ch["block_ids"][wz, sy, sx] = bdef.id
        ch["block_states"][wz, sy, sx] = st
        ch["max_hp"][wz, sy, sx] = bdef.hp
        ch["hp"][wz, sy, sx] = bdef.hp
        ch["modified"] = True

        self.block_ids[wz, ly, lx] = bdef.id
        self.block_states[wz, ly, lx] = st
        self.max_hp[wz, ly, lx] = bdef.hp
        self.hp[wz, ly, lx] = bdef.hp
        self._recompute_top_col(lx, ly)
        self._dirty_map_chunks.add((cx, cy))
        self.dirty = True
        self.dirty_voxels.append((lx, ly, wz))
        return True

    def status_text(self):
        lim = "∞" if self.world_limit == 0 else f"{self.world_limit}x{self.world_limit}"
        return f"3D-Чанки({lim}), кэш={self.loaded_count}"

    def close(self):
        self.save_world_data()
        self.executor.shutdown(wait=False, cancel_futures=True)


def list_saved_worlds():
    os.makedirs(SAVES_DIR, exist_ok=True)
    worlds = []
    for entry in os.listdir(SAVES_DIR):
        wdir = os.path.join(SAVES_DIR, entry)
        meta_path = os.path.join(wdir, "world.json")
        if not os.path.isdir(wdir) or not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["save_id"] = data.get("save_id") or entry
            data["_dir"] = wdir
            worlds.append(data)
        except Exception:
            continue
    worlds.sort(key=lambda d: d.get("updated_at", ""), reverse=True)
    return worlds


def delete_saved_world(save_id):
    wdir = os.path.join(SAVES_DIR, save_id)
    if os.path.isdir(wdir):
        shutil.rmtree(wdir, ignore_errors=True)


def load_world_from_save(save_id):
    wdir = os.path.join(SAVES_DIR, save_id)
    meta_path = os.path.join(wdir, "world.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        save_data = json.load(f)

    mode = save_data.get("mode", "chunked")
    seed = int(save_data.get("seed", 1337))
    lt = float(save_data.get("layer_thickness", 1.0))
    player = save_data.get("player", {})

    if mode == "manual":
        w = int(save_data.get("w", 96))
        h = int(save_data.get("h", 96))
        world = ManualWorld(w, h, seed, lt, save_dir=wdir, save_meta=save_data, load_existing=True)
    else:
        lim = int(save_data.get("world_limit", 0))
        dcache = bool(save_data.get("disk_cache", True))
        sx = float(player.get("x", 0.5))
        sy = float(player.get("y", 0.5))
        world = ChunkWorld(seed, lt, world_limit=lim, disk_cache=dcache, save_dir=wdir, save_meta=save_data, start_x=sx, start_y=sy)

    return world, save_data