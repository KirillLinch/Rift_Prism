# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import os
import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

from config import APP_DIR

TILE = 32
COLS = 16
ATLAS_SIZE = TILE * COLS
MAX_TILES = COLS * COLS

CHECKER_A = (0, 0, 0)
CHECKER_B = (255, 0, 255)


def checker_tile():
    t = np.zeros((TILE, TILE, 3), dtype=np.uint8)
    c = TILE // 4
    idx = (np.arange(TILE) // c)
    mask = (idx[:, None] + idx[None, :]) % 2 == 0
    t[mask] = CHECKER_A
    t[~mask] = CHECKER_B
    return t


def placeholder_tile(color, seed=0):
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    rng = np.random.default_rng((int(seed) & 0x7FFFFFFF) + 1)
    n = 1.0 + rng.normal(0.0, 0.045, (TILE, TILE)).astype(np.float32)
    edge = np.ones((TILE, TILE), dtype=np.float32)
    edge[0, :] *= 0.92
    edge[-1, :] *= 0.92
    edge[:, 0] *= 0.92
    edge[:, -1] *= 0.92
    return np.clip(base[None, None, :] * (n * edge)[..., None], 0, 255).astype(np.uint8)


def _render_iso_block_icon(top_img, side_img, shape="full"):
    """Строит 32x32 RGBA изометрическую иконку блока из его top/side текстур."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    y_bot = 28 if shape != "slab" else 23
    y_mid = 14 if shape != "slab" else 17
    y_top = 4 if shape != "slab" else 12
    x_mid = 16
    half_w = 12

    for py in range(TILE):
        for px in range(TILE):
            dx = px + 0.5 - x_mid
            dy = py + 0.5
            # Верхняя грань (ромб)
            u_top = (dx / half_w + (dy - y_top) / (y_mid - y_top) * 2.0) * 0.5
            v_top = ((dy - y_top) / (y_mid - y_top) * 2.0 - dx / half_w) * 0.5
            if 0.0 <= u_top <= 1.0 and 0.0 <= v_top <= 1.0:
                if shape == "stairs" and u_top > 0.52 and dy < y_top + (y_mid - y_top) * 0.45:
                    continue
                tx = min(TILE - 1, max(0, int(u_top * (TILE - 1))))
                ty = min(TILE - 1, max(0, int(v_top * (TILE - 1))))
                c = top_img[ty, tx].astype(np.float32) * 1.08
                if u_top < 0.06 or u_top > 0.94 or v_top < 0.06 or v_top > 0.94:
                    c *= 0.78
                out[py, px, :3] = np.clip(c, 0, 255).astype(np.uint8)
                out[py, px, 3] = 255
                continue

            # Левая боковая грань
            if -half_w <= dx < 0.0:
                t_x = (dx + half_w) / half_w
                y0 = (y_top + y_mid) * 0.5 + (y_mid - (y_top + y_mid) * 0.5) * t_x
                y1 = y0 + (y_bot - y_mid)
                if y0 <= dy <= y1:
                    t_y = (dy - y0) / max(1.0, y1 - y0)
                    tx = min(TILE - 1, max(0, int(t_x * (TILE - 1))))
                    ty = min(TILE - 1, max(0, int(t_y * (TILE - 1))))
                    c = side_img[ty, tx].astype(np.float32) * 0.88
                    if t_x < 0.08 or t_y > 0.92:
                        c *= 0.72
                    out[py, px, :3] = np.clip(c, 0, 255).astype(np.uint8)
                    out[py, px, 3] = 255
                    continue

            # Правая боковая грань
            if 0.0 <= dx <= half_w:
                t_x = dx / half_w
                y0 = y_mid - (y_mid - (y_top + y_mid) * 0.5) * t_x
                y1 = y0 + (y_bot - y_mid)
                if y0 <= dy <= y1:
                    t_y = (dy - y0) / max(1.0, y1 - y0)
                    tx = min(TILE - 1, max(0, int(t_x * (TILE - 1))))
                    ty = min(TILE - 1, max(0, int(t_y * (TILE - 1))))
                    c = side_img[ty, tx].astype(np.float32) * 0.70
                    if t_x > 0.92 or t_y > 0.92:
                        c *= 0.72
                    out[py, px, :3] = np.clip(c, 0, 255).astype(np.uint8)
                    out[py, px, 3] = 255

    if shape == "stairs":
        # Небольшая выемка-ступень на правой грани для узнаваемости
        for py in range(y_top, y_top + 6):
            for px in range(x_mid - 2, x_mid + 9):
                if 0 <= py < TILE and 0 <= px < TILE:
                    out[py, px, 3] = 0
    return out


def _render_wrench_icon(color):
    """Пиксель-арт иконка гаечного ключа (32x32 RGBA)."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    dark = np.clip(base * 0.55, 0, 255).astype(np.uint8)
    mid = np.clip(base * 0.92, 0, 255).astype(np.uint8)
    light = np.clip(base * 1.25 + 35, 0, 255).astype(np.uint8)

    for py in range(TILE):
        for px in range(TILE):
            # Диагональная рукоятка
            d_axis = abs((px - 16) + (py - 16))
            along = (px - 16) - (py - 16)
            if -16 <= along <= 10 and d_axis <= 3.1:
                col = light if (px - 16) + (py - 16) < -0.5 else (dark if d_axis > 2.0 else mid)
                out[py, px, :3] = col
                out[py, px, 3] = 255
            # Головка ключа (вверху справа)
            dist_h = np.hypot(px - 22.5, py - 9.5)
            if dist_h <= 6.2:
                # Вырез зева ключа
                if px > 21.5 and py < 10.5 and abs((px - 24.5) + (py - 7.5)) < 2.3:
                    continue
                col = light if dist_h < 3.6 else (dark if dist_h > 5.0 else mid)
                out[py, px, :3] = col
                out[py, px, 3] = 255
            # Кольцо на конце рукоятки (внизу слева)
            dist_b = np.hypot(px - 8.5, py - 23.5)
            if 1.8 <= dist_b <= 4.3:
                col = dark if dist_b > 3.4 else mid
                out[py, px, :3] = col
                out[py, px, 3] = 255
    return out


def _render_shard_icon(color):
    """Пиксель-арт иконка кристаллического осколка (32x32 RGBA)."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    c_dark = np.clip(base * 0.58, 0, 255).astype(np.uint8)
    c_mid = np.clip(base, 0, 255).astype(np.uint8)
    c_hi = np.clip(base * 1.28 + 40, 0, 255).astype(np.uint8)

    for py in range(TILE):
        for px in range(TILE):
            u = (px - 16.0) / 9.5
            v = (py - 16.0) / 12.5
            diamond = abs(u) + abs(v)
            if diamond <= 1.0:
                if diamond > 0.86:
                    col = c_dark
                elif u < -0.05 and v < 0.2:
                    col = c_hi
                elif u >= -0.05 and v >= -0.1:
                    col = c_dark
                else:
                    col = c_mid
                out[py, px, :3] = col
                out[py, px, 3] = 255
    return out



def _render_pickaxe_icon(color):
    """Пиксель-арт иконка кирки (32x32 RGBA)."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    wood_d = np.array([98, 66, 38], dtype=np.uint8)
    wood_m = np.array([140, 96, 56], dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    head_d = np.clip(base * 0.62, 0, 255).astype(np.uint8)
    head_m = np.clip(base, 0, 255).astype(np.uint8)
    head_h = np.clip(base * 1.25 + 30, 0, 255).astype(np.uint8)

    for py in range(TILE):
        for px in range(TILE):
            # Деревянная рукоятка по диагонали
            d_axis = abs((px - 16) + (py - 16))
            along = (px - 16) - (py - 16)
            if -14 <= along <= 12 and d_axis <= 1.8:
                out[py, px, :3] = wood_d if d_axis > 1.0 else wood_m
                out[py, px, 3] = 255
            # Изогнутая металлическая головка
            dist_c = np.hypot(px - 11.0, py - 21.0)
            if 11.5 <= dist_c <= 15.8 and px >= 7 and py <= 24 and (px - py) >= -6:
                if dist_c > 14.4:
                    out[py, px, :3] = head_d
                elif dist_c < 12.8:
                    out[py, px, :3] = head_h
                else:
                    out[py, px, :3] = head_m
                out[py, px, 3] = 255
    return out


def _render_bucket_icon(color, liquid_color=None):
    """Пиксель-арт иконка ведра (пустого, с водой или лавой)."""
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    rim = np.clip(base * 0.58, 0, 255).astype(np.uint8)
    mid = np.clip(base * 0.92, 0, 255).astype(np.uint8)
    hi = np.clip(base * 1.22 + 25, 0, 255).astype(np.uint8)

    for py in range(TILE):
        for px in range(TILE):
            # Дужка ведра
            dx_h = (px - 15.5) / 8.5
            dy_h = (py - 10.5) / 5.5
            rh = np.hypot(dx_h, dy_h)
            if 0.78 <= rh <= 1.04 and py <= 11:
                out[py, px, :3] = rim
                out[py, px, 3] = 255
            # Корпус ведра (трапеция)
            if 11 <= py <= 26:
                t = (py - 11) / 15.0
                hw = 9.0 - 2.6 * t
                dx = abs(px - 15.5)
                if dx <= hw:
                    if py == 26 or dx >= hw - 1.2 or (py == 11 and dx >= hw - 2.0):
                        out[py, px, :3] = rim
                    elif px < 13.5:
                        out[py, px, :3] = hi
                    else:
                        out[py, px, :3] = mid
                    out[py, px, 3] = 255
            # Жидкость сверху
            if liquid_color is not None and 10 <= py <= 15:
                dx_l = (px - 15.5) / 7.8
                dy_l = (py - 12.2) / 2.6
                rl = np.hypot(dx_l, dy_l)
                if rl <= 1.0:
                    lc = np.clip(np.array(liquid_color, dtype=np.float32), 0, 255)
                    shade = 1.15 if (px < 15 and py < 12.5) else (0.82 if rl > 0.82 else 1.0)
                    out[py, px, :3] = np.clip(lc * shade, 0, 255).astype(np.uint8)
                    out[py, px, 3] = 255
    return out



def _render_sapling_icon(color):
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    bark = np.array([92, 60, 36], dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    g_d = np.clip(base * 0.72, 0, 255).astype(np.uint8)
    g_m = np.clip(base, 0, 255).astype(np.uint8)
    g_h = np.clip(base * 1.25 + 16, 0, 255).astype(np.uint8)
    for py in range(20, 29):
        for px in range(14, 18):
            out[py, px, :3] = bark
            out[py, px, 3] = 255
    for y0, y1, hw_top, hw_bot in ((5, 13, 1, 6), (11, 20, 2, 9), (17, 24, 3, 10)):
        for py in range(y0, y1):
            t = (py - y0) / max(1, y1 - y0 - 1)
            hw = hw_top + (hw_bot - hw_top) * t
            for px in range(TILE):
                dx = px - 15.5
                if abs(dx) <= hw:
                    out[py, px, :3] = g_h if dx < -hw * 0.3 else (g_d if (dx > hw * 0.45 or py == y1 - 1) else g_m)
                    out[py, px, 3] = 255
    return out


def _render_bush_icon(color):
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    g_d = np.clip(base * 0.68, 0, 255).astype(np.uint8)
    g_m = np.clip(base, 0, 255).astype(np.uint8)
    g_h = np.clip(base * 1.24 + 14, 0, 255).astype(np.uint8)
    for py in range(13, 28):
        for px in range(4, 28):
            dx = (px - 15.5) / 11.0
            dy = (py - 22.5) / 8.5
            r = dx * dx + dy * dy
            if r <= 1.0 and py >= 14:
                if py <= 16 and abs(px - 15.5) > 6:
                    continue
                out[py, px, :3] = g_d if (r > 0.72 or py >= 26) else (g_h if (py < 18 and px < 17) else g_m)
                out[py, px, 3] = 255
    return out



def _rift_render_geology_icon(color, kind):
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    rng = np.random.default_rng(712 + kind)
    base = np.array(color, dtype=np.float32)
    # irregular angular fragments, pixel-art style
    for _ in range(5 if kind == 0 else 3):
        cx, cy = int(rng.integers(8, 24)), int(rng.integers(8, 24))
        rx, ry = int(rng.integers(3, 8)), int(rng.integers(3, 7))
        shade = np.clip(base * float(rng.uniform(.72, 1.22)), 0, 255).astype(np.uint8)
        for y in range(max(0, cy-ry), min(TILE, cy+ry+1)):
            for x in range(max(0, cx-rx), min(TILE, cx+rx+1)):
                if abs(x-cx)/max(1,rx) + abs(y-cy)/max(1,ry) <= 1.15 and rng.random() > .12:
                    out[y,x,:3] = shade; out[y,x,3] = 255
    return out

def _render_generic_item_icon(color):
    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)
    base = np.clip(np.array(color, dtype=np.float32), 0, 255)
    for py in range(6, 26):
        for px in range(6, 26):
            dx = (px - 15.5) / 9.5
            dy = (py - 15.5) / 9.5
            r = max(abs(dx), abs(dy)) * 0.72 + np.hypot(dx, dy) * 0.28
            if r <= 1.0:
                shade = 1.18 - 0.35 * (dx + dy) * 0.5
                if r > 0.85:
                    shade *= 0.68
                out[py, px, :3] = np.clip(base * shade, 0, 255).astype(np.uint8)
                out[py, px, 3] = 255
    return out


class TextureLib:
    """Управление атласами текстур (top / side / mesh) и иконками предметов."""

    def __init__(self, tex_dir=None):
        self.tex_dir = tex_dir or os.path.join(APP_DIR, "textures")
        self.version = 0
        self.top_atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.uint8)
        self.side_atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.uint8)
        self.mesh_atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.uint8)
        self.block_top_tile = {}
        self.block_side_tile = {}
        self._mesh_tiles = {}
        self._icon_cache = {}
        self._next_tile = 1
        chk = checker_tile()
        self._write(self.top_atlas, 0, chk)
        self._write(self.side_atlas, 0, chk)
        self._write(self.mesh_atlas, 0, chk)

    def _write(self, atlas, tile, img):
        ox, oy = (tile % COLS) * TILE, (tile // COLS) * TILE
        atlas[oy:oy + TILE, ox:ox + TILE] = img

    def tile_image(self, tile):
        ox, oy = (tile % COLS) * TILE, (tile // COLS) * TILE
        return self.mesh_atlas[oy:oy + TILE, ox:ox + TILE]

    def block_top_image(self, bid):
        tile = self.block_top_tile.get(int(bid), 0)
        ox, oy = (tile % COLS) * TILE, (tile // COLS) * TILE
        return self.top_atlas[oy:oy + TILE, ox:ox + TILE]

    def block_side_image(self, bid):
        tile = self.block_side_tile.get(int(bid), 0)
        ox, oy = (tile % COLS) * TILE, (tile // COLS) * TILE
        return self.side_atlas[oy:oy + TILE, ox:ox + TILE]

    def _alloc(self):
        t = self._next_tile
        if self._next_tile < MAX_TILES - 1:
            self._next_tile += 1
        return t

    def _load_rel(self, rel_path):
        if Image is None:
            return None
        path = os.path.join(self.tex_dir, rel_path)
        if not os.path.isfile(path):
            return None
        try:
            with Image.open(path) as im:
                return np.asarray(im.convert("RGB").resize((TILE, TILE), Image.NEAREST), dtype=np.uint8)
        except Exception:
            return None

    def _load_rel_rgba(self, rel_path):
        if Image is None:
            return None
        path = os.path.join(self.tex_dir, rel_path)
        if not os.path.isfile(path):
            return None
        try:
            with Image.open(path) as im:
                return np.asarray(im.convert("RGBA").resize((TILE, TILE), Image.NEAREST), dtype=np.uint8)
        except Exception:
            return None

    def _load_block_face(self, b, blocks, face):
        candidates = []
        spec = getattr(b, "tex_top" if face == "top" else "tex_side", None)
        if spec:
            candidates.append(spec)
        candidates.extend([
            f"blocks/{b.code}_{face}.png", f"blocks/{b.code}_{face}.jpg",
            f"blocks/{b.code}.png", f"blocks/{b.code}.jpg",
        ])
        base_id = getattr(b, "base_block_id", b.id)
        if base_id != b.id and base_id in blocks:
            base = blocks[base_id]
            base_spec = getattr(base, "tex_top" if face == "top" else "tex_side", None)
            if base_spec:
                candidates.append(base_spec)
            candidates.extend([
                f"blocks/{base.code}_{face}.png", f"blocks/{base.code}_{face}.jpg",
                f"blocks/{base.code}.png", f"blocks/{base.code}.jpg",
            ])
        for rel in candidates:
            img = self._load_rel(rel)
            if img is not None:
                return img
        return None

    def refresh_blocks(self, blocks):
        for bid, b in blocks.items():
            if bid <= 0 or bid >= 256:
                continue
            seed_id = getattr(b, "base_block_id", bid)
            top_img = self._load_block_face(b, blocks, "top")
            if top_img is None:
                top_img = placeholder_tile(b.top_color, seed=seed_id * 7 + 1)

            side_img = self._load_block_face(b, blocks, "side")
            if side_img is None:
                side_img = placeholder_tile(b.side_color, seed=seed_id * 7 + 2)

            if bid not in self.block_top_tile:
                self.block_top_tile[bid] = self._alloc()
                self.block_side_tile[bid] = self._alloc()
            self._write(self.top_atlas, self.block_top_tile[bid], top_img)
            self._write(self.side_atlas, self.block_side_tile[bid], side_img)
        self._icon_cache.clear()
        self.version += 1

    def mesh_tile(self, code, fallback_color=None):
        key = f"mesh:{code}"
        if key in self._mesh_tiles:
            return self._mesh_tiles[key]
        img = self._load_rel(f"meshes/{code}.png")
        if img is None:
            img = self._load_rel(f"meshes/{code}.jpg")
        if img is None:
            if fallback_color is None:
                img = checker_tile()
            else:
                img = placeholder_tile(fallback_color, seed=abs(hash(key)) % 100000 + 3)
        t = self._alloc()
        self._write(self.mesh_atlas, t, img)
        self._mesh_tiles[key] = t
        self.version += 1
        return t

    def item_tile(self, item_id, code, color):
        key = f"item:{item_id}"
        if key in self._mesh_tiles:
            return self._mesh_tiles[key]
        img = self._load_rel(f"items/{code}.png")
        if img is None:
            img = self._load_rel(f"items/{code}.jpg")
        if img is None:
            img = placeholder_tile(color, seed=item_id * 13 + 5)
        t = self._alloc()
        self._write(self.mesh_atlas, t, img)
        self._mesh_tiles[key] = t
        self.version += 1
        return t

    def get_item_icon_rgba(self, item_def, blocks=None):
        """Возвращает 32x32 RGBA numpy-спрайт предмета или изометрическую иконку блока."""
        if item_def is None:
            return np.zeros((TILE, TILE, 4), dtype=np.uint8)
        cache_key = (int(item_def.id), self.version)
        cached = self._icon_cache.get(cache_key)
        if cached is not None:
            return cached

        icon = self._load_rel_rgba(f"items/{item_def.code}.png")
        if icon is None:
            icon = self._load_rel_rgba(f"items/{item_def.code}.jpg")

        if icon is None:
            if item_def.code == "pine_sapling":
                icon = _render_sapling_icon(item_def.color)
            elif item_def.code == "pine_bush":
                icon = _render_bush_icon(item_def.color)
        if icon is None and item_def.code in ("stone_chip", "silicon_chunk", "quartz_piece"):
            icon = _rift_render_geology_icon(item_def.color, {"stone_chip": 0, "silicon_chunk": 1, "quartz_piece": 2}[item_def.code])
        if icon is None:
            pbid = getattr(item_def, "places_block_id", None)
            if pbid is not None and blocks is not None and pbid in blocks:
                bdef = blocks[pbid]
                top_img = self.block_top_image(pbid)
                side_img = self.block_side_image(pbid)
                icon = _render_iso_block_icon(top_img, side_img, shape=getattr(bdef, "shape", "full"))
            elif item_def.code == "pickaxe":
                icon = _render_pickaxe_icon(item_def.color)
            elif item_def.code == "bucket":
                icon = _render_bucket_icon((175, 185, 198), None)
            elif item_def.code == "water_bucket":
                icon = _render_bucket_icon((175, 185, 198), (52, 130, 215))
            elif item_def.code == "lava_bucket":
                icon = _render_bucket_icon((175, 185, 198), (240, 110, 28))
            elif item_def.code == "pickaxe":
                icon = _render_pickaxe_icon(item_def.color)
            elif item_def.code == "bucket":
                icon = _render_bucket_icon((175, 185, 198), None)
            elif item_def.code == "water_bucket":
                icon = _render_bucket_icon((175, 185, 198), (36, 118, 210))
            elif item_def.code == "lava_bucket":
                icon = _render_bucket_icon((175, 185, 198), (240, 110, 28))
            elif getattr(item_def, "kind", "") == "tool" or "tool" in item_def.code or "wrench" in item_def.code:
                icon = _render_wrench_icon(item_def.color)
            elif "shard" in item_def.code or item_def.id == 101:
                icon = _render_shard_icon(item_def.color)
            else:
                icon = _render_generic_item_icon(item_def.color)

        self._icon_cache[cache_key] = icon
        return icon