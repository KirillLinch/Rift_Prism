import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def write_if_changed(path, content):
    old = None
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            old = f.read()
    if old == content:
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    print(f"[OK] {os.path.relpath(path, ROOT)}")
    return True


def replace_once(text, old, new, label):
    if new in text:
        return text
    if old not in text:
        print(f"  [WARN] не найден фрагмент: {label}")
        return text
    return text.replace(old, new, 1)


def patch_registry(d):
    p = os.path.join(d, "registry.py")
    if not os.path.isfile(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    if '"pine_log"' in txt:
        return
    block = (
        '\n# Сосновый лес: сужающийся ствол (trunk), хвоя, саженец, низкий кустик\n'
        'register_block(12, "pine_log", "Сосновый ствол", (112, 78, 48), (78, 50, 32), hp=2.0, solid=True, shape="trunk", max_states=6)\n'
        'register_block(13, "pine_leaves", "Хвоя сосны", (46, 82, 48), (36, 68, 40), hp=0.45, solid=True, shape="full")\n'
        'register_block(14, "pine_sapling", "Саженец сосны", (62, 108, 54), (48, 86, 44), hp=0.3, solid=False, shape="sapling")\n'
        'register_block(15, "pine_bush", "Лесной кустик", (54, 92, 50), (42, 76, 40), hp=0.35, solid=False, shape="bush")\n'
    )
    marker = "from fluids import register_builtin_fluids"
    txt = txt.replace(marker, block + "\n" + marker, 1) if marker in txt else txt + block
    write_if_changed(p, txt)


def patch_textures(d):
    p = os.path.join(d, "textures.py")
    if not os.path.isfile(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    if "_render_sapling_icon" in txt:
        return
    icons = (
        '\ndef _render_sapling_icon(color):\n'
        '    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)\n'
        '    bark = np.array([92, 60, 36], dtype=np.uint8)\n'
        '    base = np.clip(np.array(color, dtype=np.float32), 0, 255)\n'
        '    g_d = np.clip(base * 0.72, 0, 255).astype(np.uint8)\n'
        '    g_m = np.clip(base, 0, 255).astype(np.uint8)\n'
        '    g_h = np.clip(base * 1.25 + 16, 0, 255).astype(np.uint8)\n'
        '    for py in range(20, 29):\n'
        '        for px in range(14, 18):\n'
        '            out[py, px, :3] = bark\n'
        '            out[py, px, 3] = 255\n'
        '    for y0, y1, hw_top, hw_bot in ((5, 13, 1, 6), (11, 20, 2, 9), (17, 24, 3, 10)):\n'
        '        for py in range(y0, y1):\n'
        '            t = (py - y0) / max(1, y1 - y0 - 1)\n'
        '            hw = hw_top + (hw_bot - hw_top) * t\n'
        '            for px in range(TILE):\n'
        '                dx = px - 15.5\n'
        '                if abs(dx) <= hw:\n'
        '                    out[py, px, :3] = g_h if dx < -hw * 0.3 else (g_d if (dx > hw * 0.45 or py == y1 - 1) else g_m)\n'
        '                    out[py, px, 3] = 255\n'
        '    return out\n\n'
        '\ndef _render_bush_icon(color):\n'
        '    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)\n'
        '    base = np.clip(np.array(color, dtype=np.float32), 0, 255)\n'
        '    g_d = np.clip(base * 0.68, 0, 255).astype(np.uint8)\n'
        '    g_m = np.clip(base, 0, 255).astype(np.uint8)\n'
        '    g_h = np.clip(base * 1.24 + 14, 0, 255).astype(np.uint8)\n'
        '    for py in range(13, 28):\n'
        '        for px in range(4, 28):\n'
        '            dx = (px - 15.5) / 11.0\n'
        '            dy = (py - 22.5) / 8.5\n'
        '            r = dx * dx + dy * dy\n'
        '            if r <= 1.0 and py >= 14:\n'
        '                if py <= 16 and abs(px - 15.5) > 6:\n'
        '                    continue\n'
        '                out[py, px, :3] = g_d if (r > 0.72 or py >= 26) else (g_h if (py < 18 and px < 17) else g_m)\n'
        '                out[py, px, 3] = 255\n'
        '    return out\n\n'
    )
    txt = txt.replace("def _render_generic_item_icon(color):", icons + "\ndef _render_generic_item_icon(color):", 1)
    txt = replace_once(
        txt,
        '        if icon is None:\n            pbid = getattr(item_def, "places_block_id", None)',
        '        if icon is None:\n'
        '            if item_def.code == "pine_sapling":\n'
        '                icon = _render_sapling_icon(item_def.color)\n'
        '            elif item_def.code == "pine_bush":\n'
        '                icon = _render_bush_icon(item_def.color)\n'
        '        if icon is None:\n            pbid = getattr(item_def, "places_block_id", None)',
        "sapling & bush icons",
    )
    write_if_changed(p, txt)


def patch_world(d):
    p = os.path.join(d, "world.py")
    if not os.path.isfile(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    txt = replace_once(
        txt,
        '    if shape == "stairs":\n        return _STAIR_BOXES[state % 8]\n    return _FULL_BOX',
        '    if shape == "stairs":\n'
        '        return _STAIR_BOXES[state % 8]\n'
        '    if shape == "trunk":\n'
        '        hw = min(0.50, max(0.18, 0.18 + (state % 6) * 0.06))\n'
        '        return ((0.5 - hw, 0.5 - hw, 0.0, 0.5 + hw, 0.5 + hw, 1.0),)\n'
        '    if shape == "sapling":\n'
        '        return ((0.42, 0.42, 0.0, 0.58, 0.58, 0.36), (0.26, 0.26, 0.32, 0.74, 0.74, 0.66), (0.36, 0.36, 0.64, 0.64, 0.64, 0.88))\n'
        '    if shape == "bush":\n'
        '        return ((0.10, 0.10, 0.0, 0.90, 0.90, 0.38), (0.20, 0.20, 0.34, 0.80, 0.80, 0.58))\n'
        '    return _FULL_BOX',
        "voxel_boxes trunk/sapling/bush",
    )
    txt = txt.replace(
        'if bdef is None or (not bdef.solid and not getattr(bdef, "is_fluid", False)):',
        'if bdef is None or (not bdef.solid and not getattr(bdef, "is_fluid", False) and bdef.shape not in ("sapling", "bush")):',
    )
    if "def _place_pine_tree_3d(" not in txt:
        tree_fn = (
            'def _place_pine_tree_3d(block_ids, block_states, max_hp, lx, ly, base_z, height):\n'
            '    if 12 not in BLOCKS or 13 not in BLOCKS:\n'
            '        return False\n'
            '    mz, h, w = block_ids.shape\n'
            '    if lx < 2 or lx >= w - 2 or ly < 2 or ly >= h - 2 or base_z < 1 or base_z + height + 1 >= mz:\n'
            '        return False\n'
            '    log_hp, leaf_hp = BLOCKS[12].hp, BLOCKS[13].hp\n'
            '    for dz in range(height):\n'
            '        gz = base_z + dz\n'
            '        t = dz / max(1, height - 1)\n'
            '        block_ids[gz, ly, lx] = 12\n'
            '        block_states[gz, ly, lx] = 2 if t < 0.35 else (1 if t < 0.72 else 0)\n'
            '        max_hp[gz, ly, lx] = log_hp\n'
            '    crown_start = max(2, int(height * 0.42))\n'
            '    for dz in range(crown_start, height + 2):\n'
            '        gz = base_z + dz\n'
            '        if gz >= mz:\n'
            '            break\n'
            '        rel, top_dist = dz - crown_start, (height + 1) - dz\n'
            '        rad = 0 if top_dist <= 0 else ((1 if rel % 2 == 0 else 0) if top_dist <= 2 else (2 if rel % 2 == 0 else 1))\n'
            '        for dy in range(-rad, rad + 1):\n'
            '            for dx in range(-rad, rad + 1):\n'
            '                if rad == 2 and abs(dx) == 2 and abs(dy) == 2:\n'
            '                    continue\n'
            '                nx, ny = lx + dx, ly + dy\n'
            '                if 0 <= nx < w and 0 <= ny < h and block_ids[gz, ny, nx] == 0:\n'
            '                    block_ids[gz, ny, nx] = 13\n'
            '                    block_states[gz, ny, nx] = 0\n'
            '                    max_hp[gz, ny, nx] = leaf_hp\n'
            '    return True\n\n\n'
            'def _populate_pine_forest(block_ids, block_states, max_hp, layers, seed, cx=0, cy=0):\n'
            '    if 12 not in BLOCKS or 13 not in BLOCKS:\n'
            '        return\n'
            '    h, w = layers.shape\n'
            '    xs = np.arange(cx * w, (cx + 1) * w, dtype=np.float32)[None, :]\n'
            '    ys = np.arange(cy * h, (cy + 1) * h, dtype=np.float32)[:, None]\n'
            '    forest = _value_noise_chunk(xs, ys, seed + 211, 56.0)\n'
            '    rng = np.random.default_rng((int(seed) ^ (cx * 73856093) ^ (cy * 19349663)) & 0x7FFFFFFF)\n'
            '    has_sap, has_bush = 14 in BLOCKS, 15 in BLOCKS\n'
            '    sap_hp = BLOCKS[14].hp if has_sap else 0.3\n'
            '    bush_hp = BLOCKS[15].hp if has_bush else 0.35\n'
            '    placed = []\n'
            '    for _ in range(max(12, (w * h) // 180)):\n'
            '        lx, ly = int(rng.integers(3, w - 3)), int(rng.integers(3, h - 3))\n'
            '        lz = int(layers[ly, lx])\n'
            '        if lz not in (4, 5, 6) or (float(forest[ly, lx]) < 0.44 and float(rng.random()) > 0.14):\n'
            '            continue\n'
            '        if any((lx - px) ** 2 + (ly - py) ** 2 < 10 for px, py in placed) or block_ids[lz, ly, lx] != 0:\n'
            '            continue\n'
            '        if _place_pine_tree_3d(block_ids, block_states, max_hp, lx, ly, lz, int(rng.integers(7, 13))):\n'
            '            placed.append((lx, ly))\n'
            '    for _ in range(max(16, (w * h) // 120)):\n'
            '        lx, ly = int(rng.integers(1, w - 1)), int(rng.integers(1, h - 1))\n'
            '        lz = int(layers[ly, lx])\n'
            '        if lz not in (4, 5, 6) or block_ids[lz, ly, lx] != 0:\n'
            '            continue\n'
            '        if float(forest[ly, lx]) < 0.38 and float(rng.random()) > 0.20:\n'
            '            continue\n'
            '        if has_bush and float(rng.random()) < 0.78:\n'
            '            block_ids[lz, ly, lx], block_states[lz, ly, lx], max_hp[lz, ly, lx] = 15, 0, bush_hp\n'
            '        elif has_sap:\n'
            '            block_ids[lz, ly, lx], block_states[lz, ly, lx], max_hp[lz, ly, lx] = 14, 0, sap_hp\n\n\n'
            'def grow_pine_tree_world(world, wx, wy, base_z, height=9):\n'
            '    if not world.in_bounds(wx, wy) or base_z < 1 or base_z + height + 1 >= world.MAX_Z:\n'
            '        return False\n'
            '    world.set_block(wx, wy, 0, wz=base_z, state=0)\n'
            '    for dz in range(height):\n'
            '        t = dz / max(1, height - 1)\n'
            '        world.set_block(wx, wy, 12, wz=base_z + dz, state=(2 if t < 0.35 else (1 if t < 0.72 else 0)))\n'
            '    crown_start = max(2, int(height * 0.42))\n'
            '    for dz in range(crown_start, height + 2):\n'
            '        gz = base_z + dz\n'
            '        if gz >= world.MAX_Z:\n'
            '            break\n'
            '        rel, top_dist = dz - crown_start, (height + 1) - dz\n'
            '        rad = 0 if top_dist <= 0 else ((1 if rel % 2 == 0 else 0) if top_dist <= 2 else (2 if rel % 2 == 0 else 1))\n'
            '        for dy in range(-rad, rad + 1):\n'
            '            for dx in range(-rad, rad + 1):\n'
            '                if rad == 2 and abs(dx) == 2 and abs(dy) == 2:\n'
            '                    continue\n'
            '                tx, ty = wx + dx, wy + dy\n'
            '                if world.in_bounds(tx, ty) and int(world.get_block_id(tx, ty, wz=gz)) == 0:\n'
            '                    world.set_block(tx, ty, 13, wz=gz, state=0)\n'
            '    return True\n\n\n'
        )
        txt = txt.replace("def generate_chunk(seed, cx, cy, size=64):", tree_fn + "def generate_chunk(seed, cx, cy, size=64):", 1)
    txt = replace_once(
        txt,
        "    _fill_basins_3d(block_ids, max_hp, layers, water_level=4, lava_max_area=20)\n    return block_ids, block_states, max_hp",
        "    _fill_basins_3d(block_ids, max_hp, layers, water_level=4, lava_max_area=20)\n"
        "    _populate_pine_forest(block_ids, block_states, max_hp, layers, seed, cx, cy)\n"
        "    return block_ids, block_states, max_hp",
        "generate_chunk forest",
    )
    txt = replace_once(
        txt,
        "        _fill_basins_3d(self.block_ids, self.max_hp, layers, water_level=4, lava_max_area=20)\n        self.hp = self.max_hp.copy()",
        "        _fill_basins_3d(self.block_ids, self.max_hp, layers, water_level=4, lava_max_area=20)\n"
        "        _populate_pine_forest(self.block_ids, self.block_states, self.max_hp, layers, seed, 0, 0)\n"
        "        self.hp = self.max_hp.copy()",
        "ManualWorld forest",
    )
    write_if_changed(p, txt)


def patch_gpu(d):
    p = os.path.join(d, "renderer_gpu.py")
    if not os.path.isfile(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    txt = replace_once(
        txt,
        '_SHAPE_CODE = {"full": 0, "slab": 1, "stairs": 2}',
        '_SHAPE_CODE = {"full": 0, "slab": 1, "stairs": 2, "trunk": 3, "sapling": 4, "bush": 5}',
        "_SHAPE_CODE",
    )
    txt = replace_once(
        txt,
        '                    } else {\n                        int d = st % 4;',
        '                    } else if (shape == 3) {\n'
        '                        float hw = clamp(0.18 + float(st % 6) * 0.06, 0.18, 0.50);\n'
        '                        vec4 res = intersect_box(ro, rd, vec3(0.5 - hw, 0.5 - hw, 0.0), vec3(0.5 + hw, 0.5 + hw, 1.0), t_exit + 1e-4);\n'
        '                        if (res.x >= 0.0) { hit = true; t_hit = res.x; hit_n = res.yzw; }\n'
        '                    } else if (shape == 4) {\n'
        '                        float best_lt = t_exit + 1e-4;\n'
        '                        vec4 r0 = intersect_box(ro, rd, vec3(0.42, 0.42, 0.0), vec3(0.58, 0.58, 0.36), best_lt);\n'
        '                        if (r0.x >= 0.0 && r0.x < best_lt) { hit = true; best_lt = r0.x; t_hit = r0.x; hit_n = r0.yzw; }\n'
        '                        vec4 r1 = intersect_box(ro, rd, vec3(0.26, 0.26, 0.32), vec3(0.74, 0.74, 0.66), best_lt);\n'
        '                        if (r1.x >= 0.0 && r1.x < best_lt) { hit = true; best_lt = r1.x; t_hit = r1.x; hit_n = r1.yzw; }\n'
        '                        vec4 r2 = intersect_box(ro, rd, vec3(0.36, 0.36, 0.64), vec3(0.64, 0.64, 0.88), best_lt);\n'
        '                        if (r2.x >= 0.0 && r2.x < best_lt) { hit = true; best_lt = r2.x; t_hit = r2.x; hit_n = r2.yzw; }\n'
        '                    } else if (shape == 5) {\n'
        '                        float best_lt = t_exit + 1e-4;\n'
        '                        vec4 r0 = intersect_box(ro, rd, vec3(0.10, 0.10, 0.0), vec3(0.90, 0.90, 0.38), best_lt);\n'
        '                        if (r0.x >= 0.0 && r0.x < best_lt) { hit = true; best_lt = r0.x; t_hit = r0.x; hit_n = r0.yzw; }\n'
        '                        vec4 r1 = intersect_box(ro, rd, vec3(0.20, 0.20, 0.34), vec3(0.80, 0.80, 0.58), best_lt);\n'
        '                        if (r1.x >= 0.0 && r1.x < best_lt) { hit = true; best_lt = r1.x; t_hit = r1.x; hit_n = r1.yzw; }\n'
        '                    } else {\n                        int d = st % 4;',
        "GLSL shapes 3/4/5",
    )
    txt = txt.replace(
        "bool on_edge = (v_f < 0.028 || v_f > 0.972 || (shape != 0 && (u_f < 0.028 || u_f > 0.972)));",
        "bool on_edge = (shape < 3) && (v_f < 0.028 || v_f > 0.972 || (shape != 0 && (u_f < 0.028 || u_f > 0.972)));",
    )
    write_if_changed(p, txt)


def patch_engine(d):
    p = os.path.join(d, "engine.py")
    if not os.path.isfile(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    txt = txt.replace("fall_speed > 3.65:", "fall_speed > 5.48:")
    txt = txt.replace("steps = int((fall_speed - 3.65) / 0.85)", "steps = int((fall_speed - 5.48) / 0.85)")
    txt = replace_once(
        txt,
        '        if p_x0 <= tx <= p_x1 and p_y0 <= ty <= p_y1:\n'
        '            vox_bottom = tz * lt\n'
        '            vox_top = (tz + 1) * lt\n'
        '            body_bottom = feet_z + 0.05\n'
        '            body_top = feet_z + 1.75 * lt\n'
        '            if vox_bottom < body_top and vox_top > body_bottom:\n'
        '                return False',
        '        if bdef.solid and p_x0 <= tx <= p_x1 and p_y0 <= ty <= p_y1:\n'
        '            vox_bottom = tz * lt\n'
        '            vox_top = (tz + 1) * lt\n'
        '            body_bottom = feet_z + 0.05\n'
        '            body_top = feet_z + 1.75 * lt\n'
        '            if vox_bottom < body_top and vox_top > body_bottom:\n'
        '                return False',
        "plant sapling/bush at feet",
    )
    txt = replace_once(
        txt,
        '            if bid == 3 and above_def is not None and above_def.solid:\n'
        '                w.set_block(wx, wy, 2, wz=gz, state=st)\n'
        '                continue',
        '            if bid == 14:\n'
        '                under_b = w.get_block_id(wx, wy, wz=gz - 1) if gz > 0 else 0\n'
        '                if under_b in (2, 3, 10) and float(rng.random()) < 0.16:\n'
        '                    from world import grow_pine_tree_world\n'
        '                    grow_pine_tree_world(w, wx, wy, gz, height=int(rng.integers(7, 13)))\n'
        '                continue\n'
        '            if bid == 3 and above_def is not None and above_def.solid:\n'
        '                w.set_block(wx, wy, 2, wz=gz, state=st)\n'
        '                continue',
        "sapling growth",
    )
    txt = replace_once(
        txt,
        '        drop_id = self.world.damage(gx, gy, gz, amount)\n'
        '        if drop_id is not None:\n'
        '            self._lights_dirty = True\n'
        '            self.wake_fluids_around(gx, gy, gz, radius=1)',
        '        drop_id = self.world.damage(gx, gy, gz, amount)\n'
        '        if drop_id is not None:\n'
        '            self._lights_dirty = True\n'
        '            self.wake_fluids_around(gx, gy, gz, radius=1)\n'
        '            if old_bid == 13 and float(self._rng.random()) < 0.28:\n'
        '                drop_id = 14\n'
        '            elif old_bid == 12:\n'
        '                for _uz in range(gz + 1, min(self.world.MAX_Z, gz + 15)):\n'
        '                    if int(self.world.get_block_id(gx, gy, wz=_uz)) != 12:\n'
        '                        break\n'
        '                    self.world.set_block(gx, gy, 0, wz=_uz, state=0)\n'
        '                    self.spawn_entity("dropped_item", gx + 0.5, gy + 0.5, (_uz + 0.5) * self.world.layer_thickness, item_id=12, count=1, rng=self._rng)',
        "leaf drop + trunk felling",
    )
    if "def pick_block(" not in txt:
        pb_fn = (
            '    def pick_block(self):\n'
            '        if self.map_open or self.chat.is_open:\n'
            '            return False\n'
            '        eye_x, eye_y, eye_z = self.get_camera()\n'
            '        (dx, dy, dz), _, _ = self.get_basis()\n'
            '        hit = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=10.0, include_fluids=False)\n'
            '        if hit is None:\n'
            '            return False\n'
            '        bid, _ = self.world.get_voxel(hit[0], hit[1], hit[2])\n'
            '        if bid <= 0:\n'
            '            return False\n'
            '        bdef = BLOCKS.get(bid)\n'
            '        iid = int(bid if bid in ITEMS else (bdef.drop_item_id if bdef and bdef.drop_item_id in ITEMS else 0))\n'
            '        if iid <= 0:\n'
            '            return False\n'
            '        for i in range(6):\n'
            '            sl = self.hotbar[i]\n'
            '            if sl is not None and int(sl["item_id"]) == iid and sl["count"] > 0:\n'
            '                self.active_slot = i\n'
            '                self.play_sound("ui_click", volume=0.45)\n'
            '                self.hud_dirty = True\n'
            '                return True\n'
            '        for inv_i in range(len(self.inventory)):\n'
            '            sl = self.inventory[inv_i]\n'
            '            if sl is not None and int(sl["item_id"]) == iid and sl["count"] > 0:\n'
            '                for h_i in range(6):\n'
            '                    if self.hotbar[h_i] is None:\n'
            '                        self.hotbar[h_i], self.inventory[inv_i] = sl, None\n'
            '                        self.active_slot = h_i\n'
            '                        self.play_sound("ui_click", volume=0.45)\n'
            '                        self.hud_dirty = True\n'
            '                        return True\n'
            '                self.hotbar[self.active_slot], self.inventory[inv_i] = sl, self.hotbar[self.active_slot]\n'
            '                self.play_sound("ui_click", volume=0.45)\n'
            '                self.hud_dirty = True\n'
            '                return True\n'
            '        if self.game_mode == "creative":\n'
            '            it = ITEMS.get(iid)\n'
            '            target = next((h_i for h_i in range(6) if self.hotbar[h_i] is None), self.active_slot)\n'
            '            self.hotbar[target] = {"item_id": iid, "count": it.max_stack if it else 64}\n'
            '            self.active_slot = target\n'
            '            self.play_sound("ui_click", volume=0.45)\n'
            '            self.hud_dirty = True\n'
            '            return True\n'
            '        return False\n\n'
        )
        txt = txt.replace("    def damage_block(", pb_fn + "    def damage_block(", 1)
    write_if_changed(p, txt)


def patch_ui(d):
    ogl_p = os.path.join(d, "ui_opengl.py")
    if os.path.isfile(ogl_p):
        with open(ogl_p, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = replace_once(
            txt,
            '                elif inv_ctrl.is_open and engine.game_mode == "creative":\n'
            '                    inv_ctrl.creative_page = max(0, inv_ctrl.creative_page - (1 if ev.y > 0 else -1))\n'
            '                    engine.hud_dirty = True',
            '                elif inv_ctrl.is_open and engine.game_mode == "creative":\n'
            '                    inv_ctrl.creative_page = max(0, inv_ctrl.creative_page - (1 if ev.y > 0 else -1))\n'
            '                    engine.hud_dirty = True\n'
            '                elif not paused and not inv_ctrl.is_open and not engine.chat.is_open and ev.y != 0:\n'
            '                    engine.active_slot = (engine.active_slot - int(ev.y)) % 6\n'
            '                    engine.hud_dirty = True',
            "opengl wheel hotbar",
        )
        txt = replace_once(
            txt,
            '                    elif ev.button == 3 and mouse_locked:\n'
            '                        engine.use_active_slot(ctrl=bool(pygame.key.get_mods() & pygame.KMOD_CTRL))',
            '                    elif ev.button == 2:\n'
            '                        engine.pick_block()\n'
            '                    elif ev.button == 3 and mouse_locked:\n'
            '                        engine.use_active_slot(ctrl=bool(pygame.key.get_mods() & pygame.KMOD_CTRL))',
            "opengl middle-click",
        )
        write_if_changed(ogl_p, txt)

    tk_p = os.path.join(d, "ui_tk.py")
    if os.path.isfile(tk_p):
        with open(tk_p, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = replace_once(
            txt,
            '    def on_wheel(e):\n'
            '        if engine.map_open and not pause_menu.is_open:\n'
            '            engine.zoom_map(1.20 if e.delta > 0 else (1.0 / 1.20))',
            '    def on_wheel(e):\n'
            '        if engine.map_open and not pause_menu.is_open:\n'
            '            engine.zoom_map(1.20 if e.delta > 0 else (1.0 / 1.20))\n'
            '        elif not pause_menu.is_open and not inv_ui.is_open and not engine.chat.is_open and e.delta != 0:\n'
            '            engine.active_slot = (engine.active_slot - (1 if e.delta > 0 else -1)) % 6\n'
            '            engine.hud_dirty = True',
            "tk wheel hotbar",
        )
        txt = replace_once(
            txt,
            '    canvas.bind("<MouseWheel>", on_wheel)',
            '    canvas.bind("<MouseWheel>", on_wheel)\n    canvas.bind("<ButtonPress-2>", lambda e: engine.pick_block())',
            "tk middle-click",
        )
        write_if_changed(tk_p, txt)


def main():
    targets = [ROOT]
    sub = os.path.join(ROOT, "Rift_Prism")
    if os.path.isdir(sub):
        targets.append(sub)
    for d in targets:
        if not os.path.isfile(os.path.join(d, "registry.py")):
            continue
        print(f"\n=== {d} ===")
        for fn in (patch_registry, patch_textures, patch_world, patch_gpu, patch_engine, patch_ui):
            fn(d)
    print("\nГотово!")


if __name__ == "__main__":
    main()
# === Rift Prism survival update: falling foliage, geology, tools, compact crafting ===

def patch_survival_update(d):
    # Register new materials and blocks without overwriting existing definitions.
    p = os.path.join(d, "registry.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        if '"silicon_chunk"' not in txt:
            block = '''\n# Материалы и блоки обновления выживания\nregister_item(107, "stone_chip", "Каменный осколок", (142, 145, 148), kind="item")\nregister_item(108, "silicon_chunk", "Кусочек кремния", (184, 190, 198), kind="item")\nregister_item(109, "quartz_piece", "Кусочек кварца", (235, 226, 245), kind="item")\nregister_item(110, "stick", "Палочка", (130, 91, 53), kind="item")\nregister_item(111, "silicon_knife", "Кремниевый нож", (172, 184, 196), max_stack=1, kind="tool")\nregister_item(112, "silicon_hatchet", "Кремниевый топорик", (155, 169, 183), max_stack=1, kind="tool")\nregister_block(16, "sand", "Песок", (218, 198, 142), (190, 170, 118), hp=1.0, shape="full")\nregister_block(17, "gravel", "Гравий", (132, 128, 122), (110, 106, 100), hp=1.2, shape="full")\n'''
            txt += block
            write_if_changed(p, txt)

    # Four-slot inventory crafting grid; recipes continue to match against canonical 3x3.
    p = os.path.join(d, "engine.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        txt = txt.replace("    CRAFT_N = 9", "    CRAFT_N = 4")
        write_if_changed(p, txt)

    p = os.path.join(d, "crafting.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        if "_rift_expand_2x2" not in txt:
            helper = '''\n# Совместимость 2x2 инвентарного крафта с внутренним форматом рецептов 3x3\ndef _rift_expand_2x2(grid):\n    if len(grid) == 9: return grid\n    if len(grid) != 4: return grid\n    out = [None] * 9\n    out[0], out[1], out[3], out[4] = grid[0], grid[1], grid[2], grid[3]\n    return out\n\n_original_match_recipe = match_recipe\ndef match_recipe(grid_3x3):\n    return _original_match_recipe(_rift_expand_2x2(grid_3x3))\n'''
            # insert after existing match_recipe function (before consume_grid)
            marker = "def consume_grid(grid_3x3, count=1):"
            txt = txt.replace(marker, helper + "\n" + marker, 1)
        if '"rift_silicon_knife"' not in txt:
            txt += '''\n# Рецепты инструментов из кремния и палочек\ntry:\n    register_shaped_recipe(("S", "T"), {"S": "silicon_chunk", "T": "stick"}, "silicon_knife", recipe_id="rift_silicon_knife")\n    register_shaped_recipe(("SS", "T "), {"S": "silicon_chunk", "T": "stick"}, "silicon_hatchet", recipe_id="rift_silicon_hatchet")\nexcept (ValueError, KeyError):\n    pass\n'''
        write_if_changed(p, txt)

    # Inventory crafting UI becomes 2x2, with result below the crafting grid.
    p = os.path.join(d, "ui_tk.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        txt = txt.replace('title = "Крафт 3×3"', 'title = "Крафт 2×2"')
        txt = txt.replace('        for r in range(3):\n            for c in range(3):\n                idx = r * 3 + c', '        for r in range(2):\n            for c in range(2):\n                idx = r * 2 + c', 1)
        write_if_changed(p, txt)

    p = os.path.join(d, "ui_opengl.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        txt = txt.replace('craft_grid_w = 3 * cs + 2 * cg', 'craft_grid_w = 2 * cs + cg')
        txt = txt.replace('craft_area_w = craft_grid_w + arrow_w + res_w', 'craft_area_w = craft_grid_w + res_w + 12')
        txt = txt.replace('hud_surf.blit(f_sm.render("Крафт 3×3", True, (144, 205, 244)), (cx0, inv_top_y))', 'hud_surf.blit(f_sm.render("Крафт 2×2", True, (144, 205, 244)), (cx0, inv_top_y))')
        txt = txt.replace('                for r in range(3):\n                    for c in range(3):\n                        cidx = r * 3 + c', '                for r in range(2):\n                    for c in range(2):\n                        cidx = r * 2 + c', 1)
        # Result moves below the 2x2 grid, centered under it.
        txt = txt.replace('                ax = cx0 + craft_grid_w + 6\n                ay = cy0 + cs + cg + cs // 2', '                ax = cx0 + cs // 2 - 8\n                ay = cy0 + 2 * cs + 2 * cg + 8')
        txt = txt.replace('                rx_res = cx0 + craft_grid_w + arrow_w\n                ry_res = cy0 + cs + cg - 3', '                rx_res = cx0 + (craft_grid_w - res_w) // 2\n                ry_res = cy0 + 2 * cs + 2 * cg + 18')
        write_if_changed(p, txt)

    # Texture icon overrides for geology and hand tools.
    p = os.path.join(d, "textures.py")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f: txt = f.read()
        if "_rift_render_geology_icon" not in txt:
            code = '''\ndef _rift_render_geology_icon(color, kind):\n    out = np.zeros((TILE, TILE, 4), dtype=np.uint8)\n    rng = np.random.default_rng(712 + kind)\n    base = np.array(color, dtype=np.float32)\n    # irregular angular fragments, pixel-art style\n    for _ in range(5 if kind == 0 else 3):\n        cx, cy = int(rng.integers(8, 24)), int(rng.integers(8, 24))\n        rx, ry = int(rng.integers(3, 8)), int(rng.integers(3, 7))\n        shade = np.clip(base * float(rng.uniform(.72, 1.22)), 0, 255).astype(np.uint8)\n        for y in range(max(0, cy-ry), min(TILE, cy+ry+1)):\n            for x in range(max(0, cx-rx), min(TILE, cx+rx+1)):\n                if abs(x-cx)/max(1,rx) + abs(y-cy)/max(1,ry) <= 1.15 and rng.random() > .12:\n                    out[y,x,:3] = shade; out[y,x,3] = 255\n    return out\n\n'''
            txt = txt.replace("def _render_generic_item_icon(color):", code + "def _render_generic_item_icon(color):", 1)
            # Keep procedural icons matched by item code where icon is not explicitly assigned.
            txt = txt.replace('        if icon is None:\n            pbid = getattr(item_def, "places_block_id", None)', '        if icon is None and item_def.code in ("stone_chip", "silicon_chunk", "quartz_piece"):\n            icon = _rift_render_geology_icon(item_def.color, {"stone_chip": 0, "silicon_chunk": 1, "quartz_piece": 2}[item_def.code])\n        if icon is None:\n            pbid = getattr(item_def, "places_block_id", None)', 1)
            write_if_changed(p, txt)


def main():
    targets = [ROOT]
    sub = os.path.join(ROOT, "Rift_Prism")
    if os.path.isdir(sub): targets.append(sub)
    for d in targets:
        if not os.path.isfile(os.path.join(d, "registry.py")): continue
        print(f"\\n=== {d} ===")
        for fn in (patch_registry, patch_textures, patch_world, patch_gpu, patch_engine, patch_ui, patch_survival_update):
            fn(d)
    print("\\nГотово!")

if __name__ == "__main__":
    main()
