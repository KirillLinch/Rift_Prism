# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import os
import sys
import time
import numpy as np

from config import GRAPHICS_SETTINGS, RUNTIME_STATE, atomic_write_json
from registry import (
    BLOCKS, BLOCKS_BY_CODE,
    ITEMS, ITEMS_BY_CODE,
    ENTITY_TYPES, ENTITY_TYPES_BY_CODE,
    SHAPE_GROUPS, BLOCK_BASE_MAP,
    register_block, register_block_variants, get_next_shape_block,
    register_item, register_entity,
)
from world import BaseWorld, ManualWorld, ChunkWorld, MAX_Z, voxel_boxes, _ray_aabb
from entities import (
    Entity, DroppedItemEntity, ProjectileEntity,
    MobEntity, PrismWispMob, StoneGolemMob, VoidStalkerMob,
)
from ai import AIModule, PeacefulAI, NeutralAI, AggressiveAI, create_ai
from renderer_gpu import GPURenderer, moderngl
from lua_scripting import LuaManager, get_lua_manager
from textures import TextureLib
from audio import AudioManager, get_audio_manager
from lighting import compute_sky_and_light, scan_light_sources, format_time
from chat import ChatManager
from crafting import (
    RECIPES, CraftingRecipe,
    register_recipe, register_shaped_recipe, register_shapeless_recipe,
    unregister_recipe, clear_recipes, get_recipes, match_recipe, consume_grid,
)

__all__ = [
    "Engine", "InventoryController", "ChatManager", "LuaManager", "get_lua_manager",
    "AudioManager", "get_audio_manager",
    "compute_sky_and_light", "scan_light_sources", "format_time",
    "GRAPHICS_SETTINGS", "RUNTIME_STATE",
    "BLOCKS", "BLOCKS_BY_CODE", "ITEMS", "ITEMS_BY_CODE",
    "ENTITY_TYPES", "ENTITY_TYPES_BY_CODE",
    "SHAPE_GROUPS", "BLOCK_BASE_MAP",
    "register_block", "register_block_variants", "get_next_shape_block",
    "register_item", "register_entity",
    "BaseWorld", "ManualWorld", "ChunkWorld", "MAX_Z",
    "Entity", "DroppedItemEntity", "ProjectileEntity",
    "MobEntity", "PrismWispMob", "StoneGolemMob", "VoidStalkerMob",
    "AIModule", "PeacefulAI", "NeutralAI", "AggressiveAI", "create_ai",
    "RECIPES", "CraftingRecipe", "register_recipe", "register_shaped_recipe",
    "register_shapeless_recipe", "unregister_recipe", "clear_recipes", "get_recipes",
]

_SLAB_NAMES = ("Низ (0.5)", "Верх (0.5)", "Торец -X", "Торец +X", "Торец -Y", "Торец +Y")
_STAIR_DIRS = ("+X", "-X", "+Y", "-Y")


class Engine:
    def __init__(self, world, gl_ctx=None, init_gpu=True, save_data=None):
        self.world = world
        self.x, self.y = world.default_spawn()
        self.eye_height = 1.6
        self.z = world.height(self.x, self.y) + self.eye_height
        self.vx, self.vy = 0.0, 0.0
        self.vz, self.on_ground = 0.0, True
        self._bhop_window = 0.0
        self._step_timer = 0.0
        self.move_speed = 0.0
        self.yaw, self.pitch = 0.0, 0.0
        self.camera_mode, self.fly = 0, False

        self.game_mode = "survival"
        self.max_hp = 20.0
        self.hp = 20.0
        self.regen_delay = 5.0
        self.regen_rate = 0.5
        self._regen_timer = 0.0

        self.map_open = False
        self.map_cx, self.map_cy = self.x, self.y
        self.map_zoom = 3.0
        self.minimap_enabled = False

        self.time_of_day = 8.5
        self.day_speed = 0.02
        self._sky_state = compute_sky_and_light(self.time_of_day)
        self._cached_lights = ([], [])
        self._lights_dirty = True

        self.shooting_enabled = True
        self.hotbar = [None] * 6
        self.inventory = [None] * 18
        self.hotbar[0] = {"item_id": 103, "count": 1}
        self.hotbar[1] = {"item_id": 104, "count": 1}
        self.hotbar[2] = {"item_id": 105, "count": 1}
        self.hotbar[3] = {"item_id": 106, "count": 1}
        self.hotbar[5] = {"item_id": 102, "count": 1}
        self.starter_wrench_given = True
        self._active_fluids = set()
        self._fluid_timers = {}
        self._fluid_dmg_timer = 0.0
        self._fluid_hiss_timer = 0.0
        self._spread_timer = 0.25
        self._in_fluid = None
        self._submerged_fluid = None
        self.active_slot = 0
        self.hud_dirty = True

        self.entities = []
        self._next_uid = 1
        self._mob_spawn_timer = 5.0
        self.fire_cooldown, self.hit_cell, self.hit_timer = 0.0, None, 0.0
        self.status_banner, self.status_banner_timer = "", 0.0
        self._rng = np.random.default_rng(world.seed + 99)
        self._ray_cache = {}
        self.light = np.array(self._sky_state["light_dir"], dtype=np.float32)

        self.chat = ChatManager(self)
        self.audio = get_audio_manager()
        self.tex_lib = TextureLib()
        self.refresh_textures()

        self.lua = get_lua_manager()
        self.lua.attach_engine(self)
        self.refresh_textures()

        if save_data:
            self.apply_save_data(save_data)
        else:
            meta_mode = (self.world.save_meta or {}).get("game_mode")
            if meta_mode in ("survival", "creative"):
                self.set_game_mode(meta_mode)
            if self.world.save_dir:
                self.save_game(notify=False)

        self.gpu = None
        self.backend_label = "CPU (NumPy)"
        if init_gpu and GRAPHICS_SETTINGS["use_gpu"]:
            if moderngl is None:
                RUNTIME_STATE["last_gpu_error"] = f"moderngl не найден в {sys.executable}"
                print("[GPU]", RUNTIME_STATE["last_gpu_error"])
            else:
                try:
                    self.gpu = GPURenderer(world, ctx=gl_ctx)
                    self.backend_label = f"GPU ({self.gpu.renderer_name[:22]})"
                    RUNTIME_STATE["last_gpu_error"] = ""
                    print("[GPU] Активен:", self.gpu.renderer_name)
                except Exception as exc:
                    RUNTIME_STATE["last_gpu_error"] = f"{type(exc).__name__}: {exc}"
                    print("[GPU ERROR]", RUNTIME_STATE["last_gpu_error"])
                    self.gpu = None

    def _update_mob_spawner(self, dt):
        self._mob_spawn_timer -= dt
        if self._mob_spawn_timer > 0.0:
            return
        self._mob_spawn_timer = 16.0
        mobs = [e for e in self.entities if isinstance(e, MobEntity) and e.alive]
        if len(mobs) >= 6:
            return
        ang = float(self._rng.uniform(0.0, math.tau))
        dist = float(self._rng.uniform(14.0, 26.0))
        sx = self.x + math.cos(ang) * dist
        sy = self.y + math.sin(ang) * dist
        if not self.world.in_bounds(int(sx), int(sy)):
            return
        sz = self.world.height(sx, sy)
        if sz <= 0.0 or self.world.column_overlaps(sx, sy, sz + 0.1, sz + 1.5):
            return
        is_night = self._sky_state["day_factor"] < 0.4
        if is_night:
            kind = "void_stalker" if float(self._rng.random()) < 0.65 else "stone_golem"
        else:
            kind = "prism_wisp" if float(self._rng.random()) < 0.70 else "stone_golem"
        self.spawn_entity(kind, sx, sy, sz)

    def set_game_mode(self, mode):
        mode = "creative" if str(mode) in ("creative", "1", "c") else "survival"
        self.game_mode = mode
        if mode == "creative":
            self.hp = self.max_hp
            self.fly = True
        else:
            self.fly = False
        self.hud_dirty = True

    def damage_player(self, amount, reason=""):
        if self.game_mode == "creative" or amount <= 0.0:
            return False
        self.hp = max(0.0, self.hp - float(amount))
        self._regen_timer = self.regen_delay
        self.play_sound("hurt", volume=0.85)
        self.hud_dirty = True
        if reason:
            self.chat.add_message(f"Урон ({reason}): -{amount:.1f} HP -> {self.hp:.1f}/{self.max_hp:.0f}", (254, 178, 178))
        if self.hp <= 0.0:
            self.respawn(reason)
        return True

    def respawn(self, reason=""):
        sx, sy = self.world.default_spawn()
        self.x, self.y = sx, sy
        self.world.update(self.x, self.y)
        self.z = self.world.height(self.x, self.y) + self.eye_height
        self.vx = self.vy = self.vz = 0.0
        self.on_ground = True
        self.hp = self.max_hp
        self._lights_dirty = True
        self.hud_dirty = True
        msg = f"Игрок погиб ({reason}) и возродился" if reason else "Игрок возродился"
        self.chat.add_message(msg, (246, 173, 85))

    def get_sky_state(self):
        return self._sky_state

    def get_point_lights(self):
        return self._cached_lights

    def set_time(self, hours):
        self.time_of_day = float(hours) % 24.0
        self._sky_state = compute_sky_and_light(self.time_of_day)
        self.light = np.array(self._sky_state["light_dir"], dtype=np.float32)
        self.hud_dirty = True

    def play_sound(self, name, pos=None, volume=1.0):
        if self.audio is None:
            return False
        return self.audio.play(
            name,
            pos=pos,
            listener_pos=(self.x, self.y, self.z),
            listener_yaw=self.yaw,
            volume=volume,
        )

    def toggle_camera_mode(self):
        self.camera_mode = 1 - (self.camera_mode % 2)
        self.hud_dirty = True

    def toggle_map(self):
        self.map_open = not self.map_open
        if self.map_open:
            self.map_cx, self.map_cy = self.x, self.y
        self.play_sound("ui_click", volume=0.7)
        self.hud_dirty = True

    def toggle_minimap(self):
        self.minimap_enabled = not self.minimap_enabled
        self.play_sound("ui_click", volume=0.7)
        self.hud_dirty = True

    def zoom_map(self, factor):
        self.map_zoom = max(0.35, min(12.0, self.map_zoom * float(factor)))
        self.hud_dirty = True

    def pan_map(self, dx_px, dy_px):
        self.map_cx -= dx_px / max(0.1, self.map_zoom)
        self.map_cy -= dy_px / max(0.1, self.map_zoom)
        self.hud_dirty = True

    def center_map(self):
        self.map_cx, self.map_cy = self.x, self.y
        self.hud_dirty = True

    def reload_lua(self):
        ok = self.lua.reload()
        self._lights_dirty = True
        self.status_banner = RUNTIME_STATE["lua_status"] if ok else "Lua: pip install lupa"
        self.status_banner_timer = 2.2
        self.hud_dirty = True

    def refresh_textures(self):
        if not hasattr(self, "tex_lib") or self.tex_lib is None:
            return
        self.tex_lib.refresh_blocks(BLOCKS)
        if self.world is not None:
            self.world.tex_lib = self.tex_lib
        self.hud_dirty = True

    def apply_save_data(self, save_data):
        if "time_of_day" in save_data:
            self.set_time(float(save_data["time_of_day"]))

        player = save_data.get("player", {})
        if player:
            self.x = float(player.get("x", self.x))
            self.y = float(player.get("y", self.y))
            self.world.update(self.x, self.y)
            self.z = float(player.get("z", self.world.height(self.x, self.y) + self.eye_height))
            self.vx, self.vy = 0.0, 0.0
            self.vz = float(player.get("vz", 0.0))
            self.on_ground = bool(player.get("on_ground", True))
            self._bhop_window = 0.0
            self.yaw = float(player.get("yaw", 0.0))
            self.pitch = float(player.get("pitch", 0.0))
            self.camera_mode = int(player.get("camera_mode", 0)) % 2
            self.fly = bool(player.get("fly", False))
            self.game_mode = "creative" if player.get("game_mode") == "creative" else "survival"
            self.max_hp = float(player.get("max_hp", 20.0))
            self.hp = max(0.0, min(self.max_hp, float(player.get("hp", self.max_hp))))
            self.shooting_enabled = bool(player.get("shooting_enabled", True))
            self.minimap_enabled = bool(player.get("minimap_enabled", False))
            self.active_slot = max(0, min(5, int(player.get("active_slot", 0))))
            self.starter_wrench_given = bool(player.get("starter_wrench_given", False))

            hot_src = player.get("hotbar")
            inv_src = player.get("inventory")
            if hot_src is None and inv_src is not None:
                hot_src, inv_src = inv_src, None

            self.hotbar = [None] * 6
            for i in range(min(6, len(hot_src or []))):
                sl = hot_src[i]
                if isinstance(sl, dict) and "item_id" in sl and "count" in sl and int(sl["count"]) > 0:
                    self.hotbar[i] = {"item_id": int(sl["item_id"]), "count": int(sl["count"])}

            self.inventory = [None] * 18
            for i in range(min(18, len(inv_src or []))):
                sl = inv_src[i]
                if isinstance(sl, dict) and "item_id" in sl and "count" in sl and int(sl["count"]) > 0:
                    self.inventory[i] = {"item_id": int(sl["item_id"]), "count": int(sl["count"])}

            all_slots = list(self.hotbar) + list(self.inventory)
            has_tool = any(s is not None and s["item_id"] == 102 for s in all_slots)
            if not has_tool and not self.starter_wrench_given:
                if self.hotbar[5] is None:
                    self.hotbar[5] = {"item_id": 102, "count": 1}
                else:
                    for store in (self.hotbar, self.inventory):
                        placed = False
                        for i in range(len(store)):
                            if store[i] is None:
                                store[i] = {"item_id": 102, "count": 1}
                                placed = True
                                break
                        if placed:
                            break
            self.starter_wrench_given = True

        self.entities = []
        for edata in save_data.get("entities", []):
            edef = ENTITY_TYPES_BY_CODE.get(edata.get("type"))
            if edef is None:
                continue
            ent = edef.cls.from_save_dict(edata, rng=self._rng)
            if ent is not None:
                ent.uid = self._next_uid
                self._next_uid += 1
                self.entities.append(ent)
        self._lights_dirty = True
        self.hud_dirty = True

    def export_save_data(self):
        meta = dict(getattr(self.world, "save_meta", {}) or {})
        wmeta = self.world.export_meta()
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")

        entities_out = []
        for ent in self.entities:
            if not ent.alive:
                continue
            sdict = ent.to_save_dict()
            if sdict is not None:
                entities_out.append(sdict)

        return {
            "version": 6,
            "save_id": meta.get("save_id") or os.path.basename(self.world.save_dir or "world"),
            "name": meta.get("name") or f"Мир {self.world.seed}",
            "mode": wmeta["mode"],
            "seed": int(self.world.seed),
            "layer_thickness": float(self.world.layer_thickness),
            "world_limit": int(wmeta["world_limit"]),
            "disk_cache": bool(wmeta["disk_cache"]),
            "w": int(wmeta["w"]),
            "h": int(wmeta["h"]),
            "time_of_day": float(self.time_of_day),
            "created_at": meta.get("created_at") or now_str,
            "updated_at": now_str,
            "player": {
                "x": float(self.x),
                "y": float(self.y),
                "z": float(self.z),
                "vz": float(self.vz),
                "on_ground": bool(self.on_ground),
                "yaw": float(self.yaw),
                "pitch": float(self.pitch),
                "camera_mode": int(self.camera_mode),
                "fly": bool(self.fly),
                "game_mode": self.game_mode,
                "hp": float(self.hp),
                "max_hp": float(self.max_hp),
                "shooting_enabled": bool(self.shooting_enabled),
                "minimap_enabled": bool(self.minimap_enabled),
                "active_slot": int(self.active_slot),
                "starter_wrench_given": bool(self.starter_wrench_given),
                "hotbar": [
                    {"item_id": int(s["item_id"]), "count": int(s["count"])} if s is not None else None
                    for s in self.hotbar
                ],
                "inventory": [
                    {"item_id": int(s["item_id"]), "count": int(s["count"])} if s is not None else None
                    for s in self.inventory
                ],
            },
            "entities": entities_out,
        }

    def save_game(self, notify=True):
        if not self.world.save_dir:
            return False
        try:
            self.world.save_world_data()
            data = self.export_save_data()
            self.world.save_meta = data
            atomic_write_json(os.path.join(self.world.save_dir, "world.json"), data)
            if notify:
                self.status_banner = "Мир сохранён!"
                self.status_banner_timer = 2.0
                self.hud_dirty = True
            return True
        except Exception as exc:
            if notify:
                self.status_banner = f"Ошибка сохранения: {exc}"
                self.status_banner_timer = 3.0
                self.hud_dirty = True
            return False

    def close(self):
        self.save_game(notify=False)
        self.lua.detach_engine()
        if self.gpu is not None:
            self.gpu.release()
            self.gpu = None
        self.world.close()

    def get_screen_tint(self):
        sf = self._submerged_fluid
        if sf is None:
            return (0.0, 0.0, 0.0, 0.0)
        if sf.code == "lava":
            return (0.88, 0.28, 0.05, 0.58)
        if sf.code == "water":
            return (0.10, 0.30, 0.65, 0.52)
        r, g, b = sf.top_color
        return (r / 255.0, g / 255.0, b / 255.0, 0.35)

    def wake_fluids_around(self, gx, gy, gz, radius=1):
        from fluids import FLUIDS
        w = self.world
        for dz in range(-radius, radius + 1):
            nz = int(gz) + dz
            if nz < 0 or nz >= w.MAX_Z:
                continue
            for dy in range(-radius, radius + 1):
                ny = int(gy) + dy
                for dx in range(-radius, radius + 1):
                    nx = int(gx) + dx
                    if w.in_bounds(nx, ny) and int(w.get_block_id(nx, ny, wz=nz)) in FLUIDS:
                        self._active_fluids.add((nx, ny, nz))

    def _update_fluids(self, dt):
        if self._fluid_hiss_timer > 0.0:
            self._fluid_hiss_timer = max(0.0, self._fluid_hiss_timer - dt)
        if self._active_fluids:
            from fluids import step_fluids
            self._active_fluids, reactions = step_fluids(
                self.world, self._active_fluids, dt, self._fluid_timers, max_cells_per_tick=128
            )
            if reactions:
                self._lights_dirty = True
                if self._fluid_hiss_timer <= 0.0:
                    rx, ry, rz = reactions[0]
                    self.play_sound("hit", (rx + 0.5, ry + 0.5, (rz + 0.5) * self.world.layer_thickness), volume=0.5)
                    self._fluid_hiss_timer = 0.25

        # Урон игроку при нахождении в лаве и подобных жидкостях
        if self._fluid_dmg_timer > 0.0:
            self._fluid_dmg_timer = max(0.0, self._fluid_dmg_timer - dt)
        elif self.game_mode == "survival" and self._in_fluid is not None:
            from fluids import get_fluid
            fdef_in = get_fluid(self._in_fluid.id)
            if fdef_in is not None and fdef_in.damage_per_sec > 0.0:
                self._fluid_dmg_timer = 0.5
                self.damage_player(fdef_in.damage_per_sec * 0.5, reason=fdef_in.name)

    def _update_grass_and_moss(self, dt):
        self._spread_timer -= dt
        if self._spread_timer > 0.0:
            return
        self._spread_timer = 0.25
        from registry import BLOCK_MUTATION_RULES
        w = self.world
        cx, cy = int(math.floor(self.x)), int(math.floor(self.y))
        rng = self._rng
        for _ in range(36):
            wx = cx + int(rng.integers(-36, 37))
            wy = cy + int(rng.integers(-36, 37))
            if not w.in_bounds(wx, wy):
                continue
            gz = w.top_voxel_z(wx, wy)
            if gz < 0 or gz >= w.MAX_Z:
                continue
            bid, st = w.get_voxel(wx, wy, gz)
            if bid <= 0:
                continue
            above_bid = w.get_block_id(wx, wy, wz=gz + 1) if gz + 1 < w.MAX_Z else 0
            above_def = BLOCKS.get(above_bid)
            if bid == 14:
                under_b = w.get_block_id(wx, wy, wz=gz - 1) if gz > 0 else 0
                if under_b in (2, 3, 10) and float(rng.random()) < 0.16:
                    from world import grow_pine_tree_world
                    grow_pine_tree_world(w, wx, wy, gz, height=int(rng.integers(7, 13)))
                continue
            if bid == 3 and above_def is not None and above_def.solid:
                w.set_block(wx, wy, 2, wz=gz, state=st)
                continue
            if bid in (3, 10, 11):
                dx = int(rng.integers(-1, 2))
                dy = int(rng.integers(-1, 2))
                dz = int(rng.integers(-1, 2))
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                tx, ty, tz = wx + dx, wy + dy, gz + dz
                if not w.in_bounds(tx, ty) or tz < 0 or tz >= w.MAX_Z:
                    continue
                tbid, tst = w.get_voxel(tx, ty, tz)
                new_bid = BLOCK_MUTATION_RULES.get(tbid)
                if new_bid is None:
                    continue
                if tbid == 2 and bid != 3:
                    continue
                tabove = w.get_block_id(tx, ty, wz=tz + 1) if tz + 1 < w.MAX_Z else 0
                tabove_def = BLOCKS.get(tabove)
                if tabove_def is not None and tabove_def.solid:
                    continue
                if tbid == 2 and tabove != 0:
                    continue
                if tbid in (1, 4) and float(rng.random()) > 0.30:
                    continue
                w.set_block(tx, ty, new_bid, wz=tz, state=tst)

    def primary_action(self):
        if self.map_open or self.chat.is_open:
            return
        slot = self.hotbar[self.active_slot]
        if slot is not None and slot["count"] > 0 and int(slot["item_id"]) == 103:
            # Кирка: прямое добывание блока перед игроком
            self.fire_cooldown = 0.28
            eye_x, eye_y, eye_z = self.get_camera()
            (dx, dy, dz), _, _ = self.get_basis()
            hit = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=7.0, include_fluids=False)
            if hit is not None:
                gx, gy, gz, _, hx, hy, hz, *_ = hit
                drop_id = self.damage_block(gx, gy, gz, 0.9)
                self.hit_cell, self.hit_timer = (gx, gy, gz), 1.0
                if drop_id is None:
                    self.play_sound("hit", (hx, hy, hz), volume=0.7)
                elif drop_id > 0:
                    self.spawn_entity("dropped_item", gx + 0.5, gy + 0.5, hz + 0.2, item_id=drop_id, count=1, rng=self._rng)
            return
        if self.shooting_enabled:
            self.shoot()
            self.fire_cooldown = 0.12

    def pick_block(self):
        if self.map_open or self.chat.is_open:
            return False
        eye_x, eye_y, eye_z = self.get_camera()
        (dx, dy, dz), _, _ = self.get_basis()
        hit = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=10.0, include_fluids=False)
        if hit is None:
            return False
        bid, _ = self.world.get_voxel(hit[0], hit[1], hit[2])
        if bid <= 0:
            return False
        bdef = BLOCKS.get(bid)
        iid = int(bid if bid in ITEMS else (bdef.drop_item_id if bdef and bdef.drop_item_id in ITEMS else 0))
        if iid <= 0:
            return False
        for i in range(6):
            sl = self.hotbar[i]
            if sl is not None and int(sl["item_id"]) == iid and sl["count"] > 0:
                self.active_slot = i
                self.play_sound("ui_click", volume=0.45)
                self.hud_dirty = True
                return True
        for inv_i in range(len(self.inventory)):
            sl = self.inventory[inv_i]
            if sl is not None and int(sl["item_id"]) == iid and sl["count"] > 0:
                for h_i in range(6):
                    if self.hotbar[h_i] is None:
                        self.hotbar[h_i], self.inventory[inv_i] = sl, None
                        self.active_slot = h_i
                        self.play_sound("ui_click", volume=0.45)
                        self.hud_dirty = True
                        return True
                self.hotbar[self.active_slot], self.inventory[inv_i] = sl, self.hotbar[self.active_slot]
                self.play_sound("ui_click", volume=0.45)
                self.hud_dirty = True
                return True
        if self.game_mode == "creative":
            it = ITEMS.get(iid)
            target = next((h_i for h_i in range(6) if self.hotbar[h_i] is None), self.active_slot)
            self.hotbar[target] = {"item_id": iid, "count": it.max_stack if it else 64}
            self.active_slot = target
            self.play_sound("ui_click", volume=0.45)
            self.hud_dirty = True
            return True
        return False

    def damage_block(self, gx, gy, gz, amount):
        old_bid, old_st = self.world.get_voxel(gx, gy, gz)
        if self.game_mode == "creative":
            amount = 999.0
        drop_id = self.world.damage(gx, gy, gz, amount)
        if drop_id is not None:
            self._lights_dirty = True
            self.wake_fluids_around(gx, gy, gz, radius=1)
            if old_bid == 13 and float(self._rng.random()) < 0.28:
                drop_id = 14
            elif old_bid == 12:
                for _uz in range(gz + 1, min(self.world.MAX_Z, gz + 15)):
                    if int(self.world.get_block_id(gx, gy, wz=_uz)) != 12:
                        break
                    self.world.set_block(gx, gy, 0, wz=_uz, state=0)
                    self.spawn_entity("dropped_item", gx + 0.5, gy + 0.5, (_uz + 0.5) * self.world.layer_thickness, item_id=12, count=1, rng=self._rng)
            self.play_sound("break", (gx + 0.5, gy + 0.5, (gz + 0.5) * self.world.layer_thickness), volume=0.85)
            self.lua.emit("on_block_break", {
                "x": int(gx),
                "y": int(gy),
                "z": int(gz),
                "block_id": int(old_bid),
                "state": int(old_st),
                "drop_item_id": int(drop_id),
            })
        return drop_id

    def get_gpu_render_data(self):
        ox, oy = self.world.origin_x, self.world.origin_y
        cubes, projs = [], []
        if self.camera_mode == 0:
            cubes.append((
                (self.x - ox, self.y - oy, (self.z - self.eye_height) + 0.36, self.yaw),
                (0.32, 0.36, 1.0, -1.0),
                (75 / 255.0, 175 / 255.0, 245 / 255.0, 1.0),
            ))
        for ent in self.entities:
            if not ent.alive:
                continue
            prim = ent.to_gpu_primitive(ox, oy)
            if prim is None:
                continue
            if prim[0] == "cube":
                pos, meta, colr = prim[1], prim[2], prim[3]
                tile = ent.gpu_tile(self) if hasattr(ent, "gpu_tile") else -1
                cubes.append((pos, (meta[0], meta[1], meta[2], float(tile)), colr))
            elif prim[0] == "proj":
                projs.append(prim[1])
        return cubes, projs

    def spawn_entity(self, entity_ref, x, y, z, **kwargs):
        if isinstance(entity_ref, int):
            ent = ENTITY_TYPES[entity_ref].cls(x, y, z, **kwargs)
        elif isinstance(entity_ref, str):
            ent = ENTITY_TYPES_BY_CODE[entity_ref].cls(x, y, z, **kwargs)
        else:
            ent = entity_ref(x, y, z, **kwargs)
        ent.uid = self._next_uid
        self._next_uid += 1
        self.entities.append(ent)
        return ent

    def get_entities(self, entity_type_id=None):
        return self.entities if entity_type_id is None else [e for e in self.entities if e.entity_type_id == entity_type_id]

    def get_basis(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        return (cy * cp, sy * cp, sp), (-sy, cy, 0.0), (-cy * sp, -sy * sp, cp)

    def add_to_inventory(self, item_id, count=1):
        it = ITEMS.get(item_id)
        max_st = it.max_stack if it is not None else 64
        stores = (self.hotbar, self.inventory)
        for store in stores:
            for slot in store:
                if slot is not None and slot["item_id"] == item_id and slot["count"] < max_st:
                    add = min(count, max_st - slot["count"])
                    slot["count"] += add
                    count -= add
                    self.hud_dirty = True
                    if count <= 0:
                        return 0
        for store in stores:
            for i in range(len(store)):
                if store[i] is None:
                    add = min(count, max_st)
                    store[i] = {"item_id": item_id, "count": add}
                    count -= add
                    self.hud_dirty = True
                    if count <= 0:
                        return 0
        return count

    def drop_active_slot(self, count=1):
        if self.map_open or self.chat.is_open:
            return False
        slot = self.hotbar[self.active_slot]
        if slot is None or slot["count"] <= 0:
            return False
        drop_n = min(int(count), slot["count"])
        item_id = int(slot["item_id"])
        if self.game_mode != "creative":
            slot["count"] -= drop_n
            if slot["count"] <= 0:
                self.hotbar[self.active_slot] = None

        fwd, _, _ = self.get_basis()
        sx = self.x + fwd[0] * 1.15
        sy = self.y + fwd[1] * 1.15
        sz = max((self.z - self.eye_height) + 0.5, self.z - 0.35)
        ent = self.spawn_entity("dropped_item", sx, sy, sz, item_id=item_id, count=drop_n, rng=self._rng)
        ent.vx = fwd[0] * 6.8
        ent.vy = fwd[1] * 6.8
        ent.vz = max(2.2, fwd[2] * 4.8 + 2.5)
        ent.age = 0.0
        if hasattr(ent, "pickup_cooldown"):
            ent.pickup_cooldown = 1.1
        self.play_sound("ui_click", (sx, sy, sz), volume=0.55)
        self.hud_dirty = True
        return True

    def _compute_place_state(self, bdef, gx, gy, gz, hx, hy, hz, nx, ny, nz):
        lt = self.world.layer_thickness
        fz = (hz / lt) - gz
        if bdef.shape == "slab":
            if nz > 0:
                return 0
            if nz < 0:
                return 1
            if fz > 0.65:
                return 1
            if fz < 0.35:
                return 0
            if nx > 0:
                return 2
            if nx < 0:
                return 3
            if ny > 0:
                return 4
            if ny < 0:
                return 5
            return 0
        if bdef.shape == "stairs":
            fx_dir, fy_dir = math.cos(self.yaw), math.sin(self.yaw)
            if abs(fx_dir) >= abs(fy_dir):
                d = 0 if fx_dir >= 0 else 1
            else:
                d = 2 if fy_dir >= 0 else 3
            upside_down = (nz < 0) or (nz == 0 and fz > 0.5)
            return d + (4 if upside_down else 0)
        return bdef.default_state

    def _format_state_label(self, bdef, st):
        if bdef is None:
            return f"Сост. {st}"
        if bdef.shape == "slab":
            return _SLAB_NAMES[st % 6]
        if bdef.shape == "stairs":
            ud = "Перевёрн. " if (st % 8) >= 4 else ""
            return f"{ud}Подъём {_STAIR_DIRS[st % 4]}"
        return f"Сост. {st}"

    def use_active_slot(self, ctrl=False):
        if self.map_open or self.chat.is_open:
            return False
        slot = self.hotbar[self.active_slot]
        if slot is None or slot["count"] <= 0:
            return False
        it = ITEMS.get(slot["item_id"])
        if it is None:
            return False

        eye_x, eye_y, eye_z = self.get_camera()
        (dx, dy, dz), _, _ = self.get_basis()
        if it.id == 104:
            hit_f = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=8.0, include_fluids=True)
            if hit_f is None:
                return False
            fgx, fgy, fgz, _, _, _, fhz, *_ = hit_f
            fbid, fst = self.world.get_voxel(fgx, fgy, fgz)
            if fbid in (8, 9):
                filled_id = 105 if fbid == 8 else 106
                self.world.set_block(fgx, fgy, 0, wz=fgz, state=0)
                self.wake_fluids_around(fgx, fgy, fgz, radius=1)
                self._lights_dirty = True
                if self.game_mode != "creative":
                    if slot["count"] == 1:
                        slot["item_id"] = filled_id
                    else:
                        slot["count"] -= 1
                        self.add_to_inventory(filled_id, 1)
                self.play_sound("pickup", (fgx + 0.5, fgy + 0.5, fhz), volume=0.75)
                self.hud_dirty = True
                return True
            return False
        if it.id in (105, 106):
            hit_b = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=8.0, include_fluids=False)
            if hit_b is None:
                return False
            _, _, _, _, _, _, _, _, _, _, btx, bty, btz = hit_b
            fluid_bid = 8 if it.id == 105 else 9
            if self.world.place_block(btx, bty, btz, fluid_bid, state=0):
                self.wake_fluids_around(btx, bty, btz, radius=1)
                self._lights_dirty = True
                if self.game_mode != "creative":
                    slot["item_id"] = 104
                self.play_sound("place", (btx + 0.5, bty + 0.5, (btz + 0.5) * self.world.layer_thickness), volume=0.75)
                self.hud_dirty = True
                return True
            return False
        hit = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=12.0, include_fluids=False)
        if hit is None:
            return False

        gx, gy, gz, _, hx, hy, hz, nx, ny, nz, tx, ty, tz = hit

        if it.kind == "tool":
            bid, st = self.world.get_voxel(gx, gy, gz)
            if bid <= 0:
                return False
            bdef = BLOCKS.get(bid)
            if ctrl:
                next_bid = get_next_shape_block(bid)
                if next_bid is not None and next_bid != bid:
                    nb = BLOCKS.get(next_bid)
                    new_st = (st % nb.max_states) if nb else 0
                    if self.world.set_block(gx, gy, next_bid, wz=gz, state=new_st):
                        self._lights_dirty = True
                        self.play_sound("wrench", (gx + 0.5, gy + 0.5, hz), volume=0.75)
                        self.status_banner = f"Форма: {nb.name if nb else next_bid}"
                        self.status_banner_timer = 1.6
                        self.hud_dirty = True
                        return True
                return False

            handled = self.lua.emit("on_wrench", {
                "x": int(gx),
                "y": int(gy),
                "z": int(gz),
                "hit_z": float(hz),
                "block_id": int(bid),
                "state": int(st),
                "item_id": int(it.id),
                "ctrl": bool(ctrl),
            })
            if handled:
                self._lights_dirty = True
                self.play_sound("wrench", (gx + 0.5, gy + 0.5, hz), volume=0.75)
                return True

            max_st = bdef.max_states if bdef else 1
            if max_st <= 1:
                self.status_banner = f"{bdef.name if bdef else 'Блок'} (Ctrl+ПКМ — сменить форму)"
                self.status_banner_timer = 1.6
                self.hud_dirty = True
                return False
            new_st = (st + 1) % max_st
            if self.world.set_block_state(gx, gy, new_st, wz=gz):
                self.play_sound("wrench", (gx + 0.5, gy + 0.5, hz), volume=0.75)
                st_lbl = self._format_state_label(bdef, new_st)
                self.status_banner = f"{bdef.name if bdef else 'Блок'}: {st_lbl}"
                self.status_banner_timer = 1.6
                self.hud_dirty = True
                return True
            return False

        if it.places_block_id is None:
            return False

        bdef = BLOCKS.get(it.places_block_id)
        if bdef is None:
            return False

        feet_z = self.z - self.eye_height
        lt = self.world.layer_thickness
        p_x0, p_x1 = int(math.floor(self.x - 0.22)), int(math.floor(self.x + 0.22))
        p_y0, p_y1 = int(math.floor(self.y - 0.22)), int(math.floor(self.y + 0.22))
        if bdef.solid and p_x0 <= tx <= p_x1 and p_y0 <= ty <= p_y1:
            vox_bottom = tz * lt
            vox_top = (tz + 1) * lt
            body_bottom = feet_z + 0.05
            body_top = feet_z + 1.75 * lt
            if vox_bottom < body_top and vox_top > body_bottom:
                return False

        place_state = self._compute_place_state(bdef, gx, gy, gz, hx, hy, hz, nx, ny, nz)
        if self.world.place_block(tx, ty, tz, it.places_block_id, state=place_state):
            if self.game_mode != "creative":
                slot["count"] -= 1
                if slot["count"] <= 0:
                    self.hotbar[self.active_slot] = None
            self.wake_fluids_around(tx, ty, tz, radius=1)
            self._lights_dirty = True
            self.play_sound("place", (tx + 0.5, ty + 0.5, (tz + 0.5) * lt), volume=0.75)
            self.hud_dirty = True
            self.lua.emit("on_block_place", {
                "x": int(tx),
                "y": int(ty),
                "z": int(tz),
                "block_id": int(it.places_block_id),
                "state": int(place_state),
            })
            return True
        return False

    place_from_slot = use_active_slot

    def get_camera(self):
        if self.camera_mode == 0:
            fwd, _, up = self.get_basis()
            ax, ay, az = self.x, self.y, (self.z - self.eye_height) + 0.72
            back = 4.6
            for d in np.linspace(0.5, 4.6, 16):
                cx, cy, cz = ax - fwd[0] * d + up[0] * (0.12 * d), ay - fwd[1] * d + up[1] * (0.12 * d), az - fwd[2] * d + up[2] * (0.12 * d)
                if self.world.is_point_solid(cx, cy, cz - 0.12):
                    back = max(0.8, d - 0.45)
                    break
            return ax - fwd[0] * back + up[0] * (0.12 * back), ay - fwd[1] * back + up[1] * (0.12 * back), az - fwd[2] * back + up[2] * (0.12 * back)
        return self.x, self.y, self.z

    def _can_stand_at(self, nx, ny, feet_z):
        if not (self.world.min_x < nx < self.world.max_x and self.world.min_y < ny < self.world.max_y):
            return False
        if self.fly:
            return True
        step_h = 0.55 * self.world.layer_thickness
        head_h = 1.75 * self.world.layer_thickness
        r = 0.24
        d = r * 0.7071
        offsets = (
            (0.0, 0.0),
            (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r),
            (d, d), (-d, d), (d, -d), (-d, -d),
        )
        return not any(
            self.world.column_overlaps(nx + ox, ny + oy, feet_z + step_h, feet_z + head_h)
            for ox, oy in offsets
        )

    def _ground_under(self, x, y, feet_z):
        step_h = 0.55 * self.world.layer_thickness
        return max(
            self.world.ground_below(x + ox, y + oy, feet_z + step_h)
            for ox, oy in ((0, 0), (0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))
        )

    def move(self, dt, keys):
        start_x, start_y = self.x, self.y

        if "Left" in keys:  self.yaw -= 2.4 * dt
        if "Right" in keys: self.yaw += 2.4 * dt

        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        rx, ry = -fy, fx
        mx = (fx if "w" in keys else 0.0) - (fx if "s" in keys else 0.0) + (rx if "d" in keys else 0.0) - (rx if "a" in keys else 0.0)
        my = (fy if "w" in keys else 0.0) - (fy if "s" in keys else 0.0) + (ry if "d" in keys else 0.0) - (ry if "a" in keys else 0.0)

        sprinting = "Shift" in keys
        feet_z = self.z - self.eye_height
        mag = math.hypot(mx, my)

        if "Up" in keys:   self.pitch = min(89.0, self.pitch + 95.0 * dt)
        if "Down" in keys: self.pitch = max(-89.0, self.pitch - 95.0 * dt)

        if self.fly:
            v_speed = 18.0 if sprinting else 10.0
            if "space" in keys: self.z += v_speed * dt
            if "Ctrl" in keys:  self.z -= v_speed * dt
            self.z = max(1.0, min(48.0, self.z))
            self.vz, self.on_ground = 0.0, False
            f_speed = 22.0 if sprinting else 12.0
            self.vx = (mx / mag) * f_speed if mag > 0 else 0.0
            self.vy = (my / mag) * f_speed if mag > 0 else 0.0
            if mag > 0:
                nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
                if self._can_stand_at(nx, self.y, feet_z): self.x = nx
                if self._can_stand_at(self.x, ny, feet_z): self.y = ny
            self._in_fluid = None
            fh = self.world.get_fluid_at(self.x, self.y, self.z - 0.05) if hasattr(self.world, "get_fluid_at") else None
            self._submerged_fluid = fh[1] if fh is not None else None
        else:
            f_feet = self.world.get_fluid_at(self.x, self.y, feet_z + 0.18) if hasattr(self.world, "get_fluid_at") else None
            f_mid = self.world.get_fluid_at(self.x, self.y, feet_z + 0.85) if hasattr(self.world, "get_fluid_at") else None
            f_head = self.world.get_fluid_at(self.x, self.y, self.z - 0.05) if hasattr(self.world, "get_fluid_at") else None
            in_fl = f_feet or f_mid
            self._in_fluid = in_fl[1] if in_fl is not None else None
            self._submerged_fluid = f_head[1] if f_head is not None else None
            if in_fl is not None:
                fdef = in_fl[1]
                is_lava = (fdef.code == "lava")
                base_speed = (2.6 if sprinting else 1.8) if is_lava else (5.0 if sprinting else 3.3)
                if mag > 0:
                    wish_vx, wish_vy = (mx / mag) * base_speed, (my / mag) * base_speed
                    blend = min(1.0, 6.5 * dt)
                    self.vx += (wish_vx - self.vx) * blend
                    self.vy += (wish_vy - self.vy) * blend
                else:
                    damp = 0.84 ** (dt * 60.0)
                    self.vx *= damp
                    self.vy *= damp
                if "space" in keys:
                    target_vz = 4.6 if f_mid is not None else 6.6
                    self.vz += (target_vz - self.vz) * min(1.0, 9.0 * dt)
                elif "Ctrl" in keys:
                    self.vz += (-4.2 - self.vz) * min(1.0, 8.0 * dt)
                else:
                    sink_g = 4.2 if is_lava else 5.5
                    self.vz = max(-2.4, self.vz - sink_g * dt)
                    self.vz *= (0.92 ** (dt * 60.0))
                nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
                if self._can_stand_at(nx, self.y, feet_z): self.x = nx
                else: self.vx = 0.0
                if self._can_stand_at(self.x, ny, feet_z): self.y = ny
                else: self.vy = 0.0
                new_feet_z = feet_z + self.vz * dt
                if self.vz > 0.0:
                    head_h = 1.75 * self.world.layer_thickness
                    cvals = [c for c in (self.world.ceiling_above(self.x + ox, self.y + oy, feet_z + 0.5 * self.world.layer_thickness, new_feet_z + head_h) for ox, oy in ((0, 0), (0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))) if c is not None]
                    if cvals and new_feet_z + head_h > min(cvals):
                        new_feet_z = max(feet_z, min(cvals) - head_h)
                        self.vz = 0.0
                ground_z = self._ground_under(self.x, self.y, max(feet_z, new_feet_z))
                if self.vz <= 0.0 and new_feet_z <= ground_z + 0.02 and (ground_z - feet_z) <= 0.55 * self.world.layer_thickness:
                    feet_z, self.vz, self.on_ground = ground_z, 0.0, True
                else:
                    feet_z = max(0.0, new_feet_z)
                    self.on_ground = False
                self.z = feet_z + self.eye_height
                if dt > 1e-6:
                    self.move_speed = self.move_speed * 0.75 + (math.hypot(self.x - start_x, self.y - start_y) / dt) * 0.25
                return
            was_on_ground = self.on_ground
            if self.on_ground:
                self._bhop_window = min(0.14, self._bhop_window + dt)
            else:
                self._bhop_window = max(0.0, self._bhop_window - dt)

            base_speed = 11.2 if sprinting else 4.8
            if mag > 0:
                wish_vx, wish_vy = (mx / mag) * base_speed, (my / mag) * base_speed
                accel = 18.0 if self.on_ground else 4.5
                blend = min(1.0, accel * dt)
                self.vx += (wish_vx - self.vx) * blend
                self.vy += (wish_vy - self.vy) * blend
            else:
                fric = 0.82 if self.on_ground else 0.985
                damp = fric ** (dt * 60.0)
                self.vx *= damp
                self.vy *= damp

            h_jump = 1.15 * self.world.layer_thickness
            g_jump = 30.0
            if "space" in keys and self.on_ground:
                boost = 1.18 if (self._bhop_window > 0.0 and mag > 0) else 1.0
                cur_spd = math.hypot(self.vx, self.vy)
                if boost > 1.0 and cur_spd > 0.1:
                    capped = min(base_speed * 1.65, cur_spd * boost)
                    self.vx = (self.vx / cur_spd) * capped
                    self.vy = (self.vy / cur_spd) * capped
                self.vz = math.sqrt(2.0 * g_jump * h_jump)
                self.on_ground = False
                self._bhop_window = 0.0
                self.play_sound("jump", (self.x, self.y, feet_z), volume=0.5)

            nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
            if self._can_stand_at(nx, self.y, feet_z):
                self.x = nx
            else:
                self.vx *= -0.15
            if self._can_stand_at(self.x, ny, feet_z):
                self.y = ny
            else:
                self.vy *= -0.15

            ground_z = self._ground_under(self.x, self.y, feet_z)
            if feet_z < ground_z - 0.02 and self.vz <= 0.0:
                feet_z, self.vz = ground_z, 0.0

            fall_mult = 1.35 if self.vz < 0.0 else 1.0
            self.vz -= g_jump * fall_mult * dt
            new_feet_z = feet_z + self.vz * dt

            if self.vz > 0.0:
                head_h = 1.75 * self.world.layer_thickness
                ceil_hits = [
                    self.world.ceiling_above(self.x + ox, self.y + oy, feet_z + 0.5 * self.world.layer_thickness, new_feet_z + head_h)
                    for ox, oy in ((0, 0), (0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))
                ]
                ceil_vals = [c for c in ceil_hits if c is not None]
                if ceil_vals:
                    min_c = min(ceil_vals)
                    if new_feet_z + head_h > min_c:
                        new_feet_z = max(feet_z, min_c - head_h)
                        self.vz = 0.0

            impact_vz = self.vz
            ground_z = self._ground_under(self.x, self.y, max(feet_z, new_feet_z))
            if self.vz <= 0.0 and new_feet_z <= ground_z + 0.02 and (ground_z - feet_z) <= 0.55 * self.world.layer_thickness:
                feet_z, self.vz, self.on_ground = ground_z, 0.0, True
                if not was_on_ground and impact_vz < -2.6:
                    self.play_sound("land", (self.x, self.y, feet_z), volume=min(1.0, abs(impact_vz) / 14.0))
                    fall_speed = abs(impact_vz) / 3.0
                    if self.game_mode == "survival" and fall_speed > 5.48:
                        steps = int((fall_speed - 5.48) / 0.85)
                        if steps > 0:
                            self.z = feet_z + self.eye_height
                            self.damage_player(steps * 0.5, reason=f"падение {fall_speed:.2f} м/с")
                            feet_z = self.z - self.eye_height
            else:
                feet_z = new_feet_z
                self.on_ground = False
            self.z = feet_z + self.eye_height

        if dt > 1e-6:
            dist = math.hypot(self.x - start_x, self.y - start_y)
            inst_speed = dist / dt
            self.move_speed = self.move_speed * 0.75 + inst_speed * 0.25

        if not self.fly and self.on_ground and self.move_speed > 1.2:
            self._step_timer -= dt
            if self._step_timer <= 0.0:
                self.play_sound("step", (self.x, self.y, feet_z), volume=0.38)
                self._step_timer = 0.25 if sprinting else 0.37
        else:
            self._step_timer = 0.08

    def aim_point(self):
        eye_x, eye_y, eye_z = self.get_camera()
        (dx, dy, dz), _, _ = self.get_basis()
        hit = self.world.raycast(eye_x, eye_y, eye_z, dx, dy, dz, max_dist=28.0)
        if hit is not None:
            return hit[4], hit[5], hit[6]
        return eye_x + dx * 28.0, eye_y + dy * 28.0, eye_z + dz * 28.0

    def shoot(self):
        if not self.shooting_enabled or self.map_open or self.chat.is_open:
            return
        fwd, _, _ = self.get_basis()
        feet_z = self.z - self.eye_height
        sx, sy = self.x + fwd[0] * 0.35, self.y + fwd[1] * 0.35
        sz = max(feet_z + 0.35, feet_z + 0.68 + fwd[2] * 0.35) if self.camera_mode == 0 else max(feet_z + 0.25, self.z - 0.12 + fwd[2] * 0.25)
        ax, ay, az = self.aim_point()
        vx, vy, vz = ax - sx, ay - sy, az - sz
        mag = math.sqrt(vx * vx + vy * vy + vz * vz)
        if mag < 1e-4:
            vx, vy, vz, mag = fwd[0], fwd[1], fwd[2], 1.0
        self.spawn_entity("projectile", sx, sy, sz, vx=vx / mag * 25.0, vy=vy / mag * 25.0, vz=vz / mag * 25.0)
        self.play_sound("shoot", (sx, sy, sz), volume=0.55)

    def update_entities(self, dt):
        for ent in list(self.entities):
            if ent.alive:
                ent.update(self, dt)
        self.entities = [e for e in self.entities if e.alive]

    def step(self, dt, keys, fire_held=False):
        self.time_of_day = (self.time_of_day + self.day_speed * dt) % 24.0
        self._sky_state = compute_sky_and_light(self.time_of_day)
        self.light = np.array(self._sky_state["light_dir"], dtype=np.float32)

        if self.chat.is_open:
            self.move_speed = 0.0
        elif self.map_open:
            pan_spd = 260.0 * dt
            if "w" in keys or "Up" in keys:    self.pan_map(0.0, pan_spd)
            if "s" in keys or "Down" in keys:  self.pan_map(0.0, -pan_spd)
            if "a" in keys or "Left" in keys:  self.pan_map(pan_spd, 0.0)
            if "d" in keys or "Right" in keys: self.pan_map(-pan_spd, 0.0)
            if "space" in keys:                self.center_map()
            self.move_speed = 0.0
        else:
            self.move(dt, keys)
            self.world.update(self.x, self.y)
            self.fire_cooldown -= dt
            if fire_held and self.fire_cooldown <= 0:
                self.primary_action()

        if self.world.dirty or self._lights_dirty:
            self._cached_lights = scan_light_sources(self.world, self.x, self.y, max_lights=24)
            self.world.dirty = False
            self._lights_dirty = False

        if self.game_mode == "survival" and 0.0 < self.hp < self.max_hp:
            if self._regen_timer > 0.0:
                self._regen_timer = max(0.0, self._regen_timer - dt)
            else:
                prev_hp = self.hp
                self.hp = min(self.max_hp, self.hp + self.regen_rate * dt)
                if int(self.hp * 2.0) != int(prev_hp * 2.0) or self.hp >= self.max_hp:
                    self.hud_dirty = True

        if self.hit_timer > 0:
            self.hit_timer = max(0.0, self.hit_timer - dt)
        if self.status_banner_timer > 0:
            self.status_banner_timer = max(0.0, self.status_banner_timer - dt)
            if self.status_banner_timer == 0.0:
                self.status_banner = ""
                self.hud_dirty = True
        self._update_fluids(dt)
        self._update_grass_and_moss(dt)
        self.update_entities(dt)
        if not self.map_open:
            self._update_mob_spawner(dt)
        self.lua.emit("on_tick", {"dt": float(dt)})

    def render_world_map_array(self, w, h):
        canvas = np.full((h, w, 3), (12, 16, 22), dtype=np.uint8)
        zoom = self.map_zoom
        for wx0, wy0, cw_c, ch_c, img in self.world.get_explored_chunks():
            sx0 = w * 0.5 + (wx0 - self.map_cx) * zoom
            sy0 = h * 0.5 + (wy0 - self.map_cy) * zoom
            sx1 = w * 0.5 + (wx0 + cw_c - self.map_cx) * zoom
            sy1 = h * 0.5 + (wy0 + ch_c - self.map_cy) * zoom

            dx0 = max(0, int(math.floor(sx0)))
            dy0 = max(0, int(math.floor(sy0)))
            dx1 = min(w, int(math.ceil(sx1)))
            dy1 = min(h, int(math.ceil(sy1)))
            if dx1 <= dx0 or dy1 <= dy0:
                continue

            span_x = max(1e-5, sx1 - sx0)
            span_y = max(1e-5, sy1 - sy0)
            ix = np.clip(((np.arange(dx0, dx1, dtype=np.float32) + 0.5 - sx0) / span_x * cw_c).astype(np.int32), 0, cw_c - 1)
            iy = np.clip(((np.arange(dy0, dy1, dtype=np.float32) + 0.5 - sy0) / span_y * ch_c).astype(np.int32), 0, ch_c - 1)
            canvas[dy0:dy1, dx0:dx1] = img[iy[:, None], ix[None, :]]

        px = int(round(w * 0.5 + (self.x - self.map_cx) * zoom))
        py = int(round(h * 0.5 + (self.y - self.map_cy) * zoom))
        if 3 <= px < w - 3 and 3 <= py < h - 3:
            canvas[py - 3:py + 4, px - 3:px + 4] = (75, 175, 245)
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        for dist in range(1, 9):
            ax, ay = int(round(px + fx * dist)), int(round(py + fy * dist))
            if 0 <= ax < w and 0 <= ay < h:
                canvas[ay, ax] = (255, 230, 80)
        return canvas

    def render_minimap_array(self, size=128, radius_blocks=24.0):
        pxg = np.linspace(self.x - radius_blocks, self.x + radius_blocks, size, dtype=np.float32)
        pyg = np.linspace(self.y - radius_blocks, self.y + radius_blocks, size, dtype=np.float32)
        lx = np.floor(pxg).astype(np.int32)[None, :] - self.world.origin_x
        ly = np.floor(pyg).astype(np.int32)[:, None] - self.world.origin_y
        valid = (lx >= 0) & (lx < self.world.w) & (ly >= 0) & (ly < self.world.h)
        sx = np.clip(lx, 0, self.world.w - 1)
        sy = np.clip(ly, 0, self.world.h - 1)

        heights = self.world.top_z[sy, sx]
        bids = self.world.top_bid[sy, sx]
        shade = np.clip(0.75 + heights * 0.04, 0.75, 1.2)
        img = self.world.top_lut[bids] * shade[..., None]
        seam = np.zeros((size, size), dtype=bool)
        seam[:, 1:] |= np.abs(heights[:, 1:] - heights[:, :-1]) > 0.05
        seam[1:, :] |= np.abs(heights[1:, :] - heights[:-1, :]) > 0.05
        img[seam] *= 0.65
        img = np.clip(img, 0, 255).astype(np.uint8)
        img[~valid | (bids == 0)] = (15, 20, 28)

        scale_px = size / (2.0 * radius_blocks)
        for ent in self.entities:
            ex_p = int((ent.x - (self.x - radius_blocks)) * scale_px)
            ey_p = int((ent.y - (self.y - radius_blocks)) * scale_px)
            if 1 <= ex_p < size - 1 and 1 <= ey_p < size - 1:
                ed = ENTITY_TYPES.get(ent.entity_type_id)
                img[ey_p - 1:ey_p + 2, ex_p - 1:ex_p + 2] = ent.get_top_color(fallback=ed.color if ed else (255, 255, 255))

        c = size // 2
        img[c - 2:c + 3, c - 2:c + 3] = (75, 175, 245)
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        for dist in range(1, 7):
            ax, ay = int(round(c + fx * dist)), int(round(c + fy * dist))
            if 0 <= ax < size and 0 <= ay < size:
                img[ay, ax] = (255, 230, 80)
        return img

    def shade(self, normal):
        return float(np.clip(0.58 + float(np.dot(np.array(normal, np.float32), self.light)) * 0.45, 0.45, 1.12))

    def _draw_cube_into_frame(self, frame, depth_flat, cx, cy, cz, yaw_rot, hw, hz, base_rgb, ex, ey, ez, fwd, right, up, focal, vw, vh, with_visor=False, tex_img=None):
        cf, sf = math.cos(yaw_rot), math.sin(yaw_rot)
        corners = []
        for lx in (-hw, hw):
            for ly in (-hw, hw):
                for lz in (-hz, hz):
                    vx, vy, vz = cx + lx * cf - ly * sf - ex, cy + lx * sf + ly * cf - ey, cz + lz - ez
                    zc = vx * fwd[0] + vy * fwd[1] + vz * fwd[2]
                    if zc > 0.2:
                        corners.append((vw * 0.5 + (vx * right[0] + vy * right[1] + vz * right[2]) / zc * focal,
                                        vh * 0.5 - (vx * up[0] + vy * up[1] + vz * up[2]) / zc * focal))
        if len(corners) != 8:
            return
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        x0, x1 = max(0, int(math.floor(min(xs)))), min(vw, int(math.ceil(max(xs))) + 1)
        y0, y1 = max(0, int(math.floor(min(ys)))), min(vh, int(math.ceil(max(ys))) + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1]
        cu, cv = (xx + 0.5 - vw * 0.5) / focal, (vh * 0.5 - (yy + 0.5)) / focal
        rdx_w, rdy_w, rdz_w = fwd[0] + cu * right[0] + cv * up[0], fwd[1] + cu * right[1] + cv * up[1], fwd[2] + cu * right[2] + cv * up[2]
        rlen = np.sqrt(rdx_w * rdx_w + rdy_w * rdy_w + rdz_w * rdz_w)
        rdx_w /= rlen; rdy_w /= rlen; rdz_w /= rlen

        ox_w, oy_w, oz = ex - cx, ey - cy, ez - cz
        ox, oy = ox_w * cf + oy_w * sf, -ox_w * sf + oy_w * cf
        dx_l, dy_l, dz_l = rdx_w * cf + rdy_w * sf, -rdx_w * sf + rdy_w * cf, rdz_w

        ilx, ily, ilz = 1.0 / np.where(np.abs(dx_l) > 1e-6, dx_l, 1e-6), 1.0 / np.where(np.abs(dy_l) > 1e-6, dy_l, 1e-6), 1.0 / np.where(np.abs(dz_l) > 1e-6, dz_l, 1e-6)
        tx1, tx2 = (-hw - ox) * ilx, (hw - ox) * ilx
        ty1, ty2 = (-hw - oy) * ily, (hw - oy) * ily
        tz1, tz2 = (-hz - oz) * ilz, (hz - oz) * ilz
        tmn_x, tmx_x = np.minimum(tx1, tx2), np.maximum(tx1, tx2)
        tmn_y, tmx_y = np.minimum(ty1, ty2), np.maximum(ty1, ty2)
        tmn_z, tmx_z = np.minimum(tz1, tz2), np.maximum(tz1, tz2)

        t_e, t_x = np.maximum(np.maximum(tmn_x, tmn_y), tmn_z), np.minimum(np.minimum(tmx_x, tmx_y), tmx_z)
        d_sub = depth_flat.reshape(vh, vw)[y0:y1, x0:x1]
        hit = (t_x > t_e) & (t_e > 0.2) & (t_e < d_sub)
        if not hit.any():
            return

        is_z = (tmn_z >= tmn_x) & (tmn_z >= tmn_y)
        is_x = (~is_z) & (tmn_x >= tmn_y)
        is_y = (~is_z) & (~is_x)
        lnx = np.where(is_x, np.where(dx_l > 0, -1.0, 1.0), 0.0)
        lny = np.where(is_y, np.where(dy_l > 0, -1.0, 1.0), 0.0)
        lnz = np.where(is_z, np.where(dz_l > 0, -1.0, 1.0), 0.0)

        hpx, hpy, hpz = ox + t_e * dx_l, oy + t_e * dy_l, oz + t_e * dz_l
        ndotl = np.maximum(0.0, (lnx * cf - lny * sf) * self.light[0] + (lnx * sf + lny * cf) * self.light[1] + lnz * self.light[2])
        amb = np.array(self._sky_state["ambient_col"], np.float32)
        dir_c = np.array(self._sky_state["dir_light_col"], np.float32)
        light_rgb = amb[None, None, :] * 0.72 + dir_c[None, None, :] * (0.14 + ndotl[..., None] * 0.62)

        if tex_img is not None:
            uu = np.where(is_z, hpx / (2.0 * hw) + 0.5, np.where(is_x, hpy / (2.0 * hw) + 0.5, hpx / (2.0 * hw) + 0.5))
            vv = np.where(is_z, hpy / (2.0 * hw) + 0.5, hpz / (2.0 * hz) + 0.5)
            tex_c = tex_img[
                np.clip((vv * 31.0).astype(np.int32), 0, 31),
                np.clip((uu * 31.0).astype(np.int32), 0, 31),
            ].astype(np.float32)
            cube_rgb = tex_c * light_rgb
        else:
            cube_rgb = np.array(base_rgb, np.float32)[None, None, :] * light_rgb

        border = min(0.045, hw * 0.16)
        cube_rgb[((np.abs(hpx) > hw - border) & (~is_x)) | ((np.abs(hpy) > hw - border) & (~is_y)) | ((np.abs(hpz) > hz - border) & (~is_z))] *= 0.68
        if with_visor:
            cube_rgb[is_x & (lnx > 0) & (hpz > 0.0) & (hpz < hz * 0.5) & (np.abs(hpy) < hw * 0.7)] = np.array([25.0, 50.0, 80.0], np.float32)

        frame[y0:y1, x0:x1][hit] = np.clip(cube_rgb[hit], 0, 255).astype(np.uint8)
        d_sub[hit] = t_e[hit]

    def _render_terrain_cpu(self, ex_l, ey_l, ez, fwd, right, up, focal, vw, vh, max_dist, contours):
        ck = (vw, vh, GRAPHICS_SETTINGS["fov"])
        if ck not in self._ray_cache:
            yy, xx = np.mgrid[0:vh, 0:vw]
            cu, cv = ((xx + 0.5 - vw * 0.5) / focal).astype(np.float32).ravel(), ((vh * 0.5 - (yy + 0.5)) / focal).astype(np.float32).ravel()
            inv_rlen = (1.0 / np.sqrt(1.0 + cu * cu + cv * cv)).astype(np.float32)
            self._ray_cache[ck] = (inv_rlen, cu * inv_rlen, cv * inv_rlen)

        inv_rlen, cu_n, cv_n = self._ray_cache[ck]
        N, W, H, MZ = vw * vh, self.world.w, self.world.h, self.world.MAX_Z
        dx_all = fwd[0] * inv_rlen + right[0] * cu_n + up[0] * cv_n
        dy_all = fwd[1] * inv_rlen + right[1] * cu_n + up[1] * cv_n
        dz_all = fwd[2] * inv_rlen + right[2] * cu_n + up[2] * cv_n

        sky = self._sky_state
        hor = np.array(sky["sky_horizon"], np.float32) * 255.0
        zen = np.array(sky["sky_zenith"], np.float32) * 255.0
        sky_t = np.clip(dz_all * 0.5 + 0.5, 0.0, 1.0)
        sky_r = (hor[0] * (1.0 - sky_t) + zen[0] * sky_t).astype(np.float32)
        sky_g = (hor[1] * (1.0 - sky_t) + zen[1] * sky_t).astype(np.float32)
        sky_b = (hor[2] * (1.0 - sky_t) + zen[2] * sky_t).astype(np.float32)

        sd = sky["sun_dir"]
        sdot = dx_all * sd[0] + dy_all * sd[1] + dz_all * sd[2]
        if sd[2] > -0.18:
            svis = max(0.0, min(1.0, (sd[2] + 0.18) / 0.23))
            sdisc = np.clip((sdot - 0.9965) / 0.002, 0.0, 1.0) * svis * 255.0
            sky_r = np.minimum(255.0, sky_r + sdisc * 1.2)
            sky_g = np.minimum(255.0, sky_g + sdisc * 1.05)
            sky_b = np.minimum(255.0, sky_b + sdisc * 0.80)
        if -sd[2] > -0.14:
            mvis = max(0.0, min(1.0, (-sd[2] + 0.14) / 0.22))
            mdisc = np.clip((-sdot - 0.9975) / 0.0015, 0.0, 1.0) * mvis * 220.0
            sky_r = np.minimum(255.0, sky_r + mdisc * 0.85)
            sky_g = np.minimum(255.0, sky_g + mdisc * 0.92)
            sky_b = np.minimum(255.0, sky_b + mdisc)

        flat = np.empty((N, 3), dtype=np.uint8)
        flat[:, 0] = sky_r.astype(np.uint8); flat[:, 1] = sky_g.astype(np.uint8); flat[:, 2] = sky_b.astype(np.uint8)
        depth_flat = np.full(N, max_dist, dtype=np.float32)

        bidmap, stmap = self.world.block_ids, self.world.block_states
        hpmap, mhpmap = self.world.hp, self.world.max_hp
        lt = self.world.layer_thickness
        inv_lt = 1.0 / lt
        max_zm = MZ * lt
        use_fog = GRAPHICS_SETTINGS["fog"]
        use_lod = GRAPHICS_SETTINGS["lod_far"]
        tex_lib = self.tex_lib
        top_atlas, side_atlas = tex_lib.top_atlas, tex_lib.side_atlas
        top_tiles = tex_lib.block_top_tile
        side_tiles = tex_lib.block_side_tile
        is_full_lut = np.ones(256, dtype=bool)
        for _bid, _b in BLOCKS.items():
            if 0 <= _bid < 256 and _b.shape != 'full':
                is_full_lut[_bid] = False
        top_tile_lut = np.zeros(256, dtype=np.int32)
        for _bid, _t in top_tiles.items():
            if 0 <= _bid < 256:
                top_tile_lut[_bid] = int(_t)
        side_tile_lut = np.zeros(256, dtype=np.int32)
        for _bid, _t in side_tiles.items():
            if 0 <= _bid < 256:
                side_tile_lut[_bid] = int(_t)

        amb_c = np.array(sky["ambient_col"], np.float32)
        dir_c = np.array(sky["dir_light_col"], np.float32)
        bnc_c = np.array(sky["bounce_col"], np.float32)

        if ez >= max_zm:
            alive = np.flatnonzero(dz_all < -1e-6)
            t_enter = ((max_zm - 1e-4 - ez) / dz_all[alive]).astype(np.float32) if len(alive) else np.empty(0, np.float32)
        elif ez < 0.0:
            alive = np.flatnonzero(dz_all > 1e-6)
            t_enter = ((1e-4 - ez) / dz_all[alive]).astype(np.float32) if len(alive) else np.empty(0, np.float32)
        else:
            alive = np.arange(N, dtype=np.int32)
            t_enter = np.zeros(N, dtype=np.float32)

        if len(alive) > 0:
            adx, ady, adz = dx_all[alive], dy_all[alive], dz_all[alive]
            p0x, p0y, p0z = ex_l + t_enter * adx, ey_l + t_enter * ady, ez + t_enter * adz
            gx = np.floor(p0x).astype(np.int32)
            gy = np.floor(p0y).astype(np.int32)
            gz = np.floor(p0z * inv_lt).astype(np.int32)
            sx_s = np.where(adx >= 0.0, 1, -1).astype(np.int32)
            sy_s = np.where(ady >= 0.0, 1, -1).astype(np.int32)
            sz_s = np.where(adz >= 0.0, 1, -1).astype(np.int32)
            idx_s = (1.0 / np.maximum(1e-7, np.abs(adx))).astype(np.float32)
            idy_s = (1.0 / np.maximum(1e-7, np.abs(ady))).astype(np.float32)
            idz_s = (lt / np.maximum(1e-7, np.abs(adz))).astype(np.float32)

            tmx = t_enter + np.where(adx >= 0.0, (gx + 1.0 - p0x) * idx_s, (p0x - gx) * idx_s).astype(np.float32)
            tmy = t_enter + np.where(ady >= 0.0, (gy + 1.0 - p0y) * idy_s, (p0y - gy) * idy_s).astype(np.float32)
            tmz = t_enter + np.where(
                np.abs(adz) > 1e-7,
                np.where(adz >= 0.0, ((gz + 1.0) * lt - p0z) / np.maximum(1e-7, adz), (p0z - gz * lt) / np.maximum(1e-7, -adz)),
                1e9,
            ).astype(np.float32)
            e_axis = np.full(len(alive), 2, dtype=np.int8)

            nd_px, nd_nx = max(0.0, float(self.light[0])), max(0.0, float(-self.light[0]))
            nd_py, nd_ny = max(0.0, float(self.light[1])), max(0.0, float(-self.light[1]))
            nd_t, nd_b = max(0.0, float(self.light[2])), max(0.0, float(-self.light[2]))
            nd_x_all = np.where(sx_s > 0, nd_nx, nd_px).astype(np.float32)
            nd_y_all = np.where(sy_s > 0, nd_ny, nd_py).astype(np.float32)

            for _ in range(int(max_dist * 2.5) + 24):
                if len(alive) == 0:
                    break
                keep = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H) & (gz >= 0) & (gz < MZ) & (t_enter < max_dist)
                if not keep.all():
                    alive = alive[keep]
                    if len(alive) == 0:
                        break
                    adx, ady, adz = adx[keep], ady[keep], adz[keep]
                    sx_s, sy_s, sz_s = sx_s[keep], sy_s[keep], sz_s[keep]
                    idx_s, idy_s, idz_s = idx_s[keep], idy_s[keep], idz_s[keep]
                    gx, gy, gz = gx[keep], gy[keep], gz[keep]
                    tmx, tmy, tmz = tmx[keep], tmy[keep], tmz[keep]
                    t_enter, e_axis = t_enter[keep], e_axis[keep]
                    nd_x_all, nd_y_all = nd_x_all[keep], nd_y_all[keep]

                bids = bidmap[gz, gy, gx]
                solid = bids > 0
                hit_mask = np.zeros(len(alive), dtype=bool)

                if solid.any():
                    si = np.flatnonzero(solid)
                    is_full = is_full_lut[bids[si]]
                    hit_t = np.where(is_full, t_enter[si], 0.0).astype(np.float32)
                    hit_ax = np.where(is_full, e_axis[si], np.int8(0)).astype(np.int8)
                    hit_nz = np.where(is_full & (e_axis[si] == 2), -sz_s[si].astype(np.float32), np.float32(0.0))
                    sub_hit = is_full.copy()

                    if not is_full.all():
                        for k_idx in np.flatnonzero(~is_full):
                            pos_i = si[k_idx]
                            sh = BLOCKS[int(bids[pos_i])].shape
                            st_v = int(stmap[gz[pos_i], gy[pos_i], gx[pos_i]])
                            lox = float(ex_l - gx[pos_i])
                            loy = float(ey_l - gy[pos_i])
                            loz = float(ez * inv_lt - gz[pos_i])
                            rdx, rdy, rdz = float(adx[pos_i]), float(ady[pos_i]), float(adz[pos_i] * inv_lt)
                            best_r = None
                            for bx0, by0, bz0, bx1, by1, bz1 in voxel_boxes(sh, st_v):
                                res = _ray_aabb(lox, loy, loz, rdx, rdy, rdz, bx0, by0, bz0, bx1, by1, bz1)
                                if res is not None and (best_r is None or res[0] < best_r[0]):
                                    best_r = res
                            if best_r is not None:
                                sub_hit[k_idx] = True
                                hit_t[k_idx] = best_r[0]
                                if best_r[3] != 0:
                                    hit_ax[k_idx] = 2
                                    hit_nz[k_idx] = float(best_r[3])
                                elif best_r[1] != 0:
                                    hit_ax[k_idx] = 0
                                else:
                                    hit_ax[k_idx] = 1

                    if sub_hit.any():
                        hi = si[sub_hit]
                        hit_mask[hi] = True
                        idx = alive[hi]
                        th = hit_t[sub_hit]
                        ax = hit_ax[sub_hit]
                        nz_h = hit_nz[sub_hit]

                        hpx, hpy, hpz = ex_l + th * adx[hi], ey_l + th * ady[hi], ez + th * adz[hi]
                        cz_h, cy_h, cx_h = gz[hi], gy[hi], gx[hi]
                        dmg = 0.55 + 0.45 * np.clip(hpmap[cz_h, cy_h, cx_h] / np.maximum(0.1, mhpmap[cz_h, cy_h, cx_h]), 0.25, 1.0)
                        dim = np.ones(len(hi), dtype=np.float32) if use_fog else np.clip(1.0 - th / max_dist * 0.55, 0.45, 1.0)

                        is_z = ax == 2
                        rgb = np.empty((len(hi), 3), dtype=np.float32)

                        if is_z.any():
                            zi = np.flatnonzero(is_z)
                            u_t = (np.floor((hpx[zi] % 1.0) * 32.0).astype(np.int32)) & 31
                            v_t = (np.floor((hpy[zi] % 1.0) * 32.0).astype(np.int32)) & 31
                            nd_z = np.where(nz_h[zi] >= 0.0, nd_t, nd_b)
                            u_dim = np.where(nz_h[zi] >= 0.0, 1.0, 0.78)
                            tiles_z = top_tile_lut[bids[hi[zi]]]
                            oxz, oyz = (tiles_z % 16) * 32, (tiles_z // 16) * 32
                            tex_c = top_atlas[oyz + v_t, oxz + u_t].astype(np.float32)
                            if use_lod:
                                far_z = th[zi] > 30.0
                                if far_z.any():
                                    tex_c[far_z] = top_atlas[oyz[far_z] + 16, oxz[far_z] + 16].astype(np.float32)
                            l_sum = amb_c[None, :] + bnc_c[None, :] * 0.45 + dir_c[None, :] * (0.20 + nd_z[:, None] * 0.90)
                            rgb[zi] = tex_c * l_sum * (u_dim * dim[zi] * (0.88 + np.minimum(hpz[zi], 12.0) * 0.020) * dmg[zi])[:, None]

                        if (~is_z).any():
                            wi = np.flatnonzero(~is_z)
                            is_x = ax[wi] == 0
                            u_s = (np.floor((np.where(is_x, hpy[wi], hpx[wi]) % 1.0) * 32.0).astype(np.int32)) & 31
                            v_s = (np.floor((hpz[wi] * inv_lt % 1.0) * 32.0).astype(np.int32)) & 31
                            nd_w = np.where(is_x, nd_x_all[hi[wi]], nd_y_all[hi[wi]])
                            tiles_w = side_tile_lut[bids[hi[wi]]]
                            oxw, oyw = (tiles_w % 16) * 32, (tiles_w // 16) * 32
                            tex_cw = side_atlas[oyw + v_s, oxw + u_s].astype(np.float32)
                            if use_lod:
                                far_w = th[wi] > 30.0
                                if far_w.any():
                                    tex_cw[far_w] = side_atlas[oyw[far_w] + 16, oxw[far_w] + 16].astype(np.float32)
                            l_sum = amb_c[None, :] + bnc_c[None, :] * 0.45 + dir_c[None, :] * (0.20 + nd_w[:, None] * 0.90)
                            rgb[wi] = tex_cw * l_sum * (dim[wi] * dmg[wi])[:, None]
                            if contours:
                                vf_norm = (hpz[wi] * inv_lt) % 1.0
                                rgb[wi[(vf_norm < 0.028) | (vf_norm > 0.972)]] *= 0.93

                        if use_fog:
                            ff = np.clip((th - max_dist * 0.42) / max(1.0, max_dist * 0.58), 0.0, 1.0)
                            ff = ff * ff * (3.0 - 2.0 * ff)
                            rgb = rgb * (1.0 - ff[:, None]) + np.stack([sky_r[idx], sky_g[idx], sky_b[idx]], axis=1) * ff[:, None]

                        flat[idx] = np.clip(rgb, 0, 255).astype(np.uint8)
                        depth_flat[idx] = th

                still = np.flatnonzero(~hit_mask)
                if len(still) == 0:
                    break

                alive = alive[still]
                adx, ady, adz = adx[still], ady[still], adz[still]
                sx_s, sy_s, sz_s = sx_s[still], sy_s[still], sz_s[still]
                idx_s, idy_s, idz_s = idx_s[still], idy_s[still], idz_s[still]
                gx, gy, gz = gx[still], gy[still], gz[still]
                tmx, tmy, tmz = tmx[still], tmy[still], tmz[still]
                nd_x_all, nd_y_all = nd_x_all[still], nd_y_all[still]

                go_x = (tmx <= tmy) & (tmx <= tmz)
                go_y = (~go_x) & (tmy <= tmz)
                go_z = (~go_x) & (~go_y)

                t_enter = np.where(go_x, tmx, np.where(go_y, tmy, tmz))
                e_axis = np.where(go_x, 0, np.where(go_y, 1, 2)).astype(np.int8)
                gx = np.where(go_x, gx + sx_s, gx)
                gy = np.where(go_y, gy + sy_s, gy)
                gz = np.where(go_z, gz + sz_s, gz)
                tmx = np.where(go_x, tmx + idx_s, tmx)
                tmy = np.where(go_y, tmy + idy_s, tmy)
                tmz = np.where(go_z, tmz + idz_s, tmz)

        return flat.reshape(vh, vw, 3), depth_flat

    def render(self):
        vw, vh = GRAPHICS_SETTINGS["view_w"], GRAPHICS_SETTINGS["view_h"]
        if self.map_open:
            return self.render_world_map_array(vw, vh)

        max_dist, contours = GRAPHICS_SETTINGS["max_dist"], GRAPHICS_SETTINGS["contours"]
        focal = (vw * 0.5) / math.tan(math.radians(GRAPHICS_SETTINGS["fov"]) * 0.5)

        ex, ey, ez = self.get_camera()
        ex_l, ey_l = ex - self.world.origin_x, ey - self.world.origin_y
        if abs(ex_l - round(ex_l)) < 1e-4: ex_l += 1e-4
        if abs(ey_l - round(ey_l)) < 1e-4: ey_l += 1e-4
        fwd, right, up = self.get_basis()

        if self.gpu is not None and GRAPHICS_SETTINGS["use_gpu"]:
            try:
                frame, depth_flat = self.gpu.render(self.world, (ex_l, ey_l, ez), fwd, right, up, focal, vw, vh, max_dist, contours, self.light, sky_state=self._sky_state, point_lights=self._cached_lights, tint=self.get_screen_tint())
            except Exception as exc:
                RUNTIME_STATE["last_gpu_error"] = f"Render fail: {type(exc).__name__}: {exc}"
                print("[GPU ERROR]", RUNTIME_STATE["last_gpu_error"])
                self.gpu.release()
                self.gpu = None
                self.backend_label = "CPU (NumPy)"
                frame, depth_flat = self._render_terrain_cpu(ex_l, ey_l, ez, fwd, right, up, focal, vw, vh, max_dist, contours)
        else:
            frame, depth_flat = self._render_terrain_cpu(ex_l, ey_l, ez, fwd, right, up, focal, vw, vh, max_dist, contours)

        if self.camera_mode == 0:
            self._draw_cube_into_frame(frame, depth_flat, self.x, self.y, (self.z - self.eye_height) + 0.36, self.yaw, 0.32, 0.36,
                                       (75, 175, 245), ex, ey, ez, fwd, right, up, focal, vw, vh, True)

        for ent in self.entities:
            ent.render(self, frame, depth_flat, ex, ey, ez, fwd, right, up, focal, vw, vh, max_dist)

        cx, cy = vw // 2, vh // 2
        ch_col = (255, 235, 190) if self.shooting_enabled else (180, 190, 200)
        frame[cy, cx - 2:cx + 3] = ch_col
        frame[cy - 2:cy + 3, cx] = ch_col
        return frame


class InventoryController:
    HOTBAR_N = 6
    INV_N = 18
    CRAFT_N = 4

    def __init__(self, engine):
        self.engine = engine
        self.is_open = False
        self.held = None
        self.hover_idx = None
        self.hover_craft_idx = None
        self.creative_page = 0
        self.craft_grid = [None] * self.CRAFT_N
        self.craft_recipe = None
        self.craft_result = None

    def update_craft_result(self):
        rec = match_recipe(self.craft_grid)
        self.craft_recipe = rec
        if rec is None:
            self.craft_result = None
        else:
            self.craft_result = {"item_id": rec.result_item_id, "count": rec.result_count}

    def on_craft_slot_click(self, idx, right=False):
        if not (0 <= idx < self.CRAFT_N):
            return
        slot = self.craft_grid[idx]
        if self.held is None:
            if slot is not None:
                if right and slot["count"] > 1:
                    half = slot["count"] // 2
                    self.held = {"item_id": slot["item_id"], "count": half}
                    slot["count"] -= half
                else:
                    self.held = slot
                    self.craft_grid[idx] = None
        else:
            if slot is None:
                if right and self.held["count"] > 1:
                    self.craft_grid[idx] = {"item_id": self.held["item_id"], "count": 1}
                    self.held["count"] -= 1
                else:
                    self.craft_grid[idx] = self.held
                    self.held = None
            elif slot["item_id"] == self.held["item_id"]:
                it = ITEMS.get(slot["item_id"])
                max_st = it.max_stack if it else 64
                take = min(max_st - slot["count"], 1 if right else self.held["count"])
                slot["count"] += take
                self.held["count"] -= take
                if self.held["count"] <= 0:
                    self.held = None
            elif not right:
                self.craft_grid[idx] = self.held
                self.held = slot
        self.update_craft_result()
        self.engine.play_sound("ui_click", volume=0.4)
        self.engine.hud_dirty = True

    def on_craft_result_click(self, right=False):
        self.update_craft_result()
        if self.craft_result is None or self.craft_recipe is None:
            return
        out_id = int(self.craft_result["item_id"])
        out_cnt = int(self.craft_result["count"])
        it = ITEMS.get(out_id)
        max_st = it.max_stack if it else 64
        if self.held is None:
            self.held = {"item_id": out_id, "count": out_cnt}
        elif self.held["item_id"] == out_id and self.held["count"] + out_cnt <= max_st:
            self.held["count"] += out_cnt
        else:
            return
        consume_grid(self.craft_grid, count=1)
        self.update_craft_result()
        self.engine.play_sound("pickup", volume=0.55)
        self.engine.hud_dirty = True

    def total_slots(self):
        return self.HOTBAR_N + self.INV_N

    def get_creative_items(self):
        return [ITEMS[iid] for iid in sorted(ITEMS.keys()) if iid > 0]

    def on_creative_click(self, item_id, right=False):
        it = ITEMS.get(int(item_id))
        if it is None:
            return
        if self.held is not None:
            if self.held["item_id"] == it.id and not right:
                self.held["count"] = min(it.max_stack, self.held["count"] + it.max_stack)
            else:
                self.held = None
        else:
            cnt = 1 if right else it.max_stack
            self.held = {"item_id": it.id, "count": cnt}
        self.engine.play_sound("ui_click", volume=0.45)
        self.engine.hud_dirty = True

    def _get(self, idx):
        return self.engine.hotbar[idx] if idx < self.HOTBAR_N else self.engine.inventory[idx - self.HOTBAR_N]

    def _set(self, idx, val):
        if idx < self.HOTBAR_N:
            self.engine.hotbar[idx] = val
        else:
            self.engine.inventory[idx - self.HOTBAR_N] = val

    def close(self):
        if not self.is_open:
            return
        for i in range(self.CRAFT_N):
            sl = self.craft_grid[i]
            if sl is not None and sl["count"] > 0:
                rem = self.engine.add_to_inventory(sl["item_id"], sl["count"])
                if rem > 0:
                    ent = self.engine.spawn_entity("dropped_item", self.engine.x, self.engine.y, self.engine.z - 0.5, item_id=sl["item_id"], count=rem, rng=self.engine._rng)
                    if hasattr(ent, "pickup_cooldown"):
                        ent.pickup_cooldown = 1.1
            self.craft_grid[i] = None
        self.update_craft_result()
        if self.held is not None:
            rem = self.engine.add_to_inventory(self.held["item_id"], self.held["count"])
            if rem > 0:
                ent = self.engine.spawn_entity("dropped_item", self.engine.x, self.engine.y, self.engine.z - 0.5, item_id=self.held["item_id"], count=rem, rng=self.engine._rng)
                if hasattr(ent, "pickup_cooldown"):
                    ent.pickup_cooldown = 1.1
            self.held = None
        self.is_open = False

    def on_slot_click(self, idx, right=False):
        if idx < self.HOTBAR_N:
            self.engine.active_slot = idx
        slot = self._get(idx)
        if self.held is None:
            if slot is not None:
                if right and slot["count"] > 1:
                    half = slot["count"] // 2
                    self.held = {"item_id": slot["item_id"], "count": half}
                    slot["count"] -= half
                else:
                    self.held = slot
                    self._set(idx, None)
        else:
            if slot is None:
                if right and self.held["count"] > 1:
                    self._set(idx, {"item_id": self.held["item_id"], "count": 1})
                    self.held["count"] -= 1
                else:
                    self._set(idx, self.held)
                    self.held = None
            elif slot["item_id"] == self.held["item_id"]:
                it = ITEMS.get(slot["item_id"])
                max_st = it.max_stack if it else 64
                take = min(max_st - slot["count"], 1 if right else self.held["count"])
                slot["count"] += take
                self.held["count"] -= take
                if self.held["count"] <= 0:
                    self.held = None
            elif not right:
                self._set(idx, self.held)
                self.held = slot
        self.engine.play_sound("ui_click", volume=0.4)
        self.engine.hud_dirty = True