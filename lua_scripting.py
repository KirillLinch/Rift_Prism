# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import os

try:
    import lupa
    from lupa import LuaRuntime
except ImportError:
    lupa = None
    LuaRuntime = None

from config import SCRIPTS_DIR, RUNTIME_STATE
from registry import register_block, register_item
from crafting import register_recipe, clear_recipes, get_recipes

_EXAMPLE_LUA = """-- Пример Lua-скрипта для Rift Prism (3D воксели)
-- Нажмите F7 в игре, чтобы перезагрузить все .lua файлы из папки scripts/

-- 1. Регистрируем свой блок (ID 5 — Базальт с 3 состояниями)
game.register_block({
    id = 5,
    code = "basalt",
    name = "Базальт",
    top_color = {72, 76, 88},
    side_color = {58, 62, 72},
    hp = 3.2,
    max_states = 3,
})

-- 2. Обработка гаечного ключа (если вернуть true — заменяет стандартное переключение)
game.on("on_wrench", function(ev)
    if ev.block_id == 5 then
        local next_st = (ev.state + 1) % 3
        game.set_state(ev.x, ev.y, ev.z, next_st)
        if next_st == 0 then
            game.notify("Базальт: Полный блок")
        elseif next_st == 1 then
            game.notify("Базальт: Полублок (0.5)")
        else
            game.notify("Базальт: Усиленный режим [Lua]")
        end
        return true
    end
end)

-- 3. Пример работы с сущностями при разрушении блока
game.on("on_block_break", function(ev)
    if ev.block_id == 4 then
        -- При разрушении камня с 20% шансом выпадает осколок породы (ID 101)
        if math.random() < 0.20 then
            game.spawn_item(ev.x + 0.5, ev.y + 0.5, ev.z + 0.5, 101, 1)
        end
    end
end)
"""


def _lua_color(val, default=(180, 180, 180)):
    if val is None:
        return default
    try:
        return (int(val[1]), int(val[2]), int(val[3]))
    except Exception:
        try:
            return (int(val[0]), int(val[1]), int(val[2]))
        except Exception:
            return default


class LuaManager:
    def __init__(self, scripts_dir=SCRIPTS_DIR):
        self.scripts_dir = scripts_dir
        self.engine = None
        self.lua = None
        self.hooks = {}
        self.loaded_files = []
        self._ensure_scripts_dir()
        self.reload()

    def _ensure_scripts_dir(self):
        first_create = not os.path.exists(self.scripts_dir)
        os.makedirs(self.scripts_dir, exist_ok=True)
        if first_create:
            ex_path = os.path.join(self.scripts_dir, "example_blocks.lua")
            with open(ex_path, "w", encoding="utf-8") as f:
                f.write(_EXAMPLE_LUA)

    def attach_engine(self, engine):
        self.engine = engine
        if self.lua is not None and engine is not None:
            self.emit("on_init", {"seed": int(engine.world.seed)})

    def detach_engine(self):
        self.engine = None

    def reload(self):
        self.hooks = {
            "on_init": [],
            "on_tick": [],
            "on_wrench": [],
            "on_block_place": [],
            "on_block_break": [],
        }
        self.loaded_files = []

        if LuaRuntime is None:
            self.lua = None
            RUNTIME_STATE["lua_status"] = "Lua отключён (pip install lupa)"
            print("[Lua]", RUNTIME_STATE["lua_status"])
            return False

        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self._bind_api()

        if os.path.isdir(self.scripts_dir):
            for fname in sorted(os.listdir(self.scripts_dir)):
                if not fname.lower().endswith(".lua"):
                    continue
                fpath = os.path.join(self.scripts_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        code = f.read()
                    self.lua.execute(code)
                    self.loaded_files.append(fname)
                except Exception as exc:
                    print(f"[Lua ERROR] {fname}: {exc}")

        if self.engine is not None and self.engine.world is not None:
            self.engine.world.refresh_luts()
            self.emit("on_init", {"seed": int(self.engine.world.seed)})

        RUNTIME_STATE["lua_status"] = f"Lua активен ({len(self.loaded_files)} скриптов)"
        print("[Lua]", RUNTIME_STATE["lua_status"])
        return True

    def _to_lua(self, obj):
        if self.lua is None:
            return obj
        if isinstance(obj, dict):
            return self.lua.table_from({k: self._to_lua(v) for k, v in obj.items()})
        if isinstance(obj, (list, tuple)):
            return self.lua.table_from([self._to_lua(v) for v in obj])
        return obj

    def _bind_api(self):
        mgr = self

        def api_log(msg):
            print(f"[Lua] {msg}")

        def api_notify(msg, duration=2.0):
            if mgr.engine is not None:
                mgr.engine.status_banner = str(msg)
                mgr.engine.status_banner_timer = float(duration)
                mgr.engine.hud_dirty = True

        def api_on(event_name, fn):
            if event_name in mgr.hooks and callable(fn):
                mgr.hooks[event_name].append(fn)

        def api_register_block(opts):
            bid = int(opts["id"])
            code = str(opts["code"])
            name = str(opts["name"] or code)
            top_c = _lua_color(opts["top_color"], (140, 140, 140))
            side_c = _lua_color(opts["side_color"], None) if opts["side_color"] is not None else None
            hp = float(opts["hp"]) if opts["hp"] is not None else 2.0
            solid = bool(opts["solid"]) if opts["solid"] is not None else True
            shape = str(opts["shape"] or "full")
            variants = bool(opts["variants"]) if opts["variants"] is not None else False
            max_st = int(opts["max_states"]) if opts["max_states"] is not None else None
            def_st = int(opts["default_state"]) if opts["default_state"] is not None else 0
            tex_top = str(opts["tex_top"]) if opts["tex_top"] is not None else None
            tex_side = str(opts["tex_side"]) if opts["tex_side"] is not None else None
            emit_l = _lua_color(opts["emit_light"], (0.0, 0.0, 0.0)) if opts["emit_light"] is not None else (0.0, 0.0, 0.0)
            emit_r = float(opts["emit_radius"]) if opts["emit_radius"] is not None else 0.0
            register_block(bid, code, name, top_c, side_c, hp=hp, solid=solid, default_state=def_st, max_states=max_st, tex_top=tex_top, tex_side=tex_side, shape=shape, variants=variants, emit_light=emit_l, emit_radius=emit_r)
            if mgr.engine is not None and mgr.engine.world is not None:
                mgr.engine.world.refresh_luts()
            if mgr.engine is not None:
                mgr.engine.refresh_textures()

        def api_get_time():
            return float(mgr.engine.time_of_day) if mgr.engine is not None else 12.0

        def api_set_time(hours):
            if mgr.engine is not None:
                mgr.engine.time_of_day = float(hours) % 24.0
                mgr.engine.hud_dirty = True

        def api_register_item(opts):
            iid = int(opts["id"])
            code = str(opts["code"])
            name = str(opts["name"] or code)
            col = _lua_color(opts["color"], (220, 220, 220))
            max_st = int(opts["max_stack"]) if opts["max_stack"] is not None else 64
            pbid = int(opts["places_block_id"]) if opts["places_block_id"] is not None else None
            kind = str(opts["kind"] or "item")
            register_item(iid, code, name, col, max_stack=max_st, places_block_id=pbid, kind=kind)

        def api_get_block(x, y, z=None):
            if mgr.engine is None:
                return None
            gx, gy = int(x), int(y)
            w = mgr.engine.world
            gz = w.top_voxel_z(gx, gy) if z is None else int(z)
            bid, st = w.get_voxel(gx, gy, gz)
            return mgr._to_lua({"x": gx, "y": gy, "z": gz, "id": bid, "state": st})

        def api_set_block(x, y, z, block_id, state=None):
            if mgr.engine is None:
                return False
            return mgr.engine.world.set_block(int(x), int(y), int(block_id), wz=int(z), state=state)

        def api_get_state(x, y, z=None):
            if mgr.engine is None:
                return 0
            return mgr.engine.world.get_block_state(int(x), int(y), wz=(None if z is None else int(z)))

        def api_set_state(x, y, z_or_state, state=None):
            if mgr.engine is None:
                return False
            if state is None:
                return mgr.engine.world.set_block_state(int(x), int(y), int(z_or_state))
            return mgr.engine.world.set_block_state(int(x), int(y), int(state), wz=int(z_or_state))

        def api_damage_block(x, y, z, amount):
            if mgr.engine is None:
                return None
            return mgr.engine.damage_block(int(x), int(y), int(z), float(amount))

        def api_get_player():
            e = mgr.engine
            if e is None:
                return None
            return mgr._to_lua({
                "x": e.x, "y": e.y, "z": e.z,
                "yaw": e.yaw, "pitch": e.pitch,
                "fly": e.fly, "active_slot": e.active_slot + 1,
            })

        def api_set_player_pos(x, y, z):
            if mgr.engine is not None:
                mgr.engine.x = float(x)
                mgr.engine.y = float(y)
                mgr.engine.z = float(z)

        def api_give_item(item_id, count=1):
            if mgr.engine is None:
                return 0
            return mgr.engine.add_to_inventory(int(item_id), int(count))

        def api_spawn_item(x, y, z, item_id, count=1):
            if mgr.engine is None:
                return None
            ent = mgr.engine.spawn_entity("dropped_item", float(x), float(y), float(z), item_id=int(item_id), count=int(count), rng=mgr.engine._rng)
            return ent.uid

        def api_spawn_projectile(x, y, z, vx, vy, vz):
            if mgr.engine is None:
                return None
            ent = mgr.engine.spawn_entity("projectile", float(x), float(y), float(z), vx=float(vx), vy=float(vy), vz=float(vz))
            return ent.uid

        def api_get_entities(type_id=None):
            if mgr.engine is None:
                return mgr._to_lua([])
            tid = int(type_id) if type_id is not None else None
            out = []
            for ent in mgr.engine.get_entities(tid):
                out.append({
                    "uid": ent.uid,
                    "type_id": ent.entity_type_id,
                    "x": ent.x, "y": ent.y, "z": ent.z,
                    "vx": ent.vx, "vy": ent.vy, "vz": ent.vz,
                    "age": ent.age,
                })
            return mgr._to_lua(out)

        def api_kill_entity(uid):
            if mgr.engine is None:
                return False
            for ent in mgr.engine.entities:
                if ent.uid == int(uid):
                    ent.alive = False
                    return True
            return False

        def api_set_entity_pos(uid, x, y, z):
            if mgr.engine is None:
                return False
            for ent in mgr.engine.entities:
                if ent.uid == int(uid):
                    ent.x, ent.y, ent.z = float(x), float(y), float(z)
                    return True
            return False

        def api_set_entity_vel(uid, vx, vy, vz):
            if mgr.engine is None:
                return False
            for ent in mgr.engine.entities:
                if ent.uid == int(uid):
                    ent.vx, ent.vy, ent.vz = float(vx), float(vy), float(vz)
                    return True
            return False

        def api_play_sound(name, x=None, y=None, z=None, volume=1.0):
            if mgr.engine is None or mgr.engine.audio is None:
                return False
            pos = (float(x), float(y), float(z if z is not None else mgr.engine.z)) if (
                        x is not None and y is not None) else None
            return mgr.engine.audio.play(
                str(name), pos=pos,
                listener_pos=(mgr.engine.x, mgr.engine.y, mgr.engine.z),
                listener_yaw=mgr.engine.yaw,
                volume=float(volume),
            )

        def api_spawn_mob(code_or_id, x, y, z=None):
            if mgr.engine is None:
                return None
            gz = float(z) if z is not None else mgr.engine.world.height(float(x), float(y))
            ent = mgr.engine.spawn_entity(code_or_id, float(x), float(y), gz)
            return ent.uid

        def api_register_recipe(opts):
            result_item = opts["result"]
            count = int(opts["count"]) if opts["count"] is not None else 1
            rid = str(opts["id"]) if opts["id"] is not None else None
            pattern_lua = opts["pattern"]
            key_lua = opts["key"]
            ing_lua = opts["ingredients"]
            pattern = None
            key = None
            ingredients = None
            if pattern_lua is not None:
                pattern = [str(pattern_lua[i]) for i in range(1, len(pattern_lua) + 1)]
                key = {}
                if key_lua is not None:
                    for k, v in key_lua.items():
                        key[str(k)] = v
            elif ing_lua is not None:
                ingredients = [ing_lua[i] for i in range(1, len(ing_lua) + 1)]
            rec = register_recipe(result_item, result_count=count, pattern=pattern, key=key, ingredients=ingredients, recipe_id=rid)
            return rec.id

        def api_clear_recipes():
            clear_recipes()

        def api_get_recipes():
            return mgr._to_lua([r.to_dict() for r in get_recipes()])

        def api_damage_entity(uid, amount, attacker="lua"):
            if mgr.engine is None:
                return False
            for ent in mgr.engine.entities:
                if ent.uid == int(uid) and hasattr(ent, "take_damage"):
                    ent.take_damage(mgr.engine, float(amount), attacker=str(attacker))
                    return True
            return False

        g = self.lua.globals()
        g["game"] = self.lua.table_from({
            "log": api_log,
            "notify": api_notify,
            "reload": mgr.reload,
            "on": api_on,
            "register_block": api_register_block,
            "register_item": api_register_item,
            "get_block": api_get_block,
            "set_block": api_set_block,
            "get_state": api_get_state,
            "set_state": api_set_state,
            "damage_block": api_damage_block,
            "get_player": api_get_player,
            "set_player_pos": api_set_player_pos,
            "give_item": api_give_item,
            "spawn_item": api_spawn_item,
            "spawn_projectile": api_spawn_projectile,
            "get_entities": api_get_entities,
            "kill_entity": api_kill_entity,
            "set_entity_pos": api_set_entity_pos,
            "set_entity_vel": api_set_entity_vel,
            "play_sound": api_play_sound,
            "get_time": api_get_time,
            "set_time": api_set_time,
            "spawn_mob": api_spawn_mob,
            "damage_entity": api_damage_entity,
            "register_recipe": api_register_recipe,
            "clear_recipes": api_clear_recipes,
            "get_recipes": api_get_recipes,
        })

    def emit(self, event_name, payload=None):
        if self.lua is None:
            return False
        cbs = self.hooks.get(event_name)
        if not cbs:
            return False
        arg = self._to_lua(payload or {})
        handled = False
        for cb in cbs:
            try:
                res = cb(arg)
                if res is True:
                    handled = True
            except Exception as exc:
                print(f"[Lua ERROR] {event_name}: {exc}")
        return handled


_GLOBAL_LUA_MANAGER = None


def get_lua_manager():
    global _GLOBAL_LUA_MANAGER
    if _GLOBAL_LUA_MANAGER is None:
        _GLOBAL_LUA_MANAGER = LuaManager()
    return _GLOBAL_LUA_MANAGER