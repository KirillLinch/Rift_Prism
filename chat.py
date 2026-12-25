# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import time

from registry import ITEMS, ITEMS_BY_CODE, BLOCKS, ENTITY_TYPES, ENTITY_TYPES_BY_CODE
from lighting import format_time


class ChatManager:
    def __init__(self, engine):
        self.engine = engine
        self.is_open = False
        self.input_text = ""
        self.cmd_history = []
        self.hist_idx = -1
        self.messages = []

    def add_message(self, text, color=(235, 240, 248)):
        now = time.monotonic()
        for line in str(text).splitlines():
            self.messages.append((now, line, tuple(color)))
        if len(self.messages) > 60:
            self.messages = self.messages[-60:]
        if self.engine is not None:
            self.engine.hud_dirty = True

    def open(self, prefill=""):
        self.is_open = True
        self.input_text = str(prefill)
        self.hist_idx = -1
        if self.engine is not None:
            self.engine.hud_dirty = True

    def close(self):
        self.is_open = False
        self.input_text = ""
        self.hist_idx = -1
        if self.engine is not None:
            self.engine.hud_dirty = True

    def handle_char(self, ch):
        if not ch or ord(ch) < 32:
            return
        if len(self.input_text) < 180:
            self.input_text += ch
            self.engine.hud_dirty = True

    def backspace(self):
        if self.input_text:
            self.input_text = self.input_text[:-1]
            self.engine.hud_dirty = True

    def history_prev(self):
        if not self.cmd_history:
            return
        if self.hist_idx < 0:
            self.hist_idx = len(self.cmd_history) - 1
        elif self.hist_idx > 0:
            self.hist_idx -= 1
        self.input_text = self.cmd_history[self.hist_idx]
        self.engine.hud_dirty = True

    def history_next(self):
        if not self.cmd_history or self.hist_idx < 0:
            return
        if self.hist_idx < len(self.cmd_history) - 1:
            self.hist_idx += 1
            self.input_text = self.cmd_history[self.hist_idx]
        else:
            self.hist_idx = -1
            self.input_text = ""
        self.engine.hud_dirty = True

    def visible_messages(self, max_count=8):
        now = time.monotonic()
        if self.is_open:
            return self.messages[-12:]
        return [m for m in self.messages[-max_count:] if (now - m[0]) < 8.0]

    def submit(self):
        raw = self.input_text.strip()
        self.close()
        if not raw:
            return
        if not self.cmd_history or self.cmd_history[-1] != raw:
            self.cmd_history.append(raw)
        if raw.startswith("/"):
            self._run_command(raw[1:].strip())
        else:
            self.add_message(f"[Игрок]: {raw}", (235, 240, 248))

    def _run_command(self, cmdline):
        if not cmdline:
            return
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]
        e = self.engine

        if cmd in ("help", "?"):
            self.add_message("Команды: /gm <0|1|s|c>, /time <0..24|day|night|speed N>, /give <id|код> [N]", (144, 205, 244))
            self.add_message("/spawn <prism_wisp|stone_golem|void_stalker|peaceful|neutral|aggro> [N], /killmobs", (144, 205, 244))
            self.add_message("/tp <x> <y> [z], /hp <N>, /heal, /fly, /pos, /reload, /lua <код>, /clear", (144, 205, 244))
            return

        if cmd in ("gamemode", "gm"):
            if not args:
                self.add_message(f"Текущий режим: {e.game_mode} (укажите 0/survival или 1/creative)", (246, 173, 85))
                return
            val = args[0].lower()
            if val in ("0", "s", "survival", "выживание"):
                e.set_game_mode("survival")
                self.add_message("Режим игры: Выживание", (154, 230, 180))
            elif val in ("1", "c", "creative", "творчество"):
                e.set_game_mode("creative")
                self.add_message("Режим игры: Творчество", (154, 230, 180))
            else:
                self.add_message("Неизвестный режим. Используйте: survival (0) или creative (1)", (254, 178, 178))
            return

        if cmd == "time":
            if not args:
                self.add_message(f"Время: {format_time(e.time_of_day)} (скорость {e.day_speed:.2f})", (144, 205, 244))
                return
            sub = args[0].lower()
            presets = {"dawn": 6.0, "sunrise": 6.2, "day": 10.0, "noon": 12.0, "sunset": 18.0, "dusk": 18.3, "night": 22.5, "midnight": 0.0}
            if sub in presets:
                e.set_time(presets[sub])
                self.add_message(f"Время установлено: {format_time(e.time_of_day)}", (154, 230, 180))
            elif sub == "speed" and len(args) >= 2:
                try:
                    e.day_speed = max(0.0, min(5.0, float(args[1])))
                    self.add_message(f"Скорость времени: {e.day_speed:.2f}", (154, 230, 180))
                except ValueError:
                    self.add_message("Ошибка: /time speed <число>", (254, 178, 178))
            else:
                try:
                    e.set_time(float(sub))
                    self.add_message(f"Время установлено: {format_time(e.time_of_day)}", (154, 230, 180))
                except ValueError:
                    self.add_message("Использование: /time <0..24|day|night|sunset|speed N>", (254, 178, 178))
            return

        if cmd == "give":
            if not args:
                self.add_message("Использование: /give <id|код> [кол-во]", (254, 178, 178))
                return
            key = args[0]
            it = None
            try:
                it = ITEMS.get(int(key))
            except ValueError:
                it = ITEMS_BY_CODE.get(key)
            if it is None:
                self.add_message(f"Предмет '{key}' не найден", (254, 178, 178))
                return
            cnt = 1
            if len(args) >= 2:
                try:
                    cnt = max(1, min(999, int(args[1])))
                except ValueError:
                    cnt = 1
            rem = e.add_to_inventory(it.id, cnt)
            given = cnt - rem
            self.add_message(f"Выдано: {it.name} x{given}", (154, 230, 180))
            return

        if cmd == "spawn":
            if not args:
                self.add_message("Мобы: prism_wisp (peaceful), stone_golem (neutral), void_stalker (aggro)", (144, 205, 244))
                return
            aliases = {"peaceful": "prism_wisp", "neutral": "stone_golem", "aggro": "void_stalker", "aggressive": "void_stalker"}
            key = aliases.get(args[0].lower(), args[0])
            edef = None
            try:
                edef = ENTITY_TYPES.get(int(key))
            except ValueError:
                edef = ENTITY_TYPES_BY_CODE.get(key)
            if edef is None or edef.id < 3:
                self.add_message(f"Моб '{args[0]}' не найден", (254, 178, 178))
                return
            cnt = 1
            if len(args) >= 2:
                try:
                    cnt = max(1, min(20, int(args[1])))
                except ValueError:
                    cnt = 1
            fx, fy = math.cos(e.yaw), math.sin(e.yaw)
            for i in range(cnt):
                sx = e.x + fx * 4.0 + float(e._rng.uniform(-1.2, 1.2))
                sy = e.y + fy * 4.0 + float(e._rng.uniform(-1.2, 1.2))
                sz = e.world.ground_below(sx, sy, (e.z - e.eye_height) + 3.0)
                e.spawn_entity(edef.id, sx, sy, sz)
            self.add_message(f"Создано: {edef.name} x{cnt}", (154, 230, 180))
            return

        if cmd == "killmobs":
            from entities import MobEntity
            killed = 0
            for ent in e.entities:
                if isinstance(ent, MobEntity) and ent.alive:
                    ent.alive = False
                    killed += 1
            self.add_message(f"Удалено мобов: {killed}", (154, 230, 180))
            return

        if cmd == "tp":
            if len(args) < 2:
                self.add_message("Использование: /tp <x> <y> [z]", (254, 178, 178))
                return
            try:
                tx, ty = float(args[0]), float(args[1])
                e.x, e.y = tx, ty
                e.world.update(e.x, e.y)
                if len(args) >= 3:
                    e.z = float(args[2]) + e.eye_height
                else:
                    e.z = e.world.height(e.x, e.y) + e.eye_height
                e.vx = e.vy = e.vz = 0.0
                e._lights_dirty = True
                self.add_message(f"Телепорт: X={e.x:.1f} Y={e.y:.1f} Z={e.z - e.eye_height:.1f}", (154, 230, 180))
            except ValueError:
                self.add_message("Ошибка координат: /tp <x> <y> [z]", (254, 178, 178))
            return

        if cmd == "heal":
            e.hp = e.max_hp
            e.hud_dirty = True
            self.add_message(f"Здоровье восстановлено: {e.hp:.1f}/{e.max_hp:.0f}", (154, 230, 180))
            return

        if cmd == "hp":
            if not args:
                self.add_message(f"HP: {e.hp:.1f}/{e.max_hp:.0f}", (144, 205, 244))
                return
            try:
                val = float(args[0])
                e.hp = max(0.0, min(e.max_hp, val))
                e.hud_dirty = True
                if e.hp <= 0.0:
                    e.respawn("команда /hp 0")
                else:
                    self.add_message(f"HP: {e.hp:.1f}/{e.max_hp:.0f}", (154, 230, 180))
            except ValueError:
                self.add_message("Использование: /hp <число>", (254, 178, 178))
            return

        if cmd == "fly":
            e.fly = not e.fly
            e.hud_dirty = True
            self.add_message(f"Полёт: {'ВКЛ' if e.fly else 'ВЫКЛ'}", (154, 230, 180))
            return

        if cmd == "pos":
            gx, gy = int(e.x), int(e.y)
            bid = e.world.get_block_id(gx, gy)
            bn = BLOCKS[bid].name if bid in BLOCKS else "?"
            self.add_message(f"X={e.x:.2f} Y={e.y:.2f} Z={e.z - e.eye_height:.2f} | Блок: {bn}", (144, 205, 244))
            return

        if cmd == "reload":
            e.reload_lua()
            self.add_message("Lua перезагружен", (154, 230, 180))
            return

        if cmd == "lua":
            code = cmdline[3:].strip()
            if not code or e.lua.lua is None:
                self.add_message("Lua недоступен или пустой код", (254, 178, 178))
                return
            try:
                res = e.lua.lua.execute(code)
                self.add_message(f"[Lua] {res if res is not None else 'OK'}", (154, 230, 180))
            except Exception as exc:
                self.add_message(f"[Lua ERR] {exc}", (254, 178, 178))
            return

        if cmd == "clear":
            self.messages.clear()
            e.hud_dirty = True
            return

        self.add_message(f"Неизвестная команда: /{cmd}. Напишите /help", (254, 178, 178))