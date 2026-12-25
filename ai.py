# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math


class AIModule:
    ai_kind = "base"

    def __init__(self, wander_speed=2.2, chase_speed=4.2, detect_range=16.0,
                 attack_range=1.55, attack_damage=2.0, attack_cooldown=1.1):
        self.wander_speed = float(wander_speed)
        self.chase_speed = float(chase_speed)
        self.detect_range = float(detect_range)
        self.attack_range = float(attack_range)
        self.attack_damage = float(attack_damage)
        self.attack_cooldown = float(attack_cooldown)
        self._atk_timer = 0.0
        self._wander_timer = 0.0
        self._pause_timer = 0.0
        self._dir_x = 0.0
        self._dir_y = 0.0

    def on_damaged(self, mob, engine, attacker="player", amount=0.0):
        pass

    def update(self, mob, engine, dt):
        self._atk_timer = max(0.0, self._atk_timer - dt)

    def _step_wander(self, mob, engine, dt):
        if self._pause_timer > 0.0:
            self._pause_timer -= dt
            mob.move_3d(engine, dt, 0.0, 0.0, 0.0)
            return
        self._wander_timer -= dt
        if self._wander_timer <= 0.0:
            if float(engine._rng.random()) < 0.35:
                self._pause_timer = float(engine._rng.uniform(0.8, 2.4))
                self._dir_x = self._dir_y = 0.0
                self._wander_timer = float(engine._rng.uniform(1.5, 3.5))
                return
            ang = float(engine._rng.uniform(0.0, math.tau))
            self._dir_x, self._dir_y = math.cos(ang), math.sin(ang)
            self._wander_timer = float(engine._rng.uniform(1.8, 4.2))
        moved = mob.move_3d(engine, dt, self._dir_x, self._dir_y, self.wander_speed)
        if not moved:
            self._wander_timer = 0.0

    def _step_flee(self, mob, engine, dt, threat_x, threat_y, speed):
        dx = mob.x - threat_x
        dy = mob.y - threat_y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            ang = float(engine._rng.uniform(0.0, math.tau))
            dx, dy = math.cos(ang), math.sin(ang)
        else:
            dx /= dist
            dy /= dist
        mob.move_3d(engine, dt, dx, dy, speed)

    def _step_chase_and_attack(self, mob, engine, dt):
        if engine.game_mode == "creative":
            self._step_wander(mob, engine, dt)
            return False
        feet_p = engine.z - engine.eye_height
        dx = engine.x - mob.x
        dy = engine.y - mob.y
        dz = feet_p - mob.z
        dxy = math.hypot(dx, dy)
        d3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dxy > 0.35:
            mob.move_3d(engine, dt, dx / dxy, dy / dxy, self.chase_speed)
        else:
            mob.move_3d(engine, dt, 0.0, 0.0, 0.0)

        if d3d <= self.attack_range and self._atk_timer <= 0.0:
            self._atk_timer = self.attack_cooldown
            engine.damage_player(self.attack_damage, reason=mob.display_name)
            return True
        return False


class PeacefulAI(AIModule):
    ai_kind = "peaceful"

    def __init__(self, **kw):
        super().__init__(wander_speed=kw.pop("wander_speed", 2.0), chase_speed=kw.pop("chase_speed", 4.6), **kw)
        self.flee_timer = 0.0
        self.threat_x = 0.0
        self.threat_y = 0.0

    def on_damaged(self, mob, engine, attacker="player", amount=0.0):
        self.flee_timer = 5.0
        if attacker == "player":
            self.threat_x, self.threat_y = engine.x, engine.y
        else:
            self.threat_x, self.threat_y = mob.x + float(engine._rng.uniform(-1.0, 1.0)), mob.y + float(engine._rng.uniform(-1.0, 1.0))

    def update(self, mob, engine, dt):
        super().update(mob, engine, dt)
        if self.flee_timer > 0.0:
            self.flee_timer = max(0.0, self.flee_timer - dt)
            tx = engine.x if math.hypot(engine.x - mob.x, engine.y - mob.y) < 12.0 else self.threat_x
            ty = engine.y if math.hypot(engine.x - mob.x, engine.y - mob.y) < 12.0 else self.threat_y
            self._step_flee(mob, engine, dt, tx, ty, self.chase_speed)
        else:
            self._step_wander(mob, engine, dt)


class NeutralAI(AIModule):
    ai_kind = "neutral"

    def __init__(self, **kw):
        super().__init__(
            wander_speed=kw.pop("wander_speed", 1.8),
            chase_speed=kw.pop("chase_speed", 4.3),
            detect_range=kw.pop("detect_range", 20.0),
            attack_range=kw.pop("attack_range", 1.65),
            attack_damage=kw.pop("attack_damage", 2.0),
            attack_cooldown=kw.pop("attack_cooldown", 1.15),
        )
        self.aggro_timer = 0.0

    def on_damaged(self, mob, engine, attacker="player", amount=0.0):
        if attacker == "player" and engine.game_mode != "creative":
            self.aggro_timer = 20.0

    def update(self, mob, engine, dt):
        super().update(mob, engine, dt)
        if self.aggro_timer > 0.0:
            self.aggro_timer = max(0.0, self.aggro_timer - dt)
            dist = math.hypot(engine.x - mob.x, engine.y - mob.y)
            if dist <= self.detect_range and engine.game_mode != "creative":
                self._step_chase_and_attack(mob, engine, dt)
                return
            self.aggro_timer = 0.0
        self._step_wander(mob, engine, dt)


class AggressiveAI(AIModule):
    ai_kind = "aggressive"

    def __init__(self, **kw):
        super().__init__(
            wander_speed=kw.pop("wander_speed", 2.1),
            chase_speed=kw.pop("chase_speed", 4.8),
            detect_range=kw.pop("detect_range", 16.0),
            attack_range=kw.pop("attack_range", 1.55),
            attack_damage=kw.pop("attack_damage", 3.0),
            attack_cooldown=kw.pop("attack_cooldown", 0.95),
        )

    def update(self, mob, engine, dt):
        super().update(mob, engine, dt)
        dist = math.hypot(engine.x - mob.x, engine.y - mob.y)
        if engine.game_mode != "creative" and dist <= self.detect_range:
            self._step_chase_and_attack(mob, engine, dt)
        else:
            self._step_wander(mob, engine, dt)


AI_TYPES = {
    "peaceful": PeacefulAI,
    "neutral": NeutralAI,
    "aggressive": AggressiveAI,
}


def create_ai(kind, **kwargs):
    cls = AI_TYPES.get(str(kind).lower(), PeacefulAI)
    return cls(**kwargs)