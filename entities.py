# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import numpy as np

from config import GRAPHICS_SETTINGS
from registry import ITEMS, register_entity
from ai import create_ai


PICKUP_RADIUS_3D = 0.72
PICKUP_MAGNET_RADIUS_XY = 1.15


class Entity:
    entity_type_id = 0

    def __init__(self, x, y, z, vx=0.0, vy=0.0, vz=0.0, yaw=0.0, **data):
        self.uid = 0
        self.x, self.y, self.z = float(x), float(y), float(z)
        self.vx, self.vy, self.vz = float(vx), float(vy), float(vz)
        self.yaw = float(yaw)
        self.age = 0.0
        self.alive = True
        self.data = dict(data)

    def update(self, engine, dt):
        self.age += dt

    def render(self, engine, frame, depth_flat, ex, ey, ez, fwd, right, up, focal, vw, vh, max_dist):
        pass

    def to_gpu_primitive(self, ox, oy):
        return None

    def gpu_tile(self, engine):
        return -1

    def get_top_color(self, fallback=(255, 255, 255)):
        return fallback

    def to_save_dict(self):
        return None

    @classmethod
    def from_save_dict(cls, data, rng=None):
        return None


class DroppedItemEntity(Entity):
    entity_type_id = 1

    def __init__(self, x, y, z, item_id, count=1, rng=None, pickup_cooldown=0.55, **kw):
        r = rng if rng is not None else np.random
        super().__init__(
            x, y, z,
            vx=float(r.uniform(-1.2, 1.2)),
            vy=float(r.uniform(-1.2, 1.2)),
            vz=3.5,
            yaw=float(r.uniform(0.0, math.tau)),
            **kw,
        )
        self.item_id = int(item_id)
        self.count = int(count)
        self.pickup_cooldown = float(pickup_cooldown)

    def update(self, engine, dt):
        self.age += dt
        self.yaw += 2.6 * dt
        if self.pickup_cooldown > 0.0:
            self.pickup_cooldown = max(0.0, self.pickup_cooldown - dt)

        tz = (engine.z - engine.eye_height) + 0.45
        dx, dy, dz = engine.x - self.x, engine.y - self.y, tz - self.z
        dxy = math.hypot(dx, dy)
        d3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        can_pickup = self.pickup_cooldown <= 0.0 and self.age > 0.35
        if can_pickup and d3d < PICKUP_RADIUS_3D:
            rem = engine.add_to_inventory(self.item_id, self.count)
            if rem < self.count:
                engine.play_sound("pickup", (self.x, self.y, self.z), volume=0.65)
            if rem <= 0:
                self.alive = False
                return
            self.count = rem

        if can_pickup and dxy < PICKUP_MAGNET_RADIUS_XY and abs(dz) < 1.1:
            inv = 5.5 / max(0.15, d3d) * dt
            self.x += dx * inv
            self.y += dy * inv
            self.z += dz * inv
        else:
            self.vz -= 12.0 * dt
            nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
            if engine.world.min_x < nx < engine.world.max_x and not engine.world.is_point_solid(nx, self.y, self.z):
                self.x = nx
            if engine.world.min_y < ny < engine.world.max_y and not engine.world.is_point_solid(self.x, ny, self.z):
                self.y = ny
            self.z += self.vz * dt
            g = engine.world.ground_below(self.x, self.y, self.z + 0.2) + 0.16
            if self.z <= g:
                self.z, self.vz = g, 0.0
                self.vx *= 0.75
                self.vy *= 0.75

        if self.age >= 90.0:
            self.alive = False

    def render(self, engine, frame, depth_flat, ex, ey, ez, fwd, right, up, focal, vw, vh, max_dist):
        if GRAPHICS_SETTINGS["cull_tiny"] and math.sqrt((self.x - ex) ** 2 + (self.y - ey) ** 2 + (self.z - ez) ** 2) > 22.0:
            return
        it = ITEMS.get(self.item_id)
        col = it.color if it is not None else (220, 220, 220)
        bob = math.sin(self.age * 4.5) * 0.06
        tile = self.gpu_tile(engine)
        tex_img = engine.tex_lib.tile_image(tile) if tile >= 0 else None
        engine._draw_cube_into_frame(frame, depth_flat, self.x, self.y, self.z + bob, self.yaw, 0.14, 0.14, col, ex, ey, ez, fwd, right, up, focal, vw, vh, False, tex_img=tex_img)

    def gpu_tile(self, engine):
        it = ITEMS.get(self.item_id)
        if it is None:
            return -1
        return engine.tex_lib.item_tile(self.item_id, it.code, it.color)

    def to_gpu_primitive(self, ox, oy):
        it = ITEMS.get(self.item_id)
        col = it.color if it is not None else (220, 220, 220)
        bob = math.sin(self.age * 4.5) * 0.06
        return (
            "cube",
            (self.x - ox, self.y - oy, self.z + bob, self.yaw),
            (0.14, 0.14, 0.0, 0.0),
            (col[0] / 255.0, col[1] / 255.0, col[2] / 255.0, 1.0),
        )

    def get_top_color(self, fallback=(255, 255, 255)):
        it = ITEMS.get(self.item_id)
        return it.color if it is not None else fallback

    def to_save_dict(self):
        return {
            "type": "dropped_item",
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "vz": float(self.vz),
            "yaw": float(self.yaw),
            "age": float(self.age),
            "pickup_cooldown": float(self.pickup_cooldown),
            "item_id": int(self.item_id),
            "count": int(self.count),
        }

    @classmethod
    def from_save_dict(cls, data, rng=None):
        ent = cls(
            float(data.get("x", 0.0)),
            float(data.get("y", 0.0)),
            float(data.get("z", 0.0)),
            item_id=int(data.get("item_id", 1)),
            count=int(data.get("count", 1)),
            rng=rng,
            pickup_cooldown=float(data.get("pickup_cooldown", 0.0)),
        )
        ent.vx = float(data.get("vx", 0.0))
        ent.vy = float(data.get("vy", 0.0))
        ent.vz = float(data.get("vz", 0.0))
        ent.yaw = float(data.get("yaw", 0.0))
        ent.age = float(data.get("age", 0.0))
        return ent


class ProjectileEntity(Entity):
    entity_type_id = 2

    def __init__(self, x, y, z, vx, vy, vz, **kw):
        super().__init__(x, y, z, vx, vy, vz, **kw)
        self.bounces = 1
        self.can_damage = True

    def update(self, engine, dt):
        self.age += dt
        self.vz -= 4.5 * dt
        spd = math.hypot(self.vx, self.vy, self.vz)
        steps = max(1, min(14, int(math.ceil(spd * dt / 0.12))))
        sub_dt = dt / steps
        lt = engine.world.layer_thickness

        mobs = [e for e in engine.entities if e.alive and isinstance(e, MobEntity)]

        for _ in range(steps):
            ox, oy, oz = self.x, self.y, self.z
            nx, ny, nz = ox + self.vx * sub_dt, oy + self.vy * sub_dt, oz + self.vz * sub_dt

            for m in mobs:
                if not m.alive:
                    continue
                if abs(nx - m.x) <= (m.radius + 0.18) and abs(ny - m.y) <= (m.radius + 0.18):
                    if (m.z - 0.15) <= nz <= (m.z + m.half_h * 2.0 + 0.15):
                        m.take_damage(engine, 4.0, attacker="player", knockback=(self.vx, self.vy))
                        self.alive = False
                        return

            gx, gy = int(math.floor(nx)), int(math.floor(ny))
            gz = int(math.floor(nz / lt))
            if not engine.world.in_bounds(gx, gy) or nz < -2.0 or nz > engine.world.MAX_Z * lt + 20.0:
                self.alive = False
                return

            if engine.world.is_point_solid(nx, ny, nz):
                if self.can_damage and 0 <= gz < engine.world.MAX_Z:
                    drop_item_id = engine.damage_block(gx, gy, gz, 0.05)
                    if drop_item_id is None:
                        engine.play_sound("hit", (nx, ny, nz), volume=0.6)
                    engine.hit_cell, engine.hit_timer, self.can_damage = (gx, gy, gz), 1.0, False
                    if drop_item_id:
                        engine.spawn_entity("dropped_item", gx + 0.5, gy + 0.5, nz + 0.25, item_id=drop_item_id, count=1, rng=engine._rng)

                if not engine.world.is_point_solid(ox, ny, nz):
                    nx_n, ny_n, nz_n = (-1.0 if nx > ox else 1.0), 0.0, 0.0
                elif not engine.world.is_point_solid(nx, oy, nz):
                    nx_n, ny_n, nz_n = 0.0, (-1.0 if ny > oy else 1.0), 0.0
                else:
                    nx_n, ny_n, nz_n = 0.0, 0.0, (1.0 if nz < oz else -1.0)

                vn = self.vx * nx_n + self.vy * ny_n + self.vz * nz_n
                cos_inc = abs(vn) / max(1e-5, math.hypot(self.vx, self.vy, self.vz))
                if self.bounces > 0 and cos_inc <= 0.42:
                    self.vx = (self.vx - 1.12 * vn * nx_n) * 0.55
                    self.vy = (self.vy - 1.12 * vn * ny_n) * 0.55
                    self.vz = (self.vz - 1.12 * vn * nz_n) * 0.40
                    self.x, self.y, self.z = ox, oy, oz
                    self.bounces = 0
                else:
                    self.alive = False
                return
            self.x, self.y, self.z = nx, ny, nz

        if math.hypot(self.vx, self.vy, self.vz) <= 2.5 or self.age > 8.0:
            self.alive = False

    def render(self, engine, frame, depth_flat, ex, ey, ez, fwd, right, up, focal, vw, vh, max_dist):
        vx, vy, vz = self.x - ex, self.y - ey, self.z - ez
        te = math.sqrt(vx * vx + vy * vy + vz * vz)
        if GRAPHICS_SETTINGS["cull_tiny"] and te > 28.0:
            return
        zc = vx * fwd[0] + vy * fwd[1] + vz * fwd[2]
        if zc <= 0.25 or zc > max_dist:
            return
        sx = int(vw * 0.5 + (vx * right[0] + vy * right[1] + vz * right[2]) / zc * focal)
        sy = int(vh * 0.5 - (vx * up[0] + vy * up[1] + vz * up[2]) / zc * focal)
        rad = max(1, min(4, int(0.18 * focal / zc)))
        x0, x1, y0, y1 = max(0, sx - rad), min(vw, sx + rad + 1), max(0, sy - rad), min(vh, sy + rad + 1)
        if x1 > x0 and y1 > y0:
            sub_d = depth_flat.reshape(vh, vw)[y0:y1, x0:x1]
            mask = te < sub_d
            if mask.any():
                frame[y0:y1, x0:x1][mask] = (255, 110, 60)
                sub_d[mask] = te

    def to_gpu_primitive(self, ox, oy):
        return ("proj", (self.x - ox, self.y - oy, self.z, 0.14))


class MobEntity(Entity):
    mob_code = "mob"
    display_name = "Моб"
    ai_kind = "peaceful"
    base_hp = 12.0
    radius = 0.34
    half_h = 0.42
    color = (120, 220, 180)
    wander_speed = 2.0
    chase_speed = 4.4
    attack_damage = 2.0
    drop_item_id = 101

    def __init__(self, x, y, z, hp=None, ai_kind=None, **kw):
        super().__init__(x, y, z, **kw)
        self.max_hp = float(self.base_hp)
        self.hp = float(hp) if hp is not None else self.max_hp
        self.on_ground = True
        self.hit_flash = 0.0
        kind = ai_kind or self.ai_kind
        self.ai = create_ai(
            kind,
            wander_speed=self.wander_speed,
            chase_speed=self.chase_speed,
            attack_damage=self.attack_damage,
        )

    def _can_stand(self, world, nx, ny, feet_z):
        if not (world.min_x < nx < world.max_x and world.min_y < ny < world.max_y):
            return False
        step_h = 0.55 * world.layer_thickness
        top_h = self.half_h * 2.0
        r = self.radius
        for ox, oy in ((0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
            if world.column_overlaps(nx + ox, ny + oy, feet_z + step_h, feet_z + top_h):
                return False
        return True

    def move_3d(self, engine, dt, dx, dy, speed):
        w = engine.world
        moved = False
        if speed > 0.0 and (dx != 0.0 or dy != 0.0):
            self.yaw = math.atan2(dy, dx)
            nx = self.x + dx * speed * dt
            ny = self.y + dy * speed * dt
            if self._can_stand(w, nx, self.y, self.z):
                self.x = nx
                moved = True
            if self._can_stand(w, self.x, ny, self.z):
                self.y = ny
                moved = True
            if not moved and self.on_ground:
                self.vz = 7.4 * math.sqrt(w.layer_thickness)
                self.on_ground = False

        if abs(self.vx) > 0.05 or abs(self.vy) > 0.05:
            kx = self.x + self.vx * dt
            ky = self.y + self.vy * dt
            if self._can_stand(w, kx, self.y, self.z):
                self.x = kx
            if self._can_stand(w, self.x, ky, self.z):
                self.y = ky
            damp = 0.80 ** (dt * 60.0)
            self.vx *= damp
            self.vy *= damp
        else:
            self.vx = self.vy = 0.0

        fluid_m = w.get_fluid_at(self.x, self.y, self.z + 0.25) if hasattr(w, 'get_fluid_at') else None
        if fluid_m is not None:
            from fluids import get_fluid
            fdef_m = get_fluid(fluid_m[0])
            if fdef_m is not None and fdef_m.damage_per_sec > 0.0 and self.hit_flash <= 0.0:
                self.take_damage(engine, max(1.0, fdef_m.damage_per_sec * 0.45), attacker=fdef_m.name)
            self.vz += (1.8 - self.vz) * min(1.0, 3.0 * dt) if moved else max(-1.8, self.vz - 4.5 * dt) - self.vz
            self.vz = max(-2.2, min(3.4, self.vz))
        else:
            self.vz -= 26.0 * dt
        nz = self.z + self.vz * dt
        step_h = 0.55 * w.layer_thickness
        g = max(
            w.ground_below(self.x + ox, self.y + oy, max(self.z, nz) + step_h)
            for ox, oy in ((0.0, 0.0), (self.radius * 0.7, 0.0), (-self.radius * 0.7, 0.0), (0.0, self.radius * 0.7), (0.0, -self.radius * 0.7))
        )
        if self.vz <= 0.0 and nz <= g + 0.02 and (g - self.z) <= step_h:
            self.z = g
            self.vz = 0.0
            self.on_ground = True
        else:
            self.z = nz
            self.on_ground = False
        return moved

    def take_damage(self, engine, amount, attacker="player", knockback=None):
        self.hp -= float(amount)
        self.hit_flash = 0.22
        if knockback is not None:
            kx, ky = float(knockback[0]), float(knockback[1])
            mag = math.hypot(kx, ky)
            if mag > 1e-4:
                self.vx += (kx / mag) * 4.8
                self.vy += (ky / mag) * 4.8
                if self.on_ground:
                    self.vz = 4.2
                    self.on_ground = False
        engine.play_sound("hurt", (self.x, self.y, self.z + self.half_h), volume=0.65)
        self.ai.on_damaged(self, engine, attacker=attacker, amount=amount)
        if self.hp <= 0.0:
            self.alive = False
            engine.play_sound("break", (self.x, self.y, self.z + self.half_h), volume=0.75)
            if self.drop_item_id:
                engine.spawn_entity("dropped_item", self.x, self.y, self.z + 0.4, item_id=self.drop_item_id, count=1, rng=engine._rng)

    def update(self, engine, dt):
        self.age += dt
        if self.hit_flash > 0.0:
            self.hit_flash = max(0.0, self.hit_flash - dt)
        self.ai.update(self, engine, dt)
        if math.hypot(self.x - engine.x, self.y - engine.y) > 120.0:
            self.alive = False

    def render(self, engine, frame, depth_flat, ex, ey, ez, fwd, right, up, focal, vw, vh, max_dist):
        col = (245, 75, 75) if self.hit_flash > 0.0 else self.color
        tile = -1 if self.hit_flash > 0.0 else self.gpu_tile(engine)
        tex_img = engine.tex_lib.tile_image(tile) if tile >= 0 else None
        engine._draw_cube_into_frame(
            frame, depth_flat, self.x, self.y, self.z + self.half_h,
            self.yaw, self.radius, self.half_h, col, ex, ey, ez, fwd, right, up, focal, vw, vh, False, tex_img=tex_img
        )

    def gpu_tile(self, engine):
        if self.hit_flash > 0.0:
            return -1
        return engine.tex_lib.mesh_tile(self.mob_code, self.color)

    def to_gpu_primitive(self, ox, oy):
        col = (1.0, 0.28, 0.28, 1.0) if self.hit_flash > 0.0 else (self.color[0] / 255.0, self.color[1] / 255.0, self.color[2] / 255.0, 1.0)
        return (
            "cube",
            (self.x - ox, self.y - oy, self.z + self.half_h, self.yaw),
            (self.radius, self.half_h, 0.0, 0.0),
            col,
        )

    def get_top_color(self, fallback=(255, 255, 255)):
        return self.color

    def to_save_dict(self):
        return {
            "type": self.mob_code,
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "vz": float(self.vz),
            "yaw": float(self.yaw),
            "hp": float(self.hp),
            "age": float(self.age),
        }

    @classmethod
    def from_save_dict(cls, data, rng=None):
        ent = cls(
            float(data.get("x", 0.0)),
            float(data.get("y", 0.0)),
            float(data.get("z", 0.0)),
            hp=float(data.get("hp", cls.base_hp)),
        )
        ent.vx = float(data.get("vx", 0.0))
        ent.vy = float(data.get("vy", 0.0))
        ent.vz = float(data.get("vz", 0.0))
        ent.yaw = float(data.get("yaw", 0.0))
        ent.age = float(data.get("age", 0.0))
        return ent


class PrismWispMob(MobEntity):
    entity_type_id = 3
    mob_code = "prism_wisp"
    display_name = "Мирный дух"
    ai_kind = "peaceful"
    base_hp = 10.0
    radius = 0.28
    half_h = 0.32
    color = (110, 235, 175)
    wander_speed = 2.2
    chase_speed = 5.0
    drop_item_id = 101


class StoneGolemMob(MobEntity):
    entity_type_id = 4
    mob_code = "stone_golem"
    display_name = "Каменный страж"
    ai_kind = "neutral"
    base_hp = 18.0
    radius = 0.38
    half_h = 0.52
    color = (225, 175, 95)
    wander_speed = 1.7
    chase_speed = 4.2
    attack_damage = 2.0
    drop_item_id = 4


class VoidStalkerMob(MobEntity):
    entity_type_id = 5
    mob_code = "void_stalker"
    display_name = "Сумрачный охотник"
    ai_kind = "aggressive"
    base_hp = 16.0
    radius = 0.33
    half_h = 0.45
    color = (225, 70, 95)
    wander_speed = 2.3
    chase_speed = 4.9
    attack_damage = 3.0
    drop_item_id = 101


register_entity(1, "dropped_item", "Выпавший предмет", DroppedItemEntity, radius=0.14, height=0.28, color=(200, 180, 120))
register_entity(2, "projectile", "Снаряд", ProjectileEntity, radius=0.15, height=0.15, color=(255, 110, 60))
register_entity(3, "prism_wisp", "Мирный дух", PrismWispMob, radius=0.28, height=0.64, color=(110, 235, 175))
register_entity(4, "stone_golem", "Каменный страж", StoneGolemMob, radius=0.38, height=1.04, color=(225, 175, 95))
register_entity(5, "void_stalker", "Сумрачный охотник", VoidStalkerMob, radius=0.33, height=0.90, color=(225, 70, 95))