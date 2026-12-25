# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

"""
Система жидкостей: растекание, сложение потоков, рождение источников, осушение, реакции и урон.
Внутренняя шкала уровней использует двойной шаг (max_lvl = spread_distance * 2):
- одиночный поток теряет +2 за блок (прежняя дальность 6 для воды и 3 для лавы);
- при слиянии двух потоков теряется только +1 (реальный прирост дальности без осцилляций);
- 2+ источника (или 3+ сильных потока <= 4) у воды рождают новый источник (state = 0).
"""

import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from registry import BLOCKS, register_block


@dataclass
class FluidDef:
    block_id: int
    code: str
    name: str
    top_color: Tuple[int, int, int]
    side_color: Tuple[int, int, int]
    opacity: float = 0.72
    tick_interval: float = 0.22
    spread_distance: int = 6
    viscosity: float = 1.0
    emit_light: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    emit_radius: float = 0.0
    damage_per_sec: float = 0.0
    can_form_source: bool = False
    reacts_with: Optional[Dict[int, int]] = None

    @property
    def max_level(self) -> int:
        return self.spread_distance * 2


FLUIDS: Dict[int, FluidDef] = {}
FLUIDS_BY_CODE: Dict[str, FluidDef] = {}


def register_fluid(
    block_id: int,
    code: str,
    name: str,
    top_color: Tuple[int, int, int],
    side_color: Optional[Tuple[int, int, int]] = None,
    opacity: float = 0.72,
    tick_interval: float = 0.22,
    spread_distance: int = 6,
    viscosity: float = 1.0,
    emit_light: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    emit_radius: float = 0.0,
    damage_per_sec: float = 0.0,
    can_form_source: bool = False,
    reacts_with: Optional[Dict[int, int]] = None,
) -> FluidDef:
    sc = side_color if side_color is not None else tuple(int(c * 0.85) for c in top_color)
    fdef = FluidDef(
        block_id=int(block_id),
        code=code,
        name=name,
        top_color=tuple(top_color),
        side_color=tuple(sc),
        opacity=float(max(0.0, min(1.0, opacity))),
        tick_interval=float(max(0.05, tick_interval)),
        spread_distance=int(max(1, min(15, spread_distance))),
        viscosity=float(max(0.1, viscosity)),
        emit_light=tuple(float(v) for v in emit_light),
        emit_radius=float(emit_radius),
        damage_per_sec=float(damage_per_sec),
        can_form_source=bool(can_form_source),
        reacts_with=dict(reacts_with) if reacts_with else {},
    )
    FLUIDS[fdef.block_id] = fdef
    FLUIDS_BY_CODE[fdef.code] = fdef
    register_block(
        fdef.block_id,
        fdef.code,
        fdef.name,
        fdef.top_color,
        fdef.side_color,
        hp=0.5,
        drop_item_id=fdef.block_id,
        solid=False,
        auto_item=True,
        max_states=fdef.max_level + 1,
        emit_light=fdef.emit_light,
        emit_radius=fdef.emit_radius,
        opacity=fdef.opacity,
        is_fluid=True,
    )
    return fdef


def is_fluid(block_id: int) -> bool:
    return int(block_id) in FLUIDS


def get_fluid(block_id: int) -> Optional[FluidDef]:
    return FLUIDS.get(int(block_id))


def _is_supported_below(world, x: int, y: int, z: int, bid: int) -> bool:
    if z <= 0:
        return True
    below_bid = int(world.get_block_id(x, y, wz=z - 1))
    if below_bid == bid:
        return int(world.get_block_state(x, y, wz=z - 1)) == 0
    bdef = BLOCKS.get(below_bid)
    return bdef is not None and bdef.solid


def _compute_level(world, x: int, y: int, z: int, bid: int, fdef: FluidDef) -> int:
    max_z = int(getattr(world, "MAX_Z", 32))
    max_lvl = fdef.max_level
    horiz: List[int] = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if not world.in_bounds(nx, ny):
            continue
        if int(world.get_block_id(nx, ny, wz=z)) == bid:
            horiz.append(int(world.get_block_state(nx, ny, wz=z)))
    horiz.sort()

    supported_below = _is_supported_below(world, x, y, z, bid)

    # 1) Рождение нового источника (для воды) при встрече 2+ источников или 3+ сильных потоков
    if fdef.can_form_source and supported_below:
        sources_n = sum(1 for nl in horiz if nl == 0)
        if sources_n >= 2:
            return 0
        if len(horiz) >= 3 and horiz[2] <= 4:
            return 0

    # 2) Падающий поток (питается сверху)
    if z + 1 < max_z and int(world.get_block_id(x, y, wz=z + 1)) == bid:
        return 1

    # 3) Горизонтальное питание: 2+ сходящихся потока дают шаг +1 вместо +2
    if horiz:
        s1 = horiz[0]
        if len(horiz) >= 2 and horiz[1] <= s1 + 2:
            return s1 + 1
        return s1 + 2

    return max_lvl + 1


def _can_air_receive_flow(world, x: int, y: int, z: int, bid: int, fdef: FluidDef) -> bool:
    """Проверяет, может ли соседняя пустая клетка принять поток (включая слияние двух слабых потоков)."""
    return _compute_level(world, x, y, z, bid, fdef) <= fdef.max_level


def step_fluids(
    world,
    active_cells,
    dt: float,
    timers: Dict[int, float],
    max_cells_per_tick: int = 128,
) -> Tuple[Set[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    for bid in FLUIDS:
        timers[bid] = timers.get(bid, 0.0) + dt

    max_z = int(getattr(world, "MAX_Z", 32))
    pending: List[Tuple[int, int, int]] = list(active_cells)
    next_active: Set[Tuple[int, int, int]] = set()
    reactions: List[Tuple[int, int, int]] = []

    def wake_neighbors(cx: int, cy: int, cz: int):
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if world.in_bounds(nx, ny) and 0 <= nz < max_z:
                if int(world.get_block_id(nx, ny, wz=nz)) in FLUIDS:
                    next_active.add((nx, ny, nz))

    processed = 0
    for idx, (x, y, z) in enumerate(pending):
        if processed >= max_cells_per_tick:
            next_active.update(pending[idx:])
            break
        if not world.in_bounds(x, y) or z < 0 or z >= max_z:
            continue
        bid = int(world.get_block_id(x, y, wz=z))
        fdef = FLUIDS.get(bid)
        if fdef is None:
            continue
        if timers.get(bid, 0.0) < fdef.tick_interval:
            next_active.add((x, y, z))
            continue

        processed += 1
        max_lvl = fdef.max_level
        level = int(world.get_block_state(x, y, wz=z))

        # 1) Реакции контакта (вода + лава -> камень / сланец)
        reacted = False
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1), (0, 0, 1)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if not world.in_bounds(nx, ny) or nz < 0 or nz >= max_z:
                continue
            nb = int(world.get_block_id(nx, ny, wz=nz))
            if nb in fdef.reacts_with:
                target_bid = fdef.reacts_with[nb]
                if level > 0:
                    world.set_block(x, y, target_bid, wz=z, state=0)
                    reactions.append((x, y, z))
                    wake_neighbors(x, y, z)
                else:
                    world.set_block(nx, ny, target_bid, wz=nz, state=0)
                    reactions.append((nx, ny, nz))
                    wake_neighbors(nx, ny, nz)
                    next_active.add((x, y, z))
                reacted = True
                break
        if reacted:
            continue

        # 2) Пересчёт уровня для текущих потоков (сложение, рождение источника или осушение)
        if level > 0:
            desired = _compute_level(world, x, y, z, bid, fdef)
            if desired > max_lvl:
                world.set_block(x, y, 0, wz=z, state=0)
                wake_neighbors(x, y, z)
                continue
            if desired != level:
                world.set_block(x, y, bid, wz=z, state=desired)
                level = desired
                wake_neighbors(x, y, z)

        # 3) Падение вниз
        can_spread_side = True
        if z > 0:
            below = int(world.get_block_id(x, y, wz=z - 1))
            if below == 0:
                world.set_block(x, y, bid, wz=z - 1, state=1)
                next_active.add((x, y, z - 1))
                next_active.add((x, y, z))
                can_spread_side = (level == 0)
            elif below in fdef.reacts_with:
                world.set_block(x, y, fdef.reacts_with[below], wz=z - 1, state=0)
                reactions.append((x, y, z - 1))
                wake_neighbors(x, y, z - 1)
                can_spread_side = True
            elif below == bid:
                below_lvl = int(world.get_block_state(x, y, wz=z - 1))
                if below_lvl > 1:
                    world.set_block(x, y, bid, wz=z - 1, state=1)
                    next_active.add((x, y, z - 1))
                can_spread_side = (level == 0) or (below_lvl == 0)

        # 4) Растекание по горизонтали (с учётом слияния потоков!)
        if can_spread_side and level < max_lvl:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not world.in_bounds(nx, ny):
                    continue
                nb = int(world.get_block_id(nx, ny, wz=z))
                if nb == 0:
                    if _can_air_receive_flow(world, nx, ny, z, bid, fdef):
                        init_lvl = min(max_lvl, _compute_level(world, nx, ny, z, bid, fdef))
                        world.set_block(nx, ny, bid, wz=z, state=init_lvl)
                        next_active.add((nx, ny, z))
                        wake_neighbors(nx, ny, z)
                elif nb == bid:
                    n_lvl = int(world.get_block_state(nx, ny, wz=z))
                    if n_lvl > 0:
                        cand = _compute_level(world, nx, ny, z, bid, fdef)
                        if cand < n_lvl:
                            next_active.add((nx, ny, z))
                elif nb in fdef.reacts_with:
                    world.set_block(nx, ny, fdef.reacts_with[nb], wz=z, state=0)
                    reactions.append((nx, ny, z))
                    wake_neighbors(nx, ny, z)

    for bid, fdef in FLUIDS.items():
        if timers.get(bid, 0.0) >= fdef.tick_interval:
            timers[bid] = 0.0

    return next_active, reactions


def register_builtin_fluids():
    if 8 not in FLUIDS:
        register_fluid(
            block_id=8,
            code="water",
            name="Вода",
            top_color=(36, 118, 210),
            side_color=(26, 92, 178),
            opacity=0.72,
            tick_interval=0.22,
            spread_distance=6,
            viscosity=1.0,
            can_form_source=True,
            reacts_with={9: 4},
        )
    if 9 not in FLUIDS:
        register_fluid(
            block_id=9,
            code="lava",
            name="Лава",
            top_color=(240, 110, 28),
            side_color=(210, 82, 18),
            opacity=0.92,
            tick_interval=0.58,
            spread_distance=3,
            viscosity=2.5,
            emit_light=(0.55, 0.22, 0.06),
            emit_radius=6.5,
            damage_per_sec=4.0,
            can_form_source=False,
            reacts_with={8: 1},
        )


_reg = sys.modules.get("registry")
if _reg is not None and hasattr(_reg, "register_block"):
    register_builtin_fluids()
