# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import numpy as np


class BlockDef:
    def __init__(self, block_id, code, name, top_color, side_color=None, hp=2.0, drop_item_id=None, solid=True,
                 default_state=0, max_states=None, tex_top=None, tex_side=None, shape="full", base_block_id=None,
                 emit_light=(0.0, 0.0, 0.0), emit_radius=0.0, opacity=1.0, is_fluid=False):
        self.id = int(block_id)
        self.code = code
        self.name = name
        self.tex_top = tex_top
        self.tex_side = tex_side
        self.top_color = tuple(top_color)
        self.side_color = tuple(side_color) if side_color is not None else tuple(int(c * 0.85) for c in top_color)
        self.hp = float(hp)
        self.drop_item_id = self.id if drop_item_id is None else drop_item_id
        self.solid = bool(solid)
        self.shape = str(shape)
        self.base_block_id = int(base_block_id) if base_block_id is not None else self.id
        self.default_state = int(default_state)
        self.emit_light = tuple(float(v) for v in emit_light)
        self.emit_radius = float(emit_radius)
        self.opacity = float(max(0.0, min(1.0, opacity)))
        self.is_fluid = bool(is_fluid)
        if max_states is None:
            self.max_states = 6 if self.shape == "slab" else (8 if self.shape == "stairs" else 1)
        else:
            self.max_states = max(1, int(max_states))


class ItemDef:
    def __init__(self, item_id, code, name, color, max_stack=64, places_block_id=None, kind="block"):
        self.id = int(item_id)
        self.code = code
        self.name = name
        self.color = tuple(color)
        self.max_stack = int(max_stack)
        self.places_block_id = places_block_id
        self.kind = kind


class EntityDef:
    def __init__(self, entity_id, code, name, cls, radius=0.25, height=0.5, color=(255, 255, 255)):
        self.id = int(entity_id)
        self.code = code
        self.name = name
        self.cls = cls
        self.radius = float(radius)
        self.height = float(height)
        self.color = tuple(color)


BLOCKS, BLOCKS_BY_CODE = {}, {}
ITEMS, ITEMS_BY_CODE = {}, {}
ENTITY_TYPES, ENTITY_TYPES_BY_CODE = {}, {}
SHAPE_GROUPS = {}
BLOCK_BASE_MAP = {}


def register_block(block_id, code, name, top_color, side_color=None, hp=2.0, drop_item_id=None, solid=True,
                   auto_item=True, default_state=0, max_states=None, tex_top=None, tex_side=None,
                   shape="full", base_block_id=None, variants=False, emit_light=(0.0, 0.0, 0.0), emit_radius=0.0,
                   opacity=1.0, is_fluid=False):
    b = BlockDef(block_id, code, name, top_color, side_color, hp, drop_item_id, solid, default_state, max_states,
                 tex_top=tex_top, tex_side=tex_side, shape=shape, base_block_id=base_block_id,
                 emit_light=emit_light, emit_radius=emit_radius, opacity=opacity, is_fluid=is_fluid)
    BLOCKS[b.id] = b
    BLOCKS_BY_CODE[b.code] = b
    if b.id > 0:
        base_id = b.base_block_id
        BLOCK_BASE_MAP[b.id] = base_id
        SHAPE_GROUPS.setdefault(base_id, {})[b.shape] = b.id
    if auto_item and b.id > 0 and b.id not in ITEMS:
        register_item(b.id, code, name, top_color, max_stack=64, places_block_id=b.id, kind="block")
    if variants and b.shape == "full" and b.id > 0:
        register_block_variants(b.id)
    return b


def register_block_variants(base_bid, slab_id=None, stairs_id=None):
    base = BLOCKS.get(int(base_bid))
    if base is None or base.id <= 0:
        return None, None
    sid = int(slab_id) if slab_id is not None else (base.id + 20)
    tid = int(stairs_id) if stairs_id is not None else (base.id + 40)
    slab = register_block(
        sid, f"{base.code}_slab", f"{base.name} (полублок)",
        base.top_color, base.side_color, hp=max(0.8, base.hp * 0.7),
        shape="slab", base_block_id=base.id, tex_top=base.tex_top, tex_side=base.tex_side,
        emit_light=base.emit_light, emit_radius=base.emit_radius,
    )
    stairs = register_block(
        tid, f"{base.code}_stairs", f"{base.name} (ступеньки)",
        base.top_color, base.side_color, hp=max(0.8, base.hp * 0.85),
        shape="stairs", base_block_id=base.id, tex_top=base.tex_top, tex_side=base.tex_side,
        emit_light=base.emit_light, emit_radius=base.emit_radius,
    )
    return slab, stairs


def get_next_shape_block(block_id):
    base_id = BLOCK_BASE_MAP.get(int(block_id), int(block_id))
    grp = SHAPE_GROUPS.get(base_id)
    cur = BLOCKS.get(int(block_id))
    if not grp or cur is None:
        return None
    order = ("full", "slab", "stairs")
    try:
        idx = order.index(cur.shape)
    except ValueError:
        idx = 0
    for off in range(1, len(order)):
        cand_shape = order[(idx + off) % len(order)]
        if cand_shape in grp:
            return grp[cand_shape]
    return None


def register_item(item_id, code, name, color, max_stack=64, places_block_id=None, kind="item"):
    it = ItemDef(item_id, code, name, color, max_stack, places_block_id, kind)
    ITEMS[it.id] = it
    ITEMS_BY_CODE[it.code] = it
    return it


def register_entity(entity_id, code, name, cls, radius=0.25, height=0.5, color=(255, 255, 255)):
    ed = EntityDef(entity_id, code, name, cls, radius, height, color)
    ENTITY_TYPES[ed.id] = ed
    ENTITY_TYPES_BY_CODE[ed.code] = ed
    return ed


def build_block_luts():
    top_lut = np.ones((256, 3), dtype=np.float32) * 140.0
    side_lut = np.ones((256, 3), dtype=np.float32) * 120.0
    for bid, b in BLOCKS.items():
        if 0 <= bid < 256:
            top_lut[bid] = np.array(b.top_color, dtype=np.float32)
            side_lut[bid] = np.array(b.side_color, dtype=np.float32)
    return top_lut, side_lut


def layer_to_block_id(layer):
    if layer <= 0:
        return 0
    if layer == 1:
        return 1
    if layer <= 3:
        return 2
    if layer <= 5:
        return 3
    return 4


register_block(0, "air", "Воздух", (0, 0, 0), (0, 0, 0), hp=0.0, drop_item_id=None, solid=False, auto_item=False)
register_block(1, "slate", "Сланец", (88, 94, 108), (74, 78, 90), hp=2.6, variants=True)
register_block(2, "dirt", "Грунт", (134, 102, 74), (118, 90, 66), hp=1.8, variants=True)
register_block(3, "grass_turf", "Дёрн", (106, 156, 98), (128, 114, 96), hp=2.0, variants=True)
register_block(4, "stone", "Камень", (148, 150, 146), (126, 126, 124), hp=2.4, variants=True)
register_block(6, "glow_prism", "Светящаяся призма", (255, 215, 110), (235, 180, 75), hp=1.6, variants=True, emit_light=(1.15, 0.88, 0.45), emit_radius=9.5)
register_block(7, "crystal_lamp", "Лазурный фонарь", (105, 215, 255), (75, 175, 230), hp=1.6, variants=True, emit_light=(0.40, 0.90, 1.20), emit_radius=9.5)
register_item(101, "shard", "Осколок породы", (235, 195, 95), max_stack=64, places_block_id=None, kind="item")
register_item(102, "debug_tool", "Инструмент отладки блоков", (120, 200, 235), max_stack=1, places_block_id=None, kind="tool")
register_item(103, "pickaxe", "Кирка", (190, 200, 215), max_stack=1, places_block_id=None, kind="tool")
register_item(104, "bucket", "Ведро", (175, 185, 198), max_stack=16, places_block_id=None, kind="tool")
register_item(105, "water_bucket", "Ведро воды", (60, 145, 230), max_stack=1, places_block_id=None, kind="tool")
register_item(106, "lava_bucket", "Ведро лавы", (245, 115, 32), max_stack=1, places_block_id=None, kind="tool")

# Замшелые варианты блоков
register_block(10, "moss_stone", "Замшелый камень", (138, 148, 134), (121, 127, 118), hp=2.4, variants=True)
register_block(11, "moss_slate", "Замшелый сланец", (86, 97, 94), (73, 81, 80), hp=2.6, variants=True)

# Правила мутации блоков при контакте с дёрном (block_id -> new_block_id)
BLOCK_MUTATION_RULES = {
    2: 3,   # грунт -> дёрн
    4: 10,  # камень -> замшелый камень
    1: 11,  # сланец -> замшелый сланец
}

# Подключение базовых жидкостей (вода и лава)

# Сосновый лес: сужающийся ствол (trunk), хвоя, саженец, низкий кустик
register_block(12, "pine_log", "Сосновый ствол", (112, 78, 48), (78, 50, 32), hp=2.0, solid=True, shape="trunk", max_states=6)
register_block(13, "pine_leaves", "Хвоя сосны", (46, 82, 48), (36, 68, 40), hp=0.45, solid=True, shape="full")
register_block(14, "pine_sapling", "Саженец сосны", (62, 108, 54), (48, 86, 44), hp=0.3, solid=False, shape="sapling")
register_block(15, "pine_bush", "Лесной кустик", (54, 92, 50), (42, 76, 40), hp=0.35, solid=False, shape="bush")

from fluids import register_builtin_fluids as _reg_fluids
_reg_fluids()

# Материалы и блоки обновления выживания
register_item(107, "stone_chip", "Каменный осколок", (142, 145, 148), kind="item")
register_item(108, "silicon_chunk", "Кусочек кремния", (184, 190, 198), kind="item")
register_item(109, "quartz_piece", "Кусочек кварца", (235, 226, 245), kind="item")
register_item(110, "stick", "Палочка", (130, 91, 53), kind="item")
register_item(111, "silicon_knife", "Кремниевый нож", (172, 184, 196), max_stack=1, kind="tool")
register_item(112, "silicon_hatchet", "Кремниевый топорик", (155, 169, 183), max_stack=1, kind="tool")
register_block(16, "sand", "Песок", (218, 198, 142), (190, 170, 118), hp=1.0, shape="full")
register_block(17, "gravel", "Гравий", (132, 128, 122), (110, 106, 100), hp=1.2, shape="full")
