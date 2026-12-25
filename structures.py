# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

"""
Инструментарий для создания и генерации структур мира.
"""

import ctypes
import importlib.util
import json
import os
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from config import APP_DIR
from registry import BLOCKS

STRUCTURES_DIR = os.path.join(APP_DIR, "structures")


@dataclass
class StructureDef:
    name: str
    width: int
    depth: int
    height: int
    voxels: List[Tuple[int, int, int, int, int]] = field(default_factory=list)
    spawn_chance: float = 0.08
    min_surface_z: int = 1
    max_surface_z: int = 24
    offset_z: int = 0
    replace_solid: bool = True
    generator_fn: Optional[Callable] = None


STRUCTURE_REGISTRY: Dict[str, StructureDef] = {}


def register_structure(struct: StructureDef) -> StructureDef:
    STRUCTURE_REGISTRY[struct.name] = struct
    return struct


def create_structure_from_layers(
    name: str,
    layers: List[List[str]],
    palette: Dict[str, Tuple[int, int]],
    spawn_chance: float = 0.06,
    offset_z: int = 0,
    min_surface_z: int = 1,
    max_surface_z: int = 24,
) -> StructureDef:
    voxels: List[Tuple[int, int, int, int, int]] = []
    height = len(layers)
    depth = max((len(l) for l in layers), default=0)
    width = max((len(row) for l in layers for row in l), default=0)
    cx = width // 2
    cy = depth // 2
    for dz, layer in enumerate(layers):
        for y, row in enumerate(layer):
            for x, ch in enumerate(row):
                if ch in palette:
                    bid, st = palette[ch]
                    voxels.append((x - cx, y - cy, dz, int(bid), int(st)))
    return register_structure(
        StructureDef(
            name=name,
            width=width,
            depth=depth,
            height=height,
            voxels=voxels,
            spawn_chance=spawn_chance,
            offset_z=offset_z,
            min_surface_z=min_surface_z,
            max_surface_z=max_surface_z,
        )
    )


def save_structure_json(struct: StructureDef, path: Optional[str] = None) -> str:
    os.makedirs(STRUCTURES_DIR, exist_ok=True)
    if path is None:
        path = os.path.join(STRUCTURES_DIR, f"{struct.name}.json")
    data = {
        "name": struct.name,
        "width": struct.width,
        "depth": struct.depth,
        "height": struct.height,
        "spawn_chance": struct.spawn_chance,
        "min_surface_z": struct.min_surface_z,
        "max_surface_z": struct.max_surface_z,
        "offset_z": struct.offset_z,
        "replace_solid": struct.replace_solid,
        "voxels": [list(v) for v in struct.voxels],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def load_structure_json(path: str) -> StructureDef:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    s = StructureDef(
        name=data["name"],
        width=int(data.get("width", 1)),
        depth=int(data.get("depth", 1)),
        height=int(data.get("height", 1)),
        voxels=[tuple(int(x) for x in v) for v in data.get("voxels", [])],
        spawn_chance=float(data.get("spawn_chance", 0.06)),
        min_surface_z=int(data.get("min_surface_z", 1)),
        max_surface_z=int(data.get("max_surface_z", 24)),
        offset_z=int(data.get("offset_z", 0)),
        replace_solid=bool(data.get("replace_solid", True)),
    )
    return register_structure(s)


def load_external_structures(directory: Optional[str] = None) -> List[str]:
    d = directory or STRUCTURES_DIR
    os.makedirs(d, exist_ok=True)
    loaded: List[str] = []
    for fname in sorted(os.listdir(d)):
        fpath = os.path.join(d, fname)
        if not os.path.isfile(fpath):
            continue
        low = fname.lower()
        try:
            if low.endswith(".json"):
                s = load_structure_json(fpath)
                loaded.append(f"json:{s.name}")
            elif low.endswith(".py"):
                spec = importlib.util.spec_from_file_location(f"rp_struct_{fname[:-3]}", fpath)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if hasattr(mod, "register"):
                        mod.register(register_structure)
                        loaded.append(f"py:{fname}")
            elif low.endswith(".dll") or low.endswith(".so"):
                lib = ctypes.CDLL(fpath)
                if hasattr(lib, "rp_get_structure_count") and hasattr(lib, "rp_get_structure_json"):
                    lib.rp_get_structure_count.restype = ctypes.c_int
                    lib.rp_get_structure_json.argtypes = [ctypes.c_int]
                    lib.rp_get_structure_json.restype = ctypes.c_char_p
                    count = int(lib.rp_get_structure_count())
                    for i in range(count):
                        raw = lib.rp_get_structure_json(i)
                        if not raw:
                            continue
                        data = json.loads(raw.decode("utf-8"))
                        s = StructureDef(
                            name=data["name"],
                            width=int(data.get("width", 1)),
                            depth=int(data.get("depth", 1)),
                            height=int(data.get("height", 1)),
                            voxels=[tuple(int(x) for x in v) for v in data.get("voxels", [])],
                            spawn_chance=float(data.get("spawn_chance", 0.06)),
                            min_surface_z=int(data.get("min_surface_z", 1)),
                            max_surface_z=int(data.get("max_surface_z", 24)),
                            offset_z=int(data.get("offset_z", 0)),
                            replace_solid=bool(data.get("replace_solid", True)),
                        )
                        register_structure(s)
                        loaded.append(f"dll:{s.name}")
        except Exception as exc:
            print(f"[structures] Не удалось загрузить {fname}: {exc}")
    return loaded


def place_structure(world, name_or_def, wx: int, wy: int, wz: int) -> bool:
    struct = (
        name_or_def
        if isinstance(name_or_def, StructureDef)
        else STRUCTURE_REGISTRY.get(str(name_or_def))
    )
    if struct is None:
        return False
    base_z = int(wz) + struct.offset_z
    max_z = int(getattr(world, "MAX_Z", 32))
    if struct.generator_fn is not None:
        struct.generator_fn(random.Random(wx * 73856093 ^ wy * 19349663), world, int(wx), int(wy), base_z)
        return True
    for dx, dy, dz, bid, st in struct.voxels:
        tx, ty, tz = int(wx) + dx, int(wy) + dy, base_z + dz
        if not world.in_bounds(tx, ty) or tz < 0 or tz >= max_z:
            continue
        if not struct.replace_solid:
            cur = int(world.get_block_id(tx, ty, wz=tz))
            bdef = BLOCKS.get(cur)
            if cur > 0 and bdef is not None and bdef.solid:
                continue
        world.set_block(tx, ty, int(bid), wz=tz, state=int(st))
    return True


def _register_builtin_structures():
    create_structure_from_layers(
        "stone_arch",
        layers=[["S...S"], ["S...S"], ["S...S"], ["SSCSS"]],
        palette={"S": (4, 0), "C": (7, 0)},
        spawn_chance=0.04,
        offset_z=0,
    )
    create_structure_from_layers(
        "prism_shrine",
        layers=[["TTT", "TTT", "TTT"], ["...", ".G.", "..."], ["...", ".T.", "..."]],
        palette={"T": (1, 0), "G": (6, 0)},
        spawn_chance=0.03,
        offset_z=0,
    )


_register_builtin_structures()
