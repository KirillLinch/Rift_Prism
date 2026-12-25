# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

from collections import Counter

from registry import ITEMS, ITEMS_BY_CODE


def resolve_item_id(ref):
    """Преобразует числовой ID или строковый код предмета в int item_id."""
    if ref is None or ref == "" or ref == " ":
        return None
    if isinstance(ref, int):
        return ref if ref in ITEMS else None
    if isinstance(ref, str):
        it = ITEMS_BY_CODE.get(ref.strip())
        if it is not None:
            return it.id
        try:
            iid = int(ref.strip())
            return iid if iid in ITEMS else None
        except ValueError:
            return None
    return None


def _trim_pattern(matrix):
    """Обрезает пустые строки и столбцы по краям 2D-сетки рецепта."""
    rows = [list(r) for r in matrix]
    while rows and all(c is None for c in rows[0]):
        rows.pop(0)
    while rows and all(c is None for c in rows[-1]):
        rows.pop()
    if not rows:
        return ()
    min_c = min(i for r in rows for i, c in enumerate(r) if c is not None)
    max_c = max(i for r in rows for i, c in enumerate(r) if c is not None)
    return tuple(tuple(r[min_c:max_c + 1]) for r in rows)


class CraftingRecipe:
    def __init__(self, recipe_id, kind, result_item_id, result_count=1, pattern=None, ingredients=None):
        self.id = str(recipe_id)
        self.kind = str(kind)
        self.result_item_id = int(result_item_id)
        self.result_count = max(1, int(result_count))
        self.pattern = pattern or ()
        self.ingredients = Counter(ingredients or ())

    def matches_grid(self, grid_3x3):
        if len(grid_3x3) != 9:
            return False
        matrix = [
            [
                int(grid_3x3[r * 3 + c]["item_id"])
                if (grid_3x3[r * 3 + c] is not None and grid_3x3[r * 3 + c]["count"] > 0)
                else None
                for c in range(3)
            ]
            for r in range(3)
        ]
        if self.kind == "shaped":
            trimmed = _trim_pattern(matrix)
            return bool(trimmed) and trimmed == self.pattern
        flat = [
            matrix[r][c]
            for r in range(3)
            for c in range(3)
            if matrix[r][c] is not None
        ]
        if not flat:
            return False
        return Counter(flat) == self.ingredients

    def to_dict(self):
        return {
            "id": self.id,
            "kind": self.kind,
            "result_item_id": self.result_item_id,
            "result_count": self.result_count,
            "pattern": [list(r) for r in self.pattern],
            "ingredients": dict(self.ingredients),
        }


RECIPES = []
_RECIPES_BY_ID = {}
_NEXT_RECIPE_NUM = 1


def _alloc_recipe_id(recipe_id=None):
    global _NEXT_RECIPE_NUM
    if recipe_id:
        return str(recipe_id)
    rid = f"recipe_{_NEXT_RECIPE_NUM}"
    _NEXT_RECIPE_NUM += 1
    return rid


def _store_recipe(recipe):
    if recipe.id in _RECIPES_BY_ID:
        old = _RECIPES_BY_ID[recipe.id]
        if old in RECIPES:
            RECIPES.remove(old)
    _RECIPES_BY_ID[recipe.id] = recipe
    RECIPES.append(recipe)
    return recipe


def register_shaped_recipe(pattern, key, result_item, result_count=1, recipe_id=None):
    """Регистрирует формовой рецепт (до 3x3) с обрезкой пустых краёв."""
    out_id = resolve_item_id(result_item)
    if out_id is None:
        raise ValueError(f"Unknown result item: {result_item!r}")
    if not pattern or len(pattern) > 3:
        raise ValueError("Pattern must contain 1 to 3 rows")

    resolved_key = {}
    for sym, ref in (key or {}).items():
        if sym == " ":
            continue
        iid = resolve_item_id(ref)
        if iid is None:
            raise ValueError(f"Unknown ingredient item for key {sym!r}: {ref!r}")
        resolved_key[str(sym)] = iid

    width = max(len(row) for row in pattern)
    if width > 3:
        raise ValueError("Pattern width must be 1 to 3 columns")

    matrix = []
    for row in pattern:
        if isinstance(row, str):
            cells = list(row.ljust(width))
            r_out = []
            for ch in cells:
                if ch == " ":
                    r_out.append(None)
                elif ch in resolved_key:
                    r_out.append(resolved_key[ch])
                else:
                    raise ValueError(f"Undefined pattern symbol: {ch!r}")
            matrix.append(r_out)
        else:
            r_out = [resolve_item_id(cell) for cell in row]
            while len(r_out) < width:
                r_out.append(None)
            matrix.append(r_out)

    trimmed = _trim_pattern(matrix)
    if not trimmed:
        raise ValueError("Shaped recipe pattern cannot be empty")

    rid = _alloc_recipe_id(recipe_id)
    return _store_recipe(CraftingRecipe(rid, "shaped", out_id, result_count, pattern=trimmed))


def register_shapeless_recipe(ingredients, result_item, result_count=1, recipe_id=None):
    """Регистрирует бесформенный рецепт (до 9 ингредиентов)."""
    out_id = resolve_item_id(result_item)
    if out_id is None:
        raise ValueError(f"Unknown result item: {result_item!r}")
    resolved = []
    for ref in (ingredients or ()):
        iid = resolve_item_id(ref)
        if iid is None:
            raise ValueError(f"Unknown ingredient item: {ref!r}")
        resolved.append(iid)
    if not resolved or len(resolved) > 9:
        raise ValueError("Shapeless recipe must have 1 to 9 ingredients")

    rid = _alloc_recipe_id(recipe_id)
    return _store_recipe(CraftingRecipe(rid, "shapeless", out_id, result_count, ingredients=resolved))


def register_recipe(result_item, result_count=1, pattern=None, key=None, ingredients=None, recipe_id=None):
    """Универсальная регистрация рецепта (shaped или shapeless)."""
    if pattern is not None:
        return register_shaped_recipe(pattern, key or {}, result_item, result_count, recipe_id=recipe_id)
    if ingredients is not None:
        return register_shapeless_recipe(ingredients, result_item, result_count, recipe_id=recipe_id)
    raise ValueError("Specify either pattern+key or ingredients")


def unregister_recipe(recipe_id):
    rec = _RECIPES_BY_ID.pop(str(recipe_id), None)
    if rec is not None and rec in RECIPES:
        RECIPES.remove(rec)
        return True
    return False


def clear_recipes():
    RECIPES.clear()
    _RECIPES_BY_ID.clear()


def get_recipes():
    return list(RECIPES)


def match_recipe(grid_3x3):
    for recipe in RECIPES:
        if recipe.matches_grid(grid_3x3):
            return recipe
    return None



# Совместимость 2x2 инвентарного крафта с внутренним форматом рецептов 3x3
def _rift_expand_2x2(grid):
    if len(grid) == 9: return grid
    if len(grid) != 4: return grid
    out = [None] * 9
    out[0], out[1], out[3], out[4] = grid[0], grid[1], grid[2], grid[3]
    return out

_original_match_recipe = match_recipe
def match_recipe(grid_3x3):
    return _original_match_recipe(_rift_expand_2x2(grid_3x3))

def consume_grid(grid_3x3, count=1):
    for i in range(len(grid_3x3)):
        slot = grid_3x3[i]
        if slot is None:
            continue
        slot["count"] -= int(count)
        if slot["count"] <= 0:
            grid_3x3[i] = None

# Рецепты инструментов из кремния и палочек
try:
    register_shaped_recipe(("S", "T"), {"S": "silicon_chunk", "T": "stick"}, "silicon_knife", recipe_id="rift_silicon_knife")
    register_shaped_recipe(("SS", "T "), {"S": "silicon_chunk", "T": "stick"}, "silicon_hatchet", recipe_id="rift_silicon_hatchet")
except (ValueError, KeyError):
    pass
