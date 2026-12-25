# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import json
import os
import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAVES_DIR = os.path.join(APP_DIR, "saves")
SCRIPTS_DIR = os.path.join(APP_DIR, "scripts")
SOUNDS_DIR = os.path.join(APP_DIR, "sounds")
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")

RUNTIME_STATE = {
    "last_gpu_error": "",
    "lua_status": "Не инициализирован",
    "audio_status": "Не инициализирован",
}

GRAPHICS_SETTINGS = {
    "view_w": 480,
    "view_h": 300,
    "scale": 2,
    "fov": 72.0,
    "max_dist": 64.0,
    "layer_thickness": 1.0,
    "mouse_sens": 0.0045,
    "contours": True,
    "mipmaps": True,
    "fog": True,
    "lod_far": False,
    "cull_tiny": True,
    "use_gpu": True,
    "vsync": False,
    "sound_enabled": True,
    "master_volume": 0.7,
}

KEY_ALIASES = {
    "ц": "w", "Ц": "w", "Cyrillic_tse": "w", "Cyrillic_TSE": "w",
    "ф": "a", "Ф": "a", "Cyrillic_ef": "a", "Cyrillic_EF": "a",
    "ы": "s", "Ы": "s", "Cyrillic_yeru": "s", "Cyrillic_YERU": "s",
    "в": "d", "В": "d", "Cyrillic_ve": "d", "Cyrillic_VE": "d",
    "й": "q", "Й": "q", "Cyrillic_shorti": "q", "Cyrillic_SHORTI": "q",
    "у": "e", "У": "e", "Cyrillic_u": "e", "Cyrillic_U": "e",
    "п": "g", "П": "g", "Cyrillic_pe": "g", "Cyrillic_PE": "g",
    "к": "r", "К": "r", "Cyrillic_ka": "r", "Cyrillic_KA": "r",
    "ь": "m", "Ь": "m", "Cyrillic_softsign": "m", "Cyrillic_SOFTSIGN": "m",
    "с": "c", "С": "c", "Cyrillic_es": "c", "Cyrillic_ES": "c",
    "ш": "i", "Ш": "i", "Cyrillic_sha": "i", "Cyrillic_SHA": "i",
    "т": "n", "Т": "n", "Cyrillic_te": "n", "Cyrillic_TE": "n",
    "е": "t", "Е": "t", "Cyrillic_ie": "t", "Cyrillic_IE": "t",
    "bracketright": "rbracket", "]": "rbracket",
    "ъ": "rbracket", "Ъ": "rbracket", "Cyrillic_hardsign": "rbracket", "Cyrillic_HARDSIGN": "rbracket",
    "grave": "tilde", "asciitilde": "tilde", "~": "tilde", chr(96): "tilde",
    "ё": "tilde", "Ё": "tilde", "Cyrillic_io": "tilde", "Cyrillic_IO": "tilde",
}


def normalize_key(event):
    key = event.keysym
    if key in KEY_ALIASES:
        return KEY_ALIASES[key]
    char = (event.char or "").lower()
    if char in KEY_ALIASES:
        return KEY_ALIASES[char]
    if getattr(event, "keycode", None) == 192:
        return "tilde"
    if getattr(event, "keycode", None) == 221:
        return "rbracket"
    return key.lower() if len(key) == 1 and key.isalpha() else key


def atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def atomic_write_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp_path, path)


def load_settings():
    if not os.path.exists(SETTINGS_PATH):
        return
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return
        for key, cur_val in list(GRAPHICS_SETTINGS.items()):
            if key not in data:
                continue
            val = data[key]
            if isinstance(cur_val, bool):
                GRAPHICS_SETTINGS[key] = bool(val)
            elif isinstance(cur_val, int):
                GRAPHICS_SETTINGS[key] = int(val)
            elif isinstance(cur_val, float):
                GRAPHICS_SETTINGS[key] = float(val)
    except Exception:
        pass


def save_settings():
    try:
        atomic_write_json(SETTINGS_PATH, GRAPHICS_SETTINGS)
    except Exception:
        pass