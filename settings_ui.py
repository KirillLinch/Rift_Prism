# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import tkinter as tk

from config import GRAPHICS_SETTINGS, RUNTIME_STATE, save_settings


def open_settings_window(root, on_saved=None):
    """Окно настроек графики и звука."""
    from renderer_gpu import moderngl
    from ui_opengl import pygame

    win = tk.Toplevel(root)
    win.title("Настройки")
    win.configure(bg="#14171c")
    win.geometry("560x760")
    try:
        if root.winfo_viewable():
            win.transient(root)
    except Exception:
        pass
    try:
        win.lift()
        win.focus_force()
    except Exception:
        pass

    frame = tk.Frame(win, bg="#14171c", padx=30, pady=14)
    frame.pack(expand=True, fill="both")
    tk.Label(frame, text="НАСТРОЙКИ ГРАФИКИ И ЗВУКА", bg="#14171c", fg="white",
             font=("Consolas", 15, "bold")).pack(pady=6)
    form = tk.Frame(frame, bg="#14171c")
    form.pack()

    def add_entry(row, label, val):
        tk.Label(form, text=label, bg="#14171c", fg="#d9e2ec").grid(row=row, column=0, padx=8, pady=3, sticky="e")
        e = tk.Entry(form, width=14, bg="#222730", fg="white")
        e.grid(row=row, column=1, padx=8, pady=3)
        e.insert(0, str(val))
        return e

    ew = add_entry(0, "Ширина рендера:", GRAPHICS_SETTINGS["view_w"])
    eh = add_entry(1, "Высота рендера:", GRAPHICS_SETTINGS["view_h"])
    es = add_entry(2, "Масштаб:", GRAPHICS_SETTINGS["scale"])
    efov = add_entry(3, "Угол обзора (FOV, °):", GRAPHICS_SETTINGS["fov"])
    ed = add_entry(4, "Дальность прорисовки:", GRAPHICS_SETTINGS["max_dist"])
    elt = add_entry(5, "Толщина слоя:", GRAPHICS_SETTINGS["layer_thickness"])
    esens = add_entry(6, "Чувств. мыши:", GRAPHICS_SETTINGS["mouse_sens"])

    tk.Label(form, text="Параметры рендера:", bg="#14171c", fg="#90cdf4",
             font=("Consolas", 10, "bold")).grid(row=7, column=0, columnspan=2, pady=(8, 2))

    contours = tk.BooleanVar(value=GRAPHICS_SETTINGS["contours"])
    mipmaps = tk.BooleanVar(value=GRAPHICS_SETTINGS["mipmaps"])
    fog = tk.BooleanVar(value=GRAPHICS_SETTINGS["fog"])
    lod_far = tk.BooleanVar(value=GRAPHICS_SETTINGS["lod_far"])
    cull_tiny = tk.BooleanVar(value=GRAPHICS_SETTINGS["cull_tiny"])
    use_gpu = tk.BooleanVar(value=GRAPHICS_SETTINGS["use_gpu"])
    vsync = tk.BooleanVar(value=GRAPHICS_SETTINGS["vsync"])
    sound_enabled = tk.BooleanVar(value=GRAPHICS_SETTINGS.get("sound_enabled", True))

    checks = [
        ("Контуринг граней (мягкий)", contours),
        ("Mipmap текстур (убирает рябь вдалеке)", mipmaps),
        ("Атмосферный туман горизонта", fog),
        ("Дальний LOD (плавное упрощение вдали)", lod_far),
        ("Скрывать мелкие объекты вдали", cull_tiny),
        ("GPU OpenGL + pygame-ce (прямой вывод)" if (moderngl and pygame) else "GPU OpenGL", use_gpu),
        ("VSync (ограничить частотой монитора)", vsync),
        ("Включить звук (20 каналов, OGG/WAV)", sound_enabled),
    ]
    for idx, (txt, var) in enumerate(checks):
        tk.Checkbutton(form, text=txt, variable=var, bg="#14171c", fg="white",
                       selectcolor="#222730").grid(row=8 + idx, column=0, columnspan=2, sticky="w", padx=20)

    vol_row = 8 + len(checks)
    tk.Label(form, text="Громкость звука (%):", bg="#14171c", fg="#d9e2ec").grid(
        row=vol_row, column=0, padx=8, pady=(6, 2), sticky="e"
    )
    vol_scale = tk.Scale(
        form, from_=0, to=100, orient="horizontal", length=160,
        bg="#14171c", fg="white", troughcolor="#222730", highlightthickness=0
    )
    vol_scale.set(int(round(GRAPHICS_SETTINGS.get("master_volume", 0.7) * 100)))
    vol_scale.grid(row=vol_row, column=1, padx=8, pady=(2, 4), sticky="w")

    err_txt = RUNTIME_STATE["last_gpu_error"]
    diag_txt = err_txt if err_txt else "GPU ошибок нет"
    tk.Label(
        frame,
        text=f"{diag_txt} | {RUNTIME_STATE['lua_status']} | {RUNTIME_STATE['audio_status']}",
        bg="#14171c", fg="#f6ad55" if err_txt else "#a0aec0",
        font=("Consolas", 8), wraplength=500
    ).pack(pady=(6, 0))
    tk.Label(frame, text="Размеры рендера и GPU-переключатель применятся при следующем запуске игры.",
             bg="#14171c", fg="#718096", font=("Consolas", 8), wraplength=480).pack(pady=(2, 0))

    def save():
        try:
            GRAPHICS_SETTINGS["view_w"] = max(80, min(1920, int(ew.get())))
            GRAPHICS_SETTINGS["view_h"] = max(60, min(1080, int(eh.get())))
            GRAPHICS_SETTINGS["scale"] = max(1, min(8, int(es.get())))
            GRAPHICS_SETTINGS["fov"] = max(45.0, min(115.0, float(efov.get())))
            GRAPHICS_SETTINGS["max_dist"] = max(16.0, min(120.0, float(ed.get())))
            GRAPHICS_SETTINGS["layer_thickness"] = max(0.4, min(2.0, float(elt.get())))
            GRAPHICS_SETTINGS["mouse_sens"] = max(0.001, min(0.02, float(esens.get())))
            GRAPHICS_SETTINGS["contours"] = contours.get()
            GRAPHICS_SETTINGS["mipmaps"] = mipmaps.get()
            GRAPHICS_SETTINGS["fog"] = fog.get()
            GRAPHICS_SETTINGS["lod_far"] = lod_far.get()
            GRAPHICS_SETTINGS["cull_tiny"] = cull_tiny.get()
            GRAPHICS_SETTINGS["use_gpu"] = use_gpu.get()
            GRAPHICS_SETTINGS["vsync"] = vsync.get()
            GRAPHICS_SETTINGS["sound_enabled"] = sound_enabled.get()
            GRAPHICS_SETTINGS["master_volume"] = max(0.0, min(1.0, vol_scale.get() / 100.0))
        except ValueError:
            return
        save_settings()
        if on_saved:
            on_saved()
        win.destroy()

    btns = tk.Frame(frame, bg="#14171c")
    btns.pack(pady=8)
    tk.Button(btns, text="Сохранить", command=save, bg="#2b6cb0", fg="white", width=18).grid(row=0, column=0, padx=4)
    tk.Button(btns, text="Закрыть", command=win.destroy, bg="#2d3748", fg="white", width=18).grid(row=0, column=1, padx=4)
    return win