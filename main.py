# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import os
import time
import tkinter as tk
from tkinter import messagebox

from config import APP_DIR, SAVES_DIR, GRAPHICS_SETTINGS, RUNTIME_STATE, load_settings
from audio import get_audio_manager
from lua_scripting import get_lua_manager
from world import (
    ManualWorld, ChunkWorld,
    make_unique_save_id, list_saved_worlds, delete_saved_world, load_world_from_save,
)
from renderer_gpu import moderngl
from ui_opengl import pygame, run_opengl_game
from ui_tk import start_game_tk


def launch_world(root, world, save_data=None):
    on_exit = lambda: show_main_menu(root)
    if GRAPHICS_SETTINGS["use_gpu"] and moderngl is not None and pygame is not None:
        run_opengl_game(
            root,
            world,
            save_data=save_data,
            on_exit=on_exit,
            on_fallback_tk=lambda: start_game_tk(root, world, save_data=save_data, on_exit=on_exit),
        )
    else:
        start_game_tk(root, world, save_data=save_data, on_exit=on_exit)


def show_world_list(root):
    for w in root.winfo_children(): w.destroy()
    root.title("Миры и сохранения")
    root.geometry("580x480")
    frame = tk.Frame(root, bg="#14171c", padx=24, pady=18)
    frame.pack(expand=True, fill="both")

    tk.Label(frame, text="МИРЫ И СОХРАНЕНИЯ", bg="#14171c", fg="white", font=("Consolas", 16, "bold")).pack(pady=(0, 4))
    tk.Label(frame, text=f"Папка: {SAVES_DIR}", bg="#14171c", fg="#718096", font=("Consolas", 8)).pack(pady=(0, 10))

    list_frame = tk.Frame(frame, bg="#14171c")
    list_frame.pack(fill="both", expand=True)

    scrollbar = tk.Scrollbar(list_frame)
    scrollbar.pack(side="right", fill="y")

    listbox = tk.Listbox(
        list_frame, bg="#1c222b", fg="white", selectbackground="#2b6cb0",
        selectforeground="white", font=("Consolas", 10), height=11,
        yscrollcommand=scrollbar.set, highlightthickness=1, highlightbackground="#4a5568"
    )
    listbox.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=listbox.yview)

    info_lbl = tk.Label(frame, text="Выберите мир или создайте новый", bg="#14171c", fg="#a0aec0", font=("Consolas", 9), justify="left")
    info_lbl.pack(fill="x", pady=8)

    saves = list_saved_worlds()
    for s in saves:
        m_txt = "Чанки" if s.get("mode") == "chunked" else f"Ручной {s.get('w')}x{s.get('h')}"
        upd = s.get("updated_at", "")
        listbox.insert("end", f"{s.get('name', s['save_id'])}  [{m_txt}]  ({upd})")

    def get_selected():
        sel = listbox.curselection()
        if not sel:
            return None
        return saves[sel[0]]

    def on_select(_=None):
        s = get_selected()
        if not s:
            info_lbl.config(text="Выберите мир или создайте новый")
            return
        m_txt = "Чанки 64x64" if s.get("mode") == "chunked" else f"Ручной ({s.get('w')}x{s.get('h')})"
        info_lbl.config(
            text=f"Папка: saves/{s['save_id']} | Режим: {m_txt} | Seed: {s.get('seed')} | Обновлён: {s.get('updated_at', '-')}"
        )

    def load_selected(_=None):
        s = get_selected()
        if not s:
            return
        try:
            world, save_data = load_world_from_save(s["save_id"])
            launch_world(root, world, save_data=save_data)
        except Exception as exc:
            messagebox.showerror("Ошибка загрузки", f"Не удалось загрузить мир:\n{exc}")

    def remove_selected():
        s = get_selected()
        if not s:
            return
        if messagebox.askyesno("Удаление мира", f"Удалить мир «{s.get('name', s['save_id'])}» и всю его папку saves/{s['save_id']}?"):
            delete_saved_world(s["save_id"])
            show_world_list(root)

    listbox.bind("<<ListboxSelect>>", on_select)
    listbox.bind("<Double-Button-1>", load_selected)
    if saves:
        listbox.selection_set(0)
        on_select()

    btn_row = tk.Frame(frame, bg="#14171c")
    btn_row.pack(pady=6)
    tk.Button(btn_row, text="Загрузить", command=load_selected, bg="#2b6cb0", fg="white", font=("Consolas", 10, "bold"), width=15).grid(row=0, column=0, padx=4, pady=3)
    tk.Button(btn_row, text="Создать новый", command=lambda: show_world_creator(root), bg="#2f855a", fg="white", font=("Consolas", 10, "bold"), width=15).grid(row=0, column=1, padx=4, pady=3)
    tk.Button(btn_row, text="Удалить", command=remove_selected, bg="#742a2a", fg="white", font=("Consolas", 10), width=12).grid(row=0, column=2, padx=4, pady=3)

    tk.Button(frame, text="Назад", command=lambda: show_main_menu(root), bg="#2d3748", fg="white", width=24).pack(pady=(6, 0))


def show_world_creator(root):
    for w in root.winfo_children(): w.destroy()
    root.title("Создание мира"); root.geometry("540x530")
    frame = tk.Frame(root, bg="#14171c", padx=30, pady=20); frame.pack(expand=True, fill="both")
    tk.Label(frame, text="СОЗДАНИЕ МИРА", bg="#14171c", fg="white", font=("Consolas", 18, "bold")).pack(pady=8)

    gen_mode = tk.StringVar(value="chunked")
    mode_box = tk.Frame(frame, bg="#14171c"); mode_box.pack(pady=6)
    tk.Radiobutton(
        mode_box, text="Огромный мир (чанки 64×64)", variable=gen_mode, value="chunked",
        bg="#14171c", fg="#90cdf4", selectcolor="#222730", font=("Consolas", 11, "bold")
    ).pack(anchor="w")
    tk.Radiobutton(
        mode_box, text="Ручная настройка (старый)", variable=gen_mode, value="manual",
        bg="#14171c", fg="#d9e2ec", selectcolor="#222730", font=("Consolas", 11)
    ).pack(anchor="w")

    form = tk.Frame(frame, bg="#14171c"); form.pack(pady=6)

    def add_entry(row, label, val):
        tk.Label(form, text=label, bg="#14171c", fg="#d9e2ec", font=("Consolas", 10)).grid(row=row, column=0, padx=8, pady=5, sticky="e")
        e = tk.Entry(form, width=18, bg="#222730", fg="white", font=("Consolas", 10))
        e.grid(row=row, column=1, padx=8, pady=5); e.insert(0, val)
        return e

    existing_count = len(list_saved_worlds())
    ename = add_entry(0, "Название мира:", f"Мир {existing_count + 1}")
    ew = add_entry(1, "Ширина (ручной):", "96")
    eh = add_entry(2, "Высота (ручной):", "96")
    es = add_entry(3, "Seed:", str(time.time_ns() & 0x7FFFFFFF))

    tk.Label(form, text="Размер огромного:", bg="#14171c", fg="#d9e2ec", font=("Consolas", 10)).grid(row=4, column=0, padx=8, pady=5, sticky="e")
    huge_limit = tk.StringVar(value="4096×4096")
    om = tk.OptionMenu(form, huge_limit, "Бесконечный", "2048×2048", "4096×4096")
    om.config(bg="#222730", fg="white", highlightthickness=0, font=("Consolas", 10))
    om.grid(row=4, column=1, padx=8, pady=5, sticky="ew")

    disk_cache = tk.BooleanVar(value=True)
    chk_cache = tk.Checkbutton(
        form, text="Автокэш чанков на диск (.npz)", variable=disk_cache,
        bg="#14171c", fg="white", selectcolor="#222730"
    )
    chk_cache.grid(row=5, column=0, columnspan=2, pady=4)
    tk.Label(form, text="Режим игры:", bg="#14171c", fg="#d9e2ec", font=("Consolas", 10)).grid(row=6, column=0, padx=8, pady=5, sticky="e")
    start_mode = tk.StringVar(value="Выживание")
    gm_menu = tk.OptionMenu(form, start_mode, "Выживание", "Творчество")
    gm_menu.config(bg="#222730", fg="white", highlightthickness=0, font=("Consolas", 10))
    gm_menu.grid(row=6, column=1, padx=8, pady=5, sticky="ew")

    def refresh_fields(*_):
        is_manual = (gen_mode.get() == "manual")
        st_m = "normal" if is_manual else "disabled"
        st_c = "disabled" if is_manual else "normal"
        ew.config(state=st_m); eh.config(state=st_m)
        om.config(state=st_c); chk_cache.config(state=st_c)

    gen_mode.trace_add("write", refresh_fields)
    refresh_fields()

    def create():
        try:
            seed = int(es.get())
            lt = GRAPHICS_SETTINGS["layer_thickness"]
            name = ename.get().strip() or f"Мир {seed}"
            save_id = make_unique_save_id(name)
            save_dir = os.path.join(SAVES_DIR, save_id)
            os.makedirs(save_dir, exist_ok=True)
            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            meta = {"save_id": save_id, "name": name,
                    "game_mode": "creative" if start_mode.get() == "Творчество" else "survival", "created_at": now_str,
                    "updated_at": now_str}

            if gen_mode.get() == "manual":
                w = max(32, min(512, int(ew.get())))
                h = max(32, min(512, int(eh.get())))
                world = ManualWorld(w, h, seed, lt, save_dir=save_dir, save_meta=meta)
            else:
                lim_map = {"Бесконечный": 0, "2048×2048": 2048, "4096×4096": 4096}
                world = ChunkWorld(seed, lt, world_limit=lim_map.get(huge_limit.get(), 0), disk_cache=disk_cache.get(), save_dir=save_dir, save_meta=meta)
            launch_world(root, world)
        except ValueError:
            pass

    tk.Button(frame, text="Создать и играть", command=create, bg="#2b6cb0", fg="white", font=("Consolas", 11, "bold"), width=24).pack(pady=10)
    tk.Button(frame, text="Назад", command=lambda: show_world_list(root), bg="#2d3748", fg="white", width=24).pack()


def show_settings(root):
    from settings_ui import open_settings_window
    open_settings_window(root, on_saved=lambda: show_main_menu(root))


def show_main_menu(root):
    root.config(cursor="")
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    for ev in ("<KeyPress>", "<KeyRelease>", "<FocusOut>"):
        root.unbind(ev)
    for w in root.winfo_children(): w.destroy()
    root.geometry("520x460"); root.title("Rift Prism — Главное меню")
    frame = tk.Frame(root, bg="#14171c", padx=40, pady=30); frame.pack(expand=True, fill="both")
    tk.Label(frame, text="RIFT PRISM ENGINE", bg="#14171c", fg="white", font=("Consolas", 22, "bold")).pack(pady=16)

    saves = list_saved_worlds()
    if saves:
        latest = saves[0]

        def continue_latest():
            try:
                world, save_data = load_world_from_save(latest["save_id"])
                launch_world(root, world, save_data=save_data)
            except Exception as exc:
                messagebox.showerror("Ошибка загрузки", f"Не удалось загрузить мир:\n{exc}")

        tk.Button(
            frame, text=f"Продолжить: {latest.get('name', latest['save_id'])[:18]}",
            command=continue_latest, bg="#2f855a", fg="white", width=26, font=("Consolas", 12, "bold")
        ).pack(pady=6)

    tk.Button(frame, text="Миры и сохранения", command=lambda: show_world_list(root), bg="#2b6cb0", fg="white", width=26, font=("Consolas", 12)).pack(pady=6)
    tk.Button(frame, text="Настройки", command=lambda: show_settings(root), bg="#2d3748", fg="white", width=26, font=("Consolas", 12)).pack(pady=6)
    tk.Button(frame, text="Выход", command=root.destroy, bg="#742a2a", fg="white", width=26, font=("Consolas", 12)).pack(pady=6)
    tk.Label(
        frame,
        text=f"Папка: {APP_DIR}\n{RUNTIME_STATE['lua_status']} | {RUNTIME_STATE['audio_status']}",
        bg="#14171c", fg="#718096", font=("Consolas", 8), wraplength=440
    ).pack(side="bottom", pady=(10, 0))


def main():
    load_settings()
    os.makedirs(SAVES_DIR, exist_ok=True)
    get_lua_manager()
    get_audio_manager()
    root = tk.Tk()
    root.geometry("520x460")
    root.configure(bg="#14171c")
    show_main_menu(root)
    root.mainloop()


if __name__ == "__main__":
    main()