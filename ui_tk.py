# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import time
import tkinter as tk
import numpy as np

from config import GRAPHICS_SETTINGS, KEY_ALIASES, normalize_key
import io
from registry import BLOCKS, ITEMS
try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


def _make_tk_icon(engine, item_id, size=24, cache=None):
    it = ITEMS.get(int(item_id))
    if it is None or getattr(engine, "tex_lib", None) is None:
        return None
    key = (int(item_id), int(size), engine.tex_lib.version)
    if cache is not None and key in cache:
        return cache[key]
    rgba = engine.tex_lib.get_item_icon_rgba(it, BLOCKS)
    photo = None
    if Image is not None and ImageTk is not None:
        im = Image.fromarray(rgba, mode="RGBA")
        if im.size != (size, size):
            im = im.resize((size, size), Image.NEAREST)
        photo = ImageTk.PhotoImage(im)
    else:
        rgb = rgba[:, :, :3].copy()
        alpha = rgba[:, :, 3] < 128
        rgb[alpha] = (18, 22, 29)
        ppm = f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii") + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm, format="PPM")
    if cache is not None:
        cache[key] = photo
    return photo
from lighting import format_time
from engine import Engine, InventoryController
from pause import PauseMenu


class InventoryModule:
    module_id = "base"
    title = "Модуль"
    def build(self, parent, ui): raise NotImplementedError
    def refresh(self, engine, ui): pass


class CreativeCatalogModule(InventoryModule):
    module_id = "creative_catalog"
    title = "Каталог креатива"

    def __init__(self, rows=2, cols=6):
        self.rows, self.cols = rows, cols
        self.box = None
        self.page_lbl = None
        self.buttons = []

    def build(self, parent, ui):
        self.box = tk.LabelFrame(parent, text=self.title, bg="#1c222b", fg="#9ae6b4", font=("Consolas", 10, "bold"), padx=10, pady=6)
        hdr = tk.Frame(self.box, bg="#1c222b"); hdr.pack(fill="x", pady=(0, 4))
        tk.Button(hdr, text="<", command=lambda: self._turn(-1, ui), bg="#2b6cb0", fg="white", bd=0, width=3).pack(side="left")
        self.page_lbl = tk.Label(hdr, text="", bg="#1c222b", fg="#a0aec0", font=("Consolas", 9, "bold"))
        self.page_lbl.pack(side="left", expand=True)
        tk.Button(hdr, text=">", command=lambda: self._turn(1, ui), bg="#2b6cb0", fg="white", bd=0, width=3).pack(side="right")

        grid = tk.Frame(self.box, bg="#1c222b"); grid.pack()
        self.buttons = []
        for r in range(self.rows):
            for c in range(self.cols):
                idx = r * self.cols + c
                btn = tk.Frame(grid, width=72, height=48, bg="#12161d", highlightbackground="#4a5568", highlightthickness=2)
                btn.grid(row=r, column=c, padx=4, pady=3); btn.pack_propagate(False)
                sw = tk.Label(btn, width=24, height=24, bg="#12161d", bd=0); sw.pack(pady=(3, 1))
                lbl = tk.Label(btn, text="", bg="#12161d", fg="white", font=("Consolas", 7, "bold")); lbl.pack()
                self.buttons.append((btn, sw, lbl, idx))
        return self.box

    def _turn(self, delta, ui):
        ui.ctrl.creative_page = max(0, ui.ctrl.creative_page + delta)
        ui.refresh()

    def refresh(self, engine, ui):
        if engine.game_mode != "creative":
            self.box.pack_forget()
            return
        if not self.box.winfo_ismapped():
            self.box.pack(pady=4, fill="x", before=ui.modules_container.winfo_children()[1])
        items = ui.ctrl.get_creative_items()
        per_page = self.rows * self.cols
        max_p = max(0, (len(items) - 1) // per_page)
        ui.ctrl.creative_page = max(0, min(max_p, ui.ctrl.creative_page))
        self.page_lbl.config(text=f"Стр. {ui.ctrl.creative_page + 1}/{max_p + 1}")
        chunk = items[ui.ctrl.creative_page * per_page:(ui.ctrl.creative_page + 1) * per_page]
        for btn, sw, lbl, idx in self.buttons:
            if idx < len(chunk):
                it = chunk[idx]
                icon = _make_tk_icon(engine, it.id, 24, ui.icon_cache)
                if icon is not None:
                    sw.config(image=icon, bg="#12161d")
                    sw.image = icon
                else:
                    r, g, b = it.color
                    sw.config(image="", bg=f"#{r:02x}{g:02x}{b:02x}")
                lbl.config(text=it.name[:9], fg="white")
                for w in (btn, sw, lbl):
                    w.bind("<Button-1>", lambda e, iid=it.id: (ui.ctrl.on_creative_click(iid, False), ui.refresh()))
                    w.bind("<Button-3>", lambda e, iid=it.id: (ui.ctrl.on_creative_click(iid, True), ui.refresh()))
                    w.bind("<Enter>", lambda e, item=it: ui.hint_lbl.config(text=f"Креатив [ID {item.id}] {item.name} — ЛКМ: стак | ПКМ: 1 шт"))
            else:
                sw.config(image="", bg="#12161d"); lbl.config(text="", fg="#718096")
                for w in (btn, sw, lbl):
                    w.unbind("<Button-1>"); w.unbind("<Button-3>"); w.unbind("<Enter>")


class StorageGridModule(InventoryModule):
    module_id = "storage"
    title = "Инвентарь"

    def __init__(self, title="Инвентарь (3x6)", rows=3, cols=6, base_idx=6, slot_size=(72, 52)):
        self.title = title
        self.rows, self.cols, self.base_idx = rows, cols, base_idx
        self.buttons = []
        self._sw, self._sh = slot_size

    def build(self, parent, ui):
        box = tk.LabelFrame(parent, text=self.title, bg="#1c222b", fg="#cbd5e0", font=("Consolas", 10, "bold"), padx=10, pady=6)
        box.pack(pady=4, fill="x")
        grid = tk.Frame(box, bg="#1c222b"); grid.pack()
        self.buttons = []
        for r in range(self.rows):
            for c in range(self.cols):
                idx = self.base_idx + r * self.cols + c
                btn = tk.Frame(grid, width=self._sw, height=self._sh, bg="#12161d", highlightbackground="#4a5568", highlightthickness=2)
                btn.grid(row=r, column=c, padx=4, pady=3); btn.pack_propagate(False)
                sw = tk.Label(btn, width=24, height=24, bg="#12161d", bd=0); sw.pack(pady=(4, 1))
                lbl = tk.Label(btn, text="", bg="#12161d", fg="white", font=("Consolas", 8, "bold")); lbl.pack()
                for w in (btn, sw, lbl):
                    w.bind("<Button-1>", lambda e, i=idx: ui.on_slot_click(i, right=False))
                    w.bind("<Button-3>", lambda e, i=idx: ui.on_slot_click(i, right=True))
                    w.bind("<Enter>", lambda e, i=idx: ui.on_slot_hover(i))
                self.buttons.append((btn, sw, lbl))
        return box

    def refresh(self, engine, ui):
        for off, (btn, sw, lbl) in enumerate(self.buttons):
            idx = self.base_idx + off
            slot = ui.ctrl._get(idx)
            is_hot = idx < ui.ctrl.HOTBAR_N
            active = is_hot and idx == engine.active_slot
            btn.config(highlightbackground="#63b3ed" if active else ("#f6ad55" if is_hot else "#4a5568"),
                       highlightthickness=3 if active else 2)
            key_lbl = f"[{idx + 1}]" if is_hot else f"[{idx - ui.ctrl.HOTBAR_N + 1}]"
            if slot is None or slot["count"] <= 0:
                sw.config(image="", bg="#12161d"); lbl.config(text=f"{key_lbl} пусто", fg="#718096")
            else:
                it = ITEMS.get(slot["item_id"])
                icon = _make_tk_icon(engine, slot["item_id"], 24, ui.icon_cache)
                if icon is not None:
                    sw.config(image=icon, bg="#12161d")
                    sw.image = icon
                else:
                    r, g, b = it.color if it else (200, 200, 200)
                    sw.config(image="", bg=f"#{r:02x}{g:02x}{b:02x}")
                lbl.config(text=f"{(it.name[:8] if it else '#' + str(slot['item_id']))} x{slot['count']}", fg="white")


class InfoModule(InventoryModule):
    module_id = "player_info"
    title = "Сводка / Модули"
    def __init__(self): self.lbl = None
    def build(self, parent, ui):
        box = tk.LabelFrame(parent, text=self.title, bg="#1c222b", fg="#cbd5e0", font=("Consolas", 9, "bold"), padx=10, pady=4)
        box.pack(pady=4, fill="x")
        self.lbl = tk.Label(box, text="", bg="#1c222b", fg="#a0aec0", font=("Consolas", 9), justify="left")
        self.lbl.pack(anchor="w")
        return box
    def refresh(self, engine, ui):
        if self.lbl:
            self.lbl.config(text=f"Режим: {engine.game_mode} | HP: {engine.hp:.1f}/{engine.max_hp:.0f} | X={engine.x:.1f} Y={engine.y:.1f} Z={engine.z - engine.eye_height:.1f}")


class CraftingModule(InventoryModule):
    module_id = "crafting"
    title = "Крафт 2×2"

    def __init__(self):
        self.buttons = []
        self.res_btn = None
        self.res_icon = None
        self.res_lbl = None

    def build(self, parent, ui):
        box = tk.LabelFrame(parent, text=self.title, bg="#1c222b", fg="#90cdf4", font=("Consolas", 10, "bold"), padx=10, pady=8)
        box.pack(fill="y", anchor="n")
        row_wrap = tk.Frame(box, bg="#1c222b")
        row_wrap.pack()
        grid = tk.Frame(row_wrap, bg="#1c222b")
        grid.pack(side="left")
        self.buttons = []
        for r in range(2):
            for c in range(2):
                idx = r * 2 + c
                btn = tk.Frame(grid, width=48, height=48, bg="#12161d", highlightbackground="#4a5568", highlightthickness=2)
                btn.grid(row=r, column=c, padx=3, pady=3)
                btn.pack_propagate(False)
                sw = tk.Label(btn, width=24, height=24, bg="#12161d", bd=0)
                sw.pack(pady=(4, 0))
                lbl = tk.Label(btn, text="", bg="#12161d", fg="white", font=("Consolas", 7, "bold"))
                lbl.pack()
                for w in (btn, sw, lbl):
                    w.bind("<Button-1>", lambda e, i=idx: (ui.ctrl.on_craft_slot_click(i, False), ui.refresh()))
                    w.bind("<Button-3>", lambda e, i=idx: (ui.ctrl.on_craft_slot_click(i, True), ui.refresh()))
                    w.bind("<Enter>", lambda e, i=idx: ui.on_craft_hover(i))
                self.buttons.append((btn, sw, lbl))

        tk.Label(row_wrap, text="→", bg="#1c222b", fg="#a0aec0", font=("Consolas", 18, "bold"), padx=8).pack(side="left")

        res_wrap = tk.Frame(row_wrap, bg="#1c222b")
        res_wrap.pack(side="left")
        tk.Label(res_wrap, text="Итог", bg="#1c222b", fg="#9ae6b4", font=("Consolas", 8, "bold")).pack(pady=(0, 2))
        self.res_btn = tk.Frame(res_wrap, width=54, height=54, bg="#12161d", highlightbackground="#4a5568", highlightthickness=2)
        self.res_btn.pack()
        self.res_btn.pack_propagate(False)
        self.res_icon = tk.Label(self.res_btn, width=28, height=28, bg="#12161d", bd=0)
        self.res_icon.pack(pady=(4, 0))
        self.res_lbl = tk.Label(self.res_btn, text="", bg="#12161d", fg="white", font=("Consolas", 8, "bold"))
        self.res_lbl.pack()
        for w in (self.res_btn, self.res_icon, self.res_lbl):
            w.bind("<Button-1>", lambda e: (ui.ctrl.on_craft_result_click(False), ui.refresh()))
            w.bind("<Button-3>", lambda e: (ui.ctrl.on_craft_result_click(True), ui.refresh()))
            w.bind("<Enter>", lambda e: ui.on_craft_result_hover())
        return box

    def refresh(self, engine, ui):
        ui.ctrl.update_craft_result()
        for idx, (btn, sw, lbl) in enumerate(self.buttons):
            sl = ui.ctrl.craft_grid[idx]
            if sl is None or sl["count"] <= 0:
                sw.config(image="", bg="#12161d")
                lbl.config(text="")
            else:
                icon = _make_tk_icon(engine, sl["item_id"], 24, ui.icon_cache)
                if icon is not None:
                    sw.config(image=icon, bg="#12161d")
                    sw.image = icon
                else:
                    sw.config(image="", bg="#4a5568")
                lbl.config(text=f"x{sl['count']}", fg="white")

        res = ui.ctrl.craft_result
        if res is None:
            self.res_btn.config(bg="#12161d", highlightbackground="#4a5568", highlightthickness=2)
            self.res_icon.config(image="", bg="#12161d")
            self.res_lbl.config(text="")
        else:
            self.res_btn.config(bg="#121c18", highlightbackground="#9ae6b4", highlightthickness=3)
            icon = _make_tk_icon(engine, res["item_id"], 28, ui.icon_cache)
            if icon is not None:
                self.res_icon.config(image=icon, bg="#121c18")
                self.res_icon.image = icon
            self.res_lbl.config(text=f"x{res['count']}", fg="white", bg="#121c18")


class InventoryWindow:
    def __init__(self, root, engine, on_close):
        self.ctrl = InventoryController(engine)
        self.engine, self.on_close = engine, on_close
        self.modules = []
        self.icon_cache = {}
        self.panel = tk.Frame(root, bg="#161b22", highlightbackground="#4a5568", highlightthickness=2, padx=14, pady=10)
        hdr = tk.Frame(self.panel, bg="#161b22"); hdr.pack(fill="x")
        tk.Label(hdr, text="ИНВЕНТАРЬ + КРАФТ", bg="#161b22", fg="white", font=("Consolas", 13, "bold")).pack(side="left")
        tk.Button(hdr, text="✕", command=self.close, bg="#742a2a", fg="white", font=("Consolas", 9, "bold"), bd=0, padx=6).pack(side="right")
        self.held_lbl = tk.Label(self.panel, text="", bg="#161b22", fg="#f6ad55", font=("Consolas", 9, "bold")); self.held_lbl.pack(anchor="w", pady=(2, 2))
        body = tk.Frame(self.panel, bg="#161b22"); body.pack(fill="both", expand=True)
        self.modules_container = tk.Frame(body, bg="#161b22"); self.modules_container.pack(side="left", fill="both", expand=True)
        self.side_container = tk.Frame(body, bg="#161b22", padx=10); self.side_container.pack(side="left", fill="y", anchor="n")
        self.hint_lbl = tk.Label(self.panel, text="ЛКМ — взять/положить | ПКМ — делить/1 шт | I / Tab / Esc — закрыть", bg="#161b22", fg="#a0aec0", font=("Consolas", 8)); self.hint_lbl.pack(pady=(4, 0))
        self.add_module(CreativeCatalogModule())
        self.add_module(StorageGridModule(title="Хотбар (1x6)", rows=1, cols=6, base_idx=0))
        self.add_module(StorageGridModule(title="Инвентарь (3x6)", rows=3, cols=6, base_idx=6))
        self.add_module(InfoModule())
        self.craft_mod = CraftingModule()
        self.craft_mod.build(self.side_container, self)
        self.modules.append(self.craft_mod)

    @property
    def is_open(self): return self.ctrl.is_open
    def add_module(self, m): m.build(self.modules_container, self); self.modules.append(m); return m
    def open(self): self.ctrl.is_open = True; self.refresh(); self.panel.place(relx=0.5, rely=0.47, anchor="center")
    def close(self):
        if not self.ctrl.is_open: return
        self.ctrl.close(); self.panel.place_forget(); self.on_close()
    def refresh(self):
        if not self.ctrl.is_open: return
        h = self.ctrl.held
        self.held_lbl.config(text="В руке (курсор): ничего" if h is None else f"В руке (курсор): [ID {h['item_id']}] {ITEMS[h['item_id']].name if h['item_id'] in ITEMS else '?'} x{h['count']}")
        for m in self.modules: m.refresh(self.engine, self)
    def on_slot_hover(self, idx):
        sl = self.ctrl._get(idx)
        self.hint_lbl.config(text=f"Слот {idx + 1}: пусто" if sl is None else f"Слот {idx + 1}: [ID {sl['item_id']}] {ITEMS[sl['item_id']].name if sl['item_id'] in ITEMS else '?'} x{sl['count']}")
    def on_craft_hover(self, idx):
        sl = self.ctrl.craft_grid[idx]
        self.hint_lbl.config(text=f"Крафт {idx + 1}: пусто" if sl is None else f"Крафт {idx + 1}: [ID {sl['item_id']}] {ITEMS[sl['item_id']].name if sl['item_id'] in ITEMS else '?'} x{sl['count']}")
    def on_craft_result_hover(self):
        res = self.ctrl.craft_result
        if res is None:
            self.hint_lbl.config(text="Результат крафта (рецептов пока нет)")
        else:
            it = ITEMS.get(res["item_id"])
            self.hint_lbl.config(text=f"Результат: [ID {res['item_id']}] {it.name if it else '?'} x{res['count']}")
    def on_slot_click(self, idx, right=False):
        self.ctrl.on_slot_click(idx, right=right); self.refresh()


def start_game_tk(root, world, save_data=None, on_exit=None):
    for w in root.winfo_children(): w.destroy()
    engine = Engine(world, save_data=save_data)
    vw, vh, scale = GRAPHICS_SETTINGS["view_w"], GRAPHICS_SETTINGS["view_h"], GRAPHICS_SETTINGS["scale"]
    cw, ch = vw * scale, vh * scale
    wname = world.save_meta.get("name", world.status_text()) if world.save_meta else world.status_text()
    root.title(f"Rift Prism — {wname} ({world.status_text()}) [{engine.backend_label}]")
    root.geometry(f"{cw}x{ch + 24}")

    canvas = tk.Canvas(root, width=cw, height=ch, bg="black", highlightthickness=0); canvas.pack()
    info = tk.Label(root, text="", bg="black", fg="white", font=("Consolas", 9)); info.pack(fill="x")
    ppm_header = f"P6\n{cw} {ch}\n255\n".encode("ascii")
    display_img = tk.PhotoImage(data=ppm_header + np.zeros((ch, cw, 3), dtype=np.uint8).tobytes(), format="PPM")
    canvas.create_image(0, 0, anchor="nw", image=display_img); canvas.image = display_img

    ss, gap, bgap = max(42, min(56, cw // 13)), 6, 12
    sx0 = (cw - (ss + bgap + 6 * ss + 5 * gap)) // 2
    sy0 = ch - ss - 12

    hp_bg = canvas.create_rectangle(sx0, sy0 - 18, sx0 + 180, sy0 - 5, fill="#12161d", outline="#a0aec0")
    hp_fill = canvas.create_rectangle(sx0 + 1, sy0 - 17, sx0 + 179, sy0 - 6, fill="#48bb78", outline="")
    hp_txt_id = canvas.create_text(sx0 + 188, sy0 - 11, anchor="w", text="HP 20.0/20", fill="white", font=("Consolas", 8, "bold"))

    hud_slot0 = {
        "bg": canvas.create_rectangle(sx0, sy0, sx0 + ss, sy0 + ss, fill="#2b1b17", outline="#f6ad55", width=2),
        "key": canvas.create_text(sx0 + 5, sy0 + 4, anchor="nw", text="~", fill="#cbd5e0", font=("Consolas", 8, "bold")),
        "status": canvas.create_text(sx0 + ss // 2, sy0 + ss // 2 + 4, text="ОГОНЬ\nВКЛ", fill="#feb2b2", font=("Consolas", 8, "bold"), justify="center"),
    }
    hud_slots = []
    pad = max(10, ss // 4)
    for i in range(6):
        rx = sx0 + ss + bgap + i * (ss + gap)
        hud_slots.append({
            "bg": canvas.create_rectangle(rx, sy0, rx + ss, sy0 + ss, fill="#1a202c", outline="#4a5568", width=2),
            "icon": canvas.create_image(rx + ss // 2, sy0 + ss // 2 - 1, state="hidden"),
            "key": canvas.create_text(rx + 5, sy0 + 4, anchor="nw", text=str(i + 1), fill="#a0aec0", font=("Consolas", 8, "bold")),
            "count": canvas.create_text(rx + ss - 4, sy0 + ss - 3, anchor="se", text="", fill="white", font=("Consolas", 9, "bold")),
        })
    mouse_hint_id = canvas.create_text(cw // 2, 16, text="Enter/T — чат | M — карта | ] — миникарта | I/Tab — инв. | F5 — вид", fill="#e2e8f0", font=("Consolas", 9, "bold"))
    chat_box_id = canvas.create_rectangle(10, sy0 - 48, min(cw - 20, 480), sy0 - 24, fill="#10161e", outline="#63b3ed", width=2, state="hidden")
    chat_in_id = canvas.create_text(16, sy0 - 36, anchor="w", text="", fill="white", font=("Consolas", 9, "bold"), state="hidden")
    chat_log_id = canvas.create_text(14, sy0 - 54, anchor="sw", text="", fill="#e2e8f0", font=("Consolas", 9), justify="left", state="hidden")

    keys, fire_held, mouse_locked, rmb_drag_last, map_drag_last = set(), False, False, None, None
    last_time, fps_smooth = time.perf_counter(), 0.0
    inv_ui = InventoryWindow(root, engine, on_close=lambda: root.focus_force())
    closed_flag = False

    def cleanup_and_menu():
        nonlocal closed_flag
        if closed_flag:
            return
        closed_flag = True
        pause_menu.close(silent=True)
        inv_ui.close()
        engine.close()
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        if on_exit:
            on_exit()

    pause_menu = PauseMenu(root, on_resume=lambda: root.focus_force(), on_quit_to_menu=cleanup_and_menu)

    def on_wm_delete():
        nonlocal closed_flag
        if not closed_flag:
            closed_flag = True
            inv_ui.close()
            engine.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_wm_delete)

    def set_mouse_lock(locked):
        nonlocal mouse_locked, fire_held
        mouse_locked = locked
        canvas.config(cursor="none" if locked else "")
        canvas.itemconfig(mouse_hint_id, state="hidden" if locked else "normal")
        if locked: canvas.event_generate("<Motion>", warp=True, x=cw // 2, y=ch // 2)
        else: fire_held = False

    def key_down(event):
        nonlocal fire_held
        if engine.chat.is_open:
            if event.keysym == "Escape":
                engine.chat.close()
            elif event.keysym in ("Return", "KP_Enter"):
                engine.chat.submit()
            elif event.keysym == "BackSpace":
                engine.chat.backspace()
            elif event.keysym == "Up":
                engine.chat.history_prev()
            elif event.keysym == "Down":
                engine.chat.history_next()
            elif event.char:
                engine.chat.handle_char(event.char)
            return "break"

        key = normalize_key(event); rep = key in keys or event.keysym in keys
        if event.keysym == "F5" and not rep and not engine.map_open: engine.toggle_camera_mode(); return "break"
        if event.keysym == "F6" and not rep: engine.save_game(notify=True); return "break"
        if event.keysym == "F7" and not rep: engine.reload_lua(); return "break"
        if (event.keysym == "Tab" or key == "i") and not rep and not engine.map_open and not pause_menu.is_open:
            if inv_ui.is_open: inv_ui.close()
            else: keys.clear(); fire_held = False; set_mouse_lock(False); inv_ui.open()
            return "break"
        if event.keysym == "Escape" and not rep:
            if inv_ui.is_open: inv_ui.close()
            elif engine.map_open: engine.toggle_map()
            elif pause_menu.is_open: pause_menu.close()
            elif mouse_locked: set_mouse_lock(False)
            else: keys.clear(); fire_held = False; set_mouse_lock(False); pause_menu.open()
            return "break"
        if inv_ui.is_open or pause_menu.is_open: return
        if not engine.map_open and not rep and (event.keysym in ("Return", "KP_Enter") or key == "t" or event.char == "/"):
            keys.clear(); fire_held = False; set_mouse_lock(False)
            engine.chat.open(prefill="/" if event.char == "/" else "")
            return "break"
        if event.keysym in ("Shift_L", "Shift_R"):
            keys.add("Shift"); return
        if event.keysym in ("Control_L", "Control_R"):
            keys.add("Ctrl"); return
        keys.add(key)
        if key == "m" and not rep:
            engine.toggle_map()
            if engine.map_open:
                fire_held = False
                set_mouse_lock(False)
            return "break"
        if key == "rbracket" and not rep:
            engine.toggle_minimap()
            return "break"
        if engine.map_open:
            if key in ("plus", "equal") and not rep: engine.zoom_map(1.25)
            if key == "minus" and not rep: engine.zoom_map(1.0 / 1.25)
            return
        if key == "tilde" and not rep: engine.shooting_enabled = not engine.shooting_enabled; engine.hud_dirty = True; return "break"
        if key in ("1", "2", "3", "4", "5", "6") and not rep: engine.active_slot = int(key) - 1; engine.hud_dirty = True
        if key == "f" and not rep: engine.drop_active_slot()
        if key == "g" and not rep: engine.fly = not engine.fly

    def key_up(event):
        if event.keysym in ("Shift_L", "Shift_R"): keys.discard("Shift")
        if event.keysym in ("Control_L", "Control_R"): keys.discard("Ctrl")
        keys.discard(normalize_key(event)); keys.discard(event.keysym); keys.discard(event.keysym.lower())
        ch_u = (event.char or "").lower()
        if ch_u in KEY_ALIASES: keys.discard(KEY_ALIASES[ch_u])

    def on_lmb_d(e):
        nonlocal fire_held, map_drag_last
        if inv_ui.is_open or pause_menu.is_open or engine.chat.is_open: return
        root.focus_force()
        if engine.map_open:
            map_drag_last = (e.x, e.y)
            return
        if not mouse_locked: set_mouse_lock(True)
        else: fire_held = True
    def on_lmb_u(e):
        nonlocal fire_held, map_drag_last
        fire_held = False
        map_drag_last = None
    def on_lmb_m(e):
        nonlocal map_drag_last
        if engine.map_open and map_drag_last is not None:
            engine.pan_map(e.x - map_drag_last[0], e.y - map_drag_last[1])
            map_drag_last = (e.x, e.y)
    def on_wheel(e):
        if engine.map_open and not pause_menu.is_open:
            engine.zoom_map(1.20 if e.delta > 0 else (1.0 / 1.20))
        elif not pause_menu.is_open and not inv_ui.is_open and not engine.chat.is_open and e.delta != 0:
            engine.active_slot = (engine.active_slot - (1 if e.delta > 0 else -1)) % 6
            engine.hud_dirty = True
    def on_rmb_d(e):
        nonlocal rmb_drag_last
        if inv_ui.is_open or pause_menu.is_open or engine.map_open or engine.chat.is_open: return
        rmb_drag_last = (e.x, e.y)
        if mouse_locked:
            engine.use_active_slot(ctrl=bool(e.state & 0x0004) or ("Ctrl" in keys))
    def on_rmb_u(e): nonlocal rmb_drag_last; rmb_drag_last = None
    def on_rmb_m(e):
        nonlocal rmb_drag_last
        if mouse_locked or inv_ui.is_open or engine.map_open or engine.chat.is_open: return
        if rmb_drag_last:
            sens = GRAPHICS_SETTINGS["mouse_sens"]
            engine.yaw += (e.x - rmb_drag_last[0]) * sens
            engine.pitch = max(-89.0, min(89.0, engine.pitch - math.degrees((e.y - rmb_drag_last[1]) * sens)))
        rmb_drag_last = (e.x, e.y)

    canvas.bind("<B1-Motion>", on_lmb_m); canvas.bind("<B3-Motion>", on_rmb_m)
    canvas.bind("<ButtonPress-1>", on_lmb_d); canvas.bind("<ButtonRelease-1>", on_lmb_u)
    canvas.bind("<ButtonPress-3>", on_rmb_d); canvas.bind("<ButtonRelease-3>", on_rmb_u)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<ButtonPress-2>", lambda e: engine.pick_block())
    root.bind("<KeyPress>", key_down); root.bind("<KeyRelease>", key_up)
    root.bind("<FocusOut>", lambda e: (keys.clear(), set_mouse_lock(False) if mouse_locked else None))
    root.focus_force()

    def loop():
        nonlocal last_time, fps_smooth
        if closed_flag or not root.winfo_exists():
            return
        t0 = time.perf_counter(); dt = min(0.05, t0 - last_time); last_time = t0
        if not pause_menu.is_open:
            if inv_ui.is_open:
                engine.step(dt, set(), fire_held=False)
            else:
                if mouse_locked and not engine.map_open and not engine.chat.is_open:
                    dx = (canvas.winfo_pointerx() - canvas.winfo_rootx()) - cw // 2
                    dy = (canvas.winfo_pointery() - canvas.winfo_rooty()) - ch // 2
                    if dx or dy:
                        sens = GRAPHICS_SETTINGS["mouse_sens"]
                        engine.yaw += dx * sens; engine.pitch = max(-89.0, min(89.0, engine.pitch - math.degrees(dy * sens)))
                        canvas.event_generate("<Motion>", warp=True, x=cw // 2, y=ch // 2)
                engine.step(dt, keys, fire_held=fire_held)

        if engine.map_open:
            scaled = engine.render_world_map_array(cw, ch)
        else:
            frame = engine.render()
            scaled = (np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1) if scale > 1 else frame).copy()
            if engine.minimap_enabled and not pause_menu.is_open:
                mm_sz = max(96, min(144, cw // 5))
                mm = engine.render_minimap_array(size=mm_sz, radius_blocks=24.0)
                mx, my = cw - mm_sz - 10, 10
                if mx >= 2 and my + mm_sz + 2 < ch:
                    scaled[my - 2:my + mm_sz + 2, mx - 2:mx + mm_sz + 2] = (99, 179, 237)
                    scaled[my:my + mm_sz, mx:mx + mm_sz] = mm

        display_img.configure(data=ppm_header + scaled.tobytes())
        if engine.hud_dirty or engine.chat.is_open or engine.chat.visible_messages():
            engine.hud_dirty = False
            if engine.game_mode == "creative":
                canvas.itemconfig(hp_bg, state="hidden"); canvas.itemconfig(hp_fill, state="hidden")
                canvas.itemconfig(hp_txt_id, text="РЕЖИМ: ТВОРЧЕСТВО", fill="#9ae6b4")
                canvas.coords(hp_txt_id, sx0, sy0 - 11)
            else:
                canvas.itemconfig(hp_bg, state="normal"); canvas.itemconfig(hp_fill, state="normal")
                ratio = max(0.0, min(1.0, engine.hp / max(1.0, engine.max_hp)))
                fill_c = "#48bb78" if ratio > 0.5 else ("#ecc94b" if ratio > 0.25 else "#e53e3e")
                canvas.coords(hp_fill, sx0 + 1, sy0 - 17, sx0 + 1 + int(178 * ratio), sy0 - 6)
                canvas.itemconfig(hp_fill, fill=fill_c)
                canvas.coords(hp_txt_id, sx0 + 188, sy0 - 11)
                canvas.itemconfig(hp_txt_id, text=f"HP {engine.hp:.1f}/{engine.max_hp:.0f}", fill="white")

            vis_m = engine.chat.visible_messages()
            if vis_m:
                canvas.itemconfig(chat_log_id, state="normal", text="\n".join(m[1] for m in vis_m))
            else:
                canvas.itemconfig(chat_log_id, state="hidden")
            if engine.chat.is_open:
                canvas.itemconfig(chat_box_id, state="normal")
                canvas.itemconfig(chat_in_id, state="normal", text=f"> {engine.chat.input_text[-55:]}_")
            else:
                canvas.itemconfig(chat_box_id, state="hidden")
                canvas.itemconfig(chat_in_id, state="hidden")

            canvas.itemconfig(hud_slot0["bg"], fill="#4a1e18" if engine.shooting_enabled else "#1a202c", outline="#f6ad55" if engine.shooting_enabled else "#4a5568")
            canvas.itemconfig(hud_slot0["status"], text="ОГОНЬ\nВКЛ" if engine.shooting_enabled else "ОГОНЬ\nВЫКЛ", fill="#feb2b2" if engine.shooting_enabled else "#718096")
            for i in range(6):
                ui, sl = hud_slots[i], engine.hotbar[i]
                canvas.itemconfig(ui["bg"], outline="#63b3ed" if i == engine.active_slot else "#4a5568", width=3 if i == engine.active_slot else 2)
                if sl is None or sl["count"] <= 0:
                    canvas.itemconfig(ui["icon"], state="hidden"); canvas.itemconfig(ui["count"], text="")
                else:
                    icon = _make_tk_icon(engine, sl["item_id"], max(24, ss - 16), inv_ui.icon_cache)
                    if icon is not None:
                        canvas.itemconfig(ui["icon"], state="normal", image=icon)
                    canvas.itemconfig(ui["count"], text=str(sl["count"]))

        elapsed = time.perf_counter() - t0
        fps = 1.0 / max(0.001, elapsed)
        fps_smooth = fps if fps_smooth == 0 else fps_smooth * 0.85 + fps * 0.15
        if engine.map_open:
            info.config(text=f"КАРТА МИРА (M — закрыть) | Зум: {engine.map_zoom:.2f}x | Чанков: {max(1, len(world.explored_chunks))} | X:{engine.x:.0f} Y:{engine.y:.0f} Z:{engine.z - engine.eye_height:.0f}")
        else:
            mode = {0: "3-е лицо", 1: "1-е лицо"}.get(engine.camera_mode, "1-е лицо")
            banner = f" | {engine.status_banner}" if engine.status_banner_timer > 0 else " | [F6] Сохр."
            info.config(text=f"{engine.backend_label} | FPS: {fps_smooth:.1f} | {format_time(engine.time_of_day)} | {mode}(F5) | {world.status_text()} | X:{engine.x:.0f} Y:{engine.y:.0f} Z:{engine.z - engine.eye_height:.0f}{banner}")
        root.after(max(5, 16 - int(elapsed * 1000)), loop)

    loop()