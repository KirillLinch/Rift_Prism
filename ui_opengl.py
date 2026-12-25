# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import time

try:
    import moderngl
except ImportError:
    moderngl = None

try:
    import pygame
except ImportError:
    pygame = None

from config import GRAPHICS_SETTINGS, RUNTIME_STATE
from registry import BLOCKS, ITEMS
from lighting import format_time
from engine import Engine, InventoryController
from settings_ui import open_settings_window


def run_opengl_game(root, world, save_data=None, on_exit=None, on_fallback_tk=None):
    vw, vh, scale = GRAPHICS_SETTINGS["view_w"], GRAPHICS_SETTINGS["view_h"], GRAPHICS_SETTINGS["scale"]
    cw, ch = vw * scale, vh * scale

    root.withdraw()
    try:
        pygame.init()
        pygame.font.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        vsync_flag = 1 if GRAPHICS_SETTINGS["vsync"] else 0
        try:
            pygame.display.set_mode((cw, ch), pygame.OPENGL | pygame.DOUBLEBUF, vsync=vsync_flag)
        except TypeError:
            pygame.display.set_mode((cw, ch), pygame.OPENGL | pygame.DOUBLEBUF)
        ctx = moderngl.create_context()
    except Exception as exc:
        RUNTIME_STATE["last_gpu_error"] = f"OpenGL window fail: {type(exc).__name__}: {exc}"
        print("[GPU ERROR]", RUNTIME_STATE["last_gpu_error"])
        try:
            pygame.quit()
        except Exception:
            pass
        root.deiconify()
        if on_fallback_tk:
            on_fallback_tk()
        return

    engine = Engine(world, gl_ctx=ctx, init_gpu=True, save_data=save_data)
    if engine.gpu is None:
        try:
            pygame.quit()
        except Exception:
            pass
        root.deiconify()
        if on_fallback_tk:
            on_fallback_tk()
        return

    wname = world.save_meta.get("name", world.status_text()) if world.save_meta else world.status_text()
    pygame.display.set_caption(f"Rift Prism — {wname} ({world.status_text()}) [{engine.backend_label}]")
    hud_surf = pygame.Surface((cw, ch), pygame.SRCALPHA)
    hud_tex = ctx.texture((cw, ch), 4, alignment=1, dtype="f1")
    hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    tobytes = getattr(pygame.image, "tobytes", pygame.image.tostring)

    f_sm = pygame.font.SysFont("Consolas", 13, bold=True)
    f_md = pygame.font.SysFont("Consolas", 15, bold=True)
    f_lg = pygame.font.SysFont("Consolas", 18, bold=True)

    inv_ctrl = InventoryController(engine)
    mouse_locked, fire_held, running = False, False, True
    paused = False
    settings_win = [None]
    last_time, last_hud_t, fps_smooth = time.perf_counter(), 0.0, 0.0
    inv_rects = []
    craft_rects = []
    craft_result_rect = [None]
    creative_rects = []
    creative_nav_rects = []
    pause_rects = []
    hover_creative_id = [None]
    hover_craft_result = [False]
    icon_cache = {}

    def get_item_surface(item_id, size):
        it = ITEMS.get(int(item_id))
        if it is None or engine.tex_lib is None:
            return None
        key = (int(item_id), int(size), engine.tex_lib.version)
        surf = icon_cache.get(key)
        if surf is not None:
            return surf
        rgba = engine.tex_lib.get_item_icon_rgba(it, BLOCKS)
        raw_s = pygame.image.frombuffer(rgba.tobytes(), (rgba.shape[1], rgba.shape[0]), "RGBA").convert_alpha()
        surf = raw_s if (raw_s.get_width() == size and raw_s.get_height() == size) else pygame.transform.scale(raw_s, (size, size))
        icon_cache[key] = surf
        return surf

    def blit_item_icon(item_id, cx_i, cy_i, size):
        surf = get_item_surface(item_id, size)
        if surf is not None:
            hud_surf.blit(surf, (cx_i - size // 2, cy_i - size // 2))
            return
        it = ITEMS.get(int(item_id))
        col = it.color if it else (200, 200, 200)
        pygame.draw.rect(hud_surf, (*col, 255), (cx_i - size // 2, cy_i - size // 2, size, size))
        pygame.draw.rect(hud_surf, (220, 230, 240, 255), (cx_i - size // 2, cy_i - size // 2, size, size), 1)

    def open_pause():
        nonlocal paused, fire_held
        paused = True
        fire_held = False
        set_grab(False)

    def resume_pause():
        nonlocal paused
        paused = False

    def quit_to_menu():
        nonlocal running
        running = False

    def open_settings():
        try:
            if settings_win[0] is not None:
                try:
                    if settings_win[0].winfo_exists():
                        settings_win[0].lift()
                        settings_win[0].focus_force()
                        return
                except Exception:
                    settings_win[0] = None
            win = open_settings_window(root)
            settings_win[0] = win
            try:
                win.lift()
                win.attributes("-topmost", True)
                win.after(80, lambda: win.attributes("-topmost", False))
                win.focus_force()
            except Exception:
                pass
            root.update()
        except Exception as exc:
            print("[SETTINGS ERROR]", type(exc).__name__, exc)

    def set_grab(locked):
        nonlocal mouse_locked, fire_held
        mouse_locked = locked
        pygame.event.set_grab(locked)
        pygame.mouse.set_visible(not locked)
        if locked:
            pygame.mouse.get_rel()
        else:
            fire_held = False
        engine.hud_dirty = True

    def redraw_hud():
        nonlocal inv_rects, craft_rects, creative_rects, creative_nav_rects
        hud_surf.fill((0, 0, 0, 0))
        inv_rects = []
        craft_rects = []
        craft_result_rect[0] = None
        creative_rects = []
        creative_nav_rects = []
        pause_rects[:] = []

        if engine.map_open:
            map_arr = engine.render_world_map_array(cw, ch)
            map_surf = pygame.image.frombuffer(map_arr.tobytes(), (cw, ch), "RGB")
            hud_surf.blit(map_surf, (0, 0))
            explored_n = max(1, len(world.explored_chunks))
            pygame.draw.rect(hud_surf, (10, 14, 20, 210), (0, 0, cw, 28))
            hud_surf.blit(
                f_sm.render(
                    f"КАРТА МИРА | Чанков: {explored_n} | Масштаб: {engine.map_zoom:.2f}x | X:{engine.x:.0f} Y:{engine.y:.0f} Z:{engine.z - engine.eye_height:.0f}",
                    True, (235, 240, 248)
                ),
                (10, 6),
            )
            pygame.draw.rect(hud_surf, (10, 14, 20, 210), (0, ch - 26, cw, 26))
            hint_m = f_sm.render("M / Esc — закрыть | Колёсико — масштаб | ЛКМ/ПКМ/WASD — сдвиг | Пробел — к игроку", True, (255, 235, 160))
            hud_surf.blit(hint_m, ((cw - hint_m.get_width()) // 2, ch - 21))
        else:
            cx, cy = cw // 2, ch // 2
            ch_col = (255, 235, 190, 235) if engine.shooting_enabled else (180, 190, 200, 190)
            pygame.draw.line(hud_surf, ch_col, (cx - 8, cy), (cx + 8, cy), 2)
            pygame.draw.line(hud_surf, ch_col, (cx, cy - 8), (cx, cy + 8), 2)

            mode_n = {0: "3-е лицо", 1: "1-е лицо"}.get(engine.camera_mode, "1-е лицо")
            hp_txt = ""
            if engine.hit_timer > 0 and engine.hit_cell is not None:
                hx, hy, hz = engine.hit_cell
                bid, _ = world.get_voxel(hx, hy, hz)
                if bid > 0:
                    bn = BLOCKS[bid].name if bid in BLOCKS else "?"
                    hp_txt = f" | {bn}"

            top_txt = (
                f"{engine.backend_label} | FPS: {fps_smooth:.0f} | {format_time(engine.time_of_day)} | "
                f"{mode_n}(F5) | Угол: {engine.pitch:+.0f}° | Огонь(~): {'ВКЛ' if engine.shooting_enabled else 'ВЫКЛ'}{hp_txt}"
            )
            pygame.draw.rect(hud_surf, (10, 14, 20, 175), (0, 0, cw, 26))
            hud_surf.blit(f_sm.render(top_txt, True, (235, 240, 248)), (10, 5))

            if engine.minimap_enabled and not paused:
                mm_sz = max(112, min(160, cw // 5))
                mm_arr = engine.render_minimap_array(size=mm_sz, radius_blocks=24.0)
                mm_surf = pygame.image.frombuffer(mm_arr.tobytes(), (mm_sz, mm_sz), "RGB")
                mx, my = cw - mm_sz - 12, 34
                pygame.draw.rect(hud_surf, (10, 14, 20, 215), (mx - 3, my - 3, mm_sz + 6, mm_sz + 24))
                hud_surf.blit(mm_surf, (mx, my))
                pygame.draw.rect(hud_surf, (99, 179, 237, 255), (mx - 1, my - 1, mm_sz + 2, mm_sz + 2), 2)
                hud_surf.blit(f_sm.render(f"X:{engine.x:.0f} Y:{engine.y:.0f} Z:{engine.z - engine.eye_height:.0f}", True, (220, 230, 240)), (mx + 3, my + mm_sz + 3))

            if engine.status_banner_timer > 0 and engine.status_banner:
                bt = f_md.render(engine.status_banner, True, (154, 230, 180))
                bx = (cw - bt.get_width()) // 2
                pygame.draw.rect(hud_surf, (20, 48, 34, 225), (bx - 12, 32, bt.get_width() + 24, 26))
                pygame.draw.rect(hud_surf, (72, 187, 120, 255), (bx - 12, 32, bt.get_width() + 24, 26), 1)
                hud_surf.blit(bt, (bx, 36))
            elif not mouse_locked and not inv_ctrl.is_open and not paused and not engine.chat.is_open:
                hint = f_md.render("ЛКМ — мышь | Enter/T — чат | M — карта | ] — миникарта | I/Tab — инв.", True, (255, 235, 160))
                hud_surf.blit(hint, ((cw - hint.get_width()) // 2, 34))

            ss, gap, bgap = max(44, min(56, cw // 13)), 6, 12
            sx0 = (cw - (ss + bgap + 6 * ss + 5 * gap)) // 2
            sy0 = ch - ss - 12

            if engine.game_mode == "creative":
                gm_t = f_sm.render("РЕЖИМ: ТВОРЧЕСТВО (/gm 0)", True, (154, 230, 180))
                pygame.draw.rect(hud_surf, (18, 36, 28, 200), (sx0, sy0 - 22, gm_t.get_width() + 14, 18))
                hud_surf.blit(gm_t, (sx0 + 7, sy0 - 20))
            else:
                bar_w = 190
                bar_h = 14
                bx, by = sx0, sy0 - 20
                ratio = max(0.0, min(1.0, engine.hp / max(1.0, engine.max_hp)))
                pygame.draw.rect(hud_surf, (18, 22, 29, 215), (bx, by, bar_w, bar_h))
                fill_c = (72, 187, 120) if ratio > 0.5 else ((236, 201, 75) if ratio > 0.25 else (229, 62, 62))
                if ratio > 0.0:
                    pygame.draw.rect(hud_surf, (*fill_c, 235), (bx + 1, by + 1, int((bar_w - 2) * ratio), bar_h - 2))
                pygame.draw.rect(hud_surf, (160, 174, 192, 220), (bx, by, bar_w, bar_h), 1)
                hp_lbl = f_sm.render(f"HP {engine.hp:.1f}/{engine.max_hp:.0f}", True, (255, 255, 255))
                hud_surf.blit(hp_lbl, (bx + bar_w + 8, by - 1))

            s0_bg = (74, 30, 24, 220) if engine.shooting_enabled else (26, 32, 44, 210)
            s0_bd = (246, 173, 85, 255) if engine.shooting_enabled else (74, 85, 104, 255)
            pygame.draw.rect(hud_surf, s0_bg, (sx0, sy0, ss, ss))
            pygame.draw.rect(hud_surf, s0_bd, (sx0, sy0, ss, ss), 2)
            hud_surf.blit(f_sm.render("~", True, (203, 213, 224)), (sx0 + 5, sy0 + 3))
            st_lbl = f_sm.render("ОГОНЬ", True, (254, 178, 178) if engine.shooting_enabled else (120, 130, 145))
            st_val = f_sm.render("ВКЛ" if engine.shooting_enabled else "ВЫКЛ", True, (254, 178, 178) if engine.shooting_enabled else (120, 130, 145))
            hud_surf.blit(st_lbl, (sx0 + (ss - st_lbl.get_width()) // 2, sy0 + 18))
            hud_surf.blit(st_val, (sx0 + (ss - st_val.get_width()) // 2, sy0 + 33))

            inv_x = sx0 + ss + bgap
            for i in range(6):
                rx = inv_x + i * (ss + gap)
                is_sel = (i == engine.active_slot)
                pygame.draw.rect(hud_surf, (26, 32, 44, 215), (rx, sy0, ss, ss))
                pygame.draw.rect(hud_surf, (99, 179, 237, 255) if is_sel else (74, 85, 104, 255), (rx, sy0, ss, ss), 3 if is_sel else 2)
                hud_surf.blit(f_sm.render(str(i + 1), True, (160, 174, 192)), (rx + 5, sy0 + 3))
                slot = engine.hotbar[i]
                if slot is not None and slot["count"] > 0:
                    icon_sz = max(24, ss - 16)
                    blit_item_icon(slot["item_id"], rx + ss // 2, sy0 + ss // 2 - 1, icon_sz)
                    cnt = f_sm.render(str(slot["count"]), True, (255, 255, 255))
                    hud_surf.blit(cnt, (rx + ss - cnt.get_width() - 4, sy0 + ss - cnt.get_height() - 2))

            vis_msgs = engine.chat.visible_messages()
            if vis_msgs or engine.chat.is_open:
                chat_w = min(cw - 24, 520)
                chat_x = 12
                input_h = 26 if engine.chat.is_open else 0
                chat_bottom = sy0 - 28
                if vis_msgs:
                    box_h = len(vis_msgs) * 18 + 8
                    box_y = chat_bottom - input_h - box_h - 4
                    pygame.draw.rect(hud_surf, (10, 14, 20, 185 if engine.chat.is_open else 140), (chat_x, box_y, chat_w, box_h))
                    for idx_m, (_, mtxt, mcol) in enumerate(vis_msgs):
                        hud_surf.blit(f_sm.render(mtxt[:68], True, mcol), (chat_x + 6, box_y + 4 + idx_m * 18))
                if engine.chat.is_open:
                    iy = chat_bottom - input_h
                    pygame.draw.rect(hud_surf, (16, 22, 30, 235), (chat_x, iy, chat_w, input_h))
                    pygame.draw.rect(hud_surf, (99, 179, 237, 255), (chat_x, iy, chat_w, input_h), 2)
                    cur_s = "_" if int(time.monotonic() * 2) % 2 == 0 else ""
                    txt_show = f"> {engine.chat.input_text[-60:]}{cur_s}"
                    hud_surf.blit(f_sm.render(txt_show, True, (255, 255, 255)), (chat_x + 6, iy + 5))

            if inv_ctrl.is_open:
                inv_ctrl.update_craft_result()
                is_creat = (engine.game_mode == "creative")
                bw, bh, g2 = 72, 46 if is_creat else 54, 5
                inv_area_w = 6 * bw + 5 * g2
                cs = 48
                cg = 5
                craft_grid_w = 2 * cs + cg
                arrow_w = 30
                res_w = 54
                craft_area_w = craft_grid_w + res_w + 12
                pw = min(cw - 24, inv_area_w + 28 + craft_area_w + 28)
                ph = 450 if is_creat else 348
                px, py = (cw - pw) // 2, max(28, (ch - ph) // 2 - 8)
                pygame.draw.rect(hud_surf, (22, 27, 34, 245), (px, py, pw, ph))
                pygame.draw.rect(hud_surf, (99, 179, 237, 255), (px, py, pw, ph), 2)
                title_t = "ИНВЕНТАРЬ + КРАФТ + КРЕАТИВ" if is_creat else "ИНВЕНТАРЬ + КРАФТ"
                hud_surf.blit(f_lg.render(title_t, True, (255, 255, 255)), (px + 14, py + 8))

                gx0 = px + 14
                cur_y = py + 34

                if is_creat:
                    c_items = inv_ctrl.get_creative_items()
                    per_page = 12
                    max_page = max(0, (len(c_items) - 1) // per_page)
                    inv_ctrl.creative_page = max(0, min(max_page, inv_ctrl.creative_page))
                    start_i = inv_ctrl.creative_page * per_page
                    page_items = c_items[start_i:start_i + per_page]

                    hud_surf.blit(f_sm.render(f"Каталог креатива (стр. {inv_ctrl.creative_page + 1}/{max_page + 1})", True, (154, 230, 180)), (gx0, cur_y))
                    r_prev = pygame.Rect(gx0 + inv_area_w - 76, cur_y - 2, 34, 18)
                    r_next = pygame.Rect(gx0 + inv_area_w - 36, cur_y - 2, 34, 18)
                    creative_nav_rects.extend([("prev", r_prev), ("next", r_next)])
                    for lbl_b, rb in (("<", r_prev), (">", r_next)):
                        pygame.draw.rect(hud_surf, (43, 108, 176, 255), rb)
                        tb = f_sm.render(lbl_b, True, (255, 255, 255))
                        hud_surf.blit(tb, (rb.centerx - tb.get_width() // 2, rb.centery - tb.get_height() // 2))
                    cur_y += 18
                    for idx_c, it in enumerate(page_items):
                        r, c = idx_c // 6, idx_c % 6
                        bx = gx0 + c * (bw + g2)
                        by = cur_y + r * (bh + g2)
                        creative_rects.append((it.id, pygame.Rect(bx, by, bw, bh)))
                        is_hov = (hover_creative_id[0] == it.id)
                        pygame.draw.rect(hud_surf, (20, 28, 36, 255), (bx, by, bw, bh))
                        pygame.draw.rect(hud_surf, (154, 230, 180, 255) if is_hov else (74, 85, 104, 255), (bx, by, bw, bh), 2)
                        blit_item_icon(it.id, bx + bw // 2, by + 16, 24)
                        t = f_sm.render(it.name[:8], True, (235, 240, 248))
                        hud_surf.blit(t, (bx + (bw - t.get_width()) // 2, by + bh - 16))
                    cur_y += 2 * (bh + g2) + 4

                inv_top_y = cur_y
                hud_surf.blit(f_sm.render("Хотбар", True, (246, 173, 85)), (gx0, cur_y))
                cur_y += 16

                def draw_slot(idx, bx, by):
                    inv_rects.append((idx, pygame.Rect(bx, by, bw, bh)))
                    is_act = (idx == engine.active_slot)
                    is_hov = (idx == inv_ctrl.hover_idx)
                    is_hot = idx < 6
                    pygame.draw.rect(hud_surf, (18, 22, 29, 255), (bx, by, bw, bh))
                    if is_hov:
                        bd_c, bwdt = (246, 173, 85, 255), 3
                    elif is_act:
                        bd_c, bwdt = (99, 179, 237, 255), 3
                    else:
                        bd_c, bwdt = ((246, 173, 85, 255) if is_hot else (74, 85, 104, 255)), 2
                    pygame.draw.rect(hud_surf, bd_c, (bx, by, bw, bh), bwdt)
                    slot = inv_ctrl._get(idx)
                    key_lbl = f"[{idx + 1}]" if is_hot else f"[{idx - 5}]"
                    if slot is None or slot["count"] <= 0:
                        t = f_sm.render(f"{key_lbl}", True, (113, 128, 150))
                        hud_surf.blit(t, (bx + (bw - t.get_width()) // 2, by + bh // 2 - 7))
                    else:
                        blit_item_icon(slot["item_id"], bx + bw // 2, by + (bh - 14) // 2 + 1, 26)
                        it = ITEMS.get(slot["item_id"])
                        nm = (it.name[:5] if it else f"#{slot['item_id']}") + f" x{slot['count']}"
                        t = f_sm.render(nm, True, (255, 255, 255))
                        hud_surf.blit(t, (bx + (bw - t.get_width()) // 2, by + bh - 16))

                for i in range(6):
                    draw_slot(i, gx0 + i * (bw + g2), cur_y)
                cur_y += bh + 4
                hud_surf.blit(f_sm.render("Инвентарь", True, (160, 174, 192)), (gx0, cur_y))
                cur_y += 16
                for r in range(3):
                    for c in range(6):
                        draw_slot(6 + r * 6 + c, gx0 + c * (bw + g2), cur_y + r * (bh + g2))

                # Сетка крафта 3x3 справа от инвентаря + результат справа от сетки
                cx0 = gx0 + inv_area_w + 26
                cy0 = inv_top_y + 18
                pygame.draw.line(hud_surf, (58, 70, 88, 255), (cx0 - 14, py + 38), (cx0 - 14, py + ph - 32), 1)
                hud_surf.blit(f_sm.render("Крафт 2×2", True, (144, 205, 244)), (cx0, inv_top_y))
                for r in range(2):
                    for c in range(2):
                        cidx = r * 2 + c
                        bx = cx0 + c * (cs + cg)
                        by = cy0 + r * (cs + cg)
                        craft_rects.append((cidx, pygame.Rect(bx, by, cs, cs)))
                        is_hov = (inv_ctrl.hover_craft_idx == cidx)
                        pygame.draw.rect(hud_surf, (18, 22, 29, 255), (bx, by, cs, cs))
                        pygame.draw.rect(hud_surf, (246, 173, 85, 255) if is_hov else (74, 85, 104, 255), (bx, by, cs, cs), 2)
                        cslot = inv_ctrl.craft_grid[cidx]
                        if cslot is not None and cslot["count"] > 0:
                            blit_item_icon(cslot["item_id"], bx + cs // 2, by + cs // 2 - 2, 28)
                            cnt_t = f_sm.render(str(cslot["count"]), True, (255, 255, 255))
                            hud_surf.blit(cnt_t, (bx + cs - cnt_t.get_width() - 3, by + cs - cnt_t.get_height() - 1))

                # Стрелка и слот результата крафта справа от сетки 3x3
                ax = cx0 + cs // 2 - 8
                ay = cy0 + 2 * cs + 2 * cg + 8
                pygame.draw.line(hud_surf, (160, 174, 192, 255), (ax, ay), (ax + 16, ay), 3)
                pygame.draw.polygon(hud_surf, (160, 174, 192, 255), [(ax + 18, ay), (ax + 11, ay - 6), (ax + 11, ay + 6)])

                rx_res = cx0 + (craft_grid_w - res_w) // 2
                ry_res = cy0 + 2 * cs + 2 * cg + 18
                res_rect = pygame.Rect(rx_res, ry_res, res_w, res_w)
                craft_result_rect[0] = res_rect
                hud_surf.blit(f_sm.render("Итог", True, (154, 230, 180)), (rx_res + 11, ry_res - 18))
                pygame.draw.rect(hud_surf, (18, 28, 24, 255) if inv_ctrl.craft_result else (18, 22, 29, 255), res_rect)
                res_bd = (154, 230, 180, 255) if (hover_craft_result[0] or inv_ctrl.craft_result) else (74, 85, 104, 255)
                pygame.draw.rect(hud_surf, res_bd, res_rect, 3 if inv_ctrl.craft_result else 2)
                if inv_ctrl.craft_result is not None:
                    blit_item_icon(inv_ctrl.craft_result["item_id"], res_rect.centerx, res_rect.centery - 2, 32)
                    rcnt = f_sm.render(str(inv_ctrl.craft_result["count"]), True, (255, 255, 255))
                    hud_surf.blit(rcnt, (res_rect.right - rcnt.get_width() - 4, res_rect.bottom - rcnt.get_height() - 2))

                tip = "ЛКМ — взять/положить | ПКМ — делить | I/Tab/Esc — закрыть"
                if hover_craft_result[0]:
                    if inv_ctrl.craft_result is not None:
                        it = ITEMS.get(inv_ctrl.craft_result["item_id"])
                        tip = f"Результат: [ID {inv_ctrl.craft_result['item_id']}] {it.name if it else '?'} x{inv_ctrl.craft_result['count']}"
                    else:
                        tip = "Результат крафта (рецептов пока нет)"
                elif inv_ctrl.hover_craft_idx is not None:
                    sl = inv_ctrl.craft_grid[inv_ctrl.hover_craft_idx]
                    if sl is not None:
                        it = ITEMS.get(sl["item_id"])
                        tip = f"Крафт {inv_ctrl.hover_craft_idx + 1}: [ID {sl['item_id']}] {it.name if it else '?'} x{sl['count']}"
                    else:
                        tip = f"Крафт {inv_ctrl.hover_craft_idx + 1}: пусто"
                elif hover_creative_id[0] is not None:
                    it = ITEMS.get(hover_creative_id[0])
                    if it:
                        tip = f"Креатив [ID {it.id}] {it.name} — ЛКМ: стак | ПКМ: 1 шт"
                elif inv_ctrl.hover_idx is not None:
                    sl = inv_ctrl._get(inv_ctrl.hover_idx)
                    if sl is not None:
                        it = ITEMS.get(sl["item_id"])
                        tip = f"Слот {inv_ctrl.hover_idx + 1}: [ID {sl['item_id']}] {it.name if it else '?'} x{sl['count']}"
                hud_surf.blit(f_sm.render(tip, True, (246, 173, 85)), (px + 14, py + ph - 22))

                if inv_ctrl.held is not None:
                    mx, my = pygame.mouse.get_pos()
                    blit_item_icon(inv_ctrl.held["item_id"], mx + 22, my + 22, 26)
                    hud_surf.blit(f_sm.render(f"x{inv_ctrl.held['count']}", True, (255, 255, 255)), (mx + 38, my + 16))

        if paused and not inv_ctrl.is_open:
            ov = pygame.Surface((cw, ch), pygame.SRCALPHA)
            ov.fill((8, 10, 14, 170))
            hud_surf.blit(ov, (0, 0))
            pw, ph = 320, 216
            px, py = (cw - pw) // 2, (ch - ph) // 2
            pygame.draw.rect(hud_surf, (22, 27, 34, 245), (px, py, pw, ph))
            pygame.draw.rect(hud_surf, (99, 179, 237, 255), (px, py, pw, ph), 2)
            t = f_lg.render("ПАУЗА", True, (255, 255, 255))
            hud_surf.blit(t, (px + (pw - t.get_width()) // 2, py + 14))
            for i, (lbl, bg) in enumerate((
                ("Вернуться", (47, 133, 90)),
                ("Настройки", (43, 108, 176)),
                ("Выйти в главное меню", (116, 42, 42)),
            )):
                r = pygame.Rect(px + 44, py + 56 + i * 48, pw - 88, 38)
                pause_rects.append((lbl, r))
                pygame.draw.rect(hud_surf, (*bg, 255), r)
                pygame.draw.rect(hud_surf, (220, 230, 240, 255), r, 1)
                txt = f_md.render(lbl, True, (255, 255, 255))
                hud_surf.blit(txt, (r.centerx - txt.get_width() // 2, r.centery - txt.get_height() // 2))

        hud_tex.write(tobytes(hud_surf, "RGBA"))

    while running:
        t0 = time.perf_counter()
        dt = min(0.05, t0 - last_time)
        last_time = t0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if engine.chat.is_open:
                    if ev.key == pygame.K_ESCAPE:
                        engine.chat.close()
                    elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        engine.chat.submit()
                    elif ev.key == pygame.K_BACKSPACE:
                        engine.chat.backspace()
                    elif ev.key == pygame.K_UP:
                        engine.chat.history_prev()
                    elif ev.key == pygame.K_DOWN:
                        engine.chat.history_next()
                    elif ev.unicode:
                        engine.chat.handle_char(ev.unicode)
                    continue

                if ev.key == pygame.K_F5 and not engine.map_open:
                    engine.toggle_camera_mode()
                elif ev.key == pygame.K_F6:
                    engine.save_game(notify=True)
                elif ev.key == pygame.K_F7:
                    engine.reload_lua()
                elif ev.key in (pygame.K_TAB, pygame.K_i) and not engine.map_open and not paused:
                    if inv_ctrl.is_open:
                        inv_ctrl.close()
                    else:
                        fire_held = False
                        set_grab(False)
                        inv_ctrl.is_open = True
                    engine.hud_dirty = True
                elif ev.key == pygame.K_ESCAPE:
                    if inv_ctrl.is_open:
                        inv_ctrl.close()
                        engine.hud_dirty = True
                    elif engine.map_open:
                        engine.toggle_map()
                    elif paused:
                        resume_pause()
                    elif mouse_locked:
                        set_grab(False)
                    else:
                        open_pause()
                    engine.hud_dirty = True
                elif not inv_ctrl.is_open and not paused:
                    if not engine.map_open and (ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_t, pygame.K_SLASH) or ev.unicode in ("t", "T", "е", "Е", "/")):
                        fire_held = False
                        set_grab(False)
                        prefill = "/" if (ev.key == pygame.K_SLASH or ev.unicode == "/") else ""
                        engine.chat.open(prefill=prefill)
                    elif ev.key == pygame.K_m or ev.unicode in ("m", "M", "ь", "Ь"):
                        engine.toggle_map()
                        if engine.map_open:
                            set_grab(False)
                    elif ev.key == pygame.K_RIGHTBRACKET or ev.unicode in ("]", "ъ", "Ъ"):
                        engine.toggle_minimap()
                    elif engine.map_open:
                        if ev.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                            engine.zoom_map(1.25)
                        elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            engine.zoom_map(1.0 / 1.25)
                    elif ev.key == pygame.K_BACKQUOTE or ev.unicode in ("~", chr(96), "ё", "Ё"):
                        engine.shooting_enabled = not engine.shooting_enabled
                        engine.hud_dirty = True
                    elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                        engine.active_slot = ev.key - pygame.K_1
                        engine.hud_dirty = True
                    elif ev.key == pygame.K_f:
                        engine.drop_active_slot()
                    elif ev.key == pygame.K_g:
                        engine.fly = not engine.fly
                        engine.hud_dirty = True
            elif ev.type == pygame.MOUSEWHEEL:
                if engine.map_open and not paused:
                    engine.zoom_map(1.20 ** ev.y)
                elif inv_ctrl.is_open and engine.game_mode == "creative":
                    inv_ctrl.creative_page = max(0, inv_ctrl.creative_page - (1 if ev.y > 0 else -1))
                    engine.hud_dirty = True
                elif not paused and not inv_ctrl.is_open and not engine.chat.is_open and ev.y != 0:
                    engine.active_slot = (engine.active_slot - int(ev.y)) % 6
                    engine.hud_dirty = True
            elif ev.type == pygame.MOUSEMOTION:
                if paused and not inv_ctrl.is_open:
                    pass
                elif engine.map_open:
                    btns = pygame.mouse.get_pressed()
                    if btns[0] or btns[2]:
                        engine.pan_map(ev.rel[0], ev.rel[1])
                elif inv_ctrl.is_open:
                    new_hov = next((idx for idx, r in inv_rects if r.collidepoint(ev.pos)), None)
                    new_craft = next((idx for idx, r in craft_rects if r.collidepoint(ev.pos)), None)
                    new_res = bool(craft_result_rect[0] is not None and craft_result_rect[0].collidepoint(ev.pos))
                    new_creat = next((iid for iid, r in creative_rects if r.collidepoint(ev.pos)), None)
                    if (
                        inv_ctrl.held is not None
                        or new_hov != inv_ctrl.hover_idx
                        or new_craft != inv_ctrl.hover_craft_idx
                        or new_res != hover_craft_result[0]
                        or new_creat != hover_creative_id[0]
                    ):
                        inv_ctrl.hover_idx = new_hov
                        inv_ctrl.hover_craft_idx = new_craft
                        hover_craft_result[0] = new_res
                        hover_creative_id[0] = new_creat
                        engine.hud_dirty = True
                elif not mouse_locked and not engine.chat.is_open and pygame.mouse.get_pressed()[2]:
                    dx, dy = ev.rel
                    sens = GRAPHICS_SETTINGS["mouse_sens"]
                    engine.yaw += dx * sens
                    engine.pitch = max(-89.0, min(89.0, engine.pitch - math.degrees(dy * sens)))
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if paused and not inv_ctrl.is_open:
                    if ev.button == 1:
                        for lbl, r in pause_rects:
                            if r.collidepoint(ev.pos):
                                if lbl == "Вернуться":
                                    resume_pause()
                                elif lbl == "Настройки":
                                    open_settings()
                                elif lbl == "Выйти в главное меню":
                                    quit_to_menu()
                                engine.hud_dirty = True
                                break
                elif engine.map_open:
                    if ev.button == 4:
                        engine.zoom_map(1.20)
                    elif ev.button == 5:
                        engine.zoom_map(1.0 / 1.20)
                elif inv_ctrl.is_open and ev.button in (1, 3):
                    hit_any = False
                    if ev.button == 1:
                        for nav, r in creative_nav_rects:
                            if r.collidepoint(ev.pos):
                                inv_ctrl.creative_page = max(0, inv_ctrl.creative_page + (-1 if nav == "prev" else 1))
                                engine.hud_dirty = True
                                hit_any = True
                                break
                    if not hit_any:
                        for iid, r in creative_rects:
                            if r.collidepoint(ev.pos):
                                inv_ctrl.on_creative_click(iid, right=(ev.button == 3))
                                hit_any = True
                                break
                    if not hit_any and craft_result_rect[0] is not None and craft_result_rect[0].collidepoint(ev.pos):
                        inv_ctrl.on_craft_result_click(right=(ev.button == 3))
                        hit_any = True
                    if not hit_any:
                        for cidx, r in craft_rects:
                            if r.collidepoint(ev.pos):
                                inv_ctrl.on_craft_slot_click(cidx, right=(ev.button == 3))
                                hit_any = True
                                break
                    if not hit_any:
                        for idx, r in inv_rects:
                            if r.collidepoint(ev.pos):
                                inv_ctrl.on_slot_click(idx, right=(ev.button == 3))
                                break
                elif not inv_ctrl.is_open and not paused and not engine.chat.is_open:
                    if ev.button == 1:
                        if not mouse_locked:
                            set_grab(True)
                        else:
                            fire_held = True
                    elif ev.button == 2:
                        engine.pick_block()
                    elif ev.button == 3 and mouse_locked:
                        engine.use_active_slot(ctrl=bool(pygame.key.get_mods() & pygame.KMOD_CTRL))
            elif ev.type == pygame.MOUSEBUTTONUP:
                if ev.button == 1:
                    fire_held = False

        if not paused:
            if inv_ctrl.is_open:
                engine.step(dt, set(), fire_held=False)
            else:
                if mouse_locked and not engine.map_open and not engine.chat.is_open:
                    dx, dy = pygame.mouse.get_rel()
                    if dx != 0 or dy != 0:
                        sens = GRAPHICS_SETTINGS["mouse_sens"]
                        engine.yaw += dx * sens
                        engine.pitch = max(-89.0, min(89.0, engine.pitch - math.degrees(dy * sens)))

                pk = pygame.key.get_pressed()
                mods = pygame.key.get_mods()
                keys = set()
                if not engine.chat.is_open:
                    if pk[pygame.K_w]: keys.add("w")
                    if pk[pygame.K_s]: keys.add("s")
                    if pk[pygame.K_a]: keys.add("a")
                    if pk[pygame.K_d]: keys.add("d")
                    if pk[pygame.K_SPACE]: keys.add("space")
                    if mods & pygame.KMOD_SHIFT: keys.add("Shift")
                    if mods & pygame.KMOD_CTRL: keys.add("Ctrl")
                    if pk[pygame.K_LEFT]: keys.add("Left")
                    if pk[pygame.K_RIGHT]: keys.add("Right")
                    if pk[pygame.K_UP]: keys.add("Up")
                    if pk[pygame.K_DOWN]: keys.add("Down")
                engine.step(dt, keys, fire_held=fire_held)

        if settings_win[0] is not None:
            try:
                if settings_win[0].winfo_exists():
                    root.update()
                else:
                    settings_win[0] = None
            except Exception:
                settings_win[0] = None

        hud_interval = 0.08 if (engine.minimap_enabled or engine.map_open or engine.chat.is_open) else 0.20
        if engine.hud_dirty or (t0 - last_hud_t) > hud_interval:
            engine.hud_dirty = False
            last_hud_t = t0
            redraw_hud()

        engine.gpu.render_to_screen(
            engine, vw, vh, cw, ch,
            GRAPHICS_SETTINGS["max_dist"],
            GRAPHICS_SETTINGS["contours"],
            GRAPHICS_SETTINGS["fov"],
            hud_tex=hud_tex
        )
        pygame.display.flip()

        fps = 1.0 / max(0.0005, time.perf_counter() - t0)
        fps_smooth = fps if fps_smooth == 0 else fps_smooth * 0.90 + fps * 0.10

    inv_ctrl.close()
    set_grab(False)
    hud_tex.release()
    engine.close()
    ctx.release()
    pygame.quit()
    if root.winfo_exists():
        root.deiconify()
        if on_exit:
            on_exit()