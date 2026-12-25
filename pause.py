# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import tkinter as tk

from settings_ui import open_settings_window


class PauseMenu:
    """Меню паузы (tk): Вернуться / Настройки / Выйти в главное меню."""

    def __init__(self, root, on_resume=None, on_quit_to_menu=None):
        self.root = root
        self.on_resume = on_resume
        self.on_quit_to_menu = on_quit_to_menu
        self.is_open = False
        self.panel = tk.Frame(root, bg="#161b22", highlightbackground="#4a5568",
                              highlightthickness=2, padx=28, pady=22)
        tk.Label(self.panel, text="ПАУЗА", bg="#161b22", fg="white",
                 font=("Consolas", 16, "bold")).pack(pady=(0, 14))
        for txt, cmd, bg in (
            ("Вернуться", lambda: self.close(), "#2f855a"),
            ("Настройки", self._open_settings, "#2b6cb0"),
            ("Выйти в главное меню", self._quit_to_menu, "#742a2a"),
        ):
            tk.Button(self.panel, text=txt, command=cmd, bg=bg, fg="white", width=26,
                      font=("Consolas", 11, "bold")).pack(pady=5)

    def open(self):
        if self.is_open:
            return
        self.is_open = True
        self.panel.place(relx=0.5, rely=0.5, anchor="center")
        self.panel.lift()

    def close(self, silent=False):
        if not self.is_open:
            return
        self.is_open = False
        self.panel.place_forget()
        if not silent and self.on_resume:
            self.on_resume()

    def _open_settings(self):
        open_settings_window(self.root)

    def _quit_to_menu(self):
        self.close(silent=True)
        if self.on_quit_to_menu:
            self.on_quit_to_menu()
