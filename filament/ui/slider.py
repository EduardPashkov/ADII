"""ParamSlider — ползунок с подписью и подсказкой."""
import tkinter as tk
from tkinter import ttk


class ParamSlider:
    def __init__(self, parent, key, label, tip, vmin, vmax, default,
                 is_int, on_change):
        self.key, self.is_int = key, is_int
        self.on_change = on_change
        self._scale = 1 if is_int else 1000
        self._prefix = label

        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.X, padx=6, pady=6)

        self.lbl = ttk.Label(self.frame, text=self._fmt(default),
                             font=("TkDefaultFont", 11, "bold"))
        self.lbl.pack(anchor=tk.W)

        self.scale = ttk.Scale(
            self.frame,
            from_=vmin * self._scale, to=vmax * self._scale,
            orient=tk.HORIZONTAL, command=self._on_scale,
        )
        self.scale.set(default * self._scale)
        self.scale.pack(fill=tk.X, pady=(2, 0))

        ttk.Label(self.frame, text=tip, wraplength=320,
                  foreground="#555555",
                  font=("TkDefaultFont", 8)).pack(anchor=tk.W)

    def _fmt(self, v):
        return f"{self._prefix}: {v:.4g}"

    def _on_scale(self, val):
        v = float(val) / self._scale
        if self.is_int:
            v = int(round(v))
        self.lbl.config(text=self._fmt(v))
        self.on_change(self.key, v)

    def set_value(self, v):
        self.scale.set(v * self._scale)
        self.lbl.config(text=self._fmt(v))