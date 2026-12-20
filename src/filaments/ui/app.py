"""App — Tkinter-интерфейс.

Вкладки:
  * Визуализация — оригинал/обработанный кадр + кластеры + треки
  * tracks.csv — таблица всех точек треков
  * keypoints.csv — таблица 3 ключевых точек

Правая панель вкладки «Визуализация» — Notebook с двумя вкладками:
  * Параметры — все слайдеры и чекбоксы
  * Филаменты — список треков; клик по треку → focus-режим на канвасе
                 (траектория + подсветка + информация).

Автозагрузка весов: Engine сам ищет *.pt в стандартных местах.
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageTk

from ..engine import Engine
from ..core.params import TrackParams
from .slider import ParamSlider
from .conversion import to_stack
from .render import render_result, render_original


class App:
    def __init__(self, root):
        self.root = root
        root.title("Филаменты — U-Net + трекинг")
        self.engine = None
        self.result = None
        self.track_results = None
        self.current_frame = 0
        self._photo_orig = None
        self._photo_proc = None
        self._last_calc_params = TrackParams()
        self._track_rows = []
        self._keypoint_rows = []
        # --- траектории и выделение ---
        self.trajectories = {}
        self.selected_track_id = None
        self._suppress_select_event = False
        # Заглушки на случай раннего обращения
        self.filaments_tree = None
        self.filament_info = None
        self._build_ui()
        self._bind_keys()

    # ====================================================================
    # UI
    # ====================================================================

    def _build_ui(self):
        self.status = ttk.Label(
            self.root,
            text="Готово. Откройте файл — веса подхватятся автоматически.",
            anchor=tk.W,
        )
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=2)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.vis_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.vis_tab, text="Визуализация")
        self._build_vis_tab()

        self.tracks_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.tracks_tab, text="tracks.csv")
        self._build_tracks_tab()

        self.kp_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.kp_tab, text="keypoints.csv")
        self._build_keypoints_tab()

        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

    # --------------------------------------------------------------------
    # Вкладка 1: визуализация
    # --------------------------------------------------------------------

    def _build_vis_tab(self):
        # ---- полоса кадров снизу ----
        fbar = ttk.Frame(self.vis_tab)
        fbar.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(0, 4))
        ttk.Label(fbar, text="Кадр:").pack(side=tk.LEFT)
        self.frame_scale = ttk.Scale(
            fbar, from_=0, to=0, orient=tk.HORIZONTAL,
            command=self._on_frame_scale,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.frame_lbl = ttk.Label(fbar, text="0/0", width=10, anchor=tk.E)
        self.frame_lbl.pack(side=tk.LEFT)
        ttk.Label(fbar, text="← →  стрелки", foreground="#888888",
                  font=("TkDefaultFont", 8)).pack(side=tk.LEFT, padx=(6, 0))

        # ---- правая панель ----
        right = ttk.Frame(self.vis_tab, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        # Фиксированные верхние кнопки
        ttk.Button(right, text="Открыть изображение…",
                   command=self._open_file).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Сохранить маску текущего кадра…",
                   command=self._save_masks).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Экспорт CSV (треки + ключевые точки)…",
                   command=self._export_csv).pack(fill=tk.X, pady=2)

        # Фиксированная нижняя кнопка РАССЧИТАТЬ
        calc_frame = ttk.Frame(right)
        calc_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=4)
        tk.Button(
            calc_frame, text="▶  РАССЧИТАТЬ",
            font=("TkDefaultFont", 12, "bold"),
            bg="#0066aa", fg="white",
            activebackground="#005090", activeforeground="white",
            relief=tk.RAISED, bd=2, pady=8,
            command=self._do_recompute,
        ).pack(fill=tk.X)

        # Средняя часть: Notebook с двумя вкладками
        self.right_notebook = ttk.Notebook(right)
        self.right_notebook.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        params_tab = ttk.Frame(self.right_notebook)
        self.right_notebook.add(params_tab, text="Параметры")
        self._build_params_tab(params_tab)

        filaments_tab = ttk.Frame(self.right_notebook)
        self.right_notebook.add(filaments_tab, text="Филаменты")
        self._build_filaments_tab(filaments_tab)

        # ---- изображения ----
        images = ttk.Frame(self.vis_tab)
        images.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        images.columnconfigure(0, weight=1, uniform="img")
        images.columnconfigure(1, weight=1, uniform="img")
        images.rowconfigure(0, weight=1)

        of = ttk.LabelFrame(images, text="Исходный кадр")
        of.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.orig_canvas = ttk.Label(of, text="Откройте изображение...",
                                     anchor=tk.CENTER)
        self.orig_canvas.pack(fill=tk.BOTH, expand=True)

        pf = ttk.LabelFrame(images, text="Кластеры и треки")
        pf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.canvas = ttk.Label(pf, text="Откройте изображение...",
                                anchor=tk.CENTER)
        self.canvas.pack(fill=tk.BOTH, expand=True)

    # --------------------------------------------------------------------
    # Правая панель: вкладка «Параметры»
    # --------------------------------------------------------------------

    def _build_params_tab(self, parent):
        scroll_container = ttk.Frame(parent)
        scroll_container.pack(fill=tk.BOTH, expand=True)
        params_canvas = tk.Canvas(scroll_container, highlightthickness=0)
        params_scrollbar = ttk.Scrollbar(scroll_container, orient=tk.VERTICAL,
                                         command=params_canvas.yview)
        params_canvas.configure(yscrollcommand=params_scrollbar.set)
        params_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        params_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        params_inner = ttk.Frame(params_canvas)
        params_canvas_window = params_canvas.create_window(
            (0, 0), window=params_inner, anchor=tk.NW)
        params_inner.bind(
            "<Configure>",
            lambda e: params_canvas.configure(
                scrollregion=params_canvas.bbox("all")))
        params_canvas.bind(
            "<Configure>",
            lambda e: params_canvas.itemconfig(
                params_canvas_window, width=e.width))

        def _scroll_if_over(event, delta):
            try:
                x, y = event.x_root, event.y_root
                cx = params_canvas.winfo_rootx()
                cy = params_canvas.winfo_rooty()
                if (cx <= x <= cx + params_canvas.winfo_width() and
                        cy <= y <= cy + params_canvas.winfo_height()):
                    params_canvas.yview_scroll(delta, "units")
            except Exception:
                pass

        self.root.bind_all(
            "<MouseWheel>",
            lambda e: _scroll_if_over(e, -1 if e.delta > 0 else 1))
        self.root.bind_all("<Button-4>", lambda e: _scroll_if_over(e, -1))
        self.root.bind_all("<Button-5>", lambda e: _scroll_if_over(e, 1))

        # ---- ОТОБРАЖЕНИЕ ----
        ttk.Label(params_inner, text="ОТОБРАЖЕНИЕ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6, pady=(6, 0))

        self.show_processed = tk.BooleanVar(value=False)
        ttk.Checkbutton(params_inner,
                        text="Показывать вероятность U-Net",
                        variable=self.show_processed,
                        command=self._on_show_processed
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_clusters = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать кластеры",
                        variable=self.show_clusters,
                        command=self._render
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_numbers = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать номера треков (T…)",
                        variable=self.show_numbers,
                        command=self._render
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_endpoints = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать голову/хвост (H/T)",
                        variable=self.show_endpoints,
                        command=self._render
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_oval = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать полуовал движения",
                        variable=self.show_oval,
                        command=self._render
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_trajectories = tk.BooleanVar(value=False)
        ttk.Checkbutton(params_inner,
                        text="Показывать траектории всех треков",
                        variable=self.show_trajectories,
                        command=self._render
                        ).pack(anchor=tk.W, padx=6, pady=1)

        # Цвет: по треку / по кластеру
        color_row = ttk.Frame(params_inner)
        color_row.pack(anchor=tk.W, padx=6, pady=2, fill=tk.X)
        ttk.Label(color_row, text="Цвет:").pack(side=tk.LEFT)
        self.color_mode = tk.StringVar(value="track")
        ttk.Radiobutton(color_row, text="по треку",
                        variable=self.color_mode, value="track",
                        command=self._render).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Radiobutton(color_row, text="по кластеру",
                        variable=self.color_mode, value="cluster",
                        command=self._render).pack(side=tk.LEFT, padx=(4, 0))

        # ---- ПАРАМЕТРЫ ----
        ttk.Separator(params_inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(params_inner, text="ПАРАМЕТРЫ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.params = TrackParams()
        self.sliders = {}

        self.sliders['threshold'] = ParamSlider(
            params_inner, 'threshold', 'Порог вероятности U-Net',
            'Пиксель = филамент, если вероятность ≥ порога. '
            '0.5 — стандарт. Меньше — больше филаментов (и шума), '
            'больше — строже.',
            0.05, 0.95, self.params.threshold, False, self._on_param_change)

        self.sliders['cluster_radius'] = ParamSlider(
            params_inner, 'cluster_radius', 'Радиус объединения, px',
            'Пиксели на расстоянии ≤ радиуса объединяются в кластер.',
            0, 50, self.params.cluster_radius, True, self._on_param_change)

        self.sliders['min_cluster_pixels'] = ParamSlider(
            params_inner, 'min_cluster_pixels', 'Мин. пикселей в кластере',
            'Кластеры меньше этого числа пикселей отбрасываются.',
            1, 500, self.params.min_cluster_pixels, True, self._on_param_change)

        self.sliders['movement_radius'] = ParamSlider(
            params_inner, 'movement_radius', 'Радиус движения, px',
            'Размер полуовала, в котором может оказаться тот же кластер '
            'на следующем кадре.',
            1, 100, self.params.movement_radius, True, self._on_param_change)

        # ---- UNTANGLE ----
        ttk.Separator(params_inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(params_inner, text="РАЗДЕЛЕНИЕ ПЕРЕСЕЧЕНИЙ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.use_untangle = tk.BooleanVar(value=self.params.use_untangle)
        ttk.Checkbutton(params_inner,
                        text="Разделять пересечения (скелет)",
                        variable=self.use_untangle,
                        command=self._on_untangle_toggle
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.sliders['untangle_dilation'] = ParamSlider(
            params_inner, 'untangle_dilation', 'Untangle: дилатация узла, px',
            'На сколько пикселей расширять зону узла пересечения.',
            1, 6, self.params.untangle_dilation, True, self._on_param_change)

        self.sliders['untangle_tangent_depth'] = ParamSlider(
            params_inner, 'untangle_tangent_depth',
            'Untangle: глубина касательной',
            'На сколько пикселей углубляться в ветвь, чтобы оценить '
            'её направление.',
            3, 20, self.params.untangle_tangent_depth, True,
            self._on_param_change)

        # ---- ВРЕМЕННАЯ РЕКОНСТРУКЦИЯ ----
        ttk.Separator(params_inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(params_inner, text="ВОССТАНОВЛЕНИЕ ПЕРЕКРЫТИЙ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.use_temporal = tk.BooleanVar(
            value=self.params.use_temporal_reconstruction)
        ttk.Checkbutton(
            params_inner,
            text="Интерполировать пропавшие треки",
            variable=self.use_temporal,
            command=self._on_temporal_toggle,
        ).pack(anchor=tk.W, padx=6, pady=1)

        self.sliders['temporal_max_gap'] = ParamSlider(
            params_inner, 'temporal_max_gap', 'Макс. длина дырки, кадров',
            'Треки, пропавшие более чем на это число кадров, '
            'не восстанавливаются.',
            1, 30, self.params.temporal_max_gap, True, self._on_param_change)

        self.sliders['temporal_min_observations'] = ParamSlider(
            params_inner, 'temporal_min_observations',
            'Мин. наблюдений у трека',
            'Треки с меньшим числом наблюдений не интерполируются.',
            2, 10, self.params.temporal_min_observations, True,
            self._on_param_change)

    # --------------------------------------------------------------------
    # Правая панель: вкладка «Филаменты»
    # --------------------------------------------------------------------

    def _build_filaments_tab(self, parent):
        ttk.Label(parent, text="Список филаментов:",
                  font=("TkDefaultFont", 10, "bold")).pack(
            anchor=tk.W, padx=6, pady=(4, 2))

        list_frame = ttk.Frame(parent)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=2)
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)

        columns = ('track_id', 'frames', 'info')
        self.filaments_tree = ttk.Treeview(
            list_frame, columns=columns, show='headings', height=8,
            selectmode='browse',
        )
        self.filaments_tree.heading('track_id', text='Трек')
        self.filaments_tree.heading('frames', text='Кадры')
        self.filaments_tree.heading('info', text='Размер / длина')
        self.filaments_tree.column('track_id', width=60, anchor='center')
        self.filaments_tree.column('frames', width=90, anchor='center')
        self.filaments_tree.column('info', width=180, anchor='w')

        vsb = ttk.Scrollbar(list_frame, orient='vertical',
                            command=self.filaments_tree.yview)
        self.filaments_tree.configure(yscroll=vsb.set)
        self.filaments_tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')

        self.filaments_tree.bind('<<TreeviewSelect>>',
                                 self._on_filament_select)

        # Кнопка сброса
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=6, pady=(4, 4))
        ttk.Button(btn_frame, text="Сбросить выделение",
                   command=self._clear_filament_selection).pack(fill=tk.X)

        # Информация
        ttk.Label(parent, text="Информация:",
                  font=("TkDefaultFont", 10, "bold")).pack(
            anchor=tk.W, padx=6, pady=(8, 2))

        self.filament_info = tk.Text(
            parent, height=14, width=40, wrap='word',
            font=("TkDefaultFont", 9), state='disabled',
            bg='#f5f5f5', relief=tk.SUNKEN, bd=1,
        )
        self.filament_info.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))
        self._clear_filament_info()

    # ---- обработчики выбора ----

    def _on_filament_select(self, event=None):
        if self._suppress_select_event:
            return
        if self.filaments_tree is None:
            return
        sel = self.filaments_tree.selection()
        if not sel:
            if self.selected_track_id is not None:
                self.selected_track_id = None
                self._clear_filament_info()
                self._render()
            return
        item = self.filaments_tree.item(sel[0])
        values = item.get('values', ())
        if not values:
            return
        try:
            tid = int(values[0])
        except (ValueError, TypeError):
            return
        self.selected_track_id = tid
        self._show_filament_info(tid)
        self._render()

    def _clear_filament_selection(self):
        self._suppress_select_event = True
        try:
            self.selected_track_id = None
            if self.filaments_tree is not None and self.filaments_tree.selection():
                self.filaments_tree.selection_remove(
                    *self.filaments_tree.selection())
            self._clear_filament_info()
        finally:
            self._suppress_select_event = False
        self._render()

    def _show_filament_info(self, tid):
        if self.filament_info is None:
            return
        from ..core.trajectory import track_summary
        info = (track_summary(self.track_results, tid)
                if self.track_results else None)

        self.filament_info.config(state='normal')
        self.filament_info.delete('1.0', tk.END)
        if info is None:
            self.filament_info.insert('1.0', "Нет данных по треку.")
        else:
            lines = [
                f"Трек T{info['track_id']}",
                "─────────────────────",
                f"Кадры: {info['first_frame']}…{info['last_frame']} "
                f"({info['n_frames']} кадров)",
                f"Реконструированных: {info['n_reconstructed']}",
                "",
                f"Средний размер:    {info['avg_size']:.1f} px",
                f"Средняя длина:     {info['avg_length']:.1f} px",
                f"Средняя ширина:    {info['avg_width']:.1f} px",
                f"Длина траектории:  {info['total_path_length']:.1f} px",
                "",
                "Кадры с реконструкцией:",
            ]
            if info['reconstructed_frames']:
                lines.append(", ".join(str(f)
                                       for f in info['reconstructed_frames']))
            else:
                lines.append("—")
            self.filament_info.insert('1.0', "\n".join(lines))
        self.filament_info.config(state='disabled')

    def _clear_filament_info(self):
        if self.filament_info is None:
            return
        self.filament_info.config(state='normal')
        self.filament_info.delete('1.0', tk.END)
        self.filament_info.insert(
            '1.0',
            "Выберите трек в списке выше — на канвасе будет показана "
            "его траектория (прошлые положения) и подсвечен сам трек."
        )
        self.filament_info.config(state='disabled')

    def _populate_trajectories(self):
        """Пересобирает траектории и список филаментов."""
        from ..core.trajectory import build_trajectories
        if not self.track_results:
            self.trajectories = {}
            self._refresh_filaments_list()
            return
        try:
            self.trajectories = build_trajectories(self.track_results)
        except Exception:
            import traceback
            traceback.print_exc()
            self.trajectories = {}
        self._refresh_filaments_list()

    def _refresh_filaments_list(self):
        if self.filaments_tree is None:
            return
        self.filaments_tree.delete(*self.filaments_tree.get_children())
        self.selected_track_id = None
        self._clear_filament_info()
        if not self.track_results:
            return

        from ..core.trajectory import track_summary
        track_ids = set()
        for r in self.track_results:
            for c in r.get('clusters', []):
                tid = c.get('track_id')
                if tid is not None:
                    track_ids.add(tid)

        for tid in sorted(track_ids):
            info = track_summary(self.track_results, tid)
            if info is None:
                continue
            frames_str = f"{info['first_frame']}…{info['last_frame']}"
            info_str = (f"{info['avg_size']:.0f}px / "
                        f"{info['avg_length']:.0f}px")
            if info['n_reconstructed'] > 0:
                info_str += f" (восст.: {info['n_reconstructed']})"
            self.filaments_tree.insert('', 'end',
                                       values=(tid, frames_str, info_str))

    # --------------------------------------------------------------------
    # Вкладка 2: tracks.csv
    # --------------------------------------------------------------------

    def _build_tracks_tab(self):
        bar = ttk.Frame(self.tracks_tab)
        bar.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(bar, text="Трек:").pack(side=tk.LEFT)
        self.tracks_track_var = tk.StringVar(value="все")
        self.tracks_track_combo = ttk.Combobox(
            bar, textvariable=self.tracks_track_var,
            state='readonly', width=10,
        )
        self.tracks_track_combo.pack(side=tk.LEFT, padx=4)
        self.tracks_track_combo.bind(
            '<<ComboboxSelected>>',
            lambda e: self._refresh_tracks_table(),
        )
        self.tracks_info_var = tk.StringVar(
            value="Нет данных — нажмите «Рассчитать»")
        ttk.Label(bar, textvariable=self.tracks_info_var,
                  foreground="#555").pack(side=tk.LEFT, padx=8)
        ttk.Label(bar, text="Двойной клик по строке → перейти к кадру",
                  foreground="#888",
                  font=("TkDefaultFont", 8)).pack(side=tk.RIGHT)

        tree_frame = ttk.Frame(self.tracks_tab)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        columns = ('track_id', 'frame', 'point_index', 'y', 'x', 'width')
        self.tracks_tree = ttk.Treeview(
            tree_frame, columns=columns, show='headings')
        for c in columns:
            self.tracks_tree.heading(c, text=c)
            self.tracks_tree.column(c, width=90, anchor='e')
        self.tracks_tree.column('track_id', width=70, anchor='center')
        self.tracks_tree.column('frame', width=70, anchor='center')
        self.tracks_tree.column('point_index', width=90, anchor='center')
        self.tracks_tree.column('width', width=70, anchor='center')

        vsb = ttk.Scrollbar(tree_frame, orient='vertical',
                            command=self.tracks_tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient='horizontal',
                            command=self.tracks_tree.xview)
        self.tracks_tree.configure(yscroll=vsb.set, xscroll=hsb.set)
        self.tracks_tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')

        self.tracks_tree.bind('<Double-1>', self._on_tracks_double_click)

    def _refresh_tracks_table(self):
        self.tracks_tree.delete(*self.tracks_tree.get_children())
        if not self._track_rows:
            self.tracks_info_var.set("Нет данных — нажмите «Рассчитать»")
            return

        selected = self.tracks_track_var.get()
        rows = self._track_rows
        if selected != "все":
            try:
                tid = int(selected)
            except ValueError:
                tid = None
            if tid is not None:
                rows = [r for r in rows if r['track_id'] == tid]

        total = len(rows)
        limit = 5000
        shown = rows[:limit]
        for r in shown:
            self.tracks_tree.insert('', 'end', values=(
                r['track_id'], r['frame'], r['point_index'],
                f"{r['y']:.2f}", f"{r['x']:.2f}", f"{r['width']:.1f}",
            ))

        if total > limit:
            self.tracks_info_var.set(
                f"Показано {limit} из {total}. "
                f"Выберите трек, чтобы увидеть всё.")
        else:
            self.tracks_info_var.set(f"Строк: {total}")

    def _on_tracks_double_click(self, event):
        item = self.tracks_tree.identify_row(event.y)
        if not item:
            return
        values = self.tracks_tree.item(item, 'values')
        if not values:
            return
        try:
            frame = int(float(values[1]))
        except (ValueError, IndexError):
            return
        if self.engine is None:
            return
        self._goto_frame(frame)
        self.notebook.select(0)

    # --------------------------------------------------------------------
    # Вкладка 3: keypoints.csv
    # --------------------------------------------------------------------

    def _build_keypoints_tab(self):
        bar = ttk.Frame(self.kp_tab)
        bar.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(bar, text="Трек:").pack(side=tk.LEFT)
        self.keypoints_track_var = tk.StringVar(value="все")
        self.keypoints_track_combo = ttk.Combobox(
            bar, textvariable=self.keypoints_track_var,
            state='readonly', width=10,
        )
        self.keypoints_track_combo.pack(side=tk.LEFT, padx=4)
        self.keypoints_track_combo.bind(
            '<<ComboboxSelected>>',
            lambda e: self._refresh_keypoints_table(),
        )
        self.keypoints_info_var = tk.StringVar(
            value="Нет данных — нажмите «Рассчитать»")
        ttk.Label(bar, textvariable=self.keypoints_info_var,
                  foreground="#555").pack(side=tk.LEFT, padx=8)
        ttk.Label(bar, text="Двойной клик по строке → перейти к кадру",
                  foreground="#888",
                  font=("TkDefaultFont", 8)).pack(side=tk.RIGHT)

        tree_frame = ttk.Frame(self.kp_tab)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        columns = ('track_id', 'frame', 'end1_y', 'end1_x',
                   'mid_y', 'mid_x', 'end2_y', 'end2_x')
        self.kp_tree = ttk.Treeview(
            tree_frame, columns=columns, show='headings')
        for c in columns:
            self.kp_tree.heading(c, text=c)
            self.kp_tree.column(c, width=90, anchor='e')
        self.kp_tree.column('track_id', width=70, anchor='center')
        self.kp_tree.column('frame', width=70, anchor='center')

        vsb = ttk.Scrollbar(tree_frame, orient='vertical',
                            command=self.kp_tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient='horizontal',
                            command=self.kp_tree.xview)
        self.kp_tree.configure(yscroll=vsb.set, xscroll=hsb.set)
        self.kp_tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')

        self.kp_tree.bind('<Double-1>', self._on_keypoints_double_click)

    def _refresh_keypoints_table(self):
        self.kp_tree.delete(*self.kp_tree.get_children())
        if not self._keypoint_rows:
            self.keypoints_info_var.set("Нет данных — нажмите «Рассчитать»")
            return

        selected = self.keypoints_track_var.get()
        rows = self._keypoint_rows
        if selected != "все":
            try:
                tid = int(selected)
            except ValueError:
                tid = None
            if tid is not None:
                rows = [r for r in rows if r['track_id'] == tid]

        total = len(rows)
        for r in rows:
            self.kp_tree.insert('', 'end', values=(
                r['track_id'], r['frame'],
                f"{r['end1_y']:.2f}", f"{r['end1_x']:.2f}",
                f"{r['mid_y']:.2f}", f"{r['mid_x']:.2f}",
                f"{r['end2_y']:.2f}", f"{r['end2_x']:.2f}",
            ))
        self.keypoints_info_var.set(f"Строк: {total}")

    def _on_keypoints_double_click(self, event):
        item = self.kp_tree.identify_row(event.y)
        if not item:
            return
        values = self.kp_tree.item(item, 'values')
        if not values:
            return
        try:
            frame = int(float(values[1]))
        except (ValueError, IndexError):
            return
        if self.engine is None:
            return
        self._goto_frame(frame)
        self.notebook.select(0)

    # --------------------------------------------------------------------
    # Переключение вкладок / кэш таблиц
    # --------------------------------------------------------------------

    def _on_tab_changed(self, event=None):
        idx = self.notebook.index('current')
        if idx == 1:
            self._refresh_tracks_table()
        elif idx == 2:
            self._refresh_keypoints_table()

    def _populate_tables_cache(self):
        if not self.track_results:
            self._track_rows = []
            self._keypoint_rows = []
            return
        from ..core.export import build_track_rows
        try:
            self._track_rows, self._keypoint_rows = build_track_rows(
                self.track_results)
        except Exception:
            import traceback
            traceback.print_exc()
            self._track_rows = []
            self._keypoint_rows = []
            return

        track_ids = sorted(set(r['track_id'] for r in self._track_rows))
        options = ["все"] + [str(t) for t in track_ids]
        self.tracks_track_combo['values'] = options
        self.keypoints_track_combo['values'] = options
        self.tracks_track_var.set("все")
        self.keypoints_track_var.set("все")

    # ====================================================================
    # Клавиши
    # ====================================================================

    def _bind_keys(self):
        self.root.bind("<Left>",  lambda e: self._step_frame(-1))
        self.root.bind("<Right>", lambda e: self._step_frame(+1))
        self.root.bind("<Home>",  lambda e: self._goto_frame(0))
        self.root.bind("<End>",   lambda e: self._goto_frame(
            (self.engine.T - 1) if self.engine else 0))

    # ====================================================================
    # Открытие файла
    # ====================================================================

    def _open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Изображения", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),
                ("Все файлы", "*.*"),
            ])
        if not path:
            return

        arr = None
        try:
            arr = tifffile.imread(path)
        except Exception:
            try:
                arr = np.array(Image.open(path))
            except Exception as e:
                messagebox.showerror("Ошибка",
                                     f"Не удалось прочитать файл:\n{e}")
                return

        try:
            stack = to_stack(arr)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Непонятная форма данных:\n{e}")
            return

        self.engine = Engine(stack)
        self.result = None
        self.track_results = None
        self._track_rows = []
        self._keypoint_rows = []
        self.trajectories = {}
        self.selected_track_id = None
        self.current_frame = 0
        self._photo_orig = None
        self._photo_proc = None

        # Очистить список филаментов
        if self.filaments_tree is not None:
            self.filaments_tree.delete(*self.filaments_tree.get_children())
        self._clear_filament_info()

        self.frame_scale.config(from_=0, to=max(0, self.engine.T - 1))
        self.frame_scale.set(0)
        self.frame_lbl.config(text=f"0/{self.engine.T - 1}")
        self._render_original()

        if self.engine.model is not None:
            wsrc = (f"авто → {self.engine.weights_path}"
                    if self.engine.weights_auto_found
                    else self.engine.weights_path)
            self.status.config(
                text=f"Загружено: {path}  кадров={self.engine.T}  "
                     f"размер={self.engine.H}×{self.engine.W}  "
                     f"| веса: {wsrc}  |  расчёт…"
            )
            self.root.update_idletasks()
            self._do_recompute()
        else:
            self.status.config(
                text=f"Загружено: {path}  кадров={self.engine.T}  "
                     f"размер={self.engine.H}×{self.engine.W}  |  "
                     f"веса не найдены — положите best.pt в корень проекта "
                     f"или нажмите «Загрузить веса»"
            )
            self._ensure_load_weights_button()

    def _ensure_load_weights_button(self):
        if hasattr(self, '_load_weights_btn') and self._load_weights_btn:
            return
        self._load_weights_btn = ttk.Button(
            self.status, text="Загрузить веса…",
            command=self._load_weights_from_button,
        )
        self._load_weights_btn.pack(side=tk.RIGHT, padx=4)

    def _load_weights_from_button(self):
        if self.engine is None:
            messagebox.showinfo("Инфо", "Сначала откройте файл.")
            return
        path = filedialog.askopenfilename(
            title="Выберите файл весов U-Net (.pt)",
            filetypes=[("PyTorch weights", "*.pt"), ("Все файлы", "*.*")],
            initialdir=".",
        )
        if not path:
            return
        try:
            self.engine.load_weights(path)
            if hasattr(self, '_load_weights_btn') and self._load_weights_btn:
                self._load_weights_btn.destroy()
                self._load_weights_btn = None
            self.status.config(text=f"Веса загружены: {path}  |  расчёт…")
            self._do_recompute()
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Ошибка загрузки весов", str(e))

    # ====================================================================
    # Кадры
    # ====================================================================

    def _on_frame_scale(self, val):
        if self.engine is None:
            return
        self._goto_frame(int(float(val)), sync_scale=False)

    def _step_frame(self, delta):
        if self.engine is None:
            return
        self._goto_frame(self.current_frame + delta)

    def _goto_frame(self, t, sync_scale=True):
        if self.engine is None:
            return
        t = max(0, min(self.engine.T - 1, int(t)))
        if t == self.current_frame:
            return
        self.current_frame = t
        self.frame_lbl.config(text=f"{t}/{self.engine.T - 1}")
        if sync_scale:
            self.frame_scale.set(t)
        self._render_original()
        if self.track_results is not None:
            self.result = self.track_results[t]
            self._update_status()
            self._render()

    # ====================================================================
    # Параметры
    # ====================================================================

    def _on_param_change(self, key, value):
        setattr(self.params, key, value)
        if self.engine is not None:
            self.status.config(
                text="Параметры изменены. Нажмите «Рассчитать».")
        if self.show_processed.get():
            self._render_original()

    def _on_untangle_toggle(self):
        self.params.use_untangle = self.use_untangle.get()
        if self.engine is not None:
            self.status.config(
                text="Параметры untangle изменены. Нажмите «Рассчитать».")

    def _on_temporal_toggle(self):
        self.params.use_temporal_reconstruction = self.use_temporal.get()
        if self.engine is not None:
            self.status.config(
                text="Параметры реконструкции изменены. "
                     "Нажмите «Рассчитать».")

    def _on_show_processed(self):
        self._render_original()
        self._render()

    # ====================================================================
    # Пересчёт
    # ====================================================================

    def _do_recompute(self):
        if self.engine is None:
            messagebox.showinfo("Инфо", "Сначала откройте файл.")
            return
        if self.engine.model is None:
            messagebox.showinfo(
                "Инфо",
                "Веса модели не загружены. Положите best.pt в корень "
                "проекта или нажмите «Загрузить веса…»."
            )
            return

        try:
            self.status.config(text="Расчёт…")
            self.root.update_idletasks()

            def progress(t, T):
                self.status.config(text=f"U-Net + трекинг: кадр {t + 1}/{T}…")
                self.root.update_idletasks()

            self.track_results = self.engine.track_all(self.params, progress)
            self.result = self.track_results[self.current_frame]
            self._last_calc_params = TrackParams(**vars(self.params))
            self._update_status()
            self._populate_tables_cache()
            self._populate_trajectories()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка: {e}")
            return
        self._render()

    def _update_status(self):
        if self.result is None:
            return
        n = self.result['n_clusters']
        n_tracks = 0
        if self.track_results:
            all_tracks = set()
            for r in self.track_results:
                for c in r['clusters']:
                    if 'track_id' in c:
                        all_tracks.add(c['track_id'])
            n_tracks = len(all_tracks)
        p = self._last_calc_params

        tr = ""
        if self.engine and getattr(self.engine, 'last_temporal_report', None):
            rep = self.engine.last_temporal_report
            reconn = getattr(self.engine, 'last_reconnect_report', None) or {}
            split = getattr(self.engine, 'last_split_report', None) or {}
            bwd = getattr(self.engine, 'last_backward_split_report', None) or {}
            n_rc = reconn.get('n_reconnected', 0)
            n_sp = split.get('n_splits', 0)
            n_bw = bwd.get('n_splits', 0)
            if rep['n_gaps'] > 0 or n_rc > 0 or n_sp > 0 or n_bw > 0:
                tr = (f" | склеек: {n_rc}, "
                      f"назад-разбито: {n_bw}, "
                      f"восст.: {rep['n_reconstructed']}/{rep['n_gaps']}, "
                      f"разбито: {n_sp}")

        sel = ""
        if self.selected_track_id is not None:
            sel = f" | выделен: T{self.selected_track_id}"

        hint = "  |  ничего не найдено — снизьте порог." if n == 0 else ""
        self.status.config(
            text=f"кадр {self.current_frame}/{self.engine.T - 1} | "
                 f"кластеров: {n} | треков: {n_tracks} | "
                 f"порог={p.threshold:.2f}  "
                 f"радиус={p.cluster_radius}px  "
                 f"движ={p.movement_radius}px  "
                 f"untangle={'вкл' if p.use_untangle else 'выкл'}"
                 f"{tr}{sel}{hint}"
        )

    # ====================================================================
    # Рендер
    # ====================================================================

    def _render_original(self):
        if self.engine is None:
            return
        try:
            prep = None
            if self.show_processed.get() and self.engine.model is not None:
                prep = self.engine.get_preprocessed(
                    self.params, self.current_frame)
            img = render_original(self.engine, self.current_frame,
                                  preprocessed=prep)
            self._photo_orig = ImageTk.PhotoImage(img)
            self.orig_canvas.config(image=self._photo_orig, text="")
            self.orig_canvas.image = self._photo_orig
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка предпросмотра: {e}")

    def _render(self):
        if self.engine is None or self.result is None:
            return
        try:
            bg = None
            if self.show_processed.get() and self.engine.model is not None:
                bg = self.engine.get_preprocessed(
                    self._last_calc_params, self.current_frame)

            img, _ = render_result(
                self.engine, self.result, self.current_frame,
                self._last_calc_params,
                self.show_clusters.get(),
                self.show_numbers.get(),
                self.show_endpoints.get(),
                self.show_oval.get(),
                background=bg,
                color_mode=self.color_mode.get(),
                trajectories=self.trajectories,
                highlight_track_id=self.selected_track_id,
                show_trajectories=self.show_trajectories.get(),
            )
            self._photo_proc = ImageTk.PhotoImage(img)
            self.canvas.config(image=self._photo_proc, text="")
            self.canvas.image = self._photo_proc
            self._update_status()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка отрисовки: {e}")

    # ====================================================================
    # Сохранение
    # ====================================================================

    def _save_masks(self):
        if self.result is None:
            messagebox.showinfo("Инфо", "Нечего сохранять.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".tif", filetypes=[("TIFF", "*.tif")])
        if not path:
            return
        labels = self.result['labels']
        max_id = int(labels.max()) if labels.size else 0
        out = (labels.astype(np.uint16) if max_id <= 65535
               else labels.astype(np.int32))
        tifffile.imwrite(path, out)
        messagebox.showinfo(
            "Сохранено",
            f"Записано (кадр {self.current_frame}): {path}\n"
            f"Размер: {out.shape}, dtype={out.dtype}\n"
            f"Кластеров: {max_id}"
        )

    def _export_csv(self):
        if not self.track_results:
            messagebox.showinfo("Инфо", "Сначала нажмите «Рассчитать».")
            return
        folder = filedialog.askdirectory(title="Куда сохранить CSV")
        if not folder:
            return
        from ..core.export import write_csv_rows
        out = Path(folder)
        tp = out / 'tracks.csv'
        kp = out / 'keypoints.csv'
        try:
            if not self._track_rows:
                self._populate_tables_cache()
            write_csv_rows(self._track_rows, self._keypoint_rows, tp, kp)
            messagebox.showinfo(
                "Сохранено",
                f"tracks.csv: {len(self._track_rows)} строк\n"
                f"keypoints.csv: {len(self._keypoint_rows)} строк\n"
                f"Папка: {folder}"
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Ошибка экспорта", str(e))