"""App — Tkinter-интерфейс и оркестрация."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import tifffile
from PIL import Image, ImageTk

from ..Engine import Engine
from ..params import Params
from .slider import ParamSlider
from .conversion import to_stack
from .render import render_result, render_original


class App:
    def __init__(self, root):
        self.root = root
        root.title("Поиск филаментов")
        self.engine = None
        self.result = None
        self.track_results = None
        self.current_frame = 0
        self._photo_orig = None
        self._photo_proc = None
        self._last_calc_params = Params()
        self._build_ui()
        self._bind_keys()

    # ---------- UI ----------

    def _build_ui(self):
        self.status = ttk.Label(self.root, text="Готово.", anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=2)

        # ---- полоса кадров снизу ----
        fbar = ttk.Frame(self.root)
        fbar.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(0, 4))
        ttk.Label(fbar, text="Кадр:").pack(side=tk.LEFT)
        self.frame_scale = ttk.Scale(
            fbar, from_=0, to=0, orient=tk.HORIZONTAL,
            command=self._on_frame_scale,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.frame_lbl = ttk.Label(fbar, text="0/0", width=10, anchor=tk.E)
        self.frame_lbl.pack(side=tk.LEFT)
        ttk.Label(fbar, text="← →  стрелки",
                  foreground="#888888",
                  font=("TkDefaultFont", 8)).pack(side=tk.LEFT, padx=(6, 0))

        # ---- правая панель ----
        right = ttk.Frame(self.root, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        # Верх: файлы (фикс)
        ttk.Button(right, text="Открыть изображение…",
                   command=self._open_file).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Сохранить маску текущего кадра…",
                   command=self._save_masks).pack(fill=tk.X, pady=2)

        # Низ: кнопка РАССЧИТАТЬ (фикс, всегда видна)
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

        # Середина: прокручиваемая область
        scroll_container = ttk.Frame(right)
        scroll_container.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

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

        # Колесо мыши — только над областью параметров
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

        # ================================================================
        # ВСЁ — в params_inner
        # ================================================================

        # ---- ОТОБРАЖЕНИЕ ----
        ttk.Label(params_inner, text="ОТОБРАЖЕНИЕ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6, pady=(6, 0))

        self.show_processed = tk.BooleanVar(value=False)
        ttk.Checkbutton(params_inner,
                        text="Показывать обработанный кадр (Frangi)",
                        variable=self.show_processed,
                        command=self._on_show_processed
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_clusters = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать кластеры",
                        variable=self.show_clusters,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_numbers = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать номера треков (T…)",
                        variable=self.show_numbers,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_endpoints = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать голову/хвост (H/T)",
                        variable=self.show_endpoints,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_oval = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_inner, text="Показывать полуовал движения",
                        variable=self.show_oval,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        # ---- ПАРАМЕТРЫ ----
        ttk.Separator(params_inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(params_inner, text="ПАРАМЕТРЫ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.params = Params()
        self.sliders = {}

        self.sliders['brightness_pct'] = ParamSlider(
            params_inner, 'brightness_pct', 'Порог яркости, %',
            'Пиксель считается филаментом, если он ярче этого % от максимума '
            'кадра (после предобработки). Ниже — больше найдётся (и шума).',
            0, 100, self.params.brightness_pct, True, self._on_param_change)

        self.sliders['cluster_radius'] = ParamSlider(
            params_inner, 'cluster_radius', 'Радиус объединения, px',
            'Пиксели на расстоянии ≤ радиуса объединяются в один кластер. '
            '0 = не объединять. Больше — сильнее склеивает близкие филаменты.',
            0, 50, self.params.cluster_radius, True, self._on_param_change)

        self.sliders['min_cluster_pixels'] = ParamSlider(
            params_inner, 'min_cluster_pixels', 'Мин. пикселей в кластере',
            'Кластеры меньше этого числа пикселей отбрасываются.',
            1, 500, self.params.min_cluster_pixels, True, self._on_param_change)

        self.sliders['movement_radius'] = ParamSlider(
            params_inner, 'movement_radius', 'Радиус движения, px',
            'Размер полуовала, в котором может оказаться тот же кластер '
            'на следующем кадре. Больше — допускается сильнее сдвиг.',
            1, 100, self.params.movement_radius, True, self._on_param_change)

        # ---- ПРЕДОБРАБОТКА ----
        ttk.Separator(params_inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(params_inner, text="ПРЕДОБРАБОТКА",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.use_frangi = tk.BooleanVar(value=self.params.use_frangi)
        ttk.Checkbutton(params_inner, text="Усиливать филаменты (Frangi)",
                        variable=self.use_frangi,
                        command=self._on_preprocess_toggle
                        ).pack(anchor=tk.W, padx=6, pady=1)

        self.sliders['frangi_max_sigma'] = ParamSlider(
            params_inner, 'frangi_max_sigma', 'Frangi: макс. сигма',
            'Примерно половина ширины филамента в пикселях. '
            'Определяет, структуры какой толщины искать.',
            1, 15, self.params.frangi_max_sigma, True, self._on_param_change)

        # ---- изображения ----
        images = ttk.Frame(self.root)
        images.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        images.columnconfigure(0, weight=1, uniform="img")
        images.columnconfigure(1, weight=1, uniform="img")
        images.rowconfigure(0, weight=1)

        of = ttk.LabelFrame(images, text="Исходный кадр")
        of.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.orig_canvas = ttk.Label(of, text="Откройте изображение...",
                                     anchor=tk.CENTER)
        self.orig_canvas.pack(fill=tk.BOTH, expand=True)

        pf = ttk.LabelFrame(images, text="Найденные кластеры")
        pf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.canvas = ttk.Label(pf, text="Откройте изображение...",
                                anchor=tk.CENTER)
        self.canvas.pack(fill=tk.BOTH, expand=True)

    def _bind_keys(self):
        self.root.bind("<Left>",  lambda e: self._step_frame(-1))
        self.root.bind("<Right>", lambda e: self._step_frame(+1))
        self.root.bind("<Home>",  lambda e: self._goto_frame(0))
        self.root.bind("<End>",   lambda e: self._goto_frame(
            (self.engine.T - 1) if self.engine else 0))

    # ---------- загрузка ----------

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
                messagebox.showerror("Ошибка", f"Не удалось прочитать файл:\n{e}")
                return

        try:
            stack = to_stack(arr)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Непонятная форма данных:\n{e}")
            return

        self.engine = Engine(stack)
        self.result = None
        self.track_results = None
        self.current_frame = 0
        self._photo_orig = None
        self._photo_proc = None

        self.frame_scale.config(from_=0, to=max(0, self.engine.T - 1))
        self.frame_scale.set(0)
        self.frame_lbl.config(text=f"0/{self.engine.T - 1}")
        self.status.config(
            text=f"Загружено: {path}  кадров={self.engine.T}  "
                 f"размер={self.engine.H}×{self.engine.W}"
        )
        self._render_original()
        self._do_recompute()

    # ---------- кадры ----------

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

    # ---------- параметры (без пересчёта) ----------

    def _on_param_change(self, key, value):
        setattr(self.params, key, value)
        if self.engine is not None:
            self.status.config(
                text="Параметры изменены. Нажмите «Рассчитать»."
            )
        if self.show_processed.get():
            self._render_original()

    def _on_preprocess_toggle(self):
        self.params.use_frangi = self.use_frangi.get()
        if self.engine is not None:
            self.status.config(
                text="Параметры предобработки изменены. Нажмите «Рассчитать»."
            )
        if self.show_processed.get():
            self._render_original()

    def _on_show_processed(self):
        self._render_original()
        self._render()

    # ---------- пересчёт по кнопке ----------

    def _do_recompute(self):
        if self.engine is None:
            messagebox.showinfo("Инфо", "Сначала откройте файл.")
            return
        try:
            self.status.config(text="Расчёт…")
            self.root.update_idletasks()

            def progress(t, T):
                self.status.config(text=f"Трекинг: кадр {t + 1}/{T}…")
                self.root.update_idletasks()

            self.track_results = self.engine.track_all(self.params, progress)
            self.result = self.track_results[self.current_frame]
            self._last_calc_params = Params(
                brightness_pct=self.params.brightness_pct,
                cluster_radius=self.params.cluster_radius,
                min_cluster_pixels=self.params.min_cluster_pixels,
                movement_radius=self.params.movement_radius,
                use_rolling_ball=self.params.use_rolling_ball,
                rolling_radius=self.params.rolling_radius,
                use_frangi=self.params.use_frangi,
                frangi_max_sigma=self.params.frangi_max_sigma,
            )
            self._update_status()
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
        pct = self.result['filament_pct']
        n_tracks = 0
        if self.track_results:
            all_tracks = set()
            for r in self.track_results:
                for c in r['clusters']:
                    if 'track_id' in c:
                        all_tracks.add(c['track_id'])
            n_tracks = len(all_tracks)
        hint = "  |  Ничего не найдено — снизьте порог." if n == 0 else ""
        p = self._last_calc_params
        fr = f"Fr={p.frangi_max_sigma}" if p.use_frangi else "без Frangi"
        self.status.config(
            text=f"кадр {self.current_frame}/{self.engine.T - 1} | "
                 f"кластеров: {n} | треков: {n_tracks} | "
                 f"филамент-пикселей: {pct:.2f}% | "
                 f"порог={p.brightness_pct:.0f}%  "
                 f"радиус={p.cluster_radius}px  "
                 f"движ={p.movement_radius}px  [{fr}]{hint}"
        )

    # ---------- рендер ----------

    def _render_original(self):
        if self.engine is None:
            return
        try:
            prep = None
            if self.show_processed.get():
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
            if self.show_processed.get():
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
            )
            self._photo_proc = ImageTk.PhotoImage(img)
            self.canvas.config(image=self._photo_proc, text="")
            self.canvas.image = self._photo_proc
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка отрисовки: {e}")

    # ---------- сохранение ----------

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
        out = labels.astype(np.uint16) if max_id <= 65535 else labels.astype(np.int32)
        tifffile.imwrite(path, out)
        messagebox.showinfo(
            "Сохранено",
            f"Записано (кадр {self.current_frame}): {path}\n"
            f"Размер: {out.shape}, dtype={out.dtype}\n"
            f"Кластеров: {max_id}"
        )