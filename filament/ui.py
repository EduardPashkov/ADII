"""Tkinter-интерфейс: загрузка, ползунки, кнопка Рассчитать, отрисовка."""
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import tifffile
from PIL import Image, ImageTk, ImageDraw

from .engine import Engine
from .params import Params
from .colors import cluster_color, get_font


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

        right = ttk.Frame(self.root, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        ttk.Button(right, text="Открыть изображение…",
                   command=self._open_file).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Сохранить маску текущего кадра…",
                   command=self._save_masks).pack(fill=tk.X, pady=2)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(right, text="ОТОБРАЖЕНИЕ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.show_clusters = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать кластеры",
                        variable=self.show_clusters,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_numbers = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать номера треков (T…)",
                        variable=self.show_numbers,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_endpoints = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать голову/хвост (H/T)",
                        variable=self.show_endpoints,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        self.show_oval = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать полуовал движения",
                        variable=self.show_oval,
                        command=self._render).pack(anchor=tk.W, padx=6, pady=1)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(right, text="ПАРАМЕТРЫ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.params = Params()
        self.sliders = {}

        self.sliders['brightness_pct'] = ParamSlider(
            right, 'brightness_pct', 'Порог яркости, %',
            'Пиксель считается филаментом, если он ярче этого % от максимума кадра.',
            0, 100, self.params.brightness_pct, True, self._on_param_change)

        self.sliders['cluster_radius'] = ParamSlider(
            right, 'cluster_radius', 'Радиус объединения, px',
            'Пиксели на расстоянии ≤ радиуса объединяются в один кластер.',
            0, 50, self.params.cluster_radius, True, self._on_param_change)

        self.sliders['min_cluster_pixels'] = ParamSlider(
            right, 'min_cluster_pixels', 'Мин. пикселей в кластере',
            'Кластеры меньше этого числа пикселей отбрасываются.',
            1, 500, self.params.min_cluster_pixels, True, self._on_param_change)

        self.sliders['movement_radius'] = ParamSlider(
            right, 'movement_radius', 'Радиус движения, px',
            'Размер полуовала, в котором может оказаться тот же кластер '
            'на следующем кадре. Больше — допускается сильнее сдвиг.',
            1, 100, self.params.movement_radius, True, self._on_param_change)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        # Кнопка пересчёта
        self.calc_btn = tk.Button(
            right, text="▶  РАССЧИТАТЬ",
            font=("TkDefaultFont", 12, "bold"),
            bg="#0066aa", fg="white",
            activebackground="#005090", activeforeground="white",
            relief=tk.RAISED, bd=2, pady=8,
            command=self._do_recompute,
        )
        self.calc_btn.pack(fill=tk.X, padx=6, pady=4)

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
            stack = self._to_stack(arr)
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

    @staticmethod
    def _to_stack(arr):
        if arr.ndim == 2:
            return arr[None, ...]
        if arr.ndim == 3:
            if arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
                return arr[..., :3].astype(np.float32).mean(axis=-1)[None, ...]
            return arr
        if arr.ndim == 4:
            if arr.shape[-1] in (3, 4):
                return arr[..., :3].astype(np.float32).mean(axis=-1)
            return arr[..., 0]
        raise ValueError(f"Форма {arr.shape} не поддерживается")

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
                text="Параметры изменены. Нажмите «Рассчитать» "
                     "(или стрелки — для листания по последнему расчёту)."
            )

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
            # запоминаем параметры, с которыми считали — для отрисовки овалов
            self._last_calc_params = Params(
                brightness_pct=self.params.brightness_pct,
                cluster_radius=self.params.cluster_radius,
                min_cluster_pixels=self.params.min_cluster_pixels,
                movement_radius=self.params.movement_radius,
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
        self.status.config(
            text=f"кадр {self.current_frame}/{self.engine.T - 1} | "
                 f"кластеров: {n} | треков: {n_tracks} | "
                 f"филамент-пикселей: {pct:.2f}% | "
                 f"порог={p.brightness_pct:.0f}%  "
                 f"радиус={p.cluster_radius}px  "
                 f"движ={p.movement_radius}px{hint}"
        )

    # ---------- рендер ----------

    def _frame_to_rgb(self, t):
        f = self.engine.norm[t]
        return (np.stack([f, f, f], axis=-1) * 255).astype(np.uint8)

    @staticmethod
    def _scale_pil(rgb, max_dim=700):
        H, W = rgb.shape[:2]
        s = min(1.0, max_dim / max(H, W))
        img = Image.fromarray(rgb)
        if s < 1.0:
            img = img.resize((int(W * s), int(H * s)), Image.NEAREST)
        return img, s

    def _render_original(self):
        if self.engine is None:
            return
        rgb = self._frame_to_rgb(self.current_frame)
        img, _ = self._scale_pil(rgb)
        self._photo_orig = ImageTk.PhotoImage(img)
        self.orig_canvas.config(image=self._photo_orig, text="")
        self.orig_canvas.image = self._photo_orig

    def _render(self):
        if self.engine is None or self.result is None:
            return
        try:
            rgb = self._frame_to_rgb(self.current_frame).copy()
            H_img, W_img = rgb.shape[:2]
            labels = self.result['labels']

            if self.show_clusters.get():
                alpha = 0.6
                for c in self.result['clusters']:
                    cid = c['id']
                    m = labels == cid
                    if not m.any():
                        continue
                    col = np.array(cluster_color(cid), dtype=np.uint8)
                    rgb[m] = (rgb[m] * (1 - alpha) + col * alpha).astype(np.uint8)

            img = Image.fromarray(rgb)

            scale = 1.0
            if max(H_img, W_img) > 700:
                scale = 700.0 / max(H_img, W_img)
                img = img.resize((int(W_img * scale), int(H_img * scale)),
                                 Image.NEAREST)

            draw = ImageDraw.Draw(img)
            font = get_font()

            # Полуовалы — используем radius из _last_calc_params
            if self.show_oval.get():
                oval_L = self._last_calc_params.movement_radius
                for c in self.result['clusters']:
                    # Стоящий на месте кластер не показываем с овалом
                    if c.get('_stationary', False):
                        continue
                    ovals = self._cluster_ovals(c, oval_L)
                    for oval in ovals:
                        self._draw_oval(draw, oval, scale, (0, 170, 255))

            # Номера треков
            if self.show_numbers.get():
                for c in self.result['clusters']:
                    tid = c.get('track_id')
                    text = f"T{tid}" if tid is not None else str(c['id'])
                    px = int(c['cx'] * scale)
                    py = int(c['cy'] * scale)
                    self._draw_label(draw, font, px, py, text,
                                     bg=(0, 0, 0), fg=(255, 255, 255))

            # H/T
            if self.show_endpoints.get():
                for c in self.result['clusters']:
                    head = c.get('head')
                    tail = c.get('tail')
                    if head is not None:
                        self._draw_marker(draw, head, scale, (0, 220, 0), 'H')
                    if tail is not None:
                        self._draw_marker(draw, tail, scale, (255, 40, 40), 'T')

            self._photo_proc = ImageTk.PhotoImage(img)
            self.canvas.config(image=self._photo_proc, text="")
            self.canvas.image = self._photo_proc

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка отрисовки: {e}")

    def _cluster_ovals(self, cluster, L):
        """Два полуовала: от tail в сторону от head, и наоборот."""
        head = cluster.get('head')
        tail = cluster.get('tail')
        if head is None or tail is None:
            return []
        hy, hx = head
        ty, tx = tail
        dy = ty - hy
        dx = tx - hx
        length = math.hypot(dy, dx)
        if length < 1e-6:
            return []
        dir_y = dy / length
        dir_x = dx / length
        W = L * 0.6
        return [
            {'center': (ty, tx), 'dir': (dir_y, dir_x), 'L': L, 'W': W},
            {'center': (hy, hx), 'dir': (-dir_y, -dir_x), 'L': L, 'W': W},
        ]

    def _draw_oval(self, draw, oval, scale, color):
        cy, cx = oval['center']
        dy, dx = oval['dir']
        perp_y, perp_x = -dx, dy
        L, W = oval['L'], oval['W']

        n = 30
        pts = []
        for i in range(n + 1):
            theta = -math.pi / 2 + i * math.pi / n
            x_local = L * math.cos(theta)
            y_local = W * math.sin(theta)
            px = cx + x_local * dx + y_local * perp_x
            py = cy + x_local * dy + y_local * perp_y
            pts.append((px * scale, py * scale))

        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=color, width=2)
        draw.line([pts[-1], pts[0]], fill=color, width=2)

    @staticmethod
    def _draw_label(draw, font, px, py, text, bg, fg):
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = draw.textsize(text, font=font)
        draw.rectangle(
            [px - tw / 2 - 3, py - th / 2 - 2,
             px + tw / 2 + 3, py + th / 2 + 2],
            fill=bg,
        )
        draw.text((px - tw / 2, py - th / 2), text, fill=fg, font=font)

    @staticmethod
    def _draw_marker(draw, pt_yx, scale, color, label):
        y, x = pt_yx
        py = int(y * scale)
        px = int(x * scale)
        r = 7
        draw.ellipse([px - r, py - r, px + r, py + r],
                     fill=color, outline=(0, 0, 0), width=1)
        font = get_font()
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = draw.textsize(label, font=font)
        draw.text((px - tw / 2, py - th / 2), label,
                  fill=(255, 255, 255), font=font)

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