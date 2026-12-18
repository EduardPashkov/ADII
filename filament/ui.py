"""Tkinter-интерфейс: загрузка, 2 ползунка, ползунок кадров, стрелки, галочки."""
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
        self.current_frame = 0
        self._recompute_job = None
        self._photo_orig = None
        self._photo_proc = None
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
        right = ttk.Frame(self.root, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        ttk.Button(right, text="Открыть изображение…",
                   command=self._open_file).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Сохранить маску текущего кадра…",
                   command=self._save_masks).pack(fill=tk.X, pady=2)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)



        # ---- галочки отображения ----
        ttk.Label(right, text="ОТОБРАЖЕНИЕ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.show_clusters = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right, text="Показывать кластеры (цветная заливка)",
            variable=self.show_clusters,
            command=self._render,
        ).pack(anchor=tk.W, padx=6, pady=1)

        self.show_numbers = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right, text="Показывать номера кластеров",
            variable=self.show_numbers,
            command=self._render,
        ).pack(anchor=tk.W, padx=6, pady=1)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        # ---- параметры ----
        ttk.Label(right, text="ПАРАМЕТРЫ",
                  font=("TkDefaultFont", 10, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6)

        self.params = Params()
        self.sliders = {}

        self.sliders['brightness_pct'] = ParamSlider(
            right, 'brightness_pct', 'Порог яркости, %',
            'Пиксель считается филаментом, если он ярче этого % от максимума '
            'кадра. Ниже — больше найдётся (и шума). Выше — только самое яркое.',
            0, 100, self.params.brightness_pct, True,
            self._on_param_change,
        )

        self.sliders['cluster_radius'] = ParamSlider(
            right, 'cluster_radius', 'Радиус объединения, px',
            'Пиксели на расстоянии ≤ радиуса объединяются в один кластер. '
            '0 = не объединять. Больше — сильнее склеивает близкие филаменты.',
            0, 50, self.params.cluster_radius, True,
            self._on_param_change,
        )

        self.sliders['min_cluster_pixels'] = ParamSlider(
            right, 'min_cluster_pixels', 'Мин. пикселей в кластере',
            'Кластеры, в которых меньше этого числа ярких пикселей, '
            'отбрасываются — не рисуются и не нумеруются. '
            'Помогает убрать мелкий шум.',
            1, 500, self.params.min_cluster_pixels, True,
            self._on_param_change,
        )

        self.show_endpoints = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right, text="Показывать голову/хвост (H/T)",
            variable=self.show_endpoints,
            command=self._render,
        ).pack(anchor=tk.W, padx=6, pady=1)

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
            stack = self._to_stack(arr)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Непонятная форма данных:\n{e}")
            return

        self.engine = Engine(stack)
        self.result = None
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
        self._schedule_recompute(immediate=True)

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
        self._schedule_recompute(immediate=True)

    # ---------- пересчёт ----------

    def _on_param_change(self, key, value):
        setattr(self.params, key, value)
        self._schedule_recompute()

    def _schedule_recompute(self, immediate=False):
        if self.engine is None:
            return
        if self._recompute_job is not None:
            try:
                self.root.after_cancel(self._recompute_job)
            except Exception:
                pass
            self._recompute_job = None
        self.status.config(text="Пересчёт…")
        self._recompute_job = self.root.after(
            50 if immediate else 200, self._do_recompute)

    def _do_recompute(self):
        self._recompute_job = None
        if self.engine is None:
            return
        try:
            self.root.update_idletasks()
            self.result = self.engine.run(self.params, self.current_frame)
            n = self.result['n_clusters']
            pct = self.result['filament_pct']
            hint = "  |  Ничего не найдено — снизьте порог яркости." if n == 0 else ""
            self.status.config(
                text=f"кадр {self.current_frame}/{self.engine.T - 1} | "
                     f"{self.result['elapsed'] * 1000:.0f} мс | "
                     f"кластеров: {n} | филамент-пикселей: {pct:.2f}% | "
                     f"порог={self.params.brightness_pct:.0f}%  "
                     f"радиус={self.params.cluster_radius}px{hint}"
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка: {e}")
            return
        self._render()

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
            show_clusters = self.show_clusters.get()
            show_numbers = self.show_numbers.get()
            show_endpoints = self.show_endpoints.get()

            # 1. Цветная заливка кластеров
            if show_clusters:
                alpha = 0.6
                for c in self.result['clusters']:
                    cid = c['id']
                    m = labels == cid
                    if not m.any():
                        continue
                    col = np.array(cluster_color(cid), dtype=np.uint8)
                    rgb[m] = (rgb[m] * (1 - alpha) + col * alpha).astype(np.uint8)

            img = Image.fromarray(rgb)

            # 2. Масштабирование
            scale = 1.0
            if max(H_img, W_img) > 700:
                scale = 700.0 / max(H_img, W_img)
                img = img.resize((int(W_img * scale), int(H_img * scale)),
                                 Image.NEAREST)

            # 3. Рисование поверх — ВСЕГДА создаём draw, рисуем ДО PhotoImage
            draw = ImageDraw.Draw(img)
            font = get_font()

            # 3a. Номера кластеров
            if show_numbers:
                for c in self.result['clusters']:
                    px = int(c['cx'] * scale)
                    py = int(c['cy'] * scale)
                    text = str(c['id'])
                    try:
                        bbox = draw.textbbox((0, 0), text, font=font)
                        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    except AttributeError:
                        tw, th = draw.textsize(text, font=font)
                    draw.rectangle(
                        [px - tw / 2 - 3, py - th / 2 - 2,
                         px + tw / 2 + 3, py + th / 2 + 2],
                        fill=(0, 0, 0),
                    )
                    draw.text((px - tw / 2, py - th / 2), text,
                              fill=(255, 255, 255), font=font)

            # 3b. Маркеры головы/хвоста
            if show_endpoints:
                for c in self.result['clusters']:
                    head = c.get('head')
                    tail = c.get('tail')
                    if head is not None:
                        try:
                            self._draw_marker(draw, head, scale, (0, 220, 0), 'H')
                        except Exception:
                            pass
                    if tail is not None:
                        try:
                            self._draw_marker(draw, tail, scale, (255, 40, 40), 'T')
                        except Exception:
                            pass

            # 4. PhotoImage — в самом конце, чтобы всё нарисованное попало в кадр
            self._photo_proc = ImageTk.PhotoImage(img)
            self.canvas.config(image=self._photo_proc, text="")
            self.canvas.image = self._photo_proc

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.config(text=f"Ошибка отрисовки: {e}")
    @staticmethod
    def _draw_marker(draw, pt_yx, scale, color, label):
        """Нарисовать кружок с буквой в точке (y, x) исходного изображения."""
        y, x = pt_yx
        py = int(y * scale)
        px = int(x * scale)
        r = 7
        draw.ellipse([px - r, py - r, px + r, py + r],
                     fill=color, outline=(0, 0, 0), width=1)
        # буква по центру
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