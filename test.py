#!/usr/bin/env python3
"""
Поиск филаментов — интерактивный инструмент.
Загружает TIFF-стек (T×H×W), позволяет крутить параметры ползунками,
строит клеточную маску филаментов.

Раскладка: [исходное] [результат] [панель параметров]

Установка:
    pip install numpy scipy scikit-image tifffile pillow

Запуск:
    python test.py
"""
import sys

try:
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.ndimage import gaussian_laplace
    from skimage.filters import sato
    import tifffile
    from PIL import Image, ImageTk, ImageDraw, ImageFont
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError as e:
    missing = str(e).split("'")[-2] if "'" in str(e) else str(e)
    print(f"Не хватает пакета: {missing}")
    print("Поставьте: pip install numpy scipy scikit-image tifffile pillow")
    sys.exit(1)

import time
from dataclasses import dataclass


# ============================================================
# Цвета и шрифты для отрисовки
# ============================================================

def _hsv_to_rgb(h, s, v):
    i = int(h * 6)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i %= 6
    if i == 0: return (v, t, p)
    if i == 1: return (q, v, p)
    if i == 2: return (p, v, t)
    if i == 3: return (p, q, v)
    if i == 4: return (t, p, v)
    return (v, p, q)


def _track_color(tid):
    """Уникальный цвет на трек: hue по золотому сечению (максимально далёкие соседние)."""
    hue = (tid * 0.618033988749895) % 1.0
    r, g, b = _hsv_to_rgb(hue, 0.85, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def _get_font():
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 11)
    except Exception:
        try:
            return ImageFont.truetype("Arial.ttf", 11)
        except Exception:
            return ImageFont.load_default()


# ============================================================
# Параметры
# ============================================================

@dataclass
class Params:
    # основные
    threshold_pct: float = 50.0     # 0-100, доля от пика
    cell_size: int = 6
    link_distance_gate: float = 30.0
    min_track_length: int = 3
    min_elongation: float = 2.0

    # расширенные
    bg_percentile: float = 20.0
    min_cells_per_cluster: int = 1
    max_missed_frames: int = 2
    brightness_slope_min: float = 0.01
    slope_r2_min: float = 0.5


# ============================================================
# Движок
# ============================================================

class Engine:
    def __init__(self, frames: np.ndarray):
        self.frames = frames.astype(np.float32, copy=False)
        self.T, self.H, self.W = self.frames.shape
        self._cache_valid = False
        self._cached_bg_pct = None
        self.combined = None

    def ensure_cache(self, params: Params, log=print):
        if self._cache_valid and self._cached_bg_pct == params.bg_percentile:
            return
        log(f"[кэш] фон (перцентиль {params.bg_percentile})...")
        bg = np.percentile(self.frames, params.bg_percentile, axis=0)
        signal = np.clip(self.frames - bg, 0, None)

        log(f"[кэш] гребень Sato для {self.T} кадров...")
        ridge = np.empty_like(signal)
        for t in range(self.T):
            ridge[t] = sato(signal[t], sigmas=[1, 2, 3])

        log(f"[кэш] пятна LoG для {self.T} кадров...")
        blob = np.empty_like(signal)
        for t in range(self.T):
            resp = np.zeros_like(signal[t])
            for s in (1.0, 2.0, 3.0):
                r = -gaussian_laplace(signal[t], sigma=s) * (s ** 2)
                resp = np.maximum(resp, r)
            blob[t] = resp

        def norm(a):
            scale = max(float(np.percentile(a, 99.5)), 1e-6)
            return np.clip(a / scale, 0, 1)

        log("[кэш] нормализация...")
        sn = norm(signal)
        rn = norm(ridge)
        bn = norm(blob)
        self.combined = np.maximum(np.maximum(sn, rn), bn)

        self._cache_valid = True
        self._cached_bg_pct = params.bg_percentile
        log("[кэш] готово.")

    def run(self, params: Params):
        t0 = time.time()
        self.ensure_cache(params)

        th = params.threshold_pct / 100.0
        cand = self.combined > th

        cs = int(max(1, min(params.cell_size, self.H, self.W)))
        cH, cW = self.H // cs, self.W // cs
        if cH == 0 or cW == 0:
            raise ValueError(f"Клетка {cs}px больше изображения {self.H}×{self.W}")
        Hc, Wc = cH * cs, cW * cs

        cells = np.zeros((self.T, cH, cW), dtype=bool)
        scores = np.zeros((self.T, cH, cW), dtype=np.float32)
        for t in range(self.T):
            cells[t] = cand[t, :Hc, :Wc].reshape(cH, cs, cW, cs).any(axis=(1, 3))
            scores[t] = self.combined[t, :Hc, :Wc].reshape(cH, cs, cW, cs).max(axis=(1, 3))

        mean_cand_pct = float(cells.mean()) * 100.0

        clusters_per_frame = self._clusters(cells, scores, params)
        tracks = self._track(clusters_per_frame, params)
        self._classify(tracks, params)
        out_cells = self._build_output(tracks, clusters_per_frame, cH, cW)

        return {
            'cells': out_cells,
            'clusters': clusters_per_frame,
            'tracks': tracks,
            'elapsed': time.time() - t0,
            'cell_size_used': cs,
            'grid': (cH, cW),
            'cand_pct': mean_cand_pct,
        }

    def _clusters(self, cells, scores, params):
        out = []
        for t in range(self.T):
            lbl, n = ndi.label(cells[t])
            cl = []
            for i in range(1, n + 1):
                ys, xs = np.where(lbl == i)
                if len(ys) < params.min_cells_per_cluster:
                    continue
                cl.append({
                    'id': i,
                    'cells': list(zip(ys.tolist(), xs.tolist())),
                    'centroid': (float(ys.mean()), float(xs.mean())),
                    'size': int(len(ys)),
                    'max_signal': float(scores[t][lbl == i].max()),
                })
            out.append(cl)
        return out

    def _track(self, clusters_per_frame, params):
        active, finished = [], []
        next_id = 0
        for t in range(self.T):
            cl = clusters_per_frame[t]
            used = set()
            matches = []
            for tr in active:
                py, px = tr['last_centroid']
                for i, c in enumerate(cl):
                    if i in used:
                        continue
                    cy, cx = c['centroid']
                    d = float(np.hypot(cy - py, cx - px))
                    if d <= params.link_distance_gate:
                        matches.append((d, tr, i, c))
            matches.sort(key=lambda x: x[0])
            for _d, tr, i, c in matches:
                if i in used or tr['last_t'] == t:
                    continue
                tr['frames_present'].append(t)
                tr['frame_cluster_idx'][t] = i
                tr['last_centroid'] = c['centroid']
                tr['last_t'] = t
                tr['signals'].append(c['max_signal'])
                tr['sizes'].append(c['size'])
                tr['last_cells'] = c['cells']
                used.add(i)
            for i, c in enumerate(cl):
                if i in used:
                    continue
                active.append({
                    'id': next_id,
                    'frames_present': [t],
                    'frame_cluster_idx': {t: i},
                    'last_centroid': c['centroid'],
                    'last_t': t,
                    'signals': [c['max_signal']],
                    'sizes': [c['size']],
                    'last_cells': c['cells'],
                })
                next_id += 1
            still = []
            for tr in active:
                if t - tr['last_t'] > params.max_missed_frames:
                    finished.append(tr)
                else:
                    still.append(tr)
            active = still
        finished.extend(active)
        return finished

    def _classify(self, tracks, params):
        for tr in tracks:
            n = len(tr['frames_present'])
            tr['n'] = n
            tr['elongation'] = self._elongation(tr['last_cells'])
            if n >= 3:
                t_arr = np.array(tr['frames_present'], dtype=float)
                s_arr = np.array(tr['signals'], dtype=float)
                tm, sm = t_arr.mean(), s_arr.mean()
                slope = float(np.sum((t_arr - tm) * (s_arr - sm)) /
                              (np.sum((t_arr - tm) ** 2) + 1e-6))
                pred = sm + slope * (t_arr - tm)
                ss_res = float(np.sum((s_arr - pred) ** 2))
                ss_tot = float(np.sum((s_arr - sm) ** 2)) + 1e-6
                r2 = 1.0 - ss_res / ss_tot
            else:
                slope, r2 = 0.0, 0.0
            tr['brightness_slope'] = slope
            tr['slope_r2'] = r2

            if n < params.min_track_length:
                tr['cls'] = 'noise'; tr['cls_id'] = 0
            elif tr['elongation'] >= params.min_elongation:
                tr['cls'] = 'linear'; tr['cls_id'] = 1
            elif slope >= params.brightness_slope_min and r2 >= params.slope_r2_min:
                tr['cls'] = 'z'; tr['cls_id'] = 2
            else:
                tr['cls'] = 'unconfirmed'; tr['cls_id'] = 3

    @staticmethod
    def _elongation(cells):
        if len(cells) < 2:
            return 1.0
        pts = np.array(cells, dtype=float)
        pts -= pts.mean(axis=0)
        try:
            cov = np.cov(pts.T)
            ev = np.linalg.eigvalsh(cov)
            return float(ev[-1] / (ev[0] + 1e-6))
        except Exception:
            return 1.0

    def _build_output(self, tracks, clusters_per_frame, cH, cW):
        # ВАЖНО: пишем track_id + 1 (0 = фон), а не класс.
        out = np.zeros((self.T, cH, cW), dtype=np.int32)
        for tr in tracks:
            if tr['cls_id'] == 0:
                continue  # шум в маску не попадает
            tid = tr['id'] + 1
            for t in tr['frames_present']:
                idx = tr['frame_cluster_idx'][t]
                for y, x in clusters_per_frame[t][idx]['cells']:
                    if 0 <= y < cH and 0 <= x < cW:
                        out[t, y, x] = tid
        return out


# ============================================================
# UI
# ============================================================

MAIN_SLIDERS = [
    ('threshold_pct', 'Порог яркости, %',
     'Пиксель становится кандидатом, если он ярче этого % от пика. '
     'Ниже = больше найдётся (и шума). Выше = только самое яркое.',
     0, 100, 50.0, True, False),
    ('cell_size', 'Размер клетки, px',
     'Размер ячейки сетки. Меньше — точнее, больше — устойчивее к шуму.',
     2, 32, 6, True, False),
    ('link_distance_gate', 'Радиус связывания, px',
     'На сколько объект может сдвинуться между кадрами, чтобы трек продолжился. '
     'Под 20+ px ставьте 30–50.',
     1, 100, 30.0, False, False),
    ('min_track_length', 'Мин. длина трека',
     'Сколько кадров объект должен прожить, чтобы считаться настоящим. Короче — шум.',
     1, 30, 3, True, False),
    ('min_elongation', 'Мин. вытянутость',
     'Отношение длинной оси к короткой. ≥ этого — линейный филамент, меньше — точка.',
     1, 20, 2.0, False, False),
]

ADV_SLIDERS = [
    ('bg_percentile', 'Перцентиль фона',
     'Из всех кадров берётся этот перцентиль как фон. МЕДЛЕННО: пересчёт всего.',
     0, 50, 20.0, False, True),
    ('min_cells_per_cluster', 'Мин. клеток в кластере',
     'Сколько активных клеток рядом, чтобы считаться кластером.',
     1, 50, 1, True, False),
    ('max_missed_frames', 'Макс. пропусков кадров',
     'Сколько кадров объект может отсутствовать, прежде чем трек закроется.',
     0, 10, 2, True, False),
    ('brightness_slope_min', 'Z: рост яркости',
     'Для z-филаментов: насколько яркость должна расти от кадра к кадру.',
     0, 0.5, 0.01, False, False),
    ('slope_r2_min', 'Z: R² тренда',
     'Насколько ровно растёт яркость (0–1). Ближе к 1 — ровный рост.',
     0, 1, 0.5, False, False),
]


class ParamSlider:
    def __init__(self, parent, key, label, tip, vmin, vmax, default,
                 is_int, slow, on_change):
        self.key, self.is_int, self.slow = key, is_int, slow
        self.on_change = on_change
        self._scale = 1 if is_int else 1000
        self._prefix = label

        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.X, padx=6, pady=4)

        self.lbl = ttk.Label(self.frame, text=self._fmt(default),
                             font=("TkDefaultFont", 10, "bold"))
        self.lbl.pack(anchor=tk.W)

        self.scale = ttk.Scale(
            self.frame,
            from_=vmin * self._scale, to=vmax * self._scale,
            orient=tk.HORIZONTAL, command=self._on_scale,
        )
        self.scale.set(default * self._scale)
        self.scale.pack(fill=tk.X)

        ttk.Label(self.frame, text=tip, wraplength=300,
                  foreground="#555555", font=("TkDefaultFont", 8)).pack(anchor=tk.W)

    def _fmt(self, v):
        tag = "  ⏳" if self.slow else ""
        return f"{self._prefix}: {v:.4g}{tag}"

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
        self.frames = None
        self.engine = None
        self.result = None
        self.current_frame = 0
        self._recompute_job = None
        self._photo_orig = None
        self._photo_proc = None
        self._build_ui()

    def _build_ui(self):
        self.status = ttk.Label(self.root, text="Готово.", anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=2)

        fbar = ttk.Frame(self.root); fbar.pack(side=tk.BOTTOM, fill=tk.X, padx=4)
        ttk.Label(fbar, text="Кадр:").pack(side=tk.LEFT)
        self.frame_scale = ttk.Scale(fbar, from_=0, to=29, orient=tk.HORIZONTAL,
                                     command=self._on_frame_change)
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.frame_lbl = ttk.Label(fbar, text="0/0")
        self.frame_lbl.pack(side=tk.LEFT)

        ttk.Label(self.root,
                  text="L=linear, Z=z-точка, U=не подтверждено.  "
                       "Цвет — по треку (или по классу, см. панель).",
                  foreground="#333333").pack(side=tk.BOTTOM, anchor=tk.W, padx=6)

        # --- правая панель ---
        right = ttk.Frame(self.root, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        ttk.Button(right, text="Открыть TIFF…",
                   command=self._open_file).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Авто-порог",
                   command=self._auto_threshold).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Сохранить маски…",
                   command=self._save_masks).pack(fill=tk.X, pady=2)

        self.show_conf = tk.BooleanVar(value=True)
        self.show_unconf = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать подтверждённые",
                        variable=self.show_conf, command=self._render).pack(anchor=tk.W)
        ttk.Checkbutton(right, text="Показывать неподтверждённые",
                        variable=self.show_unconf, command=self._render).pack(anchor=tk.W)

        # --- раскраска и номера ---
        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        ttk.Label(right, text="Раскраска:",
                  font=("TkDefaultFont", 9, "bold")).pack(anchor=tk.W, padx=6)
        self.color_mode = tk.StringVar(value='track')
        ttk.Radiobutton(right, text="Уникальный цвет на трек",
                        variable=self.color_mode, value='track',
                        command=self._render).pack(anchor=tk.W, padx=6)
        ttk.Radiobutton(right, text="Цвет по классу (зел/красн/жёлт)",
                        variable=self.color_mode, value='class',
                        command=self._render).pack(anchor=tk.W, padx=6)

        self.show_numbers = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Показывать номера треков",
                        variable=self.show_numbers,
                        command=self._render).pack(anchor=tk.W, padx=6)

        self.save_labeled = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Сохранять размеченные маски (track ID)",
                        variable=self.save_labeled).pack(anchor=tk.W, padx=6)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        canvas = tk.Canvas(right, highlightthickness=0, width=340)
        scroll = ttk.Scrollbar(right, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor=tk.NW)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.params = Params()
        self.sliders = {}

        ttk.Label(inner, text="ОСНОВНЫЕ", font=("TkDefaultFont", 9, "bold"),
                  foreground="#0066aa").pack(anchor=tk.W, padx=6, pady=(6, 2))
        for spec in MAIN_SLIDERS:
            self.sliders[spec[0]] = ParamSlider(inner, *spec, self._on_param_change)

        ttk.Separator(inner, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        self.show_adv = tk.BooleanVar(value=False)
        ttk.Checkbutton(inner, text="▸ Показать расширенные",
                        variable=self.show_adv,
                        command=self._toggle_adv).pack(anchor=tk.W, padx=6)

        self.adv_frame = ttk.Frame(inner)
        for spec in ADV_SLIDERS:
            self.sliders[spec[0]] = ParamSlider(self.adv_frame, *spec, self._on_param_change)

        # --- две колонки изображений ---
        images = ttk.Frame(self.root)
        images.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        images.columnconfigure(0, weight=1, uniform="img")
        images.columnconfigure(1, weight=1, uniform="img")
        images.rowconfigure(0, weight=1)

        of = ttk.LabelFrame(images, text="Исходное изображение")
        of.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.orig_canvas = ttk.Label(of, text="Откройте TIFF-стек...", anchor=tk.CENTER)
        self.orig_canvas.pack(fill=tk.BOTH, expand=True)

        pf = ttk.LabelFrame(images, text="Результат (клеточная маска)")
        pf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.canvas = ttk.Label(pf, text="Откройте TIFF-стек...", anchor=tk.CENTER)
        self.canvas.pack(fill=tk.BOTH, expand=True)

    def _toggle_adv(self):
        if self.show_adv.get():
            self.adv_frame.pack(fill=tk.X, padx=0, pady=0)
        else:
            self.adv_frame.pack_forget()

    def _open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("TIFF", "*.tif *.tiff"), ("Все файлы", "*.*")])
        if not path:
            return
        try:
            arr = tifffile.imread(path)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось прочитать TIFF:\n{e}")
            return
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            messagebox.showerror("Ошибка", f"Ожидался стек T×H×W, получено {arr.shape}")
            return
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)

        self.frames = arr
        self.engine = Engine(self.frames)
        self.result = None
        self._photo_orig = None
        self._photo_proc = None
        self.current_frame = 0

        self.frame_scale.config(from_=0, to=self.frames.shape[0] - 1)
        self.frame_scale.set(0)
        self.frame_lbl.config(text=f"0/{self.frames.shape[0]-1}")
        self.status.config(text=f"Загружено: {path}  shape={arr.shape}")
        self._render_original()
        self._schedule_recompute(immediate=True)

    def _auto_threshold(self):
        if self.engine is None or self.engine.combined is None:
            messagebox.showinfo("Инфо", "Сначала загрузите файл и дождитесь первичного расчёта.")
            return
        t = float(np.percentile(self.engine.combined, 99))
        pct = min(100.0, max(1.0, t * 100.0))
        self.params.threshold_pct = pct
        self.sliders['threshold_pct'].set_value(pct)
        self._schedule_recompute()

    def _on_param_change(self, key, value):
        setattr(self.params, key, value)
        self._schedule_recompute()

    def _on_frame_change(self, val):
        if self.frames is None:
            return
        self.current_frame = int(float(val))
        self.frame_lbl.config(text=f"{self.current_frame}/{self.frames.shape[0]-1}")
        self._render_original()
        self._render()

    def _schedule_recompute(self, immediate=False):
        if self.frames is None:
            return
        if self._recompute_job is not None:
            try:
                self.root.after_cancel(self._recompute_job)
            except Exception:
                pass
            self._recompute_job = None
        self.status.config(text="Пересчёт…")
        self._recompute_job = self.root.after(50 if immediate else 350,
                                              self._do_recompute)

    def _do_recompute(self):
        self._recompute_job = None
        if self.engine is None:
            return
        try:
            self.root.update_idletasks()
            self.result = self.engine.run(self.params)
            n_lin = sum(1 for tr in self.result['tracks'] if tr['cls'] == 'linear')
            n_z   = sum(1 for tr in self.result['tracks'] if tr['cls'] == 'z')
            n_unc = sum(1 for tr in self.result['tracks'] if tr['cls'] == 'unconfirmed')

            uniq = np.unique(self.result['cells'])
            n_tracks_total = int(np.sum(uniq > 0))

            hint = ""
            if n_lin + n_z == 0 and n_unc == 0:
                hint = "  |  Ничего. Снизьте порог яркости."
            elif n_lin + n_z == 0 and n_unc > 0:
                hint = "  |  Только неподтверждённые — включите их показ или снизьте вытянутость."
            self.status.config(
                text=f"{self.result['elapsed']*1000:.0f} мс | "
                     f"кандидатов {self.result['cand_pct']:.1f}% | "
                     f"треков={n_tracks_total} (L={n_lin}, Z={n_z}, U={n_unc}) | "
                     f"клетка={self.result['cell_size_used']}px{hint}"
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            self.status.config(text=f"Ошибка: {e}")
            return
        self._render()

    def _frame_to_rgb(self, t):
        f = self.frames[t]
        f = f - f.min()
        if f.max() > 0:
            f = f / f.max()
        rgb = np.stack([f, f, f], axis=-1)
        return (rgb * 255).astype(np.uint8)

    @staticmethod
    def _scale_pil(rgb, max_dim=600):
        H, W = rgb.shape[:2]
        s = min(1.0, max_dim / max(H, W))
        img = Image.fromarray(rgb)
        if s < 1.0:
            img = img.resize((int(W * s), int(H * s)), Image.NEAREST)
        return img, s

    def _render_original(self):
        if self.frames is None:
            return
        t = min(self.current_frame, self.frames.shape[0] - 1)
        rgb = self._frame_to_rgb(t)
        img, _ = self._scale_pil(rgb)
        self._photo_orig = ImageTk.PhotoImage(img)
        self.orig_canvas.config(image=self._photo_orig, text="")
        self.orig_canvas.image = self._photo_orig

    def _render(self):
        if self.frames is None or self.result is None:
            return
        t = min(self.current_frame, self.frames.shape[0] - 1)
        rgb = self._frame_to_rgb(t)
        H_img, W_img = rgb.shape[:2]

        cells = self.result['cells'][t]            # int32: 0=фон, >0 = track_id+1
        cs = self.result['cell_size_used']
        up = np.repeat(np.repeat(cells, cs, axis=0), cs, axis=1)
        Hu, Wu = up.shape[:2]
        if Hu != H_img or Wu != W_img:
            nu = np.zeros((H_img, W_img), dtype=up.dtype)
            h = min(H_img, Hu); w = min(W_img, Wu)
            nu[:h, :w] = up[:h, :w]
            up = nu

        # id -> класс
        track_class = {tr['id'] + 1: tr['cls_id'] for tr in self.result['tracks']}

        allow_classes = set()
        if self.show_conf.get():
            allow_classes.update([1, 2])
        if self.show_unconf.get():
            allow_classes.add(3)

        palette = {1: (0, 220, 0), 2: (255, 60, 60), 3: (255, 220, 0)}
        mode = self.color_mode.get()
        alpha = 0.65

        # --- раскраска клеток ---
        for tid_raw in np.unique(up):
            if tid_raw == 0:
                continue
            tid = int(tid_raw)
            cls_id = track_class.get(tid, 0)
            if cls_id not in allow_classes:
                continue
            m = up == tid_raw
            if mode == 'track':
                col = _track_color(tid)
            else:
                col = palette.get(cls_id, (200, 200, 200))
            col_arr = np.array(col, dtype=np.uint8)
            rgb[m] = (rgb[m] * (1 - alpha) + col_arr * alpha).astype(np.uint8)

        # --- масштабирование ---
        img = Image.fromarray(rgb)
        if max(H_img, W_img) > 600:
            scale_factor = 600.0 / max(H_img, W_img)
            img = img.resize((int(W_img * scale_factor), int(H_img * scale_factor)),
                             Image.NEAREST)
        else:
            scale_factor = 1.0

        # --- номера треков поверх ---
        if self.show_numbers.get():
            draw = ImageDraw.Draw(img)
            font = _get_font()
            cls_prefix = {1: 'L', 2: 'Z', 3: 'U'}
            for tid_raw in np.unique(cells):
                if tid_raw == 0:
                    continue
                tid = int(tid_raw)
                cls_id = track_class.get(tid, 0)
                if cls_id not in allow_classes:
                    continue
                ys, xs = np.where(cells == tid_raw)
                if len(ys) == 0:
                    continue
                # центроид клеток -> пиксельные координаты -> координаты дисплея
                cy_px = (float(ys.mean()) * cs + cs / 2.0) * scale_factor
                cx_px = (float(xs.mean()) * cs + cs / 2.0) * scale_factor
                py = int(cy_px)
                px = int(cx_px)
                text = f"{cls_prefix.get(cls_id, '?')}{tid}"

                try:
                    bbox = draw.textbbox((0, 0), text, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                except AttributeError:
                    tw, th = draw.textsize(text, font=font)

                # тёмная подложка + белый текст
                draw.rectangle([px - tw / 2 - 3, py - th / 2 - 2,
                                px + tw / 2 + 3, py + th / 2 + 2],
                               fill=(0, 0, 0))
                draw.text((px - tw / 2, py - th / 2), text,
                          fill=(255, 255, 255), font=font)

        self._photo_proc = ImageTk.PhotoImage(img)
        self.canvas.config(image=self._photo_proc, text="")
        self.canvas.image = self._photo_proc

    def _save_masks(self):
        if self.result is None:
            messagebox.showinfo("Инфо", "Нечего сохранять.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".tif", filetypes=[("TIFF", "*.tif")])
        if not path:
            return

        cells = self.result['cells']

        if self.save_labeled.get():
            max_id = int(cells.max()) if cells.size else 0
            if max_id <= 65535:
                out = cells.astype(np.uint16)
            else:
                out = cells.astype(np.int32)
            msg = (f"Записано (размеченные маски): {path}\n"
                   f"Размер: {out.shape}, dtype={out.dtype}\n"
                   f"Уникальных треков: {max_id}")
        else:
            out = (cells > 0).astype(np.uint8)
            msg = f"Записано (бинарные маски): {path}\nРазмер: {out.shape}, dtype={out.dtype}"

        tifffile.imwrite(path, out)
        messagebox.showinfo("Сохранено", msg)


def main():
    root = tk.Tk()
    root.geometry("1700x920")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()