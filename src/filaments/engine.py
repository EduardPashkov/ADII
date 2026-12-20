"""Engine — U-Net + кластеризация + трекинг. Автозагрузка весов."""
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import UNet, probabilities
from data import normalize
from .core import TrackParams, cluster_frame, match_clusters


# ---------------------------------------------------------------------------
# Поиск весов
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Поиск весов
# ---------------------------------------------------------------------------

def find_default_weights():
    """Ищет *.pt в стандартных местах. Возвращает Path или None.

    Порядок:
      1. FILAMENT_WEIGHTS (переменная окружения)
      2. ./model.pt, ./best.pt, ./unet.pt в корне и в src/
      3. Рекурсивно в output/, outputs/, weights/, models/, checkpoints/
         (приоритет best.pt, потом самый свежий по mtime)
      4. Ограниченный rglob по всему проекту (глубина ≤ 5, пропускает
         .git, .venv, venv, node_modules, __pycache__)
    """
    import os
    from pathlib import Path

    env = os.environ.get('FILAMENT_WEIGHTS')
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p.resolve()

    # Корни: cwd + папка проекта рядом с src/ + сама src/
    here = Path(__file__).resolve()
    roots = []
    for r in (Path.cwd(), here.parent.parent.parent, here.parent.parent):
        try:
            r = r.resolve()
        except Exception:
            continue
        if r.is_dir() and r not in roots:
            roots.append(r)

    # 1. Прямые имена в корнях
    for root in roots:
        for name in ('model.pt', 'best.pt', 'unet.pt'):
            p = root / name
            if p.is_file():
                return p.resolve()

    # 2. Известные папки (с рекурсией)
    known_dirs = ('output', 'outputs', 'weights', 'models', 'checkpoints')
    candidates = []
    for root in roots:
        for dirname in known_dirs:
            d = root / dirname
            if not d.is_dir():
                continue
            candidates.extend(d.rglob('best.pt'))
            candidates.extend(d.rglob('*.pt'))

    if candidates:
        unique = _dedup_resolve(candidates)
        unique.sort(key=_pt_sort_key)
        return unique[0]

    # 3. Ограниченный rglob по проекту
    skip_dirs = {
        '.git', '.venv', 'venv', 'env', 'node_modules',
        '__pycache__', '.idea', '.vscode', 'site-packages',
        '.pytest_cache', 'dist', 'build', '.mypy_cache',
    }
    for root in roots:
        found = _rglob_pt(root, skip_dirs, max_depth=5)
        if found:
            found = _dedup_resolve(found)
            found.sort(key=_pt_sort_key)
            return found[0]

    return None


def _pt_sort_key(p):
    """best.pt раньше остальных; среди равных — самый свежий."""
    try:
        mtime = p.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (0 if p.name == 'best.pt' else 1, -mtime)


def _dedup_resolve(paths):
    seen = set()
    out = []
    for p in paths:
        try:
            r = p.resolve()
        except Exception:
            continue
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _rglob_pt(root, skip_dirs, max_depth=5):
    """Ограниченный поиск *.pt: не заходит в skip_dirs, не глубже max_depth."""
    found = []
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            entries = list(d.iterdir())
        except (OSError, PermissionError):
            continue
        for e in entries:
            try:
                if e.name in skip_dirs:
                    continue
                if e.is_symlink():
                    continue
                if e.is_file() and e.suffix == '.pt':
                    found.append(e)
                elif e.is_dir():
                    stack.append((e, depth + 1))
            except OSError:
                continue
    return found


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, stack, weights_path=None, device='auto',
                 auto_load=True):
        stack = stack.astype(np.float32, copy=False)
        if stack.ndim == 2:
            stack = stack[None, ...]
        if stack.ndim != 3:
            raise ValueError(f"Ожидался стек T×H×W, получено {stack.shape}")

        self.stack = stack
        self.T, self.H, self.W = stack.shape

        self.norm, self.norm_info = normalize(stack)

        self.device = self._resolve_device(device)
        self.model = None
        self.weights_path = None
        self.weights_threshold = 0.5
        self.weights_auto_found = False
        self.last_temporal_report = None
        self.last_reconnect_report = None
        self.last_split_report = None
        self.last_backward_split_report = None

        self._prob_cache = {}
        self._frame_cache = {}
        self._frame_cache_key = None
        self.last_temporal_report = None

        if weights_path:
            self.load_weights(weights_path)
        elif auto_load:
            found = find_default_weights()
            if found is not None:
                try:
                    self.load_weights(found)
                    self.weights_auto_found = True
                except Exception:
                    # Не грузим — пусть пользователь нажмёт кнопку.
                    self.model = None
                    self.weights_path = None

    @staticmethod
    def _resolve_device(device):
        if device in (None, 'auto'):
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    # ---------- веса ----------

    def load_weights(self, weights_path):
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Веса не найдены: {weights_path}")

        torch.set_num_threads(2)
        ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
        width = int(ckpt.get('width', 16))
        model = UNet(width).to(self.device)
        model.load_state_dict(ckpt['state_dict'])
        model.eval()

        self.model = model
        self.weights_path = str(weights_path)
        self.weights_threshold = float(ckpt.get('threshold', 0.5))
        self._prob_cache = {}
        self._frame_cache = {}
        self._frame_cache_key = None

    # ---------- вероятности ----------

    def get_probabilities(self, frame_idx):
        if self.model is None:
            raise RuntimeError("Веса модели не загружены")
        frame_idx = max(0, min(self.T - 1, int(frame_idx)))
        if frame_idx not in self._prob_cache:
            prob = probabilities(self.model, self.norm[frame_idx], self.device)
            self._prob_cache[frame_idx] = prob.astype(np.float32)
        return self._prob_cache[frame_idx]

    def get_preprocessed(self, params, frame_idx):
        return self.get_probabilities(frame_idx)

    # ---------- кластеризация ----------

    def _cluster_key(self, params):
        return (
            float(params.threshold),
            int(params.cluster_radius),
            int(params.min_cluster_pixels),
            bool(params.use_untangle),
            int(params.untangle_dilation),
            int(params.untangle_tangent_depth),
            getattr(params, 'use_temporal_reconstruction', False),
            getattr(params, 'temporal_max_gap', 10),
            getattr(params, 'temporal_min_observations', 2),
            getattr(params, 'use_temporal_reconnect', True),
            getattr(params, 'reconnect_max_angle_deg', 45.0),
            getattr(params, 'use_voronoi_split', True),
            getattr(params, 'backward_split_max_gap', 5),
        )

    def _get_frame(self, params, frame_idx):
        key = self._cluster_key(params)
        if self._frame_cache_key != key:
            self._frame_cache = {}
            self._frame_cache_key = key
        if frame_idx not in self._frame_cache:
            self._frame_cache[frame_idx] = self.run(params, frame_idx)
        return self._frame_cache[frame_idx]

    def run(self, params, frame_idx):
        t0 = time.time()
        prob = self.get_probabilities(frame_idx)
        mask = prob >= float(params.threshold)
        result = cluster_frame(mask, params)
        result['elapsed'] = time.time() - t0
        return result

    # ---------- трекинг ----------

    def track_all(self, params, progress_cb=None):
        results = []
        prev_clusters = None
        prev_labels = None
        next_track_id = 0

        for t in range(self.T):
            if progress_cb:
                progress_cb(t, self.T)
            result = self._get_frame(params, t)
            clusters = result['clusters']
            labels = result['labels']

            if prev_clusters is None:
                for c in clusters:
                    c['track_id'] = next_track_id
                    c['matched_by'] = None
                    next_track_id += 1
            else:
                assignments, matched_by_map = match_clusters(
                    prev_clusters, prev_labels, clusters, labels, params)
                for i, c in enumerate(clusters):
                    if i in assignments:
                        c['track_id'] = prev_clusters[assignments[i]]['track_id']
                        c['matched_by'] = matched_by_map.get(i)
                    else:
                        c['track_id'] = next_track_id
                        c['matched_by'] = 'new'
                        next_track_id += 1

            results.append(result)
            prev_clusters = clusters
            prev_labels = labels

        # --- Временная реконструкция перекрытий ---
        if getattr(params, 'use_temporal_reconstruction', False):
            from .core.temporal import (
                reconnect_tracks, reconstruct_occlusions,
                split_collinear_merges, backward_split_merges,
            )

            # Шаг 0 (новый): backward split для слипшихся стартовых кадров
            results, bwd_report = backward_split_merges(results, params)
            self.last_backward_split_report = bwd_report

            # Шаг 1: reconnect
            if getattr(params, 'use_temporal_reconnect', True):
                results, reconn_report = reconnect_tracks(results, params)
                self.last_reconnect_report = reconn_report
            else:
                self.last_reconnect_report = None

            # Шаг 2: интерполяция
            results, report = reconstruct_occlusions(
                results, params,
                progress_cb=(lambda i, n: progress_cb(i, n)
                if progress_cb else None),
            )
            self.last_temporal_report = report

            # Шаг 3: Voronoi split коллинеарных
            if getattr(params, 'use_voronoi_split', True):
                results, split_report = split_collinear_merges(results, params)
                self.last_split_report = split_report
            else:
                self.last_split_report = None
        else:
            self.last_temporal_report = None
            self.last_reconnect_report = None
            self.last_split_report = None
            self.last_backward_split_report = None

        return results