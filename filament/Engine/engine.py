"""Engine — оркестратор: два кэша (preprocess и cluster)."""
import time
import numpy as np
from .preprocess import preprocess_frame
from .cluster import cluster_frame
from .tracking import match_clusters


class Engine:
    def __init__(self, stack):
        stack = stack.astype(np.float32, copy=False)
        if stack.ndim == 2:
            stack = stack[None, ...]
        if stack.ndim != 3:
            raise ValueError(f"Ожидался стек T×H×W, получено {stack.shape}")

        self.stack = stack
        self.T, self.H, self.W = stack.shape

        self.norm = np.empty_like(stack)
        for t in range(self.T):
            f = stack[t]
            vmin, vmax = float(f.min()), float(f.max())
            if vmax > vmin:
                self.norm[t] = (f - vmin) / (vmax - vmin)
            else:
                self.norm[t] = 0.0

        # Кэш предобработки: ключ = (frame_idx, preprocess_params)
        self._prep_cache = {}
        # Кэш кластеризации: ключ = frame_idx, сбрасывается при смене cluster_params
        self._frame_cache = {}
        self._frame_cache_key = None

    # ---------- ключи кэшей ----------

    @staticmethod
    def _preprocess_key(params):
        return (
            params.use_rolling_ball,
            params.rolling_radius,
            params.use_frangi,
            params.frangi_max_sigma,
        )

    @staticmethod
    def _cluster_key(params):
        return (
            params.brightness_pct,
            params.cluster_radius,
            params.min_cluster_pixels,
            # предобработка влияет на кластеризацию — включена в ключ
            params.use_rolling_ball,
            params.rolling_radius,
            params.use_frangi,
            params.frangi_max_sigma,
        )

    # ---------- предобработка ----------

    def get_preprocessed(self, params, frame_idx):
        """Обработанный кадр (для отображения и кластеризации)."""
        frame_idx = max(0, min(self.T - 1, int(frame_idx)))
        key = (frame_idx, self._preprocess_key(params))
        if key not in self._prep_cache:
            self._prep_cache[key] = preprocess_frame(
                self.norm[frame_idx], params
            )
        return self._prep_cache[key]

    # ---------- кластеризация ----------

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
        processed = self.get_preprocessed(params, frame_idx)
        result = cluster_frame(processed, params)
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
                    c['_stationary'] = False
                    c['_matched_by'] = None
                    next_track_id += 1
            else:
                assignments, matched_by_map = match_clusters(
                    prev_clusters, prev_labels,
                    clusters, labels, params,
                )
                for i, c in enumerate(clusters):
                    if i in assignments:
                        c['track_id'] = prev_clusters[assignments[i]]['track_id']
                        mb = matched_by_map.get(i)
                        c['_matched_by'] = mb
                        c['_stationary'] = (mb == 'overlap')
                    else:
                        c['track_id'] = next_track_id
                        c['_matched_by'] = 'new'
                        c['_stationary'] = False
                        next_track_id += 1

            results.append(result)
            prev_clusters = clusters
            prev_labels = labels

        return results