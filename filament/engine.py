"""Движок: порог → объединение → фильтр → голова/хвост → трекинг."""
import math
import time
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


class Engine:
    def __init__(self, stack: np.ndarray):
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

        self._frame_cache = {}
        self._frame_cache_key = None

    # ---------- кэш ----------

    @staticmethod
    def _cluster_cache_key(params):
        return (params.brightness_pct, params.cluster_radius,
                params.min_cluster_pixels)

    def _get_frame(self, params, frame_idx):
        key = self._cluster_cache_key(params)
        if self._frame_cache_key != key:
            self._frame_cache = {}
            self._frame_cache_key = key
        if frame_idx not in self._frame_cache:
            self._frame_cache[frame_idx] = self.run(params, frame_idx)
        return self._frame_cache[frame_idx]

    # ---------- один кадр ----------

    def run(self, params, frame_idx: int):
        t0 = time.time()
        frame_idx = max(0, min(self.T - 1, int(frame_idx)))
        norm = self.norm[frame_idx]

        th = params.brightness_pct / 100.0
        mask = norm > th
        filament_pct = float(mask.mean() * 100.0)

        empty = {
            'labels': np.zeros((self.H, self.W), dtype=np.int32),
            'n_clusters': 0,
            'clusters': [],
            'filament_pct': filament_pct,
            'elapsed': time.time() - t0,
        }
        if not mask.any():
            return empty

        r = max(0, int(params.cluster_radius))
        if r > 0:
            struct = ndi.generate_binary_structure(2, 2)
            dilated = ndi.binary_dilation(mask, structure=struct, iterations=r)
        else:
            dilated = mask

        full_labels, _ = ndi.label(dilated, structure=np.ones((3, 3), dtype=np.int32))
        labels = np.where(mask, full_labels, 0).astype(np.int32)

        unique = np.unique(labels)
        unique = unique[unique > 0]
        if len(unique) == 0:
            return empty

        min_px = max(1, int(params.min_cluster_pixels))
        counts = np.bincount(labels.ravel())
        kept = [int(u) for u in unique if counts[u] >= min_px]
        if not kept:
            return empty

        remapped = np.zeros_like(labels)
        clusters = []
        for i, old_id in enumerate(kept, start=1):
            m = labels == old_id
            remapped[m] = i
            ys, xs = np.where(m)

            m_dilated = full_labels == old_id
            head, tail = self._find_skeleton_endpoints(m_dilated)
            if head is not None:
                head = self._snap(head, ys, xs)
            if tail is not None:
                tail = self._snap(tail, ys, xs)

            clusters.append({
                'id': i,
                'cy': float(ys.mean()),
                'cx': float(xs.mean()),
                'size': int(len(ys)),
                'head': head,
                'tail': tail,
            })

        return {
            'labels': remapped,
            'n_clusters': len(kept),
            'clusters': clusters,
            'filament_pct': filament_pct,
            'elapsed': time.time() - t0,
        }

    # ---------- голова/хвост ----------

    @staticmethod
    def _find_skeleton_endpoints(mask):
        if not mask.any():
            return None, None
        try:
            skel = skeletonize(mask)
        except Exception:
            return None, None

        ys, xs = np.where(skel)
        n = len(ys)
        if n < 2:
            return None, None

        idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
        adj = [[] for _ in range(n)]
        for i, (y, x) in enumerate(zip(ys, xs)):
            y, x = int(y), int(x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    j = idx.get((y + dy, x + dx))
                    if j is not None:
                        adj[i].append(j)

        def bfs(start):
            dist = [-1] * n
            dist[start] = 0
            q = [start]
            head = 0
            far = start
            while head < len(q):
                u = q[head]; head += 1
                for v in adj[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        q.append(v)
                        if dist[v] > dist[far]:
                            far = v
            return far, dist

        leaves = [i for i in range(n) if len(adj[i]) <= 1]
        if leaves:
            best_len = -1
            best_pair = (leaves[0], leaves[0])
            for leaf in leaves[:16]:
                far, dist = bfs(leaf)
                if dist[far] > best_len:
                    best_len = dist[far]
                    best_pair = (leaf, far)
            a, b = best_pair
        else:
            a, _ = bfs(0)
            b, _ = bfs(a)

        return (int(ys[a]), int(xs[a])), (int(ys[b]), int(xs[b]))

    @staticmethod
    def _snap(pt, ys, xs):
        if len(ys) == 0:
            return pt
        y, x = pt
        d2 = (ys - y) ** 2 + (xs - x) ** 2
        i = int(np.argmin(d2))
        return (int(ys[i]), int(xs[i]))

    # ---------- полуовалы ----------

    @staticmethod
    def _oval_params(cluster, params):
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
        L = float(params.movement_radius)
        W = L * 0.6

        return [
            {'center': (ty, tx), 'dir': (dir_y, dir_x), 'L': L, 'W': W},
            {'center': (hy, hx), 'dir': (-dir_y, -dir_x), 'L': L, 'W': W},
        ]

    @staticmethod
    def _in_oval(py, px, oval):
        cy, cx = oval['center']
        dy, dx = oval['dir']
        perp_y, perp_x = -dx, dy
        L, W = oval['L'], oval['W']

        rel_y = py - cy
        rel_x = px - cx
        proj = rel_y * dy + rel_x * dx
        perp = rel_y * perp_y + rel_x * perp_x

        if proj < 0 or proj > L:
            return False
        return (proj / L) ** 2 + (perp / W) ** 2 <= 1.0

    # ---------- трекинг всех кадров ----------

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
                assignments, matched_by_map = self._match_clusters(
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

    def _match_clusters(self, prev_clusters, prev_labels,
                        cur_clusters, cur_labels, params):
        """Матчинг prev → cur. Возвращает (assignments, matched_by).

        Если prev-кластер был _stationary (совпал по позиции в прошлом
        переходе), то его полуовал НЕ используется для матчинга.
        """
        if not prev_clusters or not cur_clusters:
            return {}, {}

        max_cur = int(cur_labels.max()) if cur_labels.size else 0
        max_prev = int(prev_labels.max()) if prev_labels.size else 0
        if max_cur == 0 or max_prev == 0:
            return {}, {}

        combined = (prev_labels.astype(np.int64) * (max_cur + 1)
                    + cur_labels.astype(np.int64)).ravel()
        counts = np.bincount(combined,
                             minlength=(max_prev + 1) * (max_cur + 1))
        overlap_matrix = counts.reshape(max_prev + 1, max_cur + 1)

        prev_ovals = [self._oval_params(c, params) for c in prev_clusters]

        candidates = []
        for i, c_cur in enumerate(cur_clusters):
            cy, cx = c_cur['cy'], c_cur['cx']
            cur_id = c_cur['id']
            for j, c_prev in enumerate(prev_clusters):
                prev_id = c_prev['id']
                score = 0.0
                matched_by = None

                ov = int(overlap_matrix[prev_id, cur_id])
                if ov > 0:
                    score += 100.0 + ov
                    matched_by = 'overlap'

                # Овал — только если prev НЕ стоял на месте
                if not c_prev.get('_stationary', False):
                    for oval in prev_ovals[j]:
                        if self._in_oval(cy, cx, oval):
                            score += 10.0
                            if matched_by is None:
                                matched_by = 'oval'
                            break

                if score > 0:
                    candidates.append((score, i, j, matched_by))

        candidates.sort(reverse=True, key=lambda x: x[0])
        assignments = {}
        matched_by_map = {}
        used_prev = set()
        for score, i, j, mb in candidates:
            if i in assignments or j in used_prev:
                continue
            assignments[i] = j
            matched_by_map[i] = mb
            used_prev.add(j)
        return assignments, matched_by_map
