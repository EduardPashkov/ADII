"""Движок: порог → объединение → фильтр по размеру → голова/хвост."""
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

            # Скелет строим по расширенной маске — она связна по определению
            # кластера, поэтому граф не развалится.
            m_dilated = full_labels == old_id
            head, tail = self._find_skeleton_endpoints(m_dilated)
            # Притягиваем концы к ближайшим ярким пикселям (скелет расширенной
            # маски чуть выходит за пределы настоящего филамента).
            if head is not None:
                head = self._snap(head, ys, xs)
            if tail is not None:
                tail = self._snap(tail, ys, xs)

            clusters.append({
                'id': i,
                'cy': float(ys.mean()),
                'cx': float(xs.mean()),
                'size': int(len(ys)),
                'head': head,   # (y, x) или None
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
        """Скелетируем маску, строим граф (8-связность) и ищем диаметр
        двойным BFS.

        BFS-путь всегда простой (не повторяет вершины) — это удовлетворяет
        требованию «в соседях нет уже пройденных точек, кроме предыдущей».
        Для скелета без самокасаний (типичный филамент) двойной BFS даёт
        точный диаметр.

        Возвращает ((y_head, x_head), (y_tail, x_tail)) или (None, None).
        """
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

        # Индекс пикселей скелета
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

        # Листья скелета (степень ≤ 1) — кандидаты в концы.
        leaves = [i for i in range(n) if len(adj[i]) <= 1]

        if leaves:
            # Проверяем до 16 листьев (для производительности) — между ними
            # ищем максимальное расстояние BFS.
            best_len = -1
            best_pair = (leaves[0], leaves[0])
            for leaf in leaves[:16]:
                far, dist = bfs(leaf)
                if dist[far] > best_len:
                    best_len = dist[far]
                    best_pair = (leaf, far)
            a, b = best_pair
        else:
            # Чистая петля (нет листьев) — берём диаметр через двойной BFS
            # от произвольной точки. Это половина длины петли.
            a, _ = bfs(0)
            b, _ = bfs(a)

        return (int(ys[a]), int(xs[a])), (int(ys[b]), int(xs[b]))

    @staticmethod
    def _snap(pt, ys, xs):
        """Притянуть точку к ближайшему яркому пикселю кластера."""
        if len(ys) == 0:
            return pt
        y, x = pt
        d2 = (ys - y) ** 2 + (xs - x) ** 2
        i = int(np.argmin(d2))
        return (int(ys[i]), int(xs[i]))