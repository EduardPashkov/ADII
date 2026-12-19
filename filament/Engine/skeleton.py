"""Скелетизация + поиск концов через двойной BFS."""
import numpy as np
from skimage.morphology import skeletonize


def find_endpoints(mask):
    """Возвращает ((y_head, x_head), (y_tail, x_tail)) или (None, None)."""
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
        head_idx = 0
        far = start
        while head_idx < len(q):
            u = q[head_idx]; head_idx += 1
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


def snap_point(pt, ys, xs):
    """Притянуть точку к ближайшему пикселю из (ys, xs)."""
    if len(ys) == 0:
        return pt
    y, x = pt
    d2 = (ys - y) ** 2 + (xs - x) ** 2
    i = int(np.argmin(d2))
    return (int(ys[i]), int(xs[i]))