"""Извлечение упорядоченной полилинии из маски + ключевые точки."""
import numpy as np
from collections import deque
from skimage.morphology import skeletonize


def extract_polyline(mask, head=None, tail=None):
    """Упорядоченная полилиния вдоль скелета от head к tail.

    Parameters
    ----------
    mask : np.ndarray (bool)
    head, tail : (y, x) or None
        Ориентиры начала и конца. Если None — берутся крайние узлы скелета.

    Returns
    -------
    list of (y, x) floats — точки в порядке от head к tail.
    """
    if not mask.any():
        return []
    try:
        skel = skeletonize(mask)
    except Exception:
        return []
    ys, xs = np.where(skel)
    n = len(ys)
    if n < 2:
        return []

    # Граф 8-связности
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

    leaves = [i for i in range(n) if len(adj[i]) <= 1]

    # Стартовый узел: ближайший к head, иначе первый leaf, иначе 0
    if head is not None:
        start = min(range(n),
                    key=lambda i: (ys[i] - head[0]) ** 2 + (xs[i] - head[1]) ** 2)
    elif leaves:
        start = leaves[0]
    else:
        start = 0

    # BFS — заодно запоминаем родителей
    dist = [-1] * n
    parent = [-1] * n
    dist[start] = 0
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)

    if tail is not None:
        end = min(range(n),
                  key=lambda i: (ys[i] - tail[0]) ** 2 + (xs[i] - tail[1]) ** 2)
    else:
        end = int(np.argmax(dist))
        if dist[end] < 0:
            return []

    # Восстановление пути
    path = []
    cur = end
    while cur != -1:
        path.append(cur)
        if cur == start:
            break
        cur = parent[cur]
    if not path or path[-1] != start:
        return []
    path.reverse()

    return [(float(ys[i]), float(xs[i])) for i in path]


def compute_keypoints(polyline):
    """(end1_y, end1_x, mid_y, mid_x, end2_y, end2_x) или None.

    `mid` — точка на середине длины дуги (по кумулятивной длине сегментов,
    с линейной интерполяцией внутри сегмента).
    """
    if not polyline:
        return None
    if len(polyline) == 1:
        y, x = polyline[0]
        return (y, x, y, x, y, x)

    pts = np.array(polyline, dtype=float)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    total = float(seg_lens.sum())
    if total < 1e-6:
        y, x = polyline[0]
        return (y, x, y, x, y, x)

    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    half = total / 2.0
    i = int(np.searchsorted(cum, half)) - 1
    i = max(0, min(i, len(seg_lens) - 1))
    if i >= len(seg_lens):
        mid = pts[-1]
    else:
        t = (half - cum[i]) / max(seg_lens[i], 1e-9)
        mid = pts[i] + t * (pts[i + 1] - pts[i])

    e1 = pts[0]
    e2 = pts[-1]
    return (float(e1[0]), float(e1[1]),
            float(mid[0]), float(mid[1]),
            float(e2[0]), float(e2[1]))


def polyline_to_rows(polyline, track_id, frame, width=3.0):
    """Строки для tracks.csv."""
    rows = []
    for i, (y, x) in enumerate(polyline):
        rows.append({
            'track_id': int(track_id),
            'frame': int(frame),
            'point_index': int(i),
            'y': float(y),
            'x': float(x),
            'width': float(width),
        })
    return rows


def keypoints_to_row(polyline, track_id, frame):
    """Одна строка для keypoints.csv."""
    kp = compute_keypoints(polyline)
    if kp is None:
        return None
    e1y, e1x, my, mx, e2y, e2x = kp
    return {
        'track_id': int(track_id),
        'frame': int(frame),
        'end1_y': e1y, 'end1_x': e1x,
        'mid_y': my, 'mid_x': mx,
        'end2_y': e2y, 'end2_x': e2x,
    }