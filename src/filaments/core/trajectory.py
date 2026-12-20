"""Траектории треков и сводная информация по филаменту."""
import numpy as np


def build_trajectories(track_results):
    """dict: track_id -> [(frame, cy, cx), ...] (отсортировано по frame)."""
    traj = {}
    for t, result in enumerate(track_results):
        for c in result.get('clusters', []):
            tid = c.get('track_id')
            if tid is None:
                continue
            cy = c.get('cy')
            cx = c.get('cx')
            if cy is None or cx is None:
                continue
            traj.setdefault(tid, []).append((t, float(cy), float(cx)))
    for tid in traj:
        traj[tid].sort(key=lambda x: x[0])
    return traj


def track_summary(track_results, track_id):
    """Сводка по одному треку. Возвращает dict или None."""
    frames = []
    sizes = []
    lengths = []
    widths = []
    reconstructed = []
    total_path_length = 0.0
    prev = None

    for t, result in enumerate(track_results):
        for c in result.get('clusters', []):
            if c.get('track_id') != track_id:
                continue
            frames.append(t)
            sizes.append(int(c.get('size', 0)))
            if c.get('_reconstructed'):
                reconstructed.append(t)

            cy = c.get('cy')
            cx = c.get('cx')
            if prev is not None and cy is not None and cx is not None:
                _, py, px = prev
                total_path_length += float(np.hypot(cy - py, cx - px))
            if cy is not None and cx is not None:
                prev = (t, cy, cx)

            poly = c.get('_reconstructed_polyline')
            if poly and len(poly) >= 2:
                pts = np.array(poly, dtype=float)
                diff = np.diff(pts, axis=0)
                L = float(np.sqrt((diff ** 2).sum(axis=1)).sum())
                lengths.append(L)
                if L > 0:
                    widths.append(sizes[-1] / L)
            else:
                head = c.get('head')
                tail = c.get('tail')
                if head and tail:
                    L = float(np.hypot(head[0] - tail[0],
                                       head[1] - tail[1]))
                    lengths.append(L)
                    if L > 0:
                        widths.append(sizes[-1] / L)

    if not frames:
        return None

    return {
        'track_id': int(track_id),
        'first_frame': int(frames[0]),
        'last_frame': int(frames[-1]),
        'n_frames': len(frames),
        'frames': frames,
        'avg_size': float(np.mean(sizes)) if sizes else 0.0,
        'avg_length': float(np.mean(lengths)) if lengths else 0.0,
        'avg_width': float(np.mean(widths)) if widths else 0.0,
        'total_path_length': float(total_path_length),
        'reconstructed_frames': reconstructed,
        'n_reconstructed': len(reconstructed),
    }