"""Кластеризация одного кадра (по УЖЕ обработанному изображению)."""
import numpy as np
from scipy import ndimage as ndi
from .skeleton import find_endpoints, snap_point


def cluster_frame(processed_frame, params):
    """Возвращает dict: labels, n_clusters, clusters, filament_pct."""
    H, W = processed_frame.shape
    th = params.brightness_pct / 100.0
    mask = processed_frame > th
    filament_pct = float(mask.mean() * 100.0)

    empty = {
        'labels': np.zeros((H, W), dtype=np.int32),
        'n_clusters': 0,
        'clusters': [],
        'filament_pct': filament_pct,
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

        head, tail = find_endpoints(full_labels == old_id)
        if head is not None:
            head = snap_point(head, ys, xs)
        if tail is not None:
            tail = snap_point(tail, ys, xs)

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
    }