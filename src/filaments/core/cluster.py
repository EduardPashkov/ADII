"""Кластеризация одного кадра (по бинарной маске)."""
import numpy as np
from scipy import ndimage as ndi
from .skeleton import find_endpoints, snap_point
from .untangle import untangle_mask


def cluster_frame(mask, params):
    H, W = mask.shape
    mask = mask.astype(bool)

    empty = {
        'labels': np.zeros((H, W), dtype=np.int32),
        'n_clusters': 0,
        'clusters': [],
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
    next_id = 1

    for old_id in kept:
        m = labels == old_id
        if params.use_untangle:
            sub_masks = untangle_mask(
                m,
                dilation_radius=params.untangle_dilation,
                tangent_depth=params.untangle_tangent_depth,
            )
        else:
            sub_masks = [m]

        for sm in sub_masks:
            if sm.sum() < min_px:
                continue
            ys, xs = np.where(sm)
            if len(ys) == 0:
                continue
            remapped[sm] = next_id
            head, tail = find_endpoints(sm)
            if head is not None:
                head = snap_point(head, ys, xs)
            if tail is not None:
                tail = snap_point(tail, ys, xs)
            clusters.append({
                'id': next_id,
                'cy': float(ys.mean()),
                'cx': float(xs.mean()),
                'size': int(len(ys)),
                'head': head,
                'tail': tail,
            })
            next_id += 1

    if not clusters:
        return empty

    return {
        'labels': remapped,
        'n_clusters': len(clusters),
        'clusters': clusters,
    }