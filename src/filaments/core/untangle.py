"""Распутывание пересечений по скелету.

Возвращает список масок отдельных филаментов для входной маски кластера.
При >max_branches ветвей или >max_ends_per_zone концов в узле — откат
на исходную маску (шумная зона, untangle ненадёжен).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def untangle_mask(mask, dilation_radius=2, tangent_depth=7,
                  max_branches=200, max_ends_per_zone=30):
    if not mask.any():
        return []

    try:
        skel = skeletonize(mask)
    except Exception:
        return [mask]
    if not skel.any():
        return [mask]

    skel_bool = skel.astype(bool)

    kernel = np.ones((3, 3), dtype=np.int32)
    kernel[1, 1] = 0
    nb_count = ndi.convolve(skel_bool.astype(np.int32), kernel, mode='constant')
    nb_count *= skel_bool.astype(np.int32)

    junction_mask = skel_bool & (nb_count >= 3)
    junction_zones = _find_junction_zones(junction_mask)
    if not junction_zones:
        return _no_junctions_fallback(skel_bool, mask)

    dilated_zones = []
    struct = np.ones((2 * dilation_radius + 1,) * 2, dtype=bool)
    for z in junction_zones:
        dilated_zones.append(ndi.binary_dilation(z, structure=struct))

    zone_id_map = np.zeros(skel.shape, dtype=np.int32)
    for idx, dz in enumerate(dilated_zones, start=1):
        zone_id_map[dz] = idx

    junction_removal = np.zeros(skel.shape, dtype=bool)
    for dz in dilated_zones:
        junction_removal |= dz

    skel_branches = skel_bool & ~junction_removal
    branches = _extract_branches(skel_branches)

    if not branches or len(branches) > max_branches:
        return _no_junctions_fallback(skel_bool, mask)

    branch_infos = []
    for b_idx, bmask in enumerate(branches):
        info = _analyze_branch(bmask, b_idx, zone_id_map,
                               dilation_radius=dilation_radius,
                               tangent_depth=tangent_depth)
        branch_infos.append(info)

    junction_ends = [[] for _ in range(len(junction_zones))]
    for info in branch_infos:
        for end in info['ends']:
            if end['junction'] is not None and end['tangent'] is not None:
                junction_ends[end['junction']].append({
                    'branch_idx': info['idx'],
                    'end_idx': end['end_idx'],
                    'tangent': end['tangent'],
                })

    uf = _UnionFind(len(branches))
    for ends in junction_ends:
        if len(ends) < 2:
            continue
        if len(ends) > max_ends_per_zone:
            continue
        tangents = [e['tangent'] for e in ends]
        pairs = _best_pairing(tangents)
        for i, j in pairs:
            uf.union(ends[i]['branch_idx'], ends[j]['branch_idx'])

    filaments = {}
    for b_idx in range(len(branches)):
        root = uf.find(b_idx)
        filaments.setdefault(root, []).append(b_idx)

    filament_branch_lists = list(filaments.values())
    result = _assign_pixels_to_filaments(mask, filament_branch_lists, branches)
    return result if result else [mask]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _find_junction_zones(junction_mask):
    labeled, n = ndi.label(junction_mask, structure=np.ones((3, 3)))
    return [labeled == i for i in range(1, n + 1)]


def _extract_branches(skel_branches):
    labeled, n = ndi.label(skel_branches, structure=np.ones((3, 3)))
    branches = []
    for i in range(1, n + 1):
        m = labeled == i
        if m.sum() >= 2:
            branches.append(m)
    return branches


def _analyze_branch(bmask, b_idx, zone_id_map, dilation_radius, tangent_depth):
    kernel = np.ones((3, 3), dtype=np.int32)
    kernel[1, 1] = 0
    nb = ndi.convolve(bmask.astype(np.int32), kernel, mode='constant') * bmask
    ep_coords = np.argwhere(bmask & (nb == 1))

    ends = []
    for end_idx, (ey, ex) in enumerate(ep_coords):
        ey, ex = int(ey), int(ex)
        junction = _find_nearby_zone(zone_id_map, ey, ex, radius=dilation_radius + 2)
        tangent = _compute_tangent(bmask, ey, ex, depth=tangent_depth)
        ends.append({
            'end_idx': end_idx,
            'y': ey, 'x': ex,
            'junction': junction,
            'tangent': tangent,
        })
    return {'idx': b_idx, 'mask': bmask, 'ends': ends}


def _find_nearby_zone(zone_id_map, ey, ex, radius=4):
    H, W = zone_id_map.shape
    y0 = max(0, ey - radius); y1 = min(H, ey + radius + 1)
    x0 = max(0, ex - radius); x1 = min(W, ex + radius + 1)
    patch = zone_id_map[y0:y1, x0:x1]
    ids = patch[patch > 0]
    if len(ids) == 0:
        return None
    vals, counts = np.unique(ids, return_counts=True)
    return int(vals[np.argmax(counts)]) - 1


def _compute_tangent(bmask, ey, ex, depth=7):
    pts = set(zip(*np.where(bmask)))
    path = [(ey, ex)]
    visited = {(ey, ex)}
    current = (ey, ex)

    for _ in range(depth):
        cy, cx = current
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = (cy + dy, cx + dx)
                if nb in pts and nb not in visited:
                    neighbors.append(nb)
        if not neighbors:
            break
        if len(neighbors) > 1 and len(path) >= 2:
            prev = path[-2]
            d = np.array([cy - prev[0], cx - prev[1]], dtype=float)
            n = np.linalg.norm(d)
            if n > 1e-6:
                d /= n
                best, best_dot = None, -2.0
                for nb in neighbors:
                    v = np.array([nb[0] - cy, nb[1] - cx], dtype=float)
                    vn = np.linalg.norm(v)
                    if vn < 1e-6:
                        continue
                    dot = float(np.dot(d, v / vn))
                    if dot > best_dot:
                        best_dot = dot
                        best = nb
                nxt = best if best is not None else neighbors[0]
            else:
                nxt = neighbors[0]
        else:
            nxt = neighbors[0]
        path.append(nxt)
        visited.add(nxt)
        current = nxt

    if len(path) < 2:
        return None
    v = np.array(path[-1], dtype=float) - np.array(path[0], dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    return v / n


def _best_pairing(tangents, max_exact=8):
    n = len(tangents)
    if n < 2:
        return []
    if n > max_exact:
        return _greedy_pairing(tangents)

    if n % 2 == 0:
        best_score = float('inf')
        best_pairs = []

        def backtrack(remaining, pairs, score):
            nonlocal best_score, best_pairs
            if not remaining:
                if score < best_score:
                    best_score = score
                    best_pairs = list(pairs)
                return
            i = remaining[0]
            for j_idx in range(1, len(remaining)):
                j = remaining[j_idx]
                new_score = score + float(np.dot(tangents[i], tangents[j]))
                if new_score >= best_score:
                    continue
                new_remaining = remaining[1:j_idx] + remaining[j_idx + 1:]
                pairs.append((i, j))
                backtrack(new_remaining, pairs, new_score)
                pairs.pop()

        backtrack(list(range(n)), [], 0.0)
        return best_pairs

    best_overall_score = float('inf')
    best_overall_pairs = []
    for skip in range(n):
        remaining = [i for i in range(n) if i != skip]
        sub_tangents = [tangents[i] for i in remaining]
        pairs_sub = _best_pairing(sub_tangents, max_exact=max_exact)
        score = sum(float(np.dot(sub_tangents[i], sub_tangents[j]))
                    for i, j in pairs_sub)
        if score < best_overall_score:
            best_overall_score = score
            best_overall_pairs = [(remaining[i], remaining[j])
                                  for i, j in pairs_sub]
    return best_overall_pairs


def _greedy_pairing(tangents):
    n = len(tangents)
    remaining = list(range(n))
    pairs = []
    while len(remaining) >= 2:
        best = None
        best_score = float('inf')
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                dot = float(np.dot(tangents[remaining[i]], tangents[remaining[j]]))
                if dot < best_score:
                    best_score = dot
                    best = (i, j)
        if best is None:
            break
        i, j = best
        pairs.append((remaining[i], remaining[j]))
        remaining = [r for k, r in enumerate(remaining) if k not in (i, j)]
    return pairs


def _no_junctions_fallback(skel_bool, mask):
    labeled, n = ndi.label(skel_bool, structure=np.ones((3, 3)))
    branches = []
    for i in range(1, n + 1):
        m = labeled == i
        if m.sum() >= 2:
            branches.append(m)
    if not branches:
        return [mask]
    filament_branch_lists = [[i] for i in range(len(branches))]
    result = _assign_pixels_to_filaments(mask, filament_branch_lists, branches)
    return result if result else [mask]


def _assign_pixels_to_filaments(mask, filament_branch_lists, branches):
    combined = np.zeros(mask.shape, dtype=np.int32)
    for f_idx, branch_ids in enumerate(filament_branch_lists, start=1):
        for bid in branch_ids:
            combined[branches[bid]] = f_idx
    if not (combined > 0).any():
        return []
    _, indices = ndi.distance_transform_edt(combined == 0, return_indices=True)
    nearest = combined[indices[0], indices[1]]
    nearest = nearest * mask.astype(np.int32)
    result = []
    for f_idx in range(1, len(filament_branch_lists) + 1):
        m = nearest == f_idx
        if m.any():
            result.append(m)
    return result


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra