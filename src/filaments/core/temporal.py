"""Временная реконструкция: интерполяция трека в кадрах, где он пропал.

Работает поверх результатов Engine.track_all. Для каждого трека находит
дырки (кадры, где трек отсутствует, но есть наблюдения строго до и после)
и интерполирует его полилинию. Восстановленные кластеры получают флаг
`_reconstructed=True` и метаданные `_reconstructed_polyline`.

Если в кадре на месте предсказания уже есть чужой блоб — он НЕ трогается
(лейблы существующих кластеров не перезаписываются). Реконструкция
добавляется только в свободную часть маски; полная полилиния хранится
для отрисовки.
"""
import math

import numpy as np
from skimage.draw import line as draw_line
from skimage.morphology import binary_dilation, disk
from .polyline import extract_polyline


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------

def reconstruct_occlusions(track_results, params, progress_cb=None):
    """Заполняет дырки в наблюдениях треков.

    Parameters
    ----------
    track_results : list[dict]
        Результат Engine.track_all. Каждый dict: 'labels' (H×W int32),
        'clusters' (list of dict), 'n_clusters'.
    params : TrackParams
        Использует:
          - temporal_max_gap (int): макс. длина дырки (кадров)
          - temporal_min_observations (int): минимум наблюдений у трека
    progress_cb : callable(i, n), optional

    Returns
    -------
    new_results : list[dict]
        Копия с добавленными реконструированными кластерами.
    report : dict
        {'n_gaps': int, 'n_reconstructed': int, 'n_skipped': int,
         'gaps': [...]}.
    """
    max_gap = int(getattr(params, 'temporal_max_gap', 10))
    min_obs = int(getattr(params, 'temporal_min_observations', 2))

    observations = _build_observations(track_results)
    gaps = _find_gaps(observations, max_gap)

    if not gaps:
        return track_results, {'n_gaps': 0, 'n_reconstructed': 0,
                               'n_skipped': 0, 'gaps': []}

    new_results = [_copy_frame_result(r) for r in track_results]
    report = {'n_gaps': len(gaps), 'n_reconstructed': 0,
              'n_skipped': 0, 'gaps': []}

    for idx, gap in enumerate(gaps):
        if progress_cb:
            progress_cb(idx, len(gaps))

        tid = gap['track_id']
        if len(observations[tid]) < min_obs:
            report['n_skipped'] += 1
            report['gaps'].append({
                'track_id': tid, 'frames': list(gap['frames']),
                'status': 'skipped_not_enough_obs',
                'n_obs': len(observations[tid]),
            })
            continue

        widths = [_estimate_width(obs) for obs in observations[tid].values()]
        width = float(np.median(widths)) if widths else 5.0
        width = max(2.0, min(width, 30.0))

        n_added = 0
        for t in gap['frames']:
            poly = _interpolate_polyline_at(observations[tid], t)
            if poly is None:
                continue
            cluster = _add_reconstructed_cluster(
                new_results[t], poly, tid, width)
            if cluster is not None:
                n_added += 1

        if n_added > 0:
            report['n_reconstructed'] += n_added
            status = 'reconstructed'
        else:
            report['n_skipped'] += 1
            status = 'skipped_outside_signal'

        report['gaps'].append({
            'track_id': tid,
            'frames': list(gap['frames']),
            'before': gap['before'],
            'after': gap['after'],
            'width': width,
            'status': status,
        })

    return new_results, report


# ---------------------------------------------------------------------------
# Наблюдения и дырки
# ---------------------------------------------------------------------------

def _build_observations(track_results):
    """Наблюдения по трекам + флаги _merged и _partial.

    _merged  — размер > 1.5× медианы (слипшийся blob).
    _partial — размер или длина < 0.75× медианы (частично скрыт).
    Частичные наблюдения смещают центроид → нельзя использовать для velocity.
    """
    raw = {}
    for t, res in enumerate(track_results):
        labels = res.get('labels')
        if labels is None:
            continue
        for cluster in res.get('clusters', []):
            tid = cluster.get('track_id')
            cid = cluster.get('id')
            if tid is None or cid is None:
                continue
            mask = (labels == cid)
            if not mask.any():
                continue
            poly = None
            if cluster.get('_reconstructed_polyline'):
                poly = list(cluster['_reconstructed_polyline'])
            else:
                poly = extract_polyline(
                    mask, cluster.get('head'), cluster.get('tail'))
            raw.setdefault(tid, {})[t] = {
                'poly': poly,
                'size': cluster.get('size', int(mask.sum())),
                'cy': cluster.get('cy'),
                'cx': cluster.get('cx'),
                'head': cluster.get('head'),
                'tail': cluster.get('tail'),
                '_merged': False,
                '_partial': False,
            }

    for tid, obs in raw.items():
        if len(obs) < 3:
            continue
        sizes = [o['size'] for o in obs.values()]
        median_size = float(np.median(sizes))
        if median_size <= 0:
            continue
        lengths = []
        for o in obs.values():
            poly = o.get('poly')
            if poly and len(poly) >= 2:
                pts = np.array(poly, dtype=float)
                diff = np.diff(pts, axis=0)
                lengths.append(float(np.sqrt((diff ** 2).sum(axis=1)).sum()))
        median_length = float(np.median(lengths)) if lengths else 0.0

        for o in obs.values():
            if o['size'] > 1.5 * median_size:
                o['_merged'] = True
                continue
            if o['size'] < 0.75 * median_size:
                o['_partial'] = True
                continue
            poly = o.get('poly')
            if poly and len(poly) >= 2 and median_length > 0:
                pts = np.array(poly, dtype=float)
                diff = np.diff(pts, axis=0)
                L = float(np.sqrt((diff ** 2).sum(axis=1)).sum())
                if L < 0.75 * median_length:
                    o['_partial'] = True

    return raw


def _get_clean_frames(obs):
    """Кадры, где наблюдение не merged и не partial."""
    return sorted(
        f for f in obs
        if not obs[f].get('_merged', False)
        and not obs[f].get('_partial', False)
    )


# ---------------------------------------------------------------------------
# Интерполяция полилинии
# ---------------------------------------------------------------------------

def _interpolate_polyline_at(obs_for_track, t_query):
    obs_frames = _get_clean_frames(obs_for_track)
    before = [f for f in obs_frames if f < t_query]
    after = [f for f in obs_frames if f > t_query]
    if not before or not after:
        return None
    f_b = before[-1]
    f_a = after[0]
    poly_b = obs_for_track[f_b]['poly']
    poly_a = obs_for_track[f_a]['poly']
    if not poly_b or not poly_a or len(poly_b) < 2 or len(poly_a) < 2:
        return None

    K = 16
    rb = _resample_polyline(poly_b, K)
    ra = _resample_polyline(poly_a, K)

    d_same = ((rb[-1][0] - ra[-1][0]) ** 2 + (rb[-1][1] - ra[-1][1]) ** 2
              + (rb[0][0] - ra[0][0]) ** 2 + (rb[0][1] - ra[0][1]) ** 2)
    d_flip = ((rb[-1][0] - ra[0][0]) ** 2 + (rb[-1][1] - ra[0][1]) ** 2
              + (rb[0][0] - ra[-1][0]) ** 2 + (rb[0][1] - ra[-1][1]) ** 2)
    if d_flip < d_same:
        ra = list(reversed(ra))

    alpha = (t_query - f_b) / (f_a - f_b)
    return [((1 - alpha) * rb[k][0] + alpha * ra[k][0],
             (1 - alpha) * rb[k][1] + alpha * ra[k][1]) for k in range(K)]


def _resample_polyline(poly, K):
    pts = np.array(poly, dtype=float)
    if len(pts) < 2:
        p = pts[0] if len(pts) else (0.0, 0.0)
        return [(float(p[0]), float(p[1]))] * K
    diffs = np.diff(pts, axis=0)
    seg = np.sqrt((diffs ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return [(float(pts[0][0]), float(pts[0][1]))] * K
    result = []
    for t in np.linspace(0, total, K):
        i = int(np.searchsorted(cum, t)) - 1
        i = max(0, min(i, len(seg) - 1))
        if i >= len(seg):
            p = pts[-1]
        else:
            frac = (t - cum[i]) / max(seg[i], 1e-9)
            p = pts[i] + frac * (pts[i + 1] - pts[i])
        result.append((float(p[0]), float(p[1])))
    return result


def _estimate_width(obs):
    poly = obs.get('poly')
    if not poly or len(poly) < 2:
        return 5.0
    pts = np.array(poly, dtype=float)
    diff = np.diff(pts, axis=0)
    length = float(np.sqrt((diff ** 2).sum(axis=1)).sum())
    if length < 1e-3:
        return 5.0
    return max(1.0, float(obs.get('size', 1)) / length)


# ---------------------------------------------------------------------------
# Растеризация и добавление кластера
# ---------------------------------------------------------------------------

def _rasterize_polyline(polyline, width, shape):
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)
    if not polyline or len(polyline) < 2:
        return mask
    for i in range(len(polyline) - 1):
        y0, x0 = polyline[i]
        y1, x1 = polyline[i + 1]
        rr, cc = draw_line(int(round(y0)), int(round(x0)),
                           int(round(y1)), int(round(x1)))
        v = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        mask[rr[v], cc[v]] = True
    r = max(1, int(round(width / 2)))
    return binary_dilation(mask, disk(r))


def _add_reconstructed_cluster(frame_result, polyline, track_id, width):
    labels = frame_result['labels']
    H, W = labels.shape
    mask = _rasterize_polyline(polyline, width, (H, W))
    if not mask.any():
        return None

    # Санити-чек: предсказание должно быть рядом с существующим сигналом
    # (иначе интерполяция промахнулась мимо блоба — не выдаём за истину)
    near_signal = binary_dilation(mask, disk(5)) & (labels > 0)
    if not near_signal.any():
        return None

    existing_ids = [c['id'] for c in frame_result['clusters']]
    new_id = max(existing_ids, default=0) + 1

    free = mask & (labels == 0)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None

    cluster = {
        'id': new_id,
        'track_id': track_id,
        'cy': float(ys.mean()),
        'cx': float(xs.mean()),
        'size': int(len(ys)),
        'head': (int(round(polyline[0][0])), int(round(polyline[0][1]))),
        'tail': (int(round(polyline[-1][0])), int(round(polyline[-1][1]))),
        'matched_by': 'reconstructed',
        '_reconstructed': True,
        '_reconstructed_polyline': [(float(y), float(x)) for y, x in polyline],
        '_reconstructed_width': float(width),  # ← НОВОЕ
    }

    if free.any():
        labels[free] = new_id

    frame_result['clusters'].append(cluster)
    frame_result['n_clusters'] = len(frame_result['clusters'])
    return cluster


def _copy_frame_result(r):
    return {
        'labels': r['labels'].copy(),
        'clusters': [dict(c) for c in r['clusters']],
        'n_clusters': r['n_clusters'],
    }

# ---------------------------------------------------------------------------
# Reconnect: соединение «мёртвых» треков с «новыми»
# ---------------------------------------------------------------------------

def reconnect_tracks(track_results, params):
    T = len(track_results)
    if T < 3:
        return track_results, {'n_reconnected': 0, 'pairs': []}

    max_gap = int(getattr(params, 'temporal_max_gap', 10))
    movement_radius = float(getattr(params, 'movement_radius', 20))
    motion_cos_threshold = float(getattr(params, 'reconnect_motion_cos', 0.5))

    observations = _build_observations(track_results)
    if not observations:
        return track_results, {'n_reconnected': 0, 'pairs': []}

    dead, new = [], []
    for tid, obs in observations.items():
        clean = _get_clean_frames(obs)
        if not clean:
            continue
        if clean[-1] < T - 1:
            dead.append((tid, clean[-1], obs, clean))
        if clean[0] > 0:
            new.append((tid, clean[0], obs, clean))

    if not dead or not new:
        return track_results, {'n_reconnected': 0, 'pairs': []}

    candidates = []
    for dead_id, dead_t, dead_obs, dead_cf in dead:
        v_dead = _estimate_velocity(dead_obs, dead_cf, n_points=5)
        if v_dead is None:
            continue
        for new_id, new_t, new_obs, new_cf in new:
            if new_id == dead_id:
                continue
            v_new = _estimate_velocity(new_obs, new_cf, n_points=5)
            if v_new is None:
                continue

            gap = new_t - dead_t
            if gap <= 0 or gap > max_gap:
                continue

            pred_y, pred_x = _predict_velocity_at(v_dead, new_t)
            obs_new = new_obs[new_t]
            pos_dist = math.hypot(pred_y - obs_new['cy'],
                                  pred_x - obs_new['cx'])
            if pos_dist > movement_radius:
                continue

            vn_d = math.hypot(v_dead['vx'], v_dead['vy'])
            vn_n = math.hypot(v_new['vx'], v_new['vy'])
            if vn_d < 1e-3 or vn_n < 1e-3:
                motion_cos = 1.0
            else:
                motion_cos = (v_dead['vx'] * v_new['vx']
                              + v_dead['vy'] * v_new['vy']) / (vn_d * vn_n)
            if motion_cos < motion_cos_threshold:
                continue

            score = pos_dist - motion_cos * 10.0
            candidates.append((score, dead_id, new_id))

    candidates.sort(key=lambda x: x[0])
    used_dead, used_new = set(), set()
    reconnections = {}
    for score, dead_id, new_id in candidates:
        if dead_id in used_dead or new_id in used_new:
            continue
        reconnections[new_id] = dead_id
        used_dead.add(dead_id)
        used_new.add(new_id)

    if not reconnections:
        return track_results, {'n_reconnected': 0, 'pairs': []}

    new_results = [_copy_frame_result(r) for r in track_results]
    for r in new_results:
        for c in r['clusters']:
            tid = c.get('track_id')
            if tid in reconnections:
                c['track_id'] = reconnections[tid]
                c['_reconnected'] = True

    pairs = [{'old_new_id': int(nid), 'reconnected_to': int(did)}
             for nid, did in reconnections.items()]
    return new_results, {'n_reconnected': len(reconnections), 'pairs': pairs}

def _cluster_angle(cluster):
    """Угол вектора head→tail, или None."""
    head = cluster.get('head')
    tail = cluster.get('tail')
    if head is None or tail is None:
        return None
    dy = tail[0] - head[0]
    dx = tail[1] - head[1]
    if abs(dy) + abs(dx) < 1e-6:
        return None
    return math.atan2(dy, dx)


def _angle_diff(a, b):
    """Минимальная разница углов в [-π, π]."""
    d = a - b
    while d > math.pi:
        d -= 2 * math.pi
    while d < -math.pi:
        d += 2 * math.pi
    return d
# ---------------------------------------------------------------------------
# Voronoi split: разрезание слипшегося блоба по corridor B
# ---------------------------------------------------------------------------

def split_collinear_merges(track_results, params):
    """Разбивает коллинеарные слияния.

    После reconnect + reconstruction у нас есть ghost-кластер B (пунктир)
    на месте слипшегося блоба A. Пиксели блоба всё ещё принадлежат A.
    Функция перераспределяет пиксели A, попавшие в коридор вокруг
    предсказанной полилинии B, в B.

    В случае «хвост-в-хвост» (A и B коллинеарны) коридор B накрывает
    ровно половину блоба — она и переходит к B.
    """
    from .skeleton import find_endpoints, snap_point

    new_results = [_copy_frame_result(r) for r in track_results]

    n_splits = 0
    for t, res in enumerate(new_results):
        labels = res['labels']
        clusters = res['clusters']

        reconstructed = [c for c in clusters if c.get('_reconstructed')]
        if not reconstructed:
            continue

        for rc in reconstructed:
            rc_poly = rc.get('_reconstructed_polyline')
            if not rc_poly or len(rc_poly) < 2:
                continue

            rc_width = float(rc.get('_reconstructed_width', 8.0))
            corridor = _rasterize_polyline(rc_poly, rc_width + 3, labels.shape)

            overlapping_ids = np.unique(labels[corridor])
            overlapping_ids = [int(i) for i in overlapping_ids
                               if i > 0 and i != rc['id']]

            for existing_id in overlapping_ids:
                existing_cluster = next(
                    (c for c in clusters if c['id'] == existing_id), None)
                if existing_cluster is None:
                    continue
                if existing_cluster.get('_reconstructed'):
                    # два reconstructed пересекаются — редкий случай, пропускаем
                    continue

                n = _split_by_corridor(
                    res, existing_id, rc['id'], corridor,
                    find_endpoints, snap_point,
                )
                if n > 0:
                    n_splits += 1

    return new_results, {'n_splits': n_splits}


def _split_by_corridor(frame_result, existing_id, rc_id, corridor,
                        find_endpoints, snap_point):
    """Пиксели existing_mask внутри corridor → rc_id.

    Защиты:
      * если B забирает < 10 px — не режем (мало, вероятно ошибка);
      * если B забирает > 95% existing — не режем (B не должен быть почти
        всем блобом, скорее всего corridor слишком широкий);
      * после перераспределения пересчитываем centroid/size обоих,
        а для existing — заново head/tail (они теперь другой формы).
    """
    labels = frame_result['labels']
    existing_mask = labels == existing_id
    existing_size = int(existing_mask.sum())

    if existing_size == 0:
        return 0

    to_rc = existing_mask & corridor
    n = int(to_rc.sum())

    if n < 10:
        return 0
    if n > 0.95 * existing_size:
        return 0

    labels[to_rc] = rc_id

    for cid in (existing_id, rc_id):
        cluster = next((c for c in frame_result['clusters'] if c['id'] == cid), None)
        if cluster is None:
            continue
        m = labels == cid
        if not m.any():
            continue
        ys, xs = np.where(m)
        cluster['cy'] = float(ys.mean())
        cluster['cx'] = float(xs.mean())
        cluster['size'] = int(m.sum())

        if cid == existing_id:
            # голова/хвост existing теперь на другой половине — пересчитываем
            head, tail = find_endpoints(m)
            if head is not None:
                cluster['head'] = snap_point(head, ys, xs)
            if tail is not None:
                cluster['tail'] = snap_point(tail, ys, xs)

    return n

def _find_gaps(observations, max_gap):
    gaps = []
    for tid, obs in observations.items():
        clean_frames = _get_clean_frames(obs)
        if len(clean_frames) < 2:
            continue
        for i in range(len(clean_frames) - 1):
            t_b, t_a = clean_frames[i], clean_frames[i + 1]
            gap_len = t_a - t_b - 1
            if gap_len <= 0 or gap_len > max_gap:
                continue
            gaps.append({
                'track_id': tid,
                'frames': list(range(t_b + 1, t_a)),
                'before': t_b,
                'after': t_a,
                'gap_len': gap_len,
            })
    return gaps

# ---------------------------------------------------------------------------
# Backward split: для каждого «нового» трека пробуем back-project
# его в слипшийся блоб на предыдущем кадре.
# ---------------------------------------------------------------------------

def backward_split_merges(track_results, params):
    """Для каждого нового трека (first_frame > 0) пробуем back-project
    в слипшийся блоб на кадре first_frame-1 и разделить blob по Voronoi.

    Условия:
      * у нового трека есть ≥2 чистых наблюдения (нужна velocity);
      * предсказанная назад позиция нового трека попадает в существующий
        кластер на first_frame-1;
      * размер этого кластера «подозрительно большой» относительно
        нового трека — иначе split не имеет смысла;
      * после split размеры обеих частей в разумных пределах от ожидаемых.
    """
    T = len(track_results)
    if T < 2:
        return track_results, {'n_splits': 0, 'pairs': []}

    observations = _build_observations(track_results)
    if not observations:
        return track_results, {'n_splits': 0, 'pairs': []}

    new_tracks = []
    for tid, obs in observations.items():
        clean = _get_clean_frames(obs)
        if not clean:
            continue
        if clean[0] > 0 and len(clean) >= 2:
            new_tracks.append((tid, clean[0], obs, clean))

    if not new_tracks:
        return track_results, {'n_splits': 0, 'pairs': []}

    new_results = [_copy_frame_result(r) for r in track_results]
    n_splits = 0
    pairs = []

    for new_tid, first_frame, new_obs, new_cf in new_tracks:
        target_frame = first_frame - 1
        if target_frame < 0:
            continue

        v_new = _estimate_velocity(new_obs, new_cf, n_points=5)
        if v_new is None:
            continue
        pred_new_y, pred_new_x = _predict_velocity_at(v_new, target_frame)

        target_cluster = _find_cluster_near(
            new_results[target_frame], pred_new_y, pred_new_x, radius=20)
        if target_cluster is None:
            continue

        owner_tid = target_cluster.get('track_id')
        if owner_tid is None or owner_tid == new_tid:
            continue

        owner_obs = observations.get(owner_tid)
        if owner_obs is None:
            continue
        owner_clean = _get_clean_frames(owner_obs)
        owner_after = [f for f in owner_clean if f >= first_frame]
        if len(owner_after) >= 2:
            v_owner = _estimate_velocity(owner_obs, owner_after, n_points=5)
        else:
            owner_before = [f for f in owner_clean if f < target_frame]
            if len(owner_before) >= 2:
                v_owner = _estimate_velocity(owner_obs, owner_before, n_points=5)
            else:
                continue
        if v_owner is None:
            continue
        pred_owner_y, pred_owner_x = _predict_velocity_at(v_owner, target_frame)

        # Санити-чек: blob должен быть большим, чем новый трек
        blob_size = target_cluster.get('size', 0)
        new_median_size = float(np.median(
            [new_obs[f]['size'] for f in new_cf])) if new_cf else 0.0
        if new_median_size > 0 and blob_size < 1.3 * new_median_size:
            continue

        n = _split_blob_voronoi(
            new_results, target_frame, target_cluster,
            (pred_new_y, pred_new_x),
            (pred_owner_y, pred_owner_x),
            new_tid, new_median_size,
        )
        if n > 0:
            n_splits += 1
            pairs.append({
                'new_id': int(new_tid),
                'split_from': int(owner_tid),
                'frame': int(target_frame),
                'n_pixels': n,
            })

    return new_results, {'n_splits': n_splits, 'pairs': pairs}


def _estimate_velocity(obs, frames, n_points=5):
    """Линейная регрессия по последним n_points: y(t) = vy*t + by."""
    if len(frames) < 2:
        return None
    use = frames[-n_points:] if len(frames) > n_points else frames
    ts = np.array(use, dtype=float)
    ys = np.array([obs[f]['cy'] for f in use], dtype=float)
    xs = np.array([obs[f]['cx'] for f in use], dtype=float)
    if len(ts) < 2:
        return None
    try:
        vy, by = np.polyfit(ts, ys, 1)
        vx, bx = np.polyfit(ts, xs, 1)
    except Exception:
        return None
    if not (np.isfinite(vy) and np.isfinite(vx)
            and np.isfinite(by) and np.isfinite(bx)):
        return None
    return {'vx': float(vx), 'vy': float(vy),
            'bx': float(bx), 'by': float(by)}


def _predict_velocity_at(v, t):
    return (v['vy'] * t + v['by'], v['vx'] * t + v['bx'])


def _find_cluster_near(frame_result, y, x, radius=20):
    labels = frame_result['labels']
    H, W = labels.shape
    y0 = max(0, int(y) - radius)
    y1 = min(H, int(y) + radius + 1)
    x0 = max(0, int(x) - radius)
    x1 = min(W, int(x) + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return None
    patch = labels[y0:y1, x0:x1]
    ys, xs = np.where(patch > 0)
    if len(ys) == 0:
        return None
    ys = ys + y0
    xs = xs + x0
    d2 = (ys - y) ** 2 + (xs - x) ** 2
    i = int(np.argmin(d2))
    if d2[i] > radius ** 2:
        return None
    cid = int(labels[ys[i], xs[i]])
    return next((c for c in frame_result['clusters'] if c['id'] == cid), None)


def _split_blob_voronoi(frame_results, t, target_cluster,
                        pred_new_pos, pred_owner_pos,
                        new_tid, new_expected_size):
    from .skeleton import find_endpoints, snap_point
    labels = frame_results[t]['labels']
    cid = target_cluster['id']
    mask = labels == cid
    if not mask.any():
        return 0

    ys, xs = np.where(mask)
    new_y, new_x = pred_new_pos
    own_y, own_x = pred_owner_pos
    d_new = np.sqrt((ys - new_y) ** 2 + (xs - new_x) ** 2)
    d_own = np.sqrt((ys - own_y) ** 2 + (xs - own_x) ** 2)
    to_new = d_new < d_own
    n_new = int(to_new.sum())
    if n_new < 5:
        return 0
    if n_new > 0.95 * len(ys):
        return 0
    if new_expected_size > 0:
        if n_new < 0.3 * new_expected_size or n_new > 2.0 * new_expected_size:
            return 0

    existing_ids = [c['id'] for c in frame_results[t]['clusters']]
    new_cid = max(existing_ids, default=0) + 1
    labels[ys[to_new], xs[to_new]] = new_cid

    own_mask = (labels == cid)
    own_ys, own_xs = np.where(own_mask)
    if len(own_ys):
        target_cluster['size'] = int(len(own_ys))
        target_cluster['cy'] = float(own_ys.mean())
        target_cluster['cx'] = float(own_xs.mean())
        h, t_ = find_endpoints(own_mask)
        if h is not None:
            target_cluster['head'] = snap_point(h, own_ys, own_xs)
        if t_ is not None:
            target_cluster['tail'] = snap_point(t_, own_ys, own_xs)

    new_ys, new_xs = ys[to_new], xs[to_new]
    new_mask = (labels == new_cid)
    h, t_ = find_endpoints(new_mask)
    if h is not None:
        h = snap_point(h, new_ys, new_xs)
    if t_ is not None:
        t_ = snap_point(t_, new_ys, new_xs)
    new_cluster = {
        'id': new_cid,
        'track_id': new_tid,
        'cy': float(new_ys.mean()),
        'cx': float(new_xs.mean()),
        'size': int(len(new_ys)),
        'head': h,
        'tail': t_,
        'matched_by': 'backward_split',
    }
    frame_results[t]['clusters'].append(new_cluster)
    frame_results[t]['n_clusters'] = len(frame_results[t]['clusters'])
    return n_new