"""Матчинг кластеров между соседними кадрами."""
import numpy as np
from .ovals import oval_params, in_oval


def match_clusters(prev_clusters, prev_labels,
                   cur_clusters, cur_labels, params):
    """Возвращает (assignments, matched_by).

    prev-кластер с _stationary=True НЕ использует овал (только overlap).
    """
    if not prev_clusters or not cur_clusters:
        return {}, {}

    max_cur = int(cur_labels.max()) if cur_labels.size else 0
    max_prev = int(prev_labels.max()) if prev_labels.size else 0
    if max_cur == 0 or max_prev == 0:
        return {}, {}

    combined = (prev_labels.astype(np.int64) * (max_cur + 1)
                + cur_labels.astype(np.int64)).ravel()
    counts = np.bincount(combined, minlength=(max_prev + 1) * (max_cur + 1))
    overlap_matrix = counts.reshape(max_prev + 1, max_cur + 1)

    prev_ovals = [oval_params(c, params) for c in prev_clusters]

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

            if not c_prev.get('_stationary', False):
                for oval in prev_ovals[j]:
                    if in_oval(cy, cx, oval):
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