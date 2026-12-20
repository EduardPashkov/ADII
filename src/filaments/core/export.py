"""Экспорт треков в два CSV: полные полилинии + ключевые точки."""
import csv
from pathlib import Path
from .polyline import extract_polyline, polyline_to_rows, keypoints_to_row


def export_tracks_csv(track_results, tracks_path, keypoints_path, width=3.0):
    """Пишет tracks.csv и keypoints.csv из результата `Engine.track_all`.

    Ориентация end1/end2 согласуется между кадрами: если для трека уже был
    предыдущий кадр, полилиния разворачивается так, чтобы её начало было
    ближе к предыдущему началу (иначе polyline может «перевернуться» на
    следующем кадре из-за того, что head/tail назначены независимо в каждом
    кадре).

    Parameters
    ----------
    track_results : list[dict]
        Результат `Engine.track_all(params)`. Каждый элемент — dict с
        ключами 'labels' (H×W int32) и 'clusters' (list of dict с
        'id', 'track_id', 'head', 'tail').
    tracks_path, keypoints_path : str or Path
        Куда писать CSV.
    width : float
        Значение колонки `width` в tracks.csv (по умолчанию 3.0 — как в
        примере).

    Returns
    -------
    (n_track_rows, n_keypoint_rows) : tuple[int, int]
    """
    tracks_path = Path(tracks_path)
    keypoints_path = Path(keypoints_path)

    track_rows = []
    keypoint_rows = []
    prev_end1 = {}   # track_id -> (y, x) из предыдущего кадра

    for frame_idx, result in enumerate(track_results):
        labels = result.get('labels')
        clusters = result.get('clusters', [])
        if labels is None:
            continue

        # 1. Полилиния для каждого кластера в этом кадре
        frame_polylines = {}
        for cluster in clusters:
            cid = cluster.get('id')
            if cid is None:
                continue
            mask = (labels == cid)
            if not mask.any():
                continue
            polyline = extract_polyline(
                mask,
                head=cluster.get('head'),
                tail=cluster.get('tail'),
            )
            if not polyline:
                continue
            track_id = cluster.get('track_id', cid)
            frame_polylines[track_id] = polyline

        # 2. Ориентация: разворачиваем, если начало оказалось ближе
        #    к прошлому концу, чем к прошлому началу.
        for track_id, polyline in list(frame_polylines.items()):
            if track_id in prev_end1 and len(polyline) >= 2:
                prev = prev_end1[track_id]
                p0 = polyline[0]
                pn = polyline[-1]
                d0 = (p0[0] - prev[0]) ** 2 + (p0[1] - prev[1]) ** 2
                dn = (pn[0] - prev[0]) ** 2 + (pn[1] - prev[1]) ** 2
                if dn < d0:
                    polyline = list(reversed(polyline))
                    frame_polylines[track_id] = polyline
            if polyline:
                prev_end1[track_id] = polyline[0]

        # 3. Пишем строки
        for track_id, polyline in frame_polylines.items():
            track_rows.extend(polyline_to_rows(polyline, track_id, frame_idx, width))
            kp = keypoints_to_row(polyline, track_id, frame_idx)
            if kp is not None:
                keypoint_rows.append(kp)

    # Сортировка: track_id → frame → (point_index / естественный порядок)
    track_rows.sort(key=lambda r: (r['track_id'], r['frame'], r['point_index']))
    keypoint_rows.sort(key=lambda r: (r['track_id'], r['frame']))

    # --- tracks.csv ---
    with open(tracks_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['track_id', 'frame', 'point_index', 'y', 'x', 'width'],
        )
        writer.writeheader()
        for r in track_rows:
            writer.writerow({
                'track_id': r['track_id'],
                'frame': r['frame'],
                'point_index': r['point_index'],
                'y': f"{r['y']:.2f}",
                'x': f"{r['x']:.2f}",
                'width': f"{r['width']:.1f}",
            })

    # --- keypoints.csv ---
    with open(keypoints_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['track_id', 'frame',
                        'end1_y', 'end1_x',
                        'mid_y', 'mid_x',
                        'end2_y', 'end2_x'],
        )
        writer.writeheader()
        for r in keypoint_rows:
            writer.writerow({
                'track_id': r['track_id'],
                'frame': r['frame'],
                'end1_y': f"{r['end1_y']:.2f}",
                'end1_x': f"{r['end1_x']:.2f}",
                'mid_y': f"{r['mid_y']:.2f}",
                'mid_x': f"{r['mid_x']:.2f}",
                'end2_y': f"{r['end2_y']:.2f}",
                'end2_x': f"{r['end2_x']:.2f}",
            })

    return len(track_rows), len(keypoint_rows)

def build_track_rows(track_results, width=3.0):
    """Как export_tracks_csv, но только возвращает rows, без записи на диск."""
    track_rows = []
    keypoint_rows = []
    prev_end1 = {}

    for frame_idx, result in enumerate(track_results):
        labels = result.get('labels')
        clusters = result.get('clusters', [])
        if labels is None:
            continue

        frame_polylines = {}
        for cluster in clusters:
            cid = cluster.get('id')
            if cid is None:
                continue
            mask = (labels == cid)
            if not mask.any():
                continue
            polyline = extract_polyline(
                mask,
                head=cluster.get('head'),
                tail=cluster.get('tail'),
            )
            if not polyline:
                continue
            track_id = cluster.get('track_id', cid)
            frame_polylines[track_id] = polyline

        for track_id, polyline in list(frame_polylines.items()):
            if track_id in prev_end1 and len(polyline) >= 2:
                prev = prev_end1[track_id]
                p0 = polyline[0]
                pn = polyline[-1]
                d0 = (p0[0] - prev[0]) ** 2 + (p0[1] - prev[1]) ** 2
                dn = (pn[0] - prev[0]) ** 2 + (pn[1] - prev[1]) ** 2
                if dn < d0:
                    polyline = list(reversed(polyline))
                    frame_polylines[track_id] = polyline
            if polyline:
                prev_end1[track_id] = polyline[0]

        for track_id, polyline in frame_polylines.items():
            track_rows.extend(polyline_to_rows(polyline, track_id, frame_idx, width))
            kp = keypoints_to_row(polyline, track_id, frame_idx)
            if kp is not None:
                keypoint_rows.append(kp)

    track_rows.sort(key=lambda r: (r['track_id'], r['frame'], r['point_index']))
    keypoint_rows.sort(key=lambda r: (r['track_id'], r['frame']))
    return track_rows, keypoint_rows


def write_csv_rows(track_rows, keypoint_rows, tracks_path, keypoints_path):
    """Пишет rows в CSV файлы (без пересборки)."""
    with open(tracks_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['track_id', 'frame', 'point_index', 'y', 'x', 'width'],
        )
        writer.writeheader()
        for r in track_rows:
            writer.writerow({
                'track_id': r['track_id'], 'frame': r['frame'],
                'point_index': r['point_index'],
                'y': f"{r['y']:.2f}", 'x': f"{r['x']:.2f}",
                'width': f"{r['width']:.1f}",
            })

    with open(keypoints_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['track_id', 'frame', 'end1_y', 'end1_x',
                        'mid_y', 'mid_x', 'end2_y', 'end2_x'],
        )
        writer.writeheader()
        for r in keypoint_rows:
            writer.writerow({
                'track_id': r['track_id'], 'frame': r['frame'],
                'end1_y': f"{r['end1_y']:.2f}", 'end1_x': f"{r['end1_x']:.2f}",
                'mid_y': f"{r['mid_y']:.2f}", 'mid_x': f"{r['mid_x']:.2f}",
                'end2_y': f"{r['end2_y']:.2f}", 'end2_x': f"{r['end2_x']:.2f}",
            })