"""Сборка финальной картинки."""
import numpy as np
from PIL import ImageDraw

from ..core.colors import track_color, cluster_color
from .font import get_font
from .conversion import frame_to_rgb, scale_pil
from .drawing import draw_cluster_ovals, draw_label, draw_marker


def _norm_to_rgb(f):
    f = np.clip(f, 0, 1)
    return (np.stack([f, f, f], axis=-1) * 255).astype(np.uint8)


def render_original(engine, frame_idx, preprocessed=None, max_dim=700):
    if preprocessed is None:
        rgb = frame_to_rgb(engine, frame_idx)
    else:
        rgb = _norm_to_rgb(preprocessed)
    img, _ = scale_pil(rgb, max_dim)
    return img


def render_result(engine, result, frame_idx, last_calc_params,
                  show_clusters, show_numbers, show_endpoints, show_oval,
                  background=None, max_dim=700,
                  color_mode='track',
                  trajectories=None, highlight_track_id=None,
                  show_trajectories=False):
    """Собирает итоговое изображение.

    color_mode       : 'track' | 'cluster'
    trajectories     : dict track_id -> [(frame, cy, cx), ...] или None
    highlight_track_id : int | None
        Если задан — focus-режим: остальные кластеры тусклые, показана
        траектория и подписи только для выделенного трека.
    show_trajectories : bool
        В нормальном режиме (без highlight) — показывать траектории
        всех треков.
    """
    if background is None:
        rgb = frame_to_rgb(engine, frame_idx).copy()
    else:
        rgb = _norm_to_rgb(background).copy()

    labels = result['labels']
    focus = highlight_track_id is not None

    # --- 1. Заливка кластеров ---
    if show_clusters:
        for c in result['clusters']:
            cid = c['id']
            m = (labels == cid)
            if not m.any():
                continue
            if color_mode == 'cluster':
                col_rgb = cluster_color(cid)
            else:
                col_rgb = track_color(c.get('track_id', cid))
            col = np.array(col_rgb, dtype=np.uint8)

            is_selected = (c.get('track_id') == highlight_track_id)
            if focus and not is_selected:
                alpha = 0.15
            elif is_selected:
                alpha = 0.85
            else:
                alpha = 0.75
            rgb[m] = (rgb[m] * (1 - alpha) + col * alpha).astype(np.uint8)

    img, scale = scale_pil(rgb, max_dim)
    draw = ImageDraw.Draw(img)
    font = get_font()

    # --- 2. Траектории ---
    if trajectories:
        if focus:
            pts = trajectories.get(highlight_track_id, [])
            if pts:
                col = (track_color(highlight_track_id)
                       if color_mode == 'track'
                       else cluster_color(highlight_track_id))
                _draw_trajectory(draw, pts, scale, col, frame_idx,
                                 width=3, dots=True)
        elif show_trajectories:
            for tid, pts in trajectories.items():
                col = (track_color(tid) if color_mode == 'track'
                       else cluster_color(tid))
                _draw_trajectory(draw, pts, scale, col, frame_idx,
                                 width=2, dots=False)

    # --- 3. Полуовалы (только вне focus) ---
    if show_oval and not focus:
        for c in result['clusters']:
            if c.get('_reconstructed'):
                continue
            if c.get('matched_by') == 'overlap':
                continue
            draw_cluster_ovals(draw, c, last_calc_params, scale,
                               (0, 170, 255))

    # --- 4. Пунктир для реконструированных ---
    for c in result['clusters']:
        if not c.get('_reconstructed'):
            continue
        if focus and c.get('track_id') != highlight_track_id:
            continue
        poly = c.get('_reconstructed_polyline')
        if not poly or len(poly) < 2:
            continue
        if color_mode == 'cluster':
            col = cluster_color(c['id'])
        else:
            col = track_color(c.get('track_id', c['id']))
        for i in range(len(poly) - 1):
            if i % 2 == 1:
                continue
            y0, x0 = poly[i]
            y1, x1 = poly[i + 1]
            draw.line(
                [(int(x0 * scale), int(y0 * scale)),
                 (int(x1 * scale), int(y1 * scale))],
                fill=col, width=2,
            )

    # --- 5. Номера ---
    if show_numbers:
        for c in result['clusters']:
            if focus and c.get('track_id') != highlight_track_id:
                continue
            tid = c.get('track_id')
            if color_mode == 'cluster':
                text = f"C{c['id']}"
            else:
                text = f"T{tid}" if tid is not None else str(c['id'])
            if c.get('_reconstructed'):
                text = text + "*"
            px = int(c['cx'] * scale)
            py = int(c['cy'] * scale)
            draw_label(draw, font, px, py, text,
                       bg=(0, 0, 0), fg=(255, 255, 255))

    # --- 6. Голова / хвост ---
    if show_endpoints:
        for c in result['clusters']:
            if focus and c.get('track_id') != highlight_track_id:
                continue
            head = c.get('head')
            tail = c.get('tail')
            if head is not None:
                draw_marker(draw, head, scale, (0, 220, 0), 'H')
            if tail is not None:
                draw_marker(draw, tail, scale, (255, 40, 40), 'T')

    return img, scale


# ---------------------------------------------------------------------------
# Траектория
# ---------------------------------------------------------------------------

def _draw_trajectory(draw, points, scale, color, current_frame,
                     width=2, dots=False):
    """Линия через центроиды трека до current_frame включительно."""
    past = [(y, x) for f, y, x in points if f <= current_frame]
    if len(past) < 2:
        return
    for i in range(len(past) - 1):
        y0, x0 = past[i]
        y1, x1 = past[i + 1]
        draw.line(
            [(int(x0 * scale), int(y0 * scale)),
             (int(x1 * scale), int(y1 * scale))],
            fill=color, width=width,
        )
    if dots:
        for y, x in past[:-1]:
            px = int(x * scale)
            py = int(y * scale)
            r = 3
            draw.ellipse([px - r, py - r, px + r, py + r],
                         fill=color, outline=(0, 0, 0))