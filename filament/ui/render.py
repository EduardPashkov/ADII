"""Сборка финальной картинки."""
import numpy as np
from PIL import ImageDraw

from ..colors import cluster_color, get_font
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
                  background=None, max_dim=700):
    """background: None → оригинал; иначе — обработанный кадр (float [0,1])."""
    if background is None:
        rgb = frame_to_rgb(engine, frame_idx).copy()
    else:
        rgb = _norm_to_rgb(background)

    labels = result['labels']

    if show_clusters:
        alpha = 0.6
        for c in result['clusters']:
            cid = c['id']
            m = labels == cid
            if not m.any():
                continue
            col = np.array(cluster_color(cid), dtype=np.uint8)
            rgb[m] = (rgb[m] * (1 - alpha) + col * alpha).astype(np.uint8)

    img, scale = scale_pil(rgb, max_dim)
    draw = ImageDraw.Draw(img)
    font = get_font()

    if show_oval:
        for c in result['clusters']:
            if c.get('_stationary', False):
                continue
            draw_cluster_ovals(draw, c, last_calc_params, scale, (0, 170, 255))

    if show_numbers:
        for c in result['clusters']:
            tid = c.get('track_id')
            text = f"T{tid}" if tid is not None else str(c['id'])
            px = int(c['cx'] * scale)
            py = int(c['cy'] * scale)
            draw_label(draw, font, px, py, text,
                       bg=(0, 0, 0), fg=(255, 255, 255))

    if show_endpoints:
        for c in result['clusters']:
            head = c.get('head')
            tail = c.get('tail')
            if head is not None:
                draw_marker(draw, head, scale, (0, 220, 0), 'H')
            if tail is not None:
                draw_marker(draw, tail, scale, (255, 40, 40), 'T')

    return img, scale