"""Примитивы рисования: овал, подпись, маркер."""
import math
from ..colors import get_font
from ..Engine.ovals import oval_params


def draw_cluster_ovals(draw, cluster, params, scale, color):
    """Нарисовать оба полуовала для кластера (L берётся из params)."""
    for oval in oval_params(cluster, params):
        draw_oval(draw, oval, scale, color)


def draw_oval(draw, oval, scale, color):
    cy, cx = oval['center']
    dy, dx = oval['dir']
    perp_y, perp_x = -dx, dy
    L, W = oval['L'], oval['W']

    n = 30
    pts = []
    for i in range(n + 1):
        theta = -math.pi / 2 + i * math.pi / n
        x_local = L * math.cos(theta)
        y_local = W * math.sin(theta)
        px = cx + x_local * dx + y_local * perp_x
        py = cy + x_local * dy + y_local * perp_y
        pts.append((px * scale, py * scale))

    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=2)
    draw.line([pts[-1], pts[0]], fill=color, width=2)


def draw_label(draw, font, px, py, text, bg, fg):
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(text, font=font)
    draw.rectangle(
        [px - tw / 2 - 3, py - th / 2 - 2,
         px + tw / 2 + 3, py + th / 2 + 2],
        fill=bg,
    )
    draw.text((px - tw / 2, py - th / 2), text, fill=fg, font=font)


def draw_marker(draw, pt_yx, scale, color, label):
    y, x = pt_yx
    py = int(y * scale)
    px = int(x * scale)
    r = 7
    draw.ellipse([px - r, py - r, px + r, py + r],
                 fill=color, outline=(0, 0, 0), width=1)
    font = get_font()
    try:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(label, font=font)
    draw.text((px - tw / 2, py - th / 2), label,
              fill=(255, 255, 255), font=font)