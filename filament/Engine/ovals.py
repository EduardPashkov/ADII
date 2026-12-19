"""Геометрия полуовалов движения."""
import math


def oval_params(cluster, params):
    """Два полуовала: от tail в сторону от head, и наоборот."""
    head = cluster.get('head')
    tail = cluster.get('tail')
    if head is None or tail is None:
        return []

    hy, hx = head
    ty, tx = tail
    dy = ty - hy
    dx = tx - hx
    length = math.hypot(dy, dx)
    if length < 1e-6:
        return []

    dir_y = dy / length
    dir_x = dx / length
    L = float(params.movement_radius)
    W = L * 0.6

    return [
        {'center': (ty, tx), 'dir': (dir_y, dir_x), 'L': L, 'W': W},
        {'center': (hy, hx), 'dir': (-dir_y, -dir_x), 'L': L, 'W': W},
    ]


def in_oval(py, px, oval):
    """Точка внутри полуовала? (полуовал — половина эллипса вдоль dir)."""
    cy, cx = oval['center']
    dy, dx = oval['dir']
    perp_y, perp_x = -dx, dy
    L, W = oval['L'], oval['W']

    rel_y = py - cy
    rel_x = px - cx
    proj = rel_y * dy + rel_x * dx
    perp = rel_y * perp_y + rel_x * perp_x

    if proj < 0 or proj > L:
        return False
    return (proj / L) ** 2 + (perp / W) ** 2 <= 1.0