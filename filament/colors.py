"""Цвета и шрифт для отрисовки кластеров."""


def _hsv_to_rgb(h, s, v):
    i = int(h * 6)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i %= 6
    if i == 0: return (v, t, p)
    if i == 1: return (q, v, p)
    if i == 2: return (p, v, t)
    if i == 3: return (p, q, v)
    if i == 4: return (t, p, v)
    return (v, p, q)


def cluster_color(cid):
    """Уникальный цвет на кластер (hue по золотому сечению)."""
    hue = (cid * 0.618033988749895) % 1.0
    r, g, b = _hsv_to_rgb(hue, 0.85, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def get_font():
    """Шрифт для номеров кластеров."""
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 12)
    except Exception:
        try:
            return ImageFont.truetype("Arial.ttf", 12)
        except Exception:
            return ImageFont.load_default()