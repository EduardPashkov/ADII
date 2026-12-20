"""Шрифт для подписей (PIL)."""


def get_font():
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 12)
    except Exception:
        try:
            return ImageFont.truetype("Arial.ttf", 12)
        except Exception:
            return ImageFont.load_default()