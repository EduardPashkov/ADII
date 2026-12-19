"""Конвертация данных: стек, RGB, масштаб."""
import numpy as np
from PIL import Image


def to_stack(arr):
    """Любое изображение → стек (T, H, W) в сером."""
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
            return arr[..., :3].astype(np.float32).mean(axis=-1)[None, ...]
        return arr
    if arr.ndim == 4:
        if arr.shape[-1] in (3, 4):
            return arr[..., :3].astype(np.float32).mean(axis=-1)
        return arr[..., 0]
    raise ValueError(f"Форма {arr.shape} не поддерживается")


def frame_to_rgb(engine, frame_idx):
    """Кадр из Engine.norm в RGB uint8."""
    f = engine.norm[frame_idx]
    return (np.stack([f, f, f], axis=-1) * 255).astype(np.uint8)


def scale_pil(rgb, max_dim=700):
    """Уменьшает RGB до max_dim по большей стороне. Возвращает (img, scale)."""
    H, W = rgb.shape[:2]
    s = min(1.0, max_dim / max(H, W))
    img = Image.fromarray(rgb)
    if s < 1.0:
        img = img.resize((int(W * s), int(H * s)), Image.NEAREST)
    return img, s