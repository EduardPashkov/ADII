"""Параметры обработки: три."""
from dataclasses import dataclass


@dataclass
class Params:
    brightness_pct: float = 20.0   # порог яркости, % от максимума
    cluster_radius: int = 2        # радиус объединения пикселей, px
    min_cluster_pixels: int = 15   # минимум пикселей в кластере