"""Параметры обработки."""
from dataclasses import dataclass


@dataclass
class Params:
    brightness_pct: float = 50.0
    cluster_radius: int = 3
    min_cluster_pixels: int = 20
    movement_radius: int = 20   # размер полуовала движения, px