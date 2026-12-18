"""Параметры обработки."""
from dataclasses import dataclass


@dataclass
class Params:
    brightness_pct: float = 20.00
    cluster_radius: int = 0
    min_cluster_pixels: int = 9
    movement_radius: int = 20