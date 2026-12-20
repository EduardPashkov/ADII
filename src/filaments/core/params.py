"""Параметры кластеризации и трекинга."""
from dataclasses import dataclass


@dataclass
class TrackParams:
    # Порог по вероятности U-Net
    threshold: float = 0.5

    # Кластеризация
    cluster_radius: int = 3
    min_cluster_pixels: int = 20

    # Трекинг
    movement_radius: int = 20
    oval_width_ratio: float = 0.6

    # Untangle
    use_untangle: bool = True
    untangle_dilation: int = 2
    untangle_tangent_depth: int = 7

    # --- Временная реконструкция ---
    use_temporal_reconstruction: bool = True
    temporal_max_gap: int = 10
    temporal_min_observations: int = 2
    # --- НОВОЕ ---
    use_temporal_reconnect: bool = True
    reconnect_max_angle_deg: float = 45.0
    use_voronoi_split: bool = True
    reconnect_motion_cos: float = 0.5
    backward_split_max_gap: int = 5