"""Bird's Eye View (BEV) Occupancy & Obstacle Mapping.

Transforms 2D image coordinates and calibrated metric depth Z into camera-centric
3D (X, Z) coordinates, projecting them onto a 2D top-down RGB grid (Bird's Eye
View) with the ego-vehicle at bottom-center.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Cityscapes dynamic obstacle classes (RGB colors):
# 11: person, 12: rider, 13: car, 14: truck, 15: bus, 16: train, 17: motorcycle, 18: bicycle
DYNAMIC_CLASSES = {
    11: ("Person", (220, 20, 60)),       # Crimson
    12: ("Rider", (255, 70, 70)),        # Coral Red
    13: ("Car", (50, 150, 255)),         # Sky Blue
    14: ("Truck", (30, 110, 230)),       # Royal Blue
    15: ("Bus", (0, 180, 220)),          # Cyan
    16: ("Train", (0, 200, 180)),        # Teal
    17: ("Motorcycle", (120, 120, 255)), # Periwinkle
    18: ("Bicycle", (255, 120, 180)),    # Pink
}

ROAD_CLASSES = {0, 1}  # 0: road, 1: sidewalk


def generate_bev_map(
    seg_mask: np.ndarray,
    metric_depth: np.ndarray,
    fx: float | None = None,
    cx: float | None = None,
    max_depth: float = 50.0,
    max_lateral: float = 15.0,
    grid_size: int = 500,
    save_path: str | Path | None = None,
) -> np.ndarray:
    """Generate a high-contrast Bird's Eye View (BEV) radar map.

    Args:
        seg_mask: (H, W) semantic segmentation class IDs (0..18).
        metric_depth: (H, W) calibrated metric depth in meters.
        fx: Focal length in pixels (defaults to ``max(w, h) * 0.6``).
        cx: Principal point horizontal offset (defaults to ``w / 2.0``).
        max_depth: Maximum forward distance to display (meters, default 50m).
        max_lateral: Maximum lateral distance left/right (meters, default ±15m).
        grid_size: Pixel dimension of the square output BEV map.
        save_path: Optional path to save the BEV image.

    Returns:
        RGB numpy image of size (grid_size, grid_size, 3).
    """
    h, w = seg_mask.shape
    if cx is None:
        cx = w / 2.0
    if fx is None:
        fx = max(w, h) * 0.6

    u_coords = np.arange(w)
    v_coords = np.arange(h)
    u_grid, _ = np.meshgrid(u_coords, v_coords)

    # Valid depth mask
    valid = (metric_depth > 0.5) & (metric_depth <= max_depth) & np.isfinite(metric_depth)

    # 3D Back-projection: X = (u - cx) * Z / fx, Z = metric_depth
    z_pts = metric_depth[valid]
    x_pts = (u_grid[valid] - cx) * z_pts / fx
    cls_pts = seg_mask[valid]

    # Initialize dark radar-style RGB canvas (H, W, 3)
    bev_canvas = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
    bev_canvas[:] = (18, 22, 28)  # Deep dark navy background

    # Top-down view: Ego car is at (grid_size // 2, grid_size - 40)
    ego_col = grid_size // 2
    ego_row = grid_size - 40

    def world_to_grid(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols = ego_col + (x / max_lateral) * (grid_size // 2)
        rows = ego_row - (z / max_depth) * (ego_row - 40)
        return cols.astype(np.int32), rows.astype(np.int32)

    # 1. Draw Distance Radar Rings & Range Labels
    for dist in range(10, int(max_depth), 10):
        radius = int((dist / max_depth) * (ego_row - 40))
        if radius <= 0:
            continue
        cv2.circle(bev_canvas, (ego_col, ego_row), radius, (40, 50, 60), 1, cv2.LINE_AA)
        r = ego_row - radius
        cv2.putText(
            bev_canvas,
            f"{dist}m",
            (ego_col + 6, r - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (100, 120, 140),
            1,
            cv2.LINE_AA,
        )

    # 2. Draw Safety Corridor / Driving Lane Lines (±1.5m) in Amber RGB
    corridor_color = (255, 165, 0)
    for lat_offset in (-1.5, 1.5):
        c_bottom, r_bottom = world_to_grid(np.array([lat_offset]), np.array([0.0]))
        c_top, r_top = world_to_grid(np.array([lat_offset]), np.array([max_depth]))
        cv2.line(
            bev_canvas,
            (int(c_bottom[0]), int(r_bottom[0])),
            (int(c_top[0]), int(r_top[0])),
            corridor_color,
            1,
            cv2.LINE_AA,
        )

    # 3. Plot Road Points (deterministic subsampling for speed and clarity)
    road_mask = np.isin(cls_pts, list(ROAD_CLASSES))
    if np.any(road_mask):
        road_indices = np.where(road_mask)[0]
        rng = np.random.default_rng(42)
        sub = rng.choice(road_indices, size=min(15000, road_indices.size), replace=False)
        r_cols, r_rows = world_to_grid(x_pts[sub], z_pts[sub])
        valid_grid = (r_cols >= 0) & (r_cols < grid_size) & (r_rows >= 0) & (r_rows < grid_size)
        bev_canvas[r_rows[valid_grid], r_cols[valid_grid]] = (60, 85, 65)  # Muted green road surface

    # 4. Plot Dynamic Obstacles (Vehicles, Pedestrians, Cyclists)
    for cls_id, (_, color_rgb) in DYNAMIC_CLASSES.items():
        obs_mask = cls_pts == cls_id
        if not np.any(obs_mask):
            continue

        o_cols, o_rows = world_to_grid(x_pts[obs_mask], z_pts[obs_mask])
        valid_obs = (o_cols >= 0) & (o_cols < grid_size) & (o_rows >= 0) & (o_rows < grid_size)
        o_cols = o_cols[valid_obs]
        o_rows = o_rows[valid_obs]

        for c, r in zip(o_cols[::2], o_rows[::2]):
            cv2.circle(bev_canvas, (int(c), int(r)), 3, color_rgb, -1, cv2.LINE_AA)

    # 5. Draw Ego Vehicle (Bottom Center)
    car_w, car_l = 18, 28
    car_top_left = (ego_col - car_w // 2, ego_row - car_l // 2)
    car_bottom_right = (ego_col + car_w // 2, ego_row + car_l // 2)
    cv2.rectangle(bev_canvas, car_top_left, car_bottom_right, (255, 220, 0), -1, cv2.LINE_AA)
    cv2.rectangle(bev_canvas, car_top_left, car_bottom_right, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        bev_canvas, "EGO", (ego_col - 12, ego_row + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA
    )

    # 6. Header / Legend Overlay
    cv2.putText(
        bev_canvas,
        "BIRD'S EYE VIEW (BEV) MAP",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        bev_canvas,
        "Top-Down Occupancy & Safety Corridor",
        (15, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    # Legend at bottom left (RGB colors matching markers above)
    cv2.circle(bev_canvas, (20, grid_size - 40), 4, (50, 150, 255), -1)
    cv2.putText(
        bev_canvas, "Car / Vehicle", (32, grid_size - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1
    )

    cv2.circle(bev_canvas, (20, grid_size - 22), 4, (220, 20, 60), -1)
    cv2.putText(
        bev_canvas, "Pedestrian / Rider", (32, grid_size - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1
    )

    cv2.line(bev_canvas, (145, grid_size - 30), (165, grid_size - 30), corridor_color, 2)
    cv2.putText(
        bev_canvas, "Safety Corridor", (170, grid_size - 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1
    )

    if save_path:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), cv2.cvtColor(bev_canvas, cv2.COLOR_RGB2BGR))

    return bev_canvas
