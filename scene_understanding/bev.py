"""Bird's Eye View (BEV) Occupancy & Obstacle Mapping.

Transforms 2D image coordinates and metric depth Z into camera-centric 3D (X, Z) coordinates,
projecting them onto a 2D top-down grid (Bird's Eye View) with ego-vehicle at bottom-center.
"""

from __future__ import annotations

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cityscapes dynamic obstacle classes:
# 11: person, 12: rider, 13: car, 14: truck, 15: bus, 16: train, 17: motorcycle, 18: bicycle
DYNAMIC_CLASSES = {
    11: ("Person", (220, 20, 60)),       # Crimson
    12: ("Rider", (255, 0, 0)),          # Red
    13: ("Car", (0, 0, 142)),            # Dark Blue
    14: ("Truck", (0, 0, 70)),           # Navy
    15: ("Bus", (0, 60, 100)),           # Dark Cyan
    16: ("Train", (0, 80, 100)),
    17: ("Motorcycle", (0, 0, 230)),
    18: ("Bicycle", (119, 11, 32)),
}

ROAD_CLASSES = {0, 1}  # 0: road, 1: sidewalk


def generate_bev_map(
    seg_mask: np.ndarray,
    metric_depth: np.ndarray,
    fx: float = 721.5,
    cx: float = 600.0,
    max_depth: float = 50.0,
    max_lateral: float = 15.0,
    grid_size: int = 500,
    save_path: str | None = None,
) -> np.ndarray:
    """Generate a high-contrast Bird's Eye View (BEV) radar map.

    Args:
        seg_mask: (H, W) semantic segmentation class IDs (0..18).
        metric_depth: (H, W) calibrated metric depth in meters.
        fx: Focal length in pixels.
        cx: Principal point horizontal offset.
        max_depth: Maximum forward distance to display (meters, default 50m).
        max_lateral: Maximum lateral distance left/right (meters, default ±15m).
        grid_size: Pixel dimension of the square output BEV map.
        save_path: Optional path to save the BEV image.

    Returns:
        RGB numpy image of size (grid_size, grid_size, 3).
    """
    h, w = seg_mask.shape
    u_coords = np.arange(w)
    v_coords = np.arange(h)
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)

    # Valid depth mask
    valid = (metric_depth > 0.5) & (metric_depth <= max_depth) & np.isfinite(metric_depth)

    # 3D Back-projection: X = (u - cx) * Z / fx, Z = metric_depth
    z_pts = metric_depth[valid]
    x_pts = (u_grid[valid] - cx) * z_pts / fx
    cls_pts = seg_mask[valid]

    # Initialize dark radar-style canvas (H, W, 3)
    bev_canvas = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
    bev_canvas[:] = (18, 22, 28)  # Deep dark navy background

    # Helper coordinate conversion:
    # Top-down view: Ego car is at (grid_size // 2, grid_size - 40)
    # Z goes upwards (towards row 0)
    # X goes rightwards (towards col grid_size)
    ego_col = grid_size // 2
    ego_row = grid_size - 40

    def world_to_grid(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols = ego_col + (x / max_lateral) * (grid_size // 2)
        rows = ego_row - (z / max_depth) * (ego_row - 40)
        return cols.astype(np.int32), rows.astype(np.int32)

    # 1. Draw Distance Radar Rings & Range Labels
    cv2.circle(bev_canvas, (ego_col, ego_row), int((10.0 / max_depth) * (ego_row - 40)), (40, 50, 60), 1, cv2.LINE_AA)
    cv2.circle(bev_canvas, (ego_col, ego_row), int((20.0 / max_depth) * (ego_row - 40)), (40, 50, 60), 1, cv2.LINE_AA)
    cv2.circle(bev_canvas, (ego_col, ego_row), int((30.0 / max_depth) * (ego_row - 40)), (40, 50, 60), 1, cv2.LINE_AA)
    cv2.circle(bev_canvas, (ego_col, ego_row), int((40.0 / max_depth) * (ego_row - 40)), (40, 50, 60), 1, cv2.LINE_AA)

    # Distance labels
    for dist in [10, 20, 30, 40]:
        r = ego_row - int((dist / max_depth) * (ego_row - 40))
        cv2.putText(bev_canvas, f"{dist}m", (ego_col + 6, r - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 120, 140), 1, cv2.LINE_AA)

    # 2. Draw Safety Corridor / Driving Lane Lines (±1.5m, ±3.5m)
    for lat_offset, color, thickness in [(-1.5, (0, 165, 255), 1), (1.5, (0, 165, 255), 1)]:
        c_bottom, r_bottom = world_to_grid(np.array([lat_offset]), np.array([0.0]))
        c_top, r_top = world_to_grid(np.array([lat_offset]), np.array([max_depth]))
        cv2.line(bev_canvas, (int(c_bottom[0]), int(r_bottom[0])), (int(c_top[0]), int(r_top[0])), color, thickness, cv2.LINE_AA)

    # 3. Plot Road Points (subsampled for speed and smooth look)
    road_mask = np.isin(cls_pts, list(ROAD_CLASSES))
    if np.any(road_mask):
        sub = np.random.choice(np.where(road_mask)[0], size=min(15000, np.sum(road_mask)), replace=False)
        r_cols, r_rows = world_to_grid(x_pts[sub], z_pts[sub])
        valid_grid = (r_cols >= 0) & (r_cols < grid_size) & (r_rows >= 0) & (r_rows < grid_size)
        bev_canvas[r_rows[valid_grid], r_cols[valid_grid]] = (60, 80, 60)  # Muted green road surface

    # 4. Plot Dynamic Obstacles (Vehicles, Pedestrians, Cyclists)
    for cls_id, (cls_name, color_bgr) in DYNAMIC_CLASSES.items():
        obs_mask = (cls_pts == cls_id)
        if not np.any(obs_mask):
            continue

        o_cols, o_rows = world_to_grid(x_pts[obs_mask], z_pts[obs_mask])
        valid_obs = (o_cols >= 0) & (o_cols < grid_size) & (o_rows >= 0) & (o_rows < grid_size)
        o_cols = o_cols[valid_obs]
        o_rows = o_rows[valid_obs]

        # Draw obstacles as dilated/thickened points for visual clarity
        for c, r in zip(o_cols[::2], o_rows[::2]):
            cv2.circle(bev_canvas, (c, r), 3, color_bgr, -1, cv2.LINE_AA)

    # 5. Draw Ego Vehicle (Bottom Center)
    car_w, car_l = 18, 28
    car_top_left = (ego_col - car_w // 2, ego_row - car_l // 2)
    car_bottom_right = (ego_col + car_w // 2, ego_row + car_l // 2)
    cv2.rectangle(bev_canvas, car_top_left, car_bottom_right, (0, 230, 255), -1, cv2.LINE_AA)  # Yellow-cyan car
    cv2.rectangle(bev_canvas, car_top_left, car_bottom_right, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bev_canvas, "EGO", (ego_col - 12, ego_row + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

    # 6. Header / Legend Overlay
    cv2.putText(bev_canvas, "BIRD'S EYE VIEW (BEV) MAP", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bev_canvas, "Top-Down Occupancy & Safety Corridor", (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

    # Legend at bottom left
    cv2.circle(bev_canvas, (20, grid_size - 40), 4, (0, 0, 220), -1)
    cv2.putText(bev_canvas, "Car / Vehicle", (32, grid_size - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    cv2.circle(bev_canvas, (20, grid_size - 22), 4, (220, 20, 60), -1)
    cv2.putText(bev_canvas, "Pedestrian / Rider", (32, grid_size - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    cv2.line(bev_canvas, (130, grid_size - 30), (150, grid_size - 30), (0, 165, 255), 2)
    cv2.putText(bev_canvas, "Safety Corridor", (155, grid_size - 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    if save_path:
        cv2.imwrite(str(save_path), bev_canvas)

    return bev_canvas
