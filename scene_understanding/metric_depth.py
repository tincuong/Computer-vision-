"""Metric Depth Calibration module.

Converts relative inverse depth from MiDaS into calibrated metric depth in meters
using ground-plane geometry and road-surface distance calibration.
"""

from __future__ import annotations

import numpy as np


class MetricDepthCalibrator:
    """Calibrates relative inverse depth to metric distance in meters.
    
    Standard automotive setup:
    - Camera height above ground: ~1.5 meters
    - Forward road region immediately in front of vehicle has known typical distance.
    """

    def __init__(
        self,
        camera_height_m: float = 1.5,
        default_scale: float = 85.0,
        min_depth_m: float = 1.0,
        max_depth_m: float = 80.0,
    ) -> None:
        self.camera_height_m = camera_height_m
        self.default_scale = default_scale
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

    def calibrate_scale(self, depth_inv: np.ndarray, seg_mask: np.ndarray) -> float:
        """Estimate the metric scaling factor from the near road surface."""
        if hasattr(depth_inv, "detach"):
            depth_inv = depth_inv.detach().cpu().numpy()
        if hasattr(seg_mask, "detach"):
            seg_mask = seg_mask.detach().cpu().numpy()

        depth_inv = np.asarray(depth_inv, dtype=np.float32)
        seg_mask = np.asarray(seg_mask, dtype=np.int64)

        h, w = depth_inv.shape
        # Focus on the lower-center road region (closest ground in front of the vehicle)
        road_mask = (seg_mask == 0)  # Class 0: road
        near_roi = np.zeros_like(road_mask, dtype=bool)
        near_roi[int(h * 0.75):, int(w * 0.25):int(w * 0.75)] = True
        sample_mask = road_mask & near_roi & np.isfinite(depth_inv)

        if int(np.sum(sample_mask)) > 100:
            median_near_inv = float(np.median(depth_inv[sample_mask]))
            # Distance to ground at 75-100% vertical FOV with 1.5m camera height is ~3.5 - 5.5m
            expected_near_dist_m = 4.5
            if median_near_inv > 0:
                scale = median_near_inv * expected_near_dist_m
                # Keep scale within realistic automotive bounds
                return float(np.clip(scale, 40.0, 150.0))

        return self.default_scale

    def to_metric_depth(
        self, depth_inv: np.ndarray, seg_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Convert relative inverse depth map to metric depth in meters [H, W]."""
        if hasattr(depth_inv, "detach"):
            depth_inv = depth_inv.detach().cpu().numpy()
        depth_inv = np.asarray(depth_inv, dtype=np.float32)

        if seg_mask is not None:
            scale = self.calibrate_scale(depth_inv, seg_mask)
        else:
            scale = self.default_scale

        valid = np.isfinite(depth_inv) & (depth_inv > 1e-4)
        depth_m = np.full_like(depth_inv, self.max_depth_m, dtype=np.float32)
        depth_m[valid] = scale / depth_inv[valid]
        return np.clip(depth_m, self.min_depth_m, self.max_depth_m)

    def compute_object_metric_distances(
        self, depth_m: np.ndarray, seg_mask: np.ndarray, class_ids: list[int] | tuple[int, ...]
    ) -> dict[int, dict[str, float]]:
        """Compute metric distance statistics for each detected object class."""
        if hasattr(depth_m, "detach"):
            depth_m = depth_m.detach().cpu().numpy()
        if hasattr(seg_mask, "detach"):
            seg_mask = seg_mask.detach().cpu().numpy()
        depth_m = np.asarray(depth_m, dtype=np.float32)
        seg_mask = np.asarray(seg_mask, dtype=np.int64)

        results = {}
        for cid in class_ids:
            mask = (seg_mask == cid) & np.isfinite(depth_m)
            if np.any(mask):
                vals = depth_m[mask]
                results[cid] = {
                    "min_distance_m": float(np.min(vals)),
                    "mean_distance_m": float(np.mean(vals)),
                    "median_distance_m": float(np.median(vals)),
                    "p25_distance_m": float(np.percentile(vals, 25)),
                }
        return results
