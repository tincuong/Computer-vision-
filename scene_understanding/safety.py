"""Collision Warning & Driving Decision Recommendation Module.

Defines the ego-vehicle safety corridor, detects imminent collision risks in meters,
and issues structured autonomous driving recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import cv2
import numpy as np

from scene_understanding.fusion import CITYSCAPES_TRAINID_NAMES

# ROI dynamic obstacle classes
DYNAMIC_OBJECT_CLASSES = (11, 12, 13, 14, 15, 16, 17, 18)  # person, rider, car, truck, bus, train, motorcycle, bicycle
# All non-drivable classes that can physically obstruct the corridor (structures, obstacles, traffic)
ALL_OBSTACLE_CLASSES = tuple(range(2, 19))


@dataclass
class ObstacleAlert:
    class_id: int
    class_name: str
    distance_m: float
    in_corridor: bool
    risk_level: str  # "CRITICAL", "WARNING", "SAFE"
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class SafetyAssessment:
    decision: str  # "EMERGENCY_BRAKE", "SLOW_DOWN", "PREPARE_LANE_CHANGE", "MAINTAIN_SPEED"
    collision_risk: str  # "HIGH", "MODERATE", "LOW"
    closest_distance_m: float
    corridor_clearance_pct: float
    obstacles: list[ObstacleAlert]
    reasoning: str


class SafetyAnalyzer:
    """Analyzes forward safety corridor and determines driving decisions."""

    def __init__(
        self,
        critical_dist_m: float = 6.0,
        warning_dist_m: float = 16.0,
        corridor_width_ratio: float = 0.36,
    ) -> None:
        self.critical_dist_m = critical_dist_m
        self.warning_dist_m = warning_dist_m
        self.corridor_width_ratio = corridor_width_ratio

    def get_corridor_mask(self, height: int, width: int) -> np.ndarray:
        """Create trapezoidal forward trajectory corridor in front of the vehicle."""
        mask = np.zeros((height, width), dtype=np.uint8)
        cx = width / 2.0
        w_bot = width * self.corridor_width_ratio
        w_top = w_bot * 0.45
        y_bot = float(height)
        y_top = float(height) * 0.45

        pts = np.array([
            [cx - w_top / 2.0, y_top],
            [cx + w_top / 2.0, y_top],
            [cx + w_bot / 2.0, y_bot],
            [cx - w_bot / 2.0, y_bot],
        ], dtype=np.int32)

        cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)

    def assess_scene(
        self,
        seg_mask: np.ndarray,
        depth_m: np.ndarray,
        roi_classes: Sequence[int] = ALL_OBSTACLE_CLASSES,
    ) -> SafetyAssessment:
        h, w = seg_mask.shape
        total_pixels = h * w
        corridor_mask = self.get_corridor_mask(h, w)
        obstacles: list[ObstacleAlert] = []

        closest_critical = float("inf")
        closest_warning = float("inf")
        closest_any = float("inf")

        for cid in roi_classes:
            obj_mask = (seg_mask == cid)
            if not np.any(obj_mask):
                continue

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                obj_mask.astype(np.uint8), connectivity=8
            )

            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                min_a = 200 if cid in DYNAMIC_OBJECT_CLASSES else 2500
                if area < min_a or area > 0.35 * total_pixels:
                    continue

                comp_mask = (labels == i)
                in_corr = bool(np.any(comp_mask & corridor_mask))
                obj_depths = depth_m[comp_mask]
                min_d = float(np.percentile(obj_depths, 10))  # 10th percentile for closest point

                # For static structures (buildings, walls, fences, poles), only alert if they are IN THE CORRIDOR
                # or dangerously close in the forward path (<= warning_dist_m)
                if cid not in DYNAMIC_OBJECT_CLASSES and not in_corr and min_d > self.warning_dist_m:
                    continue

                closest_any = min(closest_any, min_d)

                if in_corr:
                    if min_d <= self.critical_dist_m:
                        risk = "CRITICAL"
                        closest_critical = min(closest_critical, min_d)
                    elif min_d <= self.warning_dist_m:
                        risk = "WARNING"
                        closest_warning = min(closest_warning, min_d)
                    else:
                        risk = "SAFE"
                else:
                    risk = "WARNING" if min_d <= self.critical_dist_m else "SAFE"

                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                bw = stats[i, cv2.CC_STAT_WIDTH]
                bh = stats[i, cv2.CC_STAT_HEIGHT]

                class_name = CITYSCAPES_TRAINID_NAMES.get(cid, f"Class {cid}")
                if cid in (2, 3) and min_d <= 15.0:
                    class_name = "Vehicle / Obstacle"

                obstacles.append(
                    ObstacleAlert(
                        class_id=cid,
                        class_name=class_name,
                        distance_m=round(min_d, 1),
                        in_corridor=bool(in_corr),
                        risk_level=risk,
                        bbox=(x, y, x + bw, y + bh),
                    )
                )

        # Sort obstacles by distance
        obstacles.sort(key=lambda o: o.distance_m)

        # Corridor clearance calculation (any non-drivable pixel inside corridor)
        # Ground classes: 0: road, 1: sidewalk
        corridor_pixels = np.sum(corridor_mask)
        blocked_pixels = np.sum(corridor_mask & ~np.isin(seg_mask, [0, 1]))
        clearance_pct = max(0.0, 100.0 * (1.0 - (blocked_pixels / max(corridor_pixels, 1))))

        # Decision Logic
        if closest_critical < float("inf"):
            decision = "EMERGENCY_BRAKE"
            collision_risk = "HIGH"
            reasoning = (
                f"Phát hiện vật cản nguy hiểm trực tiếp trong hành lang di chuyển ở cự ly {closest_critical:.1f}m. "
                f"Yêu cầu kích hoạt phanh khẩn cấp để tránh va chạm."
            )
        elif closest_warning < float("inf"):
            decision = "SLOW_DOWN"
            collision_risk = "MODERATE"
            reasoning = (
                f"Có phương tiện/người đi bộ đang tiếp cận hành lang di chuyển ở khoảng cách {closest_warning:.1f}m. "
                f"Khuyến nghị giảm tốc độ và duy trì khoảng cách an toàn."
            )
        elif closest_any <= self.critical_dist_m:
            decision = "SLOW_DOWN"
            collision_risk = "MODERATE"
            reasoning = (
                f"Có phương tiện/chướng ngại vật ở làn sát bên cạnh đang ở cự ly gần ({closest_any:.1f}m). "
                f"Khuyến nghị giảm tốc độ và chú ý quan sát."
            )
        elif clearance_pct < 65.0:
            decision = "PREPARE_LANE_CHANGE"
            collision_risk = "MODERATE"
            reasoning = (
                f"Hành lang di chuyển phía trước bị thu hẹp đáng kể ({clearance_pct:.1f}% thông thoáng). "
                f"Khuyến nghị quan sát và chuẩn bị chuyển làn đường thông thoáng hơn."
            )
        else:
            decision = "MAINTAIN_SPEED"
            collision_risk = "LOW"
            reasoning = (
                f"Hành lang di chuyển thông thoáng ({clearance_pct:.1f}%). "
                f"Không phát hiện nguy cơ va chạm cự ly gần. Duy trì tốc độ ổn định."
            )

        return SafetyAssessment(
            decision=decision,
            collision_risk=collision_risk,
            closest_distance_m=round(closest_any if closest_any < float("inf") else 80.0, 1),
            corridor_clearance_pct=round(clearance_pct, 1),
            obstacles=obstacles,
            reasoning=reasoning,
        )

    def render_collision_alert_image(
        self,
        rgb_image: np.ndarray,
        assessment: SafetyAssessment,
        seg_mask: np.ndarray,
    ) -> np.ndarray:
        """Render annotated collision-alert image with corridor and bounding tags."""
        h, w = rgb_image.shape[:2]
        canvas = rgb_image.copy()
        corridor_mask = self.get_corridor_mask(h, w)

        # Draw safety corridor overlay (RGB color space)
        overlay = canvas.copy()
        if assessment.collision_risk == "HIGH":
            corr_color = (220, 30, 30)  # Red
        elif assessment.collision_risk == "MODERATE":
            corr_color = (255, 165, 0)  # Amber / Orange
        else:
            corr_color = (30, 200, 80)  # Green

        overlay[corridor_mask] = cv2.addWeighted(
            canvas[corridor_mask], 0.65, np.full_like(canvas[corridor_mask], corr_color), 0.35, 0
        )
        canvas = overlay

        # Draw corridor boundary lines
        contours, _ = cv2.findContours(corridor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, corr_color, 2)

        # Draw bounding boxes and distance tags for top obstacles
        for obs in assessment.obstacles[:6]:
            x1, y1, x2, y2 = obs.bbox
            if obs.risk_level == "CRITICAL":
                color = (240, 20, 20)  # Red
                tag = f"{obs.class_name}: {obs.distance_m}m [DANGER]"
            elif obs.risk_level == "WARNING":
                color = (255, 150, 0)  # Orange
                tag = f"{obs.class_name}: {obs.distance_m}m [CAUTION]"
            else:
                color = (30, 200, 60)  # Green
                tag = f"{obs.class_name}: {obs.distance_m}m"

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            # Label banner
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
            cv2.putText(
                canvas, tag, (x1 + 2, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

        # Top Executive Banner
        banner_h = 55
        cv2.rectangle(canvas, (0, 0), (w, banner_h), (20, 20, 20), -1)

        decision_text = f"DECISION: {assessment.decision} | RISK: {assessment.collision_risk}"
        if assessment.decision == "EMERGENCY_BRAKE":
            badge_color = (230, 40, 40)
        elif assessment.decision in ("SLOW_DOWN", "PREPARE_LANE_CHANGE"):
            badge_color = (255, 165, 0)
        else:
            badge_color = (40, 210, 80)

        cv2.putText(
            canvas, decision_text, (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, badge_color, 2
        )

        clear_text = f"Clearance: {assessment.corridor_clearance_pct}% | Closest: {assessment.closest_distance_m}m"
        cv2.putText(
            canvas, clear_text, (w - 380, 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2
        )

        return canvas
