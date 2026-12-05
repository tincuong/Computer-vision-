"""Offline tests for the ADAS demo extensions, Gradio UI, and CLI single-image flow.

All tests run completely offline on CPU using synthetic images/masks and mocked
predictors (never downloads weights or requires CUDA).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

import app as web_app
import main as cli_main
from evaluation.difficulty_analysis import compute_difficulty
from scene_understanding.analyzer import analyze_fusion
from scene_understanding.bev import generate_bev_map
from scene_understanding.fusion import fuse
from scene_understanding.metric_depth import MetricDepthCalibrator
from scene_understanding.pdf_report import generate_safety_pdf_report
from scene_understanding.safety import SafetyAnalyzer
from utils.config import get


class _StubSegPredictor:
    def __init__(self, road_bottom: bool = True, with_confidence: bool = True):
        self.road_bottom = road_bottom
        self.with_confidence = with_confidence
        self.calls = 0
        self.inputs: list[np.ndarray] = []

    def predict(self, image, return_confidence: bool = False):
        self.calls += 1
        self.inputs.append(image)
        h, w = image.shape[:2]
        if self.road_bottom:
            seg = np.full((h, w), 10, dtype=np.int64)  # sky
            seg[int(h * 0.65) :, :] = 0  # road
            seg[int(h * 0.45) : int(h * 0.75), int(w * 0.35) : int(w * 0.65)] = 13  # car
            seg[int(h * 0.4) : int(h * 0.7), int(w * 0.1) : int(w * 0.2)] = 11  # person
        else:
            seg = np.full((h, w), 2, dtype=np.int64)  # building only -> OOD
        tensor = torch.from_numpy(seg)
        if return_confidence and self.with_confidence:
            conf = torch.full((h, w), 0.85, dtype=torch.float32)
            return tensor, conf
        return tensor


class _StubDepthPredictor:
    def __init__(self):
        self.calls = 0
        self.inputs: list[np.ndarray] = []

    def predict(self, image):
        self.calls += 1
        self.inputs.append(image)
        h, w = image.shape[:2]
        yy = np.arange(h, dtype=np.float32)[:, None]
        depth = np.broadcast_to(1.0 + (yy / max(h - 1, 1)) * 30.0, (h, w)).copy()
        return torch.from_numpy(depth)


# --------------------------------------------------------------------------- #
#  1. MetricDepthCalibrator
# --------------------------------------------------------------------------- #

class TestMetricDepthCalibrator:
    def test_calibrate_scale_uses_near_road_pixels(self):
        h, w = 100, 200
        seg = np.zeros((h, w), dtype=np.int64)  # road everywhere
        depth_inv = np.full((h, w), 20.0, dtype=np.float32)
        cal = MetricDepthCalibrator()
        scale = cal.calibrate_scale(depth_inv, seg)
        # median_near_inv (20.0) * expected_near_dist_m (4.5) = 90.0
        assert scale == pytest.approx(90.0)

    def test_calibrate_scale_falls_back_to_default_without_road(self):
        h, w = 100, 200
        seg = np.full((h, w), 2, dtype=np.int64)  # building only
        depth_inv = np.full((h, w), 20.0, dtype=np.float32)
        cal = MetricDepthCalibrator(default_scale=85.0)
        assert cal.calibrate_scale(depth_inv, seg) == pytest.approx(85.0)

    def test_to_metric_depth_clips_to_bounds(self):
        seg = np.full((40, 80), 2, dtype=np.int64)
        depth_inv = np.array([[1e6, 0.01]] * 40, dtype=np.float32)
        depth_inv = np.broadcast_to(depth_inv[:, :2], (40, 2)).copy()
        seg = np.full((40, 2), 2, dtype=np.int64)
        cal = MetricDepthCalibrator(min_depth_m=1.5, max_depth_m=60.0)
        metric = cal.to_metric_depth(depth_inv, seg)
        assert metric.min() >= 1.5
        assert metric.max() <= 60.0

    def test_compute_object_metric_distances(self):
        seg = np.zeros((20, 20), dtype=np.int64)
        seg[5:15, 5:15] = 13  # car
        depth_m = np.full((20, 20), 25.0, dtype=np.float32)
        depth_m[5:15, 5:15] = 12.0
        cal = MetricDepthCalibrator()
        stats = cal.compute_object_metric_distances(depth_m, seg, [11, 13])
        assert 13 in stats
        assert 11 not in stats
        assert stats[13]["min_distance_m"] == pytest.approx(12.0)
        assert stats[13]["median_distance_m"] == pytest.approx(12.0)


# --------------------------------------------------------------------------- #
#  2. SafetyAnalyzer
# --------------------------------------------------------------------------- #

class TestSafetyAnalyzer:
    def test_corridor_mask_shape_and_dtype(self):
        analyzer = SafetyAnalyzer()
        mask = analyzer.get_corridor_mask(120, 240)
        assert mask.shape == (120, 240)
        assert mask.dtype == bool
        assert mask[-1, 120]
        assert not mask[0, 120]

    def test_emergency_brake_for_close_corridor_car(self):
        h, w = 200, 400
        seg = np.zeros((h, w), dtype=np.int64)
        seg[110:190, 150:250] = 13  # car directly in corridor (>200 px)
        depth_m = np.full((h, w), 30.0, dtype=np.float32)
        depth_m[110:190, 150:250] = 4.0

        analyzer = SafetyAnalyzer(critical_dist_m=6.0, warning_dist_m=16.0)
        assessment = analyzer.assess_scene(seg, depth_m)
        assert assessment.decision == "EMERGENCY_BRAKE"
        assert assessment.collision_risk == "HIGH"
        assert assessment.closest_distance_m == pytest.approx(4.0)

    def test_slow_down_for_warning_distance_obstacle(self):
        h, w = 200, 400
        seg = np.zeros((h, w), dtype=np.int64)
        seg[110:160, 170:230] = 13  # car in corridor
        depth_m = np.full((h, w), 40.0, dtype=np.float32)
        depth_m[110:160, 170:230] = 11.5

        analyzer = SafetyAnalyzer(critical_dist_m=6.0, warning_dist_m=16.0)
        assessment = analyzer.assess_scene(seg, depth_m)
        assert assessment.decision == "SLOW_DOWN"
        assert assessment.collision_risk == "MODERATE"

    def test_maintain_speed_on_clear_road(self):
        h, w = 200, 400
        seg = np.zeros((h, w), dtype=np.int64)
        depth_m = np.full((h, w), 45.0, dtype=np.float32)

        analyzer = SafetyAnalyzer()
        assessment = analyzer.assess_scene(seg, depth_m)
        assert assessment.decision == "MAINTAIN_SPEED"
        assert assessment.collision_risk == "LOW"

    def test_render_collision_alert_image_preserves_shape(self):
        h, w = 120, 240
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        seg = np.zeros((h, w), dtype=np.int64)
        seg[60:110, 90:150] = 13
        depth_m = np.full((h, w), 10.0, dtype=np.float32)
        analyzer = SafetyAnalyzer()
        assessment = analyzer.assess_scene(seg, depth_m)
        alert_img = analyzer.render_collision_alert_image(rgb, assessment, seg)
        assert alert_img.shape == (h, w, 3)
        assert alert_img.dtype == np.uint8


# --------------------------------------------------------------------------- #
#  3. Bird's Eye View (BEV)
# --------------------------------------------------------------------------- #

class TestBEVMap:
    @pytest.mark.parametrize("shape", [(160, 320), (900, 1600)])
    def test_bev_supports_arbitrary_resolutions_and_saves_rgb_png(self, tmp_path, shape):
        h, w = shape
        seg = np.zeros((h, w), dtype=np.int64)
        seg[h // 2 :, :] = 0
        seg[int(h * 0.4) : int(h * 0.6), int(w * 0.45) : int(w * 0.55)] = 13
        depth_m = np.full((h, w), 15.0, dtype=np.float32)

        out_png = tmp_path / f"bev_{h}x{w}.png"
        bev_a = generate_bev_map(seg, depth_m, grid_size=400, max_depth=30.0, save_path=out_png)
        bev_b = generate_bev_map(seg, depth_m, grid_size=400, max_depth=30.0)

        assert bev_a.shape == (400, 400, 3)
        assert bev_a.dtype == np.uint8
        assert np.array_equal(bev_a, bev_b)  # deterministic subsampling
        assert out_png.is_file()

        # Verify saved PNG matches the returned RGB buffer (no BGR/RGB swap)
        saved_rgb = np.asarray(Image.open(out_png).convert("RGB"))
        assert np.array_equal(saved_rgb, bev_a)


# --------------------------------------------------------------------------- #
#  4. PDF Safety Report
# --------------------------------------------------------------------------- #

class TestPDFReport:
    def test_pdf_report_with_vietnamese_and_images(self, tmp_path):
        h, w = 120, 240
        seg = np.zeros((h, w), dtype=np.int64)
        seg[60:110, 90:150] = 13
        depth_m = np.full((h, w), 5.0, dtype=np.float32)
        analyzer = SafetyAnalyzer()
        assessment = analyzer.assess_scene(seg, depth_m)

        alert_path = tmp_path / "alert.png"
        overview_path = tmp_path / "overview.png"
        Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(alert_path)
        Image.fromarray(np.full((h, w, 3), 120, dtype=np.uint8)).save(overview_path)

        pdf_path = tmp_path / "report.pdf"
        out = generate_safety_pdf_report(
            pdf_path,
            image_name="street_demo.png",
            assessment=assessment,
            difficulty_score=0.52,
            difficulty_level="medium",
            overview_img_path=overview_path,
            alert_img_path=alert_path,
        )
        assert out.is_file()
        data = out.read_bytes()
        assert data.startswith(b"%PDF-")
        assert len(data) > 2000


# --------------------------------------------------------------------------- #
#  5. MiDaS hub variant map & main.py single-image CLI
# --------------------------------------------------------------------------- #

class TestCoreFixes:
    def test_build_midas_model_maps_variant_to_pascal_case_hub_name(self):
        from models.midas.model import build_midas_model

        stub_backend = torch.nn.Identity()
        with patch("models.midas.model.torch.hub.load", return_value=stub_backend) as mock_hub:
            model = build_midas_model(variant="dpt_large", weights_path=None, device="cpu")
            assert model.variant == "dpt_large"
            assert mock_hub.call_args.args[1] == "DPT_Large"
            assert mock_hub.call_args.kwargs.get("trust_repo") is True

    def test_main_single_image_mode_succeeds_end_to_end(self, tmp_path):
        img_path = tmp_path / "street.png"
        unet_ckpt = tmp_path / "unet.pth"
        midas_ckpt = tmp_path / "midas.pt"
        out_dir = tmp_path / "viz_out"

        arr = np.random.default_rng(7).integers(0, 255, (64, 128, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_path)
        unet_ckpt.write_bytes(b"stub")
        midas_ckpt.write_bytes(b"stub")

        seg_pred = _StubSegPredictor()
        depth_pred = _StubDepthPredictor()

        with patch.object(cli_main, "build_real_predictors", return_value=(seg_pred, depth_pred)):
            rc = cli_main.main([
                "--image", str(img_path),
                "--unet-checkpoint", str(unet_ckpt),
                "--midas-weights", str(midas_ckpt),
                "--output-dir", str(out_dir),
                "--device", "cpu",
            ])

        assert rc == 0
        assert seg_pred.inputs[0] is depth_pred.inputs[0]
        for fname in (
            "scene_segmentation.png",
            "scene_depth.png",
            "scene_fusion.png",
            "scene_overview.png",
            "scene_report.json",
        ):
            assert (out_dir / fname).is_file(), f"missing {fname}"


# --------------------------------------------------------------------------- #
#  6. Gradio Web App (app.py)
# --------------------------------------------------------------------------- #

class TestGradioApp:
    def test_create_ui_succeeds(self):
        demo = web_app.create_ui()
        assert demo is not None

    def test_analyze_street_image_matches_cli_difficulty_and_generates_pdf(self, monkeypatch):
        seg_pred = _StubSegPredictor(road_bottom=True, with_confidence=True)
        depth_pred = _StubDepthPredictor()
        monkeypatch.setattr(web_app, "get_models", lambda: (seg_pred, depth_pred, torch.device("cpu")))

        h, w = 128, 256
        img = np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)

        outputs = web_app.analyze_street_image(img, 0.5, 0.35, "turbo", 50.0)
        bev, alert, fusion_img, seg_color, depth_color, badge, min_dist, risk, diff_str, pdf_path, state = outputs

        assert bev.shape == (600, 600, 3)
        assert alert.shape == (h, w, 3)
        assert fusion_img.shape == (h, w, 3)
        assert seg_color.shape == (h, w, 3)
        assert depth_color.shape == (h, w, 3)
        assert "✅" in badge or "⚠️" in badge or "🛑" in badge
        assert pdf_path is not None and Path(pdf_path).is_file()
        assert Path(pdf_path).read_bytes().startswith(b"%PDF-")
        assert state is not None

        # Verify difficulty matches CLI calculation (with mean_confidence=0.85)
        seg_np = seg_pred.predict(img, return_confidence=True)[0].numpy()
        depth_np = depth_pred.predict(img).numpy()
        fr = fuse(seg_np, depth_np, quantiles=get(web_app.CONFIG, "fusion.region_quantiles", None))
        rep = analyze_fusion(fr, cfg=web_app.CONFIG)
        expected_diff = compute_difficulty(
            fr,
            scene_report=rep,
            mean_confidence=0.85,
            weights=get(web_app.CONFIG, "difficulty.factor_weights", None),
            bins=get(web_app.CONFIG, "difficulty.bins", None),
        )
        assert diff_str == f"{expected_diff.score:.2f} ({expected_diff.level.upper()})"

        # Live settings slider update re-renders without calling models again
        calls_before = seg_pred.calls
        bev2, fusion2, depth2 = web_app.update_live_settings(state, 0.6, 0.25, "viridis", 30.0)
        assert seg_pred.calls == calls_before
        assert bev2.shape == (600, 600, 3)
        assert fusion2.shape == (h, w, 3)
        assert depth2.shape == (h, w, 3)

    def test_analyze_street_image_rejects_ood_image(self, monkeypatch):
        seg_pred = _StubSegPredictor(road_bottom=False)
        depth_pred = _StubDepthPredictor()
        monkeypatch.setattr(web_app, "get_models", lambda: (seg_pred, depth_pred, torch.device("cpu")))

        img = np.random.default_rng(2).integers(0, 255, (128, 256, 3), dtype=np.uint8)
        outputs = web_app.analyze_street_image(img)
        badge = outputs[5]
        risk_str = outputs[7]
        pdf_path = outputs[9]
        state = outputs[10]

        assert "OUT-OF-DOMAIN" in badge
        assert "OOD" in risk_str
        assert pdf_path is None
        assert state is None

    def test_analyze_street_image_handles_missing_checkpoint_gracefully(self, monkeypatch):
        def _boom():
            raise FileNotFoundError("checkpoints/unet_cityscapes.pth not found")

        monkeypatch.setattr(web_app, "get_models", _boom)
        img = np.zeros((64, 128, 3), dtype=np.uint8)
        outputs = web_app.analyze_street_image(img)
        assert outputs[0] is None
        assert "❌" in outputs[5]
        assert outputs[9] is None
