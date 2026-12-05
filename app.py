"""Autonomous Driving Vision Dashboard - Interactive Web Application.

Integrates U-Net (Segmentation), MiDaS (Relative Inverse Depth),
Ground-Plane Metric Calibration (Demo Heuristic), Collision Risk Assessment,
Bird's Eye View (BEV) Radar, and Automated PDF Report Generation into an
interactive Gradio UI.
"""

from __future__ import annotations

import inspect
import tempfile
import warnings
from pathlib import Path
from typing import Any

# Filter torch CUDA arch warnings for cleaner console
warnings.filterwarnings("ignore", category=UserWarning, module="torch.cuda")

import cv2
import gradio as gr
import numpy as np

from evaluation.custom_demo import build_real_predictors
from evaluation.difficulty_analysis import DEFAULT_BINS, compute_difficulty
from scene_understanding.analyzer import analyze_fusion
from scene_understanding.bev import generate_bev_map
from scene_understanding.fusion import fuse
from scene_understanding.metric_depth import MetricDepthCalibrator
from scene_understanding.pdf_report import generate_safety_pdf_report
from scene_understanding.safety import DYNAMIC_OBJECT_CLASSES, SafetyAnalyzer
from utils.config import get, load_config, resolve_path
from utils.device import resolve_device
from visualization.depth import colorize_depth
from visualization.fusion import create_fusion_overlay
from visualization.segmentation import colorize_segmentation

# Globals for caching models
PREDICTORS: dict[str, Any] = {}
CONFIG = load_config("pipeline")

COLORMAP_OPTIONS = [
    "turbo",
    "magma",
    "plasma",
    "inferno",
    "viridis",
    "jet",
    "rainbow",
    "cividis",
]


def get_models():
    """Load and cache U-Net and MiDaS predictors."""
    if not PREDICTORS:
        device = resolve_device("auto")
        unet_path = resolve_path("checkpoints/unet_cityscapes.pth")
        midas_path = resolve_path("checkpoints/dpt_large_384.pt")
        seg_pred, depth_pred = build_real_predictors(unet_path, midas_path, device=str(device))
        PREDICTORS["seg"] = seg_pred
        PREDICTORS["depth"] = depth_pred
        PREDICTORS["device"] = device
    return PREDICTORS["seg"], PREDICTORS["depth"], PREDICTORS["device"]


def render_dynamic_visuals(
    input_img: np.ndarray,
    seg_mask: np.ndarray,
    depth_map: np.ndarray,
    depth_metric: np.ndarray,
    alpha_seg: float,
    alpha_depth: float,
    colormap: str,
    max_bev_distance: float,
):
    """Render the color-dependent and distance-dependent RGB visualizations."""
    # 1. Depth map with selected colormap
    depth_color = colorize_depth(depth_map, colormap=colormap)

    # 2. Multimodal fusion with selected alphas and colormap
    fusion_overlay = create_fusion_overlay(
        input_img,
        seg_mask,
        depth_map,
        alpha_seg=float(alpha_seg),
        alpha_depth=float(alpha_depth),
        colormap=colormap,
    )

    # 3. BEV Radar Map with selected max distance (returns RGB directly)
    bev_map_rgb = generate_bev_map(
        seg_mask,
        depth_metric,
        max_depth=float(max_bev_distance),
        grid_size=600,
    )

    return bev_map_rgb, fusion_overlay, depth_color


def analyze_street_image(
    input_img: np.ndarray | None,
    alpha_seg: float = 0.5,
    alpha_depth: float = 0.35,
    colormap: str = "turbo",
    max_bev_distance: float = 50.0,
):
    """Process an input street image through the complete perception stack."""
    if input_img is None:
        return (
            None, None, None, None, None,
            "⚠️ Vui lòng tải lên ảnh hoặc chọn ảnh mẫu bên dưới.",
            "N/A", "N/A", "N/A",
            None,
            None,  # state
        )

    # Convert to RGB uint8
    if input_img.dtype != np.uint8:
        if input_img.dtype.kind == "f" and float(np.max(input_img)) <= 1.0:
            input_img = (input_img * 255.0).clip(0, 255).astype(np.uint8)
        else:
            input_img = np.clip(input_img, 0, 255).astype(np.uint8)
    if input_img.ndim == 2:
        input_img = cv2.cvtColor(input_img, cv2.COLOR_GRAY2RGB)
    elif input_img.shape[2] == 4:
        input_img = cv2.cvtColor(input_img, cv2.COLOR_RGBA2RGB)

    try:
        seg_pred, depth_pred, _ = get_models()
    except Exception as exc:
        err_msg = f"❌ Không thể tải mô hình/checkpoint: {exc}"
        return (
            None, None, None, None, None,
            err_msg,
            "N/A", "N/A", "N/A",
            None,
            None,
        )

    # 1. Prediction (same RGB image feeds both predictors)
    mean_confidence: float | None = None
    try:
        seg_out = seg_pred.predict(input_img, return_confidence=True)
        if isinstance(seg_out, tuple) and len(seg_out) == 2:
            seg_raw, conf_tensor = seg_out
            conf_np = (
                conf_tensor.detach().cpu().numpy()
                if hasattr(conf_tensor, "detach")
                else np.asarray(conf_tensor)
            )
            finite_conf = np.isfinite(conf_np)
            if finite_conf.any():
                mean_confidence = float(conf_np[finite_conf].mean())
        else:
            seg_raw = seg_out
    except TypeError:
        seg_raw = seg_pred.predict(input_img)

    depth_raw = depth_pred.predict(input_img)

    if hasattr(seg_raw, "detach"):
        seg_raw = seg_raw.detach().cpu().numpy()
    if hasattr(depth_raw, "detach"):
        depth_raw = depth_raw.detach().cpu().numpy()

    seg_raw = np.asarray(seg_raw)
    depth_raw = np.asarray(depth_raw)

    # Align shapes
    h, w = input_img.shape[:2]
    if seg_raw.shape != (h, w):
        seg_mask = cv2.resize(seg_raw, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        seg_mask = seg_raw

    if depth_raw.shape != (h, w):
        depth_map = cv2.resize(depth_raw, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        depth_map = depth_raw

    # Out-of-Distribution (OOD) Domain Validation:
    # A front-facing street scene should contain drivable surface or traffic
    # in the lower visual field (bottom 40% of the image).
    bottom_zone = seg_mask[int(h * 0.6):, :]
    # Classes: 0: road, 1: sidewalk, 13: car, 14: truck, 15: bus, 17: motorcycle, 18: bicycle
    driving_context_ratio = float(np.mean(np.isin(bottom_zone, [0, 1, 13, 14, 15, 17, 18])))

    if driving_context_ratio < 0.01:
        decision_badge = "❌ TỪ CHỐI XỬ LÝ (OUT-OF-DOMAIN): Ảnh không thuộc bối cảnh giao thông đường phố!"
        min_dist_str = "Không phát hiện mặt đường"
        risk_str = "KHÔNG HỢP LỆ (OOD)"
        diff_str = "N/A"

        warn_img = input_img.copy()
        banner_h = max(40, int(h * 0.2))
        cv2.rectangle(warn_img, (0, 0), (w, banner_h), (200, 30, 30), -1)
        scale_title = max(0.32, min(0.7, w / 900.0))
        scale_sub = max(0.28, min(0.5, w / 1100.0))
        cv2.putText(
            warn_img,
            "CANH BAO: ANH KHONG PHAI BOI CANH GIAO THONG!",
            (10, int(banner_h * 0.45)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale_title,
            (255, 255, 255),
            1 if w < 400 else 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            warn_img,
            "Khong tim thay mat duong (Road) o phia truoc phuong tien.",
            (10, int(banner_h * 0.85)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale_sub,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

        bev_warn = np.zeros((600, 600, 3), dtype=np.uint8)
        cv2.putText(
            bev_warn,
            "RADAR VO HIEU HOA",
            (130, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (230, 50, 50),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            bev_warn,
            "Khong phat hien boi canh duong pho hop le",
            (80, 320),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        seg_color = colorize_segmentation(seg_mask)
        depth_color = colorize_depth(depth_map, colormap=colormap)

        return (
            bev_warn,
            warn_img,
            warn_img,
            seg_color,
            depth_color,
            decision_badge,
            min_dist_str,
            risk_str,
            diff_str,
            None,
            None,
        )

    # 2. Metric Depth Calibration (ground-plane demo heuristic)
    calibrator = MetricDepthCalibrator()
    depth_metric = calibrator.to_metric_depth(depth_map, seg_mask)
    metric_stats = calibrator.compute_object_metric_distances(
        depth_metric, seg_mask, DYNAMIC_OBJECT_CLASSES
    )

    # 3. Collision Risk & Safety Analysis
    safety_analyzer = SafetyAnalyzer()
    assessment = safety_analyzer.assess_scene(seg_mask, depth_metric)
    collision_alert_rgb = safety_analyzer.render_collision_alert_image(
        input_img, assessment, seg_mask
    )

    # 4. Render Dynamic Visuals (Colormap, Alphas, BEV range)
    bev_map_rgb, fusion_overlay, depth_color = render_dynamic_visuals(
        input_img,
        seg_mask,
        depth_map,
        depth_metric,
        alpha_seg,
        alpha_depth,
        colormap,
        max_bev_distance,
    )

    # 5. Semantic Segmentation Mask
    seg_color = colorize_segmentation(seg_mask)

    # 6. Safety Decision Banner
    decision = assessment.decision
    if assessment.closest_distance_m != float("inf"):
        min_dist_str = f"{assessment.closest_distance_m:.1f} m"
    else:
        min_dist_str = "An toàn (>50m)"
    risk_str = str(assessment.collision_risk)

    if decision == "EMERGENCY_BRAKE":
        decision_badge = "🛑 PHANH KHẨN CẤP (EMERGENCY BRAKE) - Nguy cơ va chạm cực cao!"
    elif decision == "SLOW_DOWN":
        decision_badge = "⚠️ GIẢM TỐC ĐỘ (SLOW DOWN) - Có chướng ngại vật phía trước"
    elif decision == "PREPARE_LANE_CHANGE":
        decision_badge = "⚠️ CHUẨN BỊ CHUYỂN LÀN (PREPARE LANE CHANGE) - Hành lang bị thu hẹp"
    else:
        decision_badge = "✅ DUY TRÌ TỐC ĐỘ (MAINTAIN SPEED) - Làn đường an toàn"

    # 7. Fusion, Difficulty (synced with pipeline.yaml) & PDF Report
    temp_dir = Path(tempfile.gettempdir()) / "cv_coursework_demo"
    temp_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = temp_dir / "safety_analysis_report.pdf"
    alert_temp_path = temp_dir / "collision_alert.png"
    fusion_temp_path = temp_dir / "fusion_overlay.png"
    cv2.imwrite(str(alert_temp_path), cv2.cvtColor(collision_alert_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fusion_temp_path), cv2.cvtColor(fusion_overlay, cv2.COLOR_RGB2BGR))

    quantiles = get(CONFIG, "fusion.region_quantiles", None)
    fusion_res = fuse(seg_mask, depth_map, quantiles=quantiles)
    scene_rep = analyze_fusion(fusion_res, cfg=CONFIG)

    diff_weights = get(CONFIG, "difficulty.factor_weights", None)
    diff_bins_cfg = get(CONFIG, "difficulty.bins", None)
    bins = (
        {
            "easy": float(diff_bins_cfg.get("easy", DEFAULT_BINS["easy"])),
            "medium": float(diff_bins_cfg.get("medium", DEFAULT_BINS["medium"])),
        }
        if diff_bins_cfg is not None
        else None
    )
    diff_res = compute_difficulty(
        fusion_res,
        scene_report=scene_rep,
        mean_confidence=mean_confidence,
        weights=diff_weights,
        bins=bins,
    )
    diff = diff_res.to_dict()
    diff_str = f"{diff['score']:.2f} ({diff['level'].upper()})"

    try:
        generate_safety_pdf_report(
            pdf_path,
            image_name="Demo_Interactive_Image.png",
            assessment=assessment,
            difficulty_score=float(diff.get("score", 0.5)),
            difficulty_level=str(diff.get("level", "medium")),
            overview_img_path=fusion_temp_path,
            alert_img_path=alert_temp_path,
            per_class_metric_dists=metric_stats,
        )
        pdf_download_target = str(pdf_path)
    except Exception:
        pdf_download_target = None

    # Cache state for instant slider updates without re-running models
    cached_state = {
        "img": input_img,
        "seg": seg_mask,
        "depth": depth_map,
        "metric": depth_metric,
    }

    return (
        bev_map_rgb,
        collision_alert_rgb,
        fusion_overlay,
        seg_color,
        depth_color,
        decision_badge,
        min_dist_str,
        risk_str,
        diff_str,
        pdf_download_target,
        cached_state,
    )


def update_live_settings(
    cached_state: dict | None,
    alpha_seg: float,
    alpha_depth: float,
    colormap: str,
    max_bev_distance: float,
):
    """Instantly re-render visual outputs when sliders or colormap change."""
    if not cached_state or "img" not in cached_state:
        return None, None, None

    bev_map_rgb, fusion_overlay, depth_color = render_dynamic_visuals(
        cached_state["img"],
        cached_state["seg"],
        cached_state["depth"],
        cached_state["metric"],
        alpha_seg,
        alpha_depth,
        colormap,
        max_bev_distance,
    )
    return bev_map_rgb, fusion_overlay, depth_color


# Sample street images from workspace
SAMPLE_DIR = resolve_path("data/pipeline/images")
SAMPLE_IMAGES = (
    [[str(p)] for p in sorted(SAMPLE_DIR.glob("*.png"))]
    if SAMPLE_DIR.exists()
    else []
)

_CUSTOM_CSS = """
.decision-box { font-size: 1.25rem; font-weight: bold; text-align: center; padding: 12px; border-radius: 8px; }
"""


def create_ui():
    """Build Gradio UI interface compatible with Gradio 4/5/6."""
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "AI Autonomous Driving Vision Dashboard"}
    if "css" in blocks_params:
        blocks_kwargs["css"] = _CUSTOM_CSS
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        # Cache state
        state_var = gr.State(value=None)

        gr.Markdown(
            """
            # 🚗 AI Scene Understanding & Collision Prevention Dashboard
            ### Đồ án Computer Vision: Phân đoạn ngữ nghĩa (U-Net) + Đo độ sâu đơn sắc (MiDaS) + Bản đồ nhìn từ trên cao (BEV Radar)
            """
        )

        with gr.Row():
            with gr.Column(scale=4):
                input_image = gr.Image(
                    label="📷 Ảnh đầu vào (Kéo thả ảnh đường phố hoặc chọn mẫu bên dưới)",
                    type="numpy",
                )

                with gr.Accordion("🎨 Tùy chỉnh màu sắc & Thông số hiển thị (Cập nhật trực tiếp)", open=True):
                    colormap_dropdown = gr.Dropdown(
                        choices=COLORMAP_OPTIONS,
                        value="turbo",
                        label="Bảng màu bản đồ độ sâu (Depth Colormap)",
                        info="Chọn turbo, magma, plasma, inferno, viridis, jet,...",
                    )
                    alpha_seg_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="Độ mờ Phân đoạn (Alpha Seg trên ảnh Fusion)",
                    )
                    alpha_depth_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.35,
                        step=0.05,
                        label="Độ mờ Độ sâu (Alpha Depth trên ảnh Fusion)",
                    )
                    max_bev_slider = gr.Slider(
                        minimum=20.0,
                        maximum=80.0,
                        value=50.0,
                        step=5.0,
                        label="Phạm vi radar BEV (Mét)",
                    )

                run_btn = gr.Button("🚀 Phân Tích Hiện Trường & Đánh Giá An Toàn", variant="primary", size="lg")

                if SAMPLE_IMAGES:
                    gr.Examples(
                        examples=SAMPLE_IMAGES,
                        inputs=input_image,
                        label="📁 Thư viện ảnh mẫu kiểm thử nhanh:",
                    )

            with gr.Column(scale=6):
                decision_output = gr.Textbox(
                    label="🛡️ Khuyến nghị an toàn (Heuristic ADAS Demo)",
                    value="Chờ tải ảnh...",
                    elem_classes=["decision-box"],
                    interactive=False,
                )

                with gr.Row():
                    dist_output = gr.Textbox(label="Khoảng cách vật cản ước lượng", value="--", interactive=False)
                    risk_output = gr.Textbox(label="Mức độ rủi ro va chạm", value="--", interactive=False)
                    diff_output = gr.Textbox(label="Độ phức tạp hiện trường", value="--", interactive=False)

                with gr.Tabs():
                    with gr.TabItem("🛰️ Bản đồ BEV Radar (Top-Down)"):
                        bev_output = gr.Image(label="Bản đồ không gian nhìn từ trên cao (Bird's Eye View Grid)")
                    with gr.TabItem("⚠️ Cảnh báo va chạm & Hành lang an toàn"):
                        alert_output = gr.Image(label="Vùng hành lang an toàn 3D (Safety Corridor Overlay)")
                    with gr.TabItem("🔀 Hợp nhất Đa phương thức (Fusion)"):
                        fusion_output = gr.Image(label="Ảnh RGB + Phân đoạn + Độ sâu (Đổi màu theo Slider)")
                    with gr.TabItem("📏 Bản đồ Độ sâu Tương đối (MiDaS Relative Inverse Depth)"):
                        depth_output = gr.Image(label="Bản đồ Độ sâu tương đối (larger = closer, không phải mét)")
                    with gr.TabItem("🎨 Phân đoạn Ngữ nghĩa (U-Net)"):
                        seg_output = gr.Image(label="19 Lớp thực thể Cityscapes")

                with gr.Row():
                    pdf_output = gr.File(label="📄 Tải Báo Cáo An Toàn Chính Thức (PDF Safety Report)")

        # Main analysis action
        run_btn.click(
            fn=analyze_street_image,
            inputs=[input_image, alpha_seg_slider, alpha_depth_slider, colormap_dropdown, max_bev_slider],
            outputs=[
                bev_output,
                alert_output,
                fusion_output,
                seg_output,
                depth_output,
                decision_output,
                dist_output,
                risk_output,
                diff_output,
                pdf_output,
                state_var,
            ],
        )

        # Reactive live updates for sliders & colormap (instant, no model reload!)
        for control in [alpha_seg_slider, alpha_depth_slider, colormap_dropdown, max_bev_slider]:
            control.change(
                fn=update_live_settings,
                inputs=[state_var, alpha_seg_slider, alpha_depth_slider, colormap_dropdown, max_bev_slider],
                outputs=[bev_output, fusion_output, depth_output],
            )

    return demo


if __name__ == "__main__":
    app = create_ui()
    launch_params = inspect.signature(app.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": "127.0.0.1",
        "server_port": 7860,
        "inbrowser": True,
    }
    if "css" in launch_params and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = _CUSTOM_CSS
    if "theme" in launch_params and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = gr.themes.Soft()

    print("\n" + "=" * 65)
    print("🚀 Giao diện Web đang khởi chạy tại: http://127.0.0.1:7860")
    print("=" * 65 + "\n")
    app.launch(**launch_kwargs)
