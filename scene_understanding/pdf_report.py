"""Automated PDF Safety Inspection Report Generator.

Generates comprehensive, professional traffic safety & scene understanding
PDF inspection reports for autonomous driving / ADAS analysis.
"""

from __future__ import annotations

from pathlib import Path
import time

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from scene_understanding.safety import SafetyAssessment


def generate_safety_pdf_report(
    output_pdf_path: str | Path,
    image_name: str,
    assessment: SafetyAssessment,
    difficulty_score: float,
    difficulty_level: str,
    overview_img_path: str | Path | None = None,
    alert_img_path: str | Path | None = None,
    per_class_metric_dists: dict | None = None,
) -> Path:
    """Generate a high-quality multi-section PDF inspection report."""
    target_path = Path(output_pdf_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(target_path),
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#182B49"),
        alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#555555"),
        alignment=1,
    )
    h2_style = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#182B49"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#222222"),
    )
    badge_style = ParagraphStyle(
        "BadgeText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        alignment=1,
    )

    elements = []

    # Title & Header
    elements.append(Paragraph("TRAFFIC SAFETY & SCENE UNDERSTANDING REPORT", title_style))
    elements.append(Paragraph("BIEN BAN KIEM DINH AN TOAN GIAO THONG VA NHAN THUC NGU CANH", subtitle_style))
    elements.append(Spacer(1, 10))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#182B49"), spaceAfter=12))

    # Metadata Table
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        [
            Paragraph(f"<b>Image Target:</b> {image_name}", body_style),
            Paragraph(f"<b>Inspection Date:</b> {now_str}", body_style),
        ],
        [
            Paragraph("<b>Pipeline:</b> U-Net (19 trainId) + MiDaS DPT", body_style),
            Paragraph("<b>Calibration:</b> Metric Depth (Ground-Plane)", body_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[260, 260])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8F9FA")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 12))

    # Executive Summary Box
    if assessment.decision == "EMERGENCY_BRAKE":
        dec_color = colors.HexColor("#D32F2F")
        dec_bg = colors.HexColor("#FFEBEE")
    elif assessment.decision in ("SLOW_DOWN", "PREPARE_LANE_CHANGE"):
        dec_color = colors.HexColor("#F57C00")
        dec_bg = colors.HexColor("#FFF3E0")
    else:
        dec_color = colors.HexColor("#388E3C")
        dec_bg = colors.HexColor("#E8F5E9")

    summary_data = [
        [
            Paragraph("<b>DRIVING DECISION</b>", body_style),
            Paragraph("<b>COLLISION RISK</b>", body_style),
            Paragraph("<b>SCENE DIFFICULTY</b>", body_style),
            Paragraph("<b>CLOSEST OBJECT</b>", body_style),
        ],
        [
            Paragraph(f"<font color='{dec_color.hexval()}'><b>{assessment.decision}</b></font>", badge_style),
            Paragraph(f"<b>{assessment.collision_risk}</b>", badge_style),
            Paragraph(f"<b>{difficulty_level.upper()} ({difficulty_score:.2f})</b>", badge_style),
            Paragraph(f"<b>{assessment.closest_distance_m} m</b>", badge_style),
        ],
    ]
    summary_table = Table(summary_data, colWidths=[130, 130, 130, 130])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEEEEE")),
            ("BACKGROUND", (0, 1), (-1, 1), dec_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#333333")),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ])
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 10))

    # Reasoning Paragraph
    elements.append(Paragraph("<b>Heuristic Assessment & Safety Reasoning:</b>", h2_style))
    elements.append(Paragraph(assessment.reasoning, body_style))
    elements.append(
        Paragraph(
            f"Corridor Clearance: <b>{assessment.corridor_clearance_pct}%</b> | "
            f"Forward Obstacles Detected: <b>{len(assessment.obstacles)}</b>",
            body_style,
        )
    )
    elements.append(Spacer(1, 10))

    # Metric Distances Table
    elements.append(Paragraph("<b>Metric Distance Breakdown (Khoang cach thuc te):</b>", h2_style))
    obs_rows = [
        ["Obstacle / Class", "Distance (m)", "In Corridor", "Risk Status"]
    ]

    for obs in assessment.obstacles[:6]:
        in_c_str = "YES" if obs.in_corridor else "NO"
        obs_rows.append([
            obs.class_name,
            f"{obs.distance_m:.1f} m",
            in_c_str,
            obs.risk_level,
        ])

    if len(obs_rows) == 1:
        obs_rows.append(["None detected within 80m", "-", "-", "SAFE"])

    obs_table = Table(obs_rows, colWidths=[150, 120, 120, 130])
    obs_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#182B49")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9F9F9")]),
        ])
    )
    elements.append(obs_table)
    elements.append(Spacer(1, 12))

    # Embedded Visualizations
    elements.append(Paragraph("<b>Visual Evidence & Sensor Fusion Overlays:</b>", h2_style))

    img_elements = []
    if alert_img_path and Path(alert_img_path).is_file():
        img_elements.append(Image(str(alert_img_path), width=3.5 * inch, height=1.9 * inch))
    if overview_img_path and Path(overview_img_path).is_file():
        img_elements.append(Image(str(overview_img_path), width=3.5 * inch, height=1.9 * inch))

    if img_elements:
        if len(img_elements) == 2:
            img_table = Table([[img_elements[0], img_elements[1]]], colWidths=[260, 260])
        else:
            img_table = Table([[img_elements[0]]], colWidths=[520])
        img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        elements.append(img_table)

    # Footer note
    elements.append(Spacer(1, 15))
    elements.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#CCCCCC"), spaceAfter=8))
    elements.append(
        Paragraph(
            "<i>Automated report generated by Scene Understanding & Monocular Depth Pipeline (Topic 2). "
            "Complies with CV-Project standard specifications.</i>",
            subtitle_style,
        )
    )

    doc.build(elements)
    return target_path
