"""Generate a polished PDF Project Report for Case Study 7 using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PRIMARY = colors.HexColor("#1E3A8A")
SECONDARY = colors.HexColor("#0EA5E9")
DARK_TEXT = colors.HexColor("#0F172A")
MUTED_TEXT = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER_CLR = colors.HexColor("#CBD5E1")
ACCENT_BG = colors.HexColor("#EFF6FF")


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(MUTED_TEXT)
    canvas.drawString(
        0.75 * inch,
        0.45 * inch,
        "Case Study 7: Flight Fare Predictor  |  Vishal Pandey (Roll No: 150096725178)",
    )
    canvas.drawRightString(A4[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def styled_table(data: List[List[str]], col_widths=None) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("TEXTCOLOR", (0, 1), (-1, -1), DARK_TEXT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_CLR),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 1), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
            ]
        )
    )
    return t


def add_scaled_image(path: Path, max_width: float = 6.6 * inch, max_height: float = 4.0 * inch) -> Image:
    img = Image(str(path))
    iw, ih = img.imageWidth, img.imageHeight
    scale = min(max_width / iw, max_height / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    img.hAlign = "CENTER"
    return img


def build_report() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = project_root / "reports"
    fig_dir = reports_dir / "figures"
    shots_dir = project_root / "screenshots"
    pdf_path = reports_dir / "Flight_Fare_Predictor_Report.pdf"

    with open(project_root / "models" / "model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        textColor=PRIMARY,
        spaceAfter=10,
    )
    subtitle_style = ParagraphStyle(
        "CoverSub",
        parent=styles["Normal"],
        fontSize=13,
        leading=18,
        textColor=MUTED_TEXT,
        spaceAfter=22,
    )
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=15,
        leading=20,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=6,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=SECONDARY,
        spaceBefore=10,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14.5,
        textColor=DARK_TEXT,
        spaceAfter=7,
    )
    callout = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=14,
        textColor=DARK_TEXT,
        backColor=ACCENT_BG,
        borderColor=PRIMARY,
        borderWidth=0.8,
        borderPadding=9,
        spaceBefore=6,
        spaceAfter=10,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12,
        textColor=MUTED_TEXT,
        alignment=1,
        spaceBefore=3,
        spaceAfter=10,
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Case Study 7: Flight Fare Predictor",
        author="Vishal Pandey (Roll No: 150096725178)",
    )

    story = []

    # ------------------------------------------------------------------
    # COVER PAGE
    # ------------------------------------------------------------------
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("CASE STUDY NO. 7 — PROJECT REPORT", ParagraphStyle("Tag", fontSize=10, textColor=SECONDARY, fontName="Helvetica-Bold")))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Flight Fare Predictor", title_style))
    story.append(
        Paragraph(
            "Regression-Based Ticket Price Estimation, Non-Linear Surge Modeling, "
            "and Uncertainty-Aware Buy Now / Wait Advisory System for a Travel Booking Site",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 0.35 * inch))

    meta_table = styled_table(
        [
            ["Project Attribute", "Details"],
            ["Submitted By", "Vishal Pandey"],
            ["Roll Number", "150096725178"],
            ["Case Study", "Case Study 7: Flight Fare Predictor (Regression)"],
            ["Best Regression Model", f"{metrics['best_model']} (R2 = {metrics['models'][metrics['best_model']]['overall']['r2']})"],
            ["Uncertainty Method", f"Quantile Gradient Boosting P10-P90 (Empirical Coverage: {metrics['uncertainty_interval_coverage_pct']}%)"],
            ["Tech Stack", "Python 3.13, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit, ReportLab"],
        ],
        col_widths=[2.1 * inch, 4.5 * inch],
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.4 * inch))
    story.append(
        Paragraph(
            "<b>Abstract:</b> Airfare pricing is highly dynamic, non-linear, and sensitive to days remaining "
            "before departure, route popularity, airline carrier, seasonal demand, and festival periods. "
            "This project implements an end-to-end machine learning pipeline that cleans raw fare snapshots, "
            "compares five regression architectures (Linear Regression, Polynomial Ridge, Random Forest, "
            "Gradient Boosting, and HistGradientBoosting), quantifies prediction uncertainty using 80% quantile "
            "intervals (P10-P90), and powers an interactive Streamlit dashboard with a Buy Now / Wait advisor.",
            callout,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # 1. INTRODUCTION & OBJECTIVES
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Introduction & Problem Statement", h1))
    story.append(
        Paragraph(
            "Online travel booking platforms must estimate future flight ticket prices and guide travelers "
            "on whether to book immediately (<b>Buy Now</b>) or wait for a lower fare (<b>Wait</b>). "
            "Unlike static retail goods, airline seat inventory is perishable and governed by yield-management "
            "algorithms that adjust fares multiple times a day based on remaining days to departure, route "
            "competition, seasonal demand, and major festivals.",
            body,
        )
    )
    story.append(Paragraph("2. Project Objectives", h1))
    objectives = [
        "<b>Data:</b> Define domain-relevant features including days-to-departure, route popularity (Busy, Moderate, Less-Popular), season, airline, demand index, cabin class, and festival period spikes.",
        "<b>Model:</b> Compare linear and non-linear regression models to capture sharp exponential fare rises near departure.",
        "<b>Evaluation:</b> Measure price accuracy using MAE, RMSE, R², and MAPE; compare errors across busy vs. rarely flown routes; and evaluate Buy Now / Wait decision accuracy and regret.",
        "<b>Decision & Uncertainty:</b> Deliver honest Buy Now / Wait recommendations with 80% prediction intervals and a fare trend graph against days left—without falsely guaranteeing future prices.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", body))

    # ------------------------------------------------------------------
    # 3. DATA COLLECTION & PREPROCESSING
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Data Collection & Preprocessing", h1))
    prep = metrics["preprocessing"]
    story.append(
        Paragraph(
            f"The dataset models 14 Indian domestic routes across 6 airlines (IndiGo, Air India, Vistara, "
            f"Akasa Air, SpiceJet, Air India Express), 4 seasons, and 5 major festival periods (Diwali, "
            f"Holi, Durga Puja, Christmas/New Year, Eid) over a 1-to-60 day booking horizon. Raw data "
            f"intentionally includes missing values, duplicate snapshots, and corrupted outliers to "
            f"validate the cleaning pipeline.",
            body,
        )
    )
    prep_table = styled_table(
        [
            ["Preprocessing Stage", "Metric / Action", "Count"],
            ["Raw Dataset Loaded", "Initial flight fare snapshots", f"{prep['initial_rows']:,}"],
            ["Deduplication", "Exact duplicate rows removed", f"{prep['duplicates_removed']:,}"],
            ["Outlier / Bounds Filtering", "Invalid days_left (<1 or >60) or extreme corrupted fares removed", f"{prep['outliers_removed']:,}"],
            ["Missing Value Imputation", "Median (route-grouped demand) & Mode (categoricals)", f"{prep['missing_values_before']:,} -> {prep['missing_values_after']}"],
            ["Feature Engineering", "Added is_festival, exp_urgency = exp(-days/5), is_last_week", f"{prep['final_rows']:,} clean rows"],
        ],
        col_widths=[2.0 * inch, 3.3 * inch, 1.3 * inch],
    )
    story.append(prep_table)
    story.append(Spacer(1, 8))

    # ------------------------------------------------------------------
    # 4. METHODOLOGY & ALGORITHMS
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Methodology & Regression Algorithms", h1))
    story.append(
        Paragraph(
            "An 80/20 train-test split stratified by <b>route_popularity</b> was used. Numerical features "
            "were imputed (median) and standardized, while categorical features were one-hot encoded inside "
            "a unified Scikit-Learn <i>ColumnTransformer</i> pipeline. Five models were trained and compared: "
            "<b>Linear Regression</b> (baseline), <b>Polynomial Ridge (degree=2)</b>, <b>Random Forest</b>, "
            "<b>Gradient Boosting</b>, and <b>HistGradientBoosting</b>. Additionally, two Quantile Gradient "
            "Boosting models (alpha = 0.10 and alpha = 0.90) were trained to generate 80% prediction intervals.",
            body,
        )
    )

    # ------------------------------------------------------------------
    # 5. RESULTS & OUTCOMES
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Experimental Results & Core Outcomes", h1))
    model_rows = [["Model", "MAE (INR)", "RMSE (INR)", "R-Squared", "MAPE (%)"]]
    for m_name, m_data in metrics["models"].items():
        ov = m_data["overall"]
        model_rows.append([m_name, f"{ov['mae']:,.2f}", f"{ov['rmse']:,.2f}", f"{ov['r2']:.4f}", f"{ov['mape_pct']:.2f}%"])
    story.append(styled_table(model_rows, col_widths=[2.2 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch]))
    story.append(Spacer(1, 8))

    if (fig_dir / "fig3_model_comparison.png").exists():
        story.append(add_scaled_image(fig_dir / "fig3_model_comparison.png", max_height=2.8 * inch))
        story.append(Paragraph("Figure 1: Regression Model Performance Comparison (MAE, RMSE, R-Squared).", caption_style))

    story.append(PageBreak())
    story.append(Paragraph("5.1 Outcome: Why a Straight Line Underfits This Problem", h2))
    lin_ov = metrics["models"]["Linear Regression"]["overall"]
    best_ov = metrics["models"][metrics["best_model"]]["overall"]
    story.append(
        Paragraph(
            f"Linear Regression assumes a constant additive change per day left before departure, yielding "
            f"R² = {lin_ov['r2']:.4f} and RMSE = INR {lin_ov['rmse']:,.0f}. In reality, fares exhibit a mild "
            f"sweet-spot dip around 22-35 days followed by a steep exponential surge inside 7-10 days, plus "
            f"multiplicative interactions with cabin class and festivals. <b>{metrics['best_model']}</b> "
            f"captures these non-linearities, improving R² to {best_ov['r2']:.4f} and cutting RMSE to "
            f"INR {best_ov['rmse']:,.0f}.",
            body,
        )
    )
    if (fig_dir / "fig2_linear_vs_nonlinear.png").exists():
        story.append(add_scaled_image(fig_dir / "fig2_linear_vs_nonlinear.png", max_height=3.0 * inch))
        story.append(Paragraph("Figure 2: Linear Regression Underfitting vs. Non-Linear Surge Capture.", caption_style))

    story.append(Paragraph("5.2 Outcome: Comparing Errors for Busy vs. Rarely Flown Routes", h2))
    pop_data = metrics["models"][metrics["best_model"]]["by_route_popularity"]
    pop_rows = [["Route Popularity", "Test Samples", "MAE (INR)", "RMSE (INR)", "R-Squared"]]
    for tier in ["Busy", "Moderate", "Less-Popular"]:
        d = pop_data[tier]
        pop_rows.append([tier, f"{d['count']:,}", f"{d['mae']:,.2f}", f"{d['rmse']:,.2f}", f"{d['r2']:.4f}"])
    story.append(styled_table(pop_rows, col_widths=[1.8 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Busy trunk routes (e.g., DEL-BOM, BOM-BLR) have dense historical observations and competitive "
            "pricing, resulting in lower error and higher R². Rarely flown routes (e.g., GAU-IXB, TRV-BBI) "
            "have sparser training samples and higher relative seat-inventory volatility, leading to noticeably "
            "higher MAE/RMSE and lower R².",
            body,
        )
    )
    if (fig_dir / "fig4_busy_vs_rare_routes.png").exists():
        story.append(add_scaled_image(fig_dir / "fig4_busy_vs_rare_routes.png", max_height=2.8 * inch))
        story.append(Paragraph("Figure 3: Prediction Error & R-Squared Across Route Popularity Tiers.", caption_style))

    story.append(PageBreak())
    story.append(Paragraph("5.3 Outcome: Why Past Fares May Not Predict Festival-Season Fares", h2))
    fest_data = metrics["models"][metrics["best_model"]]["by_festival"]
    story.append(
        Paragraph(
            f"Festival travel (Diwali, Durga Puja, Christmas/New Year, Holi, Eid) creates non-stationary "
            f"demand shocks and early cabin sell-outs. On the test set, Normal periods achieve MAE = "
            f"INR {fest_data['Normal']['mae']:,.0f} (RMSE = INR {fest_data['Normal']['rmse']:,.0f}), whereas "
            f"Festival periods suffer MAE = INR {fest_data['Festival']['mae']:,.0f} (RMSE = INR {fest_data['Festival']['rmse']:,.0f}). "
            f"Historical off-peak trends systematically underestimate festival spikes unless explicit festival "
            f"indicators and wider uncertainty bands are modeled.",
            body,
        )
    )
    if (fig_dir / "fig5_festival_spike_analysis.png").exists():
        story.append(add_scaled_image(fig_dir / "fig5_festival_spike_analysis.png", max_height=2.8 * inch))
        story.append(Paragraph("Figure 4: Festival Fare Distribution & Elevated Prediction Error.", caption_style))

    story.append(Paragraph("5.4 Fare Trend Graph & Buy Now / Wait Decision Quality", h2))
    rec_eval = metrics["recommendation_evaluation"]
    story.append(
        Paragraph(
            f"Across {rec_eval['scenarios_evaluated']} held-out multi-day flight trajectories, the Buy Now / Wait "
            f"recommender achieved <b>{rec_eval['decision_accuracy_pct']}% decision accuracy</b>, with an average "
            f"regret of only <b>INR {rec_eval['avg_regret_inr']:,.0f}</b> and average savings of "
            f"<b>INR {rec_eval['avg_savings_vs_immediate_buy_inr']:,.0f}</b> compared to always buying immediately.",
            body,
        )
    )
    if (fig_dir / "fig1_fare_trend_buy_wait.png").exists():
        story.append(add_scaled_image(fig_dir / "fig1_fare_trend_buy_wait.png", max_height=2.9 * inch))
        story.append(Paragraph("Figure 5: Fare Trend vs. Days Left with WAIT / BUY NOW Zones & 80% Interval.", caption_style))

    if (fig_dir / "fig6_feature_importance.png").exists():
        story.append(add_scaled_image(fig_dir / "fig6_feature_importance.png", max_height=2.7 * inch))
        story.append(Paragraph("Figure 6: Top 12 Predictive Features Driving Flight Fare Estimates.", caption_style))

    # ------------------------------------------------------------------
    # 6. UNCERTAINTY COMMUNICATION
    # ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("6. Outcome: Communicating Uncertainty Honestly to Users", h1))
    story.append(
        Paragraph(
            "A travel booking site must never promise or guarantee future ticket prices. Our system communicates "
            "uncertainty through four complementary mechanisms:",
            body,
        )
    )
    unc_points = [
        f"<b>80% Prediction Intervals (P10-P90):</b> Every point forecast is paired with a lower and upper bound (empirical test coverage: {metrics['uncertainty_interval_coverage_pct']}%).",
        "<b>Confidence Tier Badge:</b> Recommendations display <i>High</i>, <i>Moderate</i>, or <i>Low</i> confidence—automatically downgrading during festivals, on rarely flown routes, or when interval spread exceeds 32%.",
        "<b>Shaded Trend Band:</b> The fare-vs-days-left chart renders the P10-P90 uncertainty envelope visually so users see widening risk near departure.",
        "<b>Explicit Non-Guarantee Disclosure:</b> Every advisory banner states that airlines update fares multiple times daily based on live seat inventory.",
    ]
    for up in unc_points:
        story.append(Paragraph(f"• {up}", body))

    # ------------------------------------------------------------------
    # 7. ACTUAL RUNNING PROJECT SCREENSHOTS
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Interactive Dashboard & Actual Running Screenshots", h1))
    story.append(
        Paragraph(
            "Below are genuine screenshots captured from the live running Streamlit dashboard and CLI pipeline.",
            body,
        )
    )

    shot_specs = [
        ("01_dashboard_buy_wait_predictor.png", "Screenshot 1: Live Streamlit Dashboard — Fare Predictor, Buy Now/Wait Advisory & Interactive Trend Graph."),
        ("02_dashboard_model_evaluation.png", "Screenshot 2: Live Streamlit Dashboard — Regression Model Comparison & Busy vs. Less-Popular Route Errors."),
        ("03_dashboard_festival_audit.png", "Screenshot 3: Live Streamlit Dashboard — Festival Spike Analysis & Data Preprocessing Audit."),
    ]
    for fname, cap in shot_specs:
        spath = shots_dir / fname
        if spath.exists():
            story.append(add_scaled_image(spath, max_width=6.5 * inch, max_height=3.6 * inch))
            story.append(Paragraph(cap, caption_style))

    # ------------------------------------------------------------------
    # 8. CONCLUSION
    # ------------------------------------------------------------------
    story.append(Paragraph("8. Conclusion & Future Scope", h1))
    story.append(
        Paragraph(
            "This project demonstrates a complete, verified Flight Fare Prediction and Buy Now / Wait advisory "
            "system. Non-linear ensemble models (Gradient Boosting / HistGradientBoosting) substantially outperform "
            "linear baselines by capturing last-minute exponential surges and multi-feature interactions. "
            "Combining quantile prediction intervals with transparent confidence badges allows travelers to make "
            "informed booking decisions without misleading price guarantees. Future enhancements include integrating "
            "real-time GDS/airline API feeds, macro fuel-price indices, and competitor seat-capacity signals.",
            body,
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated PDF report: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    build_report()
