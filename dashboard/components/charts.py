"""Interactive Plotly visualizations styled for WellScope's light wellness theme."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLOR_PURPLE = "#6D28D9"
COLOR_BLUE = "#2563EB"
COLOR_TEAL = "#0D9488"
COLOR_CORAL = "#F43F5E"
GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#1E293B"
MUTED_TEXT = "#475569"


def _apply_light_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    """Apply consistent, crisp light wellness styling to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=14, color=TEXT_COLOR), x=0.01),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=MUTED_TEXT, size=12),
        height=height,
        margin=dict(l=45, r=25, t=52, b=42),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def build_model_metrics_chart(eval_metrics: dict, title: str = "Track A Evaluation Metrics") -> go.Figure:
    """Visualize offline classification & ranking evaluation metrics."""
    metric_order = [
        ("ROC-AUC", eval_metrics.get("roc_auc", 0.0)),
        ("PR-AUC", eval_metrics.get("pr_auc", 0.0)),
        ("Recall", eval_metrics.get("recall", 0.0)),
        ("F1-Score", eval_metrics.get("f1", 0.0)),
        ("Precision", eval_metrics.get("precision", 0.0)),
        ("Accuracy", eval_metrics.get("accuracy", 0.0)),
    ]
    df = pd.DataFrame(metric_order, columns=["Metric", "Score"])
    palette = [COLOR_PURPLE, COLOR_BLUE, COLOR_TEAL, "#0284C7", "#7C3AED", "#64748B"]
    fig = go.Figure(
        go.Bar(
            x=df["Score"],
            y=df["Metric"],
            orientation="h",
            text=df["Score"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            marker_color=palette,
            cliponaxis=False,
        )
    )
    fig.update_xaxes(range=[0, 1.12], title="Evaluation Score")
    fig.update_yaxes(title="", autorange="reversed")
    return _apply_light_layout(fig, title, height=310)


def build_probability_gauge(probability: float, threshold: float = 0.5) -> go.Figure:
    """Interactive Plotly gauge showing predicted probability (%) vs. the model's 0.50 decision threshold."""
    pct = round(probability * 100.0, 2)
    thresh_pct = round(threshold * 100.0, 1)
    bar_color = COLOR_CORAL if probability >= threshold else COLOR_TEAL

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": TEXT_COLOR}},
            title={"text": f"Estimated Probability (Threshold: {thresh_pct:.0f}%)", "font": {"size": 14, "color": MUTED_TEXT}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, thresh_pct], "color": "#CCFBF1"},
                    {"range": [thresh_pct, 100], "color": "#FFE4E6"},
                ],
                "threshold": {
                    "line": {"color": COLOR_PURPLE, "width": 3},
                    "thickness": 0.80,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_COLOR),
        height=260,
        margin=dict(l=25, r=25, t=48, b=15),
    )
    return fig


def build_lifestyle_profile_chart(payload: dict) -> go.Figure:
    """Visual summary of numeric lifestyle scales entered by the student (no causal/importance claims)."""
    items = [
        ("Academic Pressure (0–5)", float(payload["academic_pressure"]) / 5.0 * 100.0, f"{payload['academic_pressure']:.0f} / 5"),
        ("Financial Stress (1–5)", float(payload["financial_stress"]) / 5.0 * 100.0, f"{payload['financial_stress']:.0f} / 5"),
        ("Study Satisfaction (0–5)", float(payload["study_satisfaction"]) / 5.0 * 100.0, f"{payload['study_satisfaction']:.0f} / 5"),
        ("Work/Study Hours (0–24h)", min(float(payload["work_study_hours"]) / 16.0 * 100.0, 100.0), f"{payload['work_study_hours']:.0f} hrs/day"),
        ("CGPA (0–10)", float(payload["cgpa"]) / 10.0 * 100.0, f"{payload['cgpa']:.2f} / 10"),
    ]
    df = pd.DataFrame(items, columns=["Indicator", "ScalePct", "Display"])
    colors = [COLOR_CORAL, "#FB7185", COLOR_TEAL, COLOR_PURPLE, COLOR_BLUE]

    fig = go.Figure(
        go.Bar(
            x=df["ScalePct"],
            y=df["Indicator"],
            orientation="h",
            text=df["Display"],
            textposition="outside",
            marker_color=colors,
            cliponaxis=False,
        )
    )
    fig.update_xaxes(range=[0, 118], title="Relative Position on Input Scale (%)")
    fig.update_yaxes(title="", autorange="reversed")
    return _apply_light_layout(fig, "Your Entered Lifestyle & Academic Snapshot", height=270)


def build_class_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Donut/bar breakdown of predicted classes in stored API prediction history."""
    counts = (
        df["risk_class"]
        .value_counts()
        .reindex(["Lower Risk (0)", "Elevated Risk (1)"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Predicted Class", "Count"]
    total = max(int(counts["Count"].sum()), 1)
    counts["Text"] = counts["Count"].map(lambda c: f"{c} ({c / total * 100:.1f}%)")

    fig = px.bar(
        counts,
        x="Predicted Class",
        y="Count",
        color="Predicted Class",
        text="Text",
        color_discrete_map={"Lower Risk (0)": COLOR_TEAL, "Elevated Risk (1)": COLOR_CORAL},
    )
    fig.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
    fig.update_yaxes(range=[0, max(int(counts["Count"].max()) * 1.25, 2)])
    return _apply_light_layout(fig, "Predicted Class Distribution (Saved History)", height=340)


def build_probability_histogram(df: pd.DataFrame, threshold: float = 0.5) -> go.Figure:
    """Histogram of predicted probabilities with the model's 0.50 decision threshold marked."""
    fig = px.histogram(
        df,
        x="predicted_probability",
        nbins=15,
        color="risk_class",
        color_discrete_map={"Lower Risk (0)": COLOR_TEAL, "Elevated Risk (1)": COLOR_CORAL},
        labels={"predicted_probability": "Predicted Probability P(Depression = 1)", "risk_class": "Class"},
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=COLOR_PURPLE,
        annotation_text=f"Decision Threshold ({threshold:.2f})",
        annotation_position="top right",
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(title="Saved Records")
    return _apply_light_layout(fig, "Predicted Probability Distribution", height=340)


def build_activity_over_time_chart(df: pd.DataFrame) -> go.Figure:
    """Plot prediction counts grouped into time buckets from actual saved timestamps."""
    time_df = df.dropna(subset=["created_at"]).copy()
    if time_df.empty:
        return _apply_light_layout(go.Figure(), "Prediction Activity Over Time", height=310)

    span_hours = (time_df["created_at"].max() - time_df["created_at"].min()).total_seconds() / 3600.0
    if span_hours <= 2.0:
        freq, bucket_label = "min", "Time (Minute UTC)"
    elif span_hours <= 72.0:
        freq, bucket_label = "h", "Time (Hour UTC)"
    else:
        freq, bucket_label = "D", "Date (UTC)"

    time_df["bucket"] = time_df["created_at"].dt.floor(freq)
    grouped = (
        time_df.groupby("bucket")
        .agg(predictions=("id", "count"))
        .reset_index()
        .sort_values("bucket")
    )

    fig = go.Figure(
        go.Bar(
            x=grouped["bucket"],
            y=grouped["predictions"],
            name="Predictions",
            marker_color=COLOR_BLUE,
        )
    )
    fig.update_xaxes(title=bucket_label)
    fig.update_yaxes(title="Saved Predictions", dtick=1 if grouped["predictions"].max() <= 10 else None)
    return _apply_light_layout(fig, "Prediction Activity Over Time", height=310)


def build_saved_category_breakdown_chart(df: pd.DataFrame, col: str, title: str) -> go.Figure:
    """Summarize average predicted probability and record count across a returned categorical field."""
    grouped = (
        df.groupby(col, dropna=False)
        .agg(records=("id", "count"), mean_prob_pct=("predicted_probability", lambda s: float(s.mean() * 100.0)))
        .reset_index()
        .sort_values("mean_prob_pct", ascending=False)
    )
    grouped["label"] = grouped.apply(lambda r: f"{r['mean_prob_pct']:.1f}% (n={int(r['records'])})", axis=1)

    fig = px.bar(
        grouped,
        x="mean_prob_pct",
        y=col,
        orientation="h",
        text="label",
        color="mean_prob_pct",
        color_continuous_scale=["#0D9488", "#2563EB", "#6D28D9", "#F43F5E"],
        range_color=[0, 100],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(range=[0, 122], title="Mean Predicted Probability (%)")
    fig.update_yaxes(title="", autorange="reversed")
    return _apply_light_layout(fig, title, height=300)


def build_local_explanation_chart(contributions: list[dict]) -> go.Figure:
    """Render top closed-form local log-odds feature contributions for a prediction."""
    df = pd.DataFrame(contributions).head(8).copy()
    df = df.sort_values("log_odds_contribution", ascending=True)
    colors = [COLOR_CORAL if v > 0 else COLOR_TEAL for v in df["log_odds_contribution"]]
    labels = [f"{r['feature']} ({str(r.get('input_value', ''))[:16]})" for _, r in df.iterrows()]
    fig = go.Figure(
        go.Bar(
            x=df["log_odds_contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df["log_odds_contribution"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(x=0.0, line_color="#64748B", line_width=1.2)
    max_abs = max(float(df["log_odds_contribution"].abs().max()), 0.5)
    fig.update_xaxes(range=[-max_abs * 1.35, max_abs * 1.35], title="Log-Odds Contribution (vs. Training Baseline)")
    fig.update_yaxes(title="")
    return _apply_light_layout(fig, "Local Model Explanation (Log-Odds Contributors — Associational Only)", height=320)


def build_model_comparison_chart(benchmarks: list[dict]) -> go.Figure:
    """Compare benchmarked Phase 4 models on 5-fold CV and Validation ROC-AUC."""
    df = pd.DataFrame([b for b in benchmarks if b.get("model") != "DummyClassifier"]).sort_values("cv_roc_auc", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["model"],
            x=df["cv_roc_auc"],
            orientation="h",
            name="5-Fold Train CV ROC-AUC",
            marker_color=COLOR_BLUE,
            text=df["cv_roc_auc"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["model"],
            x=df["val_roc_auc"],
            orientation="h",
            name="Development Validation ROC-AUC",
            marker_color=COLOR_TEAL,
            text=df["val_roc_auc"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(range=[0.81, 0.905], title="ROC-AUC")
    return _apply_light_layout(fig, "Phase 4 Model Benchmarking (feature_mode='v2', Dev Pool Only)", height=380)


def build_roc_pr_curves_chart(roc_data: dict, pr_data: dict, roc_auc: float, pr_auc: float) -> go.Figure:
    """Side-by-side Plotly ROC and Precision-Recall curve for Validation evaluation."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Validation ROC (AUC={roc_auc:.4f})", f"Validation PR (AP={pr_auc:.4f})"))
    fig.add_trace(go.Scatter(x=roc_data["x"], y=roc_data["y"], mode="lines", line=dict(color=COLOR_BLUE, width=2.5), name="ROC"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#94A3B8", dash="dash"), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=pr_data["x"], y=pr_data["y"], mode="lines", line=dict(color=COLOR_PURPLE, width=2.5), name="PR"), row=1, col=2)
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_layout(showlegend=False)
    return _apply_light_layout(fig, "Validation Discrimination Curves (n = 4,464)", height=360)


def build_calibration_chart(cal_curve: dict, brier: float) -> go.Figure:
    """Interactive Plotly reliability diagram for LogisticRegression_v2 on Validation."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#94A3B8", dash="dash"), name="Perfect Calibration"))
    fig.add_trace(
        go.Scatter(
            x=cal_curve["mean_predicted"],
            y=cal_curve["fraction_positive"],
            mode="lines+markers",
            line=dict(color=COLOR_BLUE, width=2.5),
            marker=dict(size=8),
            name=f"LogisticRegression_v2 (Brier={brier:.4f})",
        )
    )
    fig.update_xaxes(range=[0, 1], title="Mean Predicted Probability")
    fig.update_yaxes(range=[0, 1], title="Observed Positive Rate")
    return _apply_light_layout(fig, "Probability Calibration Reliability Diagram (n = 4,464)", height=340)


def build_threshold_tradeoff_chart(sweep: list[dict], selected_threshold: float = 0.40) -> go.Figure:
    """Plot Precision, Recall, F1, and Balanced Accuracy across decision thresholds."""
    df = pd.DataFrame(sweep)
    fig = go.Figure()
    for col, label, color in [
        ("val_precision", "Precision", COLOR_BLUE),
        ("val_recall", "Recall", COLOR_CORAL),
        ("val_f1", "F1-Score", COLOR_TEAL),
        ("val_balanced_acc", "Balanced Accuracy", COLOR_PURPLE),
    ]:
        fig.add_trace(go.Scatter(x=df["threshold"], y=df[col], mode="lines+markers", name=label, line=dict(color=color, width=2.2)))
    fig.add_vline(
        x=selected_threshold,
        line_dash="dot",
        line_color=TEXT_COLOR,
        annotation_text=f"Selected ({selected_threshold:.2f})",
        annotation_position="top right",
    )
    fig.update_xaxes(title="Decision Probability Threshold")
    fig.update_yaxes(range=[0.65, 1.0], title="Validation Metric Score")
    return _apply_light_layout(fig, "Decision Threshold Trade-Off Curve (X_val, n = 4,464)", height=360)


def build_confusion_matrix_chart(cm: dict, threshold: float = 0.40) -> go.Figure:
    """Plotly heatmap confusion matrix for Validation predictions."""
    z = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
    text = [
        [f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"],
        [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred Lower (0)", "Pred Elevated (1)"],
            y=["Actual Lower (0)", "Actual Elevated (1)"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_light_layout(fig, f"Validation Confusion Matrix (n = 4,464, thr = {threshold:.2f})", height=320)


def build_global_importance_chart(perm_list: list[dict]) -> go.Figure:
    """Horizontal bar chart of validation permutation ROC-AUC importance."""
    df = pd.DataFrame(perm_list).sort_values("roc_auc_drop_mean", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["roc_auc_drop_mean"],
            y=df["feature"],
            orientation="h",
            error_x=dict(type="data", array=df["roc_auc_drop_std"], visible=True),
            marker_color=COLOR_PURPLE,
            text=df["roc_auc_drop_mean"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(range=[-0.005, max(float(df["roc_auc_drop_mean"].max()) * 1.25, 0.18)], title="Mean Validation ROC-AUC Drop")
    return _apply_light_layout(fig, "Global Validation Permutation Importance (n = 4,464)", height=380)
