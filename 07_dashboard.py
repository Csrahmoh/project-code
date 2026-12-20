from pathlib import Path

import plotly.express as px
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
XAI = ROOT / "results" / "xai_individual_prediction_lstm"
QUALITY = ROOT / "results" / "explanation_quality_lstm"

# Settings

st.set_page_config(page_title="Predictive Maintenance XAI", page_icon="🔧", layout="wide")

st.title("Predictive Maintenance — XAI Dashboard")

st.caption(
    "NASA C-MAPSS FD001 | " "LSTM (50 cycles × 17 features) | Notebooks 04 and 05 saved results"
)

# Helpers


@st.cache_data
def read_table(folder, filename):
    path = folder / filename

    if not path.is_file():
        return None

    return pd.read_csv(path)


def percent_share(values):
    values = values.abs()
    total = values.sum()
    return 100 * values / total if total > 0 else values * 0


def plot_features(frame, column, title, xlabel, count, signed=False):
    """Interactive Plotly chart for sensor contributions."""

    data = frame[["Feature", column]].copy()

    data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=[column])

    if data.empty:
        st.info("No feature values available.")
        return

    if signed:
        data = data.sort_values(column, key=lambda s: s.abs(), ascending=False)
    else:
        data = data.sort_values(column, ascending=False)

    data = data.head(count).iloc[::-1]

    if signed:

        data["Effect"] = data[column].apply(
            lambda value: "Increases RUL" if value >= 0 else "Decreases RUL"
        )

        fig = px.bar(
            data,
            x=column,
            y="Feature",
            orientation="h",
            color="Effect",
            color_discrete_map={"Increases RUL": "#258779", "Decreases RUL": "#c55c58"},
            title=title,
            labels={column: xlabel, "Feature": "Sensor"},
            hover_data={column: ":.3f", "Feature": True},
        )

        fig.add_vline(x=0, line_width=1, line_color="gray")

    else:

        fig = px.bar(
            data,
            x=column,
            y="Feature",
            orientation="h",
            title=title,
            labels={column: xlabel, "Feature": "Sensor"},
            color_discrete_sequence=["#397eb5"],
            hover_data={column: ":.3f", "Feature": True},
        )

    fig.update_layout(
        height=max(360, 42 * len(data) + 120),
        margin=dict(l=10, r=10, t=60, b=30),
        hovermode="closest",
    )

    st.plotly_chart(fig, use_container_width=True)


# Engine selection

all_predictions = read_table(XAI, "predictions_all_engines.csv")
all_contributions = read_table(QUALITY, "local_contributions_all_engines.csv")
all_quality = read_table(QUALITY, "quality_all_engines.csv")
global_table = read_table(XAI, "global_vs_local_engine_1.csv")

if all_contributions is None:

    st.error("No saved Notebook 05 explanations were found.")

    st.code(str(QUALITY), language="text")

    st.info("Run Notebook 05 to save " "local_contributions_all_engines.csv.")

    st.stop()

engine_ids = sorted(all_contributions["Engine"].unique().tolist())

engine = st.sidebar.selectbox(
    "Engine", engine_ids, index=engine_ids.index(1) if 1 in engine_ids else 0
)

top_n = st.sidebar.slider("Number of sensors", min_value=3, max_value=17, value=10)

st.sidebar.caption("The dashboard reads saved results. " "No model retraining.")

# RUL prediction

prediction = (
    all_predictions[all_predictions["Engine"] == engine] if all_predictions is not None else None
)

st.subheader(f"Engine {engine} — RUL Prediction")

if prediction is not None and not prediction.empty:

    row = prediction.iloc[0]

    predicted = float(row["LSTM_Predicted_RUL"])
    actual = float(row["Actual_RUL_Capped"])

    a, b, c = st.columns(3)

    a.metric("Predicted RUL", f"{predicted:.2f} cycles")

    b.metric("Actual RUL (capped)", f"{actual:.2f} cycles")

    c.metric("Absolute Error", f"{abs(predicted - actual):.2f} cycles")

else:
    st.warning("Prediction table is missing for this engine.")

# Load saved explanations
# Local: Notebook 05 (all engines). Global: Notebook 04 (same for every engine).

local = all_contributions[all_contributions["Engine"] == engine].drop(columns="Engine")

shap = local[["Feature", "SHAP_Local_Contribution"]]
lime = local[["Feature", "LIME_Local_Contribution"]]

comparison = None

if global_table is not None:

    comparison = global_table[
        ["Feature", "LSTM_Global_Delta_MAE", "LSTM_Global_Importance_%"]
    ].merge(local, on="Feature")

    comparison["LIME_Local_Share_%"] = percent_share(comparison["LIME_Local_Contribution"])
    comparison["SHAP_Local_Share_%"] = percent_share(comparison["SHAP_Local_Contribution"])

# 1. Global feature importance

st.divider()

st.header("1. Global Feature Importance — LSTM")

st.caption(
    "Permutation importance on test engines: "
    "change in MAE when a sensor's "
    "50-cycle history is shuffled."
)

required_global = {"Feature", "LSTM_Global_Importance_%", "LSTM_Global_Delta_MAE"}

if comparison is not None and required_global.issubset(comparison.columns):

    plot_features(
        comparison,
        "LSTM_Global_Importance_%",
        "Global Sensor Importance",
        "Relative importance (%)",
        top_n,
    )

    st.caption(
        "A larger positive Delta MAE indicates "
        "a more important feature. "
        "Negative Delta MAE values are assigned "
        "0% importance in the normalized chart."
    )

else:
    st.warning("Global feature importance results are missing.")

# 2. Local SHAP explanation

st.divider()

st.header("2. Local Explanation — SHAP")

st.caption(
    "SHAP shows how each sensor changes "
    "this engine's predicted RUL relative "
    "to a reference prediction."
)

if shap is not None and {"Feature", "SHAP_Local_Contribution"}.issubset(shap.columns):

    plot_features(
        shap,
        "SHAP_Local_Contribution",
        "SHAP — Local Sensor Contributions",
        "Contribution to RUL (cycles)",
        top_n,
        signed=True,
    )

    st.caption(
        "Positive values raise predicted RUL. "
        "Negative values lower it relative "
        "to the SHAP baseline."
    )

else:
    st.warning("Saved SHAP explanation is missing.")

# 3. Local LIME explanation

st.divider()

st.header("3. Local Explanation — LIME")

st.caption("LIME approximates the effect of each sensor " "on the same individual LSTM prediction.")

if lime is not None and {"Feature", "LIME_Local_Contribution"}.issubset(lime.columns):

    plot_features(
        lime,
        "LIME_Local_Contribution",
        "LIME — Local Sensor Contributions",
        "Approximate contribution to RUL (cycles)",
        top_n,
        signed=True,
    )

    st.caption(
        "Positive values raise estimated RUL. "
        "Negative values lower it. "
        "LIME contributions are local approximations."
    )

else:
    st.warning("Saved LIME explanation is missing.")

# 4. Global vs. local comparison

st.divider()

st.header("4. Global vs. Local — Comparison")

compare_cols = ["Feature", "LSTM_Global_Importance_%", "LIME_Local_Share_%", "SHAP_Local_Share_%"]

if comparison is not None and set(compare_cols).issubset(comparison.columns):

    chart_data = comparison[compare_cols].copy()

    chart_data = (
        chart_data.sort_values("LSTM_Global_Importance_%", ascending=False).head(top_n).iloc[::-1]
    )

    long_data = chart_data.melt(
        id_vars="Feature",
        value_vars=compare_cols[1:],
        var_name="Method",
        value_name="Relative Importance (%)",
    )

    method_names = {
        "LSTM_Global_Importance_%": "LSTM Global",
        "LIME_Local_Share_%": "LIME Local",
        "SHAP_Local_Share_%": "SHAP Local",
    }

    long_data["Method"] = long_data["Method"].replace(method_names)

    fig = px.bar(
        long_data,
        x="Relative Importance (%)",
        y="Feature",
        color="Method",
        orientation="h",
        barmode="group",
        title="Global vs. Local Feature Importance",
        color_discrete_map={
            "LSTM Global": "#397eb5",
            "LIME Local": "#258779",
            "SHAP Local": "#c55c58",
        },
        hover_data={"Relative Importance (%)": ":.2f"},
    )

    fig.update_layout(
        height=max(400, 52 * len(chart_data) + 120),
        margin=dict(l=10, r=10, t=60, b=30),
        legend_title_text="Method",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Each method is normalized separately. "
        "These percentages are for relative comparison only."
    )

    top5_global = set(comparison.nlargest(5, "LSTM_Global_Importance_%")["Feature"])

    top5_shap = set(comparison.nlargest(5, "SHAP_Local_Share_%")["Feature"])

    top5_lime = set(comparison.nlargest(5, "LIME_Local_Share_%")["Feature"])

    st.caption(
        f"Top-5 shared sensors: "
        f"Global–SHAP {len(top5_global & top5_shap)}/5 | "
        f"Global–LIME {len(top5_global & top5_lime)}/5 | "
        f"SHAP–LIME {len(top5_shap & top5_lime)}/5"
    )

else:
    st.info("Global vs. Local comparison results " "are not available.")

# 5. Explanation quality

st.divider()

st.header("5. Explanation Quality — LIME vs. SHAP")

quality_names = {
    "Top3_Change_Cycles": "Faithfulness Top-3 (cycles)",
    "Bottom3_Change_Cycles": "Faithfulness Bottom-3 (cycles)",
    "Random3_Mean_Change_Cycles": "Faithfulness Random-3 (cycles)",
    "Stability_Top5_Jaccard": "Stability (Top-5 Jaccard)",
    "Top5_Coverage_Percent": "Top-5 Coverage (%)",
}

if all_quality is not None and set(quality_names).issubset(all_quality.columns):

    st.subheader(f"Engine {engine}")

    engine_quality = all_quality[all_quality["Engine"] == engine].set_index("Method")[
        list(quality_names)
    ]

    st.dataframe(engine_quality.rename(columns=quality_names).T.round(3), use_container_width=True)

    faith_cols = list(quality_names)[:3]

    faith_data = (
        engine_quality[faith_cols]
        .reset_index()
        .melt(id_vars="Method", var_name="Group", value_name="RUL change (cycles)")
    )

    faith_data["Group"] = faith_data["Group"].replace(
        {
            "Top3_Change_Cycles": "Top 3",
            "Bottom3_Change_Cycles": "Bottom 3",
            "Random3_Mean_Change_Cycles": "Random 3 (mean)",
        }
    )

    fig = px.bar(
        faith_data,
        x="Group",
        y="RUL change (cycles)",
        color="Method",
        barmode="group",
        title=f"Faithfulness — Engine {engine}",
        color_discrete_map={"LIME": "#258779", "SHAP": "#c55c58"},
    )

    fig.update_layout(height=400, margin=dict(l=10, r=10, t=60, b=30))

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Faithfulness: the predicted RUL change when the top, "
        "bottom, or random 3 sensors are replaced by the reference. "
        "A faithful explanation has Top-3 > Random-3 > Bottom-3."
    )

    scale_data = engine_quality[["Stability_Top5_Jaccard", "Top5_Coverage_Percent"]].copy()

    scale_data["Stability_Top5_Jaccard"] *= 100

    scale_data = scale_data.reset_index().melt(
        id_vars="Method", var_name="Metric", value_name="Value (0-100)"
    )

    scale_data["Metric"] = scale_data["Metric"].replace(
        {
            "Stability_Top5_Jaccard": "Stability (Jaccard × 100)",
            "Top5_Coverage_Percent": "Top-5 Coverage (%)",
        }
    )

    fig = px.bar(
        scale_data,
        x="Metric",
        y="Value (0-100)",
        color="Method",
        barmode="group",
        range_y=[0, 105],
        title=f"Stability and Top-5 Coverage — Engine {engine}",
        color_discrete_map={"LIME": "#258779", "SHAP": "#c55c58"},
    )

    fig.update_layout(height=400, margin=dict(l=10, r=10, t=60, b=30))

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Stability: Top-5 overlap (Jaccard) after a small input noise; "
        "1 means the same top-5 sensors. "
        "Top-5 Coverage: share of the total absolute contribution "
        "explained by the top-5 sensors."
    )

    st.subheader(f"All {all_quality['Engine'].nunique()} test engines (mean ± std)")

    grouped = all_quality.groupby("Method")[list(quality_names)]
    summary = grouped.mean().round(3).astype(str) + " ± " + grouped.std(ddof=0).round(3).astype(str)

    st.dataframe(summary.rename(columns=quality_names).T, use_container_width=True)

else:
    st.info("Explanation quality results are not available. " "Run Notebook 05.")

# Footer
st.divider()

st.caption(
    "Project 8 — XAI for Predictive Maintenance | " "LSTM + LIME + SHAP | NASA C-MAPSS FD001"
)
