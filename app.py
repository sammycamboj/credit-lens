import streamlit as st
import plotly.express as px
import pandas as pd
from data_prep import load_data
from credit_model import FEATURES, train_model
from sklearn.metrics import precision_score, recall_score, roc_auc_score

BLUE = "#4DA3FF"
GREEN = "#34D399"
PURPLE = "#A78BFA"

st.set_page_config(page_title="CreditLens", layout="wide")

# card styling
st.markdown(
    """
    <style>
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1E2340;
        border: none;
        border-radius: 16px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return train_model()


# load data
@st.cache_data
def get_data():
    return load_data()


df = get_data()

# create labelled copy for display
labelled = df.copy()
labelled["SEX"] = labelled["SEX"].replace({1: "Male", 2: "Female"})
labelled["EDUCATION"] = labelled["EDUCATION"].replace(
    {
        1: "Graduate School",
        2: "University",
        3: "High School",
        4: "Other",
    }
)
labelled["MARRIAGE"] = labelled["MARRIAGE"].replace(
    {1: "Married", 2: "Single", 3: "Others"}
)
labelled["UTIL_BAND"] = pd.cut(
    labelled["UTILISATION"],
    bins=[-1, 0, 0.3, 0.6, 0.9, 1.0, 7],
    labels=[
        "Credit balance",
        "0-30%",
        "30-60%",
        "60-90%",
        "90-100%",
        "At or over limit",
    ],
    right=False,
)
labelled["LIMIT_BAND"] = pd.cut(
    labelled["LIMIT_BAL"],
    bins=[0, 50000, 100000, 200000, 300000, 1000000],
    labels=["Up to 50k", "50k-100k", "100k-200k", "200k-300k", "300k+"],
)
labelled["AGE_BAND"] = pd.cut(
    labelled["AGE"],
    bins=[20, 30, 40, 50, 60, 80],
    labels=["21-30", "31-40", "41-50", "51-60", "61+"],
)


def kpi_card(label, value, accent, note=""):
    st.markdown(
        f"""
        <div style="background:#262C52; border-left:5px solid {accent}; padding:16px 20px; border-radius:14px; min-height:118px; margin-bottom:16px; box-sizing:border-box;">
            <div style="font-size:0.85rem; color:#9AA3C7;">{label}</div>
            <div style="font-size:2rem; font-weight:700; color:{accent};">{value}</div>
            <div style="font-size:0.8rem; color:#9AA3C7;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def rate_chart(data, x, x_label, color=None, height=380):
    fig = px.line(
        data.reset_index(),
        x=x,
        y="default rate",
        color=color,
        markers=True,
        hover_data={"clients": ":,"},
        labels={x: x_label, "default rate": "Default rate"},
        color_discrete_sequence=[BLUE, GREEN, PURPLE, "#94A3B8"],
    )
    if color is None:
        fig.update_traces(
            line=dict(color=BLUE, width=3),
            marker=dict(size=9),
            fill="tozeroy",
            fillcolor="rgba(77,163,255,0.15)",
        )
    else:
        fig.update_traces(line=dict(width=3), marker=dict(size=9))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        font_color="#E8EAF6",
        margin=dict(l=0, r=0, t=10, b=0),
        height=height,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(
        tickformat=".0%",
        hoverformat=".1%",
        gridcolor="rgba(255,255,255,0.08)",
        rangemode="tozero",
    )
    return fig


def group_table(summary, label):
    rows = ""
    max_rate = max(summary["default rate"].max(), 0.01)
    for key, row in summary.iterrows():
        name = " / ".join(str(k) for k in key) if isinstance(key, tuple) else str(key)
        width = row["default rate"] / max_rate * 100
        rows += (
            "<tr>"
            f"<td style='padding:7px 8px; color:#E8EAF6;'>{name}</td>"
            "<td style='padding:7px 8px; width:48%;'>"
            "<div style='display:flex; align-items:center; gap:8px;'>"
            "<div style='flex:1; background:#14172B; border-radius:6px; height:8px;'>"
            f"<div style='width:{width:.0f}%; background:{PURPLE}; height:8px; border-radius:6px;'></div>"
            "</div>"
            f"<span style='color:#E8EAF6; font-size:0.85rem; min-width:46px; text-align:right;'>{row['default rate']:.1%}</span>"
            "</div></td>"
            f"<td style='padding:7px 8px; text-align:right; color:#9AA3C7; font-size:0.85rem;'>{int(row['clients']):,}</td>"
            "</tr>"
        )
    html = (
        "<div style='max-height:380px; overflow-y:auto;'>"
        "<table style='width:100%; border-collapse:collapse;'>"
        "<thead><tr style='color:#9AA3C7; font-size:0.8rem; text-align:left;'>"
        f"<th style='padding:7px 8px;'>{label}</th>"
        "<th style='padding:7px 8px;'>Default rate</th>"
        "<th style='padding:7px 8px; text-align:right;'>Clients</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# title and caption
st.title("CreditLens View")
st.caption(
    "Educational analysis of 2005 Taiwanese credit card data. Not a real lending decision tool."
)

# KPI tiles
overall_rate = df["default payment next month"].mean()
col1, col2, col3, col4 = st.columns(4)
with col1:
    kpi_card("Clients", f"{len(df):,}", BLUE)
with col2:
    kpi_card("Overall default rate", f"{overall_rate:.2%}", PURPLE)
with col3:
    kpi_card("Avg credit limit (NT$)", f"{df['LIMIT_BAL'].mean():,.0f}", GREEN)
with col4:
    kpi_card("Avg age", f"{df['AGE'].mean():.1f}", BLUE)

# chart and group sizes
left, right = st.columns([2, 1])

with left:
    with st.container(border=True):
        st.subheader("Default rate by group")
        controls, info = st.columns([2, 1])

        with controls:
            options = {
                "Repayment status: Sep (latest)": "PAY_0",
                "Repayment status: Aug": "PAY_2",
                "Repayment status: Jul": "PAY_3",
                "Repayment status: Jun": "PAY_4",
                "Repayment status: May": "PAY_5",
                "Repayment status: Apr": "PAY_6",
                "Education": "EDUCATION",
                "Marital status": "MARRIAGE",
                "Sex": "SEX",
                "Age band": "AGE_BAND",
            }
            choice = st.selectbox("Group clients by", list(options.keys()))
            column = options[choice]

            split_options = {
                "None": None,
                "Sex": "SEX",
                "Education": "EDUCATION",
                "Marital status": "MARRIAGE",
            }
            split_choice = st.selectbox(
                "Split into lines by", list(split_options.keys())
            )
            split = split_options[split_choice]
            if split == column:
                split = None
            min_clients = st.slider("Hide groups smaller than (clients)", 0, 300, 30)

        group_cols = [column] if split is None else [column, split]
        summary = labelled.groupby(group_cols, observed=True)[
            "default payment next month"
        ].agg(["mean", "count"])
        summary = summary.rename(columns={"mean": "default rate", "count": "clients"})

        shown = summary[summary["clients"] >= min_clients]

        with info:
            if len(shown) == 0:
                kpi_card("Highest-risk group", "n/a", PURPLE, "No group is that large")
            else:
                top_key = shown["default rate"].idxmax()
                top_rate = shown["default rate"].max()
                top_clients = shown.loc[top_key, "clients"]
                if isinstance(top_key, tuple):
                    top_key = " / ".join(str(part) for part in top_key)
                kpi_card(
                    f"Highest-risk group ({min_clients}+ clients)",
                    f"{top_rate:.1%}",
                    PURPLE,
                    f"{top_key} · {top_clients:,} clients",
                )
        st.plotly_chart(
            rate_chart(shown, column, choice, color=split),
            use_container_width=True,
        )


with right:
    with st.container(border=True):
        st.subheader("Group sizes")
        group_table(summary, choice)

# risk indicators
left2, right2 = st.columns([2, 1])

with left2:
    with st.container(border=True):
        st.subheader("Risk indicators")
        controls2, info2 = st.columns([2, 1])

        with controls2:
            indicator_options = {
                "Credit utilisation (latest bill)": "UTIL_BAND",
                "Months late (of last 6)": "MONTHS_LATE",
                "Credit limit (NT$)": "LIMIT_BAND",
            }
            indicator_choice = st.selectbox("Indicator", list(indicator_options.keys()))
            indicator = indicator_options[indicator_choice]

        indicator_summary = labelled.groupby(indicator, observed=True)[
            "default payment next month"
        ].agg(["mean", "count"])
        indicator_summary = indicator_summary.rename(
            columns={"mean": "default rate", "count": "clients"}
        )
        indicator_reliable = indicator_summary[indicator_summary["clients"] >= 100]

        with info2:
            if len(indicator_reliable) == 0:
                kpi_card(
                    "Highest-risk group", "n/a", PURPLE, "No group has 100+ clients"
                )
            else:
                top_key = indicator_reliable["default rate"].idxmax()
                top_rate = indicator_reliable["default rate"].max()
                top_clients = indicator_reliable.loc[top_key, "clients"]
                kpi_card(
                    "Highest-risk group (100+ clients)",
                    f"{top_rate:.1%}",
                    PURPLE,
                    f"Group: {top_key} · {top_clients:,} clients",
                )

        st.plotly_chart(
            rate_chart(indicator_summary, indicator, indicator_choice),
            use_container_width=True,
        )

with right2:
    with st.container(border=True):
        st.subheader("Group sizes")
        group_table(indicator_summary, indicator_choice)

# model performance
model, y_test, test_probs = get_model()

with st.container(border=True):
    st.subheader("Model performance (held-out test set)")
    threshold = st.slider(
        "Flag clients whose estimated default probability is at least",
        0.05,
        0.60,
        0.30,
        0.05,
    )
    flagged = test_probs >= threshold
    auc = roc_auc_score(y_test, test_probs)
    recall = recall_score(y_test, flagged)
    precision = precision_score(y_test, flagged, zero_division=0)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("ROC-AUC", f"{auc:.3f}", BLUE, "Ranking ability (0.5 = coin flip)")
    with k2:
        kpi_card("Recall", f"{recall:.0%}", GREEN, "Share of defaulters caught")
    with k3:
        kpi_card(
            "Precision", f"{precision:.0%}", PURPLE, "Share of flags that are right"
        )
    with k4:
        kpi_card(
            "Clients flagged",
            f"{flagged.mean():.1%}",
            BLUE,
            "of the 6,000 test clients",
        )
    st.caption(
        "Educational model on 2005 Taiwanese data. Not a real lending decision tool."
    )

# hypothetical client
with st.container(border=True):
    st.subheader("Try a hypothetical client")
    a, b, c = st.columns(3)
    months_late = a.slider("Months late (of last 6)", 0, 6, 0)
    limit = b.slider("Credit limit (NT$)", 10000, 1000000, 150000, 10000)

    client = pd.DataFrame([[months_late, limit]], columns=FEATURES)
    prob = model.predict_proba(client)[0, 1]

    with c:
        if prob >= threshold:
            note = f"Would be flagged at the {threshold:.2f} threshold"
        else:
            note = f"Would not be flagged at the {threshold:.2f} threshold"
        kpi_card("Estimated default probability", f"{prob:.1%}", PURPLE, note)
    st.caption(
        "Illustration only. Based on a simple model of 2005 Taiwanese data, not a real lending decision."
    )

# segment explorer
with st.container(border=True):
    st.subheader("Segment explorer")
    c1, c2, c3, c4 = st.columns(4)
    pay = c3.multiselect(
        "Repayment Status (Latest Month)", sorted(labelled["PAY_0"].unique())
    )
    sex = c1.multiselect("Sex", sorted(labelled["SEX"].unique()))
    marriage = c4.multiselect("Marital status", sorted(labelled["MARRIAGE"].unique()))
    education = c2.multiselect("Education", sorted(labelled["EDUCATION"].unique()))

    segment = labelled
    if sex:
        segment = segment[segment["SEX"].isin(sex)]
    if education:
        segment = segment[segment["EDUCATION"].isin(education)]
    if pay:
        segment = segment[segment["PAY_0"].isin(pay)]
    if marriage:
        segment = segment[segment["MARRIAGE"].isin(marriage)]

    if len(segment) == 0:
        st.warning("No clients match these filters.")
    else:
        defaults = int(segment["default payment next month"].sum())
        seg_rate = segment["default payment next month"].mean()
        diff = (seg_rate - overall_rate) * 100

        donut_col, stats_col = st.columns([1, 1], gap="large")

        with donut_col:
            st.markdown(
                "<h3 style='text-align:center;'>Segment default rate</h3>",
                unsafe_allow_html=True,
            )
            labels = ["Defaulted", "Did not default"]
            fig_donut = px.pie(
                names=labels,
                values=[defaults, len(segment) - defaults],
                color=labels,
                color_discrete_map={"Defaulted": PURPLE, "Did not default": BLUE},
                hole=0.7,
            )
            fig_donut.update_traces(
                sort=False,
                textinfo="none",
                hovertemplate="%{label}: %{value:,} clients (%{percent})<extra></extra>",
            )
            fig_donut.add_annotation(
                text=f"{seg_rate:.1%}<br><span style='font-size:15px'>default rate</span>",
                showarrow=False,
                font=dict(size=44, color="#E8EAF6"),
            )
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#E8EAF6",
                margin=dict(l=0, r=0, t=0, b=0),
                height=280,
                legend=dict(
                    orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top"
                ),
            )
            st.plotly_chart(
                fig_donut, use_container_width=True, config={"displayModeBar": False}
            )

        with stats_col:
            kpi_card("Clients in segment", f"{len(segment):,}", BLUE)
            if diff <= 0:
                accent = GREEN
                note = "Below the overall rate"
            else:
                accent = PURPLE
                note = "Above the overall rate"
            kpi_card("Vs overall", f"{diff:+.1f} pts", accent, note)
            st.markdown(
                f"**{defaults:,}** of **{len(segment):,}** clients in this segment defaulted."
            )
            if len(segment) < 100:
                st.caption("Small segment: treat this rate with caution.")

# limitations
with st.container(border=True):
    st.subheader("Limitations and ethics")
    st.markdown("""
- **Not real-time data** The data is from an open-sourced dataset from Taiwan in 2005.
- **Not a lending tool.** The model is simple and has not been validated or audited for fairness.
- **Correlation is not causation.** Higher credit limits are linked to lower default rates, partly because banks consider risk when setting limits.
""")
    st.caption(
        "Data: I. Yeh, 'Default of Credit Card Clients', UCI Machine Learning Repository, 2009. "
        "https://doi.org/10.24432/C55S3H (CC BY 4.0)"
    )
