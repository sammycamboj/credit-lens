import streamlit as st
import plotly.express as px
from data_prep import load_data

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

# load data
df = load_data()

# create labelled copy for display
labelled = df.copy()
labelled["SEX"] = labelled["SEX"].replace({1: "Male", 2: "Female"})
labelled["EDUCATION"] = labelled["EDUCATION"].replace(
    {
        1: "1 - Graduate school",
        2: "2 - University",
        3: "3 - High school",
        4: "4 - Others",
    }
)
labelled["MARRIAGE"] = labelled["MARRIAGE"].replace(
    {1: "Married", 2: "Single", 3: "Others"}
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
        summary = labelled.groupby(group_cols)["default payment next month"].agg(
            ["mean", "count"]
        )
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

        fig = px.line(
            shown.reset_index(),
            x=column,
            y="default rate",
            color=split,
            markers=True,
            hover_data={"clients": ":,"},
            labels={column: choice, "default rate": "Default rate"},
            color_discrete_sequence=["#4DA3FF", "#F43F5E", "#10B981", "#8B5CF6"],
        )
        if split is None:
            fig.update_traces(
                line=dict(color="#4DA3FF", width=3),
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
            legend=dict(orientation="h", y=-0.2),
            font_color="#E8EAF6",
            margin=dict(l=0, r=0, t=10, b=0),
            height=380,
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(
            tickformat=".0%",
            hoverformat=".1%",
            gridcolor="rgba(255,255,255,0.08)",
            rangemode="tozero",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with right:
    with st.container(border=True):
        st.subheader("Group sizes")
        st.dataframe(
            summary.style.format({"default rate": "{:.1%}", "clients": "{:,}"}),
            use_container_width=True,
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
