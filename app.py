import streamlit as st
import plotly.express as px
from data_prep import load_data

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
    {1: "1 - Graduate school", 2: "2 - University", 3: "3 - High school", 4: "4 - Others"}
)
labelled["MARRIAGE"] = labelled["MARRIAGE"].replace({1: "Married", 2: "Single", 3: "Others"})


def kpi_card(label, value, gradient):
    st.markdown(
        f"""
        <div style="background:{gradient}; padding:18px 20px; border-radius:14px; color:white; margin-bottom:16px;">
            <div style="font-size:0.85rem; opacity:0.85;">{label}</div>
            <div style="font-size:2rem; font-weight:700;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# title and caption
st.title("CreditLens View")
st.caption("Educational analysis of 2005 Taiwanese credit card data. Not a real lending decision tool.")

# KPI tiles
overall_rate = df["default payment next month"].mean()
col1, col2, col3, col4 = st.columns(4)
with col1:
    kpi_card("Clients", f"{len(df):,}", "linear-gradient(135deg, #3B82F6, #2563EB)")
with col2:
    kpi_card("Overall default rate", f"{overall_rate:.2%}", "linear-gradient(135deg, #F43F5E, #BE123C)")
with col3:
    kpi_card("Avg credit limit (NT$)", f"{df['LIMIT_BAL'].mean():,.0f}", "linear-gradient(135deg, #10B981, #047857)")
with col4:
    kpi_card("Avg age", f"{df['AGE'].mean():.1f}", "linear-gradient(135deg, #8B5CF6, #6D28D9)")

# chart and group sizes
left, right = st.columns([2, 1])

with left:
    with st.container(border=True):
        st.subheader("Default rate by group")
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
        summary = df.groupby(column)["default payment next month"].agg(["mean", "count"])
        summary = summary.rename(columns={"mean": "default rate", "count": "clients"})

        fig = px.line(
            summary.reset_index(),
            x=column,
            y="default rate",
            markers=True,
            hover_data={"clients": ":,"},
        )
        fig.update_traces(
            line=dict(color="#4DA3FF", width=3),
            marker=dict(size=9),
            fill="tozeroy",
            fillcolor="rgba(77,163,255,0.15)",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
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
        st.plotly_chart(fig, use_container_width=True)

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
    sex = c1.multiselect("Sex", sorted(labelled["SEX"].unique()))
    education = c2.multiselect("Education", sorted(labelled["EDUCATION"].unique()))
    pay = c3.multiselect("Repayment status (latest month)", sorted(labelled["PAY_0"].unique()))
    marriage = c4.multiselect("Marital status", sorted(labelled["MARRIAGE"].unique()))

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
        seg_rate = segment["default payment next month"].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Clients in segment", f"{len(segment):,}")
        m2.metric("Segment default rate", f"{seg_rate:.2%}")
        m3.metric("Vs overall", f"{(seg_rate - overall_rate) * 100:+.1f} pts")
        if len(segment) < 100:
            st.caption("Small segment: treat this rate with caution.")

# sample data
with st.expander("View sample data"):
    st.dataframe(df.head(20))