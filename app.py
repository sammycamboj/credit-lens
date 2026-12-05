import streamlit as st
from data_prep import load_data
st.set_page_config(page_title="CreditLens", layout="wide")

df = load_data()

# create labels
labelled = df.copy()
labelled["SEX"] = labelled["SEX"].replace({1: "Male", 2: "Female"})
labelled["EDUCATION"] = labelled["EDUCATION"].replace(
    {1: "1 - Graduate school", 2: "2 - University", 3: "3 - High school", 4: "4 - Others"}
)
labelled["MARRIAGE"] = labelled["MARRIAGE"].replace({1: "Married", 2: "Single", 3: "Others"})

# create title and caption
st.title("CreditLens View")
st.caption("Educational analysis of 2005 Taiwanese credit card data. Not a real lending decision tool.")

# create metrics
overall_rate = df["default payment next month"].mean()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Clients", f"{len(df):,}")
col2.metric("Overall default rate", f"{overall_rate:.2%}")
col3.metric("Avg credit limit (NT$)", f"{df['LIMIT_BAL'].mean():,.0f}")
col4.metric("Avg age", f"{df['AGE'].mean():.1f}")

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
        st.bar_chart(summary["default rate"])

with right:
    with st.container(border=True):
        st.subheader("Group sizes")
        st.dataframe(
    summary.style.format({"default rate": "{:.1%}", "clients": "{:,}"}),
    use_container_width=True,
)

with st.container(border=True):
    st.subheader("Sample of the data")
    st.dataframe(df.head(20))