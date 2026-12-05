import streamlit as st
from data_prep import load_data
st.set_page_config(page_title="CreditLens", layout="wide")

df = load_data()

st.title("CreditLens View")
st.caption("Educational analysis of 2005 Taiwanese credit card data. Not a real lending decision tool.")

overall_rate = df["default payment next month"].mean()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Clients", f"{len(df):,}")
col2.metric("Overall default rate", f"{overall_rate:.2%}")
col3.metric("Avg credit limit (NT$)", f"{df['LIMIT_BAL'].mean():,.0f}")
col4.metric("Avg age", f"{df['AGE'].mean():.1f}")

st.subheader("Default rate by group")
column = st.selectbox("Group clients by", ["PAY_0", "EDUCATION", "MARRIAGE", "SEX"])
rates = df.groupby(column)["default payment next month"].mean()
st.bar_chart(rates)

st.subheader("Sample of the data")
st.dataframe(df.head(20))