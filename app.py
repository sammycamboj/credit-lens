import streamlit as st
from data_prep import load_data

df = load_data()

st.title("CreditLens View")
st.caption("Educational analysis of 2005 Taiwanese credit card data. Not a real lending decision tool.")

st.subheader("Sample of the data")
st.dataframe(df.head(20))

st.subheader("Default rate by repayment status TEST")
rates = df.groupby("PAY_0")["default payment next month"].mean()
st.bar_chart(rates)