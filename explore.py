# scratch file to explore and understand the data before building the model
import pandas as pd

from data_prep import load_data

df = load_data()
print(df.head())
print(df[["AGE", "LIMIT_BAL"]].describe())
df["AGE_BAND"] = pd.cut(df["AGE"], bins=[20, 30, 40, 50, 60, 80])
print(df.groupby("AGE_BAND")["default payment next month"].agg(["mean", "count"]))

df["LIMIT_BAND"] = pd.cut(
    df["LIMIT_BAL"], bins=[0, 50000, 100000, 200000, 300000, 1000000]
)
print(df.groupby("LIMIT_BAND")["default payment next month"].agg(["mean", "count"]))

df["UTILISATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
print(df["UTILISATION"].describe())
print("Below zero:", (df["UTILISATION"] < 0).sum())
print("Above one:", (df["UTILISATION"] > 1).sum())

df["UTIL_BAND"] = pd.cut(
    df["UTILISATION"],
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
print(
    df.groupby("UTIL_BAND", observed=True)["default payment next month"].agg(
        ["mean", "count"]
    )
)

pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
df["MONTHS_LATE"] = (df[pay_cols] > 0).sum(axis=1)
print(df.groupby("MONTHS_LATE")["default payment next month"].agg(["mean", "count"]))

""" print(df.shape)
df.info()

print(df.isna().sum())

df["EDUCATION"] = df["EDUCATION"].replace([0, 5, 6], 4) # merge the uncatergorized values into one category (other)
print(df["EDUCATION"].value_counts())

df["MARRIAGE"] = df["MARRIAGE"].replace([0], 3) # merge the uncatergorized values into one category (other)
print(df["MARRIAGE"].value_counts())

print(df["PAY_0"].value_counts().sort_index())

print(df["default payment next month"].mean())

print(df.groupby("EDUCATION")["default payment next month"].mean())

print(df.groupby("PAY_0")["default payment next month"].mean())

rates = df.groupby("PAY_0")["default payment next month"].mean()
counts = df["PAY_0"].value_counts().sort_index()
ax = rates.plot(kind="bar")
ax.bar_label(ax.containers[0], labels=counts.values)
plt.title("Default Payment Rate by Repayment Status")
plt.xlabel("Repayment status, most recent month (1+ = months late)")
plt.ylabel("Default Payment Rate")
plt.show() """
