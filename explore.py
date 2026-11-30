# scratch file to explore and understand the data before building the model

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_excel("data/default_of_credit_card_clients.xls", header=1)
print(df.head())

print(df.shape)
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
plt.show()