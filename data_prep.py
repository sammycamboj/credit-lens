import pandas as pd


def load_data():
    # header=1 skips the extra label row above the real column names
    df = pd.read_excel("data/default_of_credit_card_clients.xls", header=1)

    # codes the data dictionary doesn't define get lumped into "Other"
    df["EDUCATION"] = df["EDUCATION"].replace([0, 5, 6], 4)
    df["MARRIAGE"] = df["MARRIAGE"].replace(0, 3)
    df["SEX"] = df["SEX"].replace({1: "Male", 2: "Female"})

    # latest bill / limit, negative means a credit balance
    df["UTILISATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]

    # PAY > 0 means that many months late, so count the late months
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df["MONTHS_LATE"] = (df[pay_cols] > 0).sum(axis=1)
    return df
