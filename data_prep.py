import pandas as pd


def load_data():
    df = pd.read_excel("data/default_of_credit_card_clients.xls", header=1)
    df["EDUCATION"] = df["EDUCATION"].replace([0, 5, 6], 4)
    df["MARRIAGE"] = df["MARRIAGE"].replace(0, 3)
    df["SEX"] = df["SEX"].replace({1: "Male", 2: "Female"})
    df["UTILISATION"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    return df
