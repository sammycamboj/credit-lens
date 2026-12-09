from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from data_prep import load_data

# the two inputs for the simple, explainable model
FEATURES = ["MONTHS_LATE", "LIMIT_BAL"]


def train_model():
    df = load_data()
    X = df[FEATURES]
    y = df["default payment next month"]

    # 80/20 split. stratify keeps the default rate the same in both halves,
    # random_state makes the split the same every run
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # scaling first because limit is in the 100,000s and months late is 0-6,
    # logistic regression behaves better when features are on similar scales
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(X_train, y_train)

    # column 1 = probability of default
    test_probs = model.predict_proba(X_test)[:, 1]
    return model, y_test, test_probs


# the boosted model gets everything: limit, payment status, bill and payment amounts
BOOST_FEATURES = (
    ["LIMIT_BAL"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)


def train_boosted_model():
    df = load_data()
    y = df["default payment next month"]

    # same split settings as above, so both models are scored on the same test clients
    X_train, X_test, y_train, y_test = train_test_split(
        df[BOOST_FEATURES], y, test_size=0.2, random_state=42, stratify=y
    )

    # no scaler needed, tree models don't care about feature scale
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)

    return y_test, model.predict_proba(X_test)[:, 1]
