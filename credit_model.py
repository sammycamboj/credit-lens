from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data

FEATURES = ["MONTHS_LATE", "LIMIT_BAL"]


def train_model():
    df = load_data()
    X = df[FEATURES]
    y = df["default payment next month"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    return model, y_test, test_probs
