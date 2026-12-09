from sklearn.model_selection import train_test_split
from data_prep import load_data
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

df = load_data()

features = ["MONTHS_LATE", "PAY_0", "UTILISATION", "LIMIT_BAL"]
X = df[features]
y = df["default payment next month"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)
print("Default rate in training set:", y_train.mean())
print("Default rate in test set:", y_test.mean())
print("Baseline accuracy (predict nobody defaults):", 1 - y_test.mean())

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = (predictions == y_test).mean()
print("Model accuracy:", accuracy)
print("Share of test clients predicted to default:", predictions.mean())

print(confusion_matrix(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))

probabilities = model.predict_proba(X_test)[:, 1]

for threshold in [0.5, 0.4, 0.3, 0.2]:
    flagged = probabilities >= threshold
    print(
        f"Threshold {threshold}: "
        f"recall {recall_score(y_test, flagged):.2f}, "
        f"precision {precision_score(y_test, flagged):.2f}, "
        f"flagged {flagged.mean():.1%} of clients"
    )

print("ROC-AUC:", roc_auc_score(y_test, probabilities))

coefficients = model.named_steps["logisticregression"].coef_[0]

for name, value in zip(features, coefficients):
    print(f"{name}: {value:.3f}")


def test_features(feature_list):
    m = make_pipeline(StandardScaler(), LogisticRegression())
    m.fit(X_train[feature_list], y_train)
    probs = m.predict_proba(X_test[feature_list])[:, 1]
    return roc_auc_score(y_test, probs)


print("MONTHS_LATE only:", test_features(["MONTHS_LATE"]))
print("PAY_0 only:", test_features(["PAY_0"]))
print("MONTHS_LATE + PAY_0:", test_features(["MONTHS_LATE", "PAY_0"]))
print("Without UTILISATION:", test_features(["MONTHS_LATE", "PAY_0", "LIMIT_BAL"]))
print("All four:", test_features(features))


def cv_auc(feature_list):
    m = make_pipeline(StandardScaler(), LogisticRegression())
    scores = cross_val_score(m, X_train[feature_list], y_train, cv=5, scoring="roc_auc")
    return scores.mean(), scores.std()


for label, cols in [
    ("MONTHS_LATE only", ["MONTHS_LATE"]),
    ("MONTHS_LATE + LIMIT_BAL", ["MONTHS_LATE", "LIMIT_BAL"]),
    ("MONTHS_LATE + PAY_0 + LIMIT_BAL", ["MONTHS_LATE", "PAY_0", "LIMIT_BAL"]),
    ("All four", features),
]:
    mean, spread = cv_auc(cols)
    print(f"{label}: {mean:.3f} (+/- {spread:.3f})")


final_features = ["MONTHS_LATE", "LIMIT_BAL"]
final_model = make_pipeline(StandardScaler(), LogisticRegression())
final_model.fit(X_train[final_features], y_train)
final_probs = final_model.predict_proba(X_test[final_features])[:, 1]

print("FINAL MODEL ROC-AUC on test set:", roc_auc_score(y_test, final_probs))
for threshold in [0.4, 0.3, 0.2]:
    flagged = final_probs >= threshold
    print(
        f"Threshold {threshold}: "
        f"recall {recall_score(y_test, flagged):.2f}, "
        f"precision {precision_score(y_test, flagged):.2f}, "
        f"flagged {flagged.mean():.1%} of clients"
    )

from sklearn.model_selection import cross_val_score

pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
more_features = ["LIMIT_BAL"] + pay_cols

train_df = df.loc[y_train.index]
model = make_pipeline(StandardScaler(), LogisticRegression())
scores = cross_val_score(
    model, train_df[more_features], y_train, cv=5, scoring="roc_auc"
)
print(scores.mean())

train_df = df.loc[y_train.index].copy()
train_df["MAX_DELAY"] = train_df[pay_cols].max(axis=1).clip(lower=0)

features = ["MONTHS_LATE", "LIMIT_BAL", "MAX_DELAY"]
model = make_pipeline(StandardScaler(), LogisticRegression())
scores = cross_val_score(model, train_df[features], y_train, cv=5, scoring="roc_auc")
print(scores.mean())

train_df["PAID_RATIO"] = (
    train_df["PAY_AMT1"] / train_df["BILL_AMT2"].clip(lower=1)
).clip(upper=1)

features = ["MONTHS_LATE", "LIMIT_BAL", "PAID_RATIO"]
model = make_pipeline(StandardScaler(), LogisticRegression())
scores = cross_val_score(model, train_df[features], y_train, cv=5, scoring="roc_auc")
print(scores.mean())

from sklearn.ensemble import HistGradientBoostingClassifier

all_features = (
    ["LIMIT_BAL"]
    + pay_cols
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
gb = HistGradientBoostingClassifier(random_state=42)
scores = cross_val_score(gb, train_df[all_features], y_train, cv=5, scoring="roc_auc")
print(scores.mean())

gb.fit(train_df[all_features], y_train)

test_df = df.loc[y_test.index]
test_probs_gb = gb.predict_proba(test_df[all_features])[:, 1]
print(roc_auc_score(y_test, test_probs_gb))

for t in [0.4, 0.3, 0.2]:
    flagged = test_probs_gb >= t
    print(
        t,
        recall_score(y_test, flagged),
        precision_score(y_test, flagged),
        flagged.mean(),
    )
