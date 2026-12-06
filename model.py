from sklearn.model_selection import train_test_split
from data_prep import load_data
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.metrics import roc_auc_score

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
