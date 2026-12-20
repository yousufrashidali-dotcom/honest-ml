from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from metrics import majority_baseline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X = data.data
y = data.target

print("X shape:", X.shape)
print("y shape:", y.shape)
print("First 10 labels:", y[:10])
print("Benign:", (y == 1).sum())
print("Malignant:", (y == 0).sum())



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size =0.2, random_state = 42, stratify =y )
print("Train rows:", len(X_train))
print("Test rows:", len(X_test))
print("Benign share in train:", round(y_train.mean(), 3))
print("Benign share in test:", round(y_test.mean(), 3))


print("Accuracy when prediciting the most common value:", round(majority_baseline(y_train, y_test),3))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = LogisticRegression(max_iter = 10000)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)
print("First 10 predictions:", predictions[:10])
print("First 10 true labels:", y_test[:10])
print("Logistic regression accuracy:", round(model.score(X_test_scaled, y_test), 3))

missed_cancers = ((y_test == 0) & (predictions == 1)).sum()
false_alarms = ((y_test == 1) & (predictions == 0)).sum()
print("Missed cancers:", missed_cancers)
print("False alarms:", false_alarms)

total_cancers = (y_test == 0).sum()
caught = total_cancers - missed_cancers
print("Recall for cancer:", round(caught / total_cancers, 3))

called_cancer = (predictions == 0).sum()
print("Preccision for cancer:", round((called_cancer-false_alarms) / called_cancer, 3))

print("Area:", X_train_scaled[:, 3].min(), "to", X_train_scaled[:, 3].max())
print("Smoothness:", X_train_scaled[:, 4].min(), "to", X_train_scaled[:, 4].max())

print("Training steps:", model.n_iter_[0])


