from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from metrics import majority_baseline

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