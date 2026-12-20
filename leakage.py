import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Random measurements and coin-flip labels
rng = np.random.default_rng(42)
X = rng.normal(size=(200, 5000))
y = rng.integers(0, 2, size=200)

# 1. Split data first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42, stratify=y
)

# 2. Select features using training data only
selector = SelectKBest(k=20)

X_train_best = selector.fit_transform(X_train, y_train)

# 3. Apply the same selected features to test data
X_test_best = selector.transform(X_test)

# 4. Train model
model = LogisticRegression()
model.fit(X_train_best, y_train)

# 5. Evaluate
print("Test accuracy:", model.score(X_test_best, y_test))