import numpy as np
from sklearn.dummy import DummyClassifier
from honest_ml.validation import cancer_cv_scores

def test_cv_scores_model_that_always_says_cancer():
    X = np.zeros((20, 1))                
    y = np.array([0] * 5 + [1] * 15)     # 5 cancers, 15 healthy
    model = DummyClassifier(strategy="constant", constant=0)

    recall, precision = cancer_cv_scores(model, X, y)

    assert np.all(recall == 1)
    assert np.all(precision == 1/4)