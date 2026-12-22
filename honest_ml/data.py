from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import numpy as np

def load_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    X, y = load_breast_cancer(return_X_y = True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size =0.2, stratify=y, random_state =42 )
    
    return X_train, X_test, y_train, y_test
    