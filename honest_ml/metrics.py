import numpy as np
from collections.abc import Callable


def accuracy(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("Input list y_true has length {} while y_pred has length {}. Both lists must have the same length.".format(len(y_true), len(y_pred)))
    if len(y_pred) == 0 :
        raise ValueError("Input lists must not be empty.")
    matches = sum(t == p for t, p in zip(y_true, y_pred))
    
    return matches / len(y_pred)

def majority_predict(y_train: list[int] | np.ndarray, n: int) ->  np.ndarray:
    if len(y_train) == 0:
        raise ValueError("Training list must not be empty.")
    majority_label = np.bincount(y_train).argmax()
    preds = np.full(n, majority_label)
    
    return preds

def majority_baseline(y_train: list[int] | np.ndarray, y_test: list[int] | np.ndarray) -> float:

    
    if len(y_test) == 0:
        raise ValueError("Testing list must not be empty.")

    y_preds = majority_predict(y_train, len(y_test))

    return accuracy(y_test, y_preds)




def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float], n_boot:int =1000, seed: int =0)-> tuple[float, float]:
    """95% bootstrap interval for metric(y_true, y_pred), resampling patients."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(metric(y_true[idx], y_pred[idx]))
        
        
    low, high = np.percentile(scores, [2.5, 97.5])
    return low, high

def paired_bootstrap_diff(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int =1000, seed:int =0)-> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
        
    low, high = np.percentile(diffs, [2.5, 97.5])
    
    return low, high