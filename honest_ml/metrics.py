from collections import Counter
import numpy as np

def accuracy(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Input list y_true has length {} while y_pred has length {}. Both lists must have the same length.".format(len(y_true), len(y_pred)))
    if len(y_pred) == 0 :
        raise ValueError("Input lists must not be empty.")
    matches = sum(t == p for t, p in zip(y_true, y_pred))
    
    return matches / len(y_pred)

def majority_baseline(y_train, y_test):

    if len(y_train) == 0:
        raise ValueError("Training list must not be empty.")
    
    if len(y_test) == 0:
        raise ValueError("Testing list must not be empty.")

    common = Counter(y_train)

    max_count = max(common.values())

    label = min(k for k, v in common.items() if v == max_count)

    y_preds = [label] * len(y_test)

    return accuracy(y_test, y_preds)

def bootstrap_ci(y_true, y_pred, metric, n_boot=1000, seed=0):
    """95% bootstrap interval for metric(y_true, y_pred), resampling patients."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(metric(y_true[idx], y_pred[idx]))
        
        
    low, high = np.percentile(scores, [2.5, 97.5])
    return low, high

def paired_bootstrap_diff(y_true, pred_a, pred_b, metric, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
        
    low, high = np.percentile(diffs, [2.5, 97.5])
    
    return low, high