from collections import Counter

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
