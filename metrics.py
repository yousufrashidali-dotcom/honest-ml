def accuracy(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Input list y_true has length {} while y_pred has length {}. Both lists must have the same length.".format(len(y_true), len(y_pred)))
    if len(y_pred) == 0 :
        raise ValueError("Input lists must not be empty.")
    matches = sum(t == p for t, p in zip(y_true, y_pred))
    
    return matches / len(y_pred)