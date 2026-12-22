import numpy as np
from sklearn.metrics import make_scorer, recall_score, precision_score
from honest_ml.data import load_split
from sklearn.model_selection import  StratifiedKFold, cross_val_score

def cancer_cv_scores(model, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cancer_recall = make_scorer(recall_score, pos_label=0)
    cancer_precision = make_scorer(precision_score, pos_label=0)
    
    folds = StratifiedKFold(n_splits=5, shuffle =True, random_state =0)
    
    recall_scores = cross_val_score(model, X, y, cv= folds, scoring = cancer_recall)
    precision_scores = cross_val_score(model, X, y, cv= folds, scoring = cancer_precision)
    
    return recall_scores, precision_scores
    
    