
from sklearn.model_selection import  StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score, precision_score
import numpy as np
from honest_ml.data import load_split
from honest_ml.models import make_scaled_lr, make_gb


X_train, X_test, y_train, y_test = load_split()

# 5 folds, each keeping the same cancer/healthy ratio
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# recall for cancer (label 0), not for label 1
cancer_recall = make_scorer(recall_score, pos_label=0)

model = LogisticRegression(max_iter=5000)  # unscaled data needs more iterations to converge
scores = cross_val_score(model, X_train, y_train, cv=folds, scoring=cancer_recall)

print("Fold recalls:", scores.round(3))
print("Mean:", scores.mean().round(3), " Std:", scores.std().round(3))


# scaler + model as one object; the scaler is refit inside every fold
scaled_model = make_scaled_lr()
scaled_scores = cross_val_score(scaled_model, X_train, y_train, cv=folds, scoring=cancer_recall)
print()

print("Scaled fold recalls:", scaled_scores.round(3))
print("Scaled mean:", scaled_scores.mean().round(3), " Std:", scaled_scores.std().round(3))
print("Difference per fold (scaled - unscaled):", (scaled_scores - scores).round(3))

cancer_precision = make_scorer(precision_score, pos_label=0)

prec_unscaled = cross_val_score(model, X_train, y_train, cv=folds, scoring=cancer_precision)
prec_scaled = cross_val_score(scaled_model, X_train, y_train, cv=folds, scoring=cancer_precision)
print()

print("Unscaled precision:", prec_unscaled.round(3), " mean:", prec_unscaled.mean().round(3))
print("Scaled precision:  ", prec_scaled.round(3), " mean:", prec_scaled.mean().round(3))

gb =  make_gb()
gb_scores_recall = cross_val_score(gb, X_train, y_train, cv=folds, scoring = cancer_recall)
gb_scores_precision = cross_val_score(gb, X_train, y_train, cv=folds, scoring = cancer_precision)
print()

print("GradientBoosting fold recalls:", gb_scores_recall.round(3))
print("mean:", gb_scores_recall.mean().round(3), " Std:", gb_scores_recall.std().round(3))
print()

print("Recall Difference per fold (unscaled LogisticRegression - GradientBoosting):", (scores - gb_scores_recall).round(3), 
      " mean: ", np.mean(scores - gb_scores_recall).round(3), 
      " Std: ", np.std(scores - gb_scores_recall).round(3))
print()
print("Recall Difference per fold (Scaled LogisticRegression - GradientBoosting):", (scaled_scores - gb_scores_recall).round(3),
      " mean: ", np.mean(scaled_scores - gb_scores_recall).round(3), 
      " Std: ", np.std(scaled_scores - gb_scores_recall).round(3))



print("GradientBoosting fold precisions:", gb_scores_precision.round(3))
print("mean:", gb_scores_precision.mean().round(3), " Std:", gb_scores_precision.std().round(3))
print()

print("Precision Difference per fold (unscaled LogisticRegression - GradientBoosting):", (prec_unscaled - gb_scores_precision).round(3), 
      " mean: ", np.mean(prec_unscaled - gb_scores_precision).round(3), 
      " Std: ", np.std(prec_unscaled - gb_scores_precision).round(3))
print()
print("Precision Difference per fold (Scaled LogisticRegression - GradientBoosting):", (prec_scaled - gb_scores_precision).round(3),
      " mean: ", np.mean(prec_scaled - gb_scores_precision).round(3), 
      " Std: ", np.std(prec_scaled - gb_scores_precision).round(3))




