from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
import numpy as np
from honest_ml.metrics import bootstrap_ci, paired_bootstrap_diff, accuracy, majority_baseline

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42 
)

# 5 folds, each keeping the same cancer/healthy ratio
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# recall for cancer (label 0), not for label 1
cancer_recall = make_scorer(recall_score, pos_label=0)

model = LogisticRegression(max_iter=5000)  # unscaled data needs more iterations to converge
scores = cross_val_score(model, X_train, y_train, cv=folds, scoring=cancer_recall)

print("Fold recalls:", scores.round(3))
print("Mean:", scores.mean().round(3), " Std:", scores.std().round(3))


# scaler + model as one object; the scaler is refit inside every fold
scaled_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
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

gb = GradientBoostingClassifier(random_state = 42)
gb_scores_recall = cross_val_score(gb, X_train, y_train, cv=folds, scoring = cancer_recall)
gb_scores_precision = cross_val_score(gb, X_train, y_train, cv=folds, scoring = cancer_precision)
print()

print("GradientBoosting fold recalls:", gb_scores_recall.round(3))
print("mean:", gb_scores_recall.mean().round(3), " Std:", gb_scores_recall.std().round(3))

print("Recall Difference per fold (unscaled LogisticRegression - GradientBoosting):", (scores - gb_scores_recall).round(3), 
      " mean: ", np.mean(scores - gb_scores_recall).round(3), 
      " Std: ", np.std(scores - gb_scores_recall).round(3))
print("Recall Difference per fold (Scaled LogisticRegression - GradientBoosting):", (scaled_scores - gb_scores_recall).round(3),
      " mean: ", np.mean(scaled_scores - gb_scores_recall).round(3), 
      " Std: ", np.std(scaled_scores - gb_scores_recall).round(3))



print("GradientBoosting fold precisions:", gb_scores_precision.round(3))
print("mean:", gb_scores_precision.mean().round(3), " Std:", gb_scores_precision.std().round(3))

print("Precision Difference per fold (unscaled LogisticRegression - GradientBoosting):", (prec_unscaled - gb_scores_precision).round(3), 
      " mean: ", np.mean(prec_unscaled - gb_scores_precision).round(3), 
      " Std: ", np.std(prec_unscaled - gb_scores_precision).round(3))
print("Precision Difference per fold (Scaled LogisticRegression - GradientBoosting):", (prec_scaled - gb_scores_precision).round(3),
      " mean: ", np.mean(prec_scaled - gb_scores_precision).round(3), 
      " Std: ", np.std(prec_scaled - gb_scores_precision).round(3))


n = len(y_test)                         
rng = np.random.default_rng(42)
idx = rng.integers(0, n, size=n)       
print() 

print("distinct patients:", len(np.unique(idx)))
print("cancers in resample:", (y_test[idx] == 0).sum())

scaled_model.fit(X_train, y_train)
y_pred = scaled_model.predict(X_test)
cancer_recall = lambda t, p: recall_score(t, p, pos_label=0)
print("CI for scale LR: ", bootstrap_ci(y_test, y_pred, cancer_recall))

print()

gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)
print("CI for gb: ", bootstrap_ci(y_test, gb_preds, cancer_recall))
print("cancers missed by gb: ", ((y_test == 0) & (gb_preds != 0)).sum())

print()


cancer = (y_test == 0)
print("LR caught, GB missed:", (cancer & (y_pred == 0) & (gb_preds != 0)).sum())
print("GB caught, LR missed:", (cancer & (gb_preds == 0) & (y_pred != 0)).sum())

print("CI for recall diiference: ", paired_bootstrap_diff(y_test, y_pred,  gb_preds, cancer_recall))
print()

benign = (y_test == 1)
lr_alarm = (y_pred == 0)
gb_alarm = (gb_preds == 0)
print("LR false alarms:", (benign & lr_alarm).sum())
print("GB false alarms:", (benign & gb_alarm).sum())
print("both:", (benign & lr_alarm & gb_alarm).sum())

cancer_precision = lambda t, p: precision_score(t, p, pos_label=0)
print("CI for Precision diiference: ", paired_bootstrap_diff(y_test, y_pred, gb_preds, cancer_precision))
print()

majority_label = np.bincount(y_train).argmax()         
pred_base = np.full(len(y_test), majority_label)        


models = {"baseline": pred_base, "scaled LR": y_pred, "GB": gb_preds}
for name, preds in models.items():
    low, high = bootstrap_ci(y_test, preds, accuracy)
    print(f"{name}: [{low:.3f}, {high:.3f}]")