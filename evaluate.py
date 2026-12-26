from honest_ml.models import make_scaled_lr, make_gb
from honest_ml.data import load_split
from sklearn.metrics import recall_score, precision_score
from honest_ml.metrics import accuracy, bootstrap_ci, paired_bootstrap_diff, majority_predict
import numpy as np

X_train, X_test, y_train, y_test = load_split()

scaled_model = make_scaled_lr()
scaled_model.fit(X_train, y_train)
y_pred = np.asarray(scaled_model.predict(X_test))
def cancer_recall(t: np.ndarray, p: np.ndarray) -> float:
    return float(recall_score(t, p, pos_label=0))
print("Recall CI for scale LR: ", bootstrap_ci(y_test, y_pred, cancer_recall))

print()

gb = make_gb()
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)
print("Recall CI for gb: ", bootstrap_ci(y_test, gb_preds, cancer_recall))
print("cancers missed by gb: ", ((y_test == 0) & (gb_preds != 0)).sum())

print()

pred_base = majority_predict(y_train, len(y_test))
print("Recall CI for baseline model: ", bootstrap_ci(y_test, pred_base, cancer_recall))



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

def cancer_precision(t: np.ndarray, p: np.ndarray) -> float:
    return float(precision_score(t, p, pos_label=0))
print("CI for Precision diiference: ", paired_bootstrap_diff(y_test, y_pred, gb_preds, cancer_precision))
print()
      

print("CI for accuracy")
models = {"baseline": pred_base, "scaled LR": y_pred, "GB": gb_preds}
for name, preds in models.items():
    low, high = bootstrap_ci(y_test, preds, accuracy)
    print(f"{name}: [{low:.3f}, {high:.3f}]")