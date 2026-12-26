from sklearn.model_selection import StratifiedKFold, cross_val_predict
from honest_ml.models import make_scaled_lr, make_gb
from honest_ml.data import load_split
from honest_ml.metrics import cross_entropy, paired_bootstrap_diff
from sklearn.dummy import DummyClassifier


X_train , X_test, y_train, y_test = load_split()


lr = make_scaled_lr()
gb = make_gb()
dummy = DummyClassifier()

models_dict = {"LogisticRegression" : lr, "GradientBoostingClassifier": gb, "MajorityBaseline": dummy}

folds = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 0)

for name, model in models_dict.items():

    probs = cross_val_predict(model, X_train, y_train, cv = folds, method = "predict_proba")
    y_probs = probs[:, 1]

    print(name, "cross_entropy score ", cross_entropy(y_train, y_probs))
    

prob_lr = cross_val_predict(lr, X_train, y_train, cv = folds, method = "predict_proba")
prob_gb = cross_val_predict(gb, X_train, y_train, cv = folds, method = "predict_proba")

print("paired_bootstrap diff for scale lr and gb", paired_bootstrap_diff(y_train, prob_lr[:, 1], prob_gb[:, 1], cross_entropy))