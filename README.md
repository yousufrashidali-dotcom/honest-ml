# honest-ml

Comparing models for breast cancer detection, with the uncertainty of each score.

## Results

Recall and precision are for cancer. CV = 5-fold cross-validation on the
training set (mean ± std). Test = 114 held-out patients (95% bootstrap interval).

| Model | CV recall | CV precision | Test recall | Test accuracy |
|---|---|---|---|---|
| Majority baseline | not run | not run | (0.000, 0.000) | (0.552, 0.719) |
| Scaled logistic regression | 0.953 ± 0.030  | 0.977 ± 0.021| (0.925, 1.000) | (0.956, 1.000) |
| Gradient boosting | 0.929 ± 0.035 | 0.941 ± 0.041 | (0.811, 0.977) | (0.912, 0.991) |