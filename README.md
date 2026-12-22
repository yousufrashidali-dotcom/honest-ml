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

## Conclusions

- Both models clearly beat the majority baseline. Their test intervals for recall and accuracy do not overlap the baseline's.
- We can't tell whether scaled logistic regression is better than gradient boosting. In CV, its lead in recall (0.024) and precision (0.035) is smaller than the spread of the fold-by-fold differences (0.039 and 0.053). On the test set, the paired 95% interval for the difference is [0.000, 0.157] for recall, which is suggestive but not conclusive, and [-0.061, 0.075] for precision.
- Limits: the test set is small (114 patients, 42 with cancer), and both models used default settings with no tuning, so a tuned gradient boosting model might do better.