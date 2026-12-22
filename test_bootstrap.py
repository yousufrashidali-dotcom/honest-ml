from honest_ml.metrics import bootstrap_ci, paired_bootstrap_diff, accuracy
import numpy as np

def test_bootstrap_same_seed():
    y_true = np.array([0, 0, 1, 1, 1])
    y_preds = np.array([0, 0, 1, 1 ,0])
    assert bootstrap_ci(y_true, y_preds, accuracy, 1000, 1) == bootstrap_ci(y_true, y_preds, accuracy, 1000, 1) 
    
    
def test_bootstrap_diff_seed():
    y = np.arange(100)          # 0, 1, 2, ... 99: every "patient" is different

    def mean_of_drawn(t, p):
        return t.mean()
    assert bootstrap_ci(y, y, mean_of_drawn, 1000, 10) != bootstrap_ci(y, y, mean_of_drawn, 1000, 1) 
    

def test_paired_diff_of_model_with_itself():
    y_true = np.array([0, 0, 1, 1, 1])
    preds = np.array([0, 0, 1, 1 ,0])
    low, high = paired_bootstrap_diff(y_true, preds, preds, accuracy)
    assert low == high == 0
