import pytest
from honest_ml.metrics import accuracy, majority_baseline, cross_entropy
from math import log



def test_counts_matches():
    assert accuracy([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75



def test_rejects_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        accuracy([1, 0, 1, 1], [1, 0])
        
def test_baseline_normal():
    assert majority_baseline([1,0,1,1], [0, 1, 1, 1]) == 0.75
    

def test_baseline_empty():
    with pytest.raises(ValueError, match= "Training"):
        majority_baseline([], [1, 0])


def test_baseline_duplicates():
    assert majority_baseline([1, 1, 0, 0], [0, 1, 1, 1]) == 0.25
    
    
def test_baseline_many_duplicates():
    assert majority_baseline([3, 3, 1, 2, 1, 2], [3, 3, 3, 1, 1, 1]) == 0.5


def test_accuracy_rejects_empty_lists():
    with pytest.raises(ValueError, match="empty"):
        accuracy([], [])


def test_baseline_rejects_empty_test_list():
    with pytest.raises(ValueError, match="Testing"):
        majority_baseline([0, 1], [])


def test_baseline_single_class():
    assert majority_baseline([1, 1, 1], [1, 0]) == 0.5


def test_baseline_three_way_tie_smallest_label_wins():
    
    assert majority_baseline([2, 1, 0], [0, 0, 1]) == 2 / 3


def test_baseline_tie_does_not_depend_on_order():
    y_test = [0, 0, 1]
    assert majority_baseline([2, 1, 0], y_test) == majority_baseline([0, 1, 2], y_test)
    
    
def test_example():
    assert 0.1 + 0.2 == pytest.approx(0.3)
    
    
def test_entropy():
    y_true = [0, 1, 1, 0]
    y_prob = [0.2, 0.9, 0.6, 0.6]
    
    assert cross_entropy(y_true, y_prob) == pytest.approx(0.439, abs=1e-3)
    
    
    
def test_cross_entropy_clips():
    y_true = [0, 1]
    y_prob = [1.0, 0.0]
    
    assert cross_entropy(y_true, y_prob) == pytest.approx(-log(1e-15), abs=1e-3)
    