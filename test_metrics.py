import pytest
from metrics import accuracy


def test_counts_matches():
    assert accuracy([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75



def test_rejects_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        accuracy([1, 0, 1, 1], [1, 0])