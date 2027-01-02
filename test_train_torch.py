import pytest

torch = pytest.importorskip("torch")

from train import points, labels
from train_torch import TorchMLP, train_net

def test_learn_four_points():
    
    torch.manual_seed(0)
    net = TorchMLP()
    X = torch.tensor(points, dtype = torch.float32)
    y = torch.tensor(labels)
    
    train_net(net, X, y, 0.5, 101)
    
    assert net(X).argmax(dim=1).tolist() == [0, 1, 1, 0]
    