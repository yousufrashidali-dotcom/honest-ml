import pytest
from honest_ml.nn import Neuron, MLP
from honest_ml.engine import Value
from honest_ml.engine import softmax_cross_entropy
import random

def test_neuron():
    
    n = Neuron(2)
    n.w = [Value(0.5), Value(0.25)]
    n.b = Value(-0.5)
    
    total = n([3, -2])
    final = total * 10
    
    final.backward()
    
    assert final.data == pytest.approx(4.621, abs = 1e-2)
    assert n.b.grad == pytest.approx(7.864, abs =1e-2)
    assert n.w[0].grad == pytest.approx(7.864*3, abs=1e-2)
    assert n.w[1].grad == pytest.approx(7.864*-2, abs=1e-2)
    
def test_mlp_gradients():
    
    random.seed(0)
    net = MLP(2, 4, 2)
    
    def get_loss():
        return softmax_cross_entropy(net([2, 3]), 0) + softmax_cross_entropy(net([-1, 0.5]), 1)
    
    get_loss().backward()
    
    for p in net.parameters():
        
        h = 0.001
        old = p.data
        p.data = old + h
        loss1 = get_loss().data
        p.data = old -h
        loss2 = get_loss().data
        p.data = old
        assert p.grad == pytest.approx((loss1-loss2)/(2*h), abs = 1e-3)
        
        
def test_scale():
    random.seed(0)
    small = MLP(2, 4, 2, 1)
    random.seed(0)
    big = MLP(2, 4, 2, 20)
    
        
    for p1, p2 in zip(small.parameters(), big.parameters()):
        assert p1.data*20 == pytest.approx(p2.data, abs = 1e-3)
        
    
    
    