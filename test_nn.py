import pytest
from honest_ml.nn import Neuron
from honest_ml.engine import Value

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
    
    
    