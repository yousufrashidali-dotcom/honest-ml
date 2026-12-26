from honest_ml.engine import Value

def test_value():
    
    a = Value(4)
    assert a.data == 4 and a.grad ==0