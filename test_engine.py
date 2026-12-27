from honest_ml.engine import Value

def test_value():
    
    a = Value(4)
    assert a.data == 4 and a.grad ==0
    
def test_add():
    
    a = Value(2)
    b = Value(3)
    c = Value(5)
    
    assert (a+b+c).data == 10
    
def test_mul():
    
    a = Value(2)
    b = Value(3)
    c = Value(5)
    
    assert (a*b*c).data == 30