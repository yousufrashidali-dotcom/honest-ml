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
    
def test_inputs():
    
    a = Value(2)
    b = Value(3)
    p = a +b
    q = a*b
    
    assert a.inputs == ()
    assert p.inputs[0] is a
    assert p.inputs[1] is b
    assert q.inputs[0] is a
    assert q.inputs[1] is b
    

def test_add_backwards():
    
    a = Value(2)
    b = Value(4)
    s = a+b
    s.grad = 5
    s._backward()
    
    assert a.grad == b.grad == s.grad
    
def test_mul_backwards():
    
    a = Value(2)
    b = Value(4)
    s = a*b
    s.grad = 5
    s._backward()
    
    assert a.grad == 20
    assert b.grad == 10
    
def test_chain_backward():
    
    t = Value(3)
    w = Value(4)
    b = Value(-1)
    
    m = t*w
    z = m+b
    z.grad = 14
    z._backward()
    m._backward()
    
    assert m.grad == 14
    assert b.grad == 14
    assert t.grad == 14*4
    assert w.grad == 14*3
    
def test_value_used_twice():
    
    a = Value(2)
    s = a + a
    s.grad = 1
    s._backward()
    assert a.grad == 2
    
    b = Value(3)
    p = b * b
    p.grad = 1
    p._backward()
    assert b.grad == 6    
    