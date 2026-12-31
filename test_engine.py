from honest_ml.engine import Value, build_order, softmax_cross_entropy
import pytest
from math import exp, log, tanh

def nudge(f, x):
    
    h = 0.001
    return (f(x+h) - f(x-h))/(2*h)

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
    

def test_order():
    
    a = Value(1)
    b = Value(2)
    c = Value(3)
    
    m = a*b
    n = m*c
    z = n+m
    
    order = build_order(z)
    
    assert order == [a, b, m, c, n, z]
    
def test_backward():
    
    a = Value(2)
    b = Value(3)
    c = Value(5)
    
    m = a*b
    n = m*c
    z = n+m
    
    z.backward()
    
    
    assert m.grad == 6
    assert a.grad == 18
    assert b.grad == 12
    assert c.grad == 6
    
def test_backward_w_sub():
    
    a =Value(10)
    b = Value(4)
    c = Value(3)
    
    d = a-b
    p = d*c
    
    p.backward()
    
    assert d.grad == 3
    assert c.grad == 6
    assert a.grad == 3
    assert b.grad == -3
    

def test_backward_w_pow():
    
    x = Value(2)
    c = Value(5)
    
    y = x **3
    p = y*c
    
    p.backward()
    
    assert y.grad ==5
    assert c.grad == 8
    assert x.grad == 60
    
def test_full_loss():
    
    t = Value(3)
    w = Value(4)
    b = Value(-1)
    target = Value(4)
    
    m = t*w
    z = m+b
    r = z-target
    loss = r**2
    
    loss.backward()
    
    assert loss.data == 49
    assert w.grad == 42
    assert b.grad == 14
    
def test_matches_nudging():

    def f(w, b):
        return (3*w + b - 4)**2 * w

    h = 0.001
    nudged_w = (f(2+h, 3) - f(2-h, 3)) / (2*h)
    nudged_b = (f(2, 3+h) - f(2, 3-h)) / (2*h)

    t = Value(3)
    w = Value(2)
    b = Value(3)
    target = Value(4)

    r = t*w + b - target
    loss = r**2 * w

    loss.backward()

    assert loss.data == f(2, 3)
    assert w.grad == pytest.approx(nudged_w, abs=1e-3)
    assert b.grad == pytest.approx(nudged_b, abs=1e-3)
    

def test_add_plain_num():
    
    w = Value(3)
    s = w + 0.5
    p = s * Value(4)
    
    p.backward()
    
    assert p.data == 14
    assert w.grad == 4
    
    
def test_mul_plain_num():
    
    w = Value(3)
    m = 2.5 * w
    p = 4+m*2
    
    p.backward() 
    
    assert p.data == 19
    assert w.grad == 5
    
def test_sub_plain():
    
    w = Value(2)
    s = 10 - w * 2
    p = 2*s - 5
    
    p.backward()
    
    assert p.data == 7
    assert w.grad == -4
    
    
def test_exp_nudge():
    
    f = lambda x: 3 * exp(x) +1
        
    x = Value(2)
    p = 3 * x.exp() +1
    
    p.backward()
    
    assert x.grad == pytest.approx(nudge(f, 2), abs = 1e-3)
    

def test_log():
    
    f = lambda x: 5* log(x) +1
    
    x = Value(2)
    p =  5* x.log() + 1
    
    p.backward()
    
    assert p.data == pytest.approx(f(2), abs= 1e-3)
    assert x.grad == pytest.approx(nudge(f, 2), abs= 1e-3)
        
    
def test_div():
    
    f = lambda x: x/3 *5
    g = lambda x: 6/x *5
    
    a = Value(6)
    b = Value(3)
    p = a/b *5
    
    p.backward()
    
    assert a.grad == pytest.approx(nudge(f,6), abs= 1e-3)
    assert b.grad == pytest.approx(nudge(g,3), abs=1e-3)
    
    
def test_rdiv():
    
    
    f = lambda x: 6/x *5
    
    b = Value(3)
    p = 6/b *5
    
    p.backward()
    
    assert b.grad == pytest.approx(nudge(f,3), abs=1e-3)
    
def test_tanh():
    
    f = lambda x: tanh(x) * 5
    
    x = Value(2)
    p = x.tanh() * 5
    
    p.backward()
    
    assert x.grad == pytest.approx(nudge(f, 2), abs = 1e-3)
    
    
def test_softmax_entropy(): 
    
    cat = Value(2)
    dog = Value(1)
    bird = Value(0)
    
    loss = softmax_cross_entropy([cat, dog, bird], 0)
    loss.backward()
    
    assert loss.data == pytest.approx(0.408, abs = 1e-3)
    assert cat.grad == pytest.approx(-0.335, abs = 1e-3)
    assert dog.grad == pytest.approx(0.244, abs= 1e-3)
    assert bird.grad == pytest.approx(0.0900, abs = 1e-3)
    
    assert softmax_cross_entropy([cat, dog, bird], 1).data == pytest.approx(1.408, abs=1e-3)
    
    
def test_long_chain():
    
    x = Value(1)
    total = 2*x
    for i in range(2000):
        total = total + 1
    
    total.backward()
    
    assert total.data == 2002
    assert x.grad == 2
    


        