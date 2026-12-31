from math import exp, log, tanh

class Value:
    
    def __init__(self, data, inputs = ()):
        self.data = data
        self.inputs = inputs
        self.grad = 0
        self._backward = lambda: None
        
    def __add__(self, other):
        
        
        if not isinstance(other, Value):
            other = Value(other)
        
        result = Value(self.data + other.data, (self, other))
        
        def _backward():
            self.grad += result.grad
            other.grad += result.grad
        
        result._backward = _backward
        
        return result
    
    def __radd__(self, other):
            return self + other
        
    def __mul__(self, other):
        
        if not isinstance(other, Value):
            other = Value(other)
        
        
        result = Value(self.data * other.data, (self, other))
        
        def _backward():
            self.grad += other.data * result.grad
            other.grad += self.data * result.grad
        
        result._backward = _backward
        
        return result
    
    def __rmul__(self, other):
            return self * other
        
        
    
    def __sub__(self, other):
        
        if not isinstance(other, Value):
            other = Value(other)
        
        result = Value(self.data - other.data, (self, other))
        
        def _backward():
            self.grad +=  result.grad
            other.grad +=  -result.grad
        
        result._backward = _backward
        
        return result
    
    def __rsub__(self, other):
        
        if not isinstance(other, Value):
            other = Value(other)
            
        return other - self
    
    def __pow__(self, n):
        
        result = Value(self.data ** n, (self,))
        
        def _backward():
            self.grad +=  n*(self.data**(n-1)) * result.grad
          
        result._backward = _backward   
        
        return result
    
    def exp(self):
        
        result = Value(exp(self.data), (self,))
        
        def _backward():
            self.grad += result.data * result.grad
            
        result._backward = _backward
        
        return result
    
    def log(self):
        
        result = Value(log(self.data), (self,))
        
        def _backward():
            self.grad += 1/self.data * result.grad
            
        result._backward = _backward
        
        return result
    
    def __truediv__(self, other):
        
        return self * other ** -1
    
    def __rtruediv__(self, other):
        
        if not isinstance(other, Value):
            other = Value(other)
            
        return other * self**-1
    
    def tanh(self):
        
        result = Value(tanh(self.data), (self,))
        
        def _backward():
            
            self.grad += (1 - result.data**2) * result.grad
            
        result._backward = _backward
        
        return result
            
            
        
          
    def backward(self):
        
        self.grad = 1
        order = build_order(self)
        for x in reversed(order):
            x._backward()
    
    
    


def build_order(last):
    order = []
    seen = set()

    stack = [(last, False)]
    while stack: 
        
        
        v, ready = stack.pop()
        
        if ready:
            order.append(v)
            
        if(v in seen):
            continue
        
            
        seen.add(v)
        stack.append((v, True))
        for i in reversed(v.inputs):
            stack.append((i, False))
        
        
        
    return order


def softmax_cross_entropy(scores, target):
    
    S = 0
    
    for i in scores:
        S += i.exp()
        
    p = scores[target].exp()/S
    loss = p.log() * -1
    
    return loss


    

        
    
    