class Value:
    
    def __init__(self, data, inputs = ()):
        self.data = data
        self.inputs = inputs
        self.grad = 0
        self._backward = lambda: None
        
    def __add__(self, other):
        
        def __radd__(self, other):
            return self + other
        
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
            
        
          
    def backward(self):
        
        self.grad = 1
        order = build_order(self)
        for x in reversed(order):
            x._backward()
    
    
    


def build_order(last):
    order = []

    def visit(v):
        if v in order:
            return
        
        for val in v.inputs:
            visit(val)
        
        order.append(v)

    visit(last)
    return order