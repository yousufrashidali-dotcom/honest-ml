class Value:
    
    def __init__(self, data, inputs = ()):
        self.data = data
        self.inputs = inputs
        self.grad = 0
        self._backward = lambda: None
        
    def __add__(self, other):
        
        result = Value(self.data + other.data, (self, other))
        
        def _backward():
            self.grad += result.grad
            other.grad += result.grad
        
        result._backward = _backward
        
        return result
        
    def __mul__(self, other):
        
        result = Value(self.data * other.data, (self, other))
        
        def _backward():
            self.grad += other.data * result.grad
            other.grad += self.data * result.grad
        
        result._backward = _backward
        
        return result
    
    