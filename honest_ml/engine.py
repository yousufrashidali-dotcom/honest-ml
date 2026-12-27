class Value:
    
    def __init__(self, data):
        self.data = data
        self.grad = 0
        
    def __add__(self, other):
        
        result = self.data + other.data
        return Value(result)
        
    def __mul__(self, other):
        
        result = self.data* other.data
        return Value(result)
    
    