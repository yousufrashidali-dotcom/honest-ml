from honest_ml.engine import Value
import random

class Neuron:
    
    def __init__(self, n_inputs):
        
        self.w = []
        for i in range(n_inputs):
            self.w.append(Value(random.uniform(-1,1)))
        self.b = Value(0)
        
    def __call__(self, x):
        
        total = self.b
        for i, w in zip(x, self.w):
            total += i * w
            
        return total.tanh()
        
        
            