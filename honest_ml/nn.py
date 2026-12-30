from honest_ml.engine import Value
import random

class Neuron:
    
    def __init__(self, n_inputs, use_tanh = True, scale =1):
        
        self.use_tanh = use_tanh
        self.scale = scale
        self.w = []
        for i in range(n_inputs):
            self.w.append(Value(random.uniform(-self.scale,self.scale)))
        self.b = Value(0)
        
    def __call__(self, x):
        
        total = self.b
        for i, w in zip(x, self.w):
            total += i * w
            
        if self.use_tanh:
            return total.tanh()
        
        return total
    
    def parameters(self):
        
        p = []
        for x in [self.w, [self.b]]:
            p += x
            
        return p
        
        

class Layer:
    
    def __init__(self, n_inputs, n_neurons, use_tanh = True, scale =1):
        
        self.scale = scale
        self.use_tanh = use_tanh
        self.neurons = []
        
        for i in range(n_neurons):
            self.neurons.append(Neuron(n_inputs, self.use_tanh, self.scale))
        
        
    def __call__(self, x):
        
        results = []
        
        for n in self.neurons:
            results.append(n(x))
        
        return results
    
    def parameters(self):
        
        lp = []
        for n in self.neurons:
            lp += n.parameters()
            
        return lp
        
    
class MLP:
    
    def __init__(self, n_inputs, n_hidden, n_outputs, scale =1):
        
        self.scale = scale
        self.hidden = Layer(n_inputs, n_hidden, True, self.scale)
        self.output = Layer(n_hidden, n_outputs, False, self.scale)
        
    def __call__(self, x):
        
        results = self.hidden(x)
        return self.output(results)
    
    def parameters(self):
        
        mlp = []
        mlp += self.hidden.parameters()
        mlp += self.output.parameters()
        
        return mlp