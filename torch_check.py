import random
import torch
from honest_ml.nn import MLP
from train import points, labels, average_loss, train

random.seed(0)

net = MLP(2, 4, 2)

rows = [[w.data for w in n.w] for n in net.hidden.neurons]
W1 = torch.tensor(rows, dtype=torch.float64, requires_grad=True)

biases = [n.b.data for n in net.hidden.neurons]
b1 = torch.tensor(biases, dtype =torch.float64, requires_grad=True)

x = torch.tensor([-1, 1], dtype=torch.float64)
print(W1.shape)
print(W1 @ x + b1)


out_rows = [[w.data for w in n.w] for n in net.output.neurons]
W2 = torch.tensor(out_rows, dtype=torch.float64, requires_grad=True)

out_biases = [n.b.data for n in net.output.neurons]
b2 = torch.tensor(out_biases, dtype =torch.float64, requires_grad=True)

totals = W1 @ x + b1
hidden = torch.tanh(totals)
scores = W2 @ hidden + b2 
print(scores)

total = torch.tensor(0.0, dtype=torch.float64)
for p, l in zip(points, labels):
    
    x = torch.tensor(p, dtype= torch.float64)
    totals = W1 @ x + b1
    hidden = torch.tanh(totals)
    scores = W2 @ hidden + b2 
    one_loss = torch.nn.functional.cross_entropy(scores, torch.tensor(l))
    total += one_loss

torch_loss = total/4

print(torch_loss.item())
print(average_loss(net, points, labels).data)
    



torch_loss.backward()
average_loss(net, points, labels).backward()

assert W1.grad is not None and b1.grad is not None
assert W2.grad is not None and b2.grad is not None

differences = []

for i, neuron in enumerate(net.hidden.neurons):
    for j, weight in enumerate(neuron.w):
        
        differences.append(abs(weight.grad - W1.grad[i, j]))
    
    differences.append(abs(neuron.b.grad - b1.grad[i]))
    
for i, neuron in enumerate(net.output.neurons):
    for j, weight in enumerate(neuron.w):

        differences.append(abs(weight.grad - W2.grad[i, j]))

    differences.append(abs(neuron.b.grad - b2.grad[i]))
    
    
print(net.hidden.neurons[0].w[0].grad, W1.grad[0, 0].item())
print(len(differences))
print(max(differences).item())


