import torch
from torch import nn
from train import points, labels 

class TorchMLP(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 4)
        self.output = nn.Linear(4, 2)
        
    def forward(self, X):
        
        result_h = torch.tanh(self.hidden(X))
        result_o = self.output(result_h)
        return result_o
    




def train_net(net, X, y, learning_rate, steps):
    
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr = learning_rate)
    
    for i in range(steps):
        
        result = net(X)
        loss = loss_fn(result, y)
        
        if i%10 == 0:
            
            print("Step: ", i)
            print("Loss: ", loss.item())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        

if __name__ == "__main__":
    
    torch.manual_seed(0)
    net = TorchMLP()     
    X = torch.tensor(points, dtype=torch.float32)
    y = torch.tensor(labels)

    
    train_net(net, X, y, 0.5, 101)
    print(net(X).argmax(dim=1))
    

