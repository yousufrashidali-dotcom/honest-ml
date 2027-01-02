from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader
from torch import nn

to_tensor = transforms.ToTensor()

train_data= datasets.CIFAR10("data", train=True, download=True, transform=to_tensor)

torch.manual_seed(0)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)


class PictureNet(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3*32*32, 10)
        
    def forward(self, X):
        
        x = X.flatten(start_dim=1)
        return self.layer(x)
    
    
xb, yb = next(iter(train_loader))

net = PictureNet()
scores = net(xb)

loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(scores, yb)

print(xb.shape, yb.shape, scores.shape, loss.item() )

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


net = net.to(device)
xb = xb.to(device)
yb = yb.to(device)
print(xb.device)


scores = net(xb)
loss = loss_fn(scores, yb)
print(loss.item())


optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
optimizer.zero_grad()
loss.backward()
optimizer.step()

scores = net(xb)
loss = loss_fn(scores, yb)
print(loss.item())