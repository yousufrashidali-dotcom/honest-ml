from torchvision import datasets, transforms
import matplotlib.pyplot as plt

to_tensor = transforms.ToTensor()

train_data = datasets.CIFAR10("data", train=True, download=True, transform=to_tensor)
test_data = datasets.CIFAR10("data", train=False, download=True, transform=to_tensor)

print(len(train_data), len(test_data))
print(train_data.classes)

picture, label = train_data[0]
print(picture.shape, label)
print(train_data.classes[label])



plt.imshow(picture.permute(1, 2, 0))
plt.title(train_data.classes[label])
plt.savefig("data/frog.png")

fig, axes = plt.subplots(2, 4)

for i, ax in enumerate(axes.flat):
    
    picture, label = train_data[i]
    ax.imshow(picture.permute(1, 2, 0))
    ax.axis("off")

plt.savefig("data/grid.png")