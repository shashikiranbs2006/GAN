import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Use the GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load MNIST (downloads automatically the first time)
data = datasets.MNIST(root="data", train=True, download=True,
                      transform=transforms.ToTensor())

print("Total images:", len(data))

# Show the first 16 real digits with their labels
fig, axes = plt.subplots(2, 8, figsize=(12, 4))
for i, ax in enumerate(axes.flat):
    img, label = data[i]
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"label: {label}")
    ax.axis("off")
plt.suptitle("Real MNIST digits")
plt.show()