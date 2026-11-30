import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# --- Data: only 5,000 real digits, scaled to [-1, 1] ---
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
full = datasets.MNIST(root="data", train=True, download=True, transform=tf)
real = Subset(full, range(5000))
loader = DataLoader(real, batch_size=64, shuffle=True, drop_last=True)

# --- Generator: noise (100) -> image (784 pixels) ---
G = nn.Sequential(
    nn.Linear(100, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 512), nn.LeakyReLU(0.2),
    nn.Linear(512, 784), nn.Tanh(),
).to(device)

# --- Discriminator: image (784) -> probability real ---
D = nn.Sequential(
    nn.Linear(784, 512), nn.LeakyReLU(0.2),
    nn.Linear(512, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 1), nn.Sigmoid(),
).to(device)

loss_fn = nn.BCELoss()
optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

fixed_noise = torch.randn(16, 100, device=device)

def show(epoch):
    G.eval()
    with torch.no_grad():
        imgs = G(fixed_noise).cpu().view(-1, 28, 28)
    G.train()
    fig, axes = plt.subplots(2, 8, figsize=(12, 4))
    for img, ax in zip(imgs, axes.flat):
        ax.imshow(img, cmap="gray"); ax.axis("off")
    plt.suptitle(f"Fake digits after epoch {epoch}")
    plt.savefig(f"fake_epoch_{epoch}.png")
    plt.close()

EPOCHS = 100
for epoch in range(1, EPOCHS + 1):
    for x, _ in loader:
        x = x.view(x.size(0), -1).to(device)
        b = x.size(0)
        ones = torch.ones(b, 1, device=device)
        zeros = torch.zeros(b, 1, device=device)

        # 1) Train D: real -> 1, fake -> 0
        fake = G(torch.randn(b, 100, device=device)).detach()
        lossD = loss_fn(D(x), ones) + loss_fn(D(fake), zeros)
        optD.zero_grad(); lossD.backward(); optD.step()

        # 2) Train G: try to make D say "real" (1) on fakes
        fake = G(torch.randn(b, 100, device=device))
        lossG = loss_fn(D(fake), ones)
        optG.zero_grad(); lossG.backward(); optG.step()

    if epoch in (1, 5, 20, 50, 100):
        print(f"epoch {epoch}  lossD={lossD.item():.3f}  lossG={lossG.item():.3f}")
        show(epoch)

torch.save(G.state_dict(), "G_5000.pt")
print("Done. Saved generator to G_5000.pt")