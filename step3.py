import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---------- Data (as tensors in [-1, 1]) ----------
train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)
prep = lambda d: ((d.float() / 255) - 0.5) / 0.5
N_REAL = 5000
xr = prep(train.data[:N_REAL]).view(-1, 784).to(device)   # real images
yr = train.targets[:N_REAL].to(device)                    # real labels
xt = prep(test.data).unsqueeze(1).to(device)              # test images (real)
yt = test.targets.to(device)

oh = lambda y: F.one_hot(y, 10).float()

# ---------- Conditional GAN ----------
G = nn.Sequential(nn.Linear(110, 256), nn.LeakyReLU(0.2),
                  nn.Linear(256, 512), nn.LeakyReLU(0.2),
                  nn.Linear(512, 784), nn.Tanh()).to(device)
D = nn.Sequential(nn.Linear(794, 512), nn.LeakyReLU(0.2),
                  nn.Linear(512, 256), nn.LeakyReLU(0.2),
                  nn.Linear(256, 1), nn.Sigmoid()).to(device)
bce = nn.BCELoss()
oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))

def gen(y):  # noise + wanted digit -> image
    return G(torch.cat([torch.randn(len(y), 100, device=device), oh(y)], 1))

EPOCHS, B = 100, 64
for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(N_REAL, device=device)
    for i in range(0, N_REAL - B + 1, B):
        idx = perm[i:i + B]
        x, y = xr[idx], yr[idx]
        ones, zeros = torch.ones(B, 1, device=device), torch.zeros(B, 1, device=device)
        fake = gen(y).detach()
        lD = bce(D(torch.cat([x, oh(y)], 1)), ones) + bce(D(torch.cat([fake, oh(y)], 1)), zeros)
        oD.zero_grad(); lD.backward(); oD.step()
        fake = gen(y)
        lG = bce(D(torch.cat([fake, oh(y)], 1)), ones)
        oG.zero_grad(); lG.backward(); oG.step()
    if ep % 20 == 0:
        print(f"GAN epoch {ep}  lossD={lD.item():.3f}  lossG={lG.item():.3f}")

# ---------- Make 10,000 fake digits WITH labels (1000 per digit) ----------
G.eval()
with torch.no_grad():
    yf = torch.arange(10, device=device).repeat(1000)
    xf = gen(yf).view(-1, 1, 28, 28)
torch.save({"x": xf.cpu(), "y": yf.cpu()}, "fake_data.pt")

# Picture: one row per digit
fig, axes = plt.subplots(10, 10, figsize=(8, 8))
for d in range(10):
    for j in range(10):
        axes[d, j].imshow(xf[yf == d][j].cpu().squeeze(), cmap="gray"); axes[d, j].axis("off")
plt.suptitle("Fake digits, one row per digit (0 at top)")
plt.savefig("fake_grid.png"); plt.close()

# ---------- Recognizer (small CNN) ----------
def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)

def train_and_test(x, y, name, epochs=10):
    torch.manual_seed(1)
    net = make_cnn(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=device)
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        acc = (net(xt).argmax(1) == yt).float().mean().item() * 100
    print(f"{name:<40} accuracy on REAL test digits: {acc:.2f}%")
    return acc

print("\n--- The paper's main experiment ---")
a_real = train_and_test(xr.view(-1, 1, 28, 28), yr, "Trained on 5,000 REAL")
a_fake = train_and_test(xf, yf, "Trained on 10,000 FAKE only")
print(f"\nRelative accuracy (fake / real) = {a_fake / a_real * 100:.1f}%")