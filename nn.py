"""Simple feed-forward neural network for Fashion-MNIST (PyTorch).

Install:  pip install torch torchvision
Run:      python fashion_mnist_nn.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- Config ----------
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ---------- Data (auto-downloads Fashion-MNIST) ----------
transform = transforms.Compose([
    transforms.ToTensor(),                     # scales pixels to [0, 1]
    transforms.Normalize((0.2860,), (0.3530,)) # Fashion-MNIST mean / std
])
train_set = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

# ---------- Model: 784 -> 256 -> 128 -> 10 ----------
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, 10),
).to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


def evaluate(loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


# ---------- Training ----------
for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    train_loss, train_acc = evaluate(train_loader)
    test_loss, test_acc = evaluate(test_loader)
    print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
          f"| test loss {test_loss:.4f} acc {test_acc:.4f}")

# ---------- Example prediction ----------
model.eval()
x, y = test_set[0]
with torch.no_grad():
    pred = model(x.unsqueeze(0).to(device)).argmax(1).item()
print(f"\nSample 0: predicted '{CLASSES[pred]}', actual '{CLASSES[y]}'")

torch.save(model.state_dict(), "fashion_mnist_mlp.pt")
