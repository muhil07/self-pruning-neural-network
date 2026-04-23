import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# =========================
# SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("outputs", exist_ok=True)

# =========================
# PRUNABLE LAYER
# =========================
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return F.linear(x, self.weight * gates, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)

# =========================
# MODEL
# =========================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        return self.fc3(x)

    def sparsity_loss(self):
        gates = torch.cat([
            self.fc1.get_gates().view(-1),
            self.fc2.get_gates().view(-1),
            self.fc3.get_gates().view(-1)
        ])
        return gates.sum()

    def compute_sparsity(self, threshold=0.1):
        total = pruned = 0
        for layer in [self.fc1, self.fc2, self.fc3]:
            g = layer.get_gates()
            pruned += (g < threshold).sum().item()
            total += g.numel()
        return pruned / total * 100

# =========================
# DATA
# =========================
transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
testset  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=256, shuffle=True)
testloader  = DataLoader(testset, batch_size=256)

# =========================
# TEST
# =========================
def test(model):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100 * correct / total

# =========================
# TRAIN
# =========================
def train(model, lam, epochs=40):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    acc_list = []
    sparsity_list = []
    loss_list = []

    for epoch in range(epochs):

        effective_lam = 0 if epoch < 5 else lam
        model.train()

        for x, y in trainloader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            out = model(x)
            ce = F.cross_entropy(out, y)
            sp = model.sparsity_loss()

            loss = ce + effective_lam * sp
            loss.backward()
            optimizer.step()

        acc = test(model)
        sparsity = model.compute_sparsity()

        acc_list.append(acc)
        sparsity_list.append(sparsity)
        loss_list.append(loss.item())

        print(f"Epoch {epoch+1} | Acc {acc:.2f}% | Sparsity {sparsity:.2f}%")

    return acc_list, sparsity_list, loss_list

# =========================
# MAIN
# =========================
def main():

    lambdas = [1e-6, 1e-5, 5e-5]

    for lam in lambdas:
        print("\n============================")
        print(f"Training with λ = {lam}")

        model = Net().to(device)

        acc_list, sparsity_list, loss_list = train(model, lam)

        # ===== Training curves =====
        plt.figure()
        plt.plot(acc_list, label="Accuracy")
        plt.plot(sparsity_list, label="Sparsity")
        plt.legend()
        plt.title(f"Training Curves (λ={lam})")
        plt.savefig(f"outputs/training_curves_lambda_{lam}.png")
        plt.close()

        # ===== Loss curve =====
        plt.figure()
        plt.plot(loss_list)
        plt.title(f"Loss Curve (λ={lam})")
        plt.savefig(f"outputs/loss_curve_lambda_{lam}.png")
        plt.close()

        # ===== Gate distribution =====
        gates = []
        for layer in [model.fc1, model.fc2, model.fc3]:
            gates.extend(layer.get_gates().detach().cpu().numpy().flatten())

        plt.figure()
        plt.hist(gates, bins=50)
        plt.title(f"Gate Distribution (λ={lam})")
        plt.savefig(f"outputs/gate_distribution_lambda_{lam}.png")
        plt.close()

        acc = test(model)
        sparsity = model.compute_sparsity()

        print(f"\nFinal → λ={lam} | Acc={acc:.2f}% | Sparsity={sparsity:.2f}%")

if __name__ == "__main__":
    main()