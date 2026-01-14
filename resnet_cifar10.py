import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# 为了避开你现在的 CUDA 不兼容问题，这里强制用 CPU
device = torch.device("cpu")
print("Using device:", device)

# 1. 构造 CIFAR-10 数据集（32x32 彩色小图片，10 个类别）
transform = transforms.Compose([
    transforms.ToTensor(),
    # 常用的 CIFAR-10 归一化参数（不是必须，但比较标准）
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_set  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2)
test_loader  = DataLoader(test_set,  batch_size=64, shuffle=False, num_workers=2)

# 2. 构造 ResNet18 模型
#   weights=None 表示不加载 ImageNet 预训练权重，num_classes=10 对应 CIFAR-10 的 10 类
model = models.resnet18(weights=None, num_classes=10)
model = model.to(device)

# 损失函数：交叉熵（内部就是 logits + softmax + 负对数似然）
criterion = nn.CrossEntropyLoss()
# 优化器：最基础的 SGD
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)


def train_one_epoch():
    model.train()
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)          # (B,10) —— 每行是 10 个类别的 logits
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        # 只在第一个 batch 打印一下输入 / 输出的形状，帮你对齐 input/output 的概念
        if batch_idx == 0:
            print("  [debug] input  x.shape =", x.shape)       # 期望: (64, 3, 32, 32)
            print("  [debug] output logits.shape =", logits.shape)  # 期望: (64, 10)

        if batch_idx % 100 == 0:
            print(f"Train step {batch_idx}: loss = {loss.item():.4f}")

        # 为了不要在 CPU 上训练太久，这里只跑前 200 个 batch 就停
        if batch_idx == 200:
            break


def eval_one_batch():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            # 只看一批的效果就够了
            break
    print(f"One-batch test accuracy: {correct}/{total} = {correct/total:.3f}")


if __name__ == "__main__":
    print("=== Train one epoch on CIFAR-10 with ResNet18 ===")
    train_one_epoch()
    print("=== Evaluate on one test batch ===")
    eval_one_batch()
