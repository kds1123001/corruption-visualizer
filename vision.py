import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

CLASSES = ["circle", "square", "triangle", "cross"]

def make_shape(cls_idx, size=28, jitter=3):
    img = Image.new("L", (size, size), color=0)
    d = ImageDraw.Draw(img)
    c = size // 2
    r = size // 2 - 4
    ox = np.random.randint(-jitter, jitter + 1)
    oy = np.random.randint(-jitter, jitter + 1)
    cx, cy = c + ox, c + oy
    cls = CLASSES[cls_idx]
    if cls == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=2)
    elif cls == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=255, width=2)
    elif cls == "triangle":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], outline=255)
    elif cls == "cross":
        d.line([cx - r, cy - r, cx + r, cy + r], fill=255, width=2)
        d.line([cx - r, cy + r, cx + r, cy - r], fill=255, width=2)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr

def make_batch(n_per_class):
    xs, ys = [], []
    for cls_idx in range(len(CLASSES)):
        for _ in range(n_per_class):
            xs.append(make_shape(cls_idx))
            ys.append(cls_idx)
    x = torch.tensor(np.stack(xs)).unsqueeze(1)
    y = torch.tensor(ys, dtype=torch.long)
    perm = torch.randperm(len(y))
    return x[perm], y[perm]

class TinyCNN(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * 7 * 7, 32)
        self.fc2 = nn.Linear(32, n_classes)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = x.flatten(1)
        x = self.act(self.fc1(x))
        return self.fc2(x)

def train_tinycnn(epochs=8, batches_per_epoch=20, batch_n_per_class=8, lr=1e-3, seed=0, quiet=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        tot_loss, correct, seen = 0.0, 0, 0
        for _ in range(batches_per_epoch):
            x, y = make_batch(batch_n_per_class)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
        if not quiet:
            print(f"epoch {ep+1}/{epochs} loss {tot_loss/batches_per_epoch:.4f} acc {correct/seen:.3f}")
    model.eval()
    return model
