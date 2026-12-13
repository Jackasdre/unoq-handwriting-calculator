"""Train the 15-class handwriting CNN (digits 0-9 + operators + - × ÷ =) and export ONNX.

Colab:   !python train.py                      (downloads full MNIST with torchvision)
Offline: python train.py --npm-mnist DIR       (uses the ~10k digits bundled in the npm `mnist` package)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from symbols import CLASSES, NUM_CLASSES, make_operator_set

MEAN, STD = 0.1307, 0.3081


class CalcCNN(nn.Module):
    """Same shape as the old DigitCNN, a bit wider, 15 outputs."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)   # 28x28
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # 14x14
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, NUM_CLASSES)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


class ArrayDS(Dataset):
    def __init__(self, X, y, train):
        self.X, self.y = X, y
        aug = [transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.8, 1.1))] if train else []
        self.tf = transforms.Compose([transforms.ToPILImage(), *aug,
                                      transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.X[i]), int(self.y[i])


def load_mnist(npm_dir=None):
    if npm_dir:   # npm package: one json per digit, 784 floats per image
        X, y = [], []
        for d in range(10):
            v = np.array(json.load(open(os.path.join(npm_dir, f"{d}.json")))["data"], dtype=np.float32)
            imgs = (v.reshape(-1, 28, 28) * 255).round().astype(np.uint8)
            X.append(imgs); y.append(np.full(len(imgs), d))
        X, y = np.concatenate(X), np.concatenate(y).astype(np.int64)
        idx = np.random.default_rng(0).permutation(len(y))
        X, y = X[idx], y[idx]
        cut = int(len(y) * 0.85)
        return X[:cut], y[:cut], X[cut:], y[cut:]
    from torchvision import datasets
    tr = datasets.MNIST("data", train=True, download=True)
    te = datasets.MNIST("data", train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npm-mnist", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default="calc_cnn.onnx")
    ap.add_argument("--extra", default=None, help="samples.jsonl collected from the web page (corrected characters)")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Xd_tr, yd_tr, Xd_te, yd_te = load_mnist(args.npm_mnist)
    per_digit = len(yd_tr) // 10                      # keep operators balanced with digits
    Xo_tr, yo_tr = make_operator_set(per_digit, seed=1)
    Xo_te, yo_te = make_operator_set(max(200, len(yd_te) // 10), seed=2)
    print(f"digits train/test {len(yd_tr)}/{len(yd_te)}, operators train/test {len(yo_tr)}/{len(yo_te)}")

    Xtr, ytr = np.concatenate([Xd_tr, Xo_tr]), np.concatenate([yd_tr, yo_tr])
    if args.extra and os.path.exists(args.extra):
        rows = [json.loads(l) for l in open(args.extra, encoding="utf-8") if l.strip()]
        Xe = np.array([(np.array(r["pixels"]).reshape(28, 28) * 255).round() for r in rows], dtype=np.uint8)
        ye = np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)
        rep = 20                                   # real handwriting is rare, so repeat it (augmentation varies each copy)
        Xtr, ytr = np.concatenate([Xtr, np.repeat(Xe, rep, 0)]), np.concatenate([ytr, np.repeat(ye, rep)])
        print(f"added {len(rows)} real samples from {args.extra} (x{rep})")
    Xte, yte = np.concatenate([Xd_te, Xo_te]), np.concatenate([yd_te, yo_te])
    train_dl = DataLoader(ArrayDS(Xtr, ytr, True), batch_size=128, shuffle=True, num_workers=2)
    test_dl = DataLoader(ArrayDS(Xte, yte, False), batch_size=512)

    model = CalcCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    for ep in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in test_dl:
                preds.append(model(x.to(device)).argmax(1).cpu())
        preds = torch.cat(preds).numpy()
        dig, op = yte < 10, yte >= 10
        print(f"epoch {ep+1}: loss={loss.item():.4f}  all={np.mean(preds == yte):.4f}  "
              f"digits={np.mean(preds[dig] == yte[dig]):.4f}  operators={np.mean(preds[op] == yte[op]):.4f}",
              flush=True)

    # confusion matrix on the test set
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), int)
    for t, p in zip(yte, preds):
        cm[t, p] += 1
    print("per-class accuracy:", {CLASSES[i]: round(cm[i, i] / cm[i].sum(), 4) for i in range(NUM_CLASSES)})

    # export ONNX with a dynamic batch so the board can classify a whole expression at once
    model.eval().cpu()
    torch.onnx.export(model, (torch.zeros(1, 1, 28, 28),), args.out, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
                      dynamo=False)
    import onnx
    import onnxruntime as ort
    onnx.save_model(onnx.load(args.out), args.out, save_as_external_data=False)  # one single file
    x = next(iter(test_dl))[0][:16]
    with torch.no_grad():
        pt = model(x).numpy()
    ox = ort.InferenceSession(args.out).run(None, {"input": x.numpy()})[0]
    print("onnx max diff:", float(np.abs(pt - ox).max()), "| size:", os.path.getsize(args.out), "bytes")


if __name__ == "__main__":
    main()
