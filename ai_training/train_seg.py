"""발궤양 경계 AI 학습 (FUSeg 공개 데이터, 작은 U-Net, 처음부터 학습).

python train_seg.py DATA_DIR OUT_DIR [epochs]
  DATA_DIR = .../Foot Ulcer Segmentation Challenge  (train/, validation/ 에 images, labels)
데이터 나누기 (시험 데이터는 학습·모델 선택에 전혀 쓰지 않는다)
  학습  : 공식 train 810장 중 710장
  검증  : 공식 train 중 나머지 100장 (에폭마다 성능 확인, 가장 좋은 에폭 선택)
  시험  : 공식 validation 200장 (최종 성능 평가에만 사용, evaluate_seg.py)
결과: OUT_DIR/wound_seg.pt, wound_seg.onnx, train_log.json, split.json
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
S = 256
rng = np.random.default_rng(0)


def load(split, data, with_names=False):
    X, Y, N = [], [], []
    for f in sorted(glob.glob(os.path.join(data, split, "images", "*.png"))):
        lf = os.path.join(data, split, "labels", os.path.basename(f))
        if not os.path.exists(lf):
            continue
        X.append(cv2.imread(f))
        Y.append((cv2.imread(lf, 0) > 127).astype(np.uint8))
        N.append(os.path.basename(f))
    return (X, Y, N) if with_names else (X, Y)


def augment(img, lab):
    h, w = lab.shape
    ys, xs = np.where(lab)
    # 절반은 상처 주변을 크게 잘라서 (앱의 확대 화면처럼), 절반은 전체 사진
    if len(ys) and rng.random() < 0.6:
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        size = max(y1 - y0, x1 - x0, 16) * rng.uniform(1.3, 4.0)
        size = min(size, max(h, w))
        cy = (y0 + y1) / 2 + rng.uniform(-0.25, 0.25) * size
        cx = (x0 + x1) / 2 + rng.uniform(-0.25, 0.25) * size
    else:
        size = rng.uniform(0.6, 1.0) * max(h, w)
        cy, cx = rng.uniform(size / 2, h - size / 2 + 1e-3), rng.uniform(size / 2, w - size / 2 + 1e-3)
    ang = rng.choice([0, 90, 180, 270]) + rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((cx, cy), ang, S / size)
    M[0, 2] += S / 2 - cx
    M[1, 2] += S / 2 - cy
    im = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    lb = cv2.warpAffine(lab, M, (S, S), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        im, lb = im[:, ::-1], lb[:, ::-1]
    # 색감 흔들기 (카메라마다 다른 색, 밝기)
    hsv = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    hsv[..., 2] = hsv[..., 2] * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.5))
    return im, np.ascontiguousarray(lb)


def to_tensor(ims):
    x = np.stack(ims).astype(np.float32) / 255.0          # BGR 0~1
    return torch.from_numpy(x).permute(0, 3, 1, 2)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=(16, 32, 64, 128, 192)):
        super().__init__()
        self.enc = nn.ModuleList([block(3, c[0])] + [block(c[i], c[i + 1]) for i in range(len(c) - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(len(c) - 1))])
        self.dec = nn.ModuleList([block(c[i] * 2, c[i]) for i in reversed(range(len(c) - 1))])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)                                  # 로짓 (sigmoid 전)


def dice_loss(logit, y):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()


def evaluate(model, X, Y, losses=None):
    """검증: 사진 전체를 256 으로 줄여 예측 → 원래 크기로 → Dice (사진별 평균, 전체 합산)"""
    model.eval()
    ds, inter_all, sum_all = [], 0, 0
    with torch.no_grad():
        for i in range(0, len(X), 16):
            xb = to_tensor([cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA) for im in X[i:i + 16]])
            logit = model(xb)
            if losses is not None:
                yb = torch.from_numpy(np.stack([cv2.resize(y, (S, S), interpolation=cv2.INTER_NEAREST)
                                                for y in Y[i:i + 16]]).astype(np.float32))[:, None]
                losses.append((F.binary_cross_entropy_with_logits(logit, yb) + dice_loss(logit, yb)).item())
            pb = torch.sigmoid(logit)[:, 0].numpy()
            for p, y in zip(pb, Y[i:i + 16]):
                m = cv2.resize(p, (y.shape[1], y.shape[0])) > 0.5
                inter = (m & (y > 0)).sum()
                s = m.sum() + (y > 0).sum()
                ds.append(1.0 if s == 0 else 2 * inter / s)
                inter_all += inter
                sum_all += s
    return float(np.mean(ds)), float(2 * inter_all / max(sum_all, 1))


def main():
    data, out = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    os.makedirs(out, exist_ok=True)
    X, Y, names = load("train", data, with_names=True)
    perm = np.random.default_rng(42).permutation(len(X))
    va_idx, tr_idx = sorted(perm[:100]), sorted(perm[100:])
    Xtr, Ytr = [X[i] for i in tr_idx], [Y[i] for i in tr_idx]
    Xva, Yva = [X[i] for i in va_idx], [Y[i] for i in va_idx]
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"train": [names[i] for i in tr_idx], "val": [names[i] for i in va_idx],
                   "test": "공식 validation 폴더 200장 전체"}, f, indent=1)
    print(f"학습 {len(Xtr)}장, 검증 {len(Xva)}장 (시험 200장은 따로 보관)", flush=True)
    model = UNet()
    print("파라미터 수", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    log, best = [], -1
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(Xtr))
        tot = 0
        for b in range(len(Xtr) // 8):
            batch = [augment(Xtr[j], Ytr[j]) for j in idx[b * 8:(b + 1) * 8]]
            xb = to_tensor([a for a, _ in batch])
            yb = torch.from_numpy(np.stack([l for _, l in batch]).astype(np.float32))[:, None]
            logit = model(xb)
            loss = F.binary_cross_entropy_with_logits(logit, yb) + dice_loss(logit, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        vl = []
        dm, dp = evaluate(model, Xva, Yva, vl)
        log.append({"epoch": ep + 1, "loss": tot / (len(Xtr) // 8), "val_loss": float(np.mean(vl)),
                    "val_dice_mean": dm, "val_dice_pooled": dp,
                    "min": (time.time() - t0) / 60})
        print(json.dumps(log[-1]), flush=True)
        if dm > best:
            best = dm
            torch.save(model.state_dict(), os.path.join(out, "wound_seg.pt"))
        with open(os.path.join(out, "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)
    model.load_state_dict(torch.load(os.path.join(out, "wound_seg.pt")))
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, S, S), os.path.join(out, "wound_seg.onnx"),
                      input_names=["image"], output_names=["logit"], opset_version=11, dynamo=False)
    print("완료. 최고 검증 Dice(사진별 평균)", best, flush=True)


if __name__ == "__main__":
    main()
