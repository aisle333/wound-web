"""경계 AI 시험 (시험셋 = 공식 validation 200장, 학습·모델 선택에 쓰지 않음).

python evaluate_seg.py DATA_DIR OUT_DIR
결과: OUT_DIR/test_report.json, 그림(png), roc_pr.json, examples/
"""
import glob
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_seg import S, UNet, load, to_tensor  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK JP", "DejaVu Sans"]   # 윈도우는 맑은 고딕
plt.rcParams["axes.unicode_minus"] = False


def dice_iou(m, y):
    inter = (m & y).sum()
    s = m.sum() + y.sum()
    u = (m | y).sum()
    return (1.0 if s == 0 else 2 * inter / s), (1.0 if u == 0 else inter / u)


def predict(model, ims):
    with torch.no_grad():
        xb = to_tensor([cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA) for im in ims])
        return torch.sigmoid(model(xb))[:, 0].numpy()


def main():
    data, out = sys.argv[1], sys.argv[2]
    model = UNet()
    model.load_state_dict(torch.load(os.path.join(out, "wound_seg.pt")))
    model.eval()
    X, Y, N = load("validation", data, with_names=True)        # 시험셋
    Y = [y > 0 for y in Y]
    nbins = 1000
    pos_h, neg_h = np.zeros(nbins), np.zeros(nbins)
    rows, probs = [], []
    t0 = time.time()
    for i in range(0, len(X), 16):
        for p, y, im, n in zip(predict(model, X[i:i + 16]), Y[i:i + 16], X[i:i + 16], N[i:i + 16]):
            pf = cv2.resize(p, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
            m = pf > 0.5
            d, j = dice_iou(m, y)
            b = np.minimum((pf * nbins).astype(int), nbins - 1)
            pos_h += np.bincount(b[y], minlength=nbins)
            neg_h += np.bincount(b[~y], minlength=nbins)
            rows.append({"name": n, "dice": float(d), "iou": float(j), "gt_px": int(y.sum()), "pred_px": int(m.sum()),
                         "tp": int((m & y).sum()), "fp": int((m & ~y).sum()), "fn": int((~m & y).sum()),
                         "tn": int((~m & ~y).sum())})
            probs.append(pf)
    infer_s = (time.time() - t0) / len(X)

    wound = [r for r in rows if r["gt_px"] > 0]
    empty = [r for r in rows if r["gt_px"] == 0]
    dices = np.array([r["dice"] for r in wound])
    ious = np.array([r["iou"] for r in wound])
    rng = np.random.default_rng(0)
    boot = [rng.choice(dices, len(dices)).mean() for _ in range(2000)]
    tp, fp, fn, tn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn"))

    # ROC, PR (픽셀 단위, 확률을 1000칸으로 나눠 계산)
    P, Nn = pos_h.sum(), neg_h.sum()
    tpr = np.concatenate([[0], np.cumsum(pos_h[::-1]) / P])          # 기준을 높은 쪽부터 낮춤
    fpr = np.concatenate([[0], np.cumsum(neg_h[::-1]) / Nn])
    prec = np.divide(np.cumsum(pos_h[::-1]), np.cumsum(pos_h[::-1]) + np.cumsum(neg_h[::-1]),
                     out=np.ones(nbins), where=(np.cumsum(pos_h[::-1]) + np.cumsum(neg_h[::-1])) > 0)
    rec = tpr[1:]
    auc = float(np.trapezoid(tpr, fpr))
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))

    # 앱처럼 상처 주변을 확대한 경우 (정답 상처 둘레 2.5배 정사각형을 잘라 다시 예측)
    app_d = []
    for im, y in zip(X, Y):
        if y.sum() == 0:
            continue
        ys, xs = np.where(y)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        side = max(ys.max() - ys.min(), xs.max() - xs.min(), 16) * 2.5
        M = np.array([[S / side, 0, S / 2 - cx * S / side], [0, S / side, S / 2 - cy * S / side]])
        ci = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA)
        cyl = cv2.warpAffine(y.astype(np.uint8), M, (S, S), flags=cv2.INTER_NEAREST) > 0
        with torch.no_grad():
            pc = torch.sigmoid(model(to_tensor([ci])))[0, 0].numpy() > 0.5
        app_d.append(dice_iou(pc, cyl)[0])
    app_d = np.array(app_d)

    log = json.load(open(os.path.join(out, "train_log.json")))
    best_ep = max(log, key=lambda r: r["val_dice_mean"])["epoch"]
    rep = {
        "test_images": len(rows), "test_images_with_wound": len(wound), "test_images_without_wound": len(empty),
        "dice_mean": float(dices.mean()), "dice_sd": float(dices.std(ddof=1)), "dice_median": float(np.median(dices)),
        "dice_mean_ci95_bootstrap": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "iou_mean": float(ious.mean()), "iou_sd": float(ious.std(ddof=1)),
        "dice_pooled": float(2 * tp / (2 * tp + fp + fn)), "iou_pooled": float(tp / (tp + fp + fn)),
        "pixel_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "pixel_sensitivity": tp / (tp + fn), "pixel_specificity": tn / (tn + fp), "pixel_precision": tp / (tp + fp),
        "roc_auc": auc, "pr_ap": ap, "wound_pixel_ratio": float(P / (P + Nn)),
        "empty_images_false_positive": sum(1 for r in empty if r["pred_px"] > 0),
        "dice_lt_0_5": int((dices < 0.5).sum()), "dice_zero": int((dices == 0).sum()),
        "app_crop_dice_mean": float(app_d.mean()), "app_crop_dice_median": float(np.median(app_d)),
        "best_epoch": best_ep, "epochs": len(log),
        "infer_sec_per_image_torch_cpu": infer_s,
    }
    # ONNX(OpenCV) 결과가 PyTorch 와 같은지
    net = cv2.dnn.readNetFromONNX(os.path.join(out, "wound_seg.onnx"))
    xb = to_tensor([cv2.resize(X[0], (S, S), interpolation=cv2.INTER_AREA)]).numpy()
    t1 = time.time()
    net.setInput(xb)
    lo = net.forward()
    rep["infer_sec_per_image_opencv"] = time.time() - t1
    with torch.no_grad():
        lt = model(torch.from_numpy(xb)).numpy()
    rep["onnx_vs_torch_max_abs_logit_diff"] = float(np.abs(lo - lt).max())
    json.dump(rep, open(os.path.join(out, "test_report.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(rows, open(os.path.join(out, "test_per_image.json"), "w"), indent=0)
    # 그래프용 원자료 (문서 차트에 씀): ROC/PR 은 100칸으로 줄임
    k = np.linspace(0, nbins, 101).astype(int)
    json.dump({"roc": {"fpr": fpr[k].tolist(), "tpr": tpr[k].tolist()},
               "pr": {"recall": np.concatenate([[0], rec])[k].tolist(),
                      "precision": np.concatenate([[1], prec])[k].tolist()},
               "dice_hist": np.histogram(dices, bins=10, range=(0, 1))[0].tolist(),
               "learning": log}, open(os.path.join(out, "curves.json"), "w"))

    # 그림
    ep = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [r["loss"] for r in log], "o-", label="학습 손실")
    ax[0].plot(ep, [r["val_loss"] for r in log], "s-", label="검증 손실")
    ax[0].set_xlabel("에폭"); ax[0].set_ylabel("손실 (BCE + Dice)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [r["val_dice_mean"] for r in log], "o-", color="C2")
    ax[1].axvline(best_ep, color="gray", ls="--", lw=1)
    ax[1].set_xlabel("에폭"); ax[1].set_ylabel("검증 Dice (사진별 평균)"); ax[1].grid(alpha=.3)
    ax[1].set_title(f"선택한 에폭: {best_ep}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_learning_curve.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax[0].set_xlabel("위양성률 (FPR)"); ax[0].set_ylabel("민감도 (TPR)"); ax[0].set_title(f"ROC 곡선, AUC = {auc:.4f}")
    ax[0].grid(alpha=.3)
    ax[1].plot(rec, prec); ax[1].axhline(P / (P + Nn), color="gray", ls="--", lw=1)
    ax[1].set_xlabel("재현율 (Recall)"); ax[1].set_ylabel("정밀도 (Precision)")
    ax[1].set_title(f"PR 곡선, AP = {ap:.4f}  (점선: 상처 픽셀 비율)"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_roc_pr.png"), dpi=150); plt.close(fig)

    cm = np.array([[tp, fn], [fp, tn]], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for a in range(2):
        for b in range(2):
            ax.text(b, a, f"{cmn[a, b]:.4f}\n({int(cm[a, b]):,})", ha="center", va="center",
                    color="white" if cmn[a, b] > .5 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["상처", "정상"]); ax.set_yticks([0, 1], ["상처", "정상"])
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title("픽셀 혼동행렬 (행 기준 비율)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_confusion.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.hist(dices, bins=20, range=(0, 1), color="C0", edgecolor="white")
    ax.axvline(dices.mean(), color="C3", ls="--", label=f"평균 {dices.mean():.4f}")
    ax.axvline(0.70, color="gray", ls=":", label="합격 기준 0.70")
    ax.set_xlabel("Dice (사진별)"); ax.set_ylabel("사진 수"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_dice_hist.png"), dpi=150); plt.close(fig)

    # 예시: 잘 맞음 / 중간 / 틀림 각 3장 (초록 = 정답, 노랑 = 예측)
    order = np.argsort([r["dice"] for r in wound])
    idx_by_name = {n: i for i, n in enumerate(N)}
    picks = [("틀림", order[:3]), ("중간", order[len(order) // 2 - 1:len(order) // 2 + 2]), ("잘 맞음", order[-3:])]
    fig, ax = plt.subplots(3, 3, figsize=(9, 9.6))
    for r_, (lab, ids) in enumerate(picks):
        for c_, w in enumerate(ids):
            i = idx_by_name[wound[w]["name"]]
            im = X[i].copy()
            for msk, col in ((Y[i], (0, 220, 0)), (probs[i] > 0.5, (0, 230, 255))):
                cs, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, col, 2)
            ax[r_, c_].imshow(im[:, :, ::-1]); ax[r_, c_].axis("off")
            ax[r_, c_].set_title(f"{lab}  Dice {wound[w]['dice']:.3f}", fontsize=10)
    fig.suptitle("초록: 정답 경계, 노랑: AI 경계", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_examples.png"), dpi=120); plt.close(fig)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
