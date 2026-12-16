"""AI 상처 경계를 사진 한 장으로 시험해 보기 (카메라 없이).

python try_ai.py 사진.jpg              → 사진_ai.png (노란 선 = AI 경계, 오른쪽 = 상처 확률 지도)
python try_ai.py 폴더                  → 폴더 안 사진 전부

모델: models/wound_seg.onnx (공개 발궤양 사진으로 학습). 실제 상처 사진에서만 의미가 있다.
상처가 사진에서 아주 작으면 잘 못 찾는다 → 상처 주변을 잘라서 넣으면 더 잘 맞는다.
"""
import os
import sys

import cv2
import numpy as np

import segment


def run(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)     # 한글 경로도 읽기
    if img is None:
        print("읽지 못함:", path)
        return
    h, w = img.shape[:2]
    s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8)                                        # 정사각형으로 (학습 데이터처럼 검은 여백)
    sq[:h, :w] = img
    p = segment.ai_probability(sq)[:h, :w]
    m = (p > segment.THRESH).astype(np.uint8)
    view = img.copy()
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(view, cs, -1, (0, 230, 255), max(2, s // 300))
    heat = cv2.applyColorMap((p * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out = np.hstack([view, heat])
    dst = os.path.splitext(path)[0] + "_ai.png"
    cv2.imencode(".png", out)[1].tofile(dst)
    print(f"{os.path.basename(path)}: 상처로 본 넓이 {m.mean() * 100:.2f}%, 덩어리 {len(cs)}개 → {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if not segment.available():
        sys.exit("모델 파일이 없습니다: " + segment.MODEL)
    t = sys.argv[1]
    files = [os.path.join(t, f) for f in sorted(os.listdir(t))
             if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.endswith("_ai.png")] if os.path.isdir(t) else [t]
    for f in files:
        run(f)
