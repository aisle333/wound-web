"""자동 상처 경계 제안 (서버에서 실행): 깊이 + AI 를 깊이 신뢰도에 따라 섞는다.

1) AI 확률 P_ai
   models/wound_seg.onnx — 공개 발궤양 사진(FUSeg)으로 학습한 작은 U-Net. OpenCV 로 실행(PyTorch 불필요).
2) 깊이 확률 P_depth = 1 / (1 + exp(-(d - D0) / K))
   d  : 피부 기준면에서 안쪽으로 들어간 깊이 [mm] (화면 가운데 원 바깥 고리 피부로 평면을 구함)
   D0 : 상처로 보기 시작하는 깊이 [mm],  K : 경계를 얼마나 부드럽게 볼지 [mm]
3) 깊이 신뢰도 w = (SNR - SNR_LO) / (SNR_HI - SNR_LO), 0~1 로 자름
   SNR = 가운데 원 안 최대 깊이(상위 1%) / 기준면 잔차(RMS) — 깊이 신호가 측정 잡음의 몇 배인지
4) P = w * P_depth + (1 - w) * P_ai,  P > 0.5 인 곳 중 가운데 덩어리를 경계로 제안

깊이가 잡음보다 충분히 크면(팬텀, 깊은 궤양) 깊이를, 얕으면(낫는 중인 상처) AI 를 따른다.
D0, K, SNR_LO, SNR_HI 는 설계값이며 실제 상처 데이터로 다시 맞춰야 한다.
결과는 '제안'이다. 사용자가 폰에서 고친 뒤 보낸 경계로 측정한다.
"""
import os

import cv2
import numpy as np

from plane import fit_plane

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "wound_seg.onnx")
S = 256              # AI 입력 크기
THRESH = 0.5
D0, K = 1.0, 0.4     # [mm]  D0 는 팀원 측정 도구의 잡음 기준(NOISE_MM = 1 mm)과 같게
SNR_LO, SNR_HI = 2.0, 6.0
_net = None


def available():
    return os.path.exists(MODEL)


def _model():
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(MODEL)
    return _net


def ai_probability(img_bgr):
    """정사각형 사진 -> 같은 크기의 상처 확률 (0~1). 모델이 없으면 None"""
    if not available():
        return None
    h, w = img_bgr.shape[:2]
    x = cv2.resize(img_bgr, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    net = _model()
    net.setInput(x.transpose(2, 0, 1)[None])               # 1x3xSxS, BGR (학습 때와 같은 순서)
    logit = net.forward()[0, 0]
    return cv2.resize(1.0 / (1.0 + np.exp(-logit)), (w, h), interpolation=cv2.INTER_LINEAR)


def _crop(a, x0, y0, s, fill):
    H, W = a.shape[:2]
    out = np.full((s, s) + a.shape[2:], fill, a.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


def depth_probability(xyz, x0, y0, s, r_in, r_out):
    """xyz: (H,W,3) [m], 0 = 깊이 없음. 돌려주는 값: (P_depth 또는 None, 정보 dict)"""
    H, W = xyz.shape[:2]
    z = xyz[:, :, 2]
    valid = np.isfinite(z) & (z > 0.05)
    vv, uu = np.mgrid[0:H, 0:W]
    r = np.hypot(uu - W / 2, vv - H / 2)
    ring = valid & (r >= r_in) & (r <= r_out)
    if ring.sum() < 300:
        return None, {"reason": "피부면 점 부족"}
    fit = fit_plane(xyz[ring].astype(np.float64), near=0.025)   # 가장 가까운 면 = 피부 (책상·바닥은 뺌)
    if fit is None:
        return None, {"reason": "피부면을 찾지 못함"}
    n, c, _, rms = fit
    d = -((xyz.astype(np.float64) - c) @ n) * 1000.0         # 기준면에서 안쪽 깊이 [mm]
    d[~valid] = np.nan
    inner = valid & (r < r_in)
    noise = max(rms * 1000.0, 0.2)                           # 잡음 [mm], 너무 작게 나오면 0.2 mm 로 막음
    dd = d[inner & (d < 40.0)]
    dmax = float(np.nanpercentile(dd, 99)) if dd.size > 50 else 0.0
    snr = dmax / noise
    d0 = max(D0, 3.0 * rms * 1000.0)                         # 촬영 화면 실시간 감지와 같은 기준: max(1 mm, 피부면 잔차 x 3)
    pd = 1.0 / (1.0 + np.exp(-(d - d0) / K))
    pd[(d > 40.0) | (r > r_out)] = 0.0                       # 4 cm 넘게 깊은 곳(책상 등)과 파란 원 밖은 상처 아님
    info = {"depth_thr_mm": round(d0, 2), "depth_max_mm": round(dmax, 2), "plane_rms_mm": round(rms * 1000.0, 3), "snr": round(snr, 2)}
    info["_d"] = _crop(np.nan_to_num(d, nan=0.0).astype(np.float32), x0, y0, s, 0.0)
    return _crop(pd.astype(np.float32), x0, y0, s, np.nan), info


def propose(rgb, x, y, s, xyz=None, r_in=None, r_out=None, max_points=40, use_ai=True):
    """확대 범위(x, y, s) 안에서 경계를 찾아 다각형(원본 사진 좌표)으로 돌려준다.
    use_ai=False 면 AI 를 돌리지 않고 깊이만으로 찾는다 (config.json 의 use_ai)."""
    x0, y0, s = int(round(x)), int(round(y)), int(round(s))
    p_ai = ai_probability(_crop(rgb, x0, y0, s, 0)) if use_ai else None
    p_d, info = (None, {"reason": "깊이 자료 없음"})
    if xyz is not None and r_in and r_out:
        p_d, info = depth_probability(xyz, x0, y0, s, r_in, r_out)
    d_s = info.pop("_d", None)
    w = 0.0
    if p_d is not None:
        w = float(np.clip((info["snr"] - SNR_LO) / (SNR_HI - SNR_LO), 0.0, 1.0))
    if p_ai is None and p_d is None:
        return {"points": [], "score": 0.0, "w_depth": 0.0, **info, "reason": "AI 모델과 깊이 자료가 모두 없음"}
    if p_ai is None:                                         # AI 모델이 없으면 깊이만
        w = 1.0
    if p_d is None:
        p = p_ai
    else:
        p_d = np.where(np.isfinite(p_d), p_d, p_ai if p_ai is not None else 0.0)
        p = w * p_d + (1.0 - w) * (p_ai if p_ai is not None else 0.0)

    m = (p > THRESH).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if p_d is not None and w >= 1.0 and d_s is not None:
        # 확실한 곳(잡음 x3 보다 깊은 곳)에서 찾고, 가장자리만 1 mm 기준까지 조금(약 4 픽셀) 넓힌다
        # → 잡음으로 생긴 얕은 덩어리가 상처에 붙어 따라 나오지 않는다
        band = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m = (band & (d_s > D0)).astype(np.uint8)
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    base = {"w_depth": round(w, 2), **info}
    if nlab <= 1:
        return {"points": [], "score": 0.0, **base}
    c = np.array([s / 2, s / 2])                             # 확대 화면 가운데에 가깝고 큰 덩어리 하나
    best = max(range(1, nlab), key=lambda i: stats[i, cv2.CC_STAT_AREA] / (1 + np.linalg.norm(cent[i] - c) / s * 4))
    if stats[best, cv2.CC_STAT_AREA] < 0.002 * s * s:
        return {"points": [], "score": 0.0, **base}
    one = (lab == best).astype(np.uint8)
    one = cv2.morphologyEx(one, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cnts, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    eps = 0.004 * cv2.arcLength(cnt, True)                   # 깊이로 찾은 모양을 최대한 그대로 (둘레의 0.4% 오차)
    poly = cv2.approxPolyDP(cnt, eps, True)
    while len(poly) > max_points:                            # 폰에서 손가락으로 고칠 수 있게 점 40개 이하
        eps *= 1.4
        poly = cv2.approxPolyDP(cnt, eps, True)
    pts = [[float(px + x0), float(py + y0)] for px, py in poly[:, 0, :]]
    return {"points": pts, "score": round(float(p[one > 0].mean()), 3), **base}
