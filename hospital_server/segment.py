"""자동 상처 경계 제안 (서버에서 실행): 깊이 + AI 를 깊이 신뢰도에 따라 섞는다.

1) AI 확률 P_ai
   models/wound_seg.onnx — 공개 발궤양 사진(FUSeg)으로 학습한 작은 U-Net. OpenCV 로 실행(PyTorch 불필요).
2) 깊이 확률 P_depth = 1 / (1 + exp(-(d - D0) / K))
   d  : 피부 기준면에서 안쪽으로 들어간 깊이 [mm] (화면 가운데 원 바깥 고리 피부로 평면을 구함)
   D0 : 상처로 보기 시작하는 깊이 [mm] (실제로는 max(D0, 3 x 피부면 잔차), 미리보기와 같은 기준),  K : 경계를 얼마나 부드럽게 볼지 [mm]
3) 깊이 신뢰도 w = (SNR - SNR_LO) / (SNR_HI - SNR_LO), 0~1 로 자름
   SNR = 가운데 원 안 최대 깊이(상위 1%) / 기준면 잔차(RMS) — 깊이 신호가 측정 잡음의 몇 배인지
4) P = w * P_depth + (1 - w) * P_ai,  P > 0.5 인 곳 중 가운데 덩어리를 경계로 제안

5) 색 (use_color): 모형의 상처를 붉게 칠했으면 붉은 영역(HSV)도 쓴다.
   깊이·AI 로 찾은 덩어리와 겹치는 붉은 덩어리를 합친다 (칠한 경계 + 파인 곳).
   깊이·AI 로 못 찾았으면 가운데 붉은 덩어리를 쓴다. 겹치지 않는 빨간 점(묻은 물감 등)은 무시한다.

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
MAX_WOUND_MM = 50.0  # 측정할 모형 깊이는 5 cm 이하. 그보다 깊은 곳은 책상·배경 (wound_tool.MAX_WOUND_DEPTH_MM 과 같게)
RED_HUE, RED_SAT, RED_VAL = 8, 150, 50   # 빨강: OpenCV HSV 색상 0±8, 채도 150 이상 (살구색 모형 표면은 채도 약 100~120 이라 빠짐)
RED_MAX_RATIO = 4.0                      # 붉은 덩어리가 깊이로 찾은 덩어리보다 이 배 넘게 크면 색은 안 쓴다 (모형 표면 전체가 붉게 잡힌 경우)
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


def red_mask(img_bgr, hue=RED_HUE, sat=RED_SAT, val=RED_VAL):
    """붉게 칠한 영역 (bool). 작은 점은 지우고 칠 사이 틈은 메운다."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s_, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m = (((h <= hue) | (h >= 180 - hue)) & (s_ >= sat) & (v >= val)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m > 0


def _fill(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out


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
    disk = valid & (r <= r_out)
    if disk.sum() < 300:
        return None, {"reason": "피부면 점 부족"}
    # 기준면: 파란 원 전체(안쪽 포함)에서 가장 넓은 면 = 피부(모형 윗면). 상처는 원의 일부라 RANSAC 에서 빠진다.
    # 고리만 쓰면 작은 모형을 책상 위에 놓았을 때 고리가 책상에 걸려 기준면이 틀어진다.
    fit = fit_plane(xyz[disk].astype(np.float64), near=0.025)
    if fit is None and ring.sum() >= 300:
        fit = fit_plane(xyz[ring].astype(np.float64), near=0.025)
    if fit is None:
        return None, {"reason": "피부면을 찾지 못함"}
    n, c, _, rms = fit
    d = -((xyz.astype(np.float64) - c) @ n) * 1000.0         # 기준면에서 안쪽 깊이 [mm]
    d[~valid] = np.nan
    inner = valid & (r < r_in)
    noise = max(rms * 1000.0, 0.2)                           # 잡음 [mm], 너무 작게 나오면 0.2 mm 로 막음
    dd = d[inner & (d < MAX_WOUND_MM)]
    dmax = float(np.nanpercentile(dd, 99)) if dd.size > 50 else 0.0
    snr = dmax / noise
    # 가파른 벽 가장자리의 깊이 잡음 때문에 경계가 들쭉날쭉해지지 않게 깊이를 한 번 매끄럽게 (중앙값 5x5 두 번)
    ds = cv2.medianBlur(cv2.medianBlur(np.nan_to_num(d, nan=0.0).astype(np.float32), 5), 5)
    d = np.where(np.isfinite(d), ds, np.nan)
    # 상처로 보는 깊이: 촬영 전 미리보기(capture_server.wound_status)와 같은 기준. 1 mm 고정이면 피부면 잡음까지 상처로 잡힌다
    d0 = float(np.clip(2.0 * rms * 1000.0, 0.8, 2.0))       # 완화판: 잡음 x 2, 0.8~2.0 mm (미리보기와 같음)
    pd = 1.0 / (1.0 + np.exp(-np.clip((d - d0) / K, -50, 50)))
    pd[(d > MAX_WOUND_MM) | (r > r_out)] = 0.0              # 5 cm 넘게 깊은 곳(책상 등)과 파란 원 밖은 상처 아님
    # 상처는 사방이 피부로 둘러싸여 있다: 파인 영역이 파란 원 가장자리까지 이어지면 모형 밖 책상·바닥으로 보고 뺀다
    deep = ((np.nan_to_num(d, nan=0.0) > d0) & (r <= r_out)).astype(np.uint8)
    nlab, lab = cv2.connectedComponents(deep)
    if nlab > 1:
        # 원 둘레의 10% 이상에 닿은 것만 배경으로 뺀다 (긴 홈은 끝만 살짝 닿으므로 남긴다)
        band = (r >= r_out - 3) & (r <= r_out)
        nband = max(int(band.sum()), 1)
        for i in np.unique(lab[(deep > 0) & band]):
            if i > 0 and ((lab == i) & band).sum() / nband >= 0.10:
                pd[lab == i] = 0.0
    info = {"depth_max_mm": round(dmax, 2), "plane_rms_mm": round(rms * 1000.0, 3), "snr": round(snr, 2)}
    return _crop(pd.astype(np.float32), x0, y0, s, np.nan), info


def propose(rgb, x, y, s, xyz=None, r_in=None, r_out=None, max_points=20, use_ai=True, use_color=False, red=None):
    """확대 범위(x, y, s) 안에서 경계를 찾아 다각형(원본 사진 좌표)으로 돌려준다.
    use_ai=False 면 AI 를 돌리지 않고 깊이만으로 찾는다 (config.json 의 use_ai).
    use_color=True 면 붉게 칠한 영역도 쓴다 (config.json 의 use_color, red = {hue, sat, val})."""
    x0, y0, s = int(round(x)), int(round(y)), int(round(s))
    crop = _crop(rgb, x0, y0, s, 0)
    p_ai = ai_probability(crop) if use_ai else None
    rc = None
    if use_color:
        red = red or {}
        rc = red_mask(crop, red.get("hue", RED_HUE), red.get("sat", RED_SAT), red.get("val", RED_VAL))
    p_d, info = (None, {"reason": "깊이 자료 없음"})
    if xyz is not None and r_in and r_out:
        p_d, info = depth_probability(xyz, x0, y0, s, r_in, r_out)
    w = 0.0
    if p_d is not None:
        w = float(np.clip((info["snr"] - SNR_LO) / (SNR_HI - SNR_LO), 0.0, 1.0))
    if rc is not None and r_out:
        # 파란 원 가장자리까지 이어진 붉은 영역 = 칠한 상처가 아니라 모형 표면·배경 → 뺀다 (깊이의 책상 제외와 같은 규칙)
        Hh, Ww = rgb.shape[:2]
        vv, uu = np.mgrid[0:s, 0:s]
        rr = np.hypot(uu + x0 - Ww / 2, vv + y0 - Hh / 2)
        nl, lb = cv2.connectedComponents(rc.astype(np.uint8))
        edge_ids = np.unique(lb[rc & (rr >= r_out - 3)])
        edge_ids = edge_ids[edge_ids > 0]
        if edge_ids.size:
            rc = rc & ~np.isin(lb, edge_ids)
        rc &= rr < r_out
    has_red = rc is not None and rc.sum() >= 0.002 * s * s
    if p_ai is None and p_d is None and not has_red:
        return {"points": [], "score": 0.0, "w_depth": 0.0, **info, "reason": "AI 모델과 깊이 자료가 모두 없음"}
    if p_ai is None:                                         # AI 모델이 없으면 깊이만
        w = 1.0
    if p_d is None:
        p = p_ai if p_ai is not None else np.zeros((s, s), np.float32)
    else:
        p_d = np.where(np.isfinite(p_d), p_d, p_ai if p_ai is not None else 0.0)
        p = w * p_d + (1.0 - w) * (p_ai if p_ai is not None else 0.0)

    c = np.array([s / 2, s / 2])                             # 확대 화면 가운데에 가깝고 큰 덩어리 하나
    def pick(mask):
        nlab, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if nlab <= 1:
            return None
        best = max(range(1, nlab), key=lambda i: stats[i, cv2.CC_STAT_AREA] / (1 + np.linalg.norm(cent[i] - c) / s * 4))
        if stats[best, cv2.CC_STAT_AREA] < 0.002 * s * s:
            return None
        return (lab == best).astype(np.uint8)

    m = (p > THRESH).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    one = pick(m)
    cue = ("깊이" if w >= 0.5 else "AI") if one is not None else None
    if has_red:
        nlab, lab = cv2.connectedComponents(rc.astype(np.uint8))
        if one is not None:                                  # 깊이·AI 덩어리와 겹치는 붉은 덩어리만 합침
            hit = np.unique(lab[(one > 0) & rc])
            hit = hit[hit > 0]
            red_part = np.isin(lab, hit)
            # 붉은 덩어리가 깊이 덩어리보다 훨씬 크면 (살구색 모형 표면 전체가 붉게 잡힌 경우) 색은 쓰지 않는다
            if hit.size and red_part.sum() <= RED_MAX_RATIO * one.sum():
                one = _fill(red_part | (one > 0))
                cue += " + 색"
        else:                                                # 파인 곳을 못 찾았으면 가운데 붉은 덩어리
            one = pick(rc)
            cue = "색" if one is not None else None
    base = {"w_depth": round(w, 2), "cue": cue, **info}
    if one is None:
        return {"points": [], "score": 0.0, **base}
    one = cv2.morphologyEx(one, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    one = (cv2.GaussianBlur(one.astype(np.float32), (0, 0), 2.0) > 0.5).astype(np.uint8)   # 경계 매끄럽게
    cnts, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    eps = 0.01 * cv2.arcLength(cnt, True)
    poly = cv2.approxPolyDP(cnt, eps, True)
    while len(poly) > max_points:                            # 폰에서 손가락으로 고치기 좋게 점 20개 이하
        eps *= 1.4
        poly = cv2.approxPolyDP(cnt, eps, True)
    pts = [[float(px + x0), float(py + y0)] for px, py in poly[:, 0, :]]
    return {"points": pts, "score": round(float(p[one > 0].mean()), 3), **base}
