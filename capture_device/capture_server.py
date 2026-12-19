"""촬영 앱 (측정 기기 쪽). D435i 가 연결된 컴퓨터에서 실행한다.
시연에서는 PC 가 기기 안 소형 컴퓨터 역할을 대신한다. 이 프로그램만 소형 보드로 옮기면 된다.

기기가 하는 일 (가벼운 일만)
  1. 미리보기 + 피부면까지 거리 + 기울기 + 돌릴 방향을 폰으로 실시간 전송 (조이스틱으로 맞추는 용도)
  2. [촬영] 하면 사진 데이터 저장 (팀원 촬영 코드와 같은 파일: data/capture_..._rgb.png, _xyz.npy)
     + 서버에서 자동 경계(깊이 + AI) 제안을 받아 폰에 보여준다
  3. 폰에서 경계를 고치고 [보내기] 를 누르면 사진 데이터 + 경계를 병원 서버(app.py)로 전송
측정 계산(wound_tool.py)은 서버가 한다.

거리와 기울기는 화면 가운데 원(상처 자리) 바깥 고리의 피부 점들로 평면을 구해서 계산한다.
  거리 = 그 피부 평면 점들의 중심까지 거리(Z), 기울기 = 피부면 법선과 카메라 축 사이 각도
  (wound_tool.py 수정본의 distance_mm, tilt_deg 와 같은 정의)

실행
  python capture_server.py                               카메라 사용
  python capture_server.py --fake                        카메라 없이 화면 시험 (가짜 영상)
  python capture_server.py --server http://서버IP:5000   병원 서버가 다른 컴퓨터일 때
  python capture_server.py --https --server https://127.0.0.1:5000   암호화 (app.py 도 --https 로 켠다)
브라우저: http://localhost:5001  (폰: http://이PC의IP:5001, 같은 와이파이)
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
import warnings
from collections import deque
from datetime import datetime
from urllib.parse import urlparse

import cv2
import cvio
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

from arduino_link import ArduinoLink
from plane import fit_plane
from tls import client_context

DEFAULT_SERVER = "http://127.0.0.1:5000"
DEFAULT_KEY = "demo-device-key-change-me"

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")


def sw_version():
    """SW 버전: 저장소 맨 위 VERSION 파일 한 줄 (병원 서버·촬영 기기 공통)."""
    try:
        with open(os.path.join(HERE, "..", "VERSION"), encoding="utf-8") as f:
            return f.read().strip() or "-"
    except OSError:
        return "-"


PATIENT_NOTICE = "환자의 자의적 진단 및 처치 금지"


def page_html(name, patient=False):
    """static 의 화면 파일을 보내면서 맨 아래에 공통 표시(SW 버전)와 환자 화면 표시사항을 붙인다."""
    with open(os.path.join(STATIC, name), encoding="utf-8") as f:
        html = f.read()
    notice = f'<div class="foot-notice">{PATIENT_NOTICE}</div>' if patient else ""
    foot = ('<footer class="sw-foot" style="text-align:center;color:#8a8f98;font-size:12px;line-height:1.8;padding:16px 0 20px">'
            f'{notice}<div class="foot-ver">SW 버전 {sw_version()}</div></footer>'
            '<style>.sw-foot .foot-notice{color:#4b5260;font-size:13px;font-weight:600}</style>')
    html = html.replace("</body>", foot + "</body>", 1)
    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-cache"})
W, H = 640, 480
BASE_RE = re.compile(r"^capture_\d{8}_\d{6}_\d{6}$")
PID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def load_cfg():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cap = json.load(f)
    return {
        "server": cap.get("server", DEFAULT_SERVER),
        "device_key": cap.get("device_key", DEFAULT_KEY),
        "target_mm": cap.get("target_mm", 400),
        "distance_mm": cap.get("distance_mm", [300, 500]),
        "vertical_ok_deg": cap.get("vertical_ok_deg", 3.0),
        "tilt_max_deg": cap.get("tilt_max_deg", 15.0),
        "ring": cap.get("ring", [0.18, 0.26]),
        "arrow_flip_x": cap.get("arrow_flip_x", False),
        "arrow_flip_y": cap.get("arrow_flip_y", False),
        "preview_fps": cap.get("preview_fps", 12),
        "boundary_margin_mm": float(cap.get("boundary_margin_mm", 3.0)),    # 상처 틀을 바깥으로 넓히는 거리 (0 = 안 넓힘)
        "screen_shot_button": bool(cap.get("screen_shot_button", False)),   # 폰 화면 [촬영] 버튼 (기본: 숨김, 기기 버튼으로만 촬영)
        "arduino": {"enabled": True, "port": "auto", "baud": 9600, "require_tof": False, "laser_max_s": 30,
                    **cap.get("arduino", {})},
    }


CFG = load_cfg()


# ---------------- 피부면 평면 (plane.py, wound_tool.py 와 같은 방식) ----------------


def ring_pixels(step=4):
    """피부 기준면을 찾을 점: 파란 원 안 전체 (안쪽 원 포함).
    상처는 원의 일부라 RANSAC 에서 빠지고, 가장 넓은 면 = 피부(모형 윗면)가 잡힌다.
    고리만 쓰면 작은 모형을 책상 위에 놓았을 때 고리가 책상에 걸려 거리·기울기·기준면이 틀어진다."""
    r_out = CFG["ring"][1] * H
    v, u = np.mgrid[0:H:step, 0:W:step]
    r = np.hypot(u - W / 2, v - H / 2)
    sel = r <= r_out
    return u[sel], v[sel]


RING_U, RING_V = ring_pixels()
STEP = 4                                                   # 상처 감지용 격자 (4픽셀마다 1점, 160x120)
GV, GU = np.mgrid[0:H:STEP, 0:W:STEP]
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
NEAR_M = 0.025          # 기준 피부 = 카메라에서 가장 가까운 면 (그보다 2.5 cm 넘게 먼 책상·바닥은 기준에서 뺌)
# 상처 찾기 기준 (완화판): 기준 깊이 = 피부면 잡음 x 2, 단 0.8~2.0 mm 사이
WOUND_MIN_MM, WOUND_MAX_THR_MM = 0.8, 2.0
MIN_WOUND_CELLS = 8      # 이보다 작은 덩어리는 잡음
RIM_BG_FRAC = 0.10       # 바깥 원 둘레의 10% 이상에 닿은 파인 영역만 책상·바닥(배경)으로 본다
SKIN_UP_MM = 10.0        # 피부면보다 1 cm 넘게 솟은 곳(손 등)은 피부로 보지 않는다
MAX_WOUND_MM = 50.0     # 피부면보다 5 cm 넘게 깊은 곳은 상처가 아니라 배경(책상 등)으로 본다 (측정할 모형 깊이 5 cm 이하)

# 실시간 표시가 프레임마다 흔들리지 않게 최근 값을 모아서 쓴다 (상태는 초당 5번 계산)
HIST = {"frames": deque(maxlen=10),    # 깊이 영상 최근 10장 (1초) → 칸마다 평균
        "shown": {},                   # 화면에 보여준 값 (작은 변화는 무시)
        "d": deque(maxlen=4),          # 깊이 격자 최근 4장 → 칸마다 중앙값으로 잡음 줄이기
        "depth": deque(maxlen=20),     # 파인 깊이 최근 20번 (2초) → 중앙값으로 표시
        "dist": deque(maxlen=10), "tilt": deque(maxlen=10),
        "pos_ok": False}


def enclosed_by_skin(d, valid, thr, k, up_mm=SKIN_UP_MM):
    """피부(모형 윗면)로 사방이 둘러싸인 곳 (bool).
    피부 = 기준면에서 -up_mm ~ thr 사이. 피부가 아닌 영역 중 사진 가장자리에 닿는 것은 책상·바닥이고,
    가장자리에 닿지 않고 피부 안에 갇힌 것만 상처 후보다 (도넛의 가운데 구멍).
    구멍과 모형 가장자리 사이 벽이 얇아도 벽이 피부로 잡혀 있으면 구멍과 책상이 붙지 않는다."""
    skin = (valid & (d <= thr) & (d >= -up_mm)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k)            # 피부 위 작은 잡음 구멍과 벽의 작은 틈 메우기
    nlab, lab = cv2.connectedComponents((skin == 0).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return (lab > 0) & ~np.isin(lab, border)


def wound_threshold_mm(rms_m):
    """상처로 보는 최소 깊이 [mm]. 피부면이 거칠게 잡혀도 2 mm 를 넘기지 않는다."""
    return float(np.clip(2.0 * rms_m * 1000.0, WOUND_MIN_MM, WOUND_MAX_THR_MM))


def expand_contour(poly_px, K, c):
    """상처 틀을 바깥으로 boundary_margin_mm 만큼 넓힌다 (중심에서 사방으로 같은 거리).
    깊이 기준으로 잡은 틀은 상처 가장자리(비스듬한 벽, 끝부분)를 안쪽으로 잘라먹는 경향이 있어서 한 겹 감싼다.
    상처 위치 판단(원 안인지)은 넓히기 전 영역으로 하고, 화면 틀과 촬영 후 경계에만 쓴다."""
    margin = float(CFG.get("boundary_margin_mm", 0) or 0)
    pts = np.round(np.asarray(poly_px, np.float64)).astype(np.int32)
    if margin > 0 and len(pts) >= 3:
        r = int(round(margin * K[0] / (float(c[2]) * 1000.0)))      # 피부면 거리에서 margin mm = r 픽셀
        if r > 0:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cnts, key=cv2.contourArea)
            eps = float(STEP)
            p = cv2.approxPolyDP(cnt, eps, True)
            while len(p) > 60:
                eps *= 1.3
                p = cv2.approxPolyDP(cnt, eps, True)
            pts = p[:, 0, :]
    return [[float(px), float(py)] for px, py in pts[:60]]


def wound_status(depth_m, K, n, c, rms_m):
    """피부면보다 파인 곳을 실시간으로 찾아 화면 안 위치를 판단한다 (깊이 기반).
    기준 깊이 = 2 x 피부면 잔차, 0.8~2.0 mm 사이 (wound_threshold_mm)."""
    fx, fy, ppx, ppy = K
    z = depth_m[GV, GU].astype(np.float64)
    valid = (z > 0.05) & (z < 2.0)
    P = np.dstack([(GU - ppx) / fx * z, (GV - ppy) / fy * z, z])
    d = np.where(valid, -((P - c) @ n) * 1000.0, np.nan)      # 피부면에서 안쪽 깊이 [mm]
    HIST["d"].append(d)
    if len(HIST["d"]) >= 2:                                    # 최근 몇 장의 칸별 중앙값 (튀는 잡음 제거)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # 모든 장이 비어 있는 칸 경고 무시
            d = np.nanmedian(np.stack(HIST["d"]), axis=0)
    valid_d = np.isfinite(d)
    d = np.nan_to_num(d, nan=0.0)
    thr = wound_threshold_mm(rms_m)
    rr = np.hypot(GU + STEP / 2 - W / 2, GV + STEP / 2 - H / 2)
    hole = enclosed_by_skin(d, valid_d, thr, K3) & (rr <= CFG["ring"][1] * H)   # 피부에 둘러싸인 곳
    m = ((d > thr) & (d < MAX_WOUND_MM) & (rr <= CFG["ring"][1] * H)).astype(np.uint8)   # 파란 원 안, 배경 제외
    # 작은 점 지우기(열기)는 하지 않는다: 폭 1~2칸(약 5 mm)짜리 가는 홈까지 지워진다. 잡음은 최근 4장 중앙값과 최소 크기로 거른다
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K5)
    # 상처는 사방이 피부로 둘러싸여 있다: 파란 원 가장자리까지 이어진 파인 영역은 모형 밖 책상·바닥으로 보고 뺀다
    nlab, lab = cv2.connectedComponents(m)
    # 단, 긴 홈은 끝만 원에 살짝 닿는다 → 원 둘레의 일부(RIM_BG_FRAC 미만)에만 닿으면 상처로 남긴다
    band = (rr >= CFG["ring"][1] * H - STEP) & (rr <= CFG["ring"][1] * H)
    nband = max(int(band.sum()), 1)
    for i in np.unique(lab[(m > 0) & band]):
        if i > 0 and ((lab == i) & band).sum() / nband >= RIM_BG_FRAC:
            m[lab == i] = 0
    # 테두리 규칙만 쓰면 큰 구멍(타원 몰드)은 얇은 벽을 넘어 책상과 한 덩어리가 되어 통째로 지워진다
    # → 피부에 둘러싸인 곳(hole)도 상처 후보로 더한다
    m = (m | cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_CLOSE, K3)).astype(np.uint8)
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    # 잡음 덩어리 거르기: 덩어리의 깊은 쪽(90%)이 기준보다 0.5 mm 이상 더 깊어야 진짜 파인 곳으로 본다
    for i in range(1, nlab):
        if np.percentile(d[lab == i], 90) < thr + 0.5:
            stats[i, cv2.CC_STAT_AREA] = 0
    gh, gw = m.shape
    cx0, cy0 = gw / 2, gh / 2
    if nlab <= 1 or stats[1:, cv2.CC_STAT_AREA].max() == 0:
        HIST["pos_ok"] = False
        return {"wound_found": False, "position_ok": False, "wound_msg": "상처(파인 곳)를 찾지 못했어요. 상처가 화면에 보이게 해 주세요."}
    best = max(range(1, nlab), key=lambda i: stats[i, cv2.CC_STAT_AREA] / (1 + np.hypot(*(cent[i] - (cx0, cy0))) / gw * 4))
    if stats[best, cv2.CC_STAT_AREA] < MIN_WOUND_CELLS:        # 8칸 = 약 130 픽셀보다 작으면 잡음으로 봄
        HIST["pos_ok"] = False
        return {"wound_found": False, "position_ok": False, "wound_msg": "상처(파인 곳)를 찾지 못했어요. 상처가 화면에 보이게 해 주세요."}
    one = (lab == best)
    x, y, w, h = stats[best, :4]
    edge = x <= 0 or y <= 0 or x + w >= gw or y + h >= gh
    yy, xx = np.nonzero(one)
    r_in = CFG["ring"][0] * H / STEP
    far = float(np.percentile(np.hypot(xx + 0.5 - cx0, yy + 0.5 - cy0), 98))   # 가장자리 잡음 몇 칸은 무시
    in_circle = far <= r_in * (1.25 if HIST["pos_ok"] else 1.15)               # 원 선에 조금 걸쳐도 허용, 한 번 OK 면 더 여유
    HIST["pos_ok"] = bool(in_circle and not edge)
    dx, dy = (cent[best][0] - cx0) * STEP, (cent[best][1] - cy0) * STEP   # 화면 가운데에서 상처 중심까지 [픽셀]
    cnts, _ = cv2.findContours(one.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    poly = cv2.approxPolyDP(cnt, 1.0, True)[:, 0, :]
    contour = expand_contour(poly * STEP, K, c)                   # 격자 점은 픽셀 (px*STEP, py*STEP) 에서 읽은 값
    if edge:
        msg = "상처가 화면 밖으로 잘렸어요."
    elif in_circle:
        msg = "상처가 안쪽 원 안에 잘 들어왔어요."
    elif np.hypot(dx, dy) > 0.25 * r_in * STEP:
        side = " ".join(t for t in (("오른쪽" if dx > 0 else "왼쪽") if abs(dx) > 0.25 * r_in * STEP else "",
                                     ("아래" if dy > 0 else "위") if abs(dy) > 0.25 * r_in * STEP else "") if t)
        msg = f"상처가 화면 {side}에 치우쳤어요. 상처가 가운데 오게 옮겨 주세요."
    else:
        msg = "상처가 안쪽 원보다 커요. 카메라를 조금 멀리 해 주세요."
    return {"wound_found": True, "position_ok": bool(in_circle and not edge), "wound_msg": msg,
            "wound_contour": contour, "wound_offset_px": [round(float(dx), 1), round(float(dy), 1)],
            "wound_depth_mm": wound_depth(float(np.percentile(cv2.blur(d.astype(np.float32), (3, 3))[one], 95)))}


def steady(key, v, band):
    """작은 변화(band 미만)는 무시하고 전에 보여준 값을 그대로 쓴다 → 가만히 있으면 숫자가 안 바뀜."""
    old = HIST["shown"].get(key)
    if old is None or abs(v - old) >= band:
        HIST["shown"][key] = v
        return v
    return old


def wound_depth(v):
    HIST["depth"].append(v)
    return round(steady("depth", float(np.median(HIST["depth"])), 0.5), 1)


def plane_status(depth_m, K):
    """depth_m: 컬러에 맞춘 깊이 [m], K: (fx, fy, ppx, ppy)"""
    fx, fy, ppx, ppy = K
    z = depth_m[RING_V, RING_U]
    ok = (z > 0.05) & (z < 2.0)
    if ok.sum() < 300:
        return {"found": False}
    u, v, z = RING_U[ok], RING_V[ok], z[ok]
    pts = np.c_[(u - ppx) / fx * z, (v - ppy) / fy * z, z]
    r = fit_plane(pts, near=NEAR_M)                    # 가장 가까운 면 = 피부 (책상·바닥은 뺌)
    if r is None:
        return {"found": False}
    n, c, inlier, rms = r
    lo, hi = CFG["distance_mm"]
    HIST["dist"].append(float(c[2] * 1000))
    dist = steady("dist", float(np.median(HIST["dist"])), 3.0)          # 3 mm 미만 변화는 무시
    HIST["tilt"].append(float(np.degrees(np.arccos(min(abs(n[2]), 1.0)))))
    tilt = steady("tilt", float(np.median(HIST["tilt"])), 0.5)          # 0.5° 미만 변화는 무시
    # 렌즈가 보는 방향을 돌려야 할 방향 (영상 기준: x 오른쪽 +, y 아래쪽 +)
    tx = float(np.degrees(np.arctan2(-n[0], -n[2]))) * (-1 if CFG["arrow_flip_x"] else 1)
    ty = float(np.degrees(np.arctan2(-n[1], -n[2]))) * (-1 if CFG["arrow_flip_y"] else 1)
    st = {"found": True, "distance_mm": round(dist, 1), "tilt_deg": round(tilt, 1),
          "turn_x_deg": round(tx, 1), "turn_y_deg": round(ty, 1), "inlier_ratio": round(inlier, 2),
          "distance_ok": lo <= dist <= hi, "vertical_ok": tilt <= CFG["vertical_ok_deg"],
          "tilt_ok": tilt <= CFG["tilt_max_deg"]}
    st.update(wound_status(depth_m, K, n, c, rms))
    # 상처 위치는 안내만 하고 촬영을 막지 않는다 (config.json 의 require_wound_position 을 true 로 바꾸면 다시 막음)
    need_pos = bool(CFG.get("require_wound_position", False))
    st["all_ok"] = bool(st["distance_ok"] and st["tilt_ok"] and (st["position_ok"] or not need_pos))
    return st


# ---------------- 카메라 ----------------
CAPTURE_FRAMES = 10     # 촬영 한 번에 평균 낼 깊이 장수 (30 fps 에서 약 0.3초). 미리보기(HIST["frames"])와 같은 장수


def mean_depth(frames):
    """깊이 여러 장을 칸마다 평균 (0 = 측정 안 됨은 빼고)."""
    stack = np.stack(frames)
    cnt = (stack > 0).sum(axis=0)
    return np.where(cnt > 0, stack.sum(axis=0) / np.maximum(cnt, 1), 0).astype(np.float32)


def depth_to_xyz(z, K):
    """컬러에 맞춘 깊이 [m] -> (H,W,3) 좌표 [m]. 깊이가 없는 칸은 0."""
    fx, fy, ppx, ppy = K
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]].astype(np.float32)
    return np.dstack([(u - ppx) / fx * z, (v - ppy) / fy * z, z]).astype(np.float32)


class Camera:
    def __init__(self, fake=False):
        self.fake = fake
        self.lock = threading.Lock()
        self.rgb = np.zeros((H, W, 3), np.uint8)
        self.status = {"found": False, "camera": "시작하는 중"}
        self.want = None                  # 촬영 요청 (threading.Event, 결과)
        self.last_status_t = 0
        threading.Thread(target=self._run_fake if fake else self._run_real, daemon=True).start()

    def _update(self, rgb, depth_m, K):
        if rgb is not None:
            with self.lock:
                self.rgb = rgb
        if time.time() - self.last_status_t > 0.1:            # 1초에 10번 계산
            self.last_status_t = time.time()
            # 깊이는 프레임마다 0.몇~몇 mm 씩 떨린다 → 최근 1초(10장)를 칸마다 평균해서 쓴다 (0 = 측정 안 됨은 빼고)
            HIST["frames"].append(depth_m)
            depth_m = mean_depth(HIST["frames"])
            st = plane_status(depth_m, K)
            st["camera"] = "가짜 영상" if self.fake else "연결됨"
            with self.lock:
                self.status = st

    def _deliver(self, rgb, xyz):
        if self.want:
            ev, box = self.want
            box["rgb"], box["xyz"] = rgb, xyz
            self.want = None
            ev.set()

    def _run_real(self):
        try:
            import pyrealsense2 as rs
        except ImportError:
            self.status = {"found": False, "camera": "pyrealsense2 가 없음 (pip install pyrealsense2)"}
            return
        while True:
            try:
                pipe, cfg = rs.pipeline(), rs.config()
                cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
                cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
                prof = pipe.start(cfg)
                scale = prof.get_device().first_depth_sensor().get_depth_scale()
                align = rs.align(rs.stream.color)
                while True:
                    fs = pipe.wait_for_frames()
                    c = fs.get_color_frame()
                    if not c:
                        continue
                    rgb = np.asanyarray(c.get_data()).copy()
                    with self.lock:
                        self.rgb = rgb                         # 미리보기는 컬러만 (계산 없음)
                    need_status = time.time() - self.last_status_t > 0.1
                    if not (self.want or need_status):
                        continue
                    # 깊이를 컬러에 맞추는 계산은 무거워서 필요할 때만 한다
                    fa = align.process(fs)
                    d, ca = fa.get_depth_frame(), fa.get_color_frame()
                    if not d or not ca:
                        continue
                    it = d.profile.as_video_stream_profile().intrinsics
                    intr = (it.fx, it.fy, it.ppx, it.ppy)
                    z = np.asanyarray(d.get_data()).astype(np.float32) * scale
                    if self.want:                              # 한 장은 잡음이 커서 경계가 틀어진다 → 여러 장 평균
                        shot_rgb, zs = np.asanyarray(ca.get_data()).copy(), [z]
                        for _ in range(CAPTURE_FRAMES - 1):
                            d2 = align.process(pipe.wait_for_frames()).get_depth_frame()
                            if d2:
                                zs.append(np.asanyarray(d2.get_data()).astype(np.float32) * scale)
                        self._deliver(shot_rgb, depth_to_xyz(mean_depth(zs), intr))
                    if need_status:
                        self._update(None, z, intr)
            except Exception as e:                           # 케이블이 빠지면 2초 뒤 다시 연결
                self.status = {"found": False, "camera": f"카메라 오류: {e}"}
                try:
                    pipe.stop()
                except Exception:
                    pass
                time.sleep(2)

    def _run_fake(self):
        """카메라 없이 화면을 시험하는 가짜 영상. 기울기와 거리가 천천히 바뀐다."""
        fx = fy = 615.0
        ppx, ppy = W / 2, H / 2
        v, u = np.mgrid[0:H, 0:W].astype(np.float32)
        rx, ry = (u - ppx) / fx, (v - ppy) / fy
        rng = np.random.default_rng(0)
        t0 = time.time()
        while True:
            t = time.time() - t0
            # 대부분 기준 안에 머물고, 20초마다 몇 초씩 기준 밖으로 나갔다 온다 (체크가 바뀌는지 보려고)
            out = max(0.0, np.sin(t * 2 * np.pi / 20)) ** 6
            ax, ay = np.radians(3 * np.sin(t / 7) + 16 * out), np.radians(2 * np.sin(t / 9 + 1))
            D = 0.40 + 0.02 * np.sin(t / 11)
            wx = 0.004 * np.sin(t / 8)
            # 평면 z = D + x*tan(ax) + y*tan(ay) 과 광선 교차
            z = D / (1 - rx * np.tan(ax) - ry * np.tan(ay))
            x, y = rx * z, ry * z
            r = ((x - wx) / 0.013) ** 2 + (y / 0.009) ** 2
            z = z + np.where(r < 1, 0.005 * np.clip(1 - r, 0, None) ** 0.7, 0)
            z = (z + rng.normal(0, 0.0004, z.shape)).astype(np.float32)
            rgb = np.full((H, W, 3), (150, 170, 205), np.uint8)
            rgb[r < 1] = (70, 70, 165)
            rgb = cv2.GaussianBlur(rgb, (0, 0), 1.5)
            if self.want:
                self._deliver(rgb, np.dstack([rx * z, ry * z, z]).astype(np.float32))
            self._update(rgb, z, (fx, fy, ppx, ppy))
            time.sleep(1 / 15)

    def frame(self):
        with self.lock:
            return self.rgb.copy(), dict(self.status)

    def capture(self, timeout=5):
        ev, box = threading.Event(), {}
        self.want = (ev, box)
        if not ev.wait(timeout):
            self.want = None
            raise RuntimeError("카메라에서 프레임을 받지 못했습니다")
        return box["rgb"], box["xyz"]


def view_rect():
    """폰 경계 그리기 화면의 확대 범위 (안쪽 원의 1.6배 정사각형). capture.html 의 setView 와 같다."""
    r_in = CFG["ring"][0] * H
    side = min(H, r_in * 2 * 1.6)
    return W / 2 - side / 2, H / 2 - side / 2, side


# ---------------- 웹 ----------------
app = Flask(__name__, static_folder="static", static_url_path="/static")
CAM = None
ARGS = None
LINK = None          # 아두이노 (물리 버튼, ToF 거리, 십자 레이저). 없으면 None


def with_hardware(st):
    """카메라 판단(st)에 아두이노 상태를 붙인다. 아두이노가 연결돼 있고 require_tof 면 ToF 거리도 맞아야 촬영 가능."""
    st = dict(st)
    hw = LINK.state() if LINK else {"connected": False}
    st["hw"] = hw
    if hw.get("connected") and CFG["arduino"].get("require_tof", True):
        st["camera_ok"] = bool(st.get("all_ok"))
        st["all_ok"] = bool(st.get("all_ok") and hw.get("tof_ok"))
    return st


def guide_overlay(img):
    """상처를 넣을 안쪽 원과 피부면을 재는 고리를 영상에 표시."""
    out = img.copy()
    c = (W // 2, H // 2)
    r_in, r_out = int(CFG["ring"][0] * H), int(CFG["ring"][1] * H)
    ring = out.copy()
    cv2.circle(ring, c, r_out, (255, 255, 255), -1)
    cv2.circle(ring, c, r_in, (0, 0, 0), -1)
    m = ring[:, :, 0] == 255
    out[m] = (out[m] * 0.85 + np.array([255, 200, 120]) * 0.15).astype(np.uint8)
    cv2.circle(out, c, r_in, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(out, c, r_out, (255, 200, 120), 1, cv2.LINE_AA)
    cv2.drawMarker(out, c, (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    return out


@app.get("/")
def page():
    return page_html("capture.html", patient=True)


@app.get("/stream")
def stream():
    def gen():
        while True:
            rgb, _ = CAM.frame()
            ok, jpg = cv2.imencode(".jpg", guide_overlay(rgb), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(1 / CFG["preview_fps"])
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


def server_for_phone():
    """폰에서 열 병원 서버 주소. 서버 주소가 localhost 면 폰이 이 기기에 접속한 주소로 바꾼다."""
    u = urlparse(ARGS.server)
    host = u.hostname or "localhost"
    if host in ("127.0.0.1", "localhost", "0.0.0.0"):
        host = request.host.rsplit(":", 1)[0]
    port = u.port or (443 if u.scheme == "https" else 80)
    return f"{u.scheme}://{host}:{port}"


@app.get("/api/status")
def api_status():
    _, st = CAM.frame()
    st = with_hardware(st)
    st["config"] = {k: v for k, v in CFG.items() if k not in ("device_key", "server")}   # 기기 키는 폰에 보내지 않는다
    st["server_view"] = server_for_phone()
    return jsonify(st)


@app.post("/api/capture")
def api_capture():
    _, st = CAM.frame()
    st = with_hardware(st)
    if not st.get("all_ok"):                         # 거리, 기울기, 상처 위치(+ ToF 거리)가 모두 맞을 때만 (폰 버튼도 잠김)
        abort(409, "거리, 기울기, 상처 위치가 모두 기준 안일 때만 촬영할 수 있습니다")
    try:
        rgb, xyz = CAM.capture()
    except RuntimeError as e:
        abort(503, str(e))
    name = "capture_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    os.makedirs(ARGS.data, exist_ok=True)
    base = os.path.join(ARGS.data, name)
    cvio.imwrite(base + "_rgb.png", rgb)
    np.save(base + "_xyz.npy", xyz)
    with open(base + "_status.json", "w", encoding="utf-8") as f:      # 찍은 순간의 거리, 기울기 기록
        json.dump(st, f, ensure_ascii=False)
    # 처음 경계: 촬영 전 노란 틀. 틀이 없으면 서버 자동 경계. 둘 다 없으면 폰에서 직접 그리면 된다
    x, y, side = view_rect()
    live = st.get("wound_contour") or []
    if len(live) >= 3:
        # 버튼 누른 순간 화면에 보이던 노란 틀을 그대로 경계로 쓴다 (서버에서 다시 계산하면 모양이 바뀜)
        ai = {"points": [[round(float(px), 1), round(float(py), 1)] for px, py in live], "cue": "촬영 전 틀", "error": None}
    else:
        ai = request_segment(name, base, x, y, side)
    return jsonify({"base": name, "photo": f"/captures/{name}_rgb.png", "status": st,
                    "view": {"x": x, "y": y, "s": side}, "ai": ai})


def request_segment(name, base, x, y, side):
    """촬영 전 틀이 없을 때만: 병원 서버에 자동 경계 계산을 부탁한다. 실패하면 폰에서 직접 그리면 된다."""
    ai = {"points": [], "error": None}
    try:
        with open(base + "_rgb.png", "rb") as f1, open(base + "_xyz.npy", "rb") as f2:
            code, res = post_multipart(f"{ARGS.server}/api/segment",
                                       {"x": x, "y": y, "s": side, "r_in": CFG["ring"][0] * H, "r_out": CFG["ring"][1] * H},
                                       {"rgb": (name + "_rgb.png", f1.read()), "xyz": (name + "_xyz.npy", f2.read())},
                                       ARGS.key, timeout=30)
        if res.get("ok"):
            ai = {"points": res.get("points", []), "score": res.get("score"), "w_depth": res.get("w_depth"), "cue": res.get("cue"),
                  "snr": res.get("snr"), "error": None}
        else:
            ai["error"] = res.get("error", f"서버 오류 {code}")
    except Exception as e:
        ai["error"] = f"서버에 연결하지 못했습니다 ({e})"
    return ai


@app.get("/captures/<fn>")
def captures(fn):
    if not (fn.endswith("_rgb.png") and BASE_RE.match(fn[:-8])):
        abort(404)
    return send_from_directory(ARGS.data, fn)


def post_multipart(url, fields, files, key, timeout=300):
    """fields: {이름: 문자열}, files: {이름: (파일명, bytes)}"""
    bd = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f"--{bd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, (fn, data) in files.items():
        out.append(f"--{bd}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
                   "Content-Type: application/octet-stream\r\n\r\n".encode())
        out += [data, b"\r\n"]
    out.append(f"--{bd}--\r\n".encode())
    req = urllib.request.Request(url, data=b"".join(out), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={bd}", "X-Device-Key": key})
    try:
        ctx = client_context(ARGS.server_cert) if url.startswith("https") else None
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"ok": False, "error": body[-500:]}


@app.post("/api/patient-check")
def api_patient_check():
    """처음에 한 번 환자를 병원 서버에 확인한다 (환자 홈에서 온 표, 또는 ID·비밀번호).
    서버가 촬영용 표(token)를 돌려주고, 보낼 때는 비밀번호 대신 이 표를 쓴다. 기기는 아무것도 저장하지 않는다."""
    b = request.get_json(force=True)
    try:
        code, res = post_multipart(f"{ARGS.server}/api/device/patient-check",
                                   {"patient": str(b.get("patient", "")).strip(), "password": b.get("password", ""),
                                    "token": b.get("token", "")}, {}, ARGS.key, timeout=15)
    except Exception as e:
        return jsonify({"ok": False, "error": f"서버에 연결하지 못했습니다 ({e})"}), 502
    return jsonify(res), (200 if res.get("ok") else code)


@app.post("/api/symptom-alert")
def api_symptom_alert():
    """촬영 전 체크에서 '바로 병원' 문항을 골랐을 때: 촬영하지 않고 병원 서버에 알림만 보낸다."""
    b = request.get_json(force=True)
    sym = b.get("symptoms") or {}
    sym = {k: [str(i)[:32] for i in (sym.get(k) or [])][:20] for k in ("watch", "urgent")}
    try:
        code, res = post_multipart(f"{ARGS.server}/api/device/symptom-alert",
                                   {"token": b.get("token", ""), "symptoms": json.dumps(sym)}, {}, ARGS.key, timeout=15)
    except Exception as e:
        return jsonify({"ok": False, "error": f"서버에 연결하지 못했습니다 ({e})"}), 502
    return jsonify(res), (200 if res.get("ok") else code)


@app.post("/api/send")
def api_send():
    """찍은 사진 데이터 + 폰에서 그린 상처 경계를 병원 서버로 보낸다. 측정은 서버가 한다."""
    b = request.get_json(force=True)
    name, pts = b.get("base", ""), b.get("points") or []
    pid = str(b.get("patient", "")).strip().upper()   # df-001 처럼 소문자로 쳐도 DF-001 로
    source = b.get("source") if b.get("source") in ("auto", "auto_edited", "manual") else "manual"
    if not BASE_RE.match(name):
        abort(400, "잘못된 촬영 이름")
    if not PID_RE.match(pid):
        abort(400, "환자 ID 는 영문, 숫자, -, _ 만 쓸 수 있습니다")
    if len(pts) < 3:
        abort(400, "경계 점을 3개 이상 찍어 주세요")
    base = os.path.join(ARGS.data, name)
    if not os.path.exists(base + "_xyz.npy"):
        abort(404, "촬영 파일이 없습니다")
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(pts, np.float64)).astype(np.int32).reshape(-1, 1, 2)], 255)
    cvio.imwrite(base + "_mask.png", mask)
    try:                                            # 경계를 자동 그대로 / 자동 후 수정 / 직접 그림 중 무엇으로 했는지 기록
        with open(base + "_status.json", encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    st["boundary_source"] = source
    sym = b.get("symptoms")                           # 촬영 전 체크 문항 답 → 병원 서버가 측정 기록에 붙인다
    if isinstance(sym, dict):
        st["symptoms"] = {k: [str(i)[:32] for i in (sym.get(k) or [])][:20] for k in ("watch", "urgent")}
    with open(base + "_status.json", "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)

    files = {}
    for k, suf in (("rgb", "_rgb.png"), ("xyz", "_xyz.npy"), ("mask", "_mask.png"), ("status", "_status.json")):
        if os.path.exists(base + suf):
            with open(base + suf, "rb") as f:
                files[k] = (name + suf, f.read())
    try:
        code, res = post_multipart(f"{ARGS.server}/api/capture-upload/{pid}", {"name": name, "token": b.get("token", "")}, files, ARGS.key)
    except Exception as e:                          # 서버에 연결 안 됨: 사진 데이터는 data/ 에 남아 있다
        return jsonify({"ok": False, "error": f"서버에 연결하지 못했습니다 ({e}). 사진 데이터는 기기에 저장돼 있습니다."}), 502
    if code >= 400 and "error" not in res:
        res = {"ok": False, "error": f"서버 거절 {code}: {res}"}
    return jsonify(res), (200 if res.get("ok") else code)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="카메라 없이 가짜 영상으로 시험")
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="촬영 파일 저장 폴더")
    ap.add_argument("--server", default=CFG["server"], help="병원 서버 주소 (기본: config.json 의 server)")
    ap.add_argument("--key", default=CFG["device_key"], help="기기 키 (기본: config.json 의 device_key)")
    ap.add_argument("--host", default="0.0.0.0", help="폰에서 보려면 0.0.0.0 (기본)")
    ap.add_argument("--https", action="store_true", help="폰 ↔ 기기 통신 암호화 (certs/ 의 인증서)")
    ap.add_argument("--server-cert", default=None, help="https 병원 서버의 인증서 파일 (기본: certs/server.crt, 없으면 같은 PC의 ../hospital_server/certs/wound.crt)")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--arduino-port", default=None, help="아두이노 COM 포트 (기본: config.json arduino.port, auto = 자동 찾기)")
    ap.add_argument("--no-arduino", action="store_true", help="아두이노(버튼·ToF·레이저) 없이 실행")
    ap.add_argument("--exit-on-long", action="store_true",
                    help="아두이노 버튼을 길게 누르면 촬영 앱을 끈다 (launcher.py 가 켤 때 붙임 → 병원 서버도 같이 꺼짐)")
    ARGS = ap.parse_args()
    ARGS.data = os.path.abspath(ARGS.data)
    if not ARGS.server_cert:                        # 병원 서버 인증서: 기기에 복사해 둔 것 → 없으면 같은 PC 의 서버 폴더(시연용)
        for c in (os.path.join(HERE, "certs", "server.crt"),
                  os.path.join(HERE, "..", "hospital_server", "certs", "wound.crt")):
            if os.path.exists(c):
                ARGS.server_cert = os.path.abspath(c)
                break
    ARGS.server = ARGS.server.rstrip("/")
    CAM = Camera(fake=ARGS.fake)
    ac = CFG["arduino"]
    if ac.get("enabled", True) and not ARGS.no_arduino:
        LINK = ArduinoLink(ARGS.arduino_port or ac.get("port", "auto"), int(ac.get("baud", 9600)),
                           tuple(CFG["distance_mm"]), float(ac.get("laser_max_s", 30)),
                           laser_needs_tof=bool(ac.get("require_tof", False)))
        if ARGS.exit_on_long:
            def _watch_long():
                start = LINK.state()["long_seq"]
                while True:
                    time.sleep(0.2)
                    if LINK.state()["long_seq"] > start:
                        print("버튼을 길게 눌렀습니다: 촬영 앱을 끕니다")
                        try:
                            LINK.laser(False)
                            time.sleep(0.3)
                        finally:
                            os._exit(0)
            threading.Thread(target=_watch_long, daemon=True).start()
    print(f"병원 서버: {ARGS.server}")
    ctx = None
    if ARGS.https:
        from tls import server_context
        ctx = server_context()
    print(f"촬영 앱: http{'s' if ARGS.https else ''}://localhost:{ARGS.port}")
    app.run(host=ARGS.host, port=ARGS.port, threaded=True, debug=False, ssl_context=ctx)
