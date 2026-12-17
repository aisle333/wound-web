#!/usr/bin/env python3
"""
wound_tool.py - 상처 깊이 측정 / 사진 위 표시 / 이전 측정과 시각 비교

[웹 연동 수정본] 원본에서 바꾼 곳은 2군데뿐이다 ("[웹 연동 수정]" 으로 검색).
  1. 촬영 거리 = 상처 안 깊이 중앙값 -> 상처 둘레 피부면(기준면)까지 거리
  2. metrics 에 tilt_deg (피부면 대비 카메라 기울기) 추가
  촬영 거리 기준은 원본 그대로 300~500 mm (REQ-S-03)

캡처 스크립트가 저장한 파일(capture_xxx_rgb.png, _xyz.npy)을 입력으로 사용합니다.
필요 패키지: numpy, opencv-python, pillow, matplotlib  (open3d 불필요)

사용법
  python wound_tool.py measure data/capture_20261214_101500_123456 --patient P001
  python wound_tool.py measure data/capture_... --patient P001 --mask mask.png   (SAM 등으로 만든 마스크)
  python wound_tool.py measure data/capture_... --patient P001 --grabcut         (사각형 지정 후 자동 분할)
  python wound_tool.py compare --patient P001                  (최근 두 회차 비교)
  python wound_tool.py compare --patient P001 --prev 20261201_090000 --curr 20261214_101500
  python wound_tool.py trend --patient P001                    (전체 경과 그래프)
  python wound_tool.py view3d --patient P001 --show            (3D 표면만 따로 보기, 마우스 회전)
  python wound_tool.py view3d --patient P001 --texture photo --zscale 3
  python wound_tool.py review --patient P001 --comment "경과를 계속 지켜볼게요."   (의료진 확인)
  python wound_tool.py patient --patient P001                  (환자용 화면, 확인 후에만 생성)
  python wound_tool.py patient --patient P001 --preview        (확인 전 시안)

결과는 history/<환자ID>/<촬영시각>/ 에 저장됩니다. 의료진 화면은 report.png 한 장입니다. 환자 실명은 저장하지 않고 ID만 사용합니다.
"""
import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from functools import lru_cache

import cv2
import cvio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------
# 설정
# ------------------------------------------------------------------
HISTORY_DIR = "history"
MIN_DISTANCE_MM, MAX_DISTANCE_MM = 300, 500   # 촬영 거리 기준 (REQ-S-03). 원본 값 그대로
NOISE_MM = 1.0          # 이보다 얕은 깊이는 센서 노이즈로 보고 부피에서 제외
MAX_WOUND_DEPTH_MM = 50.0   # [웹 연동 수정] 기준면보다 50 mm 넘게 깊은 값은 잡음·배경(책상 등)으로 보고 버린다 (측정할 모형 깊이 5 cm 이하)
NEAR_SURFACE_M = 0.025      # [웹 연동 수정] 기준면은 카메라에 가장 가까운 면(피부·몰드 윗면)에서 찾는다. 2.5 cm 넘게 먼 책상·바닥은 뺀다
DEPTH_TOL_MM = 1.0      # 깊이 측정 오차 가정값(mm). 팬텀 실측 후 확정할 것. 이 안의 변화는 "불명확"으로 표시
RANSAC_THRESH_M = 0.002 # 기준면 inlier 거리 2 mm
PANEL = 480             # 비교 이미지 한 칸 크기(px)
DISCLAIMER_KO = "참고용 수치이며 최종 판단은 의료진이 합니다. AI/영상 기반 측정 결과입니다."
DISCLAIMER_EN = "Reference only. Final judgment is made by medical staff."


# ------------------------------------------------------------------
# 글꼴 / 텍스트 (한글 지원)
# ------------------------------------------------------------------
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]


@lru_cache(maxsize=None)
def _font(size):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size), True
            except Exception:
                pass
    return ImageFont.load_default(), False


def has_korean():
    return _font(12)[1]


def L(ko, en):
    """한글 글꼴이 없으면 영어 라벨로 대체"""
    return ko if has_korean() else en


def draw_texts(img_bgr, items):
    """items: (xy, text, size, rgb, bg_rgb|None, anchor)  -> 새 BGR 이미지"""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, text, size, rgb, bg, anchor in items:
        f = _font(size)[0]
        if bg is not None:
            b = d.textbbox(xy, text, font=f, anchor=anchor)
            d.rectangle((b[0] - 6, b[1] - 3, b[2] + 6, b[3] + 3), fill=bg)
        d.text(xy, text, font=f, fill=rgb, anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------
# 입출력
# ------------------------------------------------------------------
def capture_base(path):
    for suf in ("_rgb.png", "_xyz.npy", "_depth.npy", "_cloud.ply"):
        if path.endswith(suf):
            return path[: -len(suf)]
    return path


def load_capture(base):
    rgb = cvio.imread(base + "_rgb.png")
    if rgb is None:
        sys.exit(f"RGB 파일을 찾을 수 없습니다: {base}_rgb.png")
    if not os.path.exists(base + "_xyz.npy"):
        sys.exit(f"xyz 파일을 찾을 수 없습니다: {base}_xyz.npy")
    xyz = np.load(base + "_xyz.npy").astype(np.float64)
    bad = ~np.isfinite(xyz).all(axis=2) | (xyz[:, :, 2] <= 0)
    xyz[bad] = np.nan
    return rgb, xyz


def timestamp_of(base):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(base))
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def patient_dir(pid):
    return os.path.join(HISTORY_DIR, pid)


def list_records(pid):
    d = patient_dir(pid)
    if not os.path.isdir(d):
        return []
    return sorted(
        x for x in os.listdir(d)
        if os.path.exists(os.path.join(d, x, "record.json"))
    )


def load_record(pid, name, arrays=True):
    d = os.path.join(patient_dir(pid), name)
    with open(os.path.join(d, "record.json"), encoding="utf-8") as f:
        rec = json.load(f)
    rec["dir"] = d
    if not arrays:
        return rec
    rec["rgb"] = cvio.imread(os.path.join(d, "rgb.png"))
    rec["mask"] = cvio.imread(os.path.join(d, "mask.png"), 0) > 127
    rec["depth_mm"] = np.load(os.path.join(d, "depth_mm.npy"))
    return rec


# ------------------------------------------------------------------
# 상처 영역 지정
# ------------------------------------------------------------------
def draw_polygon(img):
    scale = 1.5
    pts = []
    win = "Wound outline: L-click add / R-click undo / Enter done / Esc cancel"

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((int(x / scale), int(y / scale)))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, cb)
    while True:
        view = img.copy()
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts)], len(pts) > 2, (0, 255, 255), 1)
        for p in pts:
            cv2.circle(view, p, 3, (0, 0, 255), -1)
        view = cv2.resize(view, None, fx=scale, fy=scale)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10) and len(pts) >= 3:
            break
        if k == 27:
            cv2.destroyAllWindows()
            sys.exit("취소되었습니다.")
    cv2.destroyAllWindows()
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(pts)], 255)
    return mask > 0


def grabcut_mask(img):
    r = cv2.selectROI("Drag a box around the wound, then Enter", img, False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        sys.exit("영역이 선택되지 않았습니다.")
    gc = np.zeros(img.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc, r, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    mask = ((gc == 1) | (gc == 3)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        mask = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, cnts, -1, 1, -1)
    view = img.copy()
    cv2.drawContours(view, cnts, -1, (0, 255, 255), 2)
    cv2.imshow("GrabCut result: Enter=accept / Esc=draw polygon instead", view)
    k = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()
    if k == 27:
        return draw_polygon(img)
    return mask > 0


def get_mask(rgb, args):
    if args.mask:
        m = cvio.imread(args.mask, 0)
        if m is None:
            sys.exit(f"마스크 파일을 읽을 수 없습니다: {args.mask}")
        if m.shape != rgb.shape[:2]:
            m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return m > 127
    if args.grabcut:
        return grabcut_mask(rgb)
    return draw_polygon(rgb)


# ------------------------------------------------------------------
# 측정 핵심: 기준면 피팅 -> 깊이맵 -> 면적 / 깊이 / 부피
# ------------------------------------------------------------------
def fit_plane_ransac(pts, iters=400, thresh=RANSAC_THRESH_M):
    rng = np.random.default_rng(0)
    if len(pts) > 6000:
        pts = pts[rng.choice(len(pts), 6000, replace=False)]
    best_in, best = None, -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        inl = np.abs((pts - s[0]) @ n) < thresh
        c = inl.sum()
        if c > best:
            best, best_in = c, inl
    if best_in is None or best < 50:
        raise RuntimeError("기준면을 찾지 못했습니다 (상처 주변 깊이 데이터 부족)")
    P = pts[best_in]
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    if n[2] > 0:          # 법선이 카메라 쪽(-Z)을 향하도록
        n = -n
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return n, c, rms, float(best_in.mean())


def ring_mask(mask):
    area = mask.sum()
    r = np.sqrt(area / np.pi)
    gap = max(3, int(0.10 * r))
    width = max(10, int(0.5 * r))
    k = lambda px: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    m8 = mask.astype(np.uint8)
    inner = cv2.dilate(m8, k(gap)) > 0
    outer = cv2.dilate(m8, k(gap + width)) > 0
    return outer & ~inner


def fill_holes(a):
    """[웹 연동 수정] 비어 있는(NaN) 칸을 주변 값의 평균으로 채운다. 가까운 이웃부터 점점 넓게 본다."""
    out = a.astype(np.float64).copy()
    ok = np.isfinite(a)
    x = np.where(ok, a, 0.0).astype(np.float32)
    w = ok.astype(np.float32)
    for k in (3, 5, 9, 17, 33, 65):
        num, den = cv2.blur(x, (k, k)), cv2.blur(w, (k, k))
        m = ~np.isfinite(out) & (den > 0.05)
        out[m] = num[m] / den[m]
        if np.isfinite(out).all():
            break
    out[~np.isfinite(out)] = 0.0
    return out


def measure_volume(xyz, mask, noise_mm=NOISE_MM):
    warnings = []
    valid = np.isfinite(xyz[:, :, 2])
    ring = ring_mask(mask) & valid
    if ring.sum() < 200:
        raise RuntimeError("상처 주변 유효 깊이 점이 부족합니다. 거리/각도를 조정해 재촬영하세요.")
    pts = xyz[ring]
    near = pts[pts[:, 2] <= np.percentile(pts[:, 2], 2) + NEAR_SURFACE_M]   # [웹 연동 수정] 가장 가까운 면만
    n, c, rms, inlier_ratio = fit_plane_ransac(near if len(near) >= 200 else pts)

    # 깊이맵: 기준면에서 카메라 반대 방향(상처 안쪽)으로의 거리 [m]
    dmap = -((xyz - c) @ n)
    # [웹 연동 수정] 기준면 위로 5 mm 넘게 튀어나오거나 MAX_WOUND_DEPTH_MM(50 mm) 넘게 깊은 값은 잡음·배경 → 비어 있는 값으로 보고 아래에서 보간
    dmap[(dmap * 1000.0 < -5.0) | (dmap * 1000.0 > MAX_WOUND_DEPTH_MM)] = np.nan
    # [웹 연동 수정] 주변(5x5) 중앙값과 5 mm 넘게 다른 튀는 점도 비어 있는 값으로 (가장자리 잡음)
    med = cv2.medianBlur(np.nan_to_num(dmap * 1000.0, nan=0.0).astype(np.float32), 5)
    dmap[np.abs(dmap * 1000.0 - med) > 5.0] = np.nan

    # 마스크 안의 구멍(깊이 미수신) 보간
    hole_in = mask & ~np.isfinite(dmap)
    filled_ratio = float(hole_in.sum() / max(mask.sum(), 1))
    if hole_in.any():
        ys, xs = np.where(mask)
        pad = 6
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
        sub = dmap[y0:y1, x0:x1]
        hm = (~np.isfinite(sub)).astype(np.uint8) * 255
        filled = fill_holes(sub)   # [웹 연동 수정] 원래 cv2.inpaint(float) — 실수 입력에서 ±1 m 넘는 엉뚱한 값을 만들어서 교체
        sub2 = np.where(np.isfinite(sub), sub, filled)
        dmap[y0:y1, x0:x1] = sub2
    if filled_ratio > 0.20:
        warnings.append(f"마스크 내 깊이 결측 {filled_ratio*100:.0f}% (보간값 비중 큼)")

    # 약한 잡음 제거
    d_f = np.nan_to_num(dmap, nan=0.0).astype(np.float32)
    d_f = cv2.medianBlur(d_f, 5)
    d_mm = np.clip(d_f * 1000.0, 0.0, MAX_WOUND_DEPTH_MM)   # [웹 연동 수정] 피부면 위(음수)는 0, 50 mm 초과는 자름

    # 픽셀이 기준면에 투영된 면적 [m^2]
    du = np.gradient(xyz, axis=1)
    dv = np.gradient(xyz, axis=0)
    area_px = np.abs((np.cross(du, dv) @ n))
    # [웹 연동 수정] 튀는 깊이 점 주변은 기울기가 비정상으로 커서 면적이 부풀려진다 → 상처 안 중앙값의 3배 넘는 칸은 중앙값으로
    med_area = np.nanmedian(area_px[mask])
    area_px = np.where(np.isfinite(area_px) & (area_px <= 3 * med_area), area_px, med_area)
    mean_area = float(np.mean(area_px[mask]))

    depth_eff = np.where(mask & (d_mm > noise_mm), d_mm, 0.0)   # mm
    volume_ml = float(np.sum(depth_eff / 1000.0 * area_px) * 1e6)   # m^3 -> mL(cm^3)
    area_cm2 = float(np.sum(area_px[mask]) * 1e4)
    vals = d_mm[mask]
    max_depth_mm = float(np.percentile(vals, 99))
    mean_depth_mm = volume_ml * 10.0 / area_cm2 if area_cm2 > 0 else 0.0   # mL/cm^2 -> cm -> mm

    dist_mm = float(c[2] * 1000.0)   # [웹 연동 수정] 상처 둘레 피부면(기준면) 기준 거리. 원래: 상처 안 깊이의 중앙값
    if not (MIN_DISTANCE_MM <= dist_mm <= MAX_DISTANCE_MM):
        warnings.append(f"촬영 거리 {dist_mm:.0f} mm (권장 {MIN_DISTANCE_MM}~{MAX_DISTANCE_MM} mm)")
    if rms * 1000 > 1.5:
        warnings.append(f"기준면 피팅 잔차 {rms*1000:.1f} mm 큼 (주변 피부가 평평하지 않거나 노이즈)")
    if max_depth_mm < 2 * noise_mm:
        warnings.append("상처가 매우 얕아 센서 노이즈와 구분이 어렵습니다")

    ys, xs = np.where(mask)
    mm_per_px = float(np.sqrt(mean_area) * 1000.0)
    extent_mm = float(max(np.ptp(xs) + 1, np.ptp(ys) + 1) * mm_per_px)
    metrics = dict(
        volume_ml=round(volume_ml, 4),
        area_cm2=round(area_cm2, 3),
        max_depth_mm=round(max_depth_mm, 2),
        mean_depth_mm=round(mean_depth_mm, 2),
        distance_mm=round(dist_mm, 1),
        plane_rms_mm=round(rms * 1000, 3),
        filled_ratio=round(filled_ratio, 3),
        mm_per_px=round(mm_per_px, 4),
        extent_mm=round(extent_mm, 2),
        centroid_px=[float(xs.mean()), float(ys.mean())],
        tilt_deg=round(float(np.degrees(np.arccos(min(abs(n[2]), 1.0)))), 1),   # [웹 연동 수정] 피부면 대비 카메라 기울기
    )
    return metrics, np.where(mask, d_mm, 0.0).astype(np.float32), warnings


# ------------------------------------------------------------------
# 오버레이 그리기
# ------------------------------------------------------------------
def render_overlay(rgb, mask, depth_mm, vmax, label, caption=None, mm_per_px=None, colorbar=True):
    img = rgb.copy()
    norm = np.clip(depth_mm / max(vmax, 1e-6), 0, 1)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    m3 = mask[:, :, None]
    img = np.where(m3, cv2.addWeighted(img, 0.45, color, 0.55, 0), img)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (255, 255, 255), 2)
    if mask.any():   # 가장 깊은 지점 십자 표시
        dm = np.where(mask, depth_mm, -1)
        py, px_ = np.unravel_index(np.argmax(dm), dm.shape)
        cv2.circle(img, (int(px_), int(py)), 7, (0, 0, 0), 3)
        cv2.circle(img, (int(px_), int(py)), 7, (255, 255, 255), 1)
        cv2.line(img, (int(px_) - 11, int(py)), (int(px_) + 11, int(py)), (255, 255, 255), 1)
        cv2.line(img, (int(px_), int(py) - 11), (int(px_), int(py) + 11), (255, 255, 255), 1)

    H, W = img.shape[:2]
    items = []
    ys, xs = np.where(mask)
    if len(xs) and label:
        cx = int(xs.mean())
        top, bot = int(ys.min()), int(ys.max())
        ly = top - 14 if top > 50 else min(bot + 14, H - 40)
        anchor = "md" if top > 50 else "ma"
        items.append(((cx, ly), label, 26, (255, 255, 255), (0, 0, 0), anchor))

    # 컬러바 (오른쪽)
    if colorbar:
        bx0, bx1, by0, by1 = W - 26, W - 12, 60, H - 60
        bar = (np.linspace(1, 0, by1 - by0)[:, None] * np.ones((1, bx1 - bx0)) * 255).astype(np.uint8)
        img[by0:by1, bx0:bx1] = cv2.applyColorMap(bar, cv2.COLORMAP_TURBO)
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (255, 255, 255), 1)
        items.append(((bx0 - 4, by0), f"{vmax:.0f} mm", 14, (255, 255, 255), (0, 0, 0), "rm"))
        items.append(((bx0 - 4, by1), "0", 14, (255, 255, 255), (0, 0, 0), "rm"))

    if caption:
        items.append(((10, 8), caption, 20, (255, 255, 255), (0, 0, 0), "la"))

    # 스케일바 1 cm
    if mm_per_px:
        px = int(round(10.0 / mm_per_px))
        if 8 < px < W * 0.6:
            x0, y0 = 14, H - 22
            cv2.line(img, (x0, y0), (x0 + px, y0), (255, 255, 255), 3)
            items.append(((x0, y0 - 6), "1 cm", 14, (255, 255, 255), (0, 0, 0), "ls"))
    return draw_texts(img, items)


def fmt_label(m):
    return f"{L('최대 깊이', 'Max depth')} {m['max_depth_mm']:.1f} mm"


def info_bar(img, m, tstr):
    H, W = img.shape[:2]
    bar = np.zeros((70, W, 3), np.uint8) + 25
    txt = (f"{tstr}   {L('최대 깊이', 'Max depth')} {m['max_depth_mm']:.1f} mm   "
           f"{L('평균 깊이', 'Mean depth')} {m['mean_depth_mm']:.1f} mm   "
           f"{L('면적', 'Area')} {m['area_cm2']:.2f} cm²")
    out = np.vstack([img, bar])
    return draw_texts(out, [
        ((12, H + 8), txt, 18, (255, 255, 255), None, "la"),
        ((12, H + 38), L(DISCLAIMER_KO, DISCLAIMER_EN), 15, (200, 200, 200), None, "la"),
    ])


def pretty_ts(name):
    try:
        return datetime.strptime(name, "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return name


# ------------------------------------------------------------------
# 사진 위 입체 표현 (음영 + 1 mm 등고선)
# ------------------------------------------------------------------
def render_relief(rgb, mask, depth_mm, vmax, label, mm_per_px, caption=None):
    d = cv2.GaussianBlur(depth_mm.astype(np.float32), (0, 0), 1.5)
    gy, gx = np.gradient(d / mm_per_px)               # 기울기 (mm/mm)
    nrm = np.dstack([-gx, -gy, np.ones_like(d)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    light = np.array([-0.5, -0.6, 0.62]); light /= np.linalg.norm(light)
    shade = np.clip(nrm @ light, 0, 1)
    shade = (shade - shade[~mask].mean() if (~mask).any() else shade - shade.mean())
    k = 1.8                                           # 음영 강도
    lit = np.clip(rgb.astype(np.float32) * (1.0 + k * shade[:, :, None]), 0, 255)
    norm = np.clip(depth_mm / max(vmax, 1e-6), 0, 1)
    col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    out = np.where(mask[:, :, None], 0.62 * lit + 0.38 * col, rgb.astype(np.float32))
    out = out.astype(np.uint8)
    # 1 mm 간격 등고선
    for lv in np.arange(1.0, vmax + 1e-6, 1.0):
        cnts, _ = cv2.findContours(((d >= lv) & mask).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
    H, W = out.shape[:2]
    items = [((W // 2, H - 14), L("흰 선 = 깊이 1 mm 간격 등고선", "White lines = 1 mm depth contours"),
              15, (255, 255, 255), (0, 0, 0), "mb")]
    ys, xs = np.where(mask)
    if len(xs):
        top = int(ys.min())
        items.append(((int(xs.mean()), max(top - 12, 30)), label, 26, (255, 255, 255), (0, 0, 0), "md"))
    if caption:
        items.append(((10, 8), caption, 20, (255, 255, 255), (0, 0, 0), "la"))
    return draw_texts(out, items)


def _mpl():
    import matplotlib
    from matplotlib import font_manager
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
                matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
                break
            except Exception:
                pass
    matplotlib.rcParams["axes.unicode_minus"] = False
    return matplotlib


def guidance_lines(m, warnings):
    """내부 경고를 사용자가 바로 행동할 수 있는 문구로 바꾼다."""
    out = []
    for w in warnings or []:
        if "촬영 거리" in w:
            out.append(L(f"촬영 거리가 권장 범위({MIN_DISTANCE_MM//10}~{MAX_DISTANCE_MM//10} cm)를 벗어났습니다. 거리를 맞춰 다시 촬영하세요.",
                         "Distance out of range. Adjust and retake."))
        elif "결측" in w:
            out.append(L("일부 깊이를 읽지 못했습니다. 조명이나 각도를 바꿔 다시 촬영하세요.",
                         "Some depth data missing. Change lighting/angle and retake."))
        elif "잔차" in w:
            out.append(L("상처 주변 피부가 평평하지 않아 오차가 커질 수 있습니다.",
                         "Surrounding skin is uneven; error may be larger."))
        elif "얕아" in w:
            out.append(L("상처가 매우 얕아 변화 판단이 어렵습니다.", "Very shallow; changes are hard to judge."))
        else:
            out.append(w)
    if not out:
        out.append(L("측정 상태 양호", "Measurement quality OK"))
    return out


def _change_text(cur, ref):
    """깊이 변화 -> (기호, 문구, 색, 오차이내 여부). 호전/악화 같은 판단어는 쓰지 않는다."""
    dd = cur - ref
    if abs(dd) <= DEPTH_TOL_MM:
        return "━", L(f"{dd:+.1f} mm", f"{dd:+.1f} mm"), "#a0a0a0", True
    if dd < 0:
        return "▼", f"{abs(dd):.1f} mm {L('얕아짐', 'shallower')}", "#5aa9ff", False
    return "▲", f"{dd:.1f} mm {L('깊어짐', 'deeper')}", "#ffb454", False


SECTION_STEPS_MM = (5, 10, 20, 30, 40, 50)   # 단면 그래프 깊이 축 눈금 후보. 측정할 모형 깊이는 5 cm 이하


def section_top_mm(max_depth_mm):
    """단면 그래프 깊이 축 끝 [mm]: 최대 깊이의 1.1배를 넘는 가장 작은 눈금, MAX_WOUND_DEPTH_MM(50) 이하."""
    for s in SECTION_STEPS_MM:
        if s >= max_depth_mm * 1.1:
            return float(min(s, MAX_WOUND_DEPTH_MM))
    return float(MAX_WOUND_DEPTH_MM)


def render_3d(hist, out_path, prev="auto", texture="depth", zscale=2.0, show=False, step=2, mode="report"):
    """hist: 시간순 기록 전체(마지막이 현재, arrays 포함).
    의료진용 한 페이지: 3D + 사진 위 깊이 + 수치표/신뢰도 + 변화 + 경과 + 안내."""
    mpl = _mpl()
    if not show:
        mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    cur = hist[-1]
    if prev == "auto":
        prev = hist[-2] if len(hist) > 1 else None
    recs = ([prev] if prev else []) + [cur]
    side_mm = 1.7 * max(r["metrics"]["extent_mm"] for r in recs)
    vmax = max(np.ceil(max(r["metrics"]["max_depth_mm"] for r in recs) / 2) * 2, 2)
    mmpp = side_mm / PANEL
    n = len(recs)
    BG, CARD = "#191919", "#262626"

    if mode == "3d":      # 3D 표면만 따로 (시연/설명용)
        fig = plt.figure(figsize=(14, 8), dpi=100, facecolor=BG)
        gs = fig.add_gridspec(1, 4, left=0.0, right=1.0, top=0.92, bottom=0.06, wspace=0.0)
    else:                 # 의료진용 한 페이지
        fig = plt.figure(figsize=(16, 14), dpi=100, facecolor=BG)
        gs = fig.add_gridspec(3, 6, height_ratios=[1.3, 1.3, 0.95], hspace=0.30, wspace=0.35,
                              left=0.04, right=0.98, top=0.96, bottom=0.035)
    spans = [(0, 4)] if n == 1 else [(0, 2), (2, 4)]
    tags = [L("이전", "Previous"), L("현재", "Current")] if n == 2 else [L("현재", "Current")]

    # ---- 3D 표면 (mode="3d" 일 때만) ----
    for (a, b), rec, tag in (zip(spans, recs, tags) if mode == "3d" else []):
        rgb, mk, dp = crop_same_scale(rec, side_mm)
        dp = cv2.GaussianBlur(dp, (0, 0), 2.0)
        rgb, mk, dp = rgb[::step, ::step], mk[::step, ::step], dp[::step, ::step]
        h, w = dp.shape
        X, Y = np.meshgrid((np.arange(w) - w / 2) * mmpp * step, (np.arange(h) - h / 2) * mmpp * step)
        skin = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if texture == "photo":
            fc = skin
        else:
            c = cv2.cvtColor(cv2.applyColorMap((np.clip(dp / vmax, 0, 1) * 255).astype(np.uint8),
                                               cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            w_ = np.clip(dp / 1.0, 0, 1)[:, :, None]
            fc = skin * (1 - w_) + c * w_
        ax = fig.add_subplot(gs[0, a:b], projection="3d", facecolor=BG)
        ax.plot_surface(X, Y, -dp, facecolors=fc, rstride=1, cstride=1, shade=True, linewidth=0, antialiased=False)
        half = side_mm / 2
        ax.set_xlim(-half, half); ax.set_ylim(half, -half); ax.set_zlim(-vmax, vmax * 0.2)
        ax.set_box_aspect((1, 1, (vmax * 1.2) * zscale / side_mm))
        ax.view_init(elev=38, azim=-62)
        ax.set_axis_off()
        m = rec["metrics"]
        ax.set_title(f"{tag}  {pretty_ts(rec['name'])}\n{L('가장 깊은 곳', 'Deepest')} {m['max_depth_mm']:.1f} mm",
                     color="white", fontsize=14, pad=-4)

    if mode == "3d":
        cap = L(f"깊이 {zscale:g}배 과장 표시 · 두 화면은 같은 실제 크기/같은 깊이 범위(0~{vmax:.0f} mm)  ·  ",
                f"Depth exaggerated x{zscale:g} · same real size and depth range (0-{vmax:.0f} mm)  ·  ") \
            + L(DISCLAIMER_KO, DISCLAIMER_EN)
        fig.text(0.5, 0.02, cap, color="#c8c8c8", ha="center", fontsize=10)
        if show:
            plt.show()
        else:
            fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        return out_path

    def card(ax):
        ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.add_patch(FancyBboxPatch((0.0, 0.0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                    transform=ax.transAxes, fc=CARD, ec="none"))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    def T(ax, x, y, t, size=13, color="white", weight="normal", ha="left"):
        ax.text(x, y, t, transform=ax.transAxes, color=color, fontsize=size, fontweight=weight,
                ha=ha, va="top")

    # ---- 단면 깊이 프로파일 (이전/현재 겹쳐 보기) ----
    def section(rec, axis):
        _, _, dp_ = crop_same_scale(rec, side_mm)
        dp_ = cv2.GaussianBlur(dp_, (0, 0), 2.0)
        line = dp_[PANEL // 2, :] if axis == "h" else dp_[:, PANEL // 2]
        xs_ = (np.arange(PANEL) - PANEL / 2) * mmpp
        return xs_, line

    COLORS = {"prev": "#8fb8ff", "cur": "#ffc850"}
    for col_i, (axis, ttl) in enumerate([("h", L("가로 단면 (상처 중심을 지나는 선)", "Horizontal section")),
                                         ("v", L("세로 단면 (상처 중심을 지나는 선)", "Vertical section"))]):
        axs = fig.add_subplot(gs[0, col_i * 2:col_i * 2 + 2], facecolor=CARD)
        for rec, tag, key in ([(prev, tags[0], "prev")] if prev else []) + [(cur, tags[-1], "cur")]:
            xs_, ln = section(rec, axis)
            ln = np.clip(ln, 0.0, MAX_WOUND_DEPTH_MM)
            wmm = float(np.sum(ln > NOISE_MM) * mmpp)
            lab = f"{tag} {pretty_ts(rec['name'])[5:10]}   {L('단면 최대', 'section max')} {ln.max():.1f} mm · {L('폭', 'width')} {wmm:.0f} mm"
            axs.fill_between(xs_, 0, ln, color=COLORS[key], alpha=0.28 if key == "cur" else 0.10)
            axs.plot(xs_, ln, color=COLORS[key], lw=2.6 if key == "cur" else 2.0,
                     ls="-" if key == "cur" else "--", label=lab)
        axs.axhline(0, color="#888", lw=1)
        axs.set_xlim(-side_mm / 2, side_mm / 2)
        sec_top = section_top_mm(max(float(r["metrics"]["max_depth_mm"]) for r in recs))
        axs.set_ylim(sec_top * 1.35, -sec_top * 0.05)    # 아래 = 깊음. 눈금은 0~sec_top mm (50 mm 이하), 그 아래는 범례 자리
        axs.set_yticks(np.arange(0, sec_top + 1e-6, 1 if sec_top <= 5 else 2 if sec_top <= 10 else 5 if sec_top <= 20 else 10))
        axs.tick_params(colors="#c8c8c8", labelsize=10)
        for sp in axs.spines.values():
            sp.set_color("#444")
        axs.grid(color="#3a3a3a", lw=0.6)
        axs.set_xlabel(L("가로 위치 (mm)" if axis == "h" else "세로 위치 (mm)", "Position (mm)"), color="#c8c8c8", fontsize=10)
        axs.set_ylabel(L("깊이 (mm) ↓", "Depth (mm)"), color="#c8c8c8", fontsize=10)
        axs.set_title(ttl, color="white", fontsize=13, pad=8)
        leg = axs.legend(loc="lower center", fontsize=10, facecolor=CARD, edgecolor="#444", labelcolor="white", framealpha=0.95)

    # ---- 현재 수치 + 변화 카드 ----
    m = cur["metrics"]
    ax = fig.add_subplot(gs[0, 4:6]); card(ax)
    T(ax, 0.06, 0.96, f"{L('현재 측정', 'Current')}  {pretty_ts(cur['name'])}", 12, "#a0c8ff")
    T(ax, 0.06, 0.88, L("가장 깊은 곳", "Deepest point"), 12, "#c8c8c8")
    T(ax, 0.06, 0.83, f"{m['max_depth_mm']:.1f} mm", 36, "white", "bold")
    T(ax, 0.06, 0.64, f"{L('평균 깊이', 'Mean depth')}  {m['mean_depth_mm']:.1f} mm", 13)
    T(ax, 0.06, 0.58, f"{L('상처 넓이', 'Area')}  {m['area_cm2']:.1f} cm²", 13)
    T(ax, 0.06, 0.52, f"{L('(참고) 부피', '(ref) Volume')}  {m['volume_ml']:.1f} mL", 12, "#a0a0a0")
    ax.plot([0.05, 0.95], [0.455, 0.455], transform=ax.transAxes, color="#444", lw=1)
    if prev:
        sym, txt, col, within = _change_text(m["max_depth_mm"], prev["metrics"]["max_depth_mm"])
        T(ax, 0.06, 0.43, f"{L('지난 측정 대비', 'vs previous')} ({pretty_ts(prev['name'])[5:10]})", 12, "#c8c8c8")
        T(ax, 0.06, 0.375, f"{sym} {txt}", 24, col, "bold")
        T(ax, 0.06, 0.29, L(f"측정 오차(±{DEPTH_TOL_MM:.1f} mm) 이내라 변화 불명확" if within
                            else f"측정 오차(±{DEPTH_TOL_MM:.1f} mm)를 넘는 변화", 
                            "Within error: unclear" if within else "Beyond error"), 11, col)
    else:
        T(ax, 0.06, 0.43, L("비교할 이전 측정이 없습니다.", "No previous measurement."), 12, "#c8c8c8")
    if len(hist) > 2 or (len(hist) == 2 and not prev):
        first = hist[0]
    else:
        first = hist[0] if len(hist) > 1 else None
    if first is not None and first is not cur:
        sym, txt, col, within = _change_text(m["max_depth_mm"], first["metrics"]["max_depth_mm"])
        pct = (m["max_depth_mm"] - first["metrics"]["max_depth_mm"]) / first["metrics"]["max_depth_mm"] * 100
        T(ax, 0.06, 0.20, f"{L('처음 대비', 'vs first')} ({pretty_ts(first['name'])[5:10]})", 12, "#c8c8c8")
        T(ax, 0.06, 0.155, f"{sym} {txt}  ({pct:+.0f}%)", 15, col, "bold")

    # ---- 사진 위 깊이 표시 (이전/현재) ----
    for (a, b), rec, tag in zip(spans, recs, tags):
        rgb2, mk2, dp2 = crop_same_scale(rec, side_mm)
        ov = render_overlay(rgb2, mk2, dp2, vmax, None, mm_per_px=mmpp, colorbar=True)
        axp = fig.add_subplot(gs[1, a:b], facecolor=BG)
        axp.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        axp.set_axis_off()
        axp.set_title(f"{tag}  {L('사진 위 깊이 표시 (십자 = 가장 깊은 곳, 흰 선 = 상처 경계)', 'Depth on photo')}",
                      color="#c8c8c8", fontsize=11, pad=4)

    # ---- 이전/현재 수치표 + 측정 신뢰도 ----
    ax = fig.add_subplot(gs[1, 4:6]); card(ax)
    mc = cur["metrics"]
    mp = prev["metrics"] if prev else None
    cols = [0.04, 0.45, 0.63, 0.80]
    for x, h_ in zip(cols, [L("항목", "Item"), L("이전", "Prev"), L("현재", "Now"), L("변화", "Change")]):
        T(ax, x, 0.95, h_, 12, "#a0c8ff")
    rows_ = [(L("최대 깊이 (mm)", "Max depth (mm)"), "max_depth_mm", 1),
             (L("평균 깊이 (mm)", "Mean depth (mm)"), "mean_depth_mm", 1),
             (L("면적 (cm²)", "Area (cm²)"), "area_cm2", 2),
             (L("(참고) 부피 (mL)", "(ref) Volume (mL)"), "volume_ml", 2)]
    for i, (lab, key, dec) in enumerate(rows_):
        yy = 0.87 - i * 0.085
        T(ax, cols[0], yy, lab, 11.5)
        T(ax, cols[2], yy, f"{mc[key]:.{dec}f}", 12.5, "white", "bold")
        if mp:
            dv_ = mc[key] - mp[key]
            pct_ = (dv_ / mp[key] * 100) if mp[key] else 0
            T(ax, cols[1], yy, f"{mp[key]:.{dec}f}", 12.5, "#c8c8c8")
            T(ax, cols[3], yy, f"{dv_:+.{dec}f} ({pct_:+.0f}%)", 11, "#c8c8c8")
        else:
            T(ax, cols[1], yy, "-", 12.5, "#777"); T(ax, cols[3], yy, "-", 11, "#777")
    ax.plot([0.04, 0.96], [0.50, 0.50], transform=ax.transAxes, color="#444", lw=1)
    T(ax, 0.04, 0.47, L("측정 신뢰도 (현재 촬영)", "Measurement quality (current)"), 12, "#a0c8ff")
    ok_dist = MIN_DISTANCE_MM <= mc["distance_mm"] <= MAX_DISTANCE_MM
    q = [(L("촬영 거리", "Distance"), f"{mc['distance_mm']:.0f} mm", ok_dist),
         (L("피부 기준면 잔차", "Plane residual"), f"{mc['plane_rms_mm']:.1f} mm", mc["plane_rms_mm"] <= 1.5),
         (L("깊이 결측(보간) 비율", "Interpolated"), f"{mc['filled_ratio']*100:.0f} %", mc["filled_ratio"] <= 0.2),
         (L("상처 크기(긴 쪽)", "Wound extent"), f"{mc['extent_mm']:.0f} mm", True)]
    for i, (lab, val, good) in enumerate(q):
        yy = 0.39 - i * 0.075
        T(ax, 0.04, yy, lab, 11.5)
        T(ax, 0.62, yy, val, 12, "white" if good else "#ffb454", "bold")
        T(ax, 0.93, yy, "●" if good else "▲", 11, "#6ac38a" if good else "#ffb454", ha="center")
    T(ax, 0.04, 0.08, L("● 정상 범위   ▲ 확인 필요", "● OK   ▲ Check"), 10, "#9a9a9a")

    # ---- 경과 그래프 ----
    ax = fig.add_subplot(gs[2, 0:3]); card(ax)
    ax.set_xlim(-0.5, max(len(hist) - 0.5, 0.5)); ax.set_xticks([]); ax.set_yticks([])
    vals = [r["metrics"]["max_depth_mm"] for r in hist]
    top = (max(vals) + DEPTH_TOL_MM) * 1.25
    ax.set_xlim(-0.5, len(hist) - 0.5); ax.set_ylim(0, top)
    ax.set_facecolor(CARD)
    for k, v in enumerate(vals):
        ax.plot([k, k], [max(v - DEPTH_TOL_MM, 0), v + DEPTH_TOL_MM], color="#78b4ff", lw=4, alpha=0.8, zorder=2)
    ax.plot(range(len(vals)), vals, color="#ffc850", lw=2.5, zorder=3)
    ax.scatter(range(len(vals)), vals, s=70, color="#ffc850", zorder=4)
    ax.scatter([len(vals) - 1], [vals[-1]], s=170, facecolors="none", edgecolors="white", lw=2, zorder=5)
    for k, (r, v) in enumerate(zip(hist, vals)):
        ax.text(k, v + DEPTH_TOL_MM + top * 0.03, f"{v:.1f}", color="white", fontsize=12, ha="center")
        ax.text(k, top * 0.02, pretty_ts(r["name"])[5:10], color="#b4b4b4", fontsize=11, ha="center", va="bottom")
    ax.text(0.015, 0.95, L("가장 깊은 곳 경과 (mm)", "Max depth over time (mm)"), transform=ax.transAxes,
            color="#a0c8ff", fontsize=12, va="top")
    ax.text(0.985, 0.95, L(f"파란 막대 = 측정 오차 ±{DEPTH_TOL_MM:.1f} mm", f"Bar = ±{DEPTH_TOL_MM:.1f} mm error"),
            transform=ax.transAxes, color="#8cb4e6", fontsize=10, ha="right", va="top")

    # ---- 안내 카드 ----
    ax = fig.add_subplot(gs[2, 3:6]); card(ax)
    T(ax, 0.04, 0.94, L("측정 상태 / 안내", "Quality / Notes"), 12, "#a0c8ff")
    y = 0.80
    for line in guidance_lines(m and cur.get("warnings"), cur.get("warnings")):
        import textwrap
        for k, part in enumerate(textwrap.wrap(line, 38 if has_korean() else 60)):
            T(ax, 0.04, y, ("• " if k == 0 else "   ") + part, 12)
            y -= 0.10
    y -= 0.03
    foot = [L("• 위에서 보이는 부분의 깊이만 측정합니다. 가장자리 아래로 파인 부분은 측정되지 않습니다.",
              "• Only visible depth is measured; undermined areas are not."),
            L("• 단면 그래프는 가로와 세로 축척이 달라 깊이가 실제보다 깊어 보입니다. 수치는 mm 눈금 기준입니다.",
              "• Section plots use different axis scales; read values from mm ticks."),
            L("• 3D 입체 화면은 view3d 명령으로 따로 볼 수 있습니다.", "• 3D view is available via the view3d command.")]
    for f_ in foot:
        for k, part in enumerate(textwrap.wrap(f_, 40 if has_korean() else 62)):
            T(ax, 0.04, y, part if k == 0 else "   " + part, 11, "#b4b4b4")
            y -= 0.085

    fig.text(0.5, 0.012, L(DISCLAIMER_KO, DISCLAIMER_EN), color="#c8c8c8", ha="center", fontsize=11)
    if show:
        plt.show()
    else:
        fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------
# 환자용 화면 (쉬운 말, 의료진 확인 후 공개)
# ------------------------------------------------------------------
def _wrap(draw, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) > width and cur:
            lines.append(cur)
            cur = ch.lstrip()
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def patient_status(cur_mm, prev_mm):
    """환자용 한 줄 요약. 호전/악화 같은 판단어를 쓰지 않고 측정값의 변화만 말한다."""
    if prev_mm is None:
        return ("첫 촬영이에요", "다음 촬영부터 지난번과 비교해 보여 드려요.", "#7aa7e0")
    dd = cur_mm - prev_mm
    if abs(dd) <= DEPTH_TOL_MM:
        return ("지난 촬영과 비슷해요", "변화가 측정 오차 안이라 차이가 있다고 말하기 어려워요.", "#a0a0a0")
    if dd < 0:
        return ("지난 촬영보다 얕아졌어요", f"가장 깊은 곳이 {abs(dd):.1f} mm 줄었어요.", "#5aa9ff")
    return ("지난 촬영보다 깊어졌어요", f"가장 깊은 곳이 {dd:.1f} mm 늘었어요. 담당 의료진이 볼 수 있게 알려 주세요.", "#ffb454")


def render_patient(hist, out_path, preview=False):
    from PIL import Image, ImageDraw
    cur = hist[-1]
    prev = hist[-2] if len(hist) > 1 else None
    review = cur.get("review") or {}
    if not review.get("reviewed") and not preview:
        sys.exit("의료진 확인 전 기록입니다. 의료진이 `review`로 확인한 뒤 공개하거나, 시안은 --preview 로 만드세요.")

    W, H = 900, 2600
    BG, CARD = (25, 25, 25), (40, 40, 40)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    F = lambda sz: _font(sz)[0]
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

    def card(y0, y1):
        d.rounded_rectangle((30, y0, W - 30, y1), radius=26, fill=CARD)

    # 머리말
    d.text((40, 36), L("내 상처 기록", "My wound record"), font=F(40), fill="white")
    d.text((40, 92), f"{pretty_ts(cur['name'])}  ·  ID {cur['patient_id']}", font=F(22), fill=(170, 170, 170))
    y = 140
    # 의료진 확인 상태
    if review.get("reviewed"):
        d.rounded_rectangle((30, y, W - 30, y + 56), radius=18, fill=(34, 62, 48))
        d.text((54, y + 14), L("담당 의료진이 확인했어요", "Reviewed by your care team"), font=F(24), fill=(190, 235, 205))
    else:
        d.rounded_rectangle((30, y, W - 30, y + 56), radius=18, fill=(70, 55, 30))
        d.text((54, y + 14), L("미리보기 · 아직 의료진 확인 전이에요", "Preview - not yet reviewed"), font=F(24), fill=(255, 220, 160))
    y += 80

    # 상태 카드
    head, sub, col = patient_status(cur["metrics"]["max_depth_mm"], prev["metrics"]["max_depth_mm"] if prev else None)
    card(y, y + 230)
    d.rounded_rectangle((52, y + 30, 64, y + 200), radius=6, fill=hexrgb(col))
    d.text((90, y + 30), head, font=F(40), fill="white")
    for k, ln in enumerate(_wrap(d, sub, F(24), W - 170)):
        d.text((90, y + 100 + k * 36), ln, font=F(24), fill=(210, 210, 210))
    y += 260

    # 사진 두 장 (같은 실제 크기)
    recs = ([prev] if prev else []) + [cur]
    side_mm = 1.7 * max(r["metrics"]["extent_mm"] for r in recs)
    vmax = max(np.ceil(max(r["metrics"]["max_depth_mm"] for r in recs) / 2) * 2, 2)
    size = 400
    card(y, y + size + 130)
    names = [L("지난번", "Before"), L("이번", "Now")] if prev else [L("이번", "Now")]
    x0s = [45, 455] if prev else [250]
    for x0, rec, nm in zip(x0s, recs, names):
        rgb, mk, dp = crop_same_scale(rec, side_mm)
        ov = render_overlay(rgb, mk, dp, vmax, None, mm_per_px=side_mm / PANEL, colorbar=False)
        pim = Image.fromarray(cv2.cvtColor(cv2.resize(ov, (size, size)), cv2.COLOR_BGR2RGB))
        img.paste(pim, (x0, y + 24))
        d.text((x0, y + size + 40), nm, font=F(28), fill="white")
        d.text((x0, y + size + 80), f"{pretty_ts(rec['name'])[:10]}  ·  {rec['metrics']['max_depth_mm']:.1f} mm",
               font=F(22), fill=(190, 190, 190))
    y += size + 160

    # 숫자 1개 + 간단한 경과
    card(y, y + 330)
    d.text((60, y + 24), L("가장 깊은 곳", "Deepest point"), font=F(24), fill=(190, 190, 190))
    d.text((60, y + 62), f"{cur['metrics']['max_depth_mm']:.1f} mm", font=F(64), fill="white")
    vals = [r["metrics"]["max_depth_mm"] for r in hist][-6:]
    dates = [pretty_ts(r["name"])[5:10] for r in hist][-6:]
    gx0, gx1, gy0, gy1 = 430, W - 70, y + 70, y + 250
    top = max(vals) * 1.25 or 1.0
    pts = []
    for k, v in enumerate(vals):
        px = gx0 + (gx1 - gx0) * (k / max(len(vals) - 1, 1) if len(vals) > 1 else 0.5)
        pts.append((px, gy1 - (gy1 - gy0) * v / top))
    if len(pts) > 1:
        d.line(pts, fill=(255, 200, 80), width=4)
    for k, ((px, py), v) in enumerate(zip(pts, vals)):
        r = 10 if k == len(pts) - 1 else 7
        d.ellipse((px - r, py - r, px + r, py + r), fill=(255, 200, 80), outline="white" if k == len(pts) - 1 else None, width=3)
        d.text((px, py - 30), f"{v:.1f}", font=F(20), fill="white", anchor="mm")
        d.text((px, gy1 + 30), dates[k], font=F(18), fill=(170, 170, 170), anchor="mm")
    d.text((60, y + 160), L("그래프는 지금까지 촬영한\n가장 깊은 곳의 변화예요.", "Trend of the deepest point."),
           font=F(20), fill=(170, 170, 170), spacing=6)
    y += 360

    # 의료진 코멘트
    if review.get("comment"):
        lines = _wrap(d, review["comment"], F(26), W - 130)
        h = 90 + 38 * len(lines)
        card(y, y + h)
        d.text((60, y + 22), L("의료진 한마디", "Note from your care team"), font=F(22), fill=(160, 200, 255))
        for k, ln in enumerate(lines):
            d.text((60, y + 62 + k * 38), ln, font=F(26), fill="white")
        y += h + 30

    # 품질 안내
    if cur.get("warnings"):
        card(y, y + 110)
        d.text((60, y + 22), L("사진이 조금 불안정했어요", "The scan was unstable"), font=F(26), fill=(255, 220, 160))
        d.text((60, y + 64), L("다시 한 번 찍어 주시면 더 정확해요.", "Please retake for better accuracy."), font=F(22), fill=(210, 210, 210))
        y += 140

    # 안내문 (항상)
    notes = [L("• 깊이가 줄어도 상처가 다 나았다는 뜻은 아니에요. 낫고 있는지는 담당 의료진이 함께 확인해요.",
               "• A smaller depth does not by itself mean healed. Your care team decides."),
             L("• 이 결과는 AI와 영상으로 잰 참고 값이에요. 최종 판단은 의료진이 해요.",
               "• Reference values from AI-assisted imaging. Final judgment is made by medical staff.")]
    h = 40 + sum(len(_wrap(d, n, F(21), W - 130)) for n in notes) * 32 + 20
    card(y, y + h)
    yy = y + 24
    for n in notes:
        for k, ln in enumerate(_wrap(d, n, F(21), W - 130)):
            d.text((60, yy), ln if k == 0 else "  " + ln, font=F(21), fill=(190, 190, 190))
            yy += 32
    img.crop((0, 0, W, min(H, y + h + 30))).save(out_path)
    return out_path


def write_review(pid, name, comment):
    path = os.path.join(patient_dir(pid), name, "record.json")
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    rec["review"] = dict(reviewed=True, comment=comment or "",
                         at=datetime.now().isoformat(timespec="seconds"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------
# 비교 이미지 (같은 실제 크기, 같은 색 범위)
# ------------------------------------------------------------------
def crop_same_scale(rec, side_mm):
    m = rec["metrics"]
    cx, cy = m["centroid_px"]
    s = PANEL / (side_mm / m["mm_per_px"])           # 원본 px -> 패널 px 배율
    M = np.array([[s, 0, PANEL / 2 - s * cx], [0, s, PANEL / 2 - s * cy]], np.float64)
    rgb = cv2.warpAffine(rec["rgb"], M, (PANEL, PANEL), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))
    mk = cv2.warpAffine(rec["mask"].astype(np.uint8) * 255, M, (PANEL, PANEL),
                        flags=cv2.INTER_NEAREST) > 127
    dp = cv2.warpAffine(rec["depth_mm"], M, (PANEL, PANEL), flags=cv2.INTER_LINEAR)
    return rgb, mk, dp


def compare_images(prev, cur, out_path):
    pm, cm = prev["metrics"], cur["metrics"]
    side_mm = 1.7 * max(pm["extent_mm"], cm["extent_mm"])
    vmax = max(pm["max_depth_mm"], cm["max_depth_mm"])
    vmax = max(np.ceil(vmax / 2) * 2, 2)
    mmpp = side_mm / PANEL

    panels = []
    for rec, tag in ((prev, L("이전", "Previous")), (cur, L("현재", "Current"))):
        rgb, mk, dp = crop_same_scale(rec, side_mm)
        panels.append(render_overlay(
            rgb, mk, dp, vmax, fmt_label(rec["metrics"]),
            caption=f"{tag}  {pretty_ts(rec['name'])}", mm_per_px=mmpp))
    top = np.hstack([panels[0], np.full((PANEL, 8, 3), 25, np.uint8), panels[1]])
    W = top.shape[1]

    # 변화 표
    def delta(a, b, unit, dec):
        d = b - a
        pct = (d / a * 100) if a else float("nan")
        return f"{d:+.{dec}f} {unit} ({pct:+.0f}%)"

    rows = [
        (L("최대 깊이", "Max depth"), f"{pm['max_depth_mm']:.1f} mm", f"{cm['max_depth_mm']:.1f} mm",
         delta(pm["max_depth_mm"], cm["max_depth_mm"], "mm", 1)),
        (L("평균 깊이", "Mean depth"), f"{pm['mean_depth_mm']:.1f} mm", f"{cm['mean_depth_mm']:.1f} mm",
         delta(pm["mean_depth_mm"], cm["mean_depth_mm"], "mm", 1)),
        (L("면적", "Area"), f"{pm['area_cm2']:.2f} cm²", f"{cm['area_cm2']:.2f} cm²",
         delta(pm["area_cm2"], cm["area_cm2"], "cm²", 2)),
    ]
    dd = cm["max_depth_mm"] - pm["max_depth_mm"]
    if abs(dd) <= DEPTH_TOL_MM:
        verdict = L(f"최대 깊이 변화 {dd:+.1f} mm : 측정 오차(±{DEPTH_TOL_MM:.1f} mm) 이내라 변화 여부가 불명확합니다",
                    f"Max depth change {dd:+.1f} mm: within error (±{DEPTH_TOL_MM:.1f} mm), unclear")
    elif dd < 0:
        verdict = L(f"최대 깊이 {abs(dd):.1f} mm 감소 (오차 ±{DEPTH_TOL_MM:.1f} mm 초과)",
                    f"Max depth decreased {abs(dd):.1f} mm (beyond ±{DEPTH_TOL_MM:.1f} mm error)")
    else:
        verdict = L(f"최대 깊이 {dd:.1f} mm 증가 (오차 ±{DEPTH_TOL_MM:.1f} mm 초과)",
                    f"Max depth increased {dd:.1f} mm (beyond ±{DEPTH_TOL_MM:.1f} mm error)")

    Hb = 215
    tab = np.zeros((Hb, W, 3), np.uint8) + 25
    items = []
    cols = [14, 190, 400, 600]
    heads = [L("항목", "Item"), L("이전", "Previous"), L("현재", "Current"), L("변화", "Change")]
    for x, h in zip(cols, heads):
        items.append(((x, 10), h, 18, (160, 200, 255), None, "la"))
    for i, r in enumerate(rows):
        y = 42 + i * 30
        for x, t in zip(cols, r):
            items.append(((x, y), t, 19, (255, 255, 255), None, "la"))
    items.append(((14, 142), verdict, 19, (255, 230, 120), None, "la"))
    items.append(((14, 176), L(DISCLAIMER_KO, DISCLAIMER_EN), 15, (200, 200, 200), None, "la"))
    tab = draw_texts(tab, items)
    out = np.vstack([top, tab])
    cvio.imwrite(out_path, out)
    return out_path, verdict


# ------------------------------------------------------------------
# 경과 그래프
# ------------------------------------------------------------------
def trend_image(pid, recs, out_path):
    W, H = 900, 520
    img = np.zeros((H, W, 3), np.uint8) + 25
    vols = [r["metrics"]["max_depth_mm"] for r in recs]
    top = (max(vols) + DEPTH_TOL_MM) * 1.15 or 1.0
    x0, x1, y0, y1 = 90, W - 40, 70, H - 110
    px = lambda i: int(x0 + (x1 - x0) * (i / max(len(recs) - 1, 1) if len(recs) > 1 else 0.5))
    py = lambda v: int(y1 - (y1 - y0) * v / top)
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), 1)
    items = [((14, 12), f"{L('최대 깊이 경과', 'Max depth trend')}  ID: {pid}", 24, (255, 255, 255), None, "la")]
    for k in range(5):
        v = top * k / 4
        cv2.line(img, (x0, py(v)), (x1, py(v)), (55, 55, 55), 1)
        items.append(((x0 - 8, py(v)), f"{v:.2f}", 14, (200, 200, 200), None, "rm"))
    items.append(((14, y0 - 24), "mm", 15, (200, 200, 200), None, "la"))
    pts = []
    for i, r in enumerate(recs):
        v = r["metrics"]["max_depth_mm"]
        cv2.line(img, (px(i), py(v + DEPTH_TOL_MM)), (px(i), py(max(v - DEPTH_TOL_MM, 0))), (120, 180, 255), 3)
        pts.append((px(i), py(v)))
        items.append(((px(i), py(v) - 14), f"{v:.2f}", 16, (255, 255, 255), None, "md"))
        items.append(((px(i), y1 + 10), pretty_ts(r["name"]).replace(" ", "\n"), 14, (200, 200, 200), None, "ma"))
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts)], False, (255, 200, 80), 2)
    for p in pts:
        cv2.circle(img, p, 6, (255, 200, 80), -1)
    items.append(((14, H - 28), L(f"세로 막대 = 측정 오차 ±{DEPTH_TOL_MM:.1f} mm.  " + DISCLAIMER_KO,
                                 f"Bars = ±{DEPTH_TOL_MM:.1f} mm error.  " + DISCLAIMER_EN), 14, (200, 200, 200), None, "la"))
    cvio.imwrite(out_path, draw_texts(img, items))
    return out_path


# ------------------------------------------------------------------
# 명령 구현
# ------------------------------------------------------------------
def cmd_measure(args):
    base = capture_base(args.capture)
    rgb, xyz = load_capture(base)
    mask = get_mask(rgb, args)
    if mask.sum() < 100:
        sys.exit("선택된 상처 영역이 너무 작습니다.")
    metrics, depth_mm, warnings = measure_volume(xyz, mask)

    name = timestamp_of(base)
    out = os.path.join(patient_dir(args.patient), name)
    os.makedirs(out, exist_ok=True)
    cvio.imwrite(os.path.join(out, "rgb.png"), rgb)
    cvio.imwrite(os.path.join(out, "mask.png"), mask.astype(np.uint8) * 255)
    np.save(os.path.join(out, "depth_mm.npy"), depth_mm)
    rec = dict(patient_id=args.patient, name=name, capture_base=base,
               metrics=metrics, warnings=warnings,
               created=datetime.now().isoformat(timespec="seconds"))
    with open(os.path.join(out, "record.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)

    vmax = max(np.ceil(metrics["max_depth_mm"] / 2) * 2, 2)
    ov = render_overlay(rgb, mask, depth_mm, vmax, fmt_label(metrics))
    ov = info_bar(ov, metrics, pretty_ts(name))
    ov_path = os.path.join(out, "overlay.png")
    cvio.imwrite(ov_path, ov)

    # 상처 부위 확대본 (실제 크기 기준 자동 크롭)
    zrec = dict(metrics=metrics, rgb=rgb, mask=mask, depth_mm=depth_mm)
    side_mm = 1.7 * metrics["extent_mm"]
    zr, zm, zd = crop_same_scale(zrec, side_mm)
    zoom = render_overlay(zr, zm, zd, vmax, fmt_label(metrics), mm_per_px=side_mm / PANEL)
    cvio.imwrite(os.path.join(out, "overlay_zoom.png"), zoom)
    relief = render_relief(zr, zm, zd, vmax, fmt_label(metrics), side_mm / PANEL)
    cvio.imwrite(os.path.join(out, "overlay_relief.png"), relief)

    print(f"[{args.patient}] {pretty_ts(name)}")
    print(f"  최대 깊이 {metrics['max_depth_mm']:.1f} mm | 평균 깊이 {metrics['mean_depth_mm']:.1f} mm | "
          f"면적 {metrics['area_cm2']:.2f} cm² | (참고) 부피 {metrics['volume_ml']:.2f} mL")
    for w in warnings:
        print("  [주의]", w)
    print("  오버레이:", ov_path)

    try:    # 한 화면 결과 (3D + 수치 + 변화 + 경과 + 안내)
        names_ = [r for r in list_records(args.patient) if r <= name]
        hist = [load_record(args.patient, r, arrays=False) for r in names_[:-1]] + [load_record(args.patient, name)]
        prev_full = load_record(args.patient, names_[-2]) if len(names_) > 1 else None
        print("  의료진 화면(한 페이지):", render_3d(hist, os.path.join(out, "report.png"), prev=prev_full))
        render_3d(hist, os.path.join(out, "3d.png"), prev=prev_full, mode="3d")   # 3D는 따로 저장(화면 밖)
    except ImportError:
        print("  (matplotlib이 없어 3D 이미지는 생략)")

    if not args.no_compare:
        recs = [r for r in list_records(args.patient) if r < name]
        if recs:
            pm = load_record(args.patient, recs[-1], arrays=False)["metrics"]
            _, txt, _, _ = _change_text(metrics["max_depth_mm"], pm["max_depth_mm"])
            print(f"  지난 측정 대비 최대 깊이: {txt}")
        else:
            print("  (이전 측정이 없어 비교는 생략)")
    if args.show:
        cv2.imshow("overlay", ov)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def cmd_compare(args):
    names = list_records(args.patient)
    if len(names) < 2 and not (args.prev and args.curr):
        sys.exit("비교하려면 측정 기록이 2개 이상 필요합니다.")
    cur_n = args.curr or names[-1]
    prev_n = args.prev or names[names.index(cur_n) - 1]
    prev, cur = load_record(args.patient, prev_n), load_record(args.patient, cur_n)
    out = args.out or os.path.join(patient_dir(args.patient), f"compare_{prev_n}_vs_{cur_n}.png")
    p, verdict = compare_images(prev, cur, out)
    print("저장:", p)
    print(verdict)
    if args.show:
        cv2.imshow("compare", cvio.imread(p))
        cv2.waitKey(0)


def cmd_trend(args):
    names = list_records(args.patient)
    if not names:
        sys.exit("기록이 없습니다.")
    recs = [load_record(args.patient, n) for n in names]
    out = os.path.join(patient_dir(args.patient), "trend.png")
    print("저장:", trend_image(args.patient, recs, out))


def cmd_view3d(args):
    names = list_records(args.patient)
    if not names:
        sys.exit("기록이 없습니다. 먼저 measure를 실행하세요.")
    cur_n = args.curr or names[-1]
    upto = [r for r in names if r <= cur_n]
    hist = [load_record(args.patient, r, arrays=False) for r in upto[:-1]] + [load_record(args.patient, cur_n)]
    if args.single:
        prev = None
    elif args.prev:
        prev = load_record(args.patient, args.prev)
    else:
        prev = load_record(args.patient, upto[-2]) if len(upto) > 1 else None
    out = args.out or os.path.join(patient_dir(args.patient), f"3d_{cur_n}.png")
    render_3d(hist, out, prev=prev, texture=args.texture, zscale=args.zscale, show=args.show, mode="3d")
    if not args.show:
        print("저장:", out)


def cmd_review(args):
    names = list_records(args.patient)
    if not names:
        sys.exit("기록이 없습니다.")
    name = args.name or names[-1]
    write_review(args.patient, name, args.comment)
    print(f"의료진 확인 기록 완료: {args.patient} / {name}")


def cmd_patient(args):
    names = list_records(args.patient)
    if not names:
        sys.exit("기록이 없습니다.")
    cur_n = args.curr or names[-1]
    upto = [r for r in names if r <= cur_n]
    hist = [load_record(args.patient, r) for r in upto[-2:]]
    hist = [load_record(args.patient, r, arrays=False) for r in upto[:-2]] + hist
    out = args.out or os.path.join(patient_dir(args.patient), cur_n, "patient.png")
    print("저장:", render_patient(hist, out, preview=args.preview))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure")
    m.add_argument("capture", help="캡처 파일 접두어 (예: data/capture_20261214_101500_123456)")
    m.add_argument("--patient", required=True, help="환자 ID (실명 금지)")
    m.add_argument("--mask", help="상처 마스크 PNG (흰색=상처). SAM 결과 등")
    m.add_argument("--grabcut", action="store_true", help="사각형 지정 후 자동 분할")
    m.add_argument("--no-compare", action="store_true")
    m.add_argument("--show", action="store_true", help="결과 창 표시")
    m.set_defaults(fn=cmd_measure)

    c = sub.add_parser("compare")
    c.add_argument("--patient", required=True)
    c.add_argument("--prev")
    c.add_argument("--curr")
    c.add_argument("--out")
    c.add_argument("--show", action="store_true")
    c.set_defaults(fn=cmd_compare)

    v = sub.add_parser("view3d", help="3D 표면 (이전/현재 비교). --show 로 마우스 회전")
    v.add_argument("--patient", required=True)
    v.add_argument("--prev")
    v.add_argument("--curr")
    v.add_argument("--single", action="store_true", help="현재 회차만 표시")
    v.add_argument("--texture", choices=["depth", "photo"], default="depth")
    v.add_argument("--zscale", type=float, default=2.0, help="깊이 과장 배율")
    v.add_argument("--out")
    v.add_argument("--show", action="store_true", help="창을 띄워 마우스로 회전")
    v.set_defaults(fn=cmd_view3d)

    r = sub.add_parser("review", help="의료진 확인 기록 (환자 화면 공개 조건)")
    r.add_argument("--patient", required=True)
    r.add_argument("--name", help="촬영시각(생략하면 최근 기록)")
    r.add_argument("--comment", default="", help="환자에게 보일 한 줄 코멘트")
    r.set_defaults(fn=cmd_review)

    pt = sub.add_parser("patient", help="환자용 쉬운 화면 (의료진 확인 후 생성)")
    pt.add_argument("--patient", required=True)
    pt.add_argument("--curr")
    pt.add_argument("--preview", action="store_true", help="의료진 확인 전 시안")
    pt.add_argument("--out")
    pt.set_defaults(fn=cmd_patient)

    t = sub.add_parser("trend")
    t.add_argument("--patient", required=True)
    t.set_defaults(fn=cmd_trend)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
