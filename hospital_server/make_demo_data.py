"""시연용 데모 데이터 만들기 (가짜 환자 3명, 측정 여러 번).

팀원 측정 도구(wound_tool.py)의 결과 폴더와 같은 형식으로 만든다:
  store/measurements/<환자ID>/<YYYYMMDD_HHMMSS>/ record.json, rgb.png, mask.png, depth_mm.npy
실제 측정 데이터가 아니다. 화면 확인과 시연 연습용이며 환자 정보와 record.json 에 demo: true 가 붙는다.
실행:  python make_demo_data.py          (store/ 를 지우고 새로 만든다)
"""
import json
import os
import shutil
from datetime import datetime, timedelta

import cv2
import cvio
import numpy as np
from werkzeug.security import generate_password_hash

from derive import derive

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "store")

# (ID, 부위, 진단일, 첫 측정일, [(측정일 간격, 장축 반지름 mm, 단축 반지름 mm, 최대 깊이 mm)])
PATIENTS = [
    ("DF-001", "오른발 엄지 아래(발바닥)", "2026-11-10", "2026-11-12",
     [(0, 14, 10, 6.0), (7, 12.5, 9, 5.2), (14, 10.5, 7.6, 4.1), (21, 8.6, 6.3, 3.2), (28, 7.0, 5.1, 2.4)]),
    ("DF-002", "왼발 뒤꿈치", "2026-11-14", "2026-11-17",
     [(0, 16, 12, 7.5), (7, 15.6, 11.8, 7.3), (14, 15.4, 11.5, 7.0), (21, 15.1, 11.2, 6.9)]),
    ("DF-003", "오른발 새끼발가락 아래", "2026-12-01", "2026-12-04",
     [(0, 9, 7, 4.0), (7, 8.4, 6.6, 3.7)]),
]
W, H = 640, 480
FOCAL = 615.0           # D435i 컬러 카메라 초점거리 근사 (px)
NOISE_MM = 1.0          # 팀원 도구와 같게: 이보다 얕은 깊이는 부피에서 제외


def capture(a, b, dmax, dist_mm, rng):
    """상처 하나를 찍은 것처럼 rgb, mask, depth_mm 을 만든다."""
    mmpp = dist_mm / FOCAL
    cx, cy = W / 2 + rng.uniform(-30, 30), H / 2 + rng.uniform(-20, 20)
    ang = np.radians(rng.uniform(-15, 15))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = (xx - cx) * mmpp, (yy - cy) * mmpp
    ur, vr = u * np.cos(ang) + v * np.sin(ang), -u * np.sin(ang) + v * np.cos(ang)
    r = (ur / a) ** 2 + (vr / b) ** 2
    mask = r < 1
    depth = np.where(mask, dmax * np.clip(1 - r, 0, None) ** 0.7, 0.0)
    depth += rng.normal(0, 0.15, depth.shape) * mask                  # 측정 잡음 흉내
    depth = cv2.medianBlur(depth.astype(np.float32), 5) * mask

    skin = np.full((H, W, 3), (150, 170, 205), np.float32)            # 피부색 (BGR)
    skin += rng.normal(0, 6, skin.shape)
    skin = cv2.GaussianBlur(skin, (0, 0), 3)
    dn = np.clip(depth / dmax, 0, 1)[:, :, None]
    bed = np.array([70, 70, 165], np.float32) * (1 - 0.4 * dn) + np.array([90, 140, 200], np.float32) * 0.4 * dn
    rim = (r >= 1) & (r < 1.25)
    rgb = np.where(mask[:, :, None], bed, skin)
    rgb[rim] = rgb[rim] * 0.85 + np.array([120, 130, 190]) * 0.15
    rgb = cv2.GaussianBlur(rgb, (0, 0), 1.2).clip(0, 255).astype(np.uint8)
    return rgb, mask, depth.astype(np.float32), mmpp


def metrics(mask, depth, mmpp, dist_mm, rng):
    """팀원 도구의 measure_volume 과 같은 항목, 같은 계산 방식."""
    a_px = mmpp ** 2                                                    # mm² / px
    area_cm2 = mask.sum() * a_px / 100
    volume_ml = np.where(mask & (depth > NOISE_MM), depth, 0).sum() * a_px / 1000
    ys, xs = np.where(mask)
    return dict(
        volume_ml=round(float(volume_ml), 4),
        area_cm2=round(float(area_cm2), 3),
        max_depth_mm=round(float(np.percentile(depth[mask], 99)), 2),
        mean_depth_mm=round(float(volume_ml * 10 / area_cm2), 2),
        distance_mm=round(float(dist_mm), 1),
        plane_rms_mm=round(float(abs(rng.normal(0.6, 0.12))), 3),
        filled_ratio=round(float(rng.uniform(0.01, 0.05)), 3),
        mm_per_px=round(float(mmpp), 4),
        extent_mm=round(float(max(np.ptp(xs) + 1, np.ptp(ys) + 1) * mmpp), 2),
        centroid_px=[float(xs.mean()), float(ys.mean())],
        tilt_deg=round(float(abs(rng.normal(4, 2))), 1),   # 팀원 도구에는 아직 없음 (README 참고)
    )


DEMO_OPINIONS = {
    "DF-001": ("상처가 지난번보다 작아졌어요. 지금 드레싱 그대로 유지하시고 다음 주에 한 번 더 찍어 주세요.", True),
    "DF-003": ("깊이 변화가 있어서 확인이 필요해요. 이번 주 안에 외래 방문해 주세요.", False),
}


def load(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    rng = np.random.default_rng(7)
    # 데모 환자(DF-001~003)와 데모 계정만 지우고 다시 만든다. 직접 등록한 환자·몰드와 그 기록은 그대로 둔다
    demo_ids = {p[0] for p in PATIENTS}
    keep_ps = [p for p in load(os.path.join(STORE, "patients.json")) if p["id"] not in demo_ids]
    keep_us = [u for u in load(os.path.join(STORE, "users.json")) if u["id"] not in demo_ids and u["id"] != "doctor"]
    for pid in demo_ids:
        for sub in ("measurements", "inbox", "history"):
            d = os.path.join(STORE, sub, pid)
            if os.path.isdir(d):
                shutil.rmtree(d)
    # '바로 병원 내원' 안내 기록은 모든 환자(직접 등록한 환자 포함)에서 지운다. 측정 기록은 그대로 둔다
    alerts = os.path.join(STORE, "alerts")
    if os.path.isdir(alerts):
        n = len([f for f in os.listdir(alerts) if f.endswith(".json")])
        shutil.rmtree(alerts)
        print(f"내원 안내 기록 {n}건을 지웠어요.")
    os.makedirs(STORE, exist_ok=True)
    ps = []
    for pid, site, diag, first, sessions in PATIENTS:
        ps.append({"id": pid, "wound": "당뇨발 궤양", "site": site, "diagnosed": diag, "demo": True})
        t0 = datetime.fromisoformat(first + "T10:30:00")
        for i, (day, a, b, dmax) in enumerate(sessions):
            t = t0 + timedelta(days=day, minutes=int(rng.integers(-40, 40)), seconds=int(rng.integers(0, 60)))
            name = t.strftime("%Y%m%d_%H%M%S")
            d = os.path.join(STORE, "measurements", pid, name)
            os.makedirs(d)
            dist = rng.normal(400, 10)
            rgb, mask, depth, mmpp = capture(a, b, dmax, dist, rng)
            m = metrics(mask, depth, mmpp, dist, rng)
            warnings = []
            if pid == "DF-002" and i == len(sessions) - 1:              # 품질 경고 예시
                m["filled_ratio"] = 0.24
                warnings.append("마스크 내 깊이 결측 24% (보간값 비중 큼)")
            cvio.imwrite(os.path.join(d, "rgb.png"), rgb)
            cvio.imwrite(os.path.join(d, "mask.png"), mask.astype(np.uint8) * 255)
            np.save(os.path.join(d, "depth_mm.npy"), depth)
            rec = dict(patient_id=pid, name=name, capture_base=f"data/capture_{name}",
                       metrics=m, warnings=warnings,
                       created=(t + timedelta(minutes=1)).isoformat(timespec="seconds"), demo=True)
            with open(os.path.join(d, "record.json"), "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=2)
            last = i == len(sessions) - 1
            st = {"sent": (t + timedelta(minutes=2)).isoformat(timespec="seconds"),
                  "acknowledged": None if last else (t + timedelta(hours=5)).isoformat(timespec="seconds")}
            if i == len(sessions) - 2 and pid in DEMO_OPINIONS:          # 의료진 소견 예시 (DF-001 읽음, DF-003 안 읽음)
                text, read = DEMO_OPINIONS[pid]
                st["opinion"] = {"text": text, "next_date": (t + timedelta(days=7)).date().isoformat(),
                                 "at": (t + timedelta(hours=5)).isoformat(timespec="seconds"), "by": "doctor",
                                 "read": (t + timedelta(hours=8)).isoformat(timespec="seconds") if read else None}
            with open(os.path.join(d, "status.json"), "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False, indent=2)
            derive(d)
    with open(os.path.join(STORE, "patients.json"), "w", encoding="utf-8") as f:
        json.dump(ps + keep_ps, f, ensure_ascii=False, indent=2)
    # 데모 계정: 환자는 환자ID / 1234, 의료진은 doctor / doctor1234
    users = [{"id": p["id"], "role": "patient", "pw_hash": generate_password_hash("1234")} for p in ps]
    users.append({"id": "doctor", "role": "clinician", "pw_hash": generate_password_hash("doctor1234")})
    users += keep_us
    with open(os.path.join(STORE, "users.json"), "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)
    print("데모 데이터 생성:", ", ".join(p["id"] for p in ps))
    if keep_ps:
        print("그대로 둔 환자:", ", ".join(p["id"] for p in keep_ps))
    print("데모 계정: 의료진 doctor / doctor1234, 환자 DF-001~003 / 1234")


if __name__ == "__main__":
    main()
