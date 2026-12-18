"""당뇨발 궤양 추적 관찰 웹 서버.

실행:  python app.py            -> http://localhost:5000
       python app.py --https    -> https://localhost:5000 (암호화 통신, pip install cryptography 필요, tls.py 참고)

화면
  /login                로그인 (환자, 의료진)
  /clinician            의료진: 환자 목록
  /clinician/<환자ID>   의료진: 환자 상세
  /home                 환자: [상처 찍기] / [기록 보기], 촬영일·소견 알림
  /patient              환자: 내 기록

촬영 기기(capture_device/capture_server.py)가 보낸 사진 데이터는 /api/capture-upload/<환자ID> 로 받아서
서버에서 측정 도구(wound_tool.py)를 돌린다 (기기 키 필요). 기기는 계산을 하지 않는다.

웹 화면용 파일(web/)은 derive.py 가 만든다.
"""
import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from functools import wraps

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, request, send_from_directory, session
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

import base64

from derive import derive, view as derive_view
import segment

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
STORE = os.path.join(HERE, "store")
MEAS = os.path.join(STORE, "measurements")
PATIENTS = os.path.join(STORE, "patients.json")
USERS = os.path.join(STORE, "users.json")
CFG_PATH = os.path.join(HERE, "config.json")

# 업로드 필드 -> 저장 파일 이름 (팀원 도구의 결과 폴더와 같은 이름)
UPLOAD_FILES = {"record": "record.json", "rgb": "rgb.png", "mask": "mask.png",
                "depth": "depth_mm.npy", "overlay": "overlay.png"}
REQUIRED = ("record", "rgb", "mask", "depth")
# 브라우저에 내주는 파일
SERVE = {"rgb.png", "overlay.png", "web/crop.jpg", "web/meta.json", "web/surface.ply"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
NAME_RE = re.compile(r"^(\d{8})_(\d{6})$")
CAPTURE_RE = re.compile(r"^capture_(\d{8}_\d{6})_\d{6}$")     # 촬영 파일 이름 (팀원 촬영 코드와 같음)
ALERTS = os.path.join(STORE, "alerts")                         # 촬영 전 체크에서 '바로 병원' 문항을 고른 기록 (환자별 JSON)
INBOX = os.path.join(STORE, "inbox")                           # 기기에서 받은 원본 사진 데이터
TOOL = os.path.join(HERE, "wound_tool.py")                     # 측정 도구 (wound_tool.py 의 history/ 는 store/history/ 에 생김)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024            # 사진 데이터 1회 약 4 MB


def secret_key():
    p = os.path.join(STORE, "secret.key")
    os.makedirs(STORE, exist_ok=True)
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write(secrets.token_hex(32))
    return open(p).read().strip()


app.secret_key = secret_key()


@app.errorhandler(HTTPException)
def api_error(e):
    """/api/ 오류는 HTML 대신 짧은 메시지(JSON)로 돌려준다."""
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": e.description or e.name}), e.code
    return e


def cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        return json.load(f)


def now():
    return datetime.now().isoformat(timespec="seconds")


def safe_id(s):
    if not s or not ID_RE.match(s):
        abort(400, "잘못된 ID")
    return s


def read_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- 로그인 ----------
def role():
    return session.get("role")


def find_patient_user(pid, pw):
    """환자 ID(대소문자 무시) + 비밀번호가 맞으면 등록된 ID 를 돌려준다."""
    pid = str(pid or "").strip()
    for u in read_json(USERS, []):
        if u["role"] == "patient" and u["id"].lower() == pid.lower() and check_password_hash(u["pw_hash"], pw or ""):
            return u["id"]
    return None


# 촬영 앱 → 결과 화면으로 갈 때 다시 로그인하지 않게 하는 한 번 쓰는 표 (10분, 1회용, 서버 메모리에만)
LOGIN_TICKETS, _TICKET_LOCK, TICKET_SEC = {}, threading.Lock(), 600


# 환자 홈의 [상처 찍기] → 촬영 기기. 촬영 기기는 비밀번호 대신 이 표로 환자를 확인하고 보낸다 (2시간)
CAPTURE_TOKENS, CAPTURE_SEC = {}, 7200


def make_capture_token(uid):
    t = secrets.token_urlsafe(24)
    with _TICKET_LOCK:
        now_s = time.time()
        for k in [k for k, v in CAPTURE_TOKENS.items() if v[1] < now_s]:
            del CAPTURE_TOKENS[k]
        CAPTURE_TOKENS[t] = (uid, now_s + CAPTURE_SEC)
    return t


def capture_token_user(t):
    with _TICKET_LOCK:
        v = CAPTURE_TOKENS.get(t or "")
    return v[0] if v and v[1] >= time.time() else None


def make_ticket(uid):
    t = secrets.token_urlsafe(24)
    with _TICKET_LOCK:
        now_s = time.time()
        for k in [k for k, v in LOGIN_TICKETS.items() if v[1] < now_s]:
            del LOGIN_TICKETS[k]
        LOGIN_TICKETS[t] = (uid, now_s + TICKET_SEC)
    return t


def need(*roles, page=False):
    """roles 중 하나로 로그인해야 들어갈 수 있다. page=True 면 로그인 화면으로 보낸다."""
    def deco(fn):
        @wraps(fn)
        def wrap(*a, **k):
            if role() not in roles:
                if page:
                    return redirect("/login")
                abort(401, "로그인이 필요하거나 권한이 없습니다")
            return fn(*a, **k)
        return wrap
    return deco


def can_see(pid):
    return role() == "clinician" or (role() == "patient" and session.get("uid") == pid)


@app.get("/login")
def login_page():
    return page_html("login.html")


@app.post("/api/login")
def api_login():
    b = request.get_json(force=True)
    uid, pw = str(b.get("id", "")).strip(), b.get("password", "")
    for u in read_json(USERS, []):
        if u["id"].lower() == uid.lower() and check_password_hash(u["pw_hash"], pw):
            session.clear()
            session["uid"], session["role"] = u["id"], u["role"]
            return jsonify({"ok": True, "role": u["role"],
                            "next": "/clinician" if u["role"] == "clinician" else "/home"})
    return jsonify({"ok": False, "error": "아이디 또는 비밀번호가 맞지 않습니다."}), 401


@app.get("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ---------- 데이터 읽기 ----------
_WRITE_LOCK = threading.Lock()


def write_json(path, data):
    """임시 파일에 쓰고 바꿔치기 (쓰다가 꺼져도 파일이 깨지지 않게)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _WRITE_LOCK:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)


def load_patients():
    return read_json(PATIENTS, [])


def get_patient(pid):
    for p in load_patients():
        if p["id"] == pid:
            return p
    abort(404, f"등록되지 않은 환자 ID 예요: {pid} (환자 ID 를 다시 확인해 주세요)")


def name_time(name, rec):
    """촬영시각 폴더 이름(YYYYMMDD_HHMMSS) -> ISO 시각."""
    g = NAME_RE.match(name)
    if g:
        a, b = g.groups()
        return f"{a[:4]}-{a[4:6]}-{a[6:]}T{b[:2]}:{b[2:4]}:{b[4:]}"
    return rec.get("created") or name


def ensure_web(d):
    """web/ 이 없거나 오래되었으면 만든다. 실패하면 None."""
    meta = os.path.join(d, "web", "meta.json")
    src = [os.path.join(d, f) for f in ("record.json", "rgb.png", "mask.png", "depth_mm.npy")]
    if not all(os.path.exists(p) for p in src):
        return False
    if os.path.exists(meta) and os.path.getmtime(meta) >= max(os.path.getmtime(p) for p in src):
        return True
    try:
        derive(d)
        return True
    except Exception as e:                        # 깨진 폴더 하나 때문에 화면 전체가 멈추지 않게
        app.logger.warning("웹 파일 생성 실패 %s: %s", d, e)
        return False


def read_measurement(pid, name):
    d = os.path.join(MEAS, pid, name)
    rec = read_json(os.path.join(d, "record.json"), {})
    m = rec.get("metrics", {})
    web_ok = ensure_web(d)
    base = f"/store/measurements/{pid}/{name}/"
    files = {}
    if web_ok:
        files.update(meta=base + "web/meta.json", crop=base + "web/crop.jpg", ply=base + "web/surface.ply")
    for k, fn in (("rgb", "rgb.png"), ("overlay", "overlay.png")):
        if os.path.exists(os.path.join(d, fn)):
            files[k] = base + fn
    st = read_json(os.path.join(d, "status.json"), {})
    st.setdefault("sent", rec.get("created"))
    st.setdefault("acknowledged", None)
    warnings = rec.get("warnings") or []
    sym = read_json(os.path.join(d, "symptoms.json"), None)
    return {
        "id": name,
        "time": name_time(name, rec),
        "metrics": {k: m.get(k) for k in ("area_cm2", "max_depth_mm", "mean_depth_mm", "volume_ml")},
        "reliability": {k: m.get(k) for k in ("distance_mm", "tilt_deg", "plane_rms_mm", "filled_ratio", "extent_mm")},
        "warnings": warnings,
        "passed": not warnings,
        "status": st,
        "files": files,
        "symptoms": sym,          # 촬영 전 체크 문항 답 {"watch": [id...], "urgent": [id...]} (없으면 None)
    }


def list_measurements(pid):
    d = os.path.join(MEAS, pid)
    if not os.path.isdir(d):
        return []
    out = [read_measurement(pid, n) for n in os.listdir(d)
           if ID_RE.match(n) and os.path.exists(os.path.join(d, n, "record.json"))]
    return sorted(out, key=lambda m: m["time"])


WEEK4_WINDOW = (21, 35)   # 4주 시점으로 볼 측정: 첫 측정 뒤 21~35일 중 28일에 가장 가까운 것
PAR_REF = 50.0            # 참고 기준: 4주에 면적 50% 이상 감소 (당뇨발 궤양 연구에서 쓰는 경과 지표)


def healing_summary(ms):
    """면적 감소율 PAR [%] = (첫 측정 면적 - 이번 면적) / 첫 측정 면적 x 100. 양수 = 줄어듦.
    각 측정에 par, days 를 붙이고, 최근 값과 4주 시점 값을 돌려준다."""
    base = next((m for m in ms if (m["metrics"].get("area_cm2") or 0) > 0), None)
    if base is None:
        return None
    a0 = base["metrics"]["area_cm2"]
    t0 = datetime.fromisoformat(base["time"])
    for m in ms:
        a = m["metrics"].get("area_cm2")
        m["days"] = (datetime.fromisoformat(m["time"]) - t0).days
        m["par"] = None if a is None or m["days"] < 0 else round((a0 - a) / a0 * 100, 1)
    after = [m for m in ms if m["par"] is not None]
    w4 = [m for m in after if WEEK4_WINDOW[0] <= m["days"] <= WEEK4_WINDOW[1]]
    w4 = min(w4, key=lambda m: abs(m["days"] - 28)) if w4 else None
    last = after[-1]
    return {"baseline_id": base["id"], "baseline_time": base["time"], "baseline_area_cm2": a0,
            "latest_par": last["par"], "latest_days": last["days"], "latest_id": last["id"],
            "week4": {"id": w4["id"], "days": w4["days"], "par": w4["par"]} if w4 else None,
            "week4_date": (t0 + timedelta(days=28)).date().isoformat(), "ref_par": PAR_REF}


def load_alerts(pid):
    return read_json(os.path.join(ALERTS, f"{pid}.json"), [])


def patient_view(pid, for_patient=False):
    ms = list_measurements(pid)
    for m in ms:
        m["opinion"] = m["status"].get("opinion")
    if for_patient:                                  # 환자에게는 수신 확인 여부는 빼고 의료진 소견만
        for m in ms:
            m.pop("status", None)
            m.pop("symptoms", None)
        return {"patient": get_patient(pid), "measurements": ms}
    return {"patient": get_patient(pid), "measurements": ms, "healing": healing_summary(ms),
            "alerts": load_alerts(pid)}


# ---------- 화면 ----------
@app.get("/")
def home():
    return redirect({"clinician": "/clinician", "patient": "/home"}.get(role(), "/login"))


@app.get("/home")
@need("patient", page=True)
def patient_home():
    return page_html("home.html", patient=True)


@app.get("/capture")
@need("patient", page=True)
def go_capture():
    """환자 홈 [상처 찍기] → 촬영 기기 화면으로. 기기 주소는 config 의 capture_url (비우면 같은 컴퓨터의 :5001)."""
    url = (cfg().get("capture_url") or "").rstrip("/")
    if not url:
        url = f"{request.scheme}://{request.host.split(':')[0]}:5001"
    try:                                             # 촬영 기기가 꺼져 있으면 브라우저 오류 대신 홈에 알려준다
        import ssl, urllib.request
        urllib.request.urlopen(f"{url}/api/status", timeout=2, context=ssl._create_unverified_context())
    except Exception:
        return redirect("/home?device=off")
    return redirect(f"{url}/?t={make_capture_token(session['uid'])}")


@app.get("/clinician")
@need("clinician", page=True)
def clinician_page():
    return page_html("clinician.html")


@app.get("/clinician/<pid>")
@need("clinician", page=True)
def detail_page(pid):
    safe_id(pid)
    return page_html("detail.html")


@app.get("/auto-login")
def auto_login():
    """촬영 앱의 '결과 화면 보기' 링크. 표가 맞으면 그 환자로 로그인하고 결과 화면으로 보낸다."""
    with _TICKET_LOCK:
        v = LOGIN_TICKETS.pop(request.args.get("t", ""), None)
    if not v or v[1] < time.time():
        return redirect("/login")
    session.clear()
    session["uid"], session["role"] = v[0], "patient"
    return redirect("/patient")


@app.get("/patient")
@need("patient", page=True)
def patient_page():
    return page_html("patient.html", patient=True)


@app.get("/store/measurements/<pid>/<mid>/<path:fn>")
def store_file(pid, mid, fn):
    if not can_see(pid):
        abort(401, "로그인이 필요하거나 권한이 없습니다")
    if fn not in SERVE:
        abort(404)
    return send_from_directory(os.path.join(MEAS, safe_id(pid), safe_id(mid)), fn)


# ---------- API ----------
@app.get("/api/patients/<pid>/measurements/<mid>/view")
def api_view(pid, mid):
    """두 측정 비교용: 원본 사진에서 한 변 side [mm] 정사각형으로 다시 잘라 준다 (같은 실제 크기로 맞추기)."""
    if not can_see(pid):
        abort(401, "로그인이 필요하거나 권한이 없습니다")
    d = os.path.join(MEAS, safe_id(pid), safe_id(mid))
    if not os.path.exists(os.path.join(d, "record.json")):
        abort(404, "측정 없음")
    try:
        side = float(request.args.get("side", ""))
    except ValueError:
        abort(400, "side 가 숫자가 아닙니다")
    if not 5 <= side <= 300:
        abort(400, "side 범위는 5~300 mm")
    jpg, meta = derive_view(d, side)
    meta["crop"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    return jsonify(meta)


@app.get("/api/config")
def api_config():
    c = cfg()
    return jsonify({k: c.get(k) for k in ("notice_final", "depth_tol_mm", "quality", "symptom_check")})


@app.get("/api/me")
@need("patient", "clinician")
def api_me():
    return jsonify({"id": session["uid"], "role": role()})


@app.get("/api/patients")
@need("clinician")
def api_patients():
    out = []
    for p in load_patients():
        ms = list_measurements(p["id"])
        hs = healing_summary(ms) if ms else None
        out.append(dict(p, n=len(ms), unacknowledged=sum(1 for m in ms if not m["status"].get("acknowledged")),
                        alerts_open=sum(1 for a in load_alerts(p["id"]) if not a.get("acknowledged")),
                        latest_par=hs["latest_par"] if hs and hs["latest_id"] != hs["baseline_id"] else None,
                        last=ms[-1]["time"] if ms else None,
                        last_opinion=ms[-1]["status"].get("opinion") is not None if ms else None))
    return jsonify(out)


@app.post("/api/patients")
@need("clinician")
def api_add_patient():
    """의료진이 환자 등록. 환자 ID 가 곧 로그인 아이디."""
    b = request.get_json(force=True)
    pid = str(b.get("id", "")).strip().upper()
    pw = str(b.get("password", ""))
    site = str(b.get("site", "")).strip()[:100]
    diag = str(b.get("diagnosed") or "").strip()
    if not pid or not ID_RE.match(pid) or len(pid) > 32:
        abort(400, "환자 ID 는 영문, 숫자, -, _ 만 쓸 수 있습니다")
    if len(pw) < 4:
        abort(400, "비밀번호는 4자 이상으로 정해 주세요")
    if diag and not re.match(r"^\d{4}-\d{2}-\d{2}$", diag):
        abort(400, "진단일 형식이 맞지 않습니다")
    users, ps = read_json(USERS, []), load_patients()
    if any(u["id"].lower() == pid.lower() for u in users) or any(p["id"].lower() == pid.lower() for p in ps):
        abort(409, f"이미 있는 ID 입니다: {pid}")
    ps.append({"id": pid, "wound": "당뇨발 궤양", "site": site, "diagnosed": diag})
    users.append({"id": pid, "role": "patient", "pw_hash": generate_password_hash(pw)})
    write_json(PATIENTS, ps)
    write_json(USERS, users)
    return jsonify({"ok": True, "id": pid}), 201


@app.delete("/api/patients/<pid>")
@need("clinician")
def api_delete_patient(pid):
    """의료진이 환자 삭제. 목록과 로그인 계정에서 빼고, 측정 기록은 지우지 않고 store/deleted/ 로 옮겨 둔다."""
    pid = safe_id(pid)
    ps = load_patients()
    if not any(p["id"] == pid for p in ps):
        abort(404, "없는 환자입니다")
    users = read_json(USERS, [])
    write_json(PATIENTS, [p for p in ps if p["id"] != pid])
    write_json(USERS, [u for u in users if not (u["id"] == pid and u["role"] == "patient")])
    dst = os.path.join(STORE, "deleted", f"{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    for sub in ("measurements", "inbox", "history"):
        src = os.path.join(STORE, sub, pid)
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            shutil.move(src, os.path.join(dst, sub))
    # 내원 안내 기록도 함께 옮긴다. 같은 ID 로 다시 등록해도 예전 안내가 다시 나타나지 않게
    al = os.path.join(ALERTS, f"{pid}.json")
    if os.path.isfile(al):
        os.makedirs(dst, exist_ok=True)
        shutil.move(al, os.path.join(dst, "alerts.json"))
    return jsonify({"ok": True, "id": pid})


@app.get("/api/patients/<pid>")
@need("clinician")
def api_patient(pid):
    return jsonify(patient_view(safe_id(pid)))


@app.get("/api/my-records")
@need("patient")
def api_my_records():
    v = patient_view(session["uid"], for_patient=True)
    v["next_capture"] = next_capture(v["measurements"])
    return jsonify(v)


def next_capture(ms):
    """의료진이 정한 다음 촬영일 (가장 최근 소견 기준). 그날 이후 찍은 게 없으면 due."""
    ops = [m["opinion"] for m in ms if m.get("opinion") and m["opinion"].get("next_date")]
    if not ops:
        return None
    d = max(ops, key=lambda o: o["at"])["next_date"]
    taken = any(m["time"][:10] >= d for m in ms)
    today = datetime.now().date().isoformat()
    return {"date": d, "today": today, "due": (not taken) and today >= d, "overdue": (not taken) and today > d, "done": taken}


def write_status(d, st):
    with open(os.path.join(d, "status.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)


@app.post("/api/patients/<pid>/measurements/<mid>/ack")
@need("clinician")
def api_ack(pid, mid):
    """의료진 수신 확인 (REQ-F-05). 측정 도구가 만든 record.json 은 건드리지 않고 status.json 에 쓴다."""
    d = os.path.join(MEAS, safe_id(pid), safe_id(mid))
    if not os.path.exists(os.path.join(d, "record.json")):
        abort(404)
    st = read_json(os.path.join(d, "status.json"), {})
    st.setdefault("sent", read_json(os.path.join(d, "record.json"), {}).get("created"))
    st["acknowledged"] = now()
    write_status(d, st)
    return jsonify({"ok": True, "acknowledged": st["acknowledged"]})


@app.post("/api/patients/<pid>/measurements/<mid>/opinion")
@need("clinician")
def api_opinion(pid, mid):
    """의료진 소견 보내기. 환자 화면에 알림으로 뜬다. 보내면 수신 확인도 같이 된다."""
    d = os.path.join(MEAS, safe_id(pid), safe_id(mid))
    if not os.path.exists(os.path.join(d, "record.json")):
        abort(404)
    b = request.get_json(force=True)
    text = str(b.get("text", "")).strip()[:2000]
    nxt = str(b.get("next_date") or "").strip()
    if not text:
        abort(400, "소견을 입력해 주세요")
    if nxt and not re.match(r"^\d{4}-\d{2}-\d{2}$", nxt):
        abort(400, "다음 촬영일 형식이 맞지 않습니다")
    st = read_json(os.path.join(d, "status.json"), {})
    st.setdefault("sent", read_json(os.path.join(d, "record.json"), {}).get("created"))
    st["acknowledged"] = st.get("acknowledged") or now()
    st["opinion"] = {"text": text, "next_date": nxt or None, "at": now(), "by": session.get("uid"), "read": None}
    write_status(d, st)
    return jsonify({"ok": True, "opinion": st["opinion"], "acknowledged": st["acknowledged"]})


@app.post("/api/my-records/<mid>/read")
@need("patient")
def api_opinion_read(mid):
    """환자가 소견을 읽음."""
    d = os.path.join(MEAS, safe_id(session["uid"]), safe_id(mid))
    st = read_json(os.path.join(d, "status.json"), {})
    op = st.get("opinion")
    if not op:
        abort(404)
    if not op.get("read"):
        op["read"] = now()
        write_status(d, st)
    return jsonify({"ok": True, "read": op["read"]})


def device_ok():
    if request.headers.get("X-Device-Key") != cfg().get("device_key"):
        abort(401, "기기 키가 맞지 않습니다")


@app.post("/api/segment")
def api_segment():
    """자동 상처 경계 제안 (깊이 + AI). 기기가 촬영 직후 보낸다 (기기 키 필요).
    multipart: rgb(컬러 PNG), xyz(_xyz.npy, 선택), 폼 x, y, s(확대 범위), r_in, r_out(피부면 고리 반지름 px)
    돌려주는 경계는 제안이고 사용자가 폰에서 고친다."""
    device_ok()
    if "rgb" not in request.files:
        abort(400, "rgb 가 없습니다")
    img = cv2.imdecode(np.frombuffer(request.files["rgb"].read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        abort(400, "사진을 읽지 못했습니다")
    xyz = None
    if "xyz" in request.files:
        try:
            xyz = np.load(request.files["xyz"], allow_pickle=False).astype(np.float32)
            if xyz.shape != img.shape[:2] + (3,):
                xyz = None
        except (ValueError, OSError):
            xyz = None
    f = request.form
    try:
        x, y, s = float(f["x"]), float(f["y"]), float(f["s"])
    except (KeyError, ValueError):
        x, y, s = 0.0, 0.0, float(max(img.shape[:2]))
    r_in = float(f.get("r_in", 0) or 0) or None
    r_out = float(f.get("r_out", 0) or 0) or None
    res = segment.propose(img, x, y, s, xyz=xyz, r_in=r_in, r_out=r_out, use_ai=bool(cfg().get("use_ai", False)),
                          use_color=bool(cfg().get("use_color", False)), red=cfg().get("red"))
    return jsonify({"ok": True, **res})


@app.post("/api/device/patient-check")
def api_patient_check():
    """촬영 앱에서 처음에 환자 ID·비밀번호를 확인한다."""
    device_ok()
    uid = capture_token_user(request.form.get("token")) or \
        find_patient_user(request.form.get("patient"), request.form.get("password"))
    if not uid:
        abort(401, "환자 ID 또는 비밀번호가 맞지 않습니다")
    return jsonify({"ok": True, "patient": uid, "token": make_capture_token(uid),
                    "symptom_check": cfg().get("symptom_check")})


@app.post("/api/device/symptom-alert")
def api_symptom_alert():
    """촬영 전 체크에서 '바로 병원' 문항을 고른 환자 → 의료진 화면에 알림으로 남긴다 (촬영은 하지 않음)."""
    device_ok()
    uid = capture_token_user(request.form.get("token"))
    if not uid:
        abort(401, "환자 확인이 만료되었습니다")
    try:
        ans = json.loads(request.form.get("symptoms") or "{}")
    except ValueError:
        abort(400, "잘못된 체크 답")
    sc = cfg().get("symptom_check") or {}
    ok_ids = {k: {q["id"] for q in sc.get(k, [])} for k in ("watch", "urgent")}
    ans = {k: [i for i in ans.get(k, []) if i in ok_ids[k]] for k in ("watch", "urgent")}
    if not ans["urgent"]:
        abort(400, "'바로 병원' 문항이 없습니다")
    os.makedirs(ALERTS, exist_ok=True)
    al = load_alerts(uid)
    al.append({"time": now(), "symptoms": ans, "acknowledged": None})
    write_json(os.path.join(ALERTS, f"{uid}.json"), al)
    return jsonify({"ok": True}), 201


@app.post("/api/patients/<pid>/alerts/<int:i>/ack")
@need("clinician")
def api_alert_ack(pid, i):
    pid = safe_id(pid)
    al = load_alerts(pid)
    if not 0 <= i < len(al):
        abort(404)
    al[i]["acknowledged"] = now()
    write_json(os.path.join(ALERTS, f"{pid}.json"), al)
    return jsonify({"ok": True})


@app.post("/api/capture-upload/<pid>")
def api_capture_upload(pid):
    """측정 기기가 보낸 사진 데이터로 서버에서 측정한다.
    multipart: rgb(_rgb.png), xyz(_xyz.npy), mask(상처 경계 PNG), status(찍은 순간 거리·기울기 JSON, 선택), name(촬영 이름)"""
    device_ok()
    safe_id(pid)
    get_patient(pid)
    if capture_token_user(request.form.get("token")) != pid and find_patient_user(pid, request.form.get("password")) != pid:
        abort(401, "환자 ID 또는 비밀번호가 맞지 않습니다")
    name = request.form.get("name", "")
    g = CAPTURE_RE.match(name)
    if not g:
        abort(400, "잘못된 촬영 이름")
    miss = [k for k in ("rgb", "xyz", "mask") if k not in request.files]
    if miss:
        abort(400, "빠진 파일: " + ", ".join(miss))
    inbox = os.path.join(INBOX, pid)
    os.makedirs(inbox, exist_ok=True)
    base = os.path.join(inbox, name)
    request.files["rgb"].save(base + "_rgb.png")
    request.files["xyz"].save(base + "_xyz.npy")
    request.files["mask"].save(base + "_mask.png")
    if "status" in request.files:
        request.files["status"].save(base + "_status.json")

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, TOOL, "measure", base, "--patient", pid, "--mask", base + "_mask.png"],
                       cwd=STORE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=300)
    if p.returncode != 0:
        return jsonify({"ok": False, "error": "측정 도구 오류", "log": (p.stderr or p.stdout)[-1500:]}), 500

    stamp = g.group(1)
    src = os.path.join(STORE, "history", pid, stamp)
    d = os.path.join(MEAS, pid, stamp)
    os.makedirs(d, exist_ok=True)
    for fn in ("record.json", "rgb.png", "mask.png", "depth_mm.npy", "overlay.png"):
        if os.path.exists(os.path.join(src, fn)):
            shutil.copy2(os.path.join(src, fn), os.path.join(d, fn))
    derive(d)
    cap_st = read_json(base + "_status.json", {})          # 촬영 전 체크 문항 답 (기기가 status 에 넣어 보냄)
    if isinstance(cap_st.get("symptoms"), dict):
        write_json(os.path.join(d, "symptoms.json"), cap_st["symptoms"])
    st = {"sent": now(), "acknowledged": None}
    write_status(d, st)
    rec = read_json(os.path.join(d, "record.json"), {})
    return jsonify({"ok": True, "id": stamp, "sent": st["sent"], "login_ticket": make_ticket(pid),
                    "metrics": rec.get("metrics", {}), "warnings": rec.get("warnings", [])}), 201


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="같은 와이파이의 다른 기기에서 보려면 0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true", help="암호화 통신 (certs/ 의 인증서, pip install cryptography)")
    a = ap.parse_args()
    ctx = None
    if a.https:
        from tls import server_context
        ctx = server_context()
    app.run(host=a.host, port=a.port, debug=False, threaded=True, ssl_context=ctx)
