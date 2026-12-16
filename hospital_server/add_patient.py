"""실제 환자(또는 의료진) 계정 추가.

    python add_patient.py P001 --password 1234 --site "오른발 엄지 아래" --diagnosed 2026-12-01
    python add_patient.py doctor2 --password 비밀번호 --clinician

환자 ID 는 측정 도구(wound_tool.py --patient)에서 쓰는 ID 와 같아야 결과가 그 환자에게 들어간다.
"""
import argparse
import json
import os

from werkzeug.security import generate_password_hash

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "store")
PATIENTS = os.path.join(STORE, "patients.json")
USERS = os.path.join(STORE, "users.json")


def load(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(p, data):
    os.makedirs(STORE, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--password", required=True)
    ap.add_argument("--clinician", action="store_true", help="의료진 계정")
    ap.add_argument("--site", default="", help="상처 부위")
    ap.add_argument("--diagnosed", default="", help="진단일 YYYY-MM-DD")
    a = ap.parse_args()

    users = [u for u in load(USERS) if u["id"] != a.id]
    users.append({"id": a.id, "role": "clinician" if a.clinician else "patient",
                  "pw_hash": generate_password_hash(a.password)})
    save(USERS, users)
    if not a.clinician:
        ps = [p for p in load(PATIENTS) if p["id"] != a.id]
        ps.append({"id": a.id, "wound": "당뇨발 궤양", "site": a.site, "diagnosed": a.diagnosed})
        save(PATIENTS, ps)
    print("추가 완료:", a.id, "(의료진)" if a.clinician else "(환자)")
