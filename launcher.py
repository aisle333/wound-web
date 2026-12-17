#!/usr/bin/env python3
"""
launcher.py - 아두이노 버튼을 길게 누르면 시스템(병원 서버 + 촬영 기기)을 켜고, 다시 길게 누르면 끈다.

흐름
  1) 이 프로그램이 아두이노(USB)에서 버튼 신호를 기다린다.        (PC 를 켤 때 자동으로 실행되게 할 수 있음: autostart_on.bat)
  2) 버튼 길게 누름(LONG) → 병원 서버(:5000)와 촬영 기기(:5001)를 각각 새 창으로 켠다.
     아두이노 포트는 촬영 기기에 넘겨준다 (포트는 한 프로그램만 쓸 수 있어서).
  3) 켜진 상태에서 다시 길게 누름 → 촬영 기기가 스스로 꺼지고, 이 프로그램이 병원 서버도 끈 뒤 1) 로 돌아간다.
  짧게 누름(CAPTURE)은 켜져 있을 때 촬영 기기가 받아 촬영한다. 꺼져 있을 때는 무시한다.

실행
  python launcher.py                 (D435i 카메라)
  python launcher.py --fake          (카메라 없이 가짜 영상)
  python launcher.py --port COM3     (아두이노 포트 직접 지정. 기본: 자동 찾기)
  python launcher.py --start-now     (버튼을 기다리지 않고 바로 켜기 → 끄기는 버튼으로)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "capture_device"))
from arduino_link import find_port  # noqa: E402

WIN = os.name == "nt"


def venv_python():
    for p in (os.path.join(HERE, ".venv", "Scripts", "python.exe"), os.path.join(HERE, ".venv", "bin", "python")):
        if os.path.exists(p):
            return p
    return sys.executable


def free_port(port):
    """예전 서버가 포트를 붙잡고 있으면 끈다 (1_server.bat 과 같은 일)."""
    if not WIN:
        return
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, errors="ignore").stdout
    except OSError:
        return
    for line in out.splitlines():
        m = re.search(rf":{port}\s+\S+\s+LISTENING\s+(\d+)", line)
        if m and m.group(1) != "0":
            subprocess.run(["taskkill", "/F", "/T", "/PID", m.group(1)], capture_output=True)


def start(cmd, cwd, title):
    kw = {"cwd": cwd}
    if WIN:   # 각각 새 창으로 띄워서 로그가 보이게
        kw["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        cmd = ["cmd", "/c", f"title {title} && chcp 65001 >nul && " + subprocess.list2cmdline(cmd)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.Popen(cmd, env=env, **kw)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    if WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()


def wait_long_press(port, baud):
    """아두이노에서 LONG 이 올 때까지 기다린다. 포트를 닫고 돌아온다."""
    import serial
    while True:
        p = port if port not in (None, "", "auto") else find_port()
        if not p:
            print("아두이노를 찾는 중… (USB 연결 확인)")
            time.sleep(2)
            continue
        try:
            ser = serial.serial_for_url(p, baud, timeout=0.2) if "://" in p else serial.Serial(p, baud, timeout=0.2)
        except Exception as e:
            print(f"{p} 를 열 수 없습니다 ({e}). 아두이노 IDE 시리얼 모니터가 켜져 있으면 닫아 주세요.")
            time.sleep(2)
            continue
        if "://" not in p:
            time.sleep(2)                                 # 아두이노는 연결하면 재시작한다
            ser.reset_input_buffer()
        print(f"[대기] 버튼을 길게 누르면 시스템이 켜집니다 ({p})")
        buf = b""
        try:
            while True:
                buf += ser.read(256)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.decode("utf-8", errors="ignore").strip().upper() == "LONG":
                        ser.close()
                        return p
                if len(buf) > 4096:
                    buf = b""
        except Exception as e:                            # 케이블이 빠짐
            print(f"아두이노 연결이 끊겼습니다 ({e})")
            try:
                ser.close()
            except Exception:
                pass
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="아두이노 COM 포트 (기본: capture_device/config.json, auto = 자동)")
    ap.add_argument("--fake", action="store_true", help="카메라 없이 가짜 영상으로 촬영 기기 실행")
    ap.add_argument("--start-now", action="store_true", help="처음 한 번은 버튼 없이 바로 켜기")
    ap.add_argument("--host", default="0.0.0.0", help="병원 서버 주소 (폰에서 보려면 0.0.0.0)")
    args = ap.parse_args()

    try:
        with open(os.path.join(HERE, "capture_device", "config.json"), encoding="utf-8") as f:
            ac = json.load(f).get("arduino", {})
    except (OSError, ValueError):
        ac = {}
    port = args.port or ac.get("port", "auto")
    baud = int(ac.get("baud", 9600))
    py = venv_python()
    first = args.start_now

    while True:
        if first:
            first = False
            p = port if port not in (None, "", "auto") else (find_port() or port)
        else:
            p = wait_long_press(port, baud)
        print("[켜기] 병원 서버와 촬영 기기를 켭니다")
        free_port(5000)
        free_port(5001)
        hs = start([py, "app.py", "--host", args.host], os.path.join(HERE, "hospital_server"), "HOSPITAL SERVER :5000")
        time.sleep(2)
        cmd = [py, "capture_server.py", "--exit-on-long"] + (["--fake"] if args.fake else [])
        if p and p not in ("auto",):
            cmd += ["--arduino-port", p]
        cs = start(cmd, os.path.join(HERE, "capture_device"), "CAPTURE DEVICE :5001")
        print("  PC: http://127.0.0.1:5000  ·  폰: http://<이 PC 의 IP>:5000")
        print("  끄려면 버튼을 길게 누르세요")
        cs.wait()                                         # 버튼 길게 누름 → 촬영 기기가 스스로 꺼짐
        print("[끄기] 촬영 기기가 꺼졌습니다. 병원 서버도 끕니다")
        stop(hs)
        free_port(5000)
        time.sleep(1.5)                                   # 포트가 풀릴 때까지


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
