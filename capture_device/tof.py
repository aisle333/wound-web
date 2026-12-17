"""VL53L4CD ToF 거리 읽기 (아두이노 UNO → USB 시리얼).

아두이노(arduino/tof_vl53l4cd/tof_vl53l4cd.ino)가 한 줄에 하나씩 보낸다:
    TOF <거리mm> <상태>        상태 0 = 정상
다른 줄(모터 코드가 찍는 글 등)은 무시한다.

최근 0.5초 정상 값의 중앙값을 쓰고, 1초 넘게 새 값이 없으면 '없음'으로 본다.
"""
import re
import threading
import time
from collections import deque

LINE = re.compile(r"^\s*TOF\s+(-?\d+)\s+(\d+)")


def find_port():
    """아두이노로 보이는 시리얼 포트를 찾는다 (설정에 포트가 없을 때)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for p in list_ports.comports():
        text = f"{p.description} {p.manufacturer or ''}".lower()
        if any(k in text for k in ("arduino", "ch340", "ch910", "usb-serial", "usb serial", "wch")):
            return p.device
    return None


class ToF:
    def __init__(self, port="", baud=115200):
        self.port, self.baud = port, baud
        self.buf = deque()                 # (시각, mm)
        self.lock = threading.Lock()
        self.state = "연결 안 됨"
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import serial
        except ImportError:
            self.state = "pyserial 없음 (pip install pyserial)"
            return
        while True:
            port = self.port or find_port()
            if not port:
                self.state = "아두이노를 찾지 못함"
                time.sleep(2)
                continue
            try:
                with serial.Serial(port, self.baud, timeout=1) as s:
                    self.state = f"연결됨 ({port})"
                    while True:
                        m = LINE.match(s.readline().decode("ascii", "ignore"))
                        if m and int(m.group(2)) == 0:
                            self.add(int(m.group(1)))
            except Exception as e:                     # 케이블이 빠지면 2초 뒤 다시
                self.state = f"끊김 ({e.__class__.__name__})"
                time.sleep(2)

    def add(self, mm, t=None):
        t = time.time() if t is None else t
        with self.lock:
            self.buf.append((t, float(mm)))
            while self.buf and self.buf[0][0] < t - 0.5:
                self.buf.popleft()

    def distance_mm(self):
        """최근 0.5초 중앙값 [mm]. 1초 넘게 새 값이 없으면 None."""
        with self.lock:
            if not self.buf or time.time() - self.buf[-1][0] > 1.0:
                return None
            v = sorted(x for _, x in self.buf)
        return v[len(v) // 2]
