"""아두이노 연결 (물리 버튼, ToF 거리 센서, 십자 레이저). 팀원 integrated button 코드의 통신 방식을 따른다.

아두이노 → PC (한 줄씩, 9600 baud)
  DIST:360 mm / READY     ToF 거리 [mm] 와 상태. READY 일 때만 촬영 가능
  CAPTURE                 물리 버튼을 눌렀음 → 촬영
  CAPTURE BLOCKED         버튼을 눌렀지만 거리가 맞지 않음
  LONG                    버튼을 길게 눌렀음 → 시스템 끄기 (켜기는 launcher.py 가 받는다)
PC → 아두이노
  L                       십자 레이저 켜기 (아두이노가 약 1초 뒤 스스로 끈다 → 켜 두려면 계속 보낸다)
  X                       레이저 끄기
브레드보드 LED (촬영 불가능한 거리일 때 켜짐) 는 아두이노 스케치가 스스로 켜고 끈다. PC 는 관여하지 않는다.

아두이노가 없거나 빠져도 촬영 앱은 그대로 돌아간다 (2초마다 다시 연결 시도).
"""
import re
import threading
import time

DIST_RE = re.compile(r"(?:DIST|Distance)\s*:\s*(\d+)", re.IGNORECASE)
LASER_REPEAT_S = 0.8          # 레이저 켜 둘 때 L 을 다시 보내는 간격 (아두이노가 1초 뒤 끄기 전에)
DIST_TIMEOUT_S = 0.5          # 거리 줄이 이 시간 넘게 안 오면 거리 판단 불가 (팀원 코드와 같음)


def find_port():
    """아두이노로 보이는 COM 포트 (없으면 None)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    ports = list(list_ports.comports())
    for p in ports:                                   # 아두이노 정품(2341), CH340(1A86), FTDI(0403)
        if (p.vid in (0x2341, 0x1A86, 0x0403, 0x2A03)) or "arduino" in (p.description or "").lower():
            return p.device
    for p in ports:
        if "usb" in (p.description or "").lower() and "serial" in (p.description or "").lower():
            return p.device
    return None


class ArduinoLink:
    def __init__(self, port="auto", baud=9600, distance_mm=(300, 500), laser_max_s=30.0, laser_needs_tof=False):
        self.port_cfg, self.baud = port, baud
        self.lo, self.hi = distance_mm
        self.laser_max_s = laser_max_s
        self.laser_needs_tof = laser_needs_tof    # True 면 ToF 거리가 맞을 때만 레이저 (팀원 코드 방식)
        self.lock = threading.Lock()
        self.ser = None
        self.port = None
        self.error = "연결 시도 중"
        self.tof_mm = None
        self.tof_ready = False
        self.tof_t = 0.0
        self.button_seq = 0           # 물리 버튼 CAPTURE 를 받은 횟수 (폰이 바뀌는 것을 보고 촬영)
        self.blocked_seq = 0          # CAPTURE BLOCKED 로 촬영을 막은 횟수 (require_tof=true 일 때만)
        self.sketch_blocked = 0       # 스케치가 BLOCKED 를 보냈지만 버튼 누름으로 받아준 횟수
        self.long_seq = 0             # LONG (버튼 길게 누름) 을 받은 횟수
        self.laser_until = 0.0        # 이 시각까지 레이저를 켜 둔다
        self._laser_sent = 0.0
        self._laser_on = False
        threading.Thread(target=self._run, daemon=True).start()

    # ---------- 바깥에서 쓰는 것 ----------
    def state(self):
        now = time.monotonic()
        with self.lock:
            fresh = self.ser is not None and now - self.tof_t <= DIST_TIMEOUT_S
            ok = bool(fresh and self.tof_ready and self.tof_mm is not None and self.lo <= self.tof_mm <= self.hi)
            return {"connected": self.ser is not None, "port": self.port, "error": None if self.ser else self.error,
                    "tof_mm": self.tof_mm if fresh else None, "tof_ok": ok,
                    "button_seq": self.button_seq, "blocked_seq": self.blocked_seq, "long_seq": self.long_seq,
                    "laser_on": now < self.laser_until}

    def laser(self, on, seconds=None):
        """on=True: 레이저를 seconds(최대 laser_max_s)초 동안 켜 둔다. on=False: 바로 끈다."""
        with self.lock:
            if on:
                self.laser_until = time.monotonic() + min(seconds or self.laser_max_s, self.laser_max_s)
            else:
                self.laser_until = 0.0
        if not on:
            self._write(b"X")
            self._laser_on = False

    def laser_off_for_capture(self, wait=0.2):
        """촬영 직전: 레이저가 사진에 찍히지 않게 끄고 잠깐 기다린다 (팀원 코드: 0.2초)."""
        was = self.state()["laser_on"] or self._laser_on
        self.laser(False)
        if self.ser is not None and was:
            time.sleep(wait)

    # ---------- 안쪽 ----------
    def _write(self, b):
        with self.lock:
            ser = self.ser
        if ser is None:
            return False
        try:
            ser.write(b)
            return True
        except Exception as e:                         # 케이블이 빠짐
            self._drop(f"보내기 실패: {e}")
            return False

    def _drop(self, why):
        with self.lock:
            try:
                if self.ser:
                    self.ser.close()
            except Exception:
                pass
            self.ser, self.error = None, why

    def _open(self):
        try:
            import serial
        except ImportError:
            self.error = "pyserial 이 없음 (pip install pyserial)"
            return False
        port = self.port_cfg
        if port in (None, "", "auto"):
            port = find_port()
            if not port:
                self.error = "아두이노 포트를 찾지 못함"
                return False
        try:
            if "://" in port:                          # 시험용 (loop:// 등)
                ser = serial.serial_for_url(port, self.baud, timeout=0.1)
            else:
                ser = serial.Serial(port, self.baud, timeout=0.1)
                time.sleep(2)                          # 아두이노는 연결하면 재시작한다
                ser.reset_input_buffer()
        except Exception as e:
            self.error = f"{port} 열기 실패: {e}"
            return False
        with self.lock:
            self.ser, self.port, self.error = ser, port, None
        print(f"아두이노 연결: {port} ({self.baud} baud)")
        return True

    def _handle(self, line):
        now = time.monotonic()
        if line.upper() == "LONG":
            with self.lock:
                self.long_seq += 1
            return
        if line.startswith("CAPTURE BLOCKED"):
            # 스케치는 ToF 거리로 버튼을 막지만, require_tof=false 면 무시하고 버튼 누름으로 본다.
            # 실제 촬영 허가는 화면(카메라 거리·기울기·상처 위치, all_ok)이 판단한다.
            with self.lock:
                if self.laser_needs_tof:
                    self.blocked_seq += 1
                else:
                    self.button_seq += 1
                    self.sketch_blocked += 1
        elif line == "CAPTURE":
            with self.lock:
                self.button_seq += 1
            self._laser_on = False                     # 아두이노 스케치가 버튼을 누르면 레이저를 끈다
        else:
            m = DIST_RE.search(line)
            if m:
                with self.lock:
                    self.tof_mm, self.tof_ready, self.tof_t = int(m.group(1)), "READY" in line.upper(), now

    def _run(self):
        buf = b""
        while True:
            if self.ser is None:
                if not self._open():
                    time.sleep(2)
                    continue
                buf = b""
            try:
                data = self.ser.read(256)
            except Exception as e:
                self._drop(f"읽기 실패: {e}")
                continue
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line.decode("utf-8", errors="ignore").strip())
            if len(buf) > 4096:                        # 줄바꿈 없는 쓰레기가 쌓이면 버림
                buf = b""
            # 레이저 켜 두기: 아두이노가 1초 뒤 끄기 전에 L 을 다시 보낸다. 시간이 다 되면 X
            now = time.monotonic()
            if now < self.laser_until and (self.state()["tof_ok"] or not self.laser_needs_tof):
                if now - self._laser_sent >= LASER_REPEAT_S:
                    if self._write(b"L"):
                        self._laser_sent, self._laser_on = now, True
            elif self._laser_on and now - self._laser_sent >= LASER_REPEAT_S:
                self._write(b"X")
                self._laser_on = False
