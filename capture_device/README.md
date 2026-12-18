# 촬영 기기 (capture_device)

D435i 에 붙은 미니 컴퓨터에서 도는 프로그램. **시연에서는 PC 가 미니 컴퓨터를 대신한다.**
기기는 가벼운 일(영상, 실시간 피드백, 촬영, 보내기)만 하고, 측정 계산은 병원 서버가 한다.
아두이노(물리 버튼, ToF 거리 센서, LED)는 USB 로 연결한다 (아래 "아두이노"). 연결하지 않아도 촬영 앱은 돈다.

```
python capture_server.py            D435i 로 켜기
python capture_server.py --fake     카메라 없이 가짜 영상으로 시험
python capture_server.py --https    폰 ↔ 기기 암호화
```
병원 서버를 먼저 켜 둔다. 폰: `http://이컴퓨터IP:5001` (같은 와이파이)

## 파일

| 파일 | 하는 일 |
|---|---|
| capture_server.py | 기기 본체. 카메라, 실시간 상태, 촬영, 경계 받기, 병원 서버로 보내기 |
| plane.py | 피부면(평면) 찾기 (병원 서버 폴더와 같은 파일) |
| tls.py | HTTPS 인증서 (병원 서버 폴더와 같은 파일) |
| config.json | 설정 (아래) |
| static/capture.html | 폰 촬영 화면 |
| data/ | 찍은 사진 데이터 (`capture_날짜_시각_rgb.png`, `_xyz.npy`, `_status.json`, `_mask.png`). 서버 연결이 안 돼도 여기 남는다 |

## 촬영 흐름 (폰)

1. **로그인**: 환자 ID + 비밀번호를 처음에 한 번 확인 (병원 서버에 물어봄). 비밀번호는 기기에 저장하지 않는다. 오른쪽 위 로그아웃으로 환자를 바꾼다.
2. **카메라 맞추기**: 초당 5번 세 가지를 확인해 체크로 보여준다. 셋 다 OK 일 때만 촬영 버튼이 켜진다.
   - 거리 = 피부면(파란 원 안에서 가장 넓은 면 = 모형 윗면) 중심까지 거리 (상처 바닥 아님). 기준 30~50 cm (REQ-S-03)
   - 파란 원 가장자리까지 이어진 파인 영역은 모형 밖 책상·바닥으로 보고 상처에서 뺀다. 피부면보다 5 cm 넘게 깊은 곳도 배경으로 본다 (모형 깊이 5 cm 이하)
   - 기울기 = 피부면이 카메라 축과 수직에서 벗어난 각도. 15° 이내면 허용(임시값, RA 확인 후 수정), 3° 이내면 "수직 OK(최적)". 화살표 = 렌즈를 돌릴 쪽
   - 상처 위치 = 피부면보다 max(1 mm, 3 x 잔차) 이상 파인 곳을 윤곽선으로. 안쪽 원 안에 들어오면 OK
3. **상처 경계 확인**: 병원 서버가 자동 경계(깊이 + AI)를 제안 → 점 끌기 / 선 근처 탭해서 점 추가 / 점 지우기로 고친다. 자동 경계가 없으면 직접 그린다.
4. **보내기**: 사진 데이터 + 경계를 병원 서버로 보내면 서버가 측정해서 결과를 돌려준다. 실패하면 경계 화면에 남아서 다시 보낼 수 있다.
5. **결과 화면 보기**: 다시 로그인하지 않고 병원 서버의 환자 결과 화면으로 간다 (10분짜리 1회용 표).

## 설정 (config.json)

| 항목 | 내용 |
|---|---|
| server | 병원 서버 주소. 같은 PC 면 `http://127.0.0.1:5000`, 다른 컴퓨터면 그 IP. `--server` 로 덮어쓸 수 있다 |
| device_key | 병원 서버 config.json 의 device_key 와 같아야 한다 |
| distance_mm | 촬영 거리 기준 [최소, 최대] mm (병원 서버 quality.distance_mm 과 같게) |
| target_mm | 목표 거리 |
| vertical_ok_deg / tilt_max_deg | 수직 OK 기준 / 촬영 허용 기울기 |
| ring | 원 크기 [안쪽(상처가 들어올 원), 바깥(피부면을 찾는 범위)] (화면 높이 비율) |
| arrow_flip_x / arrow_flip_y | 화살표가 조이스틱과 반대면 true |
| preview_fps | 폰 미리보기 장 수 |

## HTTPS

병원 서버가 `--https` 면 `config.json` 의 server 를 `https://...` 로 바꾼다.
기기는 병원 서버 인증서만 믿는다: `certs/server.crt` (병원 서버의 `certs/wound.crt` 를 복사) → 없으면 같은 PC 의 `../hospital_server/certs/wound.crt` 를 쓴다 (시연용).

## 아두이노 (물리 버튼, ToF 거리, LED)

`arduino_link.py` 가 아두이노와 USB 시리얼(9600 baud)로 통신한다. 통신 방식은 팀원 integrated button 코드와 같다.

| 방향 | 내용 | 촬영 앱이 하는 일 |
|---|---|---|
| 아두이노 → PC | `DIST:360 mm / READY` | 읽기만 하고 화면에는 보이지 않는다. 거리는 카메라(D435i)로 판단. `require_tof: true` 로 바꾸면 ToF 도 READY·30~50 cm 여야 촬영 |
| 아두이노 → PC | `CAPTURE` (물리 버튼) | 폰 화면의 [촬영] 을 누른 것과 같다 → 자동 경계 → 경계 확인 화면. 조건이 안 맞으면 안내만 |
| 아두이노 → PC | `LONG` (버튼 1.5초 이상) | `launcher.py` 로 켰을 때(`--exit-on-long`): 촬영 앱이 꺼지고, launcher 가 병원 서버도 끈 뒤 다시 버튼을 기다린다 |
| 아두이노 → PC | `CAPTURE BLOCKED` | 폰에 "거리가 맞지 않아 촬영이 막혔어요" |

- **브레드보드 LED** (촬영 불가능한 거리일 때 켜짐) 는 아두이노 스케치가 스스로 켜고 끈다. 촬영 앱은 관여하지 않는다.
- 포트는 자동으로 찾는다 (`config.json` → `arduino.port: "auto"`). 안 되면 `"COM3"` 처럼 적거나 `--arduino-port COM3`.
- 아두이노가 없거나 빠져도 촬영 앱은 그대로 돈다 (화면에 [촬영] 버튼이 나오고, 2초마다 다시 연결 시도). 아예 끄려면 `--no-arduino`.
- 아두이노 IDE 시리얼 모니터를 열어 두면 포트를 같이 쓸 수 없다. 촬영 앱을 켜기 전에 닫는다.

| 설정 (config.json → arduino) | 내용 |
|---|---|
| enabled | 아두이노를 쓸지 (기본 true) |
| port | `auto` 또는 `COM3` 등 |
| baud | 9600 (스케치의 Serial.begin 과 같게) |
| require_tof | 기본 false (ToF 안 씀). true 면 ToF 거리가 READY·30~50 cm 일 때만 촬영 |

### 버튼 길게 누르기로 시스템 켜기/끄기 (`../launcher.py`)

- `3_launcher.bat` 을 켜 두면 아두이노 버튼을 기다린다. **길게 누르면** 병원 서버(:5000)와 촬영 기기(:5001)가 각각 새 창으로 켜지고, **다시 길게 누르면** 둘 다 꺼진 뒤 다시 기다린다. 짧게 누르면 촬영
- `autostart_on.bat` 을 한 번 실행하면 PC 에 로그인할 때 `3_launcher.bat` 이 자동으로 (최소화된 채) 켜진다. 끄려면 `autostart_off.bat`
- 카메라 없이 시험: `3_launcher.bat --fake`. 버튼 없이 바로 켜기: `3_launcher.bat --start-now`
- 아두이노 쪽: `../arduino/button_long_press.ino` 의 `handleButton()` 을 팀 스케치에 합친다 (짧게 = `CAPTURE`/`CAPTURE BLOCKED`, 1.5초 이상 = `LONG`)
- 포트는 한 프로그램만 쓸 수 있어서, launcher 는 서버를 켤 때 포트를 닫고 촬영 기기에 넘긴다. 아두이노 IDE 시리얼 모니터는 닫아 둔다

## 폰 화면 [촬영] 버튼

기본은 숨김이고 기기(아두이노) 버튼으로만 찍는다. 다시 보이게 하려면 config.json 의 `"screen_shot_button": true`
(기기가 연결 안 됐을 때만 화면 버튼이 나온다 — 가짜 모드 시연용). 화면 버튼이 있던 마지막 버전은 GitHub 커밋 `6d810fc`.
