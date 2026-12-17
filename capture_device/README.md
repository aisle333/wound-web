# 촬영 기기 (capture_device)

D435i 에 붙은 미니 컴퓨터에서 도는 프로그램. **시연에서는 PC 가 미니 컴퓨터를 대신한다.**
기기는 가벼운 일(영상, 실시간 피드백, 촬영, 보내기)만 하고, 측정 계산은 병원 서버가 한다.
아두이노는 조이스틱 → 모터를 맡고, ToF 거리 센서(VL53L4CD)를 달면 그 값을 USB 시리얼로 이 프로그램에 보낸다.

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
| tof.py | VL53L4CD ToF 거리 읽기 (아두이노 USB 시리얼) |
| arduino/tof_vl53l4cd/ | 아두이노 UNO 에 올리는 ToF 코드 |
| config.json | 설정 (아래) |
| static/capture.html | 폰 촬영 화면 |
| data/ | 찍은 사진 데이터 (`capture_날짜_시각_rgb.png`, `_xyz.npy`, `_status.json`, `_mask.png`). 서버 연결이 안 돼도 여기 남는다 |

## 촬영 흐름 (폰)

1. **로그인**: 환자 ID + 비밀번호를 처음에 한 번 확인 (병원 서버에 물어봄). 비밀번호는 기기에 저장하지 않는다. 오른쪽 위 로그아웃으로 환자를 바꾼다.
2. **카메라 맞추기**: 초당 5번 세 가지를 확인해 체크로 보여준다. 셋 다 OK 일 때만 촬영 버튼이 켜진다.
   - 거리 = 바깥 고리 피부면 중심까지 거리 (상처 바닥 아님). 기준 30~50 cm (REQ-S-03)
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
| ring | 피부면 고리 크기 [안쪽, 바깥] (화면 높이 비율) |
| arrow_flip_x / arrow_flip_y | 화살표가 조이스틱과 반대면 true |
| preview_fps | 폰 미리보기 장 수 |

## HTTPS

병원 서버가 `--https` 면 `config.json` 의 server 를 `https://...` 로 바꾼다.
기기는 병원 서버 인증서만 믿는다: `certs/server.crt` (병원 서버의 `certs/wound.crt` 를 복사) → 없으면 같은 PC 의 `../hospital_server/certs/wound.crt` 를 쓴다 (시연용).

## ToF 거리 센서 (VL53L4CD)

촬영 거리를 ToF 로 판단한다. 기울기와 상처 위치는 그대로 D435i 로 잰다.

1. 배선 (UNO): VIN → 5V, GND → GND, SDA → A4, SCL → A5
2. Arduino IDE 에서 라이브러리 "STM32duino VL53L4CD" 설치 → `arduino/tof_vl53l4cd/tof_vl53l4cd.ino` 업로드
   모터 코드와 같은 UNO 에 넣으면 setup()/loop() 내용을 합치고 Serial 속도를 115200 으로 맞춘다.
3. UNO 를 PC 에 USB 로 꽂고 촬영 기기를 켠다. 화면 거리 옆에 "ToF" 가 나오면 ToF 로 판단 중이다.

config.json 의 `tof`
| 항목 | 내용 |
|---|---|
| enabled | ToF 사용 (false 면 D435i 피부면 거리) |
| port | 비우면 아두이노 자동 찾기. 안 잡히면 장치 관리자의 포트(예: COM5) 를 적는다 |
| baud | 아두이노 Serial 속도 (115200) |
| offset_mm | 카메라 기준 거리 = ToF 값 + offset_mm. 센서가 카메라 렌즈보다 뒤에 있으면 + |

ToF 값이 1초 넘게 안 오면 자동으로 D435i 거리로 돌아간다. VL53L4CD 는 시야가 18° 라서 33 cm 에서 지름 약 10 cm 원을 평균 낸다 (몰드 윗면보다 넓으면 구멍·책상이 섞인다).
