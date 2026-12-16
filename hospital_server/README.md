# 병원 서버 (hospital_server)

로그인, 환자 기록 저장, 측정 계산, 자동 경계, 의사·환자 결과 화면. 실제로는 병원(또는 클라우드)에 한 대 있다.

```
python make_demo_data.py          데모 데이터 (store/ 초기화)
python app.py --host 0.0.0.0      켜기 (폰 등 다른 기기도 접속)
python app.py --host 0.0.0.0 --https   암호화 통신으로 켜기
```

## 파일

| 파일 | 하는 일 |
|---|---|
| app.py | 서버 본체. 화면, 로그인, 기기에서 받기, 측정 돌리기 |
| wound_tool.py | 팀원 측정 도구 수정본. 서버가 이걸로 면적·깊이·부피를 잰다 |
| derive.py | 측정 결과를 화면용(잘라낸 사진, 깊이 격자, 단면, 3D)으로 바꾼다 |
| segment.py | 자동 경계 = 깊이 + AI (models/wound_seg.onnx) |
| plane.py | 피부면(평면) 찾기 |
| tls.py | HTTPS 인증서 (certs/) |
| make_demo_data.py | 데모 환자 3명, 계정 만들기 (직접 등록한 환자는 안 지움) |
| add_patient.py | 환자 계정 추가 (터미널용. 보통은 의료진 화면 [환자 추가]) |
| try_ai.py | 사진 한 장에 AI 경계만 돌려보기 (`python try_ai.py 사진.jpg`) |
| config.json | 설정 (아래) |
| static/ | 의사·환자 화면 (login, clinician, detail, patient) |
| store/ | 저장소. 계정(users.json, 비밀번호 해시), 환자(patients.json), 측정(measurements/), 받은 원본(inbox/), 측정 도구 결과(history/) |

## 화면

| 주소 | 누가 | 내용 |
|---|---|---|
| /login | 공통 | 계정에 따라 의사 → /clinician, 환자 → /home |
| /home | 환자 | [상처 찍기] / [기록 보기] 선택. 의료진이 정한 촬영일이 되면 "오늘은 상처 찍는 날이에요", 새 소견 알림 |
| /capture | 환자 | 촬영 기기 화면으로 이동 (config 의 capture_url, 비우면 같은 컴퓨터 :5001). 2시간짜리 촬영용 표를 같이 넘겨서 다시 로그인 안 함 |
| /clinician | 의사 | 환자 목록 (ID, 부위, 최근 측정, 새 결과). [환자 추가] 로 새 환자 등록 (환자 ID = 로그인 아이디) |
| /clinician/환자ID | 의사 | 면적·최대 깊이 추이(±오차), 면적 변화율, 깊이 색칠, 3D 표면, 가로·세로 단면, 신뢰도, 수신 확인, 두 측정 비교(같은 실제 크기) |
| (환자 목록의 [환자 삭제]) | 의사 | 목록·로그인에서 빼고, 측정 기록은 지우지 않고 store/deleted/ 로 옮겨 둔다 |
| /patient | 환자 | 지난번 대비 문구, 의료진 소견 알림, 사진 비교, 단면, 경과, 기록표 — 자기 기록만 |
| /auto-login?t=… | 환자 | 촬영 기기의 "결과 화면 보기". 10분짜리 1회용 표로 바로 로그인 |

환자 화면은 팀원 측정 도구의 환자용 화면(render_patient) 구성을 따른다: 지난 촬영 대비 문구 → 의료진 소견 → 지난번/이번 사진(같은 실제 크기) → 가로·세로 단면 → 경과 그래프 → 기록표.

### 의료진 소견 → 환자 알림

| 주소 | 누가 | 내용 |
|---|---|---|
| POST /api/patients/환자ID/measurements/측정ID/opinion | 의사 | 소견(text) + 다음 촬영일(next_date, 선택). 보내면 수신 확인도 같이 됨 |
| POST /api/my-records/측정ID/read | 환자 | "확인했어요" → 의사 화면에 "환자 확인함" |

소견은 그 측정 폴더의 `status.json` 의 `opinion` 에 저장된다. 환자 화면은 안 읽은 소견이 있으면 맨 위 알림 줄과 🔔 숫자로 보여준다.

## 촬영 기기에서 받는 것 (기기 키 `X-Device-Key` 필요)

| 주소 | 내용 |
|---|---|
| POST /api/device/patient-check | 촬영 시작 때 환자 ID·비밀번호 확인 |
| POST /api/segment | 사진 + 깊이 → 자동 경계 제안 |
| POST /api/capture-upload/환자ID | 사진 데이터 + 경계 + 비밀번호 → wound_tool.py 로 측정 → 저장 → 결과와 1회용 로그인 표 |

## 자동 경계 (segment.py)

지금 설정은 **깊이만** 쓴다 (config.json `use_ai: false`). 아래 AI 섞기는 `use_ai: true` 일 때.

- **AI**: 공개 발궤양 사진(FUSeg)으로 학습한 작은 U-Net. OpenCV 로 실행한다 (PyTorch 불필요). 시험 결과는 TR(상처 경계 AI) 참고. D435i 영상에서는 검증 안 함.
- **깊이**: 가운데 원 바깥 고리 피부로 기준면을 구하고, 파인 깊이 d [mm] 를 확률로 바꾼다. P_depth = 1 / (1 + exp(-(d - 1.0) / 0.4))
- **섞는 비율**: w = (SNR - 2) / 4 를 0~1 로 자름. SNR = 가운데 원 안 최대 깊이 / 기준면 잔차. P = w x P_depth + (1 - w) x P_ai, P > 0.5 인 가운데 덩어리 (점 20개 이하). 숫자는 설계값이라 실제 상처 데이터로 다시 맞춰야 한다.

## 측정 도구 수정본 (wound_tool.py)

팀원 도구에서 바꾼 곳은 "[웹 연동 수정]" 으로 검색.
1. 촬영 거리 = 상처 둘레 피부면(기준면) 중심까지 거리 (촬영 기기와 같은 정의). 기준 300~500 mm 는 원래 값 그대로 (REQ-S-03)
2. metrics 에 `tilt_deg` 추가 (피부면 대비 카메라 기울기)

## 설정 (config.json)

| 항목 | 내용 |
|---|---|
| capture_url | 환자 홈 [상처 찍기] 가 여는 촬영 기기 주소. 비우면 서버와 같은 컴퓨터의 :5001 |
| use_ai | 자동 경계에 AI 를 섞을지. 지금은 false (깊이만). true 로 바꾸면 깊이 + AI |
| device_key | 기기 전송용 키. capture_device/config.json 의 device_key 와 같아야 한다. 실제로 쓸 때는 바꾼다 |
| notice_final | 화면 아래 안내 문구 (REQ-S-06) |
| depth_tol_mm | 최대 깊이 측정 오차. 이 안의 변화는 "변화 불명확". 측정 도구 DEPTH_TOL_MM 과 같게 (팬텀 실측 후 확정) |
| quality | 신뢰도 기준: 촬영 거리(mm), 기준면 잔차(mm), 깊이 보간 비율 |

## HTTPS

`--https` 로 켜면 `certs/wound.crt`, `wound.key` 가 생긴다. **key 파일은 공유하지 말 것.**
촬영 기기가 다른 컴퓨터면 `certs/wound.crt` 를 기기의 `capture_device/certs/server.crt` 로 복사한다 (기기는 이 인증서만 믿는다).
브라우저는 처음 한 번 "안전하지 않음" 경고 → [고급] → [계속]. 실제 서비스는 정식 인증서를 붙인다.

## 주의

- 화면은 수치와 추이만 보여주고 판정하지 않는다. 최대 깊이 변화만 측정 오차 기준으로 얕아짐/깊어짐/변화 불명확을 표시한다.
- 데모 데이터와 계정은 가짜이며 화면에 "데모"로 표시된다.
