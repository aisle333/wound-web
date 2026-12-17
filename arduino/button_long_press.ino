// =====================================================================
// 버튼 하나로: 짧게 누르면 촬영, 1.5초 이상 길게 누르면 시스템 켜기/끄기 (PC 의 launcher.py 가 받음)
//
// 팀 스케치에 붙여 넣을 "버튼 처리 부분" 예시입니다. 기존 스케치의 버튼 처리(CAPTURE 보내는 부분)는 지우고
// 아래 handleButton() 을 loop() 에서 부르세요. 핀 번호와 distanceOk 는 팀 스케치에 맞게 바꿉니다 ("[팀 코드]").
//
// 아두이노 → PC (9600 baud, 한 줄씩)
//   CAPTURE           짧게 누름 + 거리 OK  → 촬영
//   CAPTURE BLOCKED   짧게 누름 + 거리 안 맞음
//   LONG              길게 누름 → 꺼져 있으면 launcher 가 서버를 켜고, 켜져 있으면 촬영 앱이 꺼짐
//   DIST:360 mm / READY   (기존대로 계속 보냄)
// PC → 아두이노: L (레이저 약 1초), X (레이저 끄기)  (기존대로)
//
// 참고: PC 가 시리얼 포트를 열 때마다 아두이노가 재시작한다 (Uno 특성). 상태를 기억할 필요가 없도록 LONG 은 "켜기/끄기 요청" 만 보낸다.
// =====================================================================

const int BUTTON_PIN = 2;                  // [팀 코드] 버튼 한쪽은 이 핀, 다른 쪽은 GND (내부 풀업 → 누르면 LOW)
const unsigned long DEBOUNCE_MS   = 30;    // 버튼 떨림 무시
const unsigned long LONG_PRESS_MS = 1500;  // 이 시간 이상 누르면 길게 누름

extern bool distanceOk;                    // [팀 코드] 거리가 30~50 cm 이고 READY 인지 (팀 스케치의 변수 이름으로)
void laserOffNow();                        // [팀 코드] 레이저 끄는 함수 (팀 스케치의 것으로)

int lastReading = HIGH, stableState = HIGH;
unsigned long lastChangeMs = 0, pressStartMs = 0;
bool longFired = false;

void onShortPress() {
  if (distanceOk) {
    laserOffNow();                         // 레이저가 사진에 찍히지 않게
    Serial.println("CAPTURE");
  } else {
    Serial.println("CAPTURE BLOCKED");
  }
}

void onLongPress() {
  Serial.println("LONG");
}

// loop() 에서 매번 부른다 (delay 없이)
void handleButton() {
  unsigned long now = millis();
  int r = digitalRead(BUTTON_PIN);
  if (r != lastReading) { lastChangeMs = now; lastReading = r; }
  if (now - lastChangeMs > DEBOUNCE_MS && r != stableState) {
    stableState = r;
    if (stableState == LOW) {              // 눌림
      pressStartMs = now;
      longFired = false;
    } else if (!longFired) {               // 뗌: 길게 누름이 아니었으면 짧게 누름
      onShortPress();
    }
  }
  if (stableState == LOW && !longFired && now - pressStartMs >= LONG_PRESS_MS) {
    longFired = true;                      // 누르고 있는 중에 바로 반응 (손 떼기 전에)
    onLongPress();
  }
}

// ---- 아래는 이 파일만 따로 올려 시험할 때 쓰는 최소 예시. 팀 스케치에 합칠 때는 지우세요 ----
bool distanceOk = true;                    // 시험용: 항상 거리 OK
void laserOffNow() {}
void setup() { Serial.begin(9600); pinMode(BUTTON_PIN, INPUT_PULLUP); }
void loop() { handleButton(); }
