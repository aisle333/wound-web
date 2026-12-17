// VL53L4CD 거리를 USB 시리얼로 보낸다 (촬영 기기 프로그램이 읽음)
// 라이브러리: Arduino IDE > 라이브러리 관리 > "STM32duino VL53L4CD" 설치
// 배선 (UNO): VIN -> 5V, GND -> GND, SDA -> A4(SDA), SCL -> A5(SCL)
// 보내는 형식: "TOF <거리mm> <상태>"  (상태 0 = 정상)
// 모터 코드와 같은 UNO 에 넣을 때는 setup()/loop() 안의 내용을 모터 코드에 합치고,
// Serial 속도를 115200 으로 맞춘다. 다른 Serial.print 는 있어도 된다 ("TOF" 로 시작하는 줄만 읽음).

#include <Arduino.h>
#include <Wire.h>
#include <vl53l4cd_class.h>

VL53L4CD tof(&Wire, A1);   // A1 = XSHUT 핀 (연결 안 해도 동작)

void setup() {
  Serial.begin(115200);
  Wire.begin();
  tof.begin();
  tof.VL53L4CD_Off();
  tof.InitSensor();
  tof.VL53L4CD_SetRangeTiming(50, 0);   // 측정 1번에 50 ms (초당 약 20번)
  tof.VL53L4CD_StartRanging();
}

void loop() {
  uint8_t ready = 0;
  tof.VL53L4CD_CheckForDataReady(&ready);
  if (!ready) return;                    // 모터 코드와 합쳐도 멈추지 않게 기다리지 않는다
  VL53L4CD_Result_t r;
  tof.VL53L4CD_ClearInterrupt();
  tof.VL53L4CD_GetResult(&r);
  Serial.print("TOF ");
  Serial.print(r.distance_mm);
  Serial.print(" ");
  Serial.println(r.range_status);
}
