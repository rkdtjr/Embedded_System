/*
 * shadowless_pico.ino
 *
 * Dynamic Shadowless Light - Raspberry Pi Pico 펌웨어 (서보 4개 직접 구동)
 *
 *  Raspberry Pi 5 --USB(UART)--> Pico --PWM--> 서보 4개 (MG996R x2, SG90 x2)
 *                                       --PWM--> LED 드라이버 (선택)
 *
 * 받는 명령 (한 줄에 하나, '\n'으로 끝남)
 *   S,<바닥요>,<팔피치>,<손목피치>,<손목롤>  각도 x10 (예: S,900,900,900,900 = 모두 90.0도)
 *   L,<0~255>                                LED 밝기
 *
 * 개발 환경
 *   Arduino IDE + "Raspberry Pi Pico/RP2040" 보드 패키지 (Earle Philhower, arduino-pico)
 *   Servo 라이브러리는 보드 패키지에 포함 (따로 설치 불필요)
 *
 * 배선 (Pico는 3.3V 전용! 어떤 핀에도 5V를 넣지 말 것)
 *   서보 신호선(주황/노랑)
 *     GP5 (물리 7번 핀) -> J1 바닥 요    MG996R
 *     GP4 (물리 6번 핀) -> J2 팔 피치    MG996R
 *     GP3 (물리 5번 핀) -> J3 손목 롤    SG90
 *     GP2 (물리 4번 핀) -> J4 손목 피치  SG90
 *   서보 전원(빨강)  -> 외부 전원 + (5~6V, 4A 이상 권장)
 *   서보 GND(갈색)  -> 외부 전원 -
 *   외부 전원 -     -> Pico GND (물리 3번 또는 8번 핀)   ※ 반드시 연결
 *   LED 드라이버 PWM 입력 -> GP6 (물리 9번 핀) / GP15 (물리 20번 핀)
 *   Pico USB        -> Pi 5 USB 포트 (통신 + Pico 전원)
 */

#include <Servo.h>

// =====================================================
// 1. 설정
// =====================================================

#define PI_LINK Serial              // USB 시리얼

const uint8_t NUM_SERVOS = 4;

struct JointCfg {
    const char *name;
    uint8_t pin;
    int     minUs;      // 0도 펄스
    int     maxUs;      // 180도 펄스
    float   minDeg;     // 허용 범위 (Pi 쪽과 같게)
    float   maxDeg;
    float   homeDeg;    // 전원 켰을 때 자세
    float   maxSpeed;   // 최대 속도 (도/초)
};

// Pi sends servo angles in wire order J1, J2, J4, J3 (see PICO_SLOT).
// J2 servo = 90 - logical angle, so -30..+45 maps to 120..45.
const JointCfg CFG[NUM_SERVOS] = {
    /* name     pin minUs maxUs  min    max   home  speed */
    { "BASE",    5,  500, 2500,   0.0, 180.0, 90.0,  45.0 },
    { "ARM",     4,  500, 2500,  45.0, 120.0, 90.0,  45.0 },
    { "W_PIT",   2,  500, 2400,  30.0, 150.0, 90.0,  45.0 },
    { "W_ROL",   3,  500, 2400,  30.0, 150.0, 90.0,  45.0 },
};

const uint8_t LED_PIN = 6;
const uint8_t LED_AUX_PIN = 15;

const unsigned long UPDATE_PERIOD_MS = 20;   // 50Hz로 서보 갱신

// =====================================================
// 2. 상태
// =====================================================

Servo servo[NUM_SERVOS];

float currentDeg[NUM_SERVOS];
float targetDeg[NUM_SERVOS];

char lineBuf[48];
uint8_t lineLen = 0;

unsigned long lastUpdateMs = 0;

// =====================================================
// 3. 서보 출력
// =====================================================

void writeServo(uint8_t i, float deg)
{
    deg = constrain(deg, CFG[i].minDeg, CFG[i].maxDeg);
    int us = CFG[i].minUs + (int)((deg / 180.0f) * (CFG[i].maxUs - CFG[i].minUs) + 0.5f);
    servo[i].writeMicroseconds(us);
}

// =====================================================
// 4. 명령 처리
// =====================================================

void handleLine(char *line)
{
    char *tok = strtok(line, ",");
    if (tok == NULL) return;

    if (tok[0] == 'S') {

        float values[NUM_SERVOS];

        for (uint8_t i = 0; i < NUM_SERVOS; i++) {
            tok = strtok(NULL, ",");
            if (tok == NULL) return;          // 값이 모자라면 명령 전체 무시
            values[i] = atoi(tok) / 10.0f;
        }

        for (uint8_t i = 0; i < NUM_SERVOS; i++)
            targetDeg[i] = constrain(values[i], CFG[i].minDeg, CFG[i].maxDeg);
    }
    else if (tok[0] == 'L') {

        tok = strtok(NULL, ",");
        if (tok == NULL) return;

        int b = constrain(atoi(tok), 0, 255);
        analogWrite(LED_PIN, b);
        analogWrite(LED_AUX_PIN, b);
    }
}

void readLink()
{
    while (PI_LINK.available() > 0) {

        char c = PI_LINK.read();

        if (c == '\r') continue;

        if (c == '\n') {
            lineBuf[lineLen] = '\0';
            if (lineLen > 0) handleLine(lineBuf);
            lineLen = 0;
        }
        else if (lineLen < sizeof(lineBuf) - 1) {
            lineBuf[lineLen++] = c;
        }
        else {
            lineLen = 0;   // 너무 긴 줄은 버림
        }
    }
}

// =====================================================
// 5. setup / loop
// =====================================================

void setup()
{
    PI_LINK.begin(115200);

    // LED PWM: 1kHz, 0~255
    analogWriteFreq(1000);
    analogWriteRange(255);
    pinMode(LED_PIN, OUTPUT);
    pinMode(LED_AUX_PIN, OUTPUT);
    analogWrite(LED_PIN, 0);
    analogWrite(LED_AUX_PIN, 0);

    for (uint8_t i = 0; i < NUM_SERVOS; i++) {
        currentDeg[i] = CFG[i].homeDeg;
        targetDeg[i]  = CFG[i].homeDeg;
        servo[i].attach(CFG[i].pin, CFG[i].minUs, CFG[i].maxUs);
        writeServo(i, currentDeg[i]);
    }

    lastUpdateMs = millis();
    PI_LINK.println("READY");
}

void loop()
{
    readLink();

    unsigned long now = millis();
    if (now - lastUpdateMs < UPDATE_PERIOD_MS) return;

    float dt = (now - lastUpdateMs) / 1000.0f;
    lastUpdateMs = now;

    // 목표 각도로 관절별 최대 속도를 지키며 이동 (서보가 튀지 않게)
    for (uint8_t i = 0; i < NUM_SERVOS; i++) {

        float maxStep = CFG[i].maxSpeed * dt;
        float diff = targetDeg[i] - currentDeg[i];

        if (diff >  maxStep) diff =  maxStep;
        if (diff < -maxStep) diff = -maxStep;

        if (diff != 0.0f) {
            currentDeg[i] += diff;
            writeServo(i, currentDeg[i]);
        }
    }
}
