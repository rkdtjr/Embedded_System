/*
 * servo_test.c  -  MG996R 서보 연결 확인 (Raspberry Pi 5 GPIO 직결, wiringPi 하드웨어 PWM)
 *
 * 연결: 서보 신호선 -> GPIO13, GPIO19 (BCM 번호)
 *       서보 전원(빨강)은 외부 5~6V, 외부 전원 GND와 Pi GND는 반드시 연결
 *
 * 필요: wiringPi 3.x 이상 (Pi 5 PWM 지원)   확인: gpio -v
 * 빌드: gcc -O2 -Wall -o servo_test servo_test.c -lwiringPi
 * 실행: sudo ./servo_test        (하드웨어 PWM은 root 권한 필요)
 *
 * 1단계: 서보를 하나씩 90도 -> 45도 -> 135도 -> 90도로 움직임 (자동)
 * 2단계: 직접 입력
 *        "13 1500"  -> GPIO13 서보에 1500us (약 90도)
 *        "19 a 120" -> GPIO19 서보를 120도로
 *        "q"        -> 종료
 *
 * 안전 범위: 30~150도. 범위 밖 펄스 입력은 거부하고, 각도 입력은 범위 안으로 잘라냄
 *
 * PWM 설정: 19.2MHz / 192 = 100kHz (1칸 = 10us), 범위 2000칸 = 20ms = 50Hz
 * ※ Pi 5는 GPIO12/13/18/19가 각각 독립 채널. (Pi 4 이하는 13과 19가 같은 채널이라 독립 제어 불가)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <wiringPi.h>

#define NUM_SERVOS   2

#define PWM_CLOCK    192     /* 19.2MHz / 192 = 100kHz */
#define PWM_RANGE    2000    /* 2000 x 10us = 20ms (50Hz) */
#define US_PER_TICK  10

#define MIN_US       500     /* 0도   (MG996R 기준, 필요하면 조정) */
#define MAX_US       2500    /* 180도 */

/* 팔 관절이 걸리지 않도록 90도 기준 위아래 60도까지만 허용 (두 핀 모두 적용) */
#define LIMIT_MIN_DEG  30.0
#define LIMIT_MAX_DEG  150.0

static const int SERVO_GPIO[NUM_SERVOS] = { 13, 19 };

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) { (void)sig; g_stop = 1; }

static int angle_to_us(double deg)
{
    if (deg < LIMIT_MIN_DEG) deg = LIMIT_MIN_DEG;
    if (deg > LIMIT_MAX_DEG) deg = LIMIT_MAX_DEG;
    return (int)(MIN_US + (deg / 180.0) * (MAX_US - MIN_US));
}

static int set_pulse(int gpio, int us)
{
    int lo = angle_to_us(LIMIT_MIN_DEG);
    int hi = angle_to_us(LIMIT_MAX_DEG);

    if (us < lo || us > hi) {
        printf("  허용 범위를 벗어났습니다: %d~%d us (%.0f~%.0f도)\n",
               lo, hi, LIMIT_MIN_DEG, LIMIT_MAX_DEG);
        return -1;
    }

    pwmWrite(gpio, (us + US_PER_TICK / 2) / US_PER_TICK);
    return 0;
}

static int is_servo_gpio(int gpio)
{
    for (int i = 0; i < NUM_SERVOS; i++)
        if (SERVO_GPIO[i] == gpio) return 1;
    return 0;
}

static void pwm_init(void)
{
    for (int i = 0; i < NUM_SERVOS; i++)
        pinMode(SERVO_GPIO[i], PWM_MS_OUTPUT);

    pwmSetMode(PWM_MODE_MS);
    pwmSetRange(PWM_RANGE);
    pwmSetClock(PWM_CLOCK);
}

static void cleanup(void)
{
    for (int i = 0; i < NUM_SERVOS; i++) {
        pwmWrite(SERVO_GPIO[i], 0);          /* 펄스 정지 */
        pinMode(SERVO_GPIO[i], INPUT);       /* 핀 해제 */
    }
}

static void auto_test(void)
{
    const double steps[] = { 90, 45, 135, 90 };

    printf("\n[1단계] 서보를 하나씩 움직입니다. (각 단계 1초)\n");

    for (int i = 0; i < NUM_SERVOS && !g_stop; i++) {

        int gpio = SERVO_GPIO[i];
        printf("GPIO%d:", gpio);
        fflush(stdout);

        for (int s = 0; s < 4 && !g_stop; s++) {
            int us = angle_to_us(steps[s]);
            if (set_pulse(gpio, us) < 0) break;
            printf("  %.0f도(%dus)", steps[s], us);
            fflush(stdout);
            delay(1000);
        }
        printf("\n");
    }

    if (!g_stop)
        printf("두 서보가 순서대로 움직였다면 연결 정상입니다.\n");
}

static void manual_test(void)
{
    char line[64];

    printf("\n[2단계] 직접 입력  (예: \"13 1500\", \"19 a 120\", 종료: q)\n");

    while (!g_stop) {

        printf("> ");
        fflush(stdout);

        if (fgets(line, sizeof(line), stdin) == NULL) break;
        if (line[0] == 'q' || line[0] == 'Q') break;

        int gpio, us;
        double deg;

        if (sscanf(line, "%d a %lf", &gpio, &deg) == 2) {
            us = angle_to_us(deg);
        } else if (sscanf(line, "%d %d", &gpio, &us) != 2) {
            printf("  형식: <GPIO> <펄스us>  또는  <GPIO> a <각도>\n");
            continue;
        }

        if (!is_servo_gpio(gpio)) {
            printf("  GPIO13 또는 GPIO19만 가능합니다.\n");
            continue;
        }

        if (set_pulse(gpio, us) == 0)
            printf("  GPIO%d -> %dus\n", gpio, us);
    }
}

int main(void)
{
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    if (wiringPiSetupGpio() < 0) {
        fprintf(stderr, "wiringPi 초기화 실패 (sudo로 실행했는지 확인)\n");
        return 1;
    }

    pwm_init();

    /* 시작하면 모두 90도로 */
    for (int i = 0; i < NUM_SERVOS; i++)
        set_pulse(SERVO_GPIO[i], angle_to_us(90));
    delay(1000);

    auto_test();
    manual_test();

    cleanup();
    printf("종료합니다. (서보 펄스 정지)\n");
    return 0;
}
