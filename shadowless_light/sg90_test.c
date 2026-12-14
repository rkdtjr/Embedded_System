/*
 * sg90_test.c  -  헤드 SG90 서보 2개 연결 확인 (Raspberry Pi 5 GPIO 직결, wiringPi 하드웨어 PWM)
 *
 * 연결: SG90 신호선(주황) -> GPIO (BCM 번호, 하드웨어 PWM 핀 12/13/18/19 중 하나)
 *       SG90 전원(빨강)은 외부 5V 권장, 외부 전원 GND와 Pi GND는 반드시 연결
 *
 * 필요: wiringPi 3.x 이상 (Pi 5 PWM 지원)   확인: gpio -v
 * 빌드: gcc -O2 -Wall -o sg90_test sg90_test.c -lwiringPi
 * 실행: sudo ./sg90_test            (기본: 피치 GPIO12, 요 GPIO18)
 *       sudo ./sg90_test 12 18      (피치 핀, 요 핀 직접 지정)
 *
 * 1단계: 하나씩 90도 -> 45도 -> 135도 -> 90도 (자동)
 * 2단계: 둘 다 45~135도 천천히 왕복 (떨림/걸림 확인)
 * 3단계: 직접 입력
 *        "p 120"    -> 피치를 120도로
 *        "y 60"     -> 요를 60도로
 *        "p u 1500" -> 피치에 1500us
 *        "q"        -> 종료
 *
 * PWM 설정: 19.2MHz / 192 = 100kHz (1칸 = 10us), 범위 2000칸 = 20ms = 50Hz
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <wiringPi.h>

#define PWM_CLOCK    192
#define PWM_RANGE    2000
#define US_PER_TICK  10

#define SG90_MIN_US  500     /* 0도   (끝에서 떨거나 걸리면 600 정도로) */
#define SG90_MAX_US  2400    /* 180도 (끝에서 떨거나 걸리면 2300 정도로) */

/* 헤드가 구조물에 닿지 않도록 허용 범위 (필요하면 조정) */
#define LIMIT_MIN_DEG  0.0
#define LIMIT_MAX_DEG  180.0

#define DEFAULT_PITCH_GPIO 12
#define DEFAULT_YAW_GPIO   18

enum { PITCH = 0, YAW = 1, NUM_SERVOS = 2 };

static const char *NAME[NUM_SERVOS] = { "피치", "요" };
static int GPIO[NUM_SERVOS] = { DEFAULT_PITCH_GPIO, DEFAULT_YAW_GPIO };
static double cur_deg[NUM_SERVOS] = { 90.0, 90.0 };

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) { (void)sig; g_stop = 1; }

static int is_pwm_pin(int gpio)
{
    return gpio == 12 || gpio == 13 || gpio == 18 || gpio == 19;
}

static double clamp_deg(double deg)
{
    if (deg < LIMIT_MIN_DEG) return LIMIT_MIN_DEG;
    if (deg > LIMIT_MAX_DEG) return LIMIT_MAX_DEG;
    return deg;
}

static int angle_to_us(double deg)
{
    deg = clamp_deg(deg);
    return (int)(SG90_MIN_US + (deg / 180.0) * (SG90_MAX_US - SG90_MIN_US));
}

static int set_us(int idx, int us)
{
    int lo = angle_to_us(LIMIT_MIN_DEG);
    int hi = angle_to_us(LIMIT_MAX_DEG);

    if (us < lo || us > hi) {
        printf("  허용 범위를 벗어났습니다: %d~%d us\n", lo, hi);
        return -1;
    }

    pwmWrite(GPIO[idx], (us + US_PER_TICK / 2) / US_PER_TICK);
    cur_deg[idx] = (us - SG90_MIN_US) * 180.0 / (SG90_MAX_US - SG90_MIN_US);
    return 0;
}

static int set_deg(int idx, double deg)
{
    return set_us(idx, angle_to_us(deg));
}

static void pwm_init(void)
{
    for (int i = 0; i < NUM_SERVOS; i++)
        pinMode(GPIO[i], PWM_MS_OUTPUT);

    pwmSetMode(PWM_MODE_MS);
    pwmSetRange(PWM_RANGE);
    pwmSetClock(PWM_CLOCK);
}

static void cleanup(void)
{
    for (int i = 0; i < NUM_SERVOS; i++) {
        pwmWrite(GPIO[i], 0);          /* 펄스 정지 */
        pinMode(GPIO[i], INPUT);       /* 핀 해제 */
    }
}

static void step_test(void)
{
    const double steps[] = { 90, 45, 135, 90 };

    printf("\n[1단계] 하나씩 움직입니다. (각 1초)\n");

    for (int i = 0; i < NUM_SERVOS && !g_stop; i++) {

        printf("%s(GPIO%d):", NAME[i], GPIO[i]);
        fflush(stdout);

        for (int s = 0; s < 4 && !g_stop; s++) {
            if (set_deg(i, steps[s]) < 0) break;
            printf("  %.0f도", steps[s]);
            fflush(stdout);
            delay(1000);
        }
        printf("\n");
    }
}

static void sweep_test(void)
{
    printf("\n[2단계] 둘 다 45~135도 천천히 왕복 (2회)\n");

    for (int rep = 0; rep < 2 && !g_stop; rep++) {

        for (int d = 90; d <= 135 && !g_stop; d++) {
            set_deg(PITCH, d); set_deg(YAW, d); delay(20);
        }
        for (int d = 135; d >= 45 && !g_stop; d--) {
            set_deg(PITCH, d); set_deg(YAW, d); delay(20);
        }
        for (int d = 45; d <= 90 && !g_stop; d++) {
            set_deg(PITCH, d); set_deg(YAW, d); delay(20);
        }
    }

    if (!g_stop)
        printf("부드럽게 왕복했다면 연결 정상입니다.\n");
}

static void manual_test(void)
{
    char line[64];

    printf("\n[3단계] 직접 입력  (예: \"p 120\", \"y 60\", \"p u 1500\", 종료: q)\n");

    while (!g_stop) {

        printf("> ");
        fflush(stdout);

        if (fgets(line, sizeof(line), stdin) == NULL) break;
        if (line[0] == 'q' || line[0] == 'Q') break;

        char which;
        int us;
        double deg;
        int idx;

        if (sscanf(line, " %c u %d", &which, &us) == 2) {
            deg = -1;
        } else if (sscanf(line, " %c %lf", &which, &deg) == 2) {
            us = -1;
        } else {
            printf("  형식: p <각도> / y <각도> / p u <펄스us>\n");
            continue;
        }

        if (which == 'p' || which == 'P')      idx = PITCH;
        else if (which == 'y' || which == 'Y') idx = YAW;
        else { printf("  p(피치) 또는 y(요)를 입력하세요.\n"); continue; }

        int rc = (us >= 0) ? set_us(idx, us) : set_deg(idx, deg);
        if (rc == 0)
            printf("  %s(GPIO%d) -> %.1f도 (%dus)\n",
                   NAME[idx], GPIO[idx], cur_deg[idx], angle_to_us(cur_deg[idx]));
    }
}

int main(int argc, char **argv)
{
    if (argc == 3) {
        GPIO[PITCH] = atoi(argv[1]);
        GPIO[YAW]   = atoi(argv[2]);
    } else if (argc != 1) {
        fprintf(stderr, "사용법: %s [피치GPIO 요GPIO]\n", argv[0]);
        return 1;
    }

    for (int i = 0; i < NUM_SERVOS; i++) {
        if (!is_pwm_pin(GPIO[i])) {
            fprintf(stderr, "GPIO%d는 하드웨어 PWM 핀이 아닙니다. (12, 13, 18, 19 중 선택)\n", GPIO[i]);
            return 1;
        }
    }

    if (GPIO[PITCH] == GPIO[YAW]) {
        fprintf(stderr, "두 서보의 핀 번호가 같습니다.\n");
        return 1;
    }

    printf("SG90 테스트: 피치 GPIO%d, 요 GPIO%d\n", GPIO[PITCH], GPIO[YAW]);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    if (wiringPiSetupGpio() < 0) {
        fprintf(stderr, "wiringPi 초기화 실패 (sudo로 실행했는지 확인)\n");
        return 1;
    }

    pwm_init();

    set_deg(PITCH, 90);
    set_deg(YAW, 90);
    delay(1000);

    step_test();
    sweep_test();
    manual_test();

    cleanup();
    printf("종료합니다. (서보 펄스 정지)\n");
    return 0;
}
