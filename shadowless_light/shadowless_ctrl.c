/*
 * shadowless_ctrl.c
 *
 * Dynamic Shadowless Light - 모터 제어 프로세스 (Raspberry Pi 5)
 *
 *  [Python project.py] --unix domain socket--> [이 프로그램] --UART(USB)--> [Pico] --PWM--> 서보 4개
 *
 *  - 수신 스레드 : project.py가 보내는 작업 지점(빨간 점) 좌표를 받아 공유 데이터에 저장
 *  - 제어 스레드 : 공유 데이터를 Mutex로 복사해 와서(대기 없이) 목표 각도를 계산하고 UART로 전송
 *
 *  카메라가 헤드(조명 옆)에 달려 있으므로, 빨간 점이 화면 중앙에 오도록
 *  헤드 피치/요(SG90)를 움직이면 조명이 작업 지점을 비추게 된다. (비주얼 서보잉)
 *  헤드가 많이 꺾이면 바닥 회전 / 팔 관절(MG996R)이 그만큼 넘겨받는다.
 *
 * 빌드:  gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c -lwiringPi -lpthread -lm
 * 실행:  ./shadowless_ctrl            (먼저 실행한 뒤 project.py 실행)
 *        ./shadowless_ctrl /dev/ttyUSB0   (Pico 포트가 다를 때)
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/time.h>
#include <sys/stat.h>

#include <wiringSerial.h>

/* =====================================================
 * 1. 설정
 * ===================================================== */

#define SOCKET_PATH      "/tmp/shadowless_light.sock"
#define SERIAL_DEV       "/dev/ttyACM0"   /* Pico USB 연결 시. GPIO14/15 핀 직결이면 /dev/ttyAMA0 */
#define SERIAL_BAUD      115200

#define CONTROL_HZ       50               /* 제어 주기 (Hz) */
#define DATA_TIMEOUT_MS  300              /* 이 시간보다 오래된 좌표는 무시 */

/* 관절 번호 = Pico 쪽 서보 순서와 같아야 함 (0 바닥, 1 팔, 2 헤드 피치, 3 헤드 요) */
enum {
    BASE_YAW = 0,      /* 베이스 회전 (요)   */
    MID_PITCH,         /* 중간 힌지 (피치)   */
    WRIST_PITCH,       /* 손목 피치          */
    WRIST_YAW,         /* 손목 요            */
    NUM_JOINTS
};

static const char *JOINT_NAME[NUM_JOINTS] = { "BASE", "ARM", "H_PIT", "H_YAW" };

/* 초기 자세와 허용 범위 (도). 구조물이 부딪히지 않는 범위로 반드시 조정할 것 */
static const double HOME_DEG[NUM_JOINTS] = {  90.0,  90.0,  90.0,  90.0 };
static const double MIN_DEG [NUM_JOINTS] = {  10.0,  30.0,  30.0,  30.0 };   /* 중간 힌지: 90도 기준 아래로 60도까지 */
static const double MAX_DEG [NUM_JOINTS] = { 170.0, 150.0, 150.0, 150.0 };   /* 중간 힌지: 90도 기준 위로 60도까지 */

/*
 * 방향 부호 (+1 / -1)
 * 서보를 설치한 방향과 project.py의 좌우 반전(cv2.flip) 때문에 실제로 돌려 보며 맞춰야 한다.
 *  - YAW_SIGN   : 빨간 점이 화면 오른쪽일 때 손목 요가 반대로 돌면 -1 로 바꿈
 *  - PITCH_SIGN : 빨간 점이 화면 아래쪽일 때 손목 피치가 반대로 돌면 -1 로 바꿈
 *  - BASE_FOLLOW_SIGN : 손목 요를 베이스가 넘겨받을 때 반대로 돌면 -1
 *  - MID_FOLLOW_SIGN  : 손목 피치를 중간 힌지가 넘겨받을 때 반대로 돌면 -1
 */
#define YAW_SIGN          ( 1.0)
#define PITCH_SIGN        ( 1.0)
#define BASE_FOLLOW_SIGN  ( 1.0)
#define MID_FOLLOW_SIGN   ( 1.0)

#define DEADBAND          0.05   /* 화면 중앙 기준 이 비율 안이면 움직이지 않음 (떨림 방지) */
#define KP_WRIST          60.0   /* 화면 끝에 점이 있을 때 손목 속도 (도/초) */
#define MAX_SPEED         90.0   /* 관절 최대 속도 (도/초) */

#define OFFLOAD_START     20.0   /* 손목이 초기 자세에서 이만큼 넘게 꺾이면 */
#define OFFLOAD_GAIN      1.5    /* 베이스/중간 힌지가 넘겨받는 비율 (1/초) */

#define LED_TRACKING      255    /* 추적 중 LED 밝기 (0~255) */
#define LED_IDLE          80     /* 대기 중 LED 밝기 */

/* =====================================================
 * 2. 공유 데이터 (수신 스레드 <-> 제어 스레드)
 * ===================================================== */

typedef struct {
    int    has_data;
    long   seq;          /* 순번 */
    long   capture_ms;   /* 촬영 시각 (project.py 기준) */
    int    valid;        /* 1 = 핀치 중 & 작업 지점 있음 */
    double x, y;         /* 작업 지점 (픽셀) */
    int    width, height;
    double recv_time;    /* 이 프로그램이 받은 시각 (초, monotonic) */
} HandData;

static HandData        g_hand;
static pthread_mutex_t g_hand_lock = PTHREAD_MUTEX_INITIALIZER;

static volatile sig_atomic_t g_running = 1;
static int g_serial_fd = -1;

/* =====================================================
 * 3. 유틸
 * ===================================================== */

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double clampd(double v, double lo, double hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void on_signal(int sig)
{
    (void)sig;
    g_running = 0;
}

/* =====================================================
 * 4. 수신 스레드
 * ===================================================== */

static void *recv_thread(void *arg)
{
    (void)arg;

    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) {
        perror("socket");
        g_running = 0;
        return NULL;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);

    unlink(SOCKET_PATH);  /* 이전 실행에서 남은 소켓 파일 제거 */

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(fd);
        g_running = 0;
        return NULL;
    }

    /* sudo로 실행해도 일반 사용자의 project.py가 보낼 수 있도록 권한 열기 */
    chmod(SOCKET_PATH, 0666);

    /* 종료 신호를 확인할 수 있도록 수신 대기 시간을 제한 */
    struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    printf("[recv] listening on %s\n", SOCKET_PATH);

    char buf[256];

    while (g_running) {

        ssize_t n = recv(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0)
            continue;   /* 타임아웃 또는 인터럽트 */

        buf[n] = '\0';

        HandData d;
        memset(&d, 0, sizeof(d));

        if (sscanf(buf, "%ld,%ld,%d,%lf,%lf,%d,%d",
                   &d.seq, &d.capture_ms, &d.valid,
                   &d.x, &d.y, &d.width, &d.height) != 7)
            continue;   /* 형식이 맞지 않으면 버림 */

        d.has_data  = 1;
        d.recv_time = now_sec();

        pthread_mutex_lock(&g_hand_lock);

        /*
         * 순번과 촬영 시각이 더 최신일 때만 반영.
         * project.py를 다시 실행하면 순번이 1부터 시작하므로 크게 줄어든 경우는 새로 시작한 것으로 본다.
         */
        int newer   = d.seq > g_hand.seq && d.capture_ms >= g_hand.capture_ms;
        int restart = (g_hand.seq - d.seq) > 100;

        if (!g_hand.has_data || newer || restart)
            g_hand = d;

        pthread_mutex_unlock(&g_hand_lock);
    }

    close(fd);
    unlink(SOCKET_PATH);
    return NULL;
}

/* =====================================================
 * 5. 각도 / LED 전송 (UART)
 *    형식: "S,<0번 각도x10>,<1번>,<2번>,<3번>\n"   예) S,900,900,900,900
 *          "L,<밝기 0~255>\n"
 * ===================================================== */

static void send_angles(const double *deg)
{
    char line[64];
    snprintf(line, sizeof(line), "S,%d,%d,%d,%d\n",
             (int)lround(deg[0] * 10.0),
             (int)lround(deg[1] * 10.0),
             (int)lround(deg[2] * 10.0),
             (int)lround(deg[3] * 10.0));
    serialPuts(g_serial_fd, line);
}

static void send_led(int brightness)
{
    char line[16];
    snprintf(line, sizeof(line), "L,%d\n", brightness);
    serialPuts(g_serial_fd, line);
}

/*
 * 손목 각도가 초기 자세에서 많이 벗어나면 큰 관절(베이스/중간 힌지)이 넘겨받는다.
 * 큰 관절이 한계에 걸리면 실제로 움직인 만큼만 손목을 되돌린다.
 */
static void offload(double *deg, int wrist, int big, double follow_sign, double dt)
{
    double off = deg[wrist] - HOME_DEG[wrist];

    if (fabs(off) <= OFFLOAD_START)
        return;

    double excess = off - copysign(OFFLOAD_START, off);
    double shift  = clampd(OFFLOAD_GAIN * excess * dt, -MAX_SPEED * dt, MAX_SPEED * dt);

    double old_big = deg[big];
    deg[big] = clampd(deg[big] + follow_sign * shift, MIN_DEG[big], MAX_DEG[big]);

    double moved = (deg[big] - old_big) * follow_sign;
    deg[wrist] -= moved;
}

/* =====================================================
 * 6. 제어 스레드
 * ===================================================== */

static void *control_thread(void *arg)
{
    (void)arg;

    double deg[NUM_JOINTS];
    for (int i = 0; i < NUM_JOINTS; i++)
        deg[i] = HOME_DEG[i];

    send_angles(deg);
    send_led(LED_IDLE);

    int last_led = LED_IDLE;
    const double dt = 1.0 / CONTROL_HZ;
    double last_print = 0.0;

    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);

    while (g_running) {

        /* --- 공유 데이터 복사 (잠깐만 잠금) --- */
        HandData h;
        pthread_mutex_lock(&g_hand_lock);
        h = g_hand;
        pthread_mutex_unlock(&g_hand_lock);

        double now = now_sec();

        int tracking = h.has_data && h.valid &&
                       h.width > 0 && h.height > 0 &&
                       (now - h.recv_time) * 1000.0 < DATA_TIMEOUT_MS;

        double ex = 0.0, ey = 0.0;

        if (tracking) {

            /* 화면 중앙 기준 오차 (-1 ~ 1) */
            ex = (h.x - h.width  / 2.0) / (h.width  / 2.0);
            ey = (h.y - h.height / 2.0) / (h.height / 2.0);

            ex = clampd(ex, -1.0, 1.0);
            ey = clampd(ey, -1.0, 1.0);

            if (fabs(ex) < DEADBAND) ex = 0.0;
            if (fabs(ey) < DEADBAND) ey = 0.0;

            double d_yaw   = YAW_SIGN   * KP_WRIST * ex * dt;
            double d_pitch = PITCH_SIGN * KP_WRIST * ey * dt;

            d_yaw   = clampd(d_yaw,   -MAX_SPEED * dt, MAX_SPEED * dt);
            d_pitch = clampd(d_pitch, -MAX_SPEED * dt, MAX_SPEED * dt);

            deg[WRIST_YAW]   += d_yaw;
            deg[WRIST_PITCH] += d_pitch;

            offload(deg, WRIST_YAW,   BASE_YAW,  BASE_FOLLOW_SIGN, dt);
            offload(deg, WRIST_PITCH, MID_PITCH, MID_FOLLOW_SIGN,  dt);
        }
        /* 추적하지 않을 때는 현재 자세 유지 */

        for (int i = 0; i < NUM_JOINTS; i++)
            deg[i] = clampd(deg[i], MIN_DEG[i], MAX_DEG[i]);

        send_angles(deg);

        int led = tracking ? LED_TRACKING : LED_IDLE;
        if (led != last_led) {
            send_led(led);
            last_led = led;
        }

        /* 상태 출력 (1초에 2번) */
        if (now - last_print > 0.5) {
            printf("[ctrl] %-8s err(%+.2f,%+.2f) ",
                   tracking ? "TRACK" : "HOLD", ex, ey);
            for (int i = 0; i < NUM_JOINTS; i++)
                printf("%s=%5.1f ", JOINT_NAME[i], deg[i]);
            printf("\n");
            fflush(stdout);
            last_print = now;
        }

        /* 다음 주기까지 대기 (주기 고정) */
        next.tv_nsec += (long)(dt * 1e9);
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec++;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
    }

    /* 종료 시 초기 자세로 복귀 (Pico가 천천히 이동시킴), LED 끄기 */
    for (int i = 0; i < NUM_JOINTS; i++)
        deg[i] = HOME_DEG[i];
    send_angles(deg);
    send_led(0);

    return NULL;
}

/* =====================================================
 * 7. main
 * ===================================================== */

int main(int argc, char **argv)
{
    const char *dev = (argc > 1) ? argv[1] : SERIAL_DEV;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    g_serial_fd = serialOpen(dev, SERIAL_BAUD);
    if (g_serial_fd < 0) {
        fprintf(stderr, "UART 열기 실패: %s (%s)\n", dev, strerror(errno));
        return 1;
    }

    /* Pico가 준비될 때까지 잠깐 대기 */
    printf("[main] %s opened, waiting for Pico...\n", dev);
    sleep(2);
    serialFlush(g_serial_fd);

    pthread_t th_recv, th_ctrl;

    if (pthread_create(&th_recv, NULL, recv_thread, NULL) != 0) {
        perror("pthread_create(recv)");
        serialClose(g_serial_fd);
        return 1;
    }

    if (pthread_create(&th_ctrl, NULL, control_thread, NULL) != 0) {
        perror("pthread_create(ctrl)");
        g_running = 0;
        pthread_join(th_recv, NULL);
        serialClose(g_serial_fd);
        return 1;
    }

    printf("[main] running. Ctrl+C to stop.\n");

    pthread_join(th_ctrl, NULL);
    pthread_join(th_recv, NULL);

    usleep(100000);   /* 마지막 명령이 나가도록 잠깐 대기 */
    serialClose(g_serial_fd);

    printf("[main] terminated.\n");
    return 0;
}
