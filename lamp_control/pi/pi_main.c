/*
 * pi_main.c - Raspberry Pi 5 실행 파일 (실시간)
 *
 *   [Python AI] --unix datagram /tmp/lamp_vision.sock--> [수신 스레드] --mutex--> [제어 스레드 50 Hz]
 *                                                                              |  wiringSerial
 *                                                                              v
 *                                                                           [Pico]
 *   제어 스레드는 기록을 링 버퍼에 넣고, 기록 스레드가 CSV로 쓴다(제어 주기에서 파일 입출력 안 함).
 *
 * 빌드:  make pi        (wiringPi 필요)
 *        make pi-dry    (wiringPi 없이: Pico로 보낼 줄을 화면에 출력)
 * 실행:  ./lamp_ctrl [-d /dev/ttyACM0] [-p params.txt] [-l log.csv]
 *        params.txt: 한 줄에 "이름 값" (예: "p_lo 0.42", "min1 40"). # 뒤는 주석.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "lamp.h"

#ifndef LINK_DRY
#include <wiringSerial.h>
#endif

#define SOCKET_PATH  "/tmp/lamp_vision.sock"
#define SERIAL_DEV   "/dev/ttyACM0"
#define SERIAL_BAUD  115200
#define CONTROL_HZ   50
#define LOG_RING     512

/* ---------- 공유 데이터 ---------- */
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static VisionFrame g_frame;
static int g_frame_new = 0;
static long g_bad_msgs = 0;

static volatile sig_atomic_t g_running = 1;
static const char *g_sock_path = SOCKET_PATH;

/* 기록 링 버퍼 */
typedef struct { int64_t t; LampOutput o; } LogRec;
static LogRec g_log[LOG_RING];
static unsigned g_log_w = 0, g_log_r = 0;
static pthread_mutex_t g_log_lock = PTHREAD_MUTEX_INITIALIZER;

static int64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void on_signal(int sig) { (void)sig; g_running = 0; }

/* ---------- L1b 서보 링크 ---------- */
#ifndef LINK_DRY
static int g_fd = -1;
#endif

static int link_open(const char *dev)
{
#ifdef LINK_DRY
    (void)dev;
    return 0;
#else
    g_fd = serialOpen(dev, SERIAL_BAUD);
    if (g_fd < 0) return -1;
    sleep(2);                         /* Pico 준비 대기 */
    serialFlush(g_fd);
    return 0;
#endif
}

static void link_puts(const char *s)
{
#ifdef LINK_DRY
    fputs(s, stdout);
#else
    serialPuts(g_fd, s);
#endif
}

static void link_close(void)
{
#ifndef LINK_DRY
    if (g_fd >= 0) serialClose(g_fd);
#endif
}

static void send_output(const LampOutput *o, int *last_led)
{
    char line[64];
    snprintf(line, sizeof(line), "S,%ld,%ld,%ld,%ld\n", lround(o->cmd[0] * 10), lround(o->cmd[1] * 10),
             lround(o->cmd[2] * 10), lround(o->cmd[3] * 10));
    link_puts(line);
    if (o->led != *last_led) {
        snprintf(line, sizeof(line), "L,%d\n", o->led);
        link_puts(line);
        *last_led = o->led;
    }
}

/* ---------- L1a 수신 스레드 ---------- */
static void *recv_thread(void *arg)
{
    (void)arg;
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) { perror("socket"); g_running = 0; return NULL; }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, g_sock_path, sizeof(addr.sun_path) - 1);
    unlink(g_sock_path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind"); close(fd); g_running = 0; return NULL;
    }
    chmod(g_sock_path, 0666);
    struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    static char buf[16384];
    VisionFrame f;
    while (g_running) {
        ssize_t n = recv(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) continue;
        buf[n] = '\0';
        int rc = vision_parse(buf, &f);
        pthread_mutex_lock(&g_lock);
        if (rc == 0) { g_frame = f; g_frame_new = 1; }
        else g_bad_msgs++;
        pthread_mutex_unlock(&g_lock);
    }
    close(fd);
    unlink(g_sock_path);
    return NULL;
}

/* ---------- 기록 스레드 ---------- */
static void *log_thread(void *arg)
{
    FILE *fp = (FILE *)arg;
    fprintf(fp, "t_ms,state,base,arm,hpit,hyaw,led,valid,palm,occ,pinch,work_x,work_y,in_view,"
                "palm_f,occ_f,behind_f,yaw_t,pit_t,yaw_pref,dist_active,latency_ms,tilt_f,palm_up,hand_area,palm_area,line_ratio,cover,cover_dx,cov_f,cv_sign\n");
    while (g_running || g_log_r != g_log_w) {
        pthread_mutex_lock(&g_log_lock);
        while (g_log_r != g_log_w) {
            LogRec r = g_log[g_log_r % LOG_RING];
            g_log_r++;
            pthread_mutex_unlock(&g_log_lock);
            const LampOutput *o = &r.o;
            fprintf(fp, "%lld,%s,%.2f,%.2f,%.2f,%.2f,%d,%d,%.4f,%.3f,%.3f,%.1f,%.1f,%d,%.4f,%.3f,%.1f,%.2f,%.2f,%.1f,%d,%lld,%.1f,%d,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.0f\n",
                    (long long)r.t, lamp_state_name(o->state), o->cmd[0], o->cmd[1], o->cmd[2], o->cmd[3],
                    o->led, o->feat.valid, o->feat.palm_ratio, o->feat.occlusion, o->feat.pinch_ratio,
                    o->feat.work_x, o->feat.work_y, o->feat.in_view, o->palm_f, o->occ_f, o->behind_f,
                    o->yaw_eff_t, o->pit_eff_t, o->yaw_pref, o->dist_active, (long long)o->latency_ms, o->tilt_f,
                    o->feat.palm_up, o->feat.hand_area, o->feat.palm_area, o->feat.line_ratio,
                    o->feat.cover, o->feat.cover_dx, o->cov_f, o->cv_sign);
            pthread_mutex_lock(&g_log_lock);
        }
        pthread_mutex_unlock(&g_log_lock);
        fflush(fp);
        usleep(200000);
    }
    return NULL;
}

static void log_push(int64_t t, const LampOutput *o)
{
    pthread_mutex_lock(&g_log_lock);
    if (g_log_w - g_log_r < LOG_RING) {          /* 가득 차면 버림 (제어를 막지 않음) */
        g_log[g_log_w % LOG_RING].t = t;
        g_log[g_log_w % LOG_RING].o = *o;
        g_log_w++;
    }
    pthread_mutex_unlock(&g_log_lock);
}

/* ---------- 파라미터 파일 ---------- */
static int load_params(LampParams *p, const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) { perror(path); return -1; }
    char line[256], name[64];
    double v;
    int ln = 0;
    while (fgets(line, sizeof(line), fp)) {
        ln++;
        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';
        if (sscanf(line, "%63s %lf", name, &v) != 2) continue;
        if (lamp_param_set(p, name, v) != 0)
            fprintf(stderr, "%s:%d: 모르는 파라미터 %s\n", path, ln, name);
    }
    fclose(fp);
    return 0;
}

/* ---------- 제어 스레드 ---------- */
typedef struct { LampCtrl *c; int log; } CtrlArg;

static void *control_thread(void *arg)
{
    CtrlArg *a = (CtrlArg *)arg;
    LampCtrl *c = a->c;
    LampOutput o;
    const double dt = 1.0 / CONTROL_HZ;
    const long period_ns = 1000000000L / CONTROL_HZ;
    int last_led = -1, overruns = 0;
    int64_t last_print = 0;
    VisionFrame f;

    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);

    while (g_running) {
        int64_t t = now_ms();
        int have = 0;
        pthread_mutex_lock(&g_lock);
        if (g_frame_new) { f = g_frame; g_frame_new = 0; have = 1; }
        pthread_mutex_unlock(&g_lock);
        if (have) lamp_on_frame(c, &f, t);

        lamp_step(c, t, dt, &o);
        send_output(&o, &last_led);
        if (a->log) log_push(t, &o);

        if (t - last_print > 500) {
            printf("[ctrl] %-5s B=%5.1f A=%5.1f P=%5.1f Y=%5.1f palm=%.2f behind=%4.1f lat=%lldms overrun=%d\n",
                   lamp_state_name(o.state), o.cmd[0], o.cmd[1], o.cmd[2], o.cmd[3], o.palm_f, o.behind_f,
                   (long long)o.latency_ms, overruns);
            fflush(stdout);
            last_print = t;
        }

        next.tv_nsec += period_ns;
        while (next.tv_nsec >= 1000000000L) { next.tv_nsec -= 1000000000L; next.tv_sec++; }
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec > next.tv_sec || (now.tv_sec == next.tv_sec && now.tv_nsec > next.tv_nsec)) {
            overruns++;                                /* 주기를 놓치면 다음 주기부터 다시 맞춤 */
            next = now;
        } else {
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        }
    }

    /* 종료: 홈으로 천천히 (최대 4 s) 복귀 후 LED 끔 */
    lamp_go_home(c);
    for (int k = 0; k < 4 * CONTROL_HZ; k++) {
        int64_t t = now_ms();
        lamp_step(c, t, dt, &o);
        send_output(&o, &last_led);
        int done = 1;
        for (int i = 0; i < LAMP_NJ; i++)
            if (fabs(o.cmd[i] - c->p.home[i]) > 0.05) done = 0;
        if (done) break;
        usleep(period_ns / 1000);
    }
    link_puts("L,0\n");
    return NULL;
}

/* ---------- 보정 모드 (-C) ---------- */
static void print_line(const char *line, void *ctx) { (void)ctx; printf("%s\n", line); }

static void *calib_thread(void *arg)
{
    const LampParams *p = (const LampParams *)arg;
    static Calib K;
    const double dt = 1.0 / CONTROL_HZ;
    const long period_us = 1000000L / CONTROL_HZ;
    double cmd[LAMP_NJ];
    int last_led = -1, last_stage = -1, last_ji = -1;
    LampOutput o;
    memset(&o, 0, sizeof(o));
    VisionFrame f;
    calib_init(&K, p, now_ms());
    printf("[calib] 손을 화면 가운데 책상 위에 펴서 가만히 두세요. 관절을 하나씩 6~8도 움직였다 돌아옵니다.\n");
    fflush(stdout);
    while (g_running && !K.done && !K.failed) {
        int64_t t = now_ms();
        int have = 0;
        pthread_mutex_lock(&g_lock);
        if (g_frame_new) { f = g_frame; g_frame_new = 0; have = 1; }
        pthread_mutex_unlock(&g_lock);
        if (have) calib_on_frame(&K, p, &f, t);
        calib_step(&K, p, t, dt, cmd);
        memcpy(o.cmd, cmd, sizeof(cmd));
        o.led = (int)p->led_on;
        send_output(&o, &last_led);
        if (K.stage != last_stage || K.ji != last_ji) {
            printf("[calib] 단계 %d, 관절 순번 %d\n", K.stage, K.ji);
            fflush(stdout);
            last_stage = K.stage;  last_ji = K.ji;
        }
        usleep(period_us);
    }
    if (!g_running && !K.done) snprintf(K.msg, sizeof(K.msg), "중단됨");
    calib_report(&K, p, print_line, NULL);
    fflush(stdout);
    /* 홈으로 천천히 복귀 후 LED 끔 */
    for (int i = 0; i < LAMP_NJ; i++) joints_set_goal(&K.j, p, i, p->home[i]);
    for (int s = 0; s < 4 * CONTROL_HZ; s++) {
        joints_step(&K.j, p, dt, now_ms());
        memcpy(o.cmd, K.j.cmd, sizeof(o.cmd));
        send_output(&o, &last_led);
        int done = 1;
        for (int i = 0; i < LAMP_NJ; i++) if (fabs(K.j.cmd[i] - p->home[i]) > 0.05) done = 0;
        if (done) break;
        usleep(period_us);
    }
    link_puts("L,0\n");
    g_running = 0;
    return NULL;
}

int main(int argc, char **argv)
{
    const char *dev = SERIAL_DEV, *param_path = NULL, *log_path = NULL;
    int opt, calib = 0;
    while ((opt = getopt(argc, argv, "d:p:l:s:C")) != -1) {
        switch (opt) {
        case 'd': dev = optarg; break;
        case 'p': param_path = optarg; break;
        case 'l': log_path = optarg; break;
        case 's': g_sock_path = optarg; break;
        case 'C': calib = 1; break;
        default:
            fprintf(stderr, "사용법: %s [-d 시리얼장치] [-p 파라미터파일] [-l 기록.csv] [-s 소켓경로] [-C 방향 부호 보정]\n", argv[0]);
            return 1;
        }
    }

    LampParams P;
    lamp_params_default(&P);
    if (param_path && load_params(&P, param_path) != 0) return 1;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    if (link_open(dev) != 0) {
        fprintf(stderr, "시리얼 열기 실패: %s (%s)\n", dev, strerror(errno));
        return 1;
    }

    static LampCtrl C;
    lamp_init(&C, &P, now_ms());

    FILE *logfp = NULL;
    if (log_path && !(logfp = fopen(log_path, "w"))) { perror(log_path); return 1; }

    pthread_t th_recv, th_ctrl, th_log;
    CtrlArg carg = { &C, logfp != NULL };
    if (pthread_create(&th_recv, NULL, recv_thread, NULL) != 0) { perror("recv"); return 1; }
    if (calib) {
        if (pthread_create(&th_ctrl, NULL, calib_thread, &P) != 0) { perror("calib"); g_running = 0; }
        else pthread_join(th_ctrl, NULL);
        g_running = 0;
        pthread_join(th_recv, NULL);
        if (logfp) fclose(logfp);
        usleep(100000);
        link_close();
        return 0;
    }
    if (pthread_create(&th_ctrl, NULL, control_thread, &carg) != 0) {
        perror("ctrl"); g_running = 0; pthread_join(th_recv, NULL); return 1;
    }
    if (logfp) pthread_create(&th_log, NULL, log_thread, logfp);

    printf("[main] %s, socket %s. Ctrl+C로 종료\n", dev, g_sock_path);
    pthread_join(th_ctrl, NULL);
    pthread_join(th_recv, NULL);
    if (logfp) { pthread_join(th_log, NULL); fclose(logfp); }

    usleep(100000);
    link_close();
    printf("[main] 종료 (잘못된 메시지 %ld개)\n", g_bad_msgs);
    return 0;
}
