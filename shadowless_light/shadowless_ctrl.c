/*
 * shadowless_ctrl.c
 *
 * Dynamic Shadowless Light - 4-axis motor control daemon (Raspberry Pi 5, hardware v7)
 *
 *  [Python AI] --unix DGRAM--> [shadowless_ctrl] --USB UART--> [Pico] --PWM--> 4 servos
 *
 * Joint order (matches Embedded_MuJoCo v7 & shadowless_pico.ino):
 *   0: BASE_YAW    (MG996R, logical -90 .. +90 deg)
 *   1: ARM_PITCH   (MG996R, logical -30 .. +45 deg)
 *   2: WRIST_ROLL  (SG90,   logical -60 .. +60 deg)
 *   3: WRIST_PITCH (SG90,   logical -60 .. +60 deg)
 *
 * Build: gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c -lwiringPi -lpthread -lm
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

#define SOCKET_PATH      "/tmp/shadowless_light.sock"
#define SERIAL_DEV       "/dev/ttyACM0"
#define SERIAL_BAUD      115200

#define CONTROL_HZ       50
#define DATA_TIMEOUT_MS  300

enum {
    J1_BASE_YAW = 0,
    J2_ARM_PITCH,
    J3_WRIST_ROLL,
    J4_WRIST_PITCH,
    NUM_JOINTS
};

static const char *JOINT_NAME[NUM_JOINTS] = { "J1_YAW", "J2_ARM", "J3_ROL", "J4_PIT" };

/* Logical v7 joint range (deg, neutral = 0.0) */
static const double HOME_LOGICAL_DEG[NUM_JOINTS] = {   0.0,   0.0,   0.0,   0.0 };
static const double MIN_LOGICAL_DEG [NUM_JOINTS] = { -90.0, -30.0, -60.0, -60.0 };
static const double MAX_LOGICAL_DEG [NUM_JOINTS] = {  90.0,  45.0,  60.0,  60.0 };

/* Logical 0 deg maps to servo 90 deg.
 * Matches calibrated rpi wiring/signs (shadowless_pico_led.ino + project/local/shadowless_ctrl.c):
 *   J1(BASE)  -> Pico slot 0 (GP5), sign +1
 *   J2(ARM)   -> Pico slot 1 (GP4), sign -1 (MID_FOLLOW_SIGN = -1)
 *   J3(ROLL)  -> Pico slot 3 (GP3), sign +1 (ex / horizontal)
 *   J4(PITCH) -> Pico slot 2 (GP2), sign +1 (ey / vertical)
 */
static const int    PICO_SLOT       [NUM_JOINTS] = {    0,    1,    3,    2 };
static const double SERVO_CENTER_DEG[NUM_JOINTS] = { 90.0, 90.0, 90.0, 90.0 };
static const double JOINT_SIGN      [NUM_JOINTS] = {  1.0, -1.0,  1.0,  1.0 };

#define MAX_SPEED_DEG_S  45.0

/* Legacy 2D fallback gains (used only when a sender transmits 2D pixel messages) */
#define LEGACY_ROLL_SIGN   ( 1.0)
#define LEGACY_PITCH_SIGN  ( 1.0)
#define LEGACY_DEADBAND    0.05
#define LEGACY_KP_WRIST    45.0
#define OFFLOAD_START_DEG  20.0
#define OFFLOAD_GAIN       1.2

#define LED_TRACKING       255
#define LED_IDLE           80

typedef enum {
    CMD_NONE = 0,
    CMD_JOINTS_4AXIS,
    CMD_LEGACY_2D
} CmdMode;

typedef struct {
    int     has_data;
    CmdMode mode;
    long    seq;
    long    capture_ms;
    int     valid;
    double  target_deg[NUM_JOINTS];
    double  x, y;
    int     width, height;
    double  recv_time;
} ControlPacket;

static ControlPacket   g_pkt;
static pthread_mutex_t g_pkt_lock = PTHREAD_MUTEX_INITIALIZER;

static volatile sig_atomic_t g_running = 1;
static int g_serial_fd = -1;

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

    unlink(SOCKET_PATH);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(fd);
        g_running = 0;
        return NULL;
    }

    chmod(SOCKET_PATH, 0666);

    struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    printf("[recv] listening on %s\n", SOCKET_PATH);

    char buf[256];

    while (g_running) {
        ssize_t n = recv(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0)
            continue;

        buf[n] = '\0';

        ControlPacket d;
        memset(&d, 0, sizeof(d));

        if (buf[0] == 'J' && buf[1] == ',') {
            if (sscanf(buf, "J,%ld,%ld,%d,%lf,%lf,%lf,%lf",
                       &d.seq, &d.capture_ms, &d.valid,
                       &d.target_deg[0], &d.target_deg[1],
                       &d.target_deg[2], &d.target_deg[3]) != 7)
                continue;
            d.mode = CMD_JOINTS_4AXIS;
        } else {
            if (sscanf(buf, "%ld,%ld,%d,%lf,%lf,%d,%d",
                       &d.seq, &d.capture_ms, &d.valid,
                       &d.x, &d.y, &d.width, &d.height) != 7)
                continue;
            d.mode = CMD_LEGACY_2D;
        }

        d.has_data  = 1;
        d.recv_time = now_sec();

        pthread_mutex_lock(&g_pkt_lock);
        int newer   = d.seq > g_pkt.seq && d.capture_ms >= g_pkt.capture_ms;
        int restart = (g_pkt.seq - d.seq) > 100;
        if (!g_pkt.has_data || newer || restart)
            g_pkt = d;
        pthread_mutex_unlock(&g_pkt_lock);
    }

    close(fd);
    unlink(SOCKET_PATH);
    return NULL;
}

static void send_logical_angles(const double *logical_deg)
{
    double slot_deg[NUM_JOINTS] = { 90.0, 90.0, 90.0, 90.0 };
    for (int i = 0; i < NUM_JOINTS; i++) {
        double clamped = clampd(logical_deg[i], MIN_LOGICAL_DEG[i], MAX_LOGICAL_DEG[i]);
        slot_deg[PICO_SLOT[i]] = clampd(SERVO_CENTER_DEG[i] + JOINT_SIGN[i] * clamped, 0.0, 180.0);
    }

    char line[64];
    snprintf(line, sizeof(line), "S,%d,%d,%d,%d\n",
             (int)lround(slot_deg[0] * 10.0),
             (int)lround(slot_deg[1] * 10.0),
             (int)lround(slot_deg[2] * 10.0),
             (int)lround(slot_deg[3] * 10.0));
    serialPuts(g_serial_fd, line);
}

static void send_led(int brightness)
{
    char line[16];
    snprintf(line, sizeof(line), "L,%d\n", brightness);
    serialPuts(g_serial_fd, line);
}

static void offload_legacy(double *deg, int wrist, int big, double dt)
{
    double off = deg[wrist] - HOME_LOGICAL_DEG[wrist];
    if (fabs(off) <= OFFLOAD_START_DEG)
        return;

    double excess = off - copysign(OFFLOAD_START_DEG, off);
    double max_step = MAX_SPEED_DEG_S * dt;
    double shift = clampd(OFFLOAD_GAIN * excess * dt, -max_step, max_step);

    double old_big = deg[big];
    deg[big] = clampd(deg[big] + shift, MIN_LOGICAL_DEG[big], MAX_LOGICAL_DEG[big]);
    deg[wrist] -= (deg[big] - old_big);
}

static void *control_thread(void *arg)
{
    (void)arg;

    double logical_deg[NUM_JOINTS];
    for (int i = 0; i < NUM_JOINTS; i++)
        logical_deg[i] = HOME_LOGICAL_DEG[i];

    send_logical_angles(logical_deg);
    send_led(LED_IDLE);

    int last_led = LED_IDLE;
    const double dt = 1.0 / CONTROL_HZ;
    const double max_step = MAX_SPEED_DEG_S * dt;
    double last_print = 0.0;

    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);

    while (g_running) {
        ControlPacket p;
        pthread_mutex_lock(&g_pkt_lock);
        p = g_pkt;
        pthread_mutex_unlock(&g_pkt_lock);

        double now = now_sec();
        int fresh = p.has_data && p.valid && ((now - p.recv_time) * 1000.0 < DATA_TIMEOUT_MS);
        int tracking = 0;

        if (fresh && p.mode == CMD_JOINTS_4AXIS) {
            tracking = 1;
            for (int i = 0; i < NUM_JOINTS; i++) {
                double goal = clampd(p.target_deg[i], MIN_LOGICAL_DEG[i], MAX_LOGICAL_DEG[i]);
                double diff = clampd(goal - logical_deg[i], -max_step, max_step);
                logical_deg[i] += diff;
            }
        } else if (fresh && p.mode == CMD_LEGACY_2D && p.width > 0 && p.height > 0) {
            tracking = 1;
            double ex = clampd((p.x - p.width  / 2.0) / (p.width  / 2.0), -1.0, 1.0);
            double ey = clampd((p.y - p.height / 2.0) / (p.height / 2.0), -1.0, 1.0);
            if (fabs(ex) < LEGACY_DEADBAND) ex = 0.0;
            if (fabs(ey) < LEGACY_DEADBAND) ey = 0.0;

            logical_deg[J3_WRIST_ROLL]  += clampd(LEGACY_ROLL_SIGN  * LEGACY_KP_WRIST * ex * dt, -max_step, max_step);
            logical_deg[J4_WRIST_PITCH] += clampd(LEGACY_PITCH_SIGN * LEGACY_KP_WRIST * ey * dt, -max_step, max_step);

            offload_legacy(logical_deg, J3_WRIST_ROLL,  J1_BASE_YAW,  dt);
            offload_legacy(logical_deg, J4_WRIST_PITCH, J2_ARM_PITCH, dt);
        }

        for (int i = 0; i < NUM_JOINTS; i++)
            logical_deg[i] = clampd(logical_deg[i], MIN_LOGICAL_DEG[i], MAX_LOGICAL_DEG[i]);

        send_logical_angles(logical_deg);

        int led = tracking ? LED_TRACKING : LED_IDLE;
        if (led != last_led) {
            send_led(led);
            last_led = led;
        }

        if (now - last_print > 0.5) {
            const char *tag = !tracking ? "HOLD" : (p.mode == CMD_JOINTS_4AXIS ? "4AXIS" : "2D");
            printf("[ctrl] %-6s ", tag);
            for (int i = 0; i < NUM_JOINTS; i++)
                printf("%s=%+5.1f ", JOINT_NAME[i], logical_deg[i]);
            printf("\n");
            fflush(stdout);
            last_print = now;
        }

        next.tv_nsec += (long)(dt * 1e9);
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec++;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
    }

    for (int i = 0; i < NUM_JOINTS; i++)
        logical_deg[i] = HOME_LOGICAL_DEG[i];
    send_logical_angles(logical_deg);
    send_led(0);

    return NULL;
}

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
        fprintf(stderr, "UART open failed: %s (%s)\n", dev, strerror(errno));
        return 1;
    }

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

    usleep(100000);
    serialClose(g_serial_fd);

    printf("[main] terminated.\n");
    return 0;
}
