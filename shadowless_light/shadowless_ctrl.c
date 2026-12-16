/*
 * shadowless_ctrl.c
 *
 * Dynamic Shadowless Light - 4-axis C motor control daemon (Raspberry Pi 5, hardware v7)
 *
 *  [Python AI] --unix DGRAM--> [shadowless_ctrl (C)] --USB UART--> [Pico] --PWM--> 4 servos
 *
 * Accepts either:
 *   O,seq,ts_ms,valid,tx,ty,w,h,raw_dist_mm,cropped,hand_id,axis_type[,ax,ay,az | 10 plane u,v]
 *     -> runs full 4-axis kinematics, wrist IK, global J1/J2 planner, and safety guards in C.
 *   J,seq,ts_ms,valid,j1,j2,j3,j4
 *     -> fallback direct 4-axis logical joint targets (deg).
 *
 * Build:
 *   gcc -O2 -Wall -o shadowless_ctrl shadowless_ctrl.c shadowless_control.c -lwiringPi -lpthread -lm
 */

#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <wiringSerial.h>

#include "shadowless_control.h"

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

static const double HOME_LOGICAL_DEG[NUM_JOINTS] = {   0.0,   0.0,   0.0,   0.0 };
static const double MIN_LOGICAL_DEG [NUM_JOINTS] = { -90.0, -30.0, -60.0, -60.0 };
static const double MAX_LOGICAL_DEG [NUM_JOINTS] = {  90.0,  45.0,  60.0,  60.0 };

/* Calibrated Pi wiring/signs: J1->slot 0 (+1), J2->slot 1 (-1), J3->slot 3 (+1), J4->slot 2 (+1) */
static const int    PICO_SLOT       [NUM_JOINTS] = {    0,    1,    3,    2 };
static const double SERVO_CENTER_DEG[NUM_JOINTS] = { 90.0, 90.0, 90.0, 90.0 };
static const double JOINT_SIGN      [NUM_JOINTS] = {  1.0, -1.0,  1.0,  1.0 };

#define MAX_SPEED_DEG_S  45.0
#define LED_TRACKING     255
#define LED_IDLE         80

typedef enum {
    CMD_NONE = 0,
    CMD_JOINTS_4AXIS,
    CMD_OBSERVATION
} CmdMode;

typedef struct {
    int           has_data;
    CmdMode       mode;
    long          seq;
    long          capture_ms;
    int           valid;
    double        target_deg[NUM_JOINTS];
    SlObservation obs;
    double        recv_time;
} ControlPacket;

static ControlPacket      g_pkt;
static unsigned long      g_pkt_gen = 0;
static pthread_mutex_t    g_pkt_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t     g_pkt_cond;
static SlControllerConfig g_ctrl_cfg;

static volatile sig_atomic_t g_running = 1;
static int g_serial_fd = -1;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void on_signal(int sig) {
    (void)sig;
    g_running = 0;
}

static bool parse_observation_line(const char *buf, ControlPacket *d) {
    int valid_i = 0, cropped_i = 0, hand_i = 0, axis_type_i = 0;
    double raw_dist = 0.0;
    int consumed = 0;
    int n = sscanf(buf, "O,%ld,%ld,%d,%lf,%lf,%d,%d,%lf,%d,%d,%d%n",
                   &d->seq, &d->capture_ms, &valid_i,
                   &d->obs.target_x, &d->obs.target_y,
                   &d->obs.width, &d->obs.height,
                   &raw_dist, &cropped_i, &hand_i, &axis_type_i, &consumed);
    if (n != 11)
        return false;

    d->valid = valid_i;
    d->obs.valid = (valid_i != 0);
    d->obs.has_distance = (raw_dist > 0.0 && isfinite(raw_dist));
    d->obs.raw_distance_mm = raw_dist;
    d->obs.palm_cropped = (cropped_i != 0);
    d->obs.hand = (hand_i == 1) ? SL_HAND_RIGHT : (hand_i == 2 ? SL_HAND_LEFT : SL_HAND_NONE);
    d->obs.axis_type = SL_OBS_AXIS_NONE;

    const char *rest = buf + consumed;
    if (axis_type_i == SL_OBS_AXIS_CAM3D) {
        if (sscanf(rest, ",%lf,%lf,%lf",
                   &d->obs.axis_cam[0], &d->obs.axis_cam[1], &d->obs.axis_cam[2]) != 3)
            return false;
        d->obs.axis_type = SL_OBS_AXIS_CAM3D;
    } else if (axis_type_i == SL_OBS_AXIS_PLANE2D) {
        if (sscanf(rest, ",%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
                   &d->obs.plane_uv[0][0], &d->obs.plane_uv[0][1],
                   &d->obs.plane_uv[1][0], &d->obs.plane_uv[1][1],
                   &d->obs.plane_uv[2][0], &d->obs.plane_uv[2][1],
                   &d->obs.plane_uv[3][0], &d->obs.plane_uv[3][1],
                   &d->obs.plane_uv[4][0], &d->obs.plane_uv[4][1]) != 10)
            return false;
        d->obs.axis_type = SL_OBS_AXIS_PLANE2D;
    }
    d->mode = CMD_OBSERVATION;
    return true;
}

static void *recv_thread(void *arg) {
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

    char buf[512];

    while (g_running) {
        ssize_t n = recv(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0)
            continue;

        buf[n] = '\0';

        ControlPacket d;
        memset(&d, 0, sizeof(d));

        if (buf[0] == 'O' && buf[1] == ',') {
            if (!parse_observation_line(buf, &d))
                continue;
        } else if (buf[0] == 'J' && buf[1] == ',') {
            if (sscanf(buf, "J,%ld,%ld,%d,%lf,%lf,%lf,%lf",
                       &d.seq, &d.capture_ms, &d.valid,
                       &d.target_deg[0], &d.target_deg[1],
                       &d.target_deg[2], &d.target_deg[3]) != 7)
                continue;
            d.mode = CMD_JOINTS_4AXIS;
        } else {
            continue;
        }

        d.has_data  = 1;
        d.recv_time = now_sec();

        pthread_mutex_lock(&g_pkt_lock);
        int newer   = d.seq > g_pkt.seq && d.capture_ms >= g_pkt.capture_ms;
        int restart = (g_pkt.seq - d.seq) > 100;
        if (!g_pkt.has_data || newer || restart) {
            g_pkt = d;
            g_pkt_gen++;
            pthread_cond_signal(&g_pkt_cond);
        }
        pthread_mutex_unlock(&g_pkt_lock);
    }

    close(fd);
    unlink(SOCKET_PATH);
    return NULL;
}

static void send_logical_angles(const double *logical_deg) {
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

static void send_led(int brightness) {
    char line[16];
    snprintf(line, sizeof(line), "L,%d\n", brightness);
    serialPuts(g_serial_fd, line);
}

static void *control_thread(void *arg) {
    (void)arg;

    SlController ctrl;
    sl_controller_init(&ctrl, &g_ctrl_cfg);

    double logical_deg[NUM_JOINTS];
    for (int i = 0; i < NUM_JOINTS; i++)
        logical_deg[i] = HOME_LOGICAL_DEG[i];

    send_logical_angles(logical_deg);
    send_led(LED_IDLE);

    int last_led = LED_IDLE;
    const double dt = 1.0 / CONTROL_HZ;
    const double max_step = g_ctrl_cfg.speed_deg_s * dt;
    double last_print = 0.0;
    long last_obs_seq = -1;
    unsigned long last_gen = 0;
    bool obs_active = false;

    while (g_running) {
        struct timespec deadline;
        clock_gettime(CLOCK_MONOTONIC, &deadline);
        deadline.tv_nsec += (long)(dt * 1e9);
        while (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_nsec -= 1000000000L;
            deadline.tv_sec++;
        }

        ControlPacket p;
        pthread_mutex_lock(&g_pkt_lock);
        if (g_running && g_pkt_gen == last_gen) {
            /* Wake immediately on new packet; fall back to 50Hz ticks for watchdog/ride-out. */
            pthread_cond_timedwait(&g_pkt_cond, &g_pkt_lock, &deadline);
        }
        p = g_pkt;
        last_gen = g_pkt_gen;
        pthread_mutex_unlock(&g_pkt_lock);

        if (!g_running)
            break;

        double now = now_sec();
        int fresh = p.has_data && ((now - p.recv_time) * 1000.0 < DATA_TIMEOUT_MS);
        int tracking = 0;

        if (p.mode == CMD_OBSERVATION) {
            if (!fresh) {
                obs_active = sl_controller_step(&ctrl, NULL, now, logical_deg);
            } else if (p.seq != last_obs_seq) {
                last_obs_seq = p.seq;
                obs_active = sl_controller_step(&ctrl, p.obs.valid ? &p.obs : NULL, now, logical_deg);
            }
            tracking = obs_active ? 1 : 0;
        } else if (fresh && p.valid && p.mode == CMD_JOINTS_4AXIS) {
            tracking = 1;
            for (int i = 0; i < NUM_JOINTS; i++) {
                double goal = clampd(p.target_deg[i], MIN_LOGICAL_DEG[i], MAX_LOGICAL_DEG[i]);
                double diff = clampd(goal - logical_deg[i], -max_step, max_step);
                logical_deg[i] += diff;
                ctrl.angles[i] = logical_deg[i];
            }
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
            const char *tag = !tracking ? "HOLD" : (p.mode == CMD_OBSERVATION ? "C-4AX" : "J-4AX");
            printf("[ctrl] %-6s ", tag);
            for (int i = 0; i < NUM_JOINTS; i++)
                printf("%s=%+5.1f ", JOINT_NAME[i], logical_deg[i]);
            if (p.mode == CMD_OBSERVATION && ctrl.has_distance_mm)
                printf("d=%.0fmm ", ctrl.distance_mm);
            printf("\n");
            fflush(stdout);
            last_print = now;
        }
    }

    for (int i = 0; i < NUM_JOINTS; i++)
        logical_deg[i] = HOME_LOGICAL_DEG[i];
    send_logical_angles(logical_deg);
    send_led(0);

    return NULL;
}

static SlLightAxisMode parse_axis_mode(const char *s) {
    if (strcmp(s, "normal") == 0) return SL_AXIS_NORMAL;
    if (strcmp(s, "radial") == 0) return SL_AXIS_RADIAL;
    if (strcmp(s, "ulnar") == 0)  return SL_AXIS_ULNAR;
    return SL_AXIS_RADIAL_THUMB;
}

int main(int argc, char **argv) {
    const char *dev = SERIAL_DEV;
    g_ctrl_cfg = sl_default_config();

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--target-dist-mm") == 0 && i + 1 < argc) {
            g_ctrl_cfg.target_mm = atof(argv[++i]);
        } else if (strcmp(argv[i], "--tolerance-mm") == 0 && i + 1 < argc) {
            g_ctrl_cfg.tolerance_mm = atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-speed-deg-s") == 0 && i + 1 < argc) {
            g_ctrl_cfg.speed_deg_s = clampd(atof(argv[++i]), 1.0, MAX_SPEED_DEG_S);
        } else if (strcmp(argv[i], "--camera-yaw-deg") == 0 && i + 1 < argc) {
            g_ctrl_cfg.camera_yaw_deg = atof(argv[++i]);
        } else if (strcmp(argv[i], "--light-axis") == 0 && i + 1 < argc) {
            g_ctrl_cfg.light_axis_mode = parse_axis_mode(argv[++i]);
        } else if (argv[i][0] != '-') {
            dev = argv[i];
        }
    }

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

    printf("[main] %s opened (target=%.0fmm speed=%.0fdeg/s yaw=%.0fdeg), waiting for Pico...\n",
           dev, g_ctrl_cfg.target_mm, g_ctrl_cfg.speed_deg_s, g_ctrl_cfg.camera_yaw_deg);
    sleep(2);
    serialFlush(g_serial_fd);

    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    pthread_cond_init(&g_pkt_cond, &cattr);
    pthread_condattr_destroy(&cattr);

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
    pthread_cond_destroy(&g_pkt_cond);

    usleep(100000);
    serialClose(g_serial_fd);

    printf("[main] terminated.\n");
    return 0;
}
