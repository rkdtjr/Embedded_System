/*
 * test_core.c - 코어 단위 시험 (하드웨어, 시뮬 없이 PC에서)
 *   make test
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../lamp.h"

static int fails = 0, checks = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

/* 시뮬 손(fake_perception.py)과 같은 21점(mm), 손가락이 영상 위쪽을 향하게 2 px/mm로 놓음 */
static void put3(float P[21][3], int *k, float x, float y, float z)
{
    P[*k][0] = x; P[*k][1] = y; P[*k][2] = z; (*k)++;
}

static void make_hand(Hand *hd, float cx, float wrist_v, float scale)
{
    static const float FING[4][2] = { {27, 52}, {9, 66}, {-9, 70}, {-27, 58} };
    float P[21][3];
    int k = 0;
    put3(P, &k, -40, 0, 2);
    float a[3] = {10, 38, -2}, b[3] = {40, 62, -6}, d[3];
    float L = sqrtf((b[0]-a[0])*(b[0]-a[0]) + (b[1]-a[1])*(b[1]-a[1]) + (b[2]-a[2])*(b[2]-a[2]));
    for (int i = 0; i < 3; i++) d[i] = (b[i] - a[i]) / L;
    put3(P, &k, 0, 25, -2);
    put3(P, &k, a[0], a[1], a[2]);
    put3(P, &k, a[0] + 0.55f * (b[0] - a[0]), a[1] + 0.55f * (b[1] - a[1]), a[2] + 0.55f * (b[2] - a[2]));
    put3(P, &k, b[0] + 9 * d[0], b[1] + 9 * d[1], b[2] + 9 * d[2]);
    for (int f = 0; f < 4; f++) {
        float s[3] = {40, FING[f][0], 0}, e[3] = {40 + FING[f][1], FING[f][0], -4}, dd[3];
        float l = sqrtf((e[0]-s[0])*(e[0]-s[0]) + (e[2]-s[2])*(e[2]-s[2]));
        for (int i = 0; i < 3; i++) dd[i] = (e[i] - s[i]) / l;
        put3(P, &k, s[0], s[1], s[2]);
        put3(P, &k, s[0] + 0.45f * (e[0] - s[0]), s[1] + 0.45f * (e[1] - s[1]), s[2] + 0.45f * (e[2] - s[2]));
        put3(P, &k, s[0] + 0.75f * (e[0] - s[0]), s[1] + 0.75f * (e[1] - s[1]), s[2] + 0.75f * (e[2] - s[2]));
        put3(P, &k, e[0] + 8 * dd[0], e[1] + 8 * dd[1], e[2] + 8 * dd[2]);
    }
    hd->score = 0.95f;
    hd->side = 'R';
    for (int i = 0; i < 21; i++) {
        hd->p[i].x = cx + scale * P[i][1];
        hd->p[i].y = wrist_v - scale * (P[i][0] + 40);
        hd->p[i].z = 0;
    }
}

static void frame_with(VisionFrame *f, long seq, int64_t t, const Hand *hd)
{
    memset(f, 0, sizeof(*f));
    f->seq = seq; f->t_cap_ms = t; f->w = 640; f->h = 480; f->n = hd ? 1 : 0;
    if (hd) f->hands[0] = *hd;
}

static void test_parse(void)
{
    Hand hd;
    make_hand(&hd, 320, 400, 2.0f);
    static char msg[4096];
    int n = snprintf(msg, sizeof(msg), "V1 7 12345 640 480 1 0.95 R");
    for (int i = 0; i < 21; i++)
        n += snprintf(msg + n, sizeof(msg) - n, " %.1f %.1f %.4f", hd.p[i].x, hd.p[i].y, hd.p[i].z);
    VisionFrame f;
    CHECK(vision_parse(msg, &f) == 0, "parse ok");
    CHECK(f.seq == 7 && f.t_cap_ms == 12345 && f.w == 640 && f.h == 480 && f.n == 1, "header");
    CHECK(fabsf(f.hands[0].p[8].x - hd.p[8].x) < 0.06f && fabsf(f.hands[0].p[8].y - hd.p[8].y) < 0.06f, "tip");
    CHECK(vision_parse("V1 1 2 640 480 0", &f) == 0 && f.n == 0, "empty frame");
    CHECK(vision_parse("V1 1 2 640 480 1 0.9 R 1 2", &f) != 0, "truncated rejected");
    CHECK(vision_parse("X1 1 2 640 480 0", &f) != 0, "bad tag rejected");
}

static void test_features(void)
{
    LampParams p;
    lamp_params_default(&p);
    Hand hd;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);
    features_compute(&hd, 640, 480, &p, &ft);
    CHECK(ft.valid, "valid");
    /* 손목-검지 뿌리 84.4 mm x 2 px/mm 가 가장 김 */
    CHECK(fabsf(ft.palm_px - 168.9f) < 1.5f, "palm_px %.1f", ft.palm_px);
    CHECK(fabsf(ft.palm_ratio - ft.palm_px / 480) < 1e-4f, "palm_ratio");
    CHECK(ft.work_y < 0.5f * (hd.p[4].y + hd.p[8].y), "work point ahead (up) of pinch midpoint");
    CHECK(ft.occlusion == 0.0f, "flat hand not occluding %.2f", ft.occlusion);
    CHECK(ft.in_view == 5, "palm in view %d", ft.in_view);

    /* 집은 손: 엄지 끝을 검지 끝 옆으로. 가운뎃손가락이 작업 지점 원과 겹친다 */
    Hand pinch = hd;
    pinch.p[4].x = hd.p[8].x + 6;  pinch.p[4].y = hd.p[8].y;
    features_compute(&pinch, 640, 480, &p, &ft);
    CHECK(ft.pinch_ratio < p.pinch_on, "pinch ratio %.2f", ft.pinch_ratio);
    CHECK(ft.occlusion == 0.0f, "same depth -> not occluding %.2f", ft.occlusion);
    /* 손바닥 쪽이 카메라에 더 가까우면(손끝을 숙임) 가린 것으로 */
    for (int i = 0; i < 21; i++)
        if (i != 3 && i != 4 && i != 7 && i != 8) pinch.p[i].z = -0.1f;
    features_compute(&pinch, 640, 480, &p, &ft);
    CHECK(ft.occlusion > 0.05f, "closer fingers occlude %.2f", ft.occlusion);

    /* 손목이 화면 밖: 화면 안 크기만 쓰면 손가락 뿌리 폭 x 1.4 */
    make_hand(&hd, 320, 560, 2.0f);
    p.size_inframe_only = 1;
    features_compute(&hd, 640, 480, &p, &ft);
    CHECK(fabsf(ft.palm_px - 2 * 1.4f * 54.0f) < 1.5f, "in-frame size %.1f", ft.palm_px);
    CHECK(ft.in_view == 4, "wrist out -> 4 in view (%d)", ft.in_view);
    p.size_inframe_only = 0;
    features_compute(&hd, 640, 480, &p, &ft);
    CHECK(fabsf(ft.palm_px - 168.9f) < 1.5f, "any size %.1f", ft.palm_px);

    p.target_mode = TARGET_PALM;
    features_compute(&hd, 640, 480, &p, &ft);
    CHECK(ft.work_x == ft.center_x && ft.work_y == ft.center_y, "palm mode targets center");
}

static void test_joints(void)
{
    LampParams p;
    lamp_params_default(&p);
    Joints j;
    joints_init(&j, &p);
    joints_set_goal(&j, &p, J_ARM, 200);
    CHECK(j.goal[J_ARM] == p.max[J_ARM], "goal clamped");
    double prev = j.cmd[J_ARM], maxstep = 0;
    for (int k = 0; k < 500; k++) {
        joints_step(&j, &p, 0.02, k * 20);
        double s = fabs(j.cmd[J_ARM] - prev);
        if (s > maxstep) maxstep = s;
        prev = j.cmd[J_ARM];
    }
    CHECK(fabs(j.cmd[J_ARM] - p.max[J_ARM]) < 1e-6, "reached %.2f", j.cmd[J_ARM]);
    CHECK(maxstep <= p.vmax[J_ARM] * 0.02 + 1e-9, "speed limit %.3f", maxstep);
    double q[LAMP_NJ];
    joints_init(&j, &p);
    joints_set_goal(&j, &p, J_ARM, 150);
    for (int k = 0; k < 20; k++) joints_step(&j, &p, 0.02, k * 20);
    joints_at(&j, 100, q);                     /* 6번째 주기(t=100) 명령 */
    /* 가속 120 도/s^2: 6주기 뒤 90 + 120*0.02^2*(1+2+...+6) = 91.008 */
    CHECK(fabs(q[J_ARM] - 91.008) < 1e-6, "history lookup %.3f", q[J_ARM]);
    joints_at(&j, 10000, q);
    CHECK(q[J_ARM] == j.cmd[J_ARM], "future -> latest");
}

static void test_control(void)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;
    static LampCtrl c;
    LampOutput o;
    VisionFrame f;
    Hand hd;
    int64_t t = 0;
    long seq = 0;

    lamp_init(&c, &p, 0);
    lamp_step(&c, 20, 0.02, &o);
    CHECK(o.state == ST_SAFE, "no frames -> SAFE (%s)", lamp_state_name(o.state));

    /* 작업 지점이 화면 오른쪽(+x)에 오도록 손을 놓으면 헤드 요가 + 쪽으로 */
    make_hand(&hd, 420, 420, 1.0f);
    for (int k = 1; k <= 50; k++) {
        t = k * 20;
        if (k % 2 == 0) { frame_with(&f, ++seq, t - 40, &hd); lamp_on_frame(&c, &f, t); }
        lamp_step(&c, t, 0.02, &o);
    }
    CHECK(o.state == ST_TRACK, "hand -> TRACK (%s)", lamp_state_name(o.state));
    CHECK(o.cmd[J_HYAW] > 92, "yaw toward +x target (%.1f)", o.cmd[J_HYAW]);
    CHECK(o.led == (int)p.led_on, "led on");

    /* 손이 사라짐 -> HOLD -> t_lost 뒤 IDLE */
    for (int k = 51; k <= 60; k++) {
        t = k * 20;
        frame_with(&f, ++seq, t - 40, NULL); lamp_on_frame(&c, &f, t);
        lamp_step(&c, t, 0.02, &o);
    }
    CHECK(o.state == ST_HOLD, "lost -> HOLD (%s)", lamp_state_name(o.state));
    for (int k = 61; k <= 61 + (int)(p.t_lost_ms / 20) + 2; k++) {
        t = k * 20;
        frame_with(&f, ++seq, t - 40, NULL); lamp_on_frame(&c, &f, t);
        lamp_step(&c, t, 0.02, &o);
    }
    CHECK(o.state == ST_IDLE, "after t_lost -> IDLE (%s)", lamp_state_name(o.state));

    /* 인식이 끊김 -> SAFE, 그 자리에 멈춤 */
    double before = o.cmd[J_HYAW];
    t += (int64_t)p.t_stale_ms + 40;
    lamp_step(&c, t, 0.02, &o);
    CHECK(o.state == ST_SAFE, "stale -> SAFE (%s)", lamp_state_name(o.state));
    CHECK(fabs(o.cmd[J_HYAW] - before) < 1.0, "SAFE holds");

    /* 종료 복귀: 인식이 없어도 홈까지 */
    lamp_go_home(&c);
    for (int k = 0; k < 300; k++) { t += 20; lamp_step(&c, t, 0.02, &o); }
    for (int i = 0; i < LAMP_NJ; i++)
        CHECK(fabs(o.cmd[i] - p.home[i]) < 0.05, "home joint %d %.2f", i, o.cmd[i]);

    /* 핀치 필요: 편 손은 추적 안 함, 집으면 추적 */
    p.require_pinch = 1;
    lamp_init(&c, &p, 0);
    make_hand(&hd, 320, 420, 1.0f);
    for (int k = 1; k <= 10; k++) {
        t = k * 20; frame_with(&f, k, t, &hd); lamp_on_frame(&c, &f, t); lamp_step(&c, t, 0.02, &o);
    }
    CHECK(o.state == ST_IDLE, "open hand, pinch required -> IDLE (%s)", lamp_state_name(o.state));
    hd.p[4].x = hd.p[8].x + 3;  hd.p[4].y = hd.p[8].y;
    for (int k = 11; k <= 20; k++) {
        t = k * 20; frame_with(&f, k, t, &hd); lamp_on_frame(&c, &f, t); lamp_step(&c, t, 0.02, &o);
    }
    CHECK(o.state == ST_TRACK, "pinch -> TRACK (%s)", lamp_state_name(o.state));
}

/* 손바닥이 갑자기 작아지면(가까이서 잘못 잡음) 팔이 다가가지 않는다. 천천히 작아지면 다가간다. */
static double arm_after(double shrink_ratio, double t_shrink_s)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.arm_up_sign = -1;  p.shrink_ratio = shrink_ratio;
    p.pit_relief_deg = 999;  p.k_off = 0;  p.behind_deg = 999;  p.occ_trigger = 999;   /* 거리 동작만 본다 */
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    Hand hd;
    VisionFrame f;
    double arm0 = 0;
    for (int k = 0; k < 50 * 9; k++) {                 /* 50 Hz, 9 s: 큰 손 2 s -> 작아짐 -> 작은 손 */
        double t = k * 0.02, s;
        if (t < 2.0) s = 3.6;                          /* palm 약 0.63 */
        else if (t < 2.0 + t_shrink_s) s = 3.6 - (3.6 - 1.3) * (t - 2.0) / t_shrink_s;
        else s = 1.3;                                  /* palm 약 0.23 */
        if (k % 2 == 0) {
            make_hand(&hd, 320, (float)(240 + 60 * s), (float)s);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (k == 50 * 2 + 10) arm0 = o.cmd[J_ARM];
    }
    return o.cmd[J_ARM] - arm0;                        /* + = 숙임(다가감), arm_up_sign -1 */
}

static void test_shrink_lock(void)
{
    double sudden_off = arm_after(0.0, 0.1), sudden_on = arm_after(0.55, 0.1), slow_on = arm_after(0.55, 4.0);
    CHECK(sudden_off > 5, "without lock a sudden small hand pulls the arm in (%.1f)", sudden_off);
    CHECK(fabs(sudden_on) < 1, "lock: sudden small hand does not pull the arm in (%.1f)", sudden_on);
    CHECK(slow_on > 5, "lock: a hand that moves away slowly is still followed (%.1f)", slow_on);
}

/* 옆에서 보기(side_release_deg > 0): 작은 흔들림으로는 안 풀리고, 크게 옮기면 풀리며, 방향은 유지.
 * 간단한 카메라 모델: 손 방향(환산 각도)과 카메라 방향의 차이만큼 영상에서 손이 벗어난다.
 * 실제 몸통 환산 비율은 제어기 값과 일부러 다르게 둔다(kb 0.8 -> 실제 0.65). */
/* 다가가기 완화: 손바닥이 숙인 만큼 커지는(gain_per10, 10도당 배율) 간단한 모델에서 20초 뒤 팔이 얼마나 숙였나 */
static double approach_run(double gain_per10, int check, double max_deg, double *palm_end)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.arm_up_sign = -1;  p.mid_follow_sign = -1;
    p.pit_relief_deg = 999;  p.k_off = 0;  p.behind_deg = 999;  p.occ_trigger = 999;   /* 거리 동작만 본다 */
    if (check) { p.approach_check_deg = 10;  p.approach_min_gain = 1.10;  p.approach_retry_ms = 60000; }
    p.approach_max_deg = max_deg;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    Hand hd;
    VisionFrame f;
    double s = 1.6;
    for (int k = 0; k < 50 * 20; k++) {
        double fwd = c.j.cmd[J_ARM] - p.home[J_ARM];          /* 실물: 각도가 커지면 숙임 */
        s = 1.6 * pow(gain_per10, fwd / 10.0);                 /* palm 약 0.28에서 시작 */
        if (k % 2 == 0) {
            make_hand(&hd, 320, (float)(240 + 60 * s), (float)s);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
    }
    if (palm_end) *palm_end = c.palm_f;
    return o.cmd[J_ARM] - p.home[J_ARM];
}

static void test_approach_relief(void)
{
    double pe_on, pe_off;
    double stuck_off = approach_run(1.0, 0, 0, NULL), stuck_on = approach_run(1.0, 1, 0, NULL);
    double reach_off = approach_run(1.15, 0, 0, &pe_off), reach_on = approach_run(1.15, 1, 0, &pe_on);
    double capped = approach_run(1.0, 0, 30, NULL);
    printf("  approach: unreachable off %.1f on %.1f | reachable off %.1f (palm %.2f) on %.1f (palm %.2f) | max30 %.1f deg\n",
           stuck_off, stuck_on, reach_off, pe_off, reach_on, pe_on, capped);
    CHECK(stuck_off > 50, "%.1f", stuck_off);                       /* 확인 없음: 손이 안 커져도 끝까지 숙임 */
    CHECK(stuck_on < 25, "%.1f", stuck_on);                        /* 확인 있음: 몇 번 시도하고 멈춤 */
    CHECK(pe_on > 0.38, "palm %.2f", pe_on);     /* 닿는 손이면 확인이 있어도 목표 크기까지 다가감 */
    CHECK(capped < 33, "%.1f", capped);                          /* 숙임 한계 */
}

static void test_side_sticky(void)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.occ_trigger = -1;           /* 늘 가려진 것으로 봄 */
    p.k_dist = 0;  p.side_deg = 40;  p.side_release_deg = 20;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);                    /* 조준점이 영상의 어디에 오는지 한 번 재 둔다 */
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x + p.aim_blend * (ft.center_x - ft.work_x) - 320;
    double ay0 = ft.work_y + p.aim_blend * (ft.center_y - ft.work_y) - 400;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    double pref_still = 0, pref_jitter = 1, pref_moved = 1, pref_again = 0;
    for (int k = 0; k < 50 * 20; k++) {
        double t = k * 0.02, hx = 0, hy = 0;           /* 손 방향 (환산 각도, 도) */
        if (t >= 8 && t < 12) hx = 3 * sin(t * 10);     /* 작업 중 흔들림 */
        else if (t >= 12) hx = 35;                      /* 다른 곳으로 크게 옮김 */
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((hx - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((hy - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            make_hand(&hd, (float)(px - ax0), (float)(py - ay0), 2.0f);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (k == 50 * 8 - 1) pref_still = c.yaw_pref;
        if (t >= 8 && t < 12 && c.yaw_pref != pref_still) pref_jitter = c.yaw_pref;
        if (t >= 12 && t < 14 && c.yaw_pref == 0) pref_moved = 0;
        if (k == 50 * 20 - 1) pref_again = c.yaw_pref;
    }
    CHECK(fabs(pref_still) == 40, "still and occluded -> side view %.0f", pref_still);
    CHECK(pref_jitter == 1, "small jitter keeps side view (%.0f)", pref_jitter);
    CHECK(pref_moved == 0, "large move releases side view");
    CHECK(pref_again == pref_still, "same side chosen again (%.0f vs %.0f)", pref_again, pref_still);
}

/* 옆보기(받침이 손에서 40도 비켜 있음) 중 손이 작음: 숙이기만으로는 손에 안 다가감.
 * approach_turn이면 받침을 손 쪽으로 돌리면서 계속 숙여서 목표 크기에 닿아야 한다. */
static void turn_run(int turn, double *palm_end, double *base_mis)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.occ_trigger = 999;  p.behind_deg = 999;  p.pit_relief_deg = 999;
    p.side_release_deg = 999;
    p.approach_check_deg = 10;  p.approach_min_gain = 1.05;  p.approach_retry_ms = 60000;  p.approach_turn = turn;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x + p.aim_blend * (ft.center_x - ft.work_x) - 320;
    double ay0 = ft.work_y + p.aim_blend * (ft.center_y - ft.work_y) - 400;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    for (int k = 0; k < 50 * 25; k++) {
        if (k == 50) c.yaw_pref = 40;                     /* 옆보기 중이라고 둔다 */
        double mis = 0.65 * (o.cmd[J_BASE] - 90);         /* 받침이 손에서 비켜 있는 정도 (환산 도) */
        double fwd = -(o.cmd[J_ARM] - 90);                /* 숙인 각도 (arm_up_sign +1) */
        double al = (cos(mis * 3.14159265358979 / 180) - 0.8) / 0.2;
        if (al < 0) al = 0;
        double sc = 1.6 * pow(1.15, al * fwd / 10.0);      /* 정면이면 10도당 1.15배, 40도 비켜 있으면 안 커짐 */
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((0 - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((0 - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            make_hand(&hd, (float)(px - ax0 * sc / 2.0), (float)(py - ay0 * sc / 2.0), (float)sc);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        *base_mis = mis;
    }
    *palm_end = c.palm_f;
}

static void test_approach_turn(void)
{
    double pal0, mis0, pal1, mis1;
    turn_run(0, &pal0, &mis0);
    turn_run(1, &pal1, &mis1);
    printf("  approach_turn: off palm %.2f base off %.0f | on palm %.2f base off %.0f\n", pal0, mis0, pal1, mis1);
    CHECK(pal0 < 0.36, "without turn the hand stays small (%.2f)", pal0);
    CHECK(fabs(mis1) < 12, "with turn the base faces the hand (%.1f)", mis1);
    CHECK(pal1 > 0.40, "with turn the lamp reaches the target size (%.2f)", pal1);
}

/* 평소 옆에서 비추기: 손을 가리지 않아도 side_default_deg만큼 옆으로, 방향은 손 모양으로.
 * 손을 좌우로 뒤집은 모양이면 반대쪽, 가림이면 side_deg까지, 크게 옮기면 다시 기본값으로. */
static double side_default_run_s(int mirror, int occluded_after_s, double *pref_end, double side_sign);
static double side_default_run(int mirror, int occluded_after_s, double *pref_end)
{
    return side_default_run_s(mirror, occluded_after_s, pref_end, 1.0);
}

static double side_default_run_s(int mirror, int occluded_after_s, double *pref_end, double side_sign)
{
    LampParams p;
    lamp_params_default(&p);
    p.side_sign = side_sign;
    p.require_pinch = 0;  p.k_dist = 0;  p.side_deg = 40;  p.side_release_deg = 20;  p.side_default_deg = 20;
    p.occ_trigger = 999;  p.behind_deg = 999;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    Hand hd;
    VisionFrame f;
    double pref_early = 0;
    for (int k = 0; k < 50 * 12; k++) {
        if (occluded_after_s && k == 50 * occluded_after_s) c.p.occ_trigger = -1;   /* 이때부터 늘 가려짐 */
        if (k % 2 == 0) {
            make_hand(&hd, 320, 400, 2.0f);
            if (mirror) for (int i = 0; i < LAMP_NLM; i++) hd.p[i].x = 640 - hd.p[i].x;
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (k == 50 * 2) pref_early = c.yaw_pref;
    }
    *pref_end = c.yaw_pref;
    return pref_early;
}

static void test_side_default(void)
{
    double end_a, end_b, end_c;
    double a = side_default_run(0, 0, &end_a), b = side_default_run(1, 0, &end_b), cc = side_default_run(0, 4, &end_c);
    printf("  side_default: hand %.0f/%.0f, mirrored hand %.0f/%.0f, occluded later %.0f -> %.0f\n", a, end_a, b, end_b, cc, end_c);
    CHECK(fabs(a) == 20 && end_a == a, "default side view %.0f -> %.0f", a, end_a);
    CHECK(b == -a && end_b == b, "mirrored hand -> other side (%.0f vs %.0f)", b, a);
    CHECK(fabs(end_c) == 40 && end_c * a > 0, "occlusion raises it to side_deg on the same side (%.0f)", end_c);
    double end_f, ff = side_default_run_s(0, 4, &end_f, -1.0);
    CHECK(ff == -a && end_f == -end_c, "side_sign -1 flips both the default and the occlusion side (%.0f, %.0f)", ff, end_f);
}

/* ---------- 비추는 위치 (light_mode) ----------
 * 손을 영상에서 rot도 돌려 놓고, 손 벡터가 책상 쪽으로 th_desk도 숙여졌다고 둔다.
 * 카메라에서 보이는 손 기울기는 카메라가 움직이면 바뀐다: tilt = th_desk - t.v (t: 카메라 기울기).
 * 카메라는 관절의 환산 각도만큼 돌아간 것으로 본다 (test_side_sticky와 같은 모델). */
static void make_hand_rot(Hand *hd, float cx, float wv, float scale, double rot_deg)
{
    make_hand(hd, cx, wv, scale);
    double a = rot_deg * 3.14159265358979 / 180, ca = cos(a), sa = sin(a);
    for (int i = 0; i < LAMP_NLM; i++) {
        double x = hd->p[i].x - cx, y = hd->p[i].y - wv;
        hd->p[i].x = (float)(cx + ca * x - sa * y);
        hd->p[i].y = (float)(wv + sa * x + ca * y);
    }
}

typedef struct { double pref, inplane, tx, ty, th, vx; int changes; } LightRes;

static LightRes light_run(double th_desk, double rot, double side_sign, double hy, int use_z)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.k_dist = 0;  p.light_mode = 1;  p.side_sign = side_sign;  p.pit_relief_deg = 999;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand_rot(&hd, 320, 400, 2.0f, rot);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x - 320, ay0 = ft.work_y - 400;
    double vx = ft.work_x - ft.center_x, vy = ft.work_y - ft.center_y, vn = hypot(vx, vy);
    vx /= vn;  vy /= vn;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    LightRes r;
    memset(&r, 0, sizeof(r));
    double pref_settled = 0;
    for (int k = 0; k < 50 * 24; k++) {
        double t = k * 0.02, hx = 0;
        if (t >= 16) hx = 2.5 * sin(t * 8);             /* 작업 중 흔들림: 위치를 바꾸면 안 됨 */
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((hx - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((hy - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            make_hand_rot(&hd, (float)(px - ax0), (float)(py - ay0), 2.0f, rot);
            /* 실제 카메라 기울기 t: 받침이 옮긴 만큼(옆, side_sign 방향)과 헤드 피치(앞뒤) */
            double tx = -side_sign * c.look_x, ty = -c.look_y;
            double seen = th_desk - (tx * vx + ty * vy);
            if (use_z) {
                double cxm = 0, cym = 0;
                static const int PP[5] = { 0, 5, 9, 13, 17 };
                for (int i = 0; i < 5; i++) { cxm += hd.p[PP[i]].x / 5;  cym += hd.p[PP[i]].y / 5; }
                for (int i = 0; i < LAMP_NLM; i++) {
                    double along = (hd.p[i].x - cxm) * vx + (hd.p[i].y - cym) * vy;
                    hd.p[i].z = (float)(tan(seen * 3.14159265358979 / 180) * along / 640.0);
                }
            }
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (k == 50 * 16 - 1) pref_settled = c.yaw_pref;
        if (t >= 16 && c.yaw_pref != pref_settled) r.changes++;
    }
    r.pref = pref_settled;
    r.tx = -side_sign * c.look_x;  r.ty = -c.look_y;  r.vx = vx;
    r.th = use_z ? th_desk : 0.0;
    r.inplane = r.tx * vx + r.ty * vy - r.th;           /* 0이면 카메라가 손 벡터에 수직인 평면 위 */
    return r;
}

static void test_light_plane(void)
{
    LightRes a = light_run(25, 90, 1, 0, 1);            /* 손가락이 옆(+x)을 가리키고 25도 숙임 */
    LightRes b = light_run(0, 90, 1, 0, 1);             /* 평평한 손 */
    LightRes cc = light_run(25, -90, 1, 0, 1);          /* 반대쪽을 가리킴 */
    LightRes d = light_run(25, 90, -1, 0, 1);           /* side_sign -1 */
    LightRes e = light_run(25, 90, 1, 0, 0);            /* 깊이 없는 추적기: 평평한 손으로 봄 */
    LightRes g = light_run(0, 30, 1, 12, 1);            /* 카메라가 앞뒤로 기울어 있고 손이 비스듬: 옆으로 옮겨 평면에 */
    printf("  light: tilt25 pref %.0f off %.1f | flat %.0f | other way %.0f | side_sign-1 %.0f | no z %.0f | "
           "slanted pref %.0f off %.1f | changes while jittering %d\n",
           a.pref, a.inplane, b.pref, cc.pref, d.pref, e.pref, g.pref, g.inplane, a.changes + g.changes);
    CHECK(fabs(a.inplane) < 3 && fabs(a.pref) > 15, "tilted hand: camera on the perpendicular plane (off %.1f, pref %.0f)", a.inplane, a.pref);
    CHECK(fabs(b.pref) < 4, "flat hand: camera right above (pref %.1f)", b.pref);
    CHECK(cc.pref * a.pref < 0, "hand pointing the other way -> other side (%.0f vs %.0f)", cc.pref, a.pref);
    CHECK(fabs(d.pref + a.pref) < 4, "side_sign -1 mirrors the side (%.0f vs %.0f)", d.pref, a.pref);
    CHECK(fabs(e.pref) < 4, "no depth: treated as flat (pref %.1f)", e.pref);
    CHECK(fabs(g.inplane) < 3 && fabs(g.pref) > 2, "slanted hand, forward-tilted camera: base moves it onto the plane (off %.1f)", g.inplane);
    CHECK(a.changes == 0 && g.changes == 0, "small jitter does not move the base target (%d, %d)", a.changes, g.changes);
}

/* ---------- 가림 최소 찾기 (light_mode 2) ----------
 * 새끼손가락을 작업 지점 위를 지나는 막대(카메라에 더 가까움)로 둔다. 받침이 옆으로 가면(P = 받침 - 90)
 * 가까운 손가락이 작업 지점보다 많이 밀린다(시차). good 쪽으로 가야만 가림이 풀리고, 반대쪽은 계속 가린다.
 * side_sign을 바꿔 첫 방향을 틀리게 해도 재 보고 돌아서 찾아야 한다. */
typedef struct { double pref, P, occ0, occ_end; int moves; } SeekRes;

static SeekRes seek_run(double side_sign, double good)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.k_dist = 0;  p.light_mode = 2;  p.side_sign = side_sign;  p.pit_relief_deg = 999;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x - 320, ay0 = ft.work_y - 400, palm = ft.palm_px;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    SeekRes r;
    memset(&r, 0, sizeof(r));
    double occ_sum = 0, last_pref = 0;
    int occ_n = 0;
    for (int k = 0; k < 50 * 40; k++) {
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((0 - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((0 - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            make_hand(&hd, (float)(px - ax0), (float)(py - ay0), 2.0f);
            double P = o.cmd[J_BASE] - 90;
            double d = good * (P - 3.0);                       /* good 쪽으로 갈수록 +, 반대쪽은 가린 채 */
            double off = d > 0 ? 4.0 * d : 0.0;
            double wx = px, wy = py;
            for (int i = 18; i <= 20; i++) {
                hd.p[i].x = (float)(wx - off);
                hd.p[i].y = (float)(wy + (i - 19) * 0.6 * palm);
                hd.p[i].z = (float)(-0.3 * palm / 640.0);
            }
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
            if (k == 100) r.occ0 = c.feat.occlusion;
            if (k >= 50 * 36) { occ_sum += c.feat.occlusion;  occ_n++; }
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (c.yaw_pref != last_pref) { r.moves++;  last_pref = c.yaw_pref; }
    }
    r.pref = c.yaw_pref;  r.P = o.cmd[J_BASE] - 90;
    r.occ_end = occ_n ? occ_sum / occ_n : 1;
    return r;
}

static void test_light_seek(void)
{
    SeekRes a = seek_run(1, 1), b = seek_run(-1, 1), cc = seek_run(1, -1);
    printf("  seek: good+ side+1 occ %.2f->%.2f base %+.0f (%d moves) | side-1 occ %.2f->%.2f base %+.0f (%d) | good- occ %.2f->%.2f base %+.0f (%d)\n",
           a.occ0, a.occ_end, a.P, a.moves, b.occ0, b.occ_end, b.P, b.moves, cc.occ0, cc.occ_end, cc.P, cc.moves);
    CHECK(a.occ0 > 0.15 && b.occ0 > 0.15 && cc.occ0 > 0.15, "starts occluded (%.2f %.2f %.2f)", a.occ0, b.occ0, cc.occ0);
    CHECK(a.occ_end < 0.05 && a.P > 10, "finds the unoccluded side (occ %.2f, base %+.0f)", a.occ_end, a.P);
    CHECK(b.occ_end < 0.05 && b.P > 10, "first guess the other way: turns around and still finds it (occ %.2f, base %+.0f)", b.occ_end, b.P);
    CHECK(cc.occ_end < 0.05 && cc.P < -10, "unoccluded side on the left: finds it (occ %.2f, base %+.0f)", cc.occ_end, cc.P);
    CHECK(a.moves < 8 && b.moves < 10 && cc.moves < 10, "settles, no endless hunting (%d %d %d)", a.moves, b.moves, cc.moves);
}

/* ---------- 작업 영역 덮임 (light_mode 4) ----------
 * 새끼손가락(18-20)을 작업 영역 위를 지나는 세로 막대로 둔다. 손은 작업 영역보다 카메라에 가까워서
 * 카메라가 옆으로 가면 막대가 작업 영역보다 많이 밀린다(시차): 막대 위치 = b0 - 3 x side_true x P (P = 받침 - 90).
 * (이 모형에서 받침 +는 카메라를 화면 왼쪽(side_true 1)으로 옮긴다. 제어기의 추정과 같은 방향)
 * side_true가 제어기의 추정(side_sign)과 반대여도 한 번 옮겨 보고 부호를 배워 찾아야 한다. */
typedef struct { double c0, c1, P, sign; int moves; } CovRes;

static CovRes cover_run(double side_param, double side_true, double b0)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.k_dist = 0;  p.light_mode = 4;  p.side_sign = side_param;  p.pit_relief_deg = 999;
    p.light_max_deg = 40;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x - 320, ay0 = ft.work_y - 400, palm = ft.palm_px;
    double cx0 = ft.cover_x - 320, cy0 = ft.cover_y - 400;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    CovRes r;
    memset(&r, 0, sizeof(r));
    r.c0 = -1;
    double last = 0, sum = 0;
    int n = 0;
    for (int k = 0; k < 50 * 40; k++) {
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((0 - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((0 - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            double hx = px - ax0, hy = py - ay0;
            make_hand(&hd, (float)hx, (float)hy, 2.0f);
            double P = o.cmd[J_BASE] - 90;
            double bx = hx + cx0 + b0 * palm - 3.0 * side_true * P;
            for (int i = 18; i <= 20; i++) {          /* 18이 아래: 17-18 뼈가 작업 영역 밑으로 지나게 */
                hd.p[i].x = (float)bx;
                hd.p[i].y = (float)(hy + cy0 + (19 - i) * 0.6 * palm);
            }
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
            if (k == 60) r.c0 = c.feat.cover;
            if (k >= 50 * 36) { sum += c.feat.cover;  n++; }
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (c.yaw_pref != last) { r.moves++;  last = c.yaw_pref; }
    }
    r.c1 = n ? sum / n : 1;  r.P = o.cmd[J_BASE] - 90;  r.sign = c.cv_sign;
    return r;
}

static void test_light_cover(void)
{
    CovRes a = cover_run(1, 1, 0.1), b = cover_run(1, -1, 0.1), m = cover_run(1, 1, -0.1), w = cover_run(-1, 1, -0.1);
    CovRes x = cover_run(1, 0, 0.0);   /* 옮겨도 안 풀리는 덮임 (시차 없음) */
    printf("  cover: right guess %.2f->%.2f base %+.0f (%d moves) | wrong guess %.2f->%.2f base %+.0f sign %+.0f (%d) |"
           " other side %.2f->%.2f base %+.0f (%d) | other side wrong guess %.2f->%.2f (%d)\n",
           a.c0, a.c1, a.P, a.moves, b.c0, b.c1, b.P, b.sign, b.moves, m.c0, m.c1, m.P, m.moves, w.c0, w.c1, w.moves);
    CHECK(a.c0 > 0.05 && b.c0 > 0.05 && m.c0 > 0.05, "starts covered (%.2f %.2f %.2f)", a.c0, b.c0, m.c0);
    CHECK(a.c1 < 0.03 && m.c1 < 0.03, "uncovers the work area (%.2f %.2f)", a.c1, m.c1);
    CHECK(b.c1 < 0.03 && w.c1 < 0.03, "wrong first guess: learns the sign and still uncovers (%.2f %.2f)", b.c1, w.c1);
    CHECK(a.moves <= 2 && m.moves <= 2, "right guess: one or two moves (%d %d)", a.moves, m.moves);
    CHECK(fabs(a.P) >= 10, "moves visibly (base %+.0f)", a.P);
    CHECK(b.moves <= 4 && w.moves <= 4, "wrong guess: settles (%d %d)", b.moves, w.moves);
    printf("  cover that cannot be cleared: %.2f->%.2f, %d moves in 40 s\n", x.c0, x.c1, x.moves);
    CHECK(x.c0 > 0.2 && x.moves <= 4, "heavy cover that cannot be cleared: tries, then stays (%d moves)", x.moves);
}

/* 기본 자리: 작업 지점 쪽에서 비춤. 덮이지 않으면 그 자리에 머물고 흔들리지 않는다. 손을 좌우로 뒤집으면 반대쪽. */
static double side4_run(int mirror, double side_sign, int *moves)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.k_dist = 0;  p.light_mode = 4;  p.side_sign = side_sign;  p.side_default_deg = 25;  p.pit_relief_deg = 999;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand(&hd, 320, 400, 2.0f);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x - 320, ay0 = ft.work_y - 400;
    if (mirror) ax0 = -ax0;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180), last = 0;
    *moves = 0;
    for (int k = 0; k < 50 * 20; k++) {
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((0 - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((0 - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            double hx = px - ax0, hy = py - ay0;
            make_hand(&hd, (float)hx, (float)hy, 2.0f);
            if (mirror) for (int i = 0; i < LAMP_NLM; i++) hd.p[i].x = (float)(2 * hx - hd.p[i].x);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (c.yaw_pref != last) { (*moves)++;  last = c.yaw_pref; }
    }
    return o.cmd[J_BASE] - 90;
}

static void test_light_side4(void)
{
    int m1, m2, m3;
    double a = side4_run(0, 1, &m1), b = side4_run(1, 1, &m2), s = side4_run(0, -1, &m3);
    printf("  side default: work point right base %+.0f (%d) | mirrored hand %+.0f (%d) | side_sign -1 %+.0f (%d)\n", a, m1, b, m2, s, m3);
    CHECK(fabs(a) > 15 && fabs(b) > 15 && a * b < 0, "lights from the work-point side, flips with the hand (%+.0f, %+.0f)", a, b);
    CHECK(a * s < 0, "side_sign flips it (%+.0f, %+.0f)", a, s);
    CHECK(m1 == 1 && m2 == 1 && m3 == 1, "one move, then stays (%d %d %d)", m1, m2, m3);
}

/* ---------- 안전: 시작 홈, 모터 안 따라옴 ---------- */
static void test_safety_start_stall(void)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.start_home_ms = 2000;  p.stall_ms = 1500;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    Hand hd;
    VisionFrame f;
    make_hand(&hd, 520, 300, 2.0f);              /* 화면 오른쪽: 따라오면 가운데로 와야 함 */
    int st_at_1s = -1, fault_ms = -1;
    for (int k = 0; k < 50 * 8; k++) {
        if (k % 2 == 0) { frame_with(&f, k, k * 20, &hd);  lamp_on_frame(&c, &f, k * 20); }   /* 화면은 그대로 (모터가 안 움직임) */
        lamp_step(&c, k * 20, 0.02, &o);
        if (k == 50) st_at_1s = o.state;
        if (fault_ms < 0 && o.state == ST_FAULT) fault_ms = k * 20;
    }
    printf("  safety: state at 1 s %s (cmds %.0f %.0f %.0f %.0f) | motors not following -> FAULT at %d ms\n",
           lamp_state_name(st_at_1s), o.cmd[0], o.cmd[1], o.cmd[2], o.cmd[3], fault_ms);
    CHECK(st_at_1s == ST_IDLE, "start: stays at home before start_home_ms (%s)", lamp_state_name(st_at_1s));
    CHECK(fault_ms > 2000 && fault_ms < 6000, "image does not follow commands: FAULT (%d ms)", fault_ms);
}

/* ---------- 5-17 일직선 찾기 (light_mode 3) ----------
 * 받침 P(= 받침 - 90)에서 손이 가로로 |sin(P - e)| 배로 보인다고 둔다: P = e에서 검지 뿌리와 새끼 뿌리가 겹침.
 * (make_hand는 손가락이 위, 5-17이 가로라 가로로 줄이면 5-17만 짧아지고 손바닥 길이 0-9는 그대로) */
typedef struct { double P, r0, r1; int moves; } Seek3Res;

static Seek3Res seek3_run(double e, double side_sign, double rot, double lb)
{
    LampParams p;
    lamp_params_default(&p);
    p.require_pinch = 0;  p.k_dist = 0;  p.light_mode = 3;  p.side_sign = side_sign;  p.pit_relief_deg = 999;
    p.target_mode = TARGET_PALM;  p.line_b = lb;
    LampCtrl c;
    lamp_init(&c, &p, 0);
    LampOutput o;
    memset(&o, 0, sizeof(o));
    for (int i = 0; i < LAMP_NJ; i++) o.cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    HandFeat ft;
    make_hand_rot(&hd, 320, 400, 2.0f, rot);
    features_compute(&hd, 640, 480, &p, &ft);
    double ax0 = ft.work_x - 320, ay0 = ft.work_y - 400;
    double fpx = 240.0 / tan(p.fovy_deg / 2 * 3.14159265358979 / 180);
    Seek3Res r;
    memset(&r, 0, sizeof(r));
    r.r0 = -1;
    double last = 0;
    for (int k = 0; k < 50 * 45; k++) {
        double cy = (o.cmd[J_HYAW] - 90) + 0.65 * (o.cmd[J_BASE] - 90);
        double cp = (o.cmd[J_HPIT] - 90) + 1.0 * (o.cmd[J_ARM] - 90);
        double px = 320 + fpx * tan((0 - cy) * 3.14159265358979 / 180);
        double py = 240 + fpx * tan((0 - cp) * 3.14159265358979 / 180);
        if (k % 2 == 0) {
            make_hand_rot(&hd, (float)(px - ax0), (float)(py - ay0), 2.0f, rot);
            double P = o.cmd[J_BASE] - 90;
            double sq = 0.03 + fabs(sin((P - e) * 3.14159265358979 / 180));
            for (int i = 0; i < LAMP_NLM; i++) hd.p[i].x = (float)(px + (hd.p[i].x - px) * sq);
            frame_with(&f, k, k * 20, &hd);
            lamp_on_frame(&c, &f, k * 20);
            features_compute(&hd, 640, 480, &p, &ft);
            if (r.r0 < 0) r.r0 = ft.line_ratio;
            r.r1 = ft.line_ratio;
        }
        lamp_step(&c, k * 20, 0.02, &o);
        if (c.yaw_pref != last) { r.moves++;  last = c.yaw_pref; }
    }
    r.P = o.cmd[J_BASE] - 90;
    return r;
}

static void test_light_line(void)
{
    Seek3Res a = seek3_run(20, 1, 0, 17), b = seek3_run(20, -1, 0, 17), m = seek3_run(-30, 1, 0, 17), z = seek3_run(3, 1, 0, 17);
    Seek3Res v = seek3_run(20, 1, 80, 17), n9 = seek3_run(20, 1, 0, 9);   /* 손가락이 화면 옆을 가리킴: 5-17이 위아래로 벌어짐 -> 받침으로 못 고침 */
    printf("  line: e+20 base %+.0f ratio %.2f->%.2f (%d moves) | first guess other way %+.0f (%d) | e-30 %+.0f %.2f->%.2f (%d) | already lined up %+.0f (%d) | 5-17 up-down ratio %.2f (%d)\n",
           a.P, a.r0, a.r1, a.moves, b.P, b.moves, m.P, m.r0, m.r1, m.moves, z.P, z.moves, v.r0, v.moves);
    CHECK(fabs(a.P - 20) < 6 && fabs(b.P - 20) < 6, "goes to where 5 and 17 line up (%+.0f, %+.0f)", a.P, b.P);
    CHECK(fabs(m.P + 30) < 6, "other side (%+.0f)", m.P);
    CHECK(a.r1 < 0.2 && m.r1 < 0.2, "ratio becomes small (%.2f, %.2f)", a.r1, m.r1);
    CHECK(z.moves == 0, "already lined up: does not move (%d)", z.moves);
    CHECK(v.moves == 0, "5-17 apart only up-down: base cannot help, does not move (%d)", v.moves);
    printf("  line 5-9: base %+.0f ratio %.2f->%.2f (%d moves)\n", n9.P, n9.r0, n9.r1, n9.moves);
    CHECK(fabs(n9.P - 20) < 6 && n9.moves < 8, "5-9 line-up too (%+.0f, %d)", n9.P, n9.moves);
    CHECK(a.moves < 8 && b.moves < 10 && m.moves < 8, "settles (%d %d %d)", a.moves, b.moves, m.moves);
}

/* ---------- 방향 부호 보정 ----------
 * 관절 +1도에 손바닥 중심이 (kx, ky) px 밀리고, 팔 +1도에 손이 exp(g)배 되는 가짜 램프 */
typedef struct { double kx[LAMP_NJ], ky[LAMP_NJ], g; } FakeLamp;

static Calib calib_run(const FakeLamp *m, int show_hand)
{
    LampParams p;
    lamp_params_default(&p);
    static Calib K;
    calib_init(&K, &p, 0);
    double cmd[LAMP_NJ];
    for (int i = 0; i < LAMP_NJ; i++) cmd[i] = p.home[i];
    Hand hd;
    VisionFrame f;
    for (int k = 0; k < 50 * 60 && !K.done && !K.failed; k++) {
        if (k % 2 == 0 && show_hand) {
            double x = 320, y = 400, sc = 2.0 * exp(m->g * (cmd[J_ARM] - p.home[J_ARM]));
            for (int i = 0; i < LAMP_NJ; i++) { x += m->kx[i] * (cmd[i] - p.home[i]);  y += m->ky[i] * (cmd[i] - p.home[i]); }
            x += 1.5 * sin(k * 0.7);                     /* 손 떨림 */
            make_hand(&hd, (float)x, (float)y, (float)sc);
            frame_with(&f, k, k * 20, &hd);
            calib_on_frame(&K, &p, &f, k * 20);
        }
        calib_step(&K, &p, k * 20, 0.02, cmd);
    }
    return K;
}

static void test_calib(void)
{
    FakeLamp A = { { -4, 6, 0, -8 }, { 0, 6, -8, 0 }, 0.01 };     /* 받침, 팔, 헤드 기울기, 헤드 회전 */
    FakeLamp B = { { 4, 6, 0, 8 }, { 0, -6, -8, 0 }, -0.01 };
    Calib a = calib_run(&A, 1), b = calib_run(&B, 1), n = calib_run(&A, 0);
    printf("  calib A: yaw %+.0f pitch %+.0f base %+.0f mid %+.0f arm_up %+.0f kb %.2f ka %.2f | B: yaw %+.0f base %+.0f mid %+.0f arm_up %+.0f | no hand: %s\n",
           calib_result(&a, "yaw_sign"), calib_result(&a, "pitch_sign"), calib_result(&a, "base_follow_sign"),
           calib_result(&a, "mid_follow_sign"), calib_result(&a, "arm_up_sign"), calib_result(&a, "kb"), calib_result(&a, "ka"),
           calib_result(&b, "yaw_sign"), calib_result(&b, "base_follow_sign"), calib_result(&b, "mid_follow_sign"),
           calib_result(&b, "arm_up_sign"), n.msg);
    CHECK(a.done && calib_result(&a, "yaw_sign") == 1 && calib_result(&a, "pitch_sign") == 1, "calib A head signs");
    CHECK(calib_result(&a, "base_follow_sign") == 1 && calib_result(&a, "mid_follow_sign") == -1, "calib A body signs");
    CHECK(calib_result(&a, "arm_up_sign") == -1, "calib A: hand grows when the arm angle grows -> arm_up_sign -1");
    CHECK(fabs(calib_result(&a, "kb") - 0.5) < 0.15 && fabs(calib_result(&a, "ka") - 0.75) < 0.25, "calib A ratios kb %.2f ka %.2f",
          calib_result(&a, "kb"), calib_result(&a, "ka"));
    CHECK(b.done && calib_result(&b, "yaw_sign") == -1 && calib_result(&b, "base_follow_sign") == 1
          && calib_result(&b, "mid_follow_sign") == 1 && calib_result(&b, "arm_up_sign") == 1, "calib B signs");
    CHECK(n.failed && !n.done, "no hand -> calibration fails (%s)", n.msg);
}

static void test_params(void)
{
    LampParams p;
    lamp_params_default(&p);
    CHECK(lamp_param_set(&p, "p_lo", 0.33) == 0 && fabs(p.p_lo - 0.33) < 1e-12, "scalar param %.17g", p.p_lo);
    CHECK(lamp_param_set(&p, "min1", 40) == 0 && p.min[1] == 40, "array param");
    CHECK(lamp_param_set(&p, "nope", 1) != 0, "unknown rejected");
    CHECK(lamp_param_set(&p, "min4", 1) != 0, "index out of range rejected");
    /* YunJJ 제한값 */
    CHECK(p.min[0] == 10 && p.max[0] == 170 && p.min[3] == 30 && p.max[3] == 150, "limits");
}

int main(void)
{
    test_parse();
    test_features();
    test_joints();
    test_control();
    test_shrink_lock();
    test_side_sticky();
    test_approach_relief();
    test_approach_turn();
    test_side_default();
    test_light_plane();
    test_light_seek();
    test_light_line();
    test_light_cover();
    test_light_side4();
    test_safety_start_stall();
    test_calib();
    test_params();
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
