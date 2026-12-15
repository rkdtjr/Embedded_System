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
    test_params();
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
