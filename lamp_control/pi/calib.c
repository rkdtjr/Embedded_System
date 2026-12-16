/*
 * calib.c - 방향 부호 보정
 *
 * 손을 책상에 가만히 두고 실행하면 관절을 하나씩 조금 움직였다가 돌아오며, 화면 속 손바닥 중심이
 * 어느 쪽으로 밀리는지 잰다. 그 방향으로 제어기의 부호를 정한다. 관절 순서: 헤드 회전, 헤드 기울기, 받침, 팔.
 *
 *   헤드 회전 +1도에 손이 화면 x로 ax만큼 밀리면    yaw_sign         = -sgn(ax)   (조준이 손을 따라가는 방향)
 *   헤드 기울기 +1도에 손이 y로 ay만큼 밀리면       pitch_sign       = -sgn(ay)
 *   받침 +1도의 x 이동이 헤드 회전과 같은 쪽이면    base_follow_sign = +1, kb = 크기 비율
 *   팔 +1도의 y 이동이 헤드 기울기와 같은 쪽이면    mid_follow_sign  = +1, ka = 크기 비율
 *   팔 +1도에 손바닥이 작아지면 (멀어지면)          arm_up_sign      = +1
 *
 * 손이 움직여서 생기는 오차를 줄이려고, 움직인 뒤 값을 움직이기 전과 돌아온 뒤의 평균과 비교한다.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "lamp.h"

#define DEG (180.0 / 3.14159265358979323846)

enum { K_WAIT = 0, K_REF0, K_MOVE, K_MEAS, K_BACK, K_REF1, K_DONE };
static const int ORDER[LAMP_NJ] = { J_HYAW, J_HPIT, J_BASE, J_ARM };
static const char *JNAME[LAMP_NJ] = { "받침", "팔", "헤드 기울기", "헤드 회전" };

#define SETTLE_MS  1000    /* 도착 뒤 서보 지연과 흔들림이 가라앉을 때까지 */
#define MEAS_MS     700
#define LOST_MS    1500

static double sgn(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

void calib_init(Calib *k, const LampParams *p, int64_t now_ms)
{
    memset(k, 0, sizeof(*k));
    joints_init(&k->j, p);
    k->step[J_HYAW] = 6.0;
    k->step[J_HPIT] = 6.0;
    k->step[J_BASE] = 8.0;
    k->step[J_ARM]  = 8.0 * (p->arm_up_sign >= 0 ? 1.0 : -1.0);   /* 지금 설정으로 "위"쪽: 손에서 멀어지게 */
    k->t0 = now_ms;
    k->stage = K_WAIT;
}

void calib_on_frame(Calib *k, const LampParams *p, const VisionFrame *f, int64_t now_ms)
{
    int best = -1;
    for (int i = 0; i < f->n; i++)
        if (f->hands[i].score >= p->min_score && (best < 0 || f->hands[i].score > f->hands[best].score)) best = i;
    if (best < 0) return;
    HandFeat ft;
    features_compute(&f->hands[best], f->w, f->h, p, &ft);
    if (!ft.valid || ft.palm_px < 1.0f) return;
    if (!k->fpx) k->fpx = (f->h / 2.0) / tan(p->fovy_deg / 2.0 / DEG);
    if (now_ms - k->hand_ms > LOST_MS / 3) k->seen_since = now_ms;   /* 끊겼다가 다시 보임 */
    k->hand_ms = now_ms;
    k->cx = ft.center_x;  k->cy = ft.center_y;  k->cp = log(ft.palm_px);
    if (k->stage == K_REF0 || k->stage == K_MEAS || k->stage == K_REF1) {
        k->sx += k->cx;  k->sy += k->cy;  k->sp += k->cp;  k->n++;
    }
}

static int at_goal(const Calib *k)
{
    for (int i = 0; i < LAMP_NJ; i++)
        if (fabs(k->j.cmd[i] - k->j.goal[i]) > 0.05 || fabs(k->j.vel[i]) > 0.5) return 0;
    return 1;
}

static void begin_meas(Calib *k, int stage, int64_t now)
{
    k->stage = stage;  k->t0 = now;
    k->sx = k->sy = k->sp = 0;  k->n = 0;
}

static void fail(Calib *k, const char *m)
{
    k->failed = 1;  k->stage = K_DONE;
    snprintf(k->msg, sizeof(k->msg), "%s", m);
}

void calib_step(Calib *k, const LampParams *p, int64_t now, double dt, double cmd[LAMP_NJ])
{
    int lost = k->hand_ms == 0 || now - k->hand_ms > LOST_MS;
    switch (k->stage) {
    case K_WAIT:                                  /* 손이 1초 넘게 계속 보이면 시작 */
        if (!lost && now - k->seen_since > 1000) begin_meas(k, K_REF0, now);
        else if (now - k->t0 > 30000) fail(k, "30초 동안 손을 못 찾음");
        break;
    case K_REF0: case K_MEAS: case K_REF1:
        if (lost) { fail(k, "측정 중 손을 놓침 (손을 화면 가운데에 가만히 두세요)"); break; }
        if (now - k->t0 >= MEAS_MS) {
            if (k->n < 5) { fail(k, "측정 프레임이 너무 적음"); break; }
            double mx = k->sx / k->n, my = k->sy / k->n, mp = k->sp / k->n;
            int ji = ORDER[k->ji];
            if (k->stage == K_REF0) {
                k->ref_x = mx;  k->ref_y = my;  k->ref_p = mp;
                joints_set_goal(&k->j, p, ji, p->home[ji] + k->step[ji]);
                k->stage = K_MOVE;  k->t0 = now;
            } else if (k->stage == K_MEAS) {
                k->mov_x = mx;  k->mov_y = my;  k->mov_p = mp;
                joints_set_goal(&k->j, p, ji, p->home[ji]);
                k->stage = K_BACK;  k->t0 = now;
            } else {                               /* 돌아온 뒤: 앞뒤 기준의 평균과 비교 */
                k->dx[ji] = k->mov_x - 0.5 * (k->ref_x + mx);
                k->dy[ji] = k->mov_y - 0.5 * (k->ref_y + my);
                k->dp[ji] = k->mov_p - 0.5 * (k->ref_p + mp);
                k->drift[ji] = hypot(mx - k->ref_x, my - k->ref_y);
                k->ref_x = mx;  k->ref_y = my;  k->ref_p = mp;
                if (++k->ji >= LAMP_NJ) { k->done = 1;  k->stage = K_DONE; break; }
                ji = ORDER[k->ji];
                joints_set_goal(&k->j, p, ji, p->home[ji] + k->step[ji]);
                k->stage = K_MOVE;  k->t0 = now;
            }
        }
        break;
    case K_MOVE: case K_BACK:
        if (!at_goal(k)) k->t0 = now;              /* 도착한 순간부터 SETTLE_MS 기다린 뒤 잰다 */
        else if (now - k->t0 >= SETTLE_MS) begin_meas(k, k->stage == K_MOVE ? K_MEAS : K_REF1, now);
        if (now - k->hand_ms > 4 * LOST_MS) fail(k, "움직인 뒤 손이 화면에서 사라짐");
        break;
    default:
        break;
    }
    if (k->failed) for (int i = 0; i < LAMP_NJ; i++) joints_set_goal(&k->j, p, i, p->home[i]);
    joints_step(&k->j, p, dt, now);
    memcpy(cmd, k->j.cmd, sizeof(double) * LAMP_NJ);
}

/* 관절 +1도당 영상 이동 (도) */
static double ang(const Calib *k, double px, int ji) { return atan(px / k->fpx) * DEG / k->step[ji]; }

double calib_result(const Calib *k, const char *name)
{
    if (!k->done || !k->fpx) return 0;
    double hx = ang(k, k->dx[J_HYAW], J_HYAW), hy = ang(k, k->dy[J_HPIT], J_HPIT);
    double bx = ang(k, k->dx[J_BASE], J_BASE), ay = ang(k, k->dy[J_ARM], J_ARM);
    const double MIN = 0.25;   /* 1도에 0.25도(관절 6~8도에 1.5~2도) 넘게 움직여야 믿음 */
    if (!strcmp(name, "yaw_sign"))   return fabs(hx) > MIN ? -sgn(hx) : 0;
    if (!strcmp(name, "pitch_sign")) return fabs(hy) > MIN ? -sgn(hy) : 0;
    if (!strcmp(name, "base_follow_sign")) return (fabs(hx) > MIN && fabs(bx) > MIN * 0.5) ? sgn(bx) * sgn(hx) : 0;
    if (!strcmp(name, "mid_follow_sign"))  return (fabs(hy) > MIN && fabs(ay) > MIN * 0.5) ? sgn(ay) * sgn(hy) : 0;
    if (!strcmp(name, "kb")) return fabs(hx) > MIN ? fabs(bx / hx) : 0;
    if (!strcmp(name, "ka")) return fabs(hy) > MIN ? fabs(ay / hy) : 0;
    if (!strcmp(name, "arm_up_sign")) {
        double g = k->dp[J_ARM] / k->step[J_ARM];     /* 팔 +1도당 log 손바닥 */
        return fabs(k->dp[J_ARM]) > 0.03 ? -sgn(g) : 0;
    }
    return 0;
}

void calib_report(const Calib *k, const LampParams *p, void (*out)(const char *line, void *ctx), void *ctx)
{
    char line[200];
    if (!k->done) {
        snprintf(line, sizeof(line), "# 보정 실패: %s", k->msg[0] ? k->msg : "끝나지 않음");
        out(line, ctx);
        return;
    }
    out("# 방향 부호 보정 결과 (관절 +1도당 손바닥 중심이 화면에서 밀린 각도)", ctx);
    for (int t = 0; t < LAMP_NJ; t++) {
        int ji = ORDER[t];
        snprintf(line, sizeof(line), "#   %-10s %+5.1f도: x %+6.1fpx y %+6.1fpx (1도당 %+.2f, %+.2f도), 손바닥 x%.3f, 손 흔들림 %.1fpx",
                 JNAME[ji], k->step[ji], k->dx[ji], k->dy[ji], ang(k, k->dx[ji], ji), ang(k, k->dy[ji], ji),
                 exp(k->dp[ji]), k->drift[ji]);
        out(line, ctx);
    }
    /* 한쪽 축으로만 밀려야 정상: 헤드 회전이 y를 더 많이 움직이면 카메라가 90도 돌아가 달린 것 */
    if (fabs(k->dy[J_HYAW]) > fabs(k->dx[J_HYAW]) || fabs(k->dx[J_HPIT]) > fabs(k->dy[J_HPIT]))
        out("# 경고: 헤드 회전/기울기가 화면의 다른 축을 더 많이 움직임 (카메라 장착 방향 확인)", ctx);
    static const char *NAMES[] = { "yaw_sign", "pitch_sign", "base_follow_sign", "mid_follow_sign", "arm_up_sign" };
    static const double *CUR[5];
    CUR[0] = &p->yaw_sign; CUR[1] = &p->pitch_sign; CUR[2] = &p->base_follow_sign; CUR[3] = &p->mid_follow_sign; CUR[4] = &p->arm_up_sign;
    for (int i = 0; i < 5; i++) {
        double v = calib_result(k, NAMES[i]);
        if (v == 0) snprintf(line, sizeof(line), "# %s: 못 정함 (움직임이 너무 작음). 지금 값 %+.0f", NAMES[i], *CUR[i]);
        else snprintf(line, sizeof(line), "%s %+.0f%s", NAMES[i], v, v == *CUR[i] ? "" : "    # 지금 설정과 다름!");
        out(line, ctx);
    }
    double kb = calib_result(k, "kb"), ka = calib_result(k, "ka");
    snprintf(line, sizeof(line), "# kb %.2f, ka %.2f (참고: 지금 %.2f, %.2f. 손 높이에 따라 달라져서 자동으로 바꾸지 않음)", kb, ka, p->kb, p->ka);
    out(line, ctx);
}
