/*
 * joint.c - L2 관절: 제한, 속도/가속 제한, 명령 기록
 *
 * 서보에 보내는 각도는 여기서만 만든다.
 * 목표까지 사다리꼴 속도(가속 -> 등속 -> 감속)로 다가가서 무거운 관절이 덜컹거리지 않게 한다.
 * 최근 명령을 기록해 두고, 조준(L3a)이 "촬영 순간의 각도"를 찾을 때 쓴다.
 */
#include <math.h>
#include <string.h>
#include "lamp.h"

static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

void joints_init(Joints *j, const LampParams *p)
{
    memset(j, 0, sizeof(*j));
    for (int i = 0; i < LAMP_NJ; i++)
        j->cmd[i] = j->goal[i] = clampd(p->home[i], p->min[i], p->max[i]);
}

void joints_set_goal(Joints *j, const LampParams *p, int i, double deg)
{
    j->goal[i] = clampd(deg, p->min[i], p->max[i]);
}

void joints_step(Joints *j, const LampParams *p, double dt, int64_t now_ms)
{
    for (int i = 0; i < LAMP_NJ; i++) {
        double err = j->goal[i] - j->cmd[i];
        double am = p->amax[i], vm = p->vmax[i];
        /* 남은 거리에서 멈출 수 있는 속도 이하로 */
        double vstop = sqrt(2.0 * am * fabs(err));
        double vdes = copysign(fmin(vm, vstop), err);
        double dv = clampd(vdes - j->vel[i], -am * dt, am * dt);
        j->vel[i] += dv;
        double step = j->vel[i] * dt;
        if ((err > 0 && step > err) || (err < 0 && step < err) || err == 0) {
            step = err;                      /* 넘치지 않게 */
            if (fabs(err) < 1e-6) j->vel[i] = 0;
        }
        j->cmd[i] = clampd(j->cmd[i] + step, p->min[i], p->max[i]);
    }

    j->hist_t[j->hist_i] = now_ms;
    memcpy(j->hist_q[j->hist_i], j->cmd, sizeof(j->cmd));
    j->hist_i = (j->hist_i + 1) % LAMP_HIST;
    if (j->hist_n < LAMP_HIST) j->hist_n++;
}

void joints_at(const Joints *j, int64_t t_ms, double q[LAMP_NJ])
{
    if (j->hist_n == 0) { memcpy(q, j->cmd, sizeof(j->cmd)); return; }
    /* 가장 최근부터 거슬러 올라가며 t_ms 이전의 첫 기록 */
    int best = -1;
    for (int k = 1; k <= j->hist_n; k++) {
        int idx = (j->hist_i - k + LAMP_HIST) % LAMP_HIST;
        best = idx;
        if (j->hist_t[idx] <= t_ms) break;
    }
    memcpy(q, j->hist_q[best], sizeof(double) * LAMP_NJ);
}
