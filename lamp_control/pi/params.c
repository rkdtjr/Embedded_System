/*
 * params.c - 파라미터 기본값과 이름표
 *
 * 관절 제한과 방향 부호는 YunJJ의 shadowless_ctrl.c에서 가져온 값이다.
 * 나머지 기본값은 MuJoCo 시뮬(Embedded_MuJoCo v7)에서 정한 초깃값이고 실물에서 다시 맞춘다.
 */
#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include "lamp.h"

void lamp_params_default(LampParams *p)
{
    static const double home[LAMP_NJ] = {  90.0,  90.0,  90.0,  90.0 };
    static const double mn[LAMP_NJ]   = {  10.0,  30.0,  30.0,  30.0 };   /* YunJJ MIN_DEG */
    static const double mx[LAMP_NJ]   = { 170.0, 150.0, 150.0, 150.0 };   /* YunJJ MAX_DEG */
    static const double vmax[LAMP_NJ] = {  40.0,  30.0,  90.0,  90.0 };
    static const double amax[LAMP_NJ] = { 120.0, 120.0, 600.0, 600.0 };

    memset(p, 0, sizeof(*p));
    memcpy(p->home, home, sizeof(home));
    memcpy(p->min, mn, sizeof(mn));
    memcpy(p->max, mx, sizeof(mx));
    memcpy(p->vmax, vmax, sizeof(vmax));
    memcpy(p->amax, amax, sizeof(amax));

    /* YunJJ 부호 (+ ARM_UP_SIGN). 실물에서 한 관절씩 확인할 것 */
    p->yaw_sign = 1.0;  p->pitch_sign = 1.0;
    p->base_follow_sign = 1.0;  p->mid_follow_sign = 1.0;
    p->arm_up_sign = 1.0;
    p->kb = 0.8;  p->ka = 1.0;

    p->fovy_deg = 41.0;

    p->require_pinch = 1.0;
    p->pinch_on = 0.45;  p->pinch_off = 0.65;  p->min_score = 0.5;
    p->t_stale_ms = 300.0;  p->t_lost_ms = 1500.0;

    p->target_mode = TARGET_PINCH;
    p->work_ahead = 0.15;

    p->aim_gain = 0.7;  p->aim_deadband_deg = 1.0;  p->servo_lag_ms = 0.0;
    p->shrink_ratio = 0.0;  p->shrink_win_ms = 300.0;  p->shrink_lock_ms = 15000.0;
    p->side_release_deg = 0.0;
    p->aim_blend = 0.0;
    p->search_arm = 115.0;  p->search_ms = 2000.0;

    p->p_lo = 0.40;  p->p_hi = 0.60;  p->p_mid = 0.50;  p->p_tol = 0.06;
    p->k_dist = 40.0;  p->dist_confirm = 8;  p->in_view_min = 0;
    p->k_dist_in = 0.0;  p->approach_max_deg = 0.0;
    p->approach_check_deg = 0.0;  p->approach_min_gain = 1.10;  p->approach_retry_ms = 15000.0;  p->approach_turn = 0.0;
    p->size_inframe_only = 0.0;   /* 시뮬 결과: 화면 밖 추정 좌표까지 쓰는 편이 나았음 */

    p->work_r = 0.25;  p->finger_w = 0.20;  p->z_margin = 0.08;
    p->occ_trigger = 0.25;  p->occ_goal = 0.08;  p->occ_confirm = 10;
    p->still_deg = 4.0;  p->still_frames = 15;  p->side_deg = 25.0;  p->behind_deg = 22.0;  p->side_default_deg = 0.0;  p->side_sign = 1.0;
    p->light_mode = 0;  p->light_bias_deg = 0.0;  p->light_max_deg = 40.0;  p->light_hyst_deg = 10.0;
    p->palm_sign = 1.0;  p->line_b = 17;
    p->light_ahead = 0.45;  p->light_r = 0.35;  p->cover_on = 0.05;  p->cover_off = 0.02;  p->cover_frames = 8;
    p->cover_gain = 80.0;  p->cover_min_step = 15.0;  p->cover_max_step = 40.0;
    p->edge_px = 0;  p->stall_ms = 0;  p->stall_deg = 40;  p->stall_px = 15;  p->idle_base_home = 0;  p->relief_fwd_max = 999;  p->start_home_ms = 0;  p->light_step_deg = 10.0;  p->light_occ_on = 0.15;  p->light_occ_off = 0.05;

    p->yaw_db_deg = 8.0;  p->k_off = 1.0;  p->pit_relief_deg = 40.0;

    p->body_vmax = 25.0;
    p->ema = 0.3;

    p->led_on = 255;  p->led_idle = 80;
}

/* ---------- 이름표 ---------- */
typedef struct { const char *name; size_t off; } PEntry;
#define E(f) { #f, offsetof(LampParams, f) }
static const PEntry TABLE[] = {
    E(yaw_sign), E(pitch_sign), E(base_follow_sign), E(mid_follow_sign), E(arm_up_sign),
    E(kb), E(ka), E(fovy_deg),
    E(require_pinch), E(pinch_on), E(pinch_off), E(min_score), E(t_stale_ms), E(t_lost_ms),
    E(target_mode), E(work_ahead), E(aim_gain), E(aim_deadband_deg), E(aim_blend), E(servo_lag_ms), E(shrink_ratio), E(shrink_win_ms), E(shrink_lock_ms), E(side_release_deg),
    E(search_arm), E(search_ms),
    E(p_lo), E(p_hi), E(p_mid), E(p_tol), E(k_dist), E(dist_confirm), E(in_view_min),
    E(k_dist_in), E(approach_max_deg), E(approach_check_deg), E(approach_min_gain), E(approach_retry_ms), E(approach_turn),
    E(size_inframe_only),
    E(work_r), E(finger_w), E(z_margin), E(occ_trigger), E(occ_goal), E(occ_confirm),
    E(still_deg), E(still_frames), E(side_deg), E(behind_deg), E(side_default_deg), E(side_sign),
    E(light_mode), E(light_bias_deg), E(light_max_deg), E(light_hyst_deg),
    E(palm_sign), E(line_b), E(light_ahead), E(light_r), E(cover_on), E(cover_off), E(cover_frames),
    E(cover_gain), E(cover_min_step), E(cover_max_step), E(edge_px), E(stall_ms), E(stall_deg), E(stall_px),
    E(idle_base_home), E(relief_fwd_max), E(start_home_ms), E(light_step_deg), E(light_occ_on), E(light_occ_off),
    E(yaw_db_deg), E(k_off), E(pit_relief_deg), E(body_vmax), E(ema), E(led_on), E(led_idle),
};
#undef E

static double *array_field(LampParams *p, const char *name)
{
    static const struct { const char *pre; size_t off; } ARR[] = {
        { "home", offsetof(LampParams, home) }, { "min", offsetof(LampParams, min) },
        { "max", offsetof(LampParams, max) }, { "vmax", offsetof(LampParams, vmax) },
        { "amax", offsetof(LampParams, amax) },
    };
    for (size_t i = 0; i < sizeof(ARR) / sizeof(ARR[0]); i++) {
        size_t n = strlen(ARR[i].pre);
        if (strncmp(name, ARR[i].pre, n) == 0 && name[n] >= '0' && name[n] < '0' + LAMP_NJ && name[n + 1] == '\0')
            return (double *)((char *)p + ARR[i].off) + (name[n] - '0');
    }
    return NULL;
}

int lamp_param_set(LampParams *p, const char *name, double value)
{
    for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++)
        if (strcmp(TABLE[i].name, name) == 0) {
            *(double *)((char *)p + TABLE[i].off) = value;
            return 0;
        }
    double *a = array_field(p, name);
    if (a) { *a = value; return 0; }
    return -1;
}

void lamp_params_print(const LampParams *p, void (*out)(const char *, void *), void *ctx)
{
    char line[96];
    for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++) {
        snprintf(line, sizeof(line), "%s %g", TABLE[i].name,
                 *(const double *)((const char *)p + TABLE[i].off));
        out(line, ctx);
    }
    for (int k = 0; k < LAMP_NJ; k++) {
        snprintf(line, sizeof(line), "joint%d home %g min %g max %g vmax %g amax %g", k,
                 p->home[k], p->min[k], p->max[k], p->vmax[k], p->amax[k]);
        out(line, ctx);
    }
}
