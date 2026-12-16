/*
 * control.c - L4 행동(상태 머신) + L3a 조준 + L3b 몸통
 *
 * "환산 각도": 헤드와 몸통이 함께 빛 방향을 바꾸므로, 몸통 각도를 헤드 각도로 환산해 더한 값을 쓴다.
 *     yaw_eff = (H_YAW - 홈) + BASE_FOLLOW_SIGN * kb * (BASE - 홈)
 *     pit_eff = (H_PIT - 홈) + MID_FOLLOW_SIGN  * ka * (ARM  - 홈)
 *   조준(L3a)은 목표 환산 각도(yaw_eff_t, pit_eff_t)를 정하고, 헤드 목표는 매 주기
 *     헤드 = 목표 환산 각도 - 몸통 환산분
 *   으로 다시 계산한다. 그래서 몸통이 움직이면 헤드가 같은 주기에 반대로 보정된다(앞먹임).
 *   남는 오차(환산 비율 kb, ka는 근사)는 다음 프레임의 카메라 피드백이 잡는다.
 *
 * 조준 지연 보정: 목표 환산 각도 = 촬영 순간의 환산 각도 + 영상 오차 각도 x aim_gain.
 *   촬영 뒤 이미 움직인 양을 두 번 더하지 않는다.
 *
 * 몸통(L3b)
 *   ARM : 손바닥 크기를 [p_lo, p_hi] 안에(손과의 거리). 손바닥 점이 화면 밖이면 올린다.
 *         헤드 피치가 pit_relief_deg를 넘으면 그쪽(헤드 여유)이 우선.
 *   BASE: 헤드 요를 yaw_pref 근처로 유지(넘겨받기). 작업 지점이 손에 가려 있으면 yaw_pref를
 *         옆으로 바꿔 카메라(=빛)가 손 반대쪽 옆에서 보게 한다.
 */
#include <math.h>
#include <string.h>
#include "lamp.h"

#define DEG (180.0 / 3.14159265358979323846)

static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static double sgn(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

const char *lamp_state_name(int st)
{
    static const char *N[] = { "IDLE", "TRACK", "HOLD", "SAFE", "FAULT" };
    return (st >= 0 && st <= 4) ? N[st] : "?";
}

/* ---------- 환산 각도 ---------- */
static double yaw_eff(const LampParams *p, const double q[LAMP_NJ])
{
    return (q[J_HYAW] - p->home[J_HYAW]) + p->base_follow_sign * p->kb * (q[J_BASE] - p->home[J_BASE]);
}
static double pit_eff(const LampParams *p, const double q[LAMP_NJ])
{
    return (q[J_HPIT] - p->home[J_HPIT]) + p->mid_follow_sign * p->ka * (q[J_ARM] - p->home[J_ARM]);
}
/* 목표 환산 각도에서 몸통 몫을 뺀 헤드 목표 */
static double head_yaw_goal(const LampCtrl *c)
{
    const LampParams *p = &c->p;
    return p->home[J_HYAW] + c->yaw_eff_t
         - p->base_follow_sign * p->kb * (c->j.cmd[J_BASE] - p->home[J_BASE]);
}
static double head_pit_goal(const LampCtrl *c)
{
    const LampParams *p = &c->p;
    return p->home[J_HPIT] + c->pit_eff_t
         - p->mid_follow_sign * p->ka * (c->j.cmd[J_ARM] - p->home[J_ARM]);
}

void lamp_init(LampCtrl *c, const LampParams *p, int64_t now_ms)
{
    memset(c, 0, sizeof(*c));
    c->p = *p;
    joints_init(&c->j, p);
    c->st = ST_IDLE;
    c->last_frame_ms = now_ms;
    c->led = (int)p->led_idle;
    c->start_until_ms = now_ms + (int64_t)p->start_home_ms;   /* 시작: 홈(90)에서 기다림 */
    c->cv_sign = 1.0;
}

void lamp_on_frame(LampCtrl *c, const VisionFrame *f, int64_t now_ms)
{
    /* 순번이 거꾸로 가면 버림. 크게 줄었으면 송신 쪽이 다시 시작한 것으로 봄 */
    if (c->have_frame && f->seq <= c->fr.seq && c->fr.seq - f->seq < 100) return;
    c->fr = *f;
    c->have_frame = 1;
    c->new_frame = 1;
    c->last_frame_ms = now_ms;
    c->latency_ms = now_ms - f->t_cap_ms;
}

/* 손 고르기: 추적 중이면 직전 손과 가까운 것, 아니면 점수가 높은 것 */
static const Hand *pick_hand(LampCtrl *c)
{
    const Hand *best = NULL;
    double best_key = 1e30;
    for (int k = 0; k < c->fr.n; k++) {
        const Hand *hd = &c->fr.hands[k];
        if (hd->score < c->p.min_score) continue;
        double key;
        if (c->has_prev) {
            double cx = 0, cy = 0;
            for (int i = 0; i < 21; i += 4) { cx += hd->p[i].x; cy += hd->p[i].y; }
            key = hypot(cx / 6 - c->prev_cx, cy / 6 - c->prev_cy);
        } else {
            key = -hd->score;
        }
        if (key < best_key) { best_key = key; best = hd; }
    }
    if (best) {
        double cx = 0, cy = 0;
        for (int i = 0; i < 21; i += 4) { cx += best->p[i].x; cy += best->p[i].y; }
        c->prev_cx = (float)(cx / 6);  c->prev_cy = (float)(cy / 6);  c->has_prev = 1;
    }
    return best;
}

static int hand_still(const LampCtrl *c)
{
    int n = (int)c->p.still_frames;
    if (n < 2) n = 2;
    if (n > 32) n = 32;
    if (c->hist_n < n) return 0;
    double ylo = 1e9, yhi = -1e9, plo = 1e9, phi = -1e9;
    for (int k = 1; k <= n; k++) {
        int i = (c->hist_i - k + 32) % 32;
        ylo = fmin(ylo, c->hist_yaw[i]);  yhi = fmax(yhi, c->hist_yaw[i]);
        plo = fmin(plo, c->hist_pit[i]);  phi = fmax(phi, c->hist_pit[i]);
    }
    return (yhi - ylo) < c->p.still_deg && (phi - plo) < c->p.still_deg;
}

/* L3b 가림 최소 찾기 (light_mode 2):
 *   카메라와 LED가 붙어 있으므로 화면에서 손에 가려진 곳 = 그림자 진 곳. 작업 지점 주변 가림(occlusion)을 줄인다.
 *   손이 멈춘 채 가림이 light_occ_on을 넘으면, 받침을 light_step_deg씩 옮겨 보며 가림을 잰다.
 *     줄면 같은 쪽으로 계속, 안 줄면 반대쪽을 한 번 시도, 그래도 안 되면 가장 좋았던 자리로 돌아가 멈춤.
 *   첫 방향은 작업 지점에서 정한다: 손바닥 -> 작업 지점 쪽(손끝 쪽 옆). 틀려도 재 보고 돌아서므로 좌우 부호에 기대지 않는다.
 *   가림이 없으면 움직이지 않는다(머묾). 손이 크게 옮기면 찾기를 그만두고 그 자리에 머문다. */
enum { SK_IDLE = 0, SK_MOVE, SK_SETTLE, SK_MEAS };
#define SEEK_SETTLE_MS 400
#define SEEK_MEAS_N    12

static void seek_go(LampCtrl *c, double pref)
{
    c->yaw_pref = pref;  c->light_goto = 1;  c->seek_st = SK_MOVE;
}

/* 지금 방향으로 한 칸. 끝에 닿으면(그때까지 계속 나아졌으므로) 가장 좋았던 자리에서 끝냄 */
static int seek_step(LampCtrl *c, int64_t t)
{
    const LampParams *p = &c->p;
    double np = c->yaw_pref + c->seek_dir * p->light_step_deg;
    if (fabs(np) > p->light_max_deg + 1e-6) goto done;
    seek_go(c, np);
    return 1;
done:
    seek_go(c, c->seek_best_pref);
    c->seek_st = SK_IDLE;
    c->seek_cool_ms = t + 3000;  c->seek_done = 1;
    c->seek_yaw0 = c->yaw_eff_t;  c->seek_pit0 = c->pit_eff_t;
    return 0;
}

static void seek_update(LampCtrl *c, const HandFeat *ft, int still, int64_t t)
{
    const LampParams *p = &c->p;
    if (c->side_hold) { c->seek_st = SK_IDLE; return; }        /* 거리 맞추는 중: 받침이 손 쪽으로 */

    /* 줄일 값. 모드 2: 작업 지점 주변 가림. 모드 3: 손바닥이 보이면 -손바닥 넓이(수직일 때 가장 큼), 아니면 손 넓이 */
    int m3 = p->light_mode > 2.5;
    int pu = 0;                                                    /* (손바닥/손등 구분은 쓰지 않음) */
    double cost = m3 ? ft->line_ratio : ft->occlusion;             /* 모드 3: 5-17이 짧게 보일수록(겹칠수록) 좋음 */
    /* 손이 멈춰 있는 동안의 최근 값 */
    if (still) {
        c->occ_win[c->occ_wi] = (float)cost;
        c->occ_wi = (c->occ_wi + 1) % 16;
        if (c->occ_wn < 16) c->occ_wn++;
    } else c->occ_wn = 0;

    if (c->seek_st != SK_IDLE && hypot(c->yaw_eff_t - c->seek_yaw0, c->pit_eff_t - c->seek_pit0) > 15.0
        && fabs(c->j.vel[J_BASE]) < 1.0) {
        c->seek_st = SK_IDLE;                                     /* 손이 다른 곳으로 옮김: 그 자리에 머묾 */
        c->seek_cool_ms = t + 1000;
        return;
    }
    switch (c->seek_st) {
    case SK_IDLE: {
        if (m3 && c->seek_done && hypot(c->yaw_eff_t - c->seek_yaw0, c->pit_eff_t - c->seek_pit0) > 15.0)
            c->seek_done = 0;                                     /* 손이 다른 곳으로 옮김: 다시 찾음 */
        if (c->occ_wn < 12 || t < c->seek_cool_ms) break;
        double m = 0;
        for (int i = 0; i < c->occ_wn; i++) m += c->occ_win[i];
        m /= c->occ_wn;
        if (m3 ? ((c->seek_done && pu == c->seek_palm) || m <= 0.10) : m <= p->light_occ_on) break;
        c->seek_palm = pu;
        /* 첫 방향: 작업 지점 쪽(손끝 쪽 옆). 카메라를 영상 +x 쪽에 두려면 헤드 요는 -yaw_sign 쪽 */
        double vx = ft->work_x - ft->center_x, vn = hypot(vx, ft->work_y - ft->center_y);
        double s = (vn > 1e-3 && fabs(vx) / vn > 0.3) ? sgn(vx) : (c->seek_dir != 0 ? -sgn(c->seek_dir * p->side_sign * p->yaw_sign) : 1.0);
        if (m3) s = c->seek_dir != 0 ? -sgn(c->seek_dir * p->side_sign * p->yaw_sign) : 1.0;   /* 지난번에 잘 된 쪽부터 */
        c->seek_dir = -p->side_sign * p->yaw_sign * s;
        c->seek_tried = 0;
        c->seek_best_pref = c->yaw_pref;  c->seek_best_j = m;
        c->seek_yaw0 = c->yaw_eff_t;  c->seek_pit0 = c->pit_eff_t;
        c->occ_wn = 0;
        seek_step(c, t);
        break;
    }
    case SK_MOVE:
        if (!c->light_goto && fabs(c->j.vel[J_BASE]) < 1.0) { c->seek_st = SK_SETTLE;  c->seek_t0 = t; }
        c->seek_yaw0 = c->yaw_eff_t;  c->seek_pit0 = c->pit_eff_t;   /* 받침이 도는 동안의 조준 변화는 손 이동이 아님 */
        break;
    case SK_SETTLE:
        if (t - c->seek_t0 >= SEEK_SETTLE_MS) { c->seek_st = SK_MEAS;  c->seek_acc = 0;  c->seek_n = 0; }
        break;
    case SK_MEAS:
        if (!still) { c->seek_acc = 0;  c->seek_n = 0;  break; }   /* 손이 흔들리면 다시 잼 */
        if (m3 && pu != c->seek_palm) {                  /* 찾는 중에 손바닥/손등이 바뀜: 처음부터 */
            c->seek_st = SK_IDLE;  c->seek_done = 0;  c->occ_wn = 0;
            break;
        }
        c->seek_acc += cost;
        if (++c->seek_n < SEEK_MEAS_N) break;
        {
            double j = c->seek_acc / c->seek_n;
            double need = m3 ? 0.04 : 0.03;                         /* 이만큼 넘게 나아져야 같은 쪽으로 더 감 */
            if (j < c->seek_best_j - need) {                        /* 나아짐: 기억하고 같은 쪽으로 */
                c->seek_best_pref = c->yaw_pref;  c->seek_best_j = j;
                if (j <= (m3 ? 0.10 : p->light_occ_off)) {        /* 충분히 겹침/안 가림: 여기서 끝 */
                    c->seek_st = SK_IDLE;  c->seek_cool_ms = t + 3000;  c->seek_done = 1;
                    c->seek_yaw0 = c->yaw_eff_t;  c->seek_pit0 = c->pit_eff_t;
                } else seek_step(c, t);
            } else if (!c->seek_tried) {                            /* 안 나아짐: 반대쪽을 한 번 */
                c->seek_dir = -c->seek_dir;  c->seek_tried = 1;
                double np = c->seek_best_pref + c->seek_dir * p->light_step_deg;
                if (fabs(np) > p->light_max_deg + 1e-6) { c->yaw_pref = c->seek_best_pref;  seek_step(c, t); }
                else seek_go(c, np);
            } else {                                                /* 양쪽 다 안 나아짐: 가장 좋았던 자리 */
                seek_go(c, c->seek_best_pref);
                c->seek_st = SK_IDLE;  c->seek_cool_ms = t + 3000;  c->seek_done = 1;
                c->seek_yaw0 = c->yaw_eff_t;  c->seek_pit0 = c->pit_eff_t;
            }
        }
        break;
    default:
        break;
    }
}

/* L3b 비추는 위치 (light_mode):
 *   카메라(=빛)를 손바닥 -> 작업 지점 벡터 v에 수직인 평면 위에 둔다. 거울에 수직으로 비추듯이.
 *   거리는 손바닥 크기로 맞추는 팔(ARM)이 따로 고정하므로, 여기서는 방향만 고른다.
 *
 *   카메라 방향을 작업 지점에서 본 기울기 t (영상 좌표, 도)로 나타내면, 수직 평면 위의 위치들은
 *     t . v = th      (th: 손 벡터가 책상 쪽으로 숙여진 각. 손끝이 낮으면 +, 평평하면 0)
 *   인 직선이다 (v 방향 성분은 th로 고정, v에 직각인 성분은 자유).
 *   램프는 받침으로 좌우(tx)만 바꿀 수 있고 앞뒤(ty)는 지금 자리 그대로이므로, 이 직선과 ty가 만나는 tx를 고른다.
 *   = 수직 평면 위의 위치 중 지금 자리에서 가장 적게 움직이는 것. 범위 밖이면 가장 가까운 끝.
 *
 *   th는 카메라에서 잰 손 기울기(tilt)와 지금 카메라 기울기로 구한다: th = tilt + t . v
 *   (카메라가 이미 수직이면 tilt = 0). 깊이 없는 추적기는 평평한 손(th = 0)으로 본다.
 *   손이 멈췄을 때만, 새 위치가 light_hyst_deg 넘게 다를 때만 옮긴다 (작은 움직임은 헤드만 따라감). */
static void light_update(LampCtrl *c, const HandFeat *ft, int still)
{
    const LampParams *p = &c->p;
    if (c->side_hold || !still) return;                     /* 거리 맞추는 중(받침이 손 쪽으로) / 손이 움직이는 중 */
    double vx = ft->work_x - ft->center_x, vy = ft->work_y - ft->center_y, vn = hypot(vx, vy);
    if (vn < 0.2 * ft->palm_px) return;                     /* 손 방향이 불분명 */
    vx /= vn;  vy /= vn;
    double tx = -p->side_sign * c->look_x, ty = -c->look_y; /* 카메라가 작업 지점에서 어느 쪽에 있나 (보는 방향의 반대) */
    double th = ft->has_z ? c->tilt_f + tx * vx + ty * vy : 0.0;
    th = clampd(th, p->light_bias_deg, p->light_max_deg);
    double gx = fabs(vx) < 0.15 ? tx : (th - ty * vy) / vx; /* 손이 앞뒤를 가리키면 좌우로 옮겨도 수직에 가까워지지 않음 */
    gx = clampd(gx, -p->light_max_deg, p->light_max_deg);
    double goal = -p->side_sign * p->yaw_sign * gx;          /* 카메라를 영상 +x 쪽에 두려면 헤드 요는 -yaw_sign 쪽 */
    if (!c->light_set || fabs(goal - c->yaw_pref) > p->light_hyst_deg) {
        c->yaw_pref = goal;
        c->light_set = 1;
        c->light_goto = 1;
    }
}

/* 새 프레임: 조준 목표와 몸통 판단 값 갱신 */

/* 평소에도 약간 옆에서 비추기 (side_default_deg > 0).
 * 방향: 작업 지점(엄지·검지 끝)이 손바닥 중심의 어느 쪽에 있는지로 정한다. 손 몸통 반대쪽, 즉 작업 지점 쪽에서
 * 비추면 손 그림자가 작업 지점에 지지 않는다 (가림 옆보기와 같은 규칙, 오른손/왼손 상관없음).
 * 한 번 정하면 손을 놓칠 때까지 유지. 거리 맞추느라 옆보기를 양보한 동안(side_hold)은 쉰다. */
static void side_default(LampCtrl *c, const HandFeat *ft)
{
    const LampParams *p = &c->p;
    if (p->side_default_deg <= 0 || c->side_hold || c->yaw_pref != 0.0) return;
    if (c->side_dir == 0) {
        double d = ft->work_x - ft->center_x;
        if (fabs(d) < 0.1 * ft->palm_px) return;             /* 아직 방향이 애매함 */
        c->side_dir = p->side_sign * sgn(d);
    }
    c->yaw_pref = -c->side_dir * p->yaw_sign * p->side_default_deg;
}

/* ---------- light_mode 4: 작업 영역 덮임 -> 덮인 쪽의 반대로 한 번에 ----------
 * 손은 작업 영역보다 카메라에 가깝다. 카메라를 옆으로 옮기면 가까운 손이 작업 영역보다 많이 밀린다(시차).
 * 그래서 손이 작업 영역의 오른쪽을 덮으면 카메라를 왼쪽으로 옮겨 손을 오른쪽 밖으로 밀어낸다.
 *   yaw_pref 변화와 화면 좌우의 관계는 실물에서 배운다 (cv_sign: 옮겼더니 더 덮이면 뒤집고 기억).
 *   충분히 덜 덮이면(cover_off) 그 자리에 머문다. 다시 덮일 때까지 움직이지 않는다. */
#define CV_SETTLE_MS 500
#define CV_MEAS_N    8

static void cover_go(LampCtrl *c, double pref, int64_t t)
{
    const LampParams *p = &c->p;
    c->yaw_pref = clampd(pref, -p->light_max_deg, p->light_max_deg);
    c->light_goto = 1;  c->cv_st = 1;  c->cv_t0 = t;  c->cv_moves++;
}

static void cover_done(LampCtrl *c, int64_t t)
{
    c->cv_st = 0;  c->cv_hits = 0;  c->cv_cool_ms = t + 1000;
    c->cv_hold = 1;  c->cv_hold_y = c->yaw_eff_t;  c->cv_hold_p = c->pit_eff_t;   /* 이 자리에 머묾 */
    c->cv_hold_j = c->cv_best_j;
}

/* camera_dir(+1: 화면 오른쪽으로)만큼 mag도 옮길 때의 yaw_pref 변화.
 * 실물 기준 추정(side_sign, yaw_sign)에 배운 부호 cv_sign을 곱한다. */
static double cover_dpref(const LampCtrl *c, double camera_dir, double mag)
{
    const LampParams *p = &c->p;
    return -camera_dir * p->side_sign * p->yaw_sign * c->cv_sign * mag;
}

/* 기본 자리: 작업 지점 쪽에서 비춘다 (side_default_deg). 오른손 글쓰기면 펜 끝이 손 왼쪽이라 왼쪽에서 비춰
 * 손 그림자가 손 뒤(오른쪽)로 빠진다. 카메라 위치에서는 그림자가 안 보여서 덮임만으로는 이걸 알 수 없다.
 * 방향은 화면에서 작업 지점이 손바닥 중심의 어느 쪽인지. 반대쪽이 0.5초 넘게 이어져야 바꾼다. */
static void cover_side(LampCtrl *c, const HandFeat *ft, int64_t t)
{
    const LampParams *p = &c->p;
    if (p->side_default_deg <= 0) return;
    double d = ft->work_x - ft->center_x;
    if (fabs(d) >= 0.15 * ft->palm_px) {
        double s = p->side_sign * sgn(d);
        if (c->side_dir == 0) { c->side_dir = s;  c->sd_cnt = 0; }
        else if (s != c->side_dir) {
            if (++c->sd_cnt >= 15) { c->side_dir = s;  c->sd_cnt = 0;  c->cv_hold = 0; }   /* 손이 바뀜 */
        } else c->sd_cnt = 0;
    }
    if (c->side_dir == 0) return;
    /* 덮임 조정 자리에 머무는 중이면, 손이 다른 곳으로 크게 옮겼을 때만 기본 자리로 */
    if (c->cv_hold && hypot(c->yaw_eff_t - c->cv_hold_y, c->pit_eff_t - c->cv_hold_p) > 20.0
        && fabs(c->j.vel[J_BASE]) < 1.0)
        c->cv_hold = 0;
    if (c->cv_hold) return;
    double goal = -c->side_dir * p->yaw_sign * p->side_default_deg;
    if (fabs(c->yaw_pref - goal) > 1e-6) { c->yaw_pref = goal;  c->light_goto = 1; }
    (void)t;
}

static void cover_update(LampCtrl *c, const HandFeat *ft, int64_t t)
{
    const LampParams *p = &c->p;
    if (!c->cv_init) { c->cov_f = ft->cover;  c->cdx_f = ft->cover_dx;  c->cv_init = 1; }
    else {
        c->cov_f += 0.4 * (ft->cover - c->cov_f);
        if (ft->cover > 0) c->cdx_f += 0.4 * (ft->cover_dx - c->cdx_f);
    }
    if (c->cv_st == 0) cover_side(c, ft, t);
    switch (c->cv_st) {
    case 0: {
        /* 머무는 중이면 그 자리에서 찾은 덮임보다 확실히(0.10) 더 덮일 때만 다시 찾는다.
         * 많이 덮여서 완전히 풀 수 없는 경우 같은 자리에서 계속 다시 찾으며 움직이지 않게. */
        double on = c->cv_hold ? fmax(p->cover_on, c->cv_hold_j + 0.10) : p->cover_on;
        c->cv_hits = ft->cover > on ? c->cv_hits + 1 : 0;
        if (c->cv_hits < p->cover_frames || t < c->cv_cool_ms) break;
        double d = fabs(c->cdx_f) > 0.05 ? -sgn(c->cdx_f) : (c->cv_dir != 0 ? c->cv_dir : 1.0);
        c->cv_dir = d;
        c->cv_j0 = c->cov_f;  c->cv_pref0 = c->yaw_pref;  c->cv_moves = 0;  c->cv_flipped = 0;
        c->cv_best_pref = c->yaw_pref;  c->cv_best_j = c->cov_f;
        c->cv_mag = clampd(p->cover_gain * c->cov_f, p->cover_min_step, p->cover_max_step);
        cover_go(c, c->yaw_pref + cover_dpref(c, d, c->cv_mag), t);
        break;
    }
    case 1:   /* 옮기는 중: 헤드가 새 자리에 오거나 시간이 지나면 잰다 */
        if (t - c->cv_t0 >= CV_SETTLE_MS && (!c->light_goto || t - c->cv_t0 > 2000)) {
            c->cv_st = 2;  c->cv_acc = 0;  c->cv_n = 0;
        }
        break;
    case 2: {
        c->cv_acc += ft->cover;
        if (++c->cv_n < CV_MEAS_N) break;
        double j = c->cv_acc / c->cv_n;
        if (j < c->cv_best_j) { c->cv_best_j = j;  c->cv_best_pref = c->yaw_pref; }
        if (j <= p->cover_off) { cover_done(c, t); break; }                 /* 충분: 머묾 */
        int at_limit = fabs(c->yaw_pref) >= p->light_max_deg - 1e-6;
        if (j < c->cv_j0 - 0.02) {                                           /* 나아짐: 같은 쪽으로 남은 만큼 */
            if (c->cv_moves >= 4 || at_limit) { cover_done(c, t); break; }
            c->cv_j0 = j;
            c->cv_mag = clampd(p->cover_gain * j, p->cover_min_step, p->cover_max_step);
            cover_go(c, c->yaw_pref + cover_dpref(c, c->cv_dir, c->cv_mag), t);
        } else if (!c->cv_flipped) {                                         /* 그대로이거나 나빠짐: 반대쪽 */
            if (j > c->cv_j0 + 0.02) c->cv_sign = -c->cv_sign;              /* 확실히 나빠졌으면 부호를 배움 */
            else c->cv_dir = -c->cv_dir;
            c->cv_flipped = 1;
            cover_go(c, c->cv_pref0 + cover_dpref(c, c->cv_dir, c->cv_mag), t);
        } else {                                                             /* 양쪽 다 안 됨: 가장 좋았던 곳 */
            if (fabs(c->yaw_pref - c->cv_best_pref) > 1e-6) { c->yaw_pref = c->cv_best_pref;  c->light_goto = 1; }
            cover_done(c, t);
        }
        break;
    }
    }
}

static void track_frame(LampCtrl *c, const HandFeat *ft)
{
    const LampParams *p = &c->p;
    const VisionFrame *f = &c->fr;
    double fpx = (f->h / 2.0) / tan(p->fovy_deg / 2.0 / DEG);

    /* L3a 조준: 촬영 순간 각도 + 영상 오차.
     * 조준점 = 작업 지점에서 손바닥 쪽으로 aim_blend만큼 당긴 점. 화각이 좁아 작업 지점을 정중앙에
     * 두면 손목이 잘리므로, 손을 화면에 더 남긴다. LED는 퍼짐이 넓어 빛은 작업 지점에 충분히 닿는다. */
    double ax = ft->work_x + p->aim_blend * (ft->center_x - ft->work_x);
    double ay = ft->work_y + p->aim_blend * (ft->center_y - ft->work_y);
    if (p->edge_px > 0 && (ft->work_x < p->edge_px || ft->work_x > f->w - p->edge_px
                           || ft->work_y < p->edge_px || ft->work_y > f->h - p->edge_px)) {
        ax = ft->center_x;  ay = ft->center_y;   /* 작업 지점이 화면 가장자리로 튐: 쫓지 않고 손바닥 중심을 봄 */
    }
    double ex = atan((ax - f->w / 2.0) / fpx) * DEG;
    double ey = atan((ay - f->h / 2.0) / fpx) * DEG;
    if (fabs(ex) < p->aim_deadband_deg) ex = 0;
    if (fabs(ey) < p->aim_deadband_deg) ey = 0;
    /* 촬영 순간 실제 자세 = 그보다 servo_lag_ms 앞서 보낸 명령 (서보는 명령을 늦게 따라온다).
     * 이 값이 작으면 아직 안 간 만큼을 이미 간 것으로 보고 또 더해서 넘친다(오버슈트). */
    double qc[LAMP_NJ];
    joints_at(&c->j, f->t_cap_ms - (int64_t)p->servo_lag_ms, qc);
    c->yaw_eff_t = yaw_eff(p, qc) + p->yaw_sign * p->aim_gain * ex;
    c->pit_eff_t = pit_eff(p, qc) + p->pitch_sign * p->aim_gain * ey;

    /* 목표가 관절로 낼 수 있는 범위를 넘지 않게 (손이 닿지 않는 곳에 있을 때 목표가 쌓이지 않도록) */
    {
        double hy0 = p->min[J_HYAW] - p->home[J_HYAW], hy1 = p->max[J_HYAW] - p->home[J_HYAW];
        double b0 = p->base_follow_sign * p->kb * (p->min[J_BASE] - p->home[J_BASE]);
        double b1 = p->base_follow_sign * p->kb * (p->max[J_BASE] - p->home[J_BASE]);
        c->yaw_eff_t = clampd(c->yaw_eff_t, hy0 + fmin(b0, b1), hy1 + fmax(b0, b1));
        double hp0 = p->min[J_HPIT] - p->home[J_HPIT], hp1 = p->max[J_HPIT] - p->home[J_HPIT];
        double a0 = p->mid_follow_sign * p->ka * (p->min[J_ARM] - p->home[J_ARM]);
        double a1 = p->mid_follow_sign * p->ka * (p->max[J_ARM] - p->home[J_ARM]);
        c->pit_eff_t = clampd(c->pit_eff_t, hp0 + fmin(a0, a1), hp1 + fmax(a0, a1));
    }
    c->aim_valid = 1;

    /* 모터가 명령을 안 따라오는지: stall_ms 동안 헤드 명령은 많이 움직였는데 손은 화면에서 거의 그대로이고
     * 가운데서 떨어져 있으면(따라왔다면 가운데로 왔어야) FAULT. 서보 전원이 꺼지거나 선이 빠진 경우. */
    if (p->stall_ms > 0) {
        double cy = c->j.cmd[J_HYAW], cp = c->j.cmd[J_HPIT];
        double off = hypot(ax - f->w / 2.0, ay - f->h / 2.0);
        if (c->sl_t0 == 0) {
            c->sl_t0 = f->t_cap_ms;  c->sl_cmd = 0;  c->sl_y = cy;  c->sl_p = cp;
            c->sl_xmin = c->sl_xmax = ax;  c->sl_ymin = c->sl_ymax = ay;  c->sl_off = off;
        } else {
            c->sl_cmd += fabs(cy - c->sl_y) + fabs(cp - c->sl_p);  c->sl_y = cy;  c->sl_p = cp;
            c->sl_xmin = fmin(c->sl_xmin, ax);  c->sl_xmax = fmax(c->sl_xmax, ax);
            c->sl_ymin = fmin(c->sl_ymin, ay);  c->sl_ymax = fmax(c->sl_ymax, ay);
            c->sl_off = fmin(c->sl_off, off);
            if (f->t_cap_ms - c->sl_t0 >= (int64_t)p->stall_ms) {
                if (c->sl_cmd > p->stall_deg && c->sl_xmax - c->sl_xmin < p->stall_px
                    && c->sl_ymax - c->sl_ymin < p->stall_px && c->sl_off > 50.0)
                    c->fault = 1;
                c->sl_t0 = 0;
            }
        }
    }

    c->hist_yaw[c->hist_i] = c->yaw_eff_t;
    c->hist_pit[c->hist_i] = c->pit_eff_t;
    c->hist_i = (c->hist_i + 1) % 32;
    if (c->hist_n < 32) c->hist_n++;

    /* 특징 저역 통과 */
    if (!c->feat_init) { c->palm_f = ft->palm_ratio; c->occ_f = ft->occlusion; c->feat_init = 1; }
    else {
        c->palm_f += p->ema * (ft->palm_ratio - c->palm_f);
        c->occ_f  += p->ema * (ft->occlusion  - c->occ_f);
    }
    c->tilt_f = (c->feat_init && ft->has_z) ? c->tilt_f + p->ema * (ft->tilt_deg - c->tilt_f) : ft->tilt_deg;

    /* 갑자기 작아진 손: 가까이서 손 일부(손가락 등)를 작은 손으로 잘못 잡으면 손바닥이 0.3초 안에 절반 아래로 준다.
     * 실제로 멀어지는 손은 이렇게 빨리 줄지 않는다. 이때 "멀다"고 보고 팔을 내리면 손에 더 붙어 더 잘못 잡으므로,
     * 손바닥이 정상 크기(p_lo 이상)로 돌아오거나 손을 놓치거나 shrink_lock_ms가 지날 때까지 다가가지 않는다. */
    if (p->shrink_ratio > 0) {
        float ref = 0;
        for (int k = 0; k < 16; k++)
            if (c->palm_ht[k] && f->t_cap_ms - c->palm_ht[k] <= (int64_t)p->shrink_win_ms && c->palm_h[k] > ref)
                ref = c->palm_h[k];
        if (ref > p->p_mid && ft->palm_ratio < p->shrink_ratio * ref) { c->shrink_lock = 1; c->shrink_ms = f->t_cap_ms; }
        if (c->shrink_lock && (c->palm_f >= p->p_lo || f->t_cap_ms - c->shrink_ms > (int64_t)p->shrink_lock_ms))
            c->shrink_lock = 0;
        c->palm_h[c->palm_hi] = ft->palm_ratio;  c->palm_ht[c->palm_hi] = f->t_cap_ms;
        c->palm_hi = (c->palm_hi + 1) % 16;
    }

    /* L3b 거리: 범위를 벗어난 상태가 이어지면 켜고, 가운데 근처로 오면 끔 */
    int out = c->palm_f < p->p_lo || c->palm_f > p->p_hi || ft->in_view < p->in_view_min;
    c->dist_count = out ? c->dist_count + 1 : 0;
    if (c->dist_count >= p->dist_confirm) c->dist_active = 1;
    if (c->dist_active && fabs(c->palm_f - p->p_mid) < p->p_tol && ft->in_view >= p->in_view_min)
        c->dist_active = 0;

    /* 다가가기 효과 확인: approach_check_deg 숙일 때마다 손바닥이 approach_min_gain배 커졌는지 본다.
     * 못 미치면(손이 팔이 닿지 않는 쪽에 있거나 멀어지는 중이거나 잘못 잡힘) 다가가기를 멈추고,
     * 손이 옆으로 옮기거나 손 크기가 20% 넘게 바뀌거나 approach_retry_ms가 지나면 지금 자리를 새 기준으로 다시 시도한다. */
    if (!c->dist_active) { c->side_hold = 0;  c->base_align = 0; }   /* 거리가 맞으면 옆보기와 받침 여유를 되돌림 */
    if (p->approach_check_deg > 0) {
        int approaching = c->dist_active && c->palm_f < p->p_mid && !c->shrink_lock;
        if (c->app_lock) {
            double moved = hypot(c->yaw_eff_t - c->app_yaw0, c->pit_eff_t - c->app_pit0);
            double dsz = fabs(log(c->palm_f / c->app_palm0));
            if (!approaching || moved > p->still_deg * 3 || dsz > log(1.2)
                || f->t_cap_ms - c->app_lock_ms > (int64_t)p->approach_retry_ms) {
                c->app_lock = 0;  c->app_palm0 = 0;
            }
        } else if (!approaching) {
            c->app_palm0 = 0;
        } else if (c->app_palm0 <= 0) {
            c->app_arm0 = c->j.goal[J_ARM];  c->app_palm0 = c->palm_f;
        } else {
            double fwd = -p->arm_up_sign * (c->j.goal[J_ARM] - c->app_arm0);   /* 숙인 각도 */
            if (fwd >= p->approach_check_deg) {
                double yh = c->yaw_eff_t - p->base_follow_sign * p->kb * (c->j.cmd[J_BASE] - p->home[J_BASE]);
                if (c->palm_f < p->approach_min_gain * c->app_palm0 && p->approach_turn > 0
                    && (c->yaw_pref != 0.0 || (!c->base_align && fabs(yh) > 3.0))) {
                    /* 팔이 손 쪽을 향하지 않아 헛숙임: 받침을 손 쪽으로 돌리면서 계속 숙여 본다.
                     * 옆보기 중이면 옆보기를 양보하고, 아니면 받침을 손 정면에 정확히 맞춘다. */
                    if (c->yaw_pref != 0.0) { c->yaw_pref = 0.0;  c->side_hold = 1; }
                    else c->base_align = 1;
                    c->app_arm0 = c->j.goal[J_ARM];  c->app_palm0 = c->palm_f;
                } else if (c->palm_f < p->approach_min_gain * c->app_palm0) {
                    c->app_lock = 1;  c->app_lock_ms = f->t_cap_ms;  c->app_palm0 = c->palm_f;
                    c->app_yaw0 = c->yaw_eff_t;  c->app_pit0 = c->pit_eff_t;
                } else {
                    c->app_arm0 = c->j.goal[J_ARM];  c->app_palm0 = c->palm_f;
                }
            }
        }
    }

    /* L3b "뒤에서 보기" 점수(도): 카메라가 작업 지점을 손등 쪽에서 비스듬히 내려다보는 정도.
     *   카메라가 보는 방향(영상 좌표) look = 헤드 요, (헤드 피치 + 팔 피치) 기울기
     *   카메라는 look의 반대쪽에 있으므로, -look이 손 방향(작업 지점 -> 손바닥)과 겹치는 만큼이 점수.
     *   손가락을 숙이고 일할 때 손등 뒤에서 보면 손가락과 손바닥이 작업 지점을 가린다. */
    {
        const double *q = c->j.cmd;
        double lx = p->yaw_sign * (q[J_HYAW] - p->home[J_HYAW]);
        double ly = p->pitch_sign * ((q[J_HPIT] - p->home[J_HPIT])
                                     + p->mid_follow_sign * p->ka * (q[J_ARM] - p->home[J_ARM]));
        double hx = ft->center_x - ft->work_x, hy = ft->center_y - ft->work_y, hn = hypot(hx, hy);
        c->look_x = lx;  c->look_y = ly;
        double behind = hn > 1e-3 ? -(lx * hx + ly * hy) / hn : 0.0;
        if (behind < 0) behind = 0;
        c->behind_f = c->feat_init > 1 ? c->behind_f + p->ema * (behind - c->behind_f) : behind;
        c->feat_init = 2;
    }

    /* L3b 가림: 손이 멈춘 채로 (2D 가림 또는 뒤에서 보기)가 이어지면 손 반대쪽 옆에서 보도록 */
    int still = hand_still(c);
    if (p->light_mode > 3.5) { cover_update(c, ft, f->t_cap_ms); return; }          /* 4 */
    if (p->light_mode > 1.5) { seek_update(c, ft, still, f->t_cap_ms); return; }   /* 2, 3 */
    if (p->light_mode > 0) { light_update(c, ft, still); return; }
    int occluded = c->occ_f > p->occ_trigger || c->behind_f > p->behind_deg;
    if (occluded && still) c->occ_count++;
    else if (!still || (c->occ_f < p->occ_goal && c->behind_f < p->behind_deg * 0.6)) c->occ_count = 0;
    if (c->occ_count >= p->occ_confirm && fabs(c->yaw_pref) < p->side_deg - 1e-6 && !c->side_hold) {
        double s = p->side_sign * sgn(ft->work_x - ft->center_x);   /* 손이 왼쪽이면 +1: 카메라를 오른쪽으로 (side_sign 1) */
        if (s == 0) s = 1;
        if (p->side_release_deg > 0) {                         /* 방향은 이번 추적 동안 한 번만 정한다 */
            if (c->side_dir == 0) c->side_dir = s;
            s = c->side_dir;
            c->side_yaw0 = c->yaw_eff_t;  c->side_pit0 = c->pit_eff_t;
        }
        c->yaw_pref = -s * p->yaw_sign * p->side_deg;
        c->occ_count = 0;
    }
    if (p->side_release_deg > 0) {
        /* 손이 다른 곳으로 크게 옮겼을 때만 푼다 (작업 중 손 흔들림으로는 안 풀림).
         * 몸통이 움직이는 동안의 목표 변화는 환산 비율(kb, ka) 오차 때문이라 기준점을 같이 옮긴다. */
        if (fabs(c->j.vel[J_BASE]) > 1.0 || fabs(c->j.vel[J_ARM]) > 1.0) {
            c->side_yaw0 = c->yaw_eff_t;  c->side_pit0 = c->pit_eff_t;
        }
        if (fabs(c->yaw_pref) > p->side_default_deg + 1e-6 &&
            hypot(c->yaw_eff_t - c->side_yaw0, c->pit_eff_t - c->side_pit0) > p->side_release_deg)
            c->yaw_pref = 0.0;
        side_default(c, ft);
        return;
    }
    /* 손이 한동안 움직이면 옆보기를 풀고 다시 판단.
     * 몸통이 움직이는 동안의 목표 변화는 환산 비율 오차 때문이라 손의 움직임으로 세지 않는다. */
    int body_moving = fabs(c->j.vel[J_BASE]) > 1.0 || fabs(c->j.vel[J_ARM]) > 1.0;
    if (still) c->move_count = 0;
    else if (!body_moving) c->move_count++;
    if (c->move_count >= p->still_frames && fabs(c->yaw_pref) > p->side_default_deg + 1e-6) c->yaw_pref = 0.0;
    side_default(c, ft);
}

/* 매 주기: 몸통 목표 적분, 헤드 목표 다시 계산 */
static void track_tick(LampCtrl *c, double dt)
{
    const LampParams *p = &c->p;
    Joints *j = &c->j;

    /* BASE: 헤드 요를 yaw_pref 근처로 */
    double yh = head_yaw_goal(c) - p->home[J_HYAW];
    double e = yh - c->yaw_pref;
    double rate_b = 0;
    if (c->light_goto && fabs(e) < 1.0) c->light_goto = 0;          /* 새 위치에 도착: 이제부터는 머묾 (데드밴드) */
    double db = (c->base_align || c->light_goto) ? 0.0 : p->yaw_db_deg;
    if (fabs(e) > db)
        rate_b = p->base_follow_sign * p->k_off * (e - sgn(e) * db) / p->kb;
    rate_b = clampd(rate_b, -p->body_vmax, p->body_vmax);

    /* ARM: 헤드 피치 여유가 우선, 아니면 거리 */
    double ph = head_pit_goal(c) - p->home[J_HPIT];
    double rate_a = 0;
    if (fabs(ph) > p->pit_relief_deg) {
        double ex = ph - sgn(ph) * p->pit_relief_deg;
        rate_a = p->mid_follow_sign * p->k_off * 2.0 * ex / p->ka;
        if (-p->arm_up_sign * rate_a > 0 && -p->arm_up_sign * (j->goal[J_ARM] - p->home[J_ARM]) >= p->relief_fwd_max)
            rate_a = 0;                                       /* 헤드 피치 여유로는 relief_fwd_max 넘게 숙이지 않음 */
    } else if (c->dist_active && c->palm_f > 1e-3
               && !(p->light_mode > 2.5 && c->seek_st != 0 && c->palm_f > 0.25 && c->palm_f < 0.75)) {
        /* (모드 3 찾는 중에는 거리를 바꾸지 않음: 넓이 비교가 거리 변화에 흔들리지 않게. 아주 멀거나 가까우면 예외) */
        double lr = log(c->palm_f / p->p_mid);
        if (c->feat.in_view < p->in_view_min && lr < 0.15) lr = 0.15;   /* 손바닥이 잘리면 올림 */
        if (lr < 0 && c->shrink_lock) lr = 0;   /* 갑자기 작아진 손: 다가가지 않음 (멀어지는 쪽은 막지 않음) */
        if (lr < 0 && c->app_lock) lr = 0;      /* 숙여도 손이 안 커짐: 다가가지 않음 */
        if (lr < 0 && p->approach_max_deg > 0
            && -p->arm_up_sign * (j->goal[J_ARM] - p->home[J_ARM]) >= p->approach_max_deg) lr = 0;   /* 너무 낮게 내려가지 않음 */
        rate_a = p->arm_up_sign * ((lr < 0 && p->k_dist_in > 0) ? p->k_dist_in : p->k_dist) * lr;
    }
    rate_a = clampd(rate_a, -p->body_vmax, p->body_vmax);

    joints_set_goal(j, p, J_BASE, j->goal[J_BASE] + rate_b * dt);
    joints_set_goal(j, p, J_ARM,  j->goal[J_ARM]  + rate_a * dt);
    joints_set_goal(j, p, J_HYAW, head_yaw_goal(c));
    joints_set_goal(j, p, J_HPIT, head_pit_goal(c));
}

void lamp_step(LampCtrl *c, int64_t now_ms, double dt, LampOutput *o)
{
    const LampParams *p = &c->p;
    LampState prev = c->st;

    if (c->homing || now_ms < c->start_until_ms) {
        /* 종료 복귀, 또는 시작 직후: 인식과 상관없이 홈(90)으로만 */
        c->st = ST_IDLE;
        if (!c->homing)
            for (int i = 0; i < LAMP_NJ; i++) joints_set_goal(&c->j, p, i, p->home[i]);
    } else if (c->fault) {
        if (prev != ST_FAULT)
            for (int i = 0; i < LAMP_NJ; i++) c->j.goal[i] = c->j.cmd[i];   /* 모터가 안 따라옴: 그 자리에 멈춤 */
        c->st = ST_FAULT;
    } else if (!c->have_frame || now_ms - c->last_frame_ms > p->t_stale_ms) {
        c->st = ST_SAFE;
    } else if (c->new_frame) {
        const Hand *hd = pick_hand(c);
        HandFeat ft;
        features_compute(hd, c->fr.w, c->fr.h, p, &ft);
        if (ft.valid) {
            if (c->pinch && ft.pinch_ratio > p->pinch_off) c->pinch = 0;
            else if (!c->pinch && ft.pinch_ratio < p->pinch_on) c->pinch = 1;
        } else {
            c->pinch = 0;
            c->has_prev = 0;
        }
        int engaged = ft.valid && (p->require_pinch < 0.5 || c->pinch);
        if (engaged) {
            if (c->st == ST_IDLE || c->st == ST_SAFE) {
                /* 새로 추적 시작: 지금 명령 각도에서 출발.
                 * HOLD(잠깐 놓침)에서 돌아올 때는 거리/옆보기 상태를 그대로 이어 간다. */
                for (int i = 0; i < LAMP_NJ; i++) c->j.goal[i] = c->j.cmd[i];
                c->dist_active = 0;  c->dist_count = 0;  c->occ_count = 0;
                c->feat_init = 0;  c->hist_n = 0;  c->yaw_pref = 0.0;  c->move_count = 0;
                c->shrink_lock = 0;  memset(c->palm_ht, 0, sizeof(c->palm_ht));  c->side_dir = 0;  c->light_set = 0;  c->light_goto = 0;
                c->seek_st = 0;  c->occ_wn = 0;  c->seek_cool_ms = 0;  c->seek_done = 0;
                c->cv_st = 0;  c->cv_hits = 0;  c->cv_init = 0;  c->cv_cool_ms = 0;  c->sl_t0 = 0;  c->cv_hold = 0;  c->sd_cnt = 0;
                c->app_lock = 0;  c->app_palm0 = 0;  c->side_hold = 0;  c->base_align = 0;
            }
            c->st = ST_TRACK;
            c->feat = ft;
            c->last_seen_ms = now_ms;
            track_frame(c, &ft);
        } else if (c->st == ST_TRACK || c->st == ST_HOLD) {
            c->st = (now_ms - c->last_seen_ms > p->t_lost_ms) ? ST_IDLE : ST_HOLD;
        } else {
            c->st = ST_IDLE;
        }
        c->new_frame = 0;
    } else if (c->st == ST_SAFE) {
        c->st = ST_IDLE;
    } else if (c->st == ST_HOLD && now_ms - c->last_seen_ms > p->t_lost_ms) {
        c->st = ST_IDLE;
    }

    switch (c->st) {
    case ST_TRACK:
        track_tick(c, dt);
        break;
    case ST_SAFE:
        if (prev != ST_SAFE)
            for (int i = 0; i < LAMP_NJ; i++) c->j.goal[i] = c->j.cmd[i];   /* 그 자리에 멈춤 */
        break;
    case ST_IDLE:
        /* 넓게 보기: 손을 오래 못 찾으면 팔을 올리고 헤드를 바로 아래로 (시야가 넓어짐).
         * search_arm은 arm_up_sign +1 기준 각도. 실물처럼 팔 방향이 반대(-1)면 홈 반대쪽으로 바꿔 올린다. */
        if (!c->homing && p->search_arm > 0 && now_ms - c->last_seen_ms > p->search_ms) {
            joints_set_goal(&c->j, p, J_ARM, p->home[J_ARM] + p->arm_up_sign * (p->search_arm - p->home[J_ARM]));
            joints_set_goal(&c->j, p, J_HPIT, p->home[J_HPIT]);
            joints_set_goal(&c->j, p, J_HYAW, p->home[J_HYAW]);
            if (p->idle_base_home > 0.5) joints_set_goal(&c->j, p, J_BASE, p->home[J_BASE]);
        }
        break;
    default:
        break;                                  /* HOLD: 목표 유지 */
    }

    joints_step(&c->j, p, dt, now_ms);
    c->led = (c->st == ST_TRACK || c->st == ST_HOLD) ? (int)p->led_on : (int)p->led_idle;

    if (o) {
        memcpy(o->cmd, c->j.cmd, sizeof(o->cmd));
        o->led = c->led;
        o->state = c->st;
        o->feat = c->feat;
        o->yaw_eff_t = c->yaw_eff_t;  o->pit_eff_t = c->pit_eff_t;  o->yaw_pref = c->yaw_pref;
        o->dist_active = c->dist_active;  o->occ_count = c->occ_count;
        o->occ_f = c->occ_f;  o->palm_f = c->palm_f;  o->behind_f = c->behind_f;  o->tilt_f = c->tilt_f;
        o->cov_f = c->cov_f;  o->cv_sign = c->cv_sign;
        o->latency_ms = c->latency_ms;
    }
}

void lamp_go_home(LampCtrl *c)
{
    c->st = ST_IDLE;
    c->homing = 1;
    for (int i = 0; i < LAMP_NJ; i++) joints_set_goal(&c->j, &c->p, i, c->p.home[i]);
}
