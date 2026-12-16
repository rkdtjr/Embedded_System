/*
 * lamp.h - 무영 스탠드 제어 코어 (OS에 의존하지 않는 부분)
 *
 * 코어는 스레드, 소켓, 시리얼, 시계를 쓰지 않는다. 시간은 호출하는 쪽이 넘겨준다.
 * 그래서 같은 코어를 Raspberry Pi 실행 파일(pi_main.c)과 시뮬 구동기(sim_main.c)가 함께 쓴다.
 *
 *   L4 행동    control.c  상태 머신 (IDLE / TRACK / HOLD / SAFE)
 *   L3a 조준   control.c  헤드로 목표를 화면 중앙에 (지연 보정)
 *   L3b 몸통   control.c  ARM으로 손과의 거리, BASE로 보는 방향(가림 회피)과 헤드 여유
 *   L2 관절    joint.c    제한, 속도/가속 제한, 명령 기록
 *   특징       features.c 랜드마크 -> 손바닥 크기, 핀치, 작업 지점, 가림 비율
 *   메시지     vision_msg.c  Python -> C 인식 메시지 파싱
 *
 * 각도 단위는 서보 각도(도)이고 90이 홈이다. 관절 번호는 Pico 출력 순서와 같다.
 */
#ifndef LAMP_H
#define LAMP_H

#include <stdint.h>

#define LAMP_NJ        4
#define LAMP_MAX_HANDS 2
#define LAMP_NLM       21
#define LAMP_HIST      64          /* 명령 기록 길이 (50 Hz에서 약 1.3 s) */

enum { J_BASE = 0, J_ARM = 1, J_HPIT = 2, J_HYAW = 3 };

/* ---------- 인식 메시지 ---------- */
typedef struct { float x, y, z; } Lm;               /* x, y 픽셀(원본, 반전 없음), z 상대 깊이(MediaPipe 형식) */
typedef struct { float score; char side; Lm p[LAMP_NLM]; } Hand;
typedef struct {
    long    seq;
    int64_t t_cap_ms;                                /* 촬영 시각 (monotonic ms) */
    int     w, h, n;
    Hand    hands[LAMP_MAX_HANDS];
} VisionFrame;

/* "V1 <seq> <t_cap_ms> <W> <H> <n> [<score> <L|R> <x0> <y0> <z0> ... <z20>]..." 0이면 성공 */
int vision_parse(const char *line, VisionFrame *f);

/* ---------- 파라미터 ---------- */
typedef enum { TARGET_PINCH = 0, TARGET_PALM = 1 } TargetMode;

typedef struct {
    /* L2 관절 */
    double home[LAMP_NJ], min[LAMP_NJ], max[LAMP_NJ];
    double vmax[LAMP_NJ], amax[LAMP_NJ];            /* 도/초, 도/초^2 */

    /* 방향 부호 (YunJJ shadowless_ctrl.c) + ARM_UP_SIGN */
    double yaw_sign, pitch_sign, base_follow_sign, mid_follow_sign, arm_up_sign;
    double kb, ka;            /* BASE 1도 / ARM 1도가 영상을 움직이는 양 (헤드 1도 대비) */

    double fovy_deg;          /* 카메라 수직 화각 */

    /* L4 켜기 */
    double require_pinch;     /* 1이면 핀치할 때만 추적 */
    double pinch_on, pinch_off, min_score;
    double t_stale_ms, t_lost_ms;

    /* 목표 */
    double target_mode;       /* TargetMode */
    double work_ahead;        /* 작업 지점: 핀치 중점에서 검지 방향으로 몇 배(x palm_px) 앞 */

    /* L3a 조준 */
    double aim_gain, aim_deadband_deg;
    double servo_lag_ms;
    double shrink_ratio;      /* 손바닥이 shrink_ms_win 안에 이 비율 아래로 줄면 잘못 잡은 것으로 봄 (0이면 끔) */
    double shrink_win_ms, shrink_lock_ms;
    double side_release_deg;  /* >0: 옆보기는 손이 이 각도 넘게 옮겨야 풀림, 방향은 손을 놓칠 때까지 유지. 0: 손이 잠깐 움직이면 풀림 */
    /* servo_lag_ms: 명령 뒤 서보가 실제로 따라오기까지 걸리는 시간. 촬영 순간 자세를 이만큼 이전 명령으로 본다 */
    double aim_blend;         /* 조준점: 작업 지점(0) ~ 손바닥 중심(1) 사이 */
    double search_arm, search_ms;  /* 손을 못 찾으면 이 ARM 각도로 올려 넓게 봄 (0이면 끔). arm_up_sign +1 기준, -1이면 홈 반대쪽 */

    /* L3b 거리 (손바닥 크기 / 영상 높이) */
    double p_lo, p_hi, p_mid, p_tol, k_dist, dist_confirm, in_view_min;
    /* 다가가기(팔 숙이기) 완화. 모두 0이면 끔 */
    double k_dist_in;          /* 다가갈 때 이득 (0이면 k_dist). 물러날 때는 k_dist */
    double approach_max_deg;   /* 거리 맞추기로는 홈에서 이 각도 넘게 숙이지 않음 (헤드 여유 확보는 예외) */
    double approach_check_deg; /* 이만큼 숙일 때마다 손바닥이 approach_min_gain배 넘게 커졌는지 확인 */
    double approach_min_gain;  /* 못 미치면 숙여도 소용없다고 보고 다가가기를 멈춤 */
    double approach_retry_ms;  /* 멈춘 뒤 손이 옮기거나(옆으로, 크기 20%) 이 시간이 지나면 다시 시도 */
    double approach_turn;      /* 1: 숙여도 안 커지면 멈추기 전에 받침을 손 쪽으로 돌리면서 계속 숙여 봄 (옆보기 양보 -> 정렬) */
    double size_inframe_only;  /* 1이면 손 크기를 화면 안 뼈로만 잰다 */

    /* L3b 가림 */
    double work_r, finger_w, z_margin, occ_trigger, occ_goal, occ_confirm;
    double still_deg, still_frames, side_deg, behind_deg;
    double side_sign;         /* 옆보기 방향 부호. 시뮬 +1, 실물은 반대(-1): 오른손이면 왼쪽에서 비추도록 */
    double light_mode;        /* 1: 손 벡터에 수직인 평면 위, 2: 가림이 최소인 곳을 찾아감,
                                 3: 검지 뿌리(5)와 새끼 뿌리(17)가 일직선으로 겹쳐 보이는 곳을 찾아감 (모두 옆보기·가림 판단 대신) */
    /* light_mode 4: 작업 영역 덮임. 작업 영역 = 핀치에서 검지 방향으로 light_ahead x 손바닥 앞, 반지름 light_r x 손바닥.
     * 화면에서 손(손바닥 다각형 + 손가락 뼈, 집는 두 손가락 끝마디 제외)이 덮은 비율(cover)과
     * 덮인 부분이 좌우 어느 쪽에 치우쳤는지(cover_dx)를 보고, 카메라를 반대쪽으로 한 번에 옮긴다. */
    double light_ahead, light_r;
    double cover_on, cover_off;        /* 이보다 많이 덮이면 시작 / 이보다 적으면 충분 (멈춤) */
    double cover_frames;               /* cover_on을 넘는 프레임이 이만큼 이어져야 시작 */
    double cover_gain;                 /* 한 번에 옮기는 각 = cover_gain x 덮임 (도), [cover_min_step, cover_max_step] */
    double cover_min_step, cover_max_step;
    /* 안전 */
    double edge_px;                    /* 작업 지점이 화면 가장자리 이 안쪽에 없으면 손바닥 중심을 대신 조준 (0: 끔) */
    double stall_ms, stall_deg, stall_px;   /* stall_ms 동안 헤드 명령이 stall_deg 넘게 움직였는데 손이 화면에서 stall_px
                                               안쪽만 움직이고 가운데서 떨어져 있으면 모터가 안 따라오는 것: FAULT (0: 끔) */
    double idle_base_home;             /* 1: 손을 오래 놓치면 받침도 홈으로 */
    double relief_fwd_max;
    double start_home_ms;              /* 시작할 때 모든 서보를 홈(90)에 두고 이만큼 기다린 뒤 추적 시작 */             /* 헤드 피치 여유 때문에 팔이 앞으로 숙일 수 있는 최대 (홈에서 도) */
    double line_b;            /* light_mode 3: 검지 뿌리(5)와 일직선으로 맞출 점 (17 새끼 뿌리, 9 중지 뿌리) */
    double palm_sign;         /* 손바닥/손등 판단 부호. 반대로 나오면 -1 (MediaPipe 왼손/오른손 표시는 거울 영상 기준) */
    double light_step_deg;    /* light_mode 2: 한 번에 옮겨 보는 각 */
    double light_occ_on, light_occ_off;   /* light_mode 2: 가림이 이보다 크면 찾기 시작, 이보다 작아지면 그만 */
    double light_bias_deg;    /* light_mode: 손 벡터가 책상과 이루는 각의 최솟값 (0: 평평한 손이면 바로 위) */
    double light_max_deg;     /* light_mode: 옆으로 비키는 최대 각 */
    double light_hyst_deg;    /* light_mode: 새 위치가 이만큼 넘게 다를 때만, 손이 멈췄을 때 옮김 */
    double side_default_deg;  /* >0: 평소에도 이 각도만큼 옆에서 비춤 (방향은 손 모양으로 자동). 가림이면 side_deg까지 */

    /* L3b 헤드 여유 */
    double yaw_db_deg, k_off, pit_relief_deg;

    double body_vmax;         /* 몸통 계획 속도 (도/초), L2 vmax보다 낮게 */
    double ema;               /* 특징 저역 통과 계수 (0~1, 클수록 새 값 비중) */

    double led_on, led_idle;
} LampParams;

void lamp_params_default(LampParams *p);
/* 이름으로 파라미터 설정 ("p_lo", "min1" 등). 0이면 성공 */
int  lamp_param_set(LampParams *p, const char *name, double value);
void lamp_params_print(const LampParams *p, void (*out)(const char *line, void *ctx), void *ctx);

/* ---------- 특징 ---------- */
typedef struct {
    int   valid;
    float palm_px, palm_ratio, pinch_ratio, occlusion;
    float work_x, work_y, center_x, center_y;
    int   in_view;
    float tilt_deg;   /* 손바닥 -> 작업 지점이 카메라에서 멀어지는 각 (도, +: 손끝이 더 멂). has_z일 때만 */
    int   has_z;      /* 깊이(z)가 있는 추적기인가 (MediaPipe 1, 팀 릴리즈 모델 0) */
    float hand_area;  /* 손 21점 볼록 껍질 넓이 / 화면 높이^2 */
    float palm_area;  /* 손바닥 다각형(손목, 엄지 뿌리, 손가락 뿌리 4개) 넓이 / 화면 높이^2 */
    int   palm_up;    /* 1: 손바닥이 카메라 쪽, 0: 손등, -1: 옆으로 섬(판단 안 함) */
    float cover, cover_dx, cover_x, cover_y;   /* light_mode 4: 작업 영역 덮임 비율, 덮인 쪽(-1 왼쪽 ~ +1 오른쪽), 작업 영역 중심 */
    float line_ratio; /* 화면 속 검지 뿌리(5)-새끼 뿌리(17)의 좌우 거리 x1.4 / 손바닥 길이. 0이면 좌우로 겹침
                         (받침은 카메라를 좌우로만 옮겨서 위아래 차이는 보지 않음) */
} HandFeat;

void features_compute(const Hand *hd, int w, int h, const LampParams *p, HandFeat *out);

/* ---------- L2 관절 ---------- */
typedef struct {
    double cmd[LAMP_NJ], vel[LAMP_NJ], goal[LAMP_NJ];
    int64_t hist_t[LAMP_HIST];
    double  hist_q[LAMP_HIST][LAMP_NJ];
    int     hist_n, hist_i;
} Joints;

void joints_init(Joints *j, const LampParams *p);
void joints_set_goal(Joints *j, const LampParams *p, int i, double deg);
void joints_step(Joints *j, const LampParams *p, double dt, int64_t now_ms);
/* t_ms 시점의 명령 각도 (기록에서 찾음) */
void joints_at(const Joints *j, int64_t t_ms, double q[LAMP_NJ]);

/* ---------- L4 + L3 제어 ---------- */
typedef enum { ST_IDLE = 0, ST_TRACK, ST_HOLD, ST_SAFE, ST_FAULT } LampState;   /* FAULT: 모터가 명령을 안 따라옴 -> 멈춤 */

typedef struct {
    double cmd[LAMP_NJ];
    int    led;
    int    state;
    HandFeat feat;            /* 이번 주기에 쓴 손 특징 (기록용) */
    double yaw_eff_t, pit_eff_t, yaw_pref;
    int    dist_active, occ_count;
    double occ_f, palm_f, behind_f, tilt_f, cov_f, cv_sign;
    int64_t latency_ms;
} LampOutput;

typedef struct {
    LampParams p;
    Joints     j;
    LampState  st;

    VisionFrame fr;           /* 마지막 프레임 */
    int     have_frame, new_frame;
    int64_t last_frame_ms, last_seen_ms;
    float   palm_h[16];       /* 최근 손바닥 크기(원값)와 촬영 시각: 갑자기 작아졌는지 보기 */
    int64_t palm_ht[16];
    int     palm_hi;
    int     shrink_lock;      /* 갑자기 작아진 뒤 다가가기 멈춤 */
    int64_t shrink_ms;
    double  app_arm0, app_palm0;  /* 다가가기 확인 기준: 그때의 팔 목표와 손바닥 크기 (app_palm0 0이면 기준 없음) */
    int     app_lock;             /* 숙여도 손이 안 커져서 다가가기를 멈춤 */
    int64_t app_lock_ms;
    double  app_yaw0, app_pit0;   /* 멈췄을 때의 조준 목표 (손이 옮겼는지 보기) */
    int     side_hold;            /* 거리 맞추는 동안 옆보기 양보 (받침이 손 쪽으로) */
    int     base_align;           /* 거리 맞추는 동안 받침을 손 정면에 정확히 맞춤 (데드밴드 0) */

    int     pinch;            /* 핀치 히스테리시스 상태 */
    float   prev_cx, prev_cy; int has_prev;

    /* L3a: 목표 방향 (헤드 + 몸통 환산, 홈 기준 도) */
    int     aim_valid;
    double  yaw_eff_t, pit_eff_t;
    double  hist_yaw[32], hist_pit[32]; int hist_n, hist_i;   /* 손 멈춤 판정용 */

    /* L3b */
    double  palm_f, occ_f, behind_f; int feat_init;
    int     move_count;
    int     homing;           /* 종료 복귀 중: 상태 머신을 건너뛰고 홈으로만 */
    int     dist_active, dist_count;
    int     occ_count;
    double  yaw_pref;         /* 원하는 헤드 요 (도). 0이면 바로 위에서, 아니면 옆에서 봄 */
    double  side_dir;         /* 이번 추적에서 정한 옆보기 방향 (+1/-1, 0이면 아직 안 정함) */
    double  side_yaw0, side_pit0;   /* 옆보기를 켰을 때의 조준 목표 (손이 얼마나 옮겼는지 재는 기준) */
    double  look_x, look_y;   /* 카메라가 보는 방향의 기울기 (영상 좌표, 도) */
    double  tilt_f;           /* tilt_deg 저역 통과 */
    int     light_set;        /* light_mode: 이번 추적에서 위치를 정했나 */
    int     light_goto;       /* light_mode: 새 위치로 가는 중 (받침 데드밴드 없이 끝까지 감) */
    /* light_mode 2: 가림 최소 찾기 */
    int     seek_st, seek_tried, seek_n, occ_wi, occ_wn;
    double  seek_dir, seek_best_pref, seek_best_j, seek_acc, seek_yaw0, seek_pit0;
    int64_t seek_t0, seek_cool_ms;
    int     seek_done, seek_palm;
    /* light_mode 4 */
    int     cv_st, cv_hits, cv_n, cv_moves, cv_flipped, cv_init;
    int     cv_hold, sd_cnt;             /* 덮임 조정 자리에 머무는 중 / 작업점 쪽 판단이 바뀌어 이어진 프레임 */
    double  cv_hold_y, cv_hold_p, cv_hold_j;   /* 머무는 자리와 그때의 덮임 */
    double  cv_sign, cv_dir, cv_j0, cv_pref0, cv_acc, cv_mag, cv_best_pref, cv_best_j, cov_f, cdx_f;
    int64_t cv_t0, cv_cool_ms;
    /* 모터 안 따라옴 감지 */
    int     fault;
    int64_t start_until_ms;
    int64_t sl_t0;
    double  sl_cmd, sl_y, sl_p, sl_x0, sl_y0, sl_xmin, sl_xmax, sl_ymin, sl_ymax, sl_off;   /* light_mode 3: 이 자리에서 찾기를 마쳤나, 찾기를 시작할 때 손바닥/손등 */
    float   occ_win[16];      /* 손이 멈춰 있는 동안의 최근 가림 (평균으로 시작 판단) */

    HandFeat feat;
    int64_t latency_ms;
    int     led;
} LampCtrl;

void lamp_init(LampCtrl *c, const LampParams *p, int64_t now_ms);
void lamp_on_frame(LampCtrl *c, const VisionFrame *f, int64_t now_ms);
void lamp_step(LampCtrl *c, int64_t now_ms, double dt, LampOutput *out);
/* 종료: 홈을 목표로. 이후 lamp_step을 몇 번 더 불러 천천히 복귀 */
void lamp_go_home(LampCtrl *c);

const char *lamp_state_name(int st);

/* ---------- 방향 부호 보정 (calib.c) ----------
 * 손을 책상에 가만히 두면 관절을 하나씩 조금 움직였다 돌아오며, 화면 속 손바닥이 밀리는 방향으로
 * yaw_sign, pitch_sign, base_follow_sign, mid_follow_sign, arm_up_sign, kb, ka를 잰다. */
typedef struct {
    int     stage, ji;                 /* 단계, 지금 움직이는 관절 순번 */
    int64_t t0, hand_ms, seen_since;
    Joints  j;
    double  step[LAMP_NJ];             /* 관절마다 움직여 볼 각도 */
    double  sx, sy, sp; int n;         /* 측정 누적: 손바닥 중심(px), log 손바닥 크기 */
    double  cx, cy, cp;                /* 마지막 손 */
    double  ref_x, ref_y, ref_p;       /* 움직이기 전 기준 */
    double  mov_x, mov_y, mov_p;       /* 움직였을 때 */
    double  dx[LAMP_NJ], dy[LAMP_NJ], dp[LAMP_NJ], drift[LAMP_NJ];
    double  fpx;
    int     done, failed;
    char    msg[160];
} Calib;

void calib_init(Calib *k, const LampParams *p, int64_t now_ms);
void calib_on_frame(Calib *k, const LampParams *p, const VisionFrame *f, int64_t now_ms);
/* 매 주기. cmd에 관절 명령을 채운다. 끝나면 k->done 또는 k->failed */
void calib_step(Calib *k, const LampParams *p, int64_t now_ms, double dt, double cmd[LAMP_NJ]);
/* 결과를 파라미터 파일 형식 줄로 (부호를 못 정한 것은 주석으로) */
void calib_report(const Calib *k, const LampParams *p, void (*out)(const char *line, void *ctx), void *ctx);
/* 결과 부호 (0이면 못 정함). 이름: yaw_sign, pitch_sign, base_follow_sign, mid_follow_sign, arm_up_sign, kb, ka */
double calib_result(const Calib *k, const char *name);

#endif
