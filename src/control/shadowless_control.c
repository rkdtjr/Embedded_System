/*
 * shadowless_control.c
 *
 * Pure C implementation of 4-axis hardware v7 kinematics, wrist aiming IK,
 * sphere-intersection J1/J2 base pose planning, and image-space lighting control.
 */
#include "shadowless_control.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double DEG_TO_RAD = M_PI / 180.0;
static const double RAD_TO_DEG = 180.0 / M_PI;

/* Hardware v7 mechanical and optical constants */
static const double SHOULDER_HEIGHT_M   = 0.280;
static const double FRONT_LINK_M        = 0.230;
static const double EMITTER_OFFSET_M[3] = { 0.0, -0.010, -0.020 };
static const double CAMERA_OFFSET_M[3]  = { 0.0,  0.010, -0.020 };
static const double CAMERA_FOVY_DEG     = 41.0;
static const double SPEED_LIMIT_DEG_S   = 45.0;

static const double JOINT_LO_DEG[SL_NUM_JOINTS] = { -90.0, -30.0, -60.0, -60.0 };
static const double JOINT_HI_DEG[SL_NUM_JOINTS] = {  90.0,  45.0,  60.0,  60.0 };

/* Controller constants */
static const double MIN_ELEVATION_RAD   = 35.0 * (M_PI / 180.0);
static const double BASE_RATE_DEG_S     = 25.0;
static const double BASE_GAIN           = 3.0;
static const double NORMAL_TAU_S        = 0.2;
static const double SIZE_EMA            = 0.3;
static const double AIM_GAIN_DEG_S      = 60.0;
static const double AIM_START           = 0.05;
static const double AIM_STOP            = 0.02;
static const double MOVE_START_DEG      = 2.0;
static const double MOVE_STOP_DEG       = 0.5;
static const int    PLAN_ARC_SAMPLES    = 36;
static const double PLAN_SWITCH_MARGIN  = 0.05;
static const double PLAN_SWITCH_RATIO   = 0.15;
static const double WORK_TAU_S          = 0.25;
static const double DROPOUT_HOLD_S      = 0.4;
static const double DISTANCE_HOLD_S     = 0.5;
static const double SHRINK_RATIO        = 0.55;
static const double SHRINK_WINDOW_S     = 0.3;
static const double SHRINK_LOCK_S       = 2.0;

static inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline double vec3_dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline double vec3_norm(const double a[3]) {
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

static void vec3_cross(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c]
                         + A[r * 3 + 1] * B[1 * 3 + c]
                         + A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

static void mat3_mul_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

static void mat3_t_mul_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[3] * v[1] + M[6] * v[2];
    out[1] = M[1] * v[0] + M[4] * v[1] + M[7] * v[2];
    out[2] = M[2] * v[0] + M[5] * v[1] + M[8] * v[2];
}

static void rot_x(double rad, double R[9]) {
    double c = cos(rad), s = sin(rad);
    R[0] = 1.0; R[1] = 0.0; R[2] = 0.0;
    R[3] = 0.0; R[4] = c;   R[5] = -s;
    R[6] = 0.0; R[7] = s;   R[8] = c;
}

static void rot_y_neg(double rad, double R[9]) {
    double c = cos(rad), s = sin(rad);
    R[0] = c;   R[1] = 0.0; R[2] = -s;
    R[3] = 0.0; R[4] = 1.0; R[5] = 0.0;
    R[6] = s;   R[7] = 0.0; R[8] = c;
}

static void rot_z(double rad, double R[9]) {
    double c = cos(rad), s = sin(rad);
    R[0] = c;   R[1] = -s;  R[2] = 0.0;
    R[3] = s;   R[4] = c;   R[5] = 0.0;
    R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;
}

SlControllerConfig sl_default_config(void) {
    SlControllerConfig cfg;
    cfg.target_mm = 320.0;
    cfg.tolerance_mm = 20.0;
    cfg.speed_deg_s = SPEED_LIMIT_DEG_S;
    cfg.camera_yaw_deg = 180.0;
    return cfg;
}

void sl_forward_kinematics(const double q_rad[SL_NUM_JOINTS], double camera_yaw_deg, SlKinematics *out) {
    memcpy(out->q_rad, q_rad, sizeof(out->q_rad));
    out->p_shoulder[0] = 0.0;
    out->p_shoulder[1] = 0.0;
    out->p_shoulder[2] = SHOULDER_HEIGHT_M;

    double Rz1[9], Ryn2[9], Rx3[9], Ryn4[9], tmp[9];
    rot_z(q_rad[0], Rz1);
    rot_y_neg(q_rad[1], Ryn2);
    mat3_mul(Rz1, Ryn2, out->R_arm);

    out->p_head[0] = out->R_arm[0] * FRONT_LINK_M;
    out->p_head[1] = out->R_arm[3] * FRONT_LINK_M;
    out->p_head[2] = SHOULDER_HEIGHT_M + out->R_arm[6] * FRONT_LINK_M;

    rot_x(q_rad[2], Rx3);
    rot_y_neg(q_rad[3], Ryn4);
    mat3_mul(out->R_arm, Rx3, tmp);
    mat3_mul(tmp, Ryn4, out->R_head);

    double off[3];
    mat3_mul_vec(out->R_head, EMITTER_OFFSET_M, off);
    out->p_emitter[0] = out->p_head[0] + off[0];
    out->p_emitter[1] = out->p_head[1] + off[1];
    out->p_emitter[2] = out->p_head[2] + off[2];

    /* Optical axis local = (0, 0, -1) */
    out->emitter_axis[0] = -out->R_head[2];
    out->emitter_axis[1] = -out->R_head[5];
    out->emitter_axis[2] = -out->R_head[8];

    mat3_mul_vec(out->R_head, CAMERA_OFFSET_M, off);
    out->p_camera[0] = out->p_head[0] + off[0];
    out->p_camera[1] = out->p_head[1] + off[1];
    out->p_camera[2] = out->p_head[2] + off[2];

    static const double BASE_R_HEAD_CAM[9] = {
        0.0, -1.0,  0.0,
       -1.0,  0.0,  0.0,
        0.0,  0.0, -1.0
    };
    double R_head_cam[9];
    if (fabs(camera_yaw_deg) < 1e-9) {
        memcpy(R_head_cam, BASE_R_HEAD_CAM, sizeof(R_head_cam));
    } else {
        double Rz_cam[9];
        rot_z(camera_yaw_deg * DEG_TO_RAD, Rz_cam);
        mat3_mul(BASE_R_HEAD_CAM, Rz_cam, R_head_cam);
    }
    mat3_mul(out->R_head, R_head_cam, out->R_world_cam);
}

void sl_solve_wrist_aim(double q1_rad, double q2_rad, const double target_world[3],
                        SlWristAim *out) {
    double c1 = cos(q1_rad), s1 = sin(q1_rad);
    double c2 = cos(q2_rad), s2 = sin(q2_rad);

    /* R_arm = R_z(q1) * R_y(-q2) */
    double r00 = c1 * c2, r01 = -s1, r02 = -c1 * s2;
    double r10 = s1 * c2, r11 =  c1, r12 = -s1 * s2;
    double r20 = s2,      r21 = 0.0, r22 =  c2;

    double p_head[3] = {
        FRONT_LINK_M * r00,
        FRONT_LINK_M * r10,
        SHOULDER_HEIGHT_M + FRONT_LINK_M * r20
    };

    double q3_lo = JOINT_LO_DEG[2] * DEG_TO_RAD, q3_hi = JOINT_HI_DEG[2] * DEG_TO_RAD;
    double q4_lo = JOINT_LO_DEG[3] * DEG_TO_RAD, q4_hi = JOINT_HI_DEG[3] * DEG_TO_RAD;

    double q3_raw = 0.0, q4_raw = 0.0;
    double q3 = 0.0, q4 = 0.0;

    double vw0 = target_world[0] - p_head[0];
    double vw1 = target_world[1] - p_head[1];
    double vw2 = target_world[2] - p_head[2];
    double head_dist = sqrt(vw0 * vw0 + vw1 * vw1 + vw2 * vw2);
    if (head_dist >= 1e-6) {
        double inv_d = 1.0 / head_dist;
        double dw0 = vw0 * inv_d, dw1 = vw1 * inv_d, dw2 = vw2 * inv_d;
        double dx = r00 * dw0 + r10 * dw1 + r20 * dw2;
        double dy = r01 * dw0 + r11 * dw1 + r21 * dw2;
        double dz = r02 * dw0 + r12 * dw1 + r22 * dw2;

        q4_raw = asin(clampd(dx, -1.0, 1.0));
        q3_raw = atan2(dy, -dz);
        q3 = clampd(q3_raw, q3_lo, q3_hi);
        q4 = clampd(q4_raw, q4_lo, q4_hi);
    }

    double c3 = cos(q3), s3 = sin(q3);
    double c4 = cos(q4), s4 = sin(q4);
    double ex = EMITTER_OFFSET_M[0], ey = EMITTER_OFFSET_M[1], ez = EMITTER_OFFSET_M[2];
    double ox = c4 * ex - s4 * ez;
    double oy = -s3 * s4 * ex + c3 * ey - s3 * c4 * ez;
    double oz = c3 * s4 * ex + s3 * ey + c3 * c4 * ez;
    out->p_emitter[0] = p_head[0] + r00 * ox + r01 * oy + r02 * oz;
    out->p_emitter[1] = p_head[1] + r10 * ox + r11 * oy + r12 * oz;
    out->p_emitter[2] = p_head[2] + r20 * ox + r21 * oy + r22 * oz;

    double ax = s4, ay = s3 * c4, az = -c3 * c4;
    out->emitter_axis[0] = r00 * ax + r01 * ay + r02 * az;
    out->emitter_axis[1] = r10 * ax + r11 * ay + r12 * az;
    out->emitter_axis[2] = r20 * ax + r21 * ay + r22 * az;

    double to_t[3] = {
        target_world[0] - out->p_emitter[0],
        target_world[1] - out->p_emitter[1],
        target_world[2] - out->p_emitter[2]
    };
    double dist = vec3_norm(to_t);
    if (dist < 1e-6) {
        out->aim_error_rad = M_PI;
    } else {
        double cos_err = clampd(vec3_dot(out->emitter_axis, to_t) / dist, -1.0, 1.0);
        out->aim_error_rad = acos(cos_err);
    }
    out->q3_rad = q3;
    out->q4_rad = q4;
    out->feasible = (q3_raw >= q3_lo && q3_raw <= q3_hi && q4_raw >= q4_lo && q4_raw <= q4_hi);
}

static double candidate_cost(double q1_deg, double q2_deg, const double q_now_deg[SL_NUM_JOINTS],
                             const double work[3], const double *goal_world,
                             double target_m, double tol_m) {
    SlWristAim sol;
    sl_solve_wrist_aim(q1_deg * DEG_TO_RAD, q2_deg * DEG_TO_RAD, work, &sol);
    double d0 = sol.p_emitter[0] - work[0];
    double d1 = sol.p_emitter[1] - work[1];
    double d2 = sol.p_emitter[2] - work[2];
    double dist = sqrt(d0 * d0 + d1 * d1 + d2 * d2);

    /* Closed-form head-centered IK leaves ~atan(10mm/dist) emitter parallax (< 5 deg for dist > 120mm). */
    if (!sol.feasible || sol.aim_error_rad >= 5.0 * DEG_TO_RAD || d2 <= 0.03 || dist <= 0.12) {
        return INFINITY;
    }

    double miss = dist - target_m;
    double excess = fabs(miss) - tol_m;
    if (excess < 0.0) excess = 0.0;
    excess /= tol_m;

    double cost = 4.0 * excess * excess + 0.05 * (miss / tol_m) * (miss / tol_m);
    double q3_deg = sol.q3_rad * RAD_TO_DEG;
    double q4_deg = sol.q4_rad * RAD_TO_DEG;
    cost += 0.1 * (q3_deg * q3_deg + q4_deg * q4_deg) / 3600.0;
    double dq1 = (q1_deg - q_now_deg[0]) / 60.0;
    double dq2 = (q2_deg - q_now_deg[1]) / 60.0;
    cost += 0.3 * (dq1 * dq1 + dq2 * dq2);

    if (goal_world != NULL) {
        double denom = dist > 1e-9 ? dist : 1e-9;
        double cos_a = clampd((d0 * goal_world[0] + d1 * goal_world[1] + d2 * goal_world[2]) / denom, -1.0, 1.0);
        double align = acos(cos_a);
        double ratio = align / (30.0 * DEG_TO_RAD);
        cost += ratio * ratio;
    }
    return cost;
}

static void dir_to_base_deg(const double v[3], const double limits_lo[2], const double limits_hi[2],
                            double out_q[2]) {
    double n = vec3_norm(v);
    if (n < 1e-9) {
        out_q[0] = 0.0;
        out_q[1] = 0.0;
        return;
    }
    out_q[0] = clampd(atan2(v[1], v[0]) * RAD_TO_DEG, limits_lo[0], limits_hi[0]);
    out_q[1] = clampd(asin(clampd(v[2] / n, -1.0, 1.0)) * RAD_TO_DEG, limits_lo[1], limits_hi[1]);
}

static void consider_candidate(double q1_deg, double q2_deg, const double q_now_deg[SL_NUM_JOINTS],
                               const double work[3], const double *goal_world,
                               double target_m, double tol_m,
                               double *best_cost, double best_q[2]) {
    double c = candidate_cost(q1_deg, q2_deg, q_now_deg, work, goal_world, target_m, tol_m);
    if (c < *best_cost) {
        *best_cost = c;
        best_q[0] = q1_deg;
        best_q[1] = q2_deg;
    }
}

bool sl_plan_base_pose(const double q_now_deg[SL_NUM_JOINTS], const double work[3],
                       const double *goal_world, double target_m, double tol_m,
                       const double limits_lo[2], const double limits_hi[2],
                       const double *previous_q, double out_best[2]) {
    double best_cost = INFINITY;
    double best_q[2] = { 0.0, 0.0 };

    consider_candidate(q_now_deg[0], q_now_deg[1], q_now_deg, work, goal_world,
                       target_m, tol_m, &best_cost, best_q);
    double prev_cost = INFINITY;
    if (previous_q != NULL) {
        prev_cost = candidate_cost(previous_q[0], previous_q[1], q_now_deg, work, goal_world, target_m, tol_m);
        if (prev_cost < best_cost) {
            best_cost = prev_cost;
            best_q[0] = previous_q[0];
            best_q[1] = previous_q[1];
        }
    }

    /* Intersect arm sphere S(shoulder, L) with target-distance sphere S(work, R). */
    double d[3] = { work[0], work[1], work[2] - SHOULDER_HEIGHT_M };
    double D = vec3_norm(d);
    double L = FRONT_LINK_M;
    double R = target_m - EMITTER_OFFSET_M[2];

    if (D > 1e-6) {
        double u[3] = { d[0] / D, d[1] / D, d[2] / D };
        double a = (L * L - R * R + D * D) / (2.0 * D);

        if (fabs(a) < L) {
            double r = sqrt(fmax(0.0, L * L - a * a));
            double ref[3];
            if (goal_world != NULL) {
                memcpy(ref, goal_world, sizeof(ref));
            } else {
                double q1 = q_now_deg[0] * DEG_TO_RAD, q2 = q_now_deg[1] * DEG_TO_RAD;
                ref[0] = cos(q1) * cos(q2);
                ref[1] = sin(q1) * cos(q2);
                ref[2] = sin(q2);
            }
            double proj = vec3_dot(ref, u);
            double e1[3] = { ref[0] - proj * u[0], ref[1] - proj * u[1], ref[2] - proj * u[2] };
            double e1n = vec3_norm(e1);
            if (e1n < 1e-6) {
                double fb[3] = { fabs(u[2]) < 0.9 ? 0.0 : 1.0, 0.0, fabs(u[2]) < 0.9 ? 1.0 : 0.0 };
                double fproj = vec3_dot(fb, u);
                e1[0] = fb[0] - fproj * u[0];
                e1[1] = fb[1] - fproj * u[1];
                e1[2] = fb[2] - fproj * u[2];
                e1n = vec3_norm(e1);
            }
            e1[0] /= e1n; e1[1] /= e1n; e1[2] /= e1n;
            double e2[3];
            vec3_cross(u, e1, e2);

            for (int k = 0; k < PLAN_ARC_SAMPLES; k++) {
                double phi = (2.0 * M_PI * (double)k) / (double)PLAN_ARC_SAMPLES;
                double cp = cos(phi), sp = sin(phi);
                double v[3] = {
                    a * u[0] + r * (cp * e1[0] + sp * e2[0]),
                    a * u[1] + r * (cp * e1[1] + sp * e2[1]),
                    a * u[2] + r * (cp * e1[2] + sp * e2[2])
                };
                double cand[2];
                dir_to_base_deg(v, limits_lo, limits_hi, cand);
                consider_candidate(cand[0], cand[1], q_now_deg, work, goal_world,
                                   target_m, tol_m, &best_cost, best_q);
            }
        } else {
            double sgn = a >= 0.0 ? 1.0 : -1.0;
            double v[3] = { sgn * u[0], sgn * u[1], sgn * u[2] };
            double cand[2];
            if (hypot(v[0], v[1]) < 1e-3) {
                cand[0] = goal_world != NULL
                    ? clampd(atan2(goal_world[1], goal_world[0]) * RAD_TO_DEG, limits_lo[0], limits_hi[0])
                    : q_now_deg[0];
                cand[1] = clampd(v[2] >= 0.0 ? 90.0 : -90.0, limits_lo[1], limits_hi[1]);
            } else {
                dir_to_base_deg(v, limits_lo, limits_hi, cand);
            }
            consider_candidate(cand[0], cand[1], q_now_deg, work, goal_world,
                               target_m, tol_m, &best_cost, best_q);
        }
    }

    if (!isfinite(best_cost)) {
        if (previous_q != NULL) {
            out_best[0] = previous_q[0];
            out_best[1] = previous_q[1];
            return true;
        }
        return false;
    }

    if (previous_q != NULL && isfinite(prev_cost)) {
        double keep = prev_cost - PLAN_SWITCH_MARGIN - PLAN_SWITCH_RATIO * prev_cost;
        if (best_cost > keep) {
            out_best[0] = previous_q[0];
            out_best[1] = previous_q[1];
            return true;
        }
    }
    out_best[0] = best_q[0];
    out_best[1] = best_q[1];
    return true;
}

static void reset_distance(SlController *ctrl) {
    ctrl->has_size = false;
    ctrl->dist_win_count = 0;
    ctrl->dist_win_idx = 0;
    ctrl->has_distance_time = false;
    ctrl->recent_count = 0;
    ctrl->has_shrink_lock = false;
}

void sl_controller_reset(SlController *ctrl) {
    ctrl->has_axis_world = false;
    ctrl->has_goal_q = false;
    ctrl->moving = false;
    ctrl->aim_on[0] = ctrl->aim_on[1] = false;
    reset_distance(ctrl);
    ctrl->has_seen_time = false;
    ctrl->has_work = false;
}

void sl_controller_init(SlController *ctrl, const SlControllerConfig *cfg) {
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->cfg = cfg ? *cfg : sl_default_config();
    if (ctrl->cfg.speed_deg_s > SPEED_LIMIT_DEG_S)
        ctrl->cfg.speed_deg_s = SPEED_LIMIT_DEG_S;
    ctrl->yaw_rad = (ctrl->cfg.camera_yaw_deg - 180.0) * DEG_TO_RAD;
    for (int i = 0; i < SL_NUM_JOINTS; i++) {
        ctrl->limits_lo[i] = JOINT_LO_DEG[i];
        ctrl->limits_hi[i] = JOINT_HI_DEG[i];
        ctrl->angles[i] = 0.0;
    }
    sl_controller_reset(ctrl);
}

static double median_distance_push(SlController *ctrl, double raw) {
    ctrl->dist_win[ctrl->dist_win_idx] = raw;
    ctrl->dist_win_idx = (ctrl->dist_win_idx + 1) % SL_MEDIAN_WIN;
    if (ctrl->dist_win_count < SL_MEDIAN_WIN)
        ctrl->dist_win_count++;

    double buf[SL_MEDIAN_WIN];
    int n = ctrl->dist_win_count;
    for (int i = 0; i < n; i++) {
        double v = ctrl->dist_win[i];
        int j = i;
        while (j > 0 && buf[j - 1] > v) {
            buf[j] = buf[j - 1];
            j--;
        }
        buf[j] = v;
    }
    if ((n & 1) == 1)
        return buf[n / 2];
    return 0.5 * (buf[n / 2 - 1] + buf[n / 2]);
}

static bool filtered_distance(SlController *ctrl, bool has_raw, double raw, double now, double *out_mm) {
    if (!has_raw || !isfinite(raw) || raw <= 0.0) {
        if (ctrl->has_distance_time && (now - ctrl->distance_time) > DISTANCE_HOLD_S)
            reset_distance(ctrl);
        if (!ctrl->has_size) return false;
        *out_mm = 1.0 / ctrl->inv_dist;
        return true;
    }
    ctrl->has_distance_time = true;
    ctrl->distance_time = now;

    /* Reject 1-2 frame scale outliers before shrink_lock and EMA see them. */
    raw = median_distance_push(ctrl, raw);

    int keep = 0;
    bool has_nearest = false;
    double nearest = DBL_MAX;
    for (int i = 0; i < ctrl->recent_count; i++) {
        if (now - ctrl->recent[i].t <= SHRINK_WINDOW_S) {
            ctrl->recent[keep++] = ctrl->recent[i];
            if (ctrl->recent[i].d < nearest) {
                nearest = ctrl->recent[i].d;
                has_nearest = true;
            }
        }
    }
    if (keep >= SL_RECENT_CAP) {
        memmove(&ctrl->recent[0], &ctrl->recent[1], (SL_RECENT_CAP - 1) * sizeof(SlTimedDist));
        keep = SL_RECENT_CAP - 1;
    }
    ctrl->recent[keep].t = now;
    ctrl->recent[keep].d = raw;
    ctrl->recent_count = keep + 1;

    if (has_nearest && nearest < ctrl->cfg.target_mm && raw * SHRINK_RATIO > nearest) {
        ctrl->has_shrink_lock = true;
        ctrl->shrink_ref = nearest;
        ctrl->shrink_time = now;
    }
    if (ctrl->has_shrink_lock && (raw * SHRINK_RATIO <= ctrl->shrink_ref
                                  || now - ctrl->shrink_time > SHRINK_LOCK_S)) {
        ctrl->has_shrink_lock = false;
    }

    double size = 1.0 / raw;
    if (ctrl->has_shrink_lock && ctrl->has_size && size < ctrl->inv_dist)
        size = ctrl->inv_dist;
    ctrl->inv_dist = ctrl->has_size ? (ctrl->inv_dist + SIZE_EMA * (size - ctrl->inv_dist)) : size;
    ctrl->has_size = true;
    *out_mm = 1.0 / ctrl->inv_dist;
    return true;
}

static bool light_axis_world_step(SlController *ctrl, const SlObservation *obs,
                                  const SlKinematics *fk, double dt, double out_world[3]) {
    if (!obs->has_axis_cam)
        return false;
    double axis_world[3];
    mat3_mul_vec(fk->R_world_cam, obs->axis_cam, axis_world);
    if (!isfinite(axis_world[0]) || !isfinite(axis_world[1]) || !isfinite(axis_world[2])
        || vec3_norm(axis_world) <= 1e-6)
        return false;

    if (!ctrl->has_axis_world) {
        memcpy(ctrl->axis_world, axis_world, sizeof(axis_world));
        ctrl->has_axis_world = true;
    } else {
        double blend = 1.0 - exp(-dt / NORMAL_TAU_S);
        double mixed[3] = {
            ctrl->axis_world[0] + blend * (axis_world[0] - ctrl->axis_world[0]),
            ctrl->axis_world[1] + blend * (axis_world[1] - ctrl->axis_world[1]),
            ctrl->axis_world[2] + blend * (axis_world[2] - ctrl->axis_world[2])
        };
        double n = vec3_norm(mixed);
        if (n < 1e-9) n = 1e-9;
        ctrl->axis_world[0] = mixed[0] / n;
        ctrl->axis_world[1] = mixed[1] / n;
        ctrl->axis_world[2] = mixed[2] / n;
    }
    memcpy(out_world, ctrl->axis_world, sizeof(ctrl->axis_world));
    return true;
}

static bool lamp_goal_direction(const double axis_world[3], double out_goal[3]) {
    double horizontal = hypot(axis_world[0], axis_world[1]);
    double sin_min = sin(MIN_ELEVATION_RAD);
    if (axis_world[2] >= sin_min) {
        out_goal[0] = axis_world[0];
        out_goal[1] = axis_world[1];
        out_goal[2] = axis_world[2];
        return true;
    }
    if (horizontal < 0.2) return false;
    double cos_min = cos(MIN_ELEVATION_RAD);
    out_goal[0] = cos_min * (axis_world[0] / horizontal);
    out_goal[1] = cos_min * (axis_world[1] / horizontal);
    out_goal[2] = sin_min;
    return true;
}

static void advance_joints(SlController *ctrl, double dt, const double aim_rates[2], const double work[3]) {
    double base_rate[2] = { 0.0, 0.0 };
    if (ctrl->has_goal_q) {
        double gap0 = ctrl->goal_q[0] - ctrl->angles[0];
        double gap1 = ctrl->goal_q[1] - ctrl->angles[1];
        double max_gap = fabs(gap0) > fabs(gap1) ? fabs(gap0) : fabs(gap1);
        if (max_gap > MOVE_START_DEG) ctrl->moving = true;
        else if (max_gap < MOVE_STOP_DEG) ctrl->moving = false;
        if (ctrl->moving) {
            base_rate[0] = clampd(BASE_GAIN * gap0, -BASE_RATE_DEG_S, BASE_RATE_DEG_S);
            base_rate[1] = clampd(BASE_GAIN * gap1, -BASE_RATE_DEG_S, BASE_RATE_DEG_S);
        }
    }

    double step = ctrl->cfg.speed_deg_s * dt;
    double base[2];
    for (int k = 0; k < 2; k++) {
        base[k] = clampd(base_rate[k] * dt, -step, step);
        base[k] = clampd(base[k], ctrl->limits_lo[k] - ctrl->angles[k], ctrl->limits_hi[k] - ctrl->angles[k]);
    }

    double follow[2] = { 0.0, 0.0 };
    if (base[0] != 0.0 || base[1] != 0.0) {
        SlWristAim before, after;
        sl_solve_wrist_aim(ctrl->angles[0] * DEG_TO_RAD, ctrl->angles[1] * DEG_TO_RAD, work, &before);
        sl_solve_wrist_aim((ctrl->angles[0] + base[0]) * DEG_TO_RAD,
                           (ctrl->angles[1] + base[1]) * DEG_TO_RAD, work, &after);
        follow[0] = (after.q3_rad - before.q3_rad) * RAD_TO_DEG;
        follow[1] = (after.q4_rad - before.q4_rad) * RAD_TO_DEG;
        double max_f = fabs(follow[0]) > fabs(follow[1]) ? fabs(follow[0]) : fabs(follow[1]);
        if (max_f < 1e-9) max_f = 1e-9;
        double scale = step / max_f;
        if (scale > 1.0) scale = 1.0;
        base[0] *= scale;   base[1] *= scale;
        follow[0] *= scale; follow[1] *= scale;
    }

    double wrist_step[2] = {
        clampd(aim_rates[0] * dt + follow[0], -step, step),
        clampd(aim_rates[1] * dt + follow[1], -step, step)
    };
    double delta[SL_NUM_JOINTS] = { base[0], base[1], wrist_step[0], wrist_step[1] };
    for (int i = 0; i < SL_NUM_JOINTS; i++) {
        ctrl->angles[i] = clampd(ctrl->angles[i] + delta[i], ctrl->limits_lo[i], ctrl->limits_hi[i]);
    }
}

bool sl_controller_step(SlController *ctrl, const SlObservation *obs, double now_sec,
                        double angles_out_deg[SL_NUM_JOINTS]) {
    double dt = 0.0;
    if (ctrl->has_last_time) {
        dt = now_sec - ctrl->last_time;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;
    }
    ctrl->has_last_time = true;
    ctrl->last_time = now_sec;

    ctrl->has_distance_mm = false;
    ctrl->has_light_axis = false;
    ctrl->has_align_error = false;
    ctrl->shrink_locked = false;
    ctrl->palm_cropped = false;

    if (obs == NULL || !obs->valid || !isfinite(obs->target_x) || !isfinite(obs->target_y)
        || obs->width <= 0 || obs->height <= 0) {
        if (ctrl->has_goal_q && ctrl->has_seen_time && ctrl->has_work
            && (now_sec - ctrl->seen_time) <= DROPOUT_HOLD_S) {
            double zero_aim[2] = { 0.0, 0.0 };
            advance_joints(ctrl, dt, zero_aim, ctrl->work);
            memcpy(angles_out_deg, ctrl->angles, sizeof(ctrl->angles));
            return true;
        }
        sl_controller_reset(ctrl);
        memcpy(angles_out_deg, ctrl->angles, sizeof(ctrl->angles));
        return false;
    }

    ctrl->has_seen_time = true;
    ctrl->seen_time = now_sec;

    double focal = (double)obs->height / (2.0 * tan(CAMERA_FOVY_DEG * 0.5 * DEG_TO_RAD));
    ctrl->has_distance_mm = filtered_distance(ctrl, obs->has_distance, obs->raw_distance_mm,
                                              now_sec, &ctrl->distance_mm);
    ctrl->shrink_locked = ctrl->has_shrink_lock;
    ctrl->palm_cropped = obs->palm_cropped;

    double x = obs->target_x - obs->width * 0.5;
    double y = obs->target_y - obs->height * 0.5;
    double c = cos(ctrl->yaw_rad), s = sin(ctrl->yaw_rad);
    double ex = (c * x - s * y + focal * 20.0 / ctrl->cfg.target_mm) / (obs->width * 0.5);
    double ey = (s * x + c * y) / (obs->height * 0.5);
    double errs[2] = { ex, ey };
    double aim[2] = { 0.0, 0.0 };
    for (int k = 0; k < 2; k++) {
        if (fabs(errs[k]) > AIM_START) ctrl->aim_on[k] = true;
        else if (fabs(errs[k]) < AIM_STOP) ctrl->aim_on[k] = false;
        if (ctrl->aim_on[k])
            aim[k] = AIM_GAIN_DEG_S * clampd(errs[k], -1.0, 1.0);
    }

    double q_rad[SL_NUM_JOINTS] = {
        ctrl->angles[0] * DEG_TO_RAD,
        ctrl->angles[1] * DEG_TO_RAD,
        ctrl->angles[2] * DEG_TO_RAD,
        ctrl->angles[3] * DEG_TO_RAD
    };
    SlKinematics fk;
    sl_forward_kinematics(q_rad, ctrl->cfg.camera_yaw_deg, &fk);

    double depth = (ctrl->has_distance_mm ? ctrl->distance_mm : ctrl->cfg.target_mm) / 1000.0;
    if (ctrl->palm_cropped) {
        double cap = ctrl->cfg.target_mm / exp(0.15) / 1000.0;
        if (cap < depth) depth = cap;
    }
    double unit_ray_cam[3] = { x / focal, y / focal, 1.0 };
    double unit_ray_world[3];
    mat3_mul_vec(fk.R_world_cam, unit_ray_cam, unit_ray_world);
    /* Hand cannot physically pass below the desk plane z = 0. */
    if (fk.p_camera[2] > 0.0 && unit_ray_world[2] < -1e-6) {
        double floor_depth = fk.p_camera[2] / (-unit_ray_world[2]);
        if (depth > floor_depth) depth = floor_depth;
    }
    double work[3] = {
        fk.p_camera[0] + unit_ray_world[0] * depth,
        fk.p_camera[1] + unit_ray_world[1] * depth,
        fk.p_camera[2] + unit_ray_world[2] * depth
    };
    if (ctrl->has_work) {
        double wblend = 1.0 - exp(-dt / WORK_TAU_S);
        for (int i = 0; i < 3; i++)
            work[i] = ctrl->work[i] + wblend * (work[i] - ctrl->work[i]);
    }
    memcpy(ctrl->work, work, sizeof(work));
    ctrl->has_work = true;

    double axis_world[3], goal_world[3];
    bool has_axis = light_axis_world_step(ctrl, obs, &fk, dt, axis_world);
    if (ctrl->has_axis_world) {
        mat3_t_mul_vec(fk.R_world_cam, ctrl->axis_world, ctrl->light_axis);
        ctrl->has_light_axis = true;
    }
    bool has_goal = has_axis && lamp_goal_direction(axis_world, goal_world);
    if (has_goal) {
        double view[3] = {
            fk.p_emitter[0] - work[0],
            fk.p_emitter[1] - work[1],
            fk.p_emitter[2] - work[2]
        };
        double vnorm = vec3_norm(view);
        if (vnorm < 1e-9) vnorm = 1e-9;
        double cos_a = clampd(vec3_dot(view, goal_world) / vnorm, -1.0, 1.0);
        ctrl->align_error_deg = acos(cos_a) * RAD_TO_DEG;
        ctrl->has_align_error = true;
    }

    double best_q[2];
    if (sl_plan_base_pose(ctrl->angles, work, has_goal ? goal_world : NULL,
                          ctrl->cfg.target_mm / 1000.0, ctrl->cfg.tolerance_mm / 1000.0,
                          ctrl->limits_lo, ctrl->limits_hi,
                          ctrl->has_goal_q ? ctrl->goal_q : NULL, best_q)) {
        ctrl->goal_q[0] = best_q[0];
        ctrl->goal_q[1] = best_q[1];
        ctrl->has_goal_q = true;
    }

    advance_joints(ctrl, dt, aim, work);
    memcpy(angles_out_deg, ctrl->angles, sizeof(ctrl->angles));
    return true;
}
