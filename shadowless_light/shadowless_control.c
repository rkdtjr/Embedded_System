/*
 * shadowless_control.c
 *
 * Pure C implementation of 4-axis hardware v7 kinematics, wrist aiming IK,
 * global J1/J2 base pose optimization, and image-space palm/axis lighting control.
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

/* Hardware v7 mechanical and optical constants (matching hardware_constants.py) */
static const double SHOULDER_HEIGHT_M  = 0.280;
static const double FRONT_LINK_M       = 0.230;
static const double EMITTER_OFFSET_M[3] = { 0.0, -0.010, -0.020 };
static const double CAMERA_OFFSET_M[3]  = { 0.0,  0.010, -0.020 };
static const double CAMERA_FOVY_DEG     = 41.0;
static const double SPEED_LIMIT_DEG_S   = 45.0;

static const double JOINT_LO_DEG[SL_NUM_JOINTS] = { -90.0, -30.0, -60.0, -60.0 };
static const double JOINT_HI_DEG[SL_NUM_JOINTS] = {  90.0,  45.0,  60.0,  60.0 };

/* ImageController constants (matching image_control.py) */
static const double MIN_ELEVATION_RAD   = 35.0 * (M_PI / 180.0);
static const double BASE_RATE_DEG_S     = 25.0;
static const double BASE_GAIN           = 3.0;
static const double NORMAL_TAU_S        = 0.2;
static const double SIZE_EMA            = 0.3;
static const int    HAND_CONFIRM_FRAMES = 3;
static const double AIM_GAIN_DEG_S      = 60.0;
static const double AIM_START           = 0.05;
static const double AIM_STOP            = 0.02;
static const double MOVE_START_DEG      = 2.0;
static const double MOVE_STOP_DEG       = 0.5;
static const double PLAN_GRID_DEG       = 5.0;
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
    cfg.target_mm = 336.0;
    cfg.tolerance_mm = 20.0;
    cfg.speed_deg_s = SPEED_LIMIT_DEG_S;
    cfg.camera_yaw_deg = 180.0;
    cfg.light_axis_mode = SL_AXIS_RADIAL_THUMB;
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
                        int iterations, SlWristAim *out) {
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

    double p_src[3] = { p_head[0], p_head[1], p_head[2] };
    double q3_raw = 0.0, q4_raw = 0.0;
    double q3 = 0.0, q4 = 0.0;

    double ex = EMITTER_OFFSET_M[0], ey = EMITTER_OFFSET_M[1], ez = EMITTER_OFFSET_M[2];

    for (int it = 0; it < iterations; it++) {
        double vw0 = target_world[0] - p_src[0];
        double vw1 = target_world[1] - p_src[1];
        double vw2 = target_world[2] - p_src[2];
        double dist = sqrt(vw0 * vw0 + vw1 * vw1 + vw2 * vw2);
        if (dist < 1e-6) break;
        double inv_d = 1.0 / dist;
        double dw0 = vw0 * inv_d, dw1 = vw1 * inv_d, dw2 = vw2 * inv_d;

        double dx = r00 * dw0 + r10 * dw1 + r20 * dw2;
        double dy = r01 * dw0 + r11 * dw1 + r21 * dw2;
        double dz = r02 * dw0 + r12 * dw1 + r22 * dw2;

        q4_raw = asin(clampd(dx, -1.0, 1.0));
        q3_raw = atan2(dy, -dz);
        q3 = clampd(q3_raw, q3_lo, q3_hi);
        q4 = clampd(q4_raw, q4_lo, q4_hi);

        double c3 = cos(q3), s3 = sin(q3);
        double c4 = cos(q4), s4 = sin(q4);
        double ox = c4 * ex - s4 * ez;
        double oy = -s3 * s4 * ex + c3 * ey - s3 * c4 * ez;
        double oz = c3 * s4 * ex + s3 * ey + c3 * c4 * ez;
        p_src[0] = p_head[0] + r00 * ox + r01 * oy + r02 * oz;
        p_src[1] = p_head[1] + r10 * ox + r11 * oy + r12 * oz;
        p_src[2] = p_head[2] + r20 * ox + r21 * oy + r22 * oz;
    }

    double c3 = cos(q3), s3 = sin(q3);
    double c4 = cos(q4), s4 = sin(q4);
    double ax = s4, ay = s3 * c4, az = -c3 * c4;
    out->emitter_axis[0] = r00 * ax + r01 * ay + r02 * az;
    out->emitter_axis[1] = r10 * ax + r11 * ay + r12 * az;
    out->emitter_axis[2] = r20 * ax + r21 * ay + r22 * az;

    out->p_emitter[0] = p_src[0];
    out->p_emitter[1] = p_src[1];
    out->p_emitter[2] = p_src[2];

    double to_t[3] = {
        target_world[0] - p_src[0],
        target_world[1] - p_src[1],
        target_world[2] - p_src[2]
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
    sl_solve_wrist_aim(q1_deg * DEG_TO_RAD, q2_deg * DEG_TO_RAD, work, 2, &sol);
    double d0 = sol.p_emitter[0] - work[0];
    double d1 = sol.p_emitter[1] - work[1];
    double d2 = sol.p_emitter[2] - work[2];
    double dist = sqrt(d0 * d0 + d1 * d1 + d2 * d2);

    if (!sol.feasible || sol.aim_error_rad >= 1.5 * DEG_TO_RAD || d2 <= 0.03 || dist <= 0.12) {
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

bool sl_plan_base_pose(const double q_now_deg[SL_NUM_JOINTS], const double work[3],
                       const double *goal_world, double target_m, double tol_m,
                       const double limits_lo[2], const double limits_hi[2],
                       const double *previous_q, double out_best[2]) {
    double best_c_cost = INFINITY;
    double best_c[2] = { 0.0, 0.0 };

    for (double q2 = limits_lo[1]; q2 <= limits_hi[1] + 1e-6; q2 += PLAN_GRID_DEG) {
        for (double q1 = limits_lo[0]; q1 <= limits_hi[0] + 1e-6; q1 += PLAN_GRID_DEG) {
            double c = candidate_cost(q1, q2, q_now_deg, work, goal_world, target_m, tol_m);
            if (c < best_c_cost) {
                best_c_cost = c;
                best_c[0] = q1;
                best_c[1] = q2;
            }
        }
    }
    double now_cost = candidate_cost(q_now_deg[0], q_now_deg[1], q_now_deg, work, goal_world, target_m, tol_m);
    if (now_cost < best_c_cost) {
        best_c_cost = now_cost;
        best_c[0] = q_now_deg[0];
        best_c[1] = q_now_deg[1];
    }
    double prev_cost = INFINITY;
    if (previous_q != NULL) {
        prev_cost = candidate_cost(previous_q[0], previous_q[1], q_now_deg, work, goal_world, target_m, tol_m);
        if (prev_cost < best_c_cost) {
            best_c_cost = prev_cost;
            best_c[0] = previous_q[0];
            best_c[1] = previous_q[1];
        }
    }

    if (!isfinite(best_c_cost)) {
        if (previous_q != NULL) {
            out_best[0] = previous_q[0];
            out_best[1] = previous_q[1];
            return true;
        }
        return false;
    }

    double fine_cost = INFINITY;
    double fine_best[2] = { best_c[0], best_c[1] };
    for (int j = -4; j <= 4; j++) {
        double q2 = clampd(best_c[1] + (double)j, limits_lo[1], limits_hi[1]);
        for (int i = -4; i <= 4; i++) {
            double q1 = clampd(best_c[0] + (double)i, limits_lo[0], limits_hi[0]);
            double c = candidate_cost(q1, q2, q_now_deg, work, goal_world, target_m, tol_m);
            if (c < fine_cost) {
                fine_cost = c;
                fine_best[0] = q1;
                fine_best[1] = q2;
            }
        }
    }

    if (previous_q != NULL && isfinite(prev_cost)) {
        double keep = prev_cost - PLAN_SWITCH_MARGIN - PLAN_SWITCH_RATIO * prev_cost;
        if (fine_cost > keep) {
            out_best[0] = previous_q[0];
            out_best[1] = previous_q[1];
            return true;
        }
    }
    out_best[0] = fine_best[0];
    out_best[1] = fine_best[1];
    return true;
}

/* Leading eigenvector of a 3x3 symmetric matrix via Jacobi rotations. */
static bool principal_axis_3x3(const double cov[9], double out_dir[3], double *out_spread) {
    double A[3][3] = {
        { cov[0], cov[1], cov[2] },
        { cov[3], cov[4], cov[5] },
        { cov[6], cov[7], cov[8] }
    };
    double V[3][3] = {
        { 1.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0 },
        { 0.0, 0.0, 1.0 }
    };
    for (int iter = 0; iter < 30; iter++) {
        int p = 0, q = 1;
        double max_off = fabs(A[0][1]);
        if (fabs(A[0][2]) > max_off) { p = 0; q = 2; max_off = fabs(A[0][2]); }
        if (fabs(A[1][2]) > max_off) { p = 1; q = 2; max_off = fabs(A[1][2]); }
        if (max_off < 1e-15) break;
        double diff = A[q][q] - A[p][p];
        double t;
        if (fabs(A[p][q]) < fabs(diff) * 1e-30) {
            t = A[p][q] / diff;
        } else {
            double phi = diff / (2.0 * A[p][q]);
            t = 1.0 / (fabs(phi) + sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        double tau = s / (1.0 + c);
        double apq = A[p][q];
        A[p][q] = A[q][p] = 0.0;
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        for (int r = 0; r < 3; r++) {
            if (r != p && r != q) {
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
                A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
            }
        }
        for (int r = 0; r < 3; r++) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = vrp - s * (vrq + tau * vrp);
            V[r][q] = vrq + s * (vrp - tau * vrq);
        }
    }
    int best = 0;
    if (A[1][1] > A[best][best]) best = 1;
    if (A[2][2] > A[best][best]) best = 2;
    double eig = A[best][best];
    if (!isfinite(eig) || eig <= 0.0) return false;
    *out_spread = sqrt(eig);
    out_dir[0] = V[0][best];
    out_dir[1] = V[1][best];
    out_dir[2] = V[2][best];
    return true;
}

/* Reconstruct world light axis from 2D pixels projected onto the horizontal work plane. */
static bool plane_axis_world(const SlObservation *obs, SlLightAxisMode mode,
                             const SlKinematics *fk, const double work[3],
                             double focal, double out_axis[3]) {
    if (mode == SL_AXIS_NORMAL) return false;
    /* plane_uv indices: 0->j5, 1->j9, 2->j13, 3->j17, 4->j2 */
    double jpts[5][3];
    int count = (mode == SL_AXIS_RADIAL_THUMB) ? 5 : 4;
    for (int idx = 0; idx < count; idx++) {
        if (mode != SL_AXIS_RADIAL_THUMB && idx != 0 && idx != 3) continue;
        double u = obs->plane_uv[idx][0];
        double v = obs->plane_uv[idx][1];
        double cam_ray[3] = { (u - obs->width * 0.5) / focal, (v - obs->height * 0.5) / focal, 1.0 };
        double ray[3];
        mat3_mul_vec(fk->R_world_cam, cam_ray, ray);
        if (ray[2] > -0.2 * vec3_norm(ray)) return false;
        double scale = (work[2] - fk->p_camera[2]) / ray[2];
        jpts[idx][0] = fk->p_camera[0] + ray[0] * scale;
        jpts[idx][1] = fk->p_camera[1] + ray[1] * scale;
        jpts[idx][2] = fk->p_camera[2] + ray[2] * scale;
    }

    double parts[2][3];
    int n_parts = 0;
    if (mode == SL_AXIS_RADIAL_THUMB) {
        double centre[3] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < 4; k++) {
            centre[0] += jpts[k][0] * 0.25;
            centre[1] += jpts[k][1] * 0.25;
            centre[2] += jpts[k][2] * 0.25;
        }
        double cov[9] = { 0 };
        for (int k = 0; k < 4; k++) {
            double d[3] = { jpts[k][0] - centre[0], jpts[k][1] - centre[1], jpts[k][2] - centre[2] };
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    cov[r * 3 + c] += d[r] * d[c];
        }
        double line[3], spread = 0.0;
        if (!principal_axis_3x3(cov, line, &spread) || spread < 1e-6) return false;
        double idx_minus_little[3] = {
            jpts[0][0] - jpts[3][0],
            jpts[0][1] - jpts[3][1],
            jpts[0][2] - jpts[3][2]
        };
        if (vec3_dot(line, idx_minus_little) < 0.0) {
            line[0] = -line[0]; line[1] = -line[1]; line[2] = -line[2];
        }
        double rel17[3] = { jpts[3][0] - centre[0], jpts[3][1] - centre[1], jpts[3][2] - centre[2] };
        double proj = vec3_dot(rel17, line);
        double foot[3] = {
            centre[0] + proj * line[0],
            centre[1] + proj * line[1],
            centre[2] + proj * line[2]
        };
        parts[0][0] = line[0]; parts[0][1] = line[1]; parts[0][2] = line[2];
        parts[1][0] = jpts[4][0] - foot[0];
        parts[1][1] = jpts[4][1] - foot[1];
        parts[1][2] = jpts[4][2] - foot[2];
        n_parts = 2;
    } else {
        parts[0][0] = jpts[0][0] - jpts[3][0];
        parts[0][1] = jpts[0][1] - jpts[3][1];
        parts[0][2] = jpts[0][2] - jpts[3][2];
        n_parts = 1;
    }

    double span[3] = { 0.0, 0.0, 0.0 };
    for (int p = 0; p < n_parts; p++) {
        double len = vec3_norm(parts[p]);
        if (!isfinite(len) || len < 1e-6) return false;
        span[0] += parts[p][0] / len;
        span[1] += parts[p][1] / len;
        span[2] += parts[p][2] / len;
    }
    double norm = vec3_norm(span);
    if (norm < 1e-6) return false;
    double sign = (mode == SL_AXIS_ULNAR) ? -1.0 : 1.0;
    out_axis[0] = sign * span[0] / norm;
    out_axis[1] = sign * span[1] / norm;
    out_axis[2] = sign * span[2] / norm;
    return true;
}

static void reset_axis(SlController *ctrl) {
    ctrl->has_axis_world = false;
    ctrl->hand = SL_HAND_NONE;
    ctrl->hand_frames = 0;
}

static void reset_distance(SlController *ctrl) {
    ctrl->has_size = false;
    ctrl->has_distance_time = false;
    ctrl->recent_count = 0;
    ctrl->has_shrink_lock = false;
}

void sl_controller_reset(SlController *ctrl) {
    reset_axis(ctrl);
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
                                  const SlKinematics *fk, const double work[3],
                                  double focal, double dt, double out_world[3]) {
    bool needs_hand = (ctrl->cfg.light_axis_mode == SL_AXIS_NORMAL);
    if (needs_hand && obs->hand != ctrl->hand) {
        reset_axis(ctrl);
        ctrl->hand = obs->hand;
    }
    ctrl->hand_frames += 1;

    double axis_world[3];
    bool ok = false;
    if (obs->axis_type == SL_OBS_AXIS_CAM3D) {
        mat3_mul_vec(fk->R_world_cam, obs->axis_cam, axis_world);
        ok = isfinite(axis_world[0]) && isfinite(axis_world[1]) && isfinite(axis_world[2])
             && vec3_norm(axis_world) > 1e-6;
    } else if (obs->axis_type == SL_OBS_AXIS_PLANE2D) {
        ok = plane_axis_world(obs, ctrl->cfg.light_axis_mode, fk, work, focal, axis_world);
    }
    if (!ok) return false;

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
    if (needs_hand && ctrl->hand_frames < HAND_CONFIRM_FRAMES)
        return false;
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
        sl_solve_wrist_aim(ctrl->angles[0] * DEG_TO_RAD, ctrl->angles[1] * DEG_TO_RAD, work, 3, &before);
        sl_solve_wrist_aim((ctrl->angles[0] + base[0]) * DEG_TO_RAD,
                           (ctrl->angles[1] + base[1]) * DEG_TO_RAD, work, 3, &after);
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
    double ray_cam[3] = { (x / focal) * depth, (y / focal) * depth, depth };
    double ray_world[3];
    mat3_mul_vec(fk.R_world_cam, ray_cam, ray_world);
    double work[3] = {
        fk.p_camera[0] + ray_world[0],
        fk.p_camera[1] + ray_world[1],
        fk.p_camera[2] + ray_world[2]
    };
    if (ctrl->has_work) {
        double wblend = 1.0 - exp(-dt / WORK_TAU_S);
        for (int i = 0; i < 3; i++)
            work[i] = ctrl->work[i] + wblend * (work[i] - ctrl->work[i]);
    }
    memcpy(ctrl->work, work, sizeof(work));
    ctrl->has_work = true;

    double axis_world[3], goal_world[3];
    bool has_axis = light_axis_world_step(ctrl, obs, &fk, work, focal, dt, axis_world);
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
