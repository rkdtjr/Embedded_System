/* Pure C physical/numerical invariant tests for shadowless_control.c (run with ASan + UBSan). */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "shadowless_control.h"

#define NEAR(a, b, tol) assert(fabs((a) - (b)) <= (tol))

static SlObservation make_obs(double tx, double ty, double dist_mm, bool cropped,
                              bool has_axis, double ax, double ay, double az) {
    SlObservation obs;
    memset(&obs, 0, sizeof(obs));
    obs.valid = true;
    obs.target_x = tx;
    obs.target_y = ty;
    obs.width = 640;
    obs.height = 360;
    obs.has_distance = (dist_mm > 0.0);
    obs.raw_distance_mm = dist_mm;
    obs.palm_cropped = cropped;
    obs.has_axis_cam = has_axis;
    obs.axis_cam[0] = ax;
    obs.axis_cam[1] = ay;
    obs.axis_cam[2] = az;
    return obs;
}

static void test_kinematics_and_ik(void) {
    const double q0[4] = { 0, 0, 0, 0 };
    SlKinematics fk;
    sl_forward_kinematics(q0, 0.0, &fk);
    NEAR(fk.p_head[0], 0.23, 1e-9);
    NEAR(fk.p_head[1], 0.00, 1e-9);
    NEAR(fk.p_head[2], 0.28, 1e-9);
    NEAR(fk.p_emitter[1], -0.01, 1e-9);
    NEAR(fk.p_camera[1],  0.01, 1e-9);
    NEAR(fk.emitter_axis[2], -1.0, 1e-9);

    const double q1[4] = { 0.3, 0, 0, 0 };
    sl_forward_kinematics(q1, 0.0, &fk);
    assert(fk.p_head[1] > 0.05);

    const double q2[4] = { 0, 0.3, 0, 0 };
    sl_forward_kinematics(q2, 0.0, &fk);
    assert(fk.p_head[2] > 0.33);

    const double q_vert[4] = { 0, 0.4, 0, -0.4 };
    sl_forward_kinematics(q_vert, 0.0, &fk);
    NEAR(fk.emitter_axis[2], -1.0, 1e-9);

    sl_forward_kinematics(q0, 180.0, &fk);
    NEAR(fk.R_world_cam[1], 1.0, 1e-9);  /* +v = +X */
    NEAR(fk.R_world_cam[3], 1.0, 1e-9);  /* +u = +Y */
    NEAR(fk.R_world_cam[8], -1.0, 1e-9); /* +z = -Z */

    const double target[3] = { 0.21, 0.05, 0.06 };
    SlWristAim sol;
    sl_solve_wrist_aim(0.35, 0.17, target, &sol);
    assert(sol.feasible);
    assert(sol.aim_error_rad * (180.0 / 3.14159265358979323846) < 3.0);
}

static void test_distance_guards_and_dropout(void) {
    SlControllerConfig cfg = sl_default_config();
    SlController ctrl;
    double q[4];
    sl_controller_init(&ctrl, &cfg);

    /* 5-tap median pre-filter feeds inverse-distance EMA (SIZE_EMA = 0.3) */
    SlObservation obs = make_obs(320, 180, 400.0, false, false, 0, 0, 0);
    sl_controller_step(&ctrl, &obs, 0.0, q);
    NEAR(ctrl.distance_mm, 400.0, 1e-9);
    obs.raw_distance_mm = 300.0;
    sl_controller_step(&ctrl, &obs, 0.1, q);
    double expected = 1.0 / (1.0 / 400.0 + 0.3 * (1.0 / 350.0 - 1.0 / 400.0));
    NEAR(ctrl.distance_mm, expected, 1e-6);

    /* 1-2 frame scale spikes (too large or too small) are rejected without tripping shrink_lock */
    sl_controller_init(&ctrl, &cfg);
    double t = 0.0;
    for (int i = 0; i < 5; i++, t += 0.04) {
        obs = make_obs(320, 180, 320.0, false, false, 0, 0, 0);
        sl_controller_step(&ctrl, &obs, t, q);
    }
    obs = make_obs(320, 180, 130.0, false, false, 0, 0, 0);
    sl_controller_step(&ctrl, &obs, t, q); t += 0.04;
    obs = make_obs(320, 180, 900.0, false, false, 0, 0, 0);
    sl_controller_step(&ctrl, &obs, t, q); t += 0.04;
    obs = make_obs(320, 180, 320.0, false, false, 0, 0, 0);
    sl_controller_step(&ctrl, &obs, t, q); t += 0.04;
    NEAR(ctrl.distance_mm, 320.0, 1e-6);
    assert(!ctrl.shrink_locked);

    /* Desk floor plane z >= 0 clamps exaggerated optical depth */
    sl_controller_init(&ctrl, &cfg);
    obs = make_obs(320, 180, 900.0, false, false, 0, 0, 0);
    sl_controller_step(&ctrl, &obs, 0.0, q);
    assert(ctrl.work[2] >= -1e-9);

    /* Sustained sudden shrink locks distance against lunging toward a close finger */
    sl_controller_init(&ctrl, &cfg);
    t = 0.0;
    for (int i = 0; i < 5; i++, t += 0.05) {
        obs = make_obs(320, 180, 220.0, false, false, 0, 0, 0);
        sl_controller_step(&ctrl, &obs, t, q);
    }
    double near_mm = ctrl.distance_mm;
    for (int i = 0; i < 5; i++, t += 0.05) {
        obs = make_obs(320, 180, 520.0, false, false, 0, 0, 0);
        sl_controller_step(&ctrl, &obs, t, q);
        assert(ctrl.distance_mm <= near_mm + 1e-6);
    }
    assert(ctrl.shrink_locked);

    /* Cropped palm backs off (higher J2) relative to uncropped once above desk floor clamp */
    SlController steady, cropped;
    sl_controller_init(&steady, &cfg);
    sl_controller_init(&cropped, &cfg);
    double qa[4], qb[4];
    for (int k = 0; k < 30; k++) {
        SlObservation oa = make_obs(320, 180, 320.0, false, false, 0, 0, 0);
        SlObservation ob = make_obs(320, 180, 320.0, true,  false, 0, 0, 0);
        sl_controller_step(&steady,  &oa, k * 0.05, qa);
        sl_controller_step(&cropped, &ob, k * 0.05, qb);
    }
    assert(qb[1] > qa[1]);

    /* Short dropout rides out (active), long dropout resets and holds */
    assert(sl_controller_step(&steady, NULL, 1.6, qa));
    assert(!sl_controller_step(&steady, NULL, 2.5, qa));
    double held[4];
    assert(!sl_controller_step(&steady, NULL, 2.55, held));
    for (int i = 0; i < 4; i++) NEAR(held[i], qa[i], 1e-12);
}

static void test_closed_loop_axis_alignment(void) {
    SlControllerConfig cfg = { 260.0, 20.0, 30.0, 180.0 };
    SlController ctrl;
    sl_controller_init(&ctrl, &cfg);
    const double work[3] = { 0.23, -0.01, 0.0 };
    const double axis_world[3] = { 0.0, 1.0, 0.0 };
    const double focal = 180.0 / tan(20.5 * 3.14159265358979323846 / 180.0);
    double q[4] = { 0 };

    for (int i = 0; i < 400; i++) {
        double q_rad[4];
        for (int k = 0; k < 4; k++) q_rad[k] = ctrl.angles[k] * 3.14159265358979323846 / 180.0;
        SlKinematics fk;
        sl_forward_kinematics(q_rad, 180.0, &fk);
        /* Transform work point and light axis into camera frame */
        double dw[3] = { work[0] - fk.p_camera[0], work[1] - fk.p_camera[1], work[2] - fk.p_camera[2] };
        double cam[3], ax_cam[3];
        for (int c = 0; c < 3; c++) {
            cam[c] = fk.R_world_cam[0 * 3 + c] * dw[0] + fk.R_world_cam[1 * 3 + c] * dw[1] + fk.R_world_cam[2 * 3 + c] * dw[2];
            ax_cam[c] = fk.R_world_cam[0 * 3 + c] * axis_world[0] + fk.R_world_cam[1 * 3 + c] * axis_world[1] + fk.R_world_cam[2 * 3 + c] * axis_world[2];
        }
        double u = focal * cam[0] / cam[2] + 320.0;
        double v = focal * cam[1] / cam[2] + 180.0;
        SlObservation obs = make_obs(u, v, cam[2] * 1000.0, false, true, ax_cam[0], ax_cam[1], ax_cam[2]);
        sl_controller_step(&ctrl, &obs, i * 0.05, q);
    }
    assert(q[0] > 20.0);
    assert(ctrl.has_align_error && ctrl.align_error_deg < 25.0);
}

int main(void) {
    test_kinematics_and_ik();
    test_distance_guards_and_dropout();
    test_closed_loop_axis_alignment();
    printf("test_control (C + ASan/UBSan): OK\n");
    return 0;
}
