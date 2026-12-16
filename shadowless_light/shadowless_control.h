/*
 * shadowless_control.h
 *
 * 4-axis hardware v7 kinematics, analytical wrist aiming IK, global J1/J2
 * base pose planner, and image-space palm/axis lighting controller in C.
 */
#ifndef SHADOWLESS_CONTROL_H
#define SHADOWLESS_CONTROL_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SL_NUM_JOINTS      4
#define SL_RECENT_CAP      128

typedef enum {
    SL_AXIS_NORMAL       = 0,
    SL_AXIS_RADIAL       = 1,
    SL_AXIS_ULNAR        = 2,
    SL_AXIS_RADIAL_THUMB = 3
} SlLightAxisMode;

typedef enum {
    SL_HAND_NONE  = 0,
    SL_HAND_RIGHT = 1,
    SL_HAND_LEFT  = 2
} SlHandedness;

typedef enum {
    SL_OBS_AXIS_NONE    = 0,
    SL_OBS_AXIS_CAM3D   = 1,
    SL_OBS_AXIS_PLANE2D = 2
} SlObsAxisType;

typedef struct {
    double q_rad[SL_NUM_JOINTS];
    double p_shoulder[3];
    double p_head[3];
    double R_arm[9];       /* row-major 3x3 */
    double R_head[9];      /* row-major 3x3 */
    double p_emitter[3];
    double emitter_axis[3];
    double p_camera[3];
    double R_world_cam[9]; /* row-major 3x3 */
} SlKinematics;

typedef struct {
    double q3_rad;
    double q4_rad;
    bool   feasible;
    double aim_error_rad;
    double p_emitter[3];
    double emitter_axis[3];
} SlWristAim;

typedef struct {
    bool   valid;
    double target_x;
    double target_y;
    int    width;
    int    height;
    bool   has_distance;
    double raw_distance_mm;
    bool   palm_cropped;
    SlHandedness hand;
    SlObsAxisType axis_type;
    double axis_cam[3];
    /* For SL_OBS_AXIS_PLANE2D: pixels of joints (5, 9, 13, 17, 2) as (u, v) pairs. */
    double plane_uv[5][2];
} SlObservation;

typedef struct {
    double target_mm;
    double tolerance_mm;
    double speed_deg_s;
    double camera_yaw_deg;
    SlLightAxisMode light_axis_mode;
} SlControllerConfig;

typedef struct {
    double t;
    double d;
} SlTimedDist;

typedef struct {
    SlControllerConfig cfg;
    double yaw_rad;
    double limits_lo[SL_NUM_JOINTS];
    double limits_hi[SL_NUM_JOINTS];

    double angles[SL_NUM_JOINTS]; /* logical degrees */
    bool   has_last_time;
    double last_time;

    /* Per-step telemetry */
    bool   has_distance_mm;
    double distance_mm;
    bool   has_light_axis;
    double light_axis[3]; /* camera frame */
    bool   has_align_error;
    double align_error_deg;
    bool   shrink_locked;
    bool   palm_cropped;

    /* Internal state */
    bool   has_goal_q;
    double goal_q[2];
    bool   moving;
    bool   aim_on[2];

    bool   has_axis_world;
    double axis_world[3];
    SlHandedness hand;
    int    hand_frames;

    bool   has_size;
    double inv_dist;
    bool   has_distance_time;
    double distance_time;
    SlTimedDist recent[SL_RECENT_CAP];
    int    recent_count;
    bool   has_shrink_lock;
    double shrink_ref;
    double shrink_time;

    bool   has_seen_time;
    double seen_time;
    bool   has_work;
    double work[3];
} SlController;

SlControllerConfig sl_default_config(void);
void sl_forward_kinematics(const double q_rad[SL_NUM_JOINTS], double camera_yaw_deg, SlKinematics *out);
void sl_solve_wrist_aim(double q1_rad, double q2_rad, const double target_world[3],
                        int iterations, SlWristAim *out);
bool sl_plan_base_pose(const double q_now_deg[SL_NUM_JOINTS], const double work[3],
                       const double *goal_world, double target_m, double tol_m,
                       const double limits_lo[2], const double limits_hi[2],
                       const double *previous_q, double out_best[2]);

void sl_controller_init(SlController *ctrl, const SlControllerConfig *cfg);
void sl_controller_reset(SlController *ctrl);
bool sl_controller_step(SlController *ctrl, const SlObservation *obs, double now_sec,
                        double angles_out_deg[SL_NUM_JOINTS]);

#ifdef __cplusplus
}
#endif

#endif /* SHADOWLESS_CONTROL_H */
