"""Hardware v7 mechanical, optical, and inertial constants imported from Embedded_MuJoCo.

Frame convention: desk z=0, forward +X, left +Y, up +Z.
At neutral q=(0, 0, 0, 0), the arm lies along +X and LED/camera look along -Z.
"""

from dataclasses import dataclass

HARDWARE_SOURCE_REPO = "Embedded_MuJoCo"
HARDWARE_REVISION = "v7"
HARDWARE_SOURCE_COMMIT = "ac3f705"

MM_TO_M = 1e-3


@dataclass(frozen=True, slots=True)
class JointSpec:
    name: str
    servo_model: str
    axis: tuple[float, float, float]
    parent_offset_mm: tuple[float, float, float]
    range_deg: tuple[float, float]
    torque_cap_nm: float
    sim_kp: float
    sim_kv: float
    sim_armature: float
    sim_damping: float
    sim_frictionloss: float


@dataclass(frozen=True, slots=True)
class BodyInertia:
    """CAD body inertial properties in SI units (kg, m, kg*m^2) in each body's local frame."""

    mass_kg: float
    com_m: tuple[float, float, float]
    fullinertia_kg_m2: tuple[float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class ServoDimensionsMM:
    length_mm: float
    width_mm: float
    body_height_mm: float
    tab_bottom_z_mm: float
    tab_thickness_mm: float
    horn_face_z_mm: float
    shaft_offset_mm: float


# Kinematic link dimensions
SHOULDER_HEIGHT_MM = 280.0
FRONT_LINK_MM = 230.0
REAR_LINK_MM = 80.0
MAST_DROP_MM = 40.0
MAST_TILT_DEG = 0.0

SHOULDER_HEIGHT_M = SHOULDER_HEIGHT_MM * MM_TO_M
FRONT_LINK_M = FRONT_LINK_MM * MM_TO_M
REAR_LINK_M = REAR_LINK_MM * MM_TO_M

# Structural layout dimensions
BASE_SIZE_MM = (180.0, 160.0, 8.0)
TURNTABLE_Z0_MM = 52.0
TURNTABLE_RADIUS_MM = 50.0
TURNTABLE_HEIGHT_MM = 8.0
MAST_Z0_MM = 60.0
MAST_SECTION_MM = (35.0, 35.0)
PI_CENTER_Z_MM = 200.0
PI_CONNECTOR_DROP_MM = 65.0
COUNTERWEIGHT_OFFSET_MM = 80.0
WRIST_MOUNT_BACK_MM = 77.0
WRIST_CABLE_LOOP_MM = 20.0
SG90_BACK_FROM_HEAD_MM = 49.65
J1_SPACER_ASSEMBLED_MM = 4.3
CAMERA_CABLE_LENGTH_MM = 500.0

# Joint chain: J1 (yaw) -> J2 (arm pitch) -> J3 (wrist roll) -> J4 (wrist pitch)
# Real servo signs and 90 deg neutral offsets are not calibrated on hardware yet.
JOINTS: tuple[JointSpec, ...] = (
    JointSpec(
        name="J1_base_yaw",
        servo_model="MG996R",
        axis=(0.0, 0.0, 1.0),
        parent_offset_mm=(0.0, 0.0, 0.0),
        range_deg=(-90.0, 90.0),
        torque_cap_nm=0.35,
        sim_kp=15.0,
        sim_kv=0.4,
        sim_armature=0.002,
        sim_damping=0.01,
        sim_frictionloss=0.0,
    ),
    JointSpec(
        name="J2_arm_pitch",
        servo_model="MG996R",
        axis=(0.0, -1.0, 0.0),
        parent_offset_mm=(0.0, 0.0, SHOULDER_HEIGHT_MM),
        range_deg=(-30.0, 45.0),
        torque_cap_nm=0.35,
        sim_kp=15.0,
        sim_kv=0.4,
        sim_armature=0.002,
        sim_damping=0.01,
        sim_frictionloss=0.008,
    ),
    JointSpec(
        name="J3_wrist_roll",
        servo_model="SG90",
        axis=(1.0, 0.0, 0.0),
        parent_offset_mm=(FRONT_LINK_MM, 0.0, 0.0),
        range_deg=(-60.0, 60.0),
        torque_cap_nm=0.06,
        sim_kp=2.0,
        sim_kv=0.04,
        sim_armature=0.0003,
        sim_damping=0.001,
        sim_frictionloss=0.0,
    ),
    JointSpec(
        name="J4_wrist_pitch",
        servo_model="SG90",
        axis=(0.0, -1.0, 0.0),
        parent_offset_mm=(0.0, 0.0, 0.0),
        range_deg=(-60.0, 60.0),
        torque_cap_nm=0.06,
        sim_kp=2.0,
        sim_kv=0.04,
        sim_armature=0.0003,
        sim_damping=0.001,
        sim_frictionloss=0.0,
    ),
)

JOINT_RANGE_DEG: tuple[tuple[float, float], ...] = tuple(j.range_deg for j in JOINTS)
CONTROL_HZ = 50
SPEED_LIMIT_DEG_S = 45.0

# Head-frame optical mounts relative to the J3/J4 head pivot
# Emitter offset is provisional until the Keyes KS0010 adapter is finalized.
EMITTER_OFFSET_MM = (0.0, -10.0, -20.0)
EMITTER_OFFSET_M = tuple(v * MM_TO_M for v in EMITTER_OFFSET_MM)
EMITTER_OPTICAL_AXIS = (0.0, 0.0, -1.0)
LED_MODEL = "Keyes KS0010"
LED_HALF_ANGLE_DEG = 70.0
LED_CLEARANCE_BOUNDS_MM = ((-14.0, 14.0), (-21.0, -3.5), (-22.0, -9.6))

# Camera Module 3 nominal specs; real lens distortion and image orientation remain uncalibrated.
CAMERA_MODEL = "Raspberry Pi Camera Module 3 (Standard)"
CAMERA_OFFSET_MM = (0.0, 10.0, -20.0)
CAMERA_OFFSET_M = tuple(v * MM_TO_M for v in CAMERA_OFFSET_MM)
CAMERA_OPTICAL_AXIS = (0.0, 0.0, -1.0)
CAMERA_IMAGE_UP_AXIS = (1.0, 0.0, 0.0)
CAMERA_IMAGE_RIGHT_AXIS = (0.0, -1.0, 0.0)
CAMERA_FOVY_DEG = 41.0
CAMERA_BOARD_SIZE_MM = (25.0, 23.862, 1.12)
CAMERA_TOTAL_THICKNESS_MM = 11.3
CAMERA_LENS_FROM_CONNECTOR_EDGE_MM = 14.4

# Servo physical dimensions (MG996R measured in v7; SG90 nominal)
MG996R_DIM_MM = ServoDimensionsMM(
    length_mm=40.7,
    width_mm=20.0,
    body_height_mm=40.7,
    tab_bottom_z_mm=30.0,
    tab_thickness_mm=2.0,
    horn_face_z_mm=47.0,
    shaft_offset_mm=10.1,
)
SG90_DIM_MM = ServoDimensionsMM(
    length_mm=22.7,
    width_mm=12.2,
    body_height_mm=22.7,
    tab_bottom_z_mm=16.0,
    tab_thickness_mm=2.5,
    horn_face_z_mm=31.0,
    shaft_offset_mm=5.4,
)

# Simplified-model config masses (g)
CONFIG_MASSES_G: dict[str, float] = {
    "mast": 100.0,
    "front_link": 29.4,
    "counterweight": 120.0,
    "j3_motor": 9.0,
    "j4_motor": 9.0,
    "wrist_bracket": 12.0,
    "camera": 4.0,
    "led": 0.0,
    "head": 0.0,
}

# CAD v7 body inertial properties from cad/cad_sim.json
CAD_BODIES: dict[str, BodyInertia] = {
    "yaw_body": BodyInertia(
        mass_kg=0.3860781880280197,
        com_m=(2.8420232998619756e-05, -0.002066140526634451, 0.16644792447431098),
        fullinertia_kg_m2=(
            0.003143190609152424,
            0.0029921926723431606,
            0.0003691113520614885,
            -2.2670586553749985e-08,
            2.051236389546083e-07,
            -0.00010944018190321003,
        ),
    ),
    "arm_body": BodyInertia(
        mass_kg=0.26434543900765717,
        com_m=(-0.027632362643544444, 0.00010246398833044782, 0.013334083751492642),
        fullinertia_kg_m2=(
            7.586933358482879e-05,
            0.0021639274461028326,
            0.002117571862008972,
            -7.484470791218914e-07,
            0.0002234063074499392,
            3.6116549877803065e-07,
        ),
    ),
    "wrist_body": BodyInertia(
        mass_kg=0.020038306159759503,
        com_m=(-0.012867328299483234, 0.019834554385267468, 0.0),
        fullinertia_kg_m2=(
            1.8266813450534593e-05,
            3.7981133118758793e-06,
            2.1178386811446646e-05,
            -2.290043821748442e-06,
            7.962579058925234e-19,
            7.377164356358855e-21,
        ),
    ),
    "head_body": BodyInertia(
        mass_kg=0.015626247165005335,
        com_m=(-0.0008057439303319143, 0.005010447771270322, -0.0062533874446519915),
        fullinertia_kg_m2=(
            3.858153981199297e-06,
            1.8354025958893935e-06,
            4.720584348437943e-06,
            6.282222371946188e-08,
            -5.683843194064423e-08,
            9.841013545739805e-08,
        ),
    ),
}

# Nominal simulation reference workpiece position
WORKPIECE_XY_MM = (220.0, 0.0)
