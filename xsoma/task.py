"""Holosoma's G1 29-DoF velocity-tracking task (amazon-far/holosoma 79ba714, presets `g1_29dof` and `g1_29dof_fast_sac`)
as pure JAX functions of the robot's state, shared by the simulator (`sim.py`) and by imagination in the world model.

The PPO and FastSAC presets follow Holosoma. The blind-walk presets extend their commands and rewards. "spec N" cites
section N of docs/holosoma_task.md. Joint order matches the MJCF, so `q = qpos[7:]`. The constants of the
task (PD gains, commands, rewards, penalty curriculum, randomization ranges, reset values) sit next to the functions that
use them.

A robot state is a `Robot`: pelvis position and rotation, the pelvis frame's world linear velocity (MuJoCo's free-joint
convention, spec 2.3), the body-frame angular velocity, joint positions and velocities, and the frames the task reads (foot
contact points and ankle-roll links). The simulator fills it from MuJoCo's kinematics, imagination from forward kinematics.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# ------------------------------------------------------------------ robot and control (spec 1.4-1.6)
DOF = ("left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
       "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
       "waist_yaw", "waist_roll", "waist_pitch",
       "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
       "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch",
       "right_wrist_yaw")  # fmt: skip
J = len(DOF)
LEG = np.asarray([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0])
DEFAULT_Q = np.concatenate([LEG, LEG, np.zeros(3), [0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0], [0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0]]).astype(np.float32)

# (kp, kd) of each motor type, from its armature I: kp = I w^2, kd = 2 zeta I w, with w = 2 pi 10 rad/s and zeta = 2 (spec 1.5)
_HIP_P = (40.179238471, 2.557889765)
_HIP_R = (99.098427777, 6.308801854)
_ANKLE = (28.501246196, 1.814445687)
_ARM = (14.250623098, 0.907222843)
_WRIST = (16.778327481, 1.068141502)
# per leg joint: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll (the knee has the same gains as the hip roll)
_LEG_GAINS = [_HIP_P, _HIP_R, _HIP_P, _HIP_R, _ANKLE, _ANKLE]
_ARM_GAINS = [_ARM, _ARM, _ARM, _ARM, _ARM, _WRIST, _WRIST]
_GAINS = _LEG_GAINS * 2 + [_HIP_P, _ANKLE, _ANKLE] + _ARM_GAINS * 2  # waist yaw like hip_pitch, roll / pitch like ankles
KP = np.asarray([g[0] for g in _GAINS], np.float32)
KD = np.asarray([g[1] for g in _GAINS], np.float32)
# torque limits (N m) in Holosoma's config; the MJCF's motors clamp the hip roll to 88 on top of this (see sim.py)
EFFORT = np.asarray([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2, np.float32)
ACTION_SCALE, ACTION_CLIP = 0.25, 100.0  # joint target = DEFAULT_Q + ACTION_SCALE * action; the action is clipped first
SIM_DT, DECIMATION = 0.005, 4  # physics step, and physics steps per policy step
DT = SIM_DT * DECIMATION  # 50 Hz policy
MAX_EPISODE = 1000  # time-out once the step counter exceeds it: an un-terminated episode has 1001 policy steps (spec 1.6)

# bodies of the compiled scene (prefix "robot_"): frames the task reads and the bodies whose ground contact ends an episode
FOOT_POINTS = ("left_foot_contact_point", "right_foot_contact_point")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TERMINATION_BODIES = ("pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "right_hip_pitch_link",
                      "right_hip_roll_link", "right_hip_yaw_link", "left_shoulder_pitch_link", "left_shoulder_roll_link",
                      "left_shoulder_yaw_link", "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link")  # fmt: skip
CONTACT_FORCE = 1.0  # N: a net contact force above this on a termination body ends the episode (spec 7)


class Robot(NamedTuple):
    p: jax.Array  # (N, 3) pelvis position
    R: jax.Array  # (N, 3, 3) pelvis rotation (body to world)
    v: jax.Array  # (N, 3) world velocity of the pelvis frame origin
    w: jax.Array  # (N, 3) angular velocity in the pelvis frame
    q: jax.Array  # (N, J)
    qd: jax.Array  # (N, J)
    foot_p: jax.Array  # (N, 2, 3) world positions of the foot contact points (left, right)
    feet_p: jax.Array  # (N, 2, 3) world positions of the ankle-roll links
    feet_R: jax.Array  # (N, 2, 3, 3) rotations of the ankle-roll links


def torques(q, qd, a_applied, kp_scale, kd_scale):
    """PD torques of one 5 ms physics substep (spec 1.5): kp_scale * KP * (target - q) - kd_scale * KD * qd, clipped to the
    effort limits. The joint target is q0 + 0.25 a, with q0 the default pose."""
    tau = kp_scale * KP * (ACTION_SCALE * a_applied + DEFAULT_Q - q) - kd_scale * KD * qd
    return jnp.clip(tau, -EFFORT, EFFORT)


# ------------------------------------------------------------------ commands and gait (spec 5)
CMD_RANGE = 1.0  # vx, vy, wz ~ U[-1, 1] (body frame)
STAND_PROB = 0.2  # probability that a drawn command is zero in all three components (the robot should stand)
RESAMPLE = int(10.0 / DT)  # commands change every 10 s = 500 steps
GAIT_FREQ = (0.8, 1.2)  # Hz: 1 / gait_period (a period of 1 s), plus or minus a width of 0.2
STAND_PHASE = math.pi  # the gait phase of both feet while standing


def _fast_walk_commands(cmd, group):
    """V2 dedicates half of V1's full-range draws to level-heading translations."""
    # The original uniform components supply independent magnitudes and a symmetric left/right sign.
    x, y = cmd[:, 0] / CMD_RANGE, cmd[:, 1] / CMD_RANGE
    forward = 0.6 + 0.4 * jnp.abs(x)
    diagonal = jnp.copysign(0.15 + 0.40 * jnp.abs(y), y)
    sideways = jnp.copysign(0.35 + 0.55 * jnp.abs(y), y)
    g = group[:, 0]
    # [0.50, 0.60) forward, [0.60, 0.70) diagonal, [0.70, 0.75) sideways, all with zero yaw.
    vx = jnp.where(g < 0.70, forward, 0.0)
    vy = jnp.where(g < 0.60, 0.0, jnp.where(g < 0.70, diagonal, sideways))
    fast = jnp.stack((vx, vy, jnp.zeros_like(vx)), axis=-1)
    return jnp.where((group >= 0.50) & (group < 0.75), fast, cmd)


def sample_commands(key, n, preset="fast_sac"):
    """Draw n commands [vx, vy, wz] and gait frequencies; every resample redraws both (spec 5)."""
    kc, ks, kf = jax.random.split(key, 3)
    cmd = jax.random.uniform(kc, (n, 3), minval=-CMD_RANGE, maxval=CMD_RANGE)
    group = jax.random.uniform(ks, (n, 1))
    if is_blind_walk(preset):
        # Both versions keep 20% stand, 15% slow forward/back, 10% slow sidestep and 5% slow turn.
        axis = (group >= 0.35).astype(jnp.int32) + (group >= 0.45).astype(jnp.int32)
        slow = jnp.copysign(0.05 + 0.25 * jnp.abs(cmd) / CMD_RANGE, cmd)
        cmd = jnp.where(group < 0.50, jnp.where(jnp.arange(3) == axis, slow, 0.0), cmd)
        if isinstance(REWARD_PRESETS[preset], BlindWalkV2RewardCfg):
            cmd = _fast_walk_commands(cmd, group)
    cmd = jnp.where(group <= STAND_PROB, 0.0, cmd)
    return cmd, jax.random.uniform(kf, (n,), minval=GAIT_FREQ[0], maxval=GAIT_FREQ[1])


def sample_phase_offsets(key, n):
    """Left offset U[-pi, pi], right offset the left one shifted by pi (spec 5)."""
    left = jax.random.uniform(key, (n,), minval=-math.pi, maxval=math.pi)
    return jnp.stack([left, jnp.fmod(left + 2 * math.pi, 2 * math.pi) - math.pi], -1)


def gait_phase(episode_step, freq, offsets, cmd):
    """Gait phase phi of each foot from the episode counter t: fmod(t * 2 pi dt f + offset + pi, 2 pi) - pi. Both feet are held
    at pi (standing) when the command is zero."""
    phase_dt = 2 * math.pi * DT * freq
    phi = jnp.fmod(episode_step[:, None] * phase_dt[:, None] + offsets + math.pi, 2 * math.pi) - math.pi
    stand = (jnp.linalg.norm(cmd[:, :2], axis=-1) < 0.01) & (jnp.abs(cmd[:, 2]) < 0.01)
    return jnp.where(stand[:, None], STAND_PHASE, phi)


def swing_height(phi, height=0.09):
    """Desired foot height: cubic Bezier rise to the peak at phi = 0 and back to 0 at +-pi (spec 6)."""
    x = (phi + math.pi) / (2 * math.pi)

    def bezier(t):
        return t**3 + 3 * t**2 * (1 - t)

    return jnp.where(x <= 0.5, height * bezier(2 * x), height - height * bezier(2 * x - 1))


# ------------------------------------------------------------------ observations (spec 3)
GRAVITY = np.asarray([0.0, 0.0, -1.0], np.float32)
ACTOR_DIM, CRITIC_DIM = 100, 103
# the terms of the actor observation in order, with their sizes (Holosoma sorts its observation terms alphabetically)
ACTOR_LAYOUT = (("actions", J), ("base_ang_vel", 3), ("command_ang_vel", 1), ("command_lin_vel", 2), ("cos_phase", 2), ("dof_pos", J),
                ("dof_vel", J), ("projected_gravity", 3), ("sin_phase", 2))  # fmt: skip
OBS_CLIP = 100.0


def projected_gravity(R):
    """The direction of gravity in the pelvis frame: R^T (0, 0, -1)."""
    return jnp.einsum("...ji,j->...i", R, GRAVITY)


def observations(robot: Robot, a_last, cmd, phase, key=None):
    """(actor, critic) observations. Terms in alphabetical order; uniform noise (actor only, raw units) before scaling.

    actor: actions, base_ang_vel x0.25, command_ang_vel, command_lin_vel, cos_phase, dof_pos (+-0.01), dof_vel x0.05 (+-0.1),
    projected_gravity, sin_phase; critic: the same without noise plus base_lin_vel x2.0 after base_ang_vel.
    """
    dq = robot.q - DEFAULT_Q
    qd = robot.qd
    if key is not None:
        k1, k2 = jax.random.split(key)
        dq_n = dq + jax.random.uniform(k1, dq.shape, minval=-0.01, maxval=0.01)
        qd_n = qd + jax.random.uniform(k2, qd.shape, minval=-0.1, maxval=0.1)
    else:
        dq_n, qd_n = dq, qd
    g = projected_gravity(robot.R)
    v_b = jnp.einsum("nji,nj->ni", robot.R, robot.v)
    common = lambda dq_, qd_: (jnp.cos(phase), dq_, 0.05 * qd_, g, jnp.sin(phase))  # noqa: E731
    head = (a_last, 0.25 * robot.w)
    cmds = (cmd[:, 2:3], cmd[:, :2])
    actor = jnp.concatenate(head + cmds + common(dq_n, qd_n), -1)
    critic = jnp.concatenate(head + (2.0 * v_b,) + cmds + common(dq, qd), -1)
    return jnp.clip(actor, -OBS_CLIP, OBS_CLIP), jnp.clip(critic, -OBS_CLIP, OBS_CLIP)


# ------------------------------------------------------------------ rewards (spec 6)
# weight of each joint's squared offset from the default pose, in DOF order: the six leg joints twice, then 3 waist, 14 arm joints
POSE_W = np.asarray([0.01, 1.0, 5.0, 0.01, 5.0, 5.0] * 2 + [50.0] * 3 + [50.0] * 14, np.float32)
BLIND_WALK_POSE_W = np.asarray(
    [0.01, 1.0, 3.0, 0.01, 3.0, 5.0] * 2 + [8.0, 30.0, 30.0] + [4.0, 12.0, 10.0, 8.0, 30.0, 30.0, 30.0] * 2,
    np.float32,
)
SHOULDER_PITCH = (DOF.index("left_shoulder_pitch"), DOF.index("right_shoulder_pitch"))
# the terms whose weights the penalty curriculum scales
PENALTIES = ("ang_vel_xy", "orientation", "action_rate", "pose", "close_feet_xy", "feet_ori")


@dataclasses.dataclass(frozen=True)
class RewardCfg:
    """Weights of r = sum_i w_i dt r_i (no clipping); the penalty terms' weights are scaled by the penalty curriculum."""

    tracking_lin_vel: float = 2.0
    tracking_ang_vel: float = 1.5
    ang_vel_xy: float = -1.0
    orientation: float = -10.0
    action_rate: float = -2.0
    feet_phase: float = 5.0
    pose: float = -0.5
    close_feet_xy: float = -10.0
    feet_ori: float = -5.0
    alive: float = 1.0


@dataclasses.dataclass(frozen=True)
class BlindWalkRewardCfg(RewardCfg):
    tracking_lin_vel: float = 2.5
    ang_vel_xy: float = -0.5
    orientation: float = -8.0
    action_rate: float = -1.5
    feet_phase: float = 4.0
    close_feet_xy: float = -1.0
    feet_ori: float = -3.0
    alive: float = 10.0
    lin_vel_z: float = -1.0
    joint_vel: float = -0.0005
    feet_clearance_xy: float = -2.0
    tracking_slow: float = 0.5


@dataclasses.dataclass(frozen=True)
class BlindWalkV2RewardCfg(BlindWalkRewardCfg):
    pelvis_forward_offset: float = -0.25
    torso_forward_lean: float = -12.0
    tracking_vy: float = 1.0
    tracking_yaw_straight: float = 0.6


PPO_REWARD = RewardCfg()
FAST_SAC_REWARD = RewardCfg(alive=10.0)  # the presets differ only in the alive weight
BLIND_WALK_REWARD = BlindWalkRewardCfg()
BLIND_WALK_V2_REWARD = BlindWalkV2RewardCfg()
REWARD_PRESETS = {
    "ppo": PPO_REWARD, "fast_sac": FAST_SAC_REWARD,
    "blind_walk": BLIND_WALK_REWARD, "blind_walk_v2": BLIND_WALK_V2_REWARD,
}
SCALED_TERMS = PENALTIES + ("lin_vel_z", "joint_vel", "feet_clearance_xy", "pelvis_forward_offset", "torso_forward_lean")


def is_blind_walk(preset):
    """All blind-walk tasks share the sole collision model and filtered velocity history."""
    return isinstance(REWARD_PRESETS.get(preset), BlindWalkRewardCfg)


def reward_names(preset):
    return tuple(field.name for field in dataclasses.fields(REWARD_PRESETS[preset]))


def sole_gap_xy(feet_R, points, radii):
    """Approximate signed sole clearance in the horizontal plane, in meters.

    Project the capsule endpoints (or box corners) onto both feet's fore/aft and lateral axes.
    The largest interval gap is positive for separated footprints and negative for overlap.
    """
    axes = jnp.swapaxes(feet_R[..., :2, :2], -1, -2).reshape(feet_R.shape[:-3] + (4, 2))
    axes = axes * jax.lax.rsqrt(jnp.sum(axes**2, axis=-1, keepdims=True) + 1e-8)
    xy = points[..., :2] - points[..., :1, :2]
    projection = jnp.sum(xy[..., :, None, :] * axes[..., None, :, :], axis=-1)
    left_lo, right_lo = jnp.split(projection - radii[:, None], 2, axis=-2)
    left_hi, right_hi = jnp.split(projection + radii[:, None], 2, axis=-2)
    gaps = jnp.maximum(left_lo.min(-2) - right_hi.max(-2), right_lo.min(-2) - left_hi.max(-2))
    return gaps.max(-1)


def _heading_xy(R):
    """Unit forward vector projected onto the ground, with a guard for a vertical pelvis axis."""
    forward = R[..., :2, 0]
    return forward * jax.lax.rsqrt(jnp.maximum(jnp.sum(forward**2, axis=-1, keepdims=True), 1e-8))


def heading_motion(robot):
    """Horizontal leftward speed and heading rate, matching Play even for a tilted pelvis."""
    R = robot.R
    forward = _heading_xy(R)
    vy = forward[..., 0] * robot.v[..., 1] - forward[..., 1] * robot.v[..., 0]
    # Derivative of atan2(R[1,0], R[0,0]) with angular velocity expressed in the pelvis frame.
    xy2 = jnp.sum(R[..., :2, 0] ** 2, axis=-1)
    yaw_rate = jnp.sum(R[..., 2, 1:] * robot.w[..., 1:], axis=-1) / jnp.maximum(xy2, 1e-8)
    return jnp.stack((vy, yaw_rate), axis=-1)


def filtered_velocity(robot, previous, *, include_heading=False):
    """Keep V1's three body-frame channels. V2 appends horizontal Vy and heading rate, also with a 0.2 s EMA."""
    v_b = jnp.einsum("nji,nj->ni", robot.R, robot.v)
    measured = jnp.concatenate((v_b[:, :2], robot.w[:, 2:3]), axis=-1)
    if include_heading:
        measured = jnp.concatenate((measured, heading_motion(robot)), axis=-1)
    return previous + (1.0 - math.exp(-DT / 0.2)) * (measured - previous)


def _smoothstep(x):
    x = jnp.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _shortfall(deficit, scale, limit):
    """One-sided quadratic cost with a linear tail to bound the gradient in deep overlap."""
    x = jnp.maximum(deficit / scale, 0.0)
    return jnp.square(jnp.minimum(x, limit)) + 2.0 * limit * jnp.maximum(x - limit, 0.0)


def _blind_walk_terms(robot, foot_heights, cmd, phase, velocity_ema, sole_gap, lateral, stride):
    # The same numerical thresholds apply to translation (m/s) and turning (rad/s).
    speed = jnp.maximum(jnp.linalg.norm(cmd[:, :2], axis=-1), jnp.abs(cmd[:, 2]))
    precision = 1.0 - _smoothstep((speed - 0.2) / 0.2)
    slow_error = jnp.sum(jnp.square((velocity_ema - cmd) / 0.12), axis=-1)
    width = 0.16 - 0.04 * _smoothstep(jnp.abs(cmd[:, 1]) / 0.5)

    # The forward leg's shoulder moves back (positive pitch). Keep stride a target, so
    # the policy cannot lower the shoulder penalty by shortening the step instead.
    swing = jnp.clip(0.5 * stride, -0.18, 0.18) * _smoothstep(jnp.abs(cmd[:, 0]) / 0.2)
    reference = jax.lax.stop_gradient(jnp.stack((swing, -swing), axis=-1))
    deviation = (robot.q - DEFAULT_Q).at[:, SHOULDER_PITCH].add(-reference)

    # At low speed keep some extra clearance when the feet are over different ground heights.
    ground = robot.foot_p[..., 2] - foot_heights
    relief = jax.lax.stop_gradient(jnp.abs(ground[:, 0] - ground[:, 1]))
    peak = jnp.minimum(0.09, 0.05 + 0.04 * _smoothstep(speed / 0.4) + 0.5 * relief)
    err_h = jnp.sum(jnp.square(foot_heights - swing_height(phase, peak[:, None])), axis=-1)
    return {
        "tracking_slow": precision * jnp.exp(-slow_error),
        "lin_vel_z": jnp.square(robot.v[:, 2]),
        "joint_vel": jnp.sum(jnp.square(robot.qd), axis=-1),
        "pose": jnp.sum(BLIND_WALK_POSE_W * jnp.square(deviation), axis=-1),
        "feet_phase": jnp.exp(-err_h / 0.008),
        "close_feet_xy": _shortfall(width - lateral, scale=0.05, limit=3.2),
        # A crossed foot can increase the gap by crossing further. Limit the weighted gap slope
        # to 80/m, below the signed width penalty's minimum slope of 96/m at or past crossing.
        "feet_clearance_xy": _shortfall(0.02 - sole_gap, scale=0.02, limit=0.4),
    }


def pelvis_forward_offset(robot):
    """Signed distance in meters from the ankle midpoint to the pelvis along its horizontal heading."""
    delta = robot.p[..., :2] - robot.feet_p[..., :2].mean(axis=-2)
    return jnp.sum(delta * _heading_xy(robot.R), axis=-1)


def torso_pitch(torso_R):
    """Forward pitch of torso_link in radians, positive when its forward axis points down."""
    horizontal = jnp.sqrt(jnp.sum(torso_R[..., :2, 0] ** 2, axis=-1) + 1e-8)
    return jnp.arctan2(-torso_R[..., 2, 0], horizontal)


def _blind_walk_v2_terms(robot, cmd, velocity_ema, pitch):
    # Keep low-speed behavior. Ramp the new tracking terms to full weight from 0.3 to 0.6 m/s.
    speed = jnp.linalg.norm(cmd[:, :2], axis=-1)
    moving = _smoothstep((speed - 0.3) / 0.3)
    forward = _smoothstep((cmd[:, 0] - 0.3) / 0.3)
    straight = 1.0 - _smoothstep(jnp.abs(cmd[:, 2]) / 0.10)
    allowance = 0.03 + 0.07 * jnp.clip(cmd[:, 0], 0.0, 1.0)
    excess = jnp.maximum(pelvis_forward_offset(robot) - allowance, 0.0)
    vy, yaw_rate = velocity_ema[:, 3], velocity_ema[:, 4]
    return {
        "pelvis_forward_offset": forward * jnp.square(excess / 0.10),
        "torso_forward_lean": jnp.square(jnp.maximum(pitch - math.radians(4.0), 0.0)),
        "tracking_vy": moving * jnp.exp(-jnp.square((vy - cmd[:, 1]) / 0.18)),
        "tracking_yaw_straight": moving * straight * jnp.exp(-jnp.square(yaw_rate / 0.10)),
    }


def foot_separation(robot):
    """Signed left minus right ankle displacement along the pelvis heading and to its left."""
    yaw = jnp.arctan2(robot.R[:, 1, 0], robot.R[:, 0, 0])
    dx = robot.feet_p[:, 0, 0] - robot.feet_p[:, 1, 0]
    dy = robot.feet_p[:, 0, 1] - robot.feet_p[:, 1, 1]
    return jnp.cos(yaw) * dx + jnp.sin(yaw) * dy, jnp.cos(yaw) * dy - jnp.sin(yaw) * dx


def reward_terms(robot: Robot, foot_heights, a, a_prev, cmd, phase, *, velocity_ema=None, sole_gap=None, pitch=None):
    """Unweighted terms of one step. foot_heights (N, 2): foot contact points over the terrain; phase / cmd: the ones the
    policy observed when it chose `a` (spec 6, timing)."""
    v_b = jnp.einsum("nji,nj->ni", robot.R, robot.v)  # velocity in the pelvis frame
    g = projected_gravity(robot.R)
    stride, lateral = foot_separation(robot)
    g_feet = jnp.einsum("nfji,j->nfi", robot.feet_R, GRAVITY)  # gravity in each foot's frame (zero x and y when flat)
    terms = {
        "tracking_lin_vel": jnp.exp(-jnp.sum(jnp.square(cmd[:, :2] - v_b[:, :2]), -1) / 0.25),
        "tracking_ang_vel": jnp.exp(-jnp.square(cmd[:, 2] - robot.w[:, 2]) / 0.25),
        "ang_vel_xy": jnp.sum(jnp.square(robot.w[:, :2]), -1),
        "orientation": jnp.sum(jnp.square(g[:, :2]), -1),
        "action_rate": jnp.sum(jnp.square(a_prev - a), -1),
        "alive": jnp.ones(robot.q.shape[0]),
    }
    if velocity_ema is not None:
        terms.update(_blind_walk_terms(robot, foot_heights, cmd, phase, velocity_ema[:, :3], sole_gap, lateral, stride))
        if pitch is not None:
            terms.update(_blind_walk_v2_terms(robot, cmd, velocity_ema, pitch))
        # Keep a finite derivative for a perfectly level sole.
        terms["feet_ori"] = jnp.sqrt(jnp.sum(g_feet[..., :2] ** 2, axis=-1) + 1e-8).sum(-1)
    else:
        err_h = jnp.sum(jnp.square(foot_heights - swing_height(phase)), -1)
        terms["feet_phase"] = jnp.exp(-err_h / 0.008)
        terms["pose"] = jnp.sum(POSE_W * jnp.square(robot.q - DEFAULT_Q), -1)
        terms["close_feet_xy"] = (jnp.abs(lateral) < 0.15).astype(jnp.float32)
        terms["feet_ori"] = jnp.sum(jnp.linalg.norm(g_feet[..., :2], axis=-1), -1)
    return terms


TERMS = tuple(f.name for f in dataclasses.fields(RewardCfg))  # the reward terms, in the order of every per-term array


def weighted(terms, cfg: RewardCfg, penalty_scale):
    """The summands w_i dt r_i of the reward (Holosoma logs their episode sums as Episode/rew_<term>)."""
    w = dataclasses.asdict(cfg)
    return {k: DT * weight * (penalty_scale if k in SCALED_TERMS else 1.0) * terms[k] for k, weight in w.items()}


def reward(terms, cfg: RewardCfg, penalty_scale):
    """The reward of one step: the sum of the weighted terms."""
    return sum(weighted(terms, cfg, penalty_scale).values())


# ------------------------------------------------------------------ curriculum (spec 10)
@dataclasses.dataclass(frozen=True)
class CurriculumCfg:
    """Penalty scale s, shared by all envs, updated once per policy step from the average episode length: s *= 1 - degree
    below 150 steps, s *= 1 + degree above 750, clipped to [min, max]. The average is an EMA over finished episodes with
    weight min(n / K, 1), K = 1000 * num_envs / 4096."""

    initial: float = 0.1
    min: float = 0.0
    max: float = 1.0
    degree: float = 0.00025
    down: float = 150.0
    up: float = 750.0


PPO_CURRICULUM = CurriculumCfg()
FAST_SAC_CURRICULUM = CurriculumCfg(initial=0.5, min=0.5, degree=0.001)


def curriculum_step(cfg: CurriculumCfg, scale, avg_len, finished_lengths, finished, num_envs: int):
    """Average-episode tracker on this step's finished episodes, then the per-step penalty-scale update."""
    k = max(1, int(1000 * num_envs / 4096))
    n = finished.sum()
    w = jnp.minimum(n / k, 1.0)
    mean = jnp.sum(jnp.where(finished, finished_lengths, 0.0)) / jnp.maximum(n, 1)
    avg_len = jnp.where(n > 0, avg_len * (1 - w) + mean * w, avg_len)
    scale = jnp.where(avg_len < cfg.down, scale * (1 - cfg.degree), jnp.where(avg_len > cfg.up, scale * (1 + cfg.degree), scale))
    return jnp.clip(scale, cfg.min, cfg.max), avg_len


# ------------------------------------------------------------------ domain randomization (spec 9)
# "setup only": drawn once per env when the simulator is built; the others are redrawn at every reset or on a schedule
MASS_BODIES = ("pelvis", "left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link", "left_knee_link",
               "right_hip_yaw_link", "right_hip_roll_link", "right_hip_pitch_link", "right_knee_link")  # fmt: skip
MASS_SCALE = (0.9, 1.2)  # the masses of MASS_BODIES times U, inertia scaled by the same ratio (setup only)
TORSO_ADDED_MASS = (-1.0, 3.0)  # kg on torso_link (setup only)
TORSO_COM = 0.05  # +-m per axis on torso_link (setup only)
FRICTION = (0.5, 1.25)  # range of the friction coefficient; each env gets one of 64 equally spaced values (setup only)
FRICTION_BUCKETS = 64
GAIN_SCALE = (0.9, 1.1)  # kp and kd per (env, joint), every reset
MAX_DELAY = 1  # action delay in policy steps, U{0, 1} per env at every reset
PUSH_INTERVAL = (5.0, 10.0)  # s between pushes, per env; a push overwrites the root's world (vx, vy) with U[-1, 1] each
PUSH_VEL = 1.0

# ------------------------------------------------------------------ resets (spec 8)
SPAWN_HEIGHT = 0.8  # pelvis height above the tile origin (the terrain at the spawn point is not looked up)
SPAWN_XY = 1.0  # U[-1, 1] m offset from the tile origin
SPAWN_VEL = 0.5  # all six root velocities U[-0.5, 0.5] (world frame)
SPAWN_Q = (0.5, 1.5)  # q = q0 * U, joints with q0 = 0 start at 0; qd = 0
