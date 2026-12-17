"""CPU checks for the two blind-walk presets. Run with python tests/test_blind_walk_v2.py."""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

from xsoma import task
from xsoma.rot import axis_angle_to_mat


def test_commands():
    key, n = jax.random.PRNGKey(12), 50000
    old, freq = task.sample_commands(key, n, "blind_walk")
    new, freq2 = task.sample_commands(key, n, "blind_walk_v2")
    np.testing.assert_array_equal(freq, freq2)
    x, y, yaw = np.asarray(new).T
    forward = (x >= 0.6) & (y == 0) & (yaw == 0)
    diagonal = (x >= 0.6) & (y != 0) & (yaw == 0)
    sideways = (x == 0) & (np.abs(y) >= 0.35) & (yaw == 0)
    unchanged = ~(forward | diagonal | sideways)
    np.testing.assert_array_equal(np.asarray(old)[unchanged], np.asarray(new)[unchanged])
    np.testing.assert_allclose([forward.mean(), diagonal.mean(), sideways.mean()], [0.1, 0.1, 0.05], atol=0.006)
    assert np.all((0.15 <= np.abs(y[diagonal])) & (np.abs(y[diagonal]) <= 0.55))
    assert np.all(np.abs(y[sideways]) <= 0.90)
    for group in (diagonal, sideways):
        assert abs((y[group] > 0).mean() - 0.5) < 0.04


def test_rewards():
    # Heading along world +Y, tilted pelvis, horizontal leftward velocity along -X.
    def rotation(axis, degrees):
        return axis_angle_to_mat(jnp.eye(3)[axis], jnp.deg2rad(jnp.array([degrees])))

    R = rotation(2, 90) @ rotation(1, 10) @ rotation(0, 15)
    q = jnp.asarray(task.DEFAULT_Q)[None]
    feet = jnp.array([[[-0.1, 0., 0.], [0.1, 0., 0.]]])
    robot = task.Robot(jnp.array([[0., 0.15, 0.75]]), R, jnp.array([[-0.18, 1., 0.5]]), 0.1 * R[:, 2, :],
                       q, jnp.zeros_like(q), feet, feet, jnp.broadcast_to(jnp.eye(3), (1, 2, 3, 3)))
    ema = task.filtered_velocity(robot, jnp.zeros((1, 5)), include_heading=True)
    np.testing.assert_allclose(ema[:, 3:] / (1 - np.exp(-task.DT / 0.2)), [[0.18, 0.1]], atol=1e-6)
    pitch = task.torso_pitch(rotation(1, 8))
    z = jnp.zeros((1, 2))
    command = jnp.array([[1., 0., 0.]])
    history = ema.at[0, 3:].set(jnp.array([0.18, 0.1]))

    def score(rb, cmd, angle):
        return task.reward_terms(rb, z, q, q, cmd, z, velocity_ema=history, sole_gap=z[:, 0], pitch=angle)

    v1 = task.reward_terms(robot, z, q, q, command, z, velocity_ema=history[:, :3], sole_gap=z[:, 0])
    v2 = score(robot, command, pitch)
    assert set(v2) == set(task.reward_names("blind_walk_v2"))
    assert set(v1) == set(task.reward_names("blind_walk"))
    for name in v1:
        assert getattr(task.BLIND_WALK_REWARD, name) == getattr(task.BLIND_WALK_V2_REWARD, name)
        np.testing.assert_array_equal(v1[name], v2[name])
    np.testing.assert_allclose(v2["pelvis_forward_offset"], 0.25, atol=1e-6)
    np.testing.assert_allclose(v2["torso_forward_lean"], np.deg2rad(4) ** 2, atol=1e-6)
    np.testing.assert_allclose([v2["tracking_vy"], v2["tracking_yaw_straight"]], np.exp(-1), atol=1e-6)
    slow = score(robot, command * 0.2, task.torso_pitch(rotation(1, -8)))
    for name in v2.keys() - v1.keys():
        np.testing.assert_array_equal(slow[name], 0.0)
    assert score(robot, command.at[0, 2].set(0.2), pitch)["tracking_yaw_straight"].item() == 0

    def total(p, angle):
        return task.reward(score(robot._replace(p=p), command, angle), task.BLIND_WALK_V2_REWARD, 1.).sum()

    dp, da = jax.jit(jax.grad(total, argnums=(0, 1)))(robot.p, pitch)
    assert dp[0, 1] < 0 and da[0] < 0


if __name__ == "__main__":
    test_commands()
    test_rewards()
    print("Blind-walk V2 checks passed.")
