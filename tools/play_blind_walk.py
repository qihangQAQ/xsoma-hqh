"""Drive one G1 on flat ground with an XSoma policy in native MuJoCo.

    python tools/play_blind_walk.py
    python tools/play_blind_walk.py --run runs/g1_blind_walk_v2
    python tools/play_blind_walk.py --run runs/g1_blind_walk
    python tools/play_blind_walk.py --run runs/g1_mix_2048
    python tools/play_blind_walk.py --ckpt runs/g1_mix_2048/ckpt/0001.npz

Hold W/S to walk, A/D to sidestep and Q/E to turn. Space stops, R resets, Esc exits.
Drag with the left mouse button to orbit and scroll to zoom.
"""

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    os.environ["JAX_PLATFORMS"] = "cpu"  # Leave the training GPU available.

import glfw  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from xsoma import evaluate, nets, scene, task  # noqa: E402
from xsoma.rot import quat_to_mat  # noqa: E402


# Forward and left in m/s, counterclockwise yaw in rad/s.
KEY_COMMANDS = {
    glfw.KEY_W: (0.2, 0.0, 0.0),
    glfw.KEY_S: (-0.6, 0.0, 0.0),
    glfw.KEY_A: (0.0, 0.5, 0.0),
    glfw.KEY_D: (0.0, -0.5, 0.0),
    glfw.KEY_Q: (0.0, 0.0, 1.0),
    glfw.KEY_E: (0.0, 0.0, -1.0),
}


def flat_model(foot="capsules", foot_collision=False):
    mesh_dir = Path(scene.G1_XML).parent / "meshes"
    visual = bool(os.environ.get("XSOMA_G1_XML")) or (
        mesh_dir.is_dir() and all((mesh_dir / line.split()[1]).is_file()
                                  for line in (ROOT / "tools/mesh_sha256.txt").read_text().splitlines() if line.strip())
    )
    spec = scene.spec(foot=foot, visual=visual, foot_collision=foot_collision)
    # The camera light keeps the joints visible when orbiting around the robot.
    lighting = spec.visual.headlight
    lighting.ambient = [0.40, 0.40, 0.42]
    lighting.diffuse = [0.32, 0.32, 0.32]
    lighting.specular = [0.06, 0.06, 0.06]
    key = spec.worldbody.add_light(name="key", pos=[0, 0, 5], dir=[-0.45, 0.60, -1.0],
                                   diffuse=[0.72, 0.69, 0.65], specular=[0.12] * 3, castshadow=True)
    fill = spec.worldbody.add_light(name="fill", pos=[0, 0, 5], dir=[0.65, -0.4, -0.8],
                                    diffuse=[0.23, 0.26, 0.30], specular=[0.0] * 3, castshadow=False)
    key.type = fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    horizon = [0.78, 0.84, 0.90]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     width=64, height=64, rgb1=horizon, rgb2=horizon)
    spec.visual.rgba.fog = [*horizon, 1.0]
    spec.visual.map.fogstart, spec.visual.map.fogend = 4.0, 14.0
    # A fixed grid makes foot slip and changes in speed visible under the following camera.
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=256, height=256, rgb1=[0.48, 0.54, 0.60], rgb2=[0.58, 0.64, 0.70])
    material = spec.add_material(name="ground", texuniform=True, texrepeat=[1, 1], specular=0.05)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.geom("floor").material = "ground"
    model = spec.compile()
    if not visual:
        print("Showing collision geometry. For the G1 meshes run: bash tools/download_meshes.sh")
        model.geom_rgba[model.geom_group == 3] = [0.80, 0.87, 0.91, 1.0]
    return model


@jax.jit
def policy_action(params, qpos, qvel, last_action, command, frame):
    # MuJoCo free joints give world linear velocity and pelvis-frame angular velocity.
    robot = task.Robot(qpos[:, :3], quat_to_mat(qpos[:, 3:7]), qvel[:, :3], qvel[:, 3:6],
                       qpos[:, 7:], qvel[:, 6:], None, None, None)
    # Nominal 1 Hz gait with alternating feet. Zero command selects the task's standing phase.
    phase = task.gait_phase(frame[None], jnp.ones(1), jnp.array([[0.0, -jnp.pi]]), command)
    obs, _ = task.observations(robot, last_action, command, phase)
    return nets.pi_apply(params, obs)


pd_torques = jax.jit(task.torques)


class BlindWalkPlayback:
    def __init__(self, checkpoint):
        self.params = evaluate.load_policy(checkpoint, which="avg")
        config = evaluate.checkpoint_config(checkpoint)
        self.model = flat_model(foot=config.get("foot", "capsules"), foot_collision=task.is_blind_walk(config.get("preset")))
        joints = tuple(self.model.joint(i).name.removeprefix("robot_").removesuffix("_joint")
                       for i in range(1, self.model.njnt))
        if joints != task.DOF or not np.array_equal(self.model.actuator_trnid[:, 0], np.arange(1, task.J + 1)):
            raise ValueError("G1 joint and actuator order must match the XSoma policy.")
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [0.0, 0.0, task.SPAWN_HEIGHT]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:] = task.DEFAULT_Q
        self.last_action = jnp.zeros((1, task.J), dtype=jnp.float32)
        self.frame = 0
        mujoco.mj_forward(self.model, self.data)

    def step(self, command):
        data = self.data
        self.last_action = policy_action(self.params, data.qpos[None].astype(np.float32), data.qvel[None].astype(np.float32),
                                         self.last_action, command[None], np.int32(self.frame))
        action = np.asarray(self.last_action[0])
        if not np.isfinite(action).all():
            raise ValueError("The policy produced a non-finite action.")
        # The next observation uses the raw action. Only the motor target is clipped.
        applied = np.clip(action, -task.ACTION_CLIP, task.ACTION_CLIP)
        for _ in range(task.DECIMATION):
            data.ctrl[:] = pd_torques(data.qpos[7:], data.qvel[6:], applied, 1.0, 1.0)
            mujoco.mj_step(self.model, data)
        mujoco.mj_forward(self.model, data)
        self.frame += 1


def add_arrow(view, origin, velocity, color):
    if np.linalg.norm(velocity) < 0.03:
        return
    geom = view.geoms[view.ngeom]
    arrow = mujoco.mjtGeom.mjGEOM_ARROW
    mujoco.mjv_initGeom(geom, arrow, np.zeros(3), origin, np.eye(3).ravel(), np.asarray(color, np.float32))
    end = origin + np.array([velocity[0], velocity[1], 0.0])
    mujoco.mjv_connector(geom, arrow, 0.018, origin, end)
    view.ngeom += 1


class Viewer:
    def __init__(self, window, sim):
        self.sim = sim
        self.held = set()
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = sim.model.body("robot_pelvis").id
        self.camera.lookat[:] = sim.data.qpos[:3]
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 120, -19, 2.8
        self.view = mujoco.MjvScene(sim.model, maxgeom=1000)
        self.view.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.view.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = sim.model.nmesh == 0
        self.options.sitegroup[:] = 0
        self.cursor = glfw.get_cursor_pos(window)
        glfw.set_key_callback(window, self.on_key)
        glfw.set_window_focus_callback(window, self.on_focus)
        glfw.set_cursor_pos_callback(window, self.drag)
        glfw.set_scroll_callback(window, self.zoom)

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            self.held.discard(key)
        elif action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key in (glfw.KEY_SPACE, glfw.KEY_R):
                self.held.clear()
                if key == glfw.KEY_R:
                    self.sim.reset()
                    self.camera.lookat[:] = self.sim.data.qpos[:3]
            elif key in KEY_COMMANDS:
                self.held.add(key)

    def on_focus(self, window, focused):
        if not focused:
            self.held.clear()

    def command(self):
        command = np.zeros(3, dtype=np.float32)
        for key in self.held:
            command += KEY_COMMANDS[key]
        return command

    def drag(self, window, x, y):
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= 0.3 * (x - self.cursor[0])
            self.camera.elevation = np.clip(self.camera.elevation - 0.3 * (y - self.cursor[1]), -89, 89)
        self.cursor = x, y

    def zoom(self, window, dx, dy):
        self.camera.distance = np.clip(self.camera.distance * 0.9**dy, 0.4, 20.0)

    def draw(self, viewport, context, command):
        data = self.sim.data
        mujoco.mjv_updateScene(self.sim.model, data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.view)

        # Rotate the command into the world for drawing and measurements into the heading frame for display.
        rotation = data.body("robot_pelvis").xmat.reshape(3, 3)
        x, y, z = rotation[:, 0]
        heading = np.array([[x, -y], [y, x]]) / max(np.hypot(x, y), 1e-6)
        vx, vy = heading.T @ data.qvel[:2]
        wx, wy, wz = rotation @ data.qvel[3:6]
        yaw_rate = wz - z * (x * wx + y * wy) / max(x * x + y * y, 1e-6)
        add_arrow(self.view, data.qpos[:3] + [0, 0, 0.12], heading @ command[:2], [1.0, 0.12, 0.10, 1.0])
        add_arrow(self.view, data.qpos[:3] + [0, 0, 0.02], data.qvel[:2], [0.10, 0.48, 1.0, 1.0])
        mujoco.mjr_render(viewport, self.view, context)

        def values(forward, left, yaw):
            return f"Vx {forward:+.2f}   Vy {left:+.2f} m/s   Yaw {yaw:+.2f} rad/s"

        font = mujoco.mjtFont.mjFONT_NORMAL
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
                           "Command (red)\nMeasured (blue)", f"{values(*command)}\n{values(vx, vy, yaw_rate)}", context)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, viewport,
                           "W/S Walk   A/D Sidestep   Q/E Turn\nSpace Stop   R Reset   Esc Exit", "", context)


def run(sim, checkpoint):
    if not glfw.init():
        raise SystemExit("GLFW could not open a display. Run from a graphical desktop.")
    context = None
    try:
        window = glfw.create_window(1280, 800, f"XSoma | G1 BlindWalk | {checkpoint.name}", None, None)
        if not window:
            raise SystemExit("GLFW could not create the MuJoCo window.")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(sim.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        viewer = Viewer(window, sim)
        deadline = time.monotonic()
        while True:
            glfw.poll_events()
            if glfw.window_should_close(window):
                break
            command = viewer.command()
            sim.step(command)
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                viewer.draw(mujoco.MjrRect(0, 0, width, height), context, command)
                glfw.swap_buffers(window)
            deadline += task.DT
            now = time.monotonic()
            if deadline > now:
                time.sleep(deadline - now)
            else:
                deadline = now
    finally:
        if context is not None:
            context.free()
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, default=ROOT / "runs/g1_mix_2048", help="Run directory with a ckpt/ folder")
    source.add_argument("--ckpt", type=Path, help="Specific XSoma .npz checkpoint")
    args = parser.parse_args()
    checkpoint = args.ckpt
    if checkpoint is None:
        # Training writes NNNN.tmp.npz before atomically publishing NNNN.npz.
        saved = (p for p in (args.run / "ckpt").glob("*.npz") if p.stem.isdigit())
        checkpoint = max(saved, key=lambda p: int(p.stem), default=None)
        if checkpoint is None:
            parser.error(f"No numbered XSoma checkpoints in {args.run / 'ckpt'}")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    print(f"Loading averaged policy from {checkpoint}", flush=True)
    run(BlindWalkPlayback(checkpoint), checkpoint)


if __name__ == "__main__":
    main()
