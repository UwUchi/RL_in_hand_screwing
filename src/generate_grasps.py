"""Print MJCF pregrasp keys for the primitive scene, using IK and dynamic grasp screening."""

import argparse
import sys
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

if __package__:
    from .grasp_poses import RANDOM_POSES
else:
    from grasp_poses import RANDOM_POSES

SCENE = Path(__file__).resolve().parents[1] / "assets/MJCF/scene_screw_primitive.xml"


def tilted_grasp(model, degrees):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("screw_pregrasp").id)
    mujoco.mj_forward(model, data)
    palm = data.body("hand_palm")
    center = data.body("nut").xpos
    tilt = Rotation.from_euler("x", degrees, degrees=True).as_matrix()
    target = center + tilt @ (palm.xpos - center)
    orientation = tilt @ palm.xmat.reshape(3, 3)
    names = [f"joint{i}" for i in range(1, 8)]
    joints = [model.joint(name).id for name in names]
    arm = model.jnt_qposadr[joints]
    jac = np.empty((6, model.nv))
    for _ in range(50):
        rot = Rotation.from_matrix(orientation @ palm.xmat.reshape(3, 3).T)
        error = np.r_[target - palm.xpos, rot.as_rotvec()]
        if np.linalg.norm(error) < 1e-9:
            data.ctrl[[model.actuator(name).id for name in names]] = data.qpos[arm]
            return data.qpos.copy(), data.ctrl.copy()
        mujoco.mj_jacBody(model, data, jac[:3], jac[3:], palm.id)
        j = jac[:, model.jnt_dofadr[joints]]
        delta = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), error)
        data.qpos[arm] = np.clip(data.qpos[arm] + delta, *model.jnt_range[joints].T)
        mujoco.mj_forward(model, data)
    raise RuntimeError(f"IK failed for {degrees} degrees")


def fit_grasp(env, pose, seed):
    """Fit the arm and fingers together, using the three alternate nut faces."""
    model, data = env.model, env.data
    env._select_grasp(pose)
    qpos, ctrl = env.pregrasp.qpos.copy(), env.pregrasp.ctrl.copy()
    mujoco.mj_resetDataKeyframe(model, data, env.pregrasp.id)
    indices = env.arm_qpos + env.finger_qpos
    lo, hi = model.jnt_range[model.dof_jntid[env.arm_dofs + env.finger_dofs]].T
    initial = qpos[indices]
    rng = np.random.default_rng(seed)
    # Keep the tips within the nut's height, with clearance for the preload.
    heights = rng.uniform(-0.010, 0.010, 3)
    directions = np.array([[0, -1], [-np.sqrt(0.75), 0.5], [np.sqrt(0.75), 0.5]])
    yaw = Rotation.from_euler("z", rng.uniform(-0.09, 0.09)).as_matrix()
    targets = 0.0367 * directions @ yaw[:2, :2]
    # Leave some slack for settling before checking the 15% target.
    margin = 0.23
    perturbation = np.random.default_rng(seed).normal(size=len(indices))
    reference = initial + 0.5 * perturbation

    def errors(q):
        data.qpos[indices] = q
        mujoco.mj_fwdPosition(model, data)
        tips = data.geom_xpos[env.tips] - data.xpos[env.nut_body]
        fraction = ((q - lo) / (hi - lo))[7:]
        shortfall = np.maximum(0, margin - np.minimum(fraction, 1 - fraction))
        return np.r_[((tips[:, :2] - targets) / 0.0003).ravel(),
                     (tips[:, 2] - heights) / 0.010, shortfall * 100, (q - reference) * 0.2]

    start = np.clip(initial + 0.05 * perturbation, lo, hi)
    result = least_squares(errors, start, bounds=(lo, hi), max_nfev=100)
    qpos[indices] = result.x
    ctrl[env.arm] = qpos[env.arm_qpos]
    return qpos, ctrl


def clockwise_reach(env):
    """Linearized clockwise tip travel with the palm locked, in metres."""
    model, data = env.model, env.data
    lower, upper = env.finger_position_limits - env.start_finger_position
    travel = []
    for tip in env.tips:
        x, y, _ = data.geom_xpos[tip] - data.xpos[env.nut_body]
        tangent = np.array([y, -x, 0]) / np.hypot(x, y)
        mujoco.mj_jacGeom(model, data, env.tip_jacobian, None, tip)
        gradient = tangent @ env.tip_jacobian[:, env.finger_dofs]
        travel.append(np.maximum(gradient * lower, gradient * upper).sum())
    return min(travel)


def optimized_grasp():
    """Screen in memory. Only emit a key after full dynamic acceptance."""
    if __package__:
        from .validate_screw import (ScrewEnv, check_contacts, finger_margin,
                                     validate_load, validate_resets)
    else:
        from validate_screw import (ScrewEnv, check_contacts, finger_margin,
                                    validate_load, validate_resets)

    # Revisit promising perturbations from the initial 80-start sweep on each pose.
    seeds = (10, 19, 31, 50, 61, 62, 75, 76)
    candidates = []
    with ScrewEnv(scene="primitive") as source, ScrewEnv(scene="primitive") as env:
        source._select_grasp("right")
        reference_turn = validate_load(source, verbose=False)
        for pose, seed in product(RANDOM_POSES, seeds):
            key = fit_grasp(source, pose, seed)
            # Use a private model for simulation so the IK starting poses never change.
            env.pregrasp.qpos[:], env.pregrasp.ctrl[:] = key
            env._select_grasp("default")
            try:
                env.reset(seed=0)
                check_contacts(env)
                if finger_margin(env) < 0.08:
                    continue
                reach = clockwise_reach(env)
                speed = np.linalg.norm(env.data.qvel[env.finger_dofs])
                torque = np.linalg.norm(env.preload_torque)
                turn = validate_load(env, verbose=False)
                margin = validate_resets(env, verbose=False)
            except RuntimeError as exc:
                print(f"Rejected {pose}/{seed}: {exc}", file=sys.stderr)
                continue

            # Compare margins in 5 percentage point bands so small differences
            # cannot outweigh large improvements in clockwise motion.
            score = (margin >= 0.15, turn >= reference_turn, int(margin * 20),
                     round(reach / 0.005), turn, -speed, -torque)
            report = (f"{pose}/{seed}: margin {margin:.2%}, turn {np.degrees(turn):.3f}°, "
                      f"linearized reach {reach*1000:.2f} mm")
            candidates.append((score, report, key))
    if not candidates:
        raise RuntimeError("No candidate passed grasp validation")
    _, report, key = max(candidates, key=lambda candidate: candidate[0])
    print(f"Selected {report}", file=sys.stderr)
    return key


def print_grasp(name, qpos, ctrl):
    print(f'    <key name="{name}"')
    print(f'         qpos="{" ".join(map(str, qpos))}"')
    print(f'         ctrl="{" ".join(map(str, ctrl))}"/>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=float, default=3)
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    if args.optimized:
        print_grasp("screw_optimized", *optimized_grasp())
    else:
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        for side, angle in (("left", args.degrees), ("right", -args.degrees)):
            print_grasp(f"screw_tilt_{side}", *tilted_grasp(model, angle))
