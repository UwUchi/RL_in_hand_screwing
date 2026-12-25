"""Dynamic acceptance checks for the screw scene."""

import argparse

import mujoco
import numpy as np

if __package__:
    from .screw import GRASP_KEYS, SCENES, RESIDUAL_LIMIT, TURN, ScrewEnv
else:
    from screw import GRASP_KEYS, SCENES, RESIDUAL_LIMIT, TURN, ScrewEnv


PALM_POSITION_LIMIT_M = 1e-5
PALM_ROTATION_LIMIT_RAD = np.deg2rad(0.01)


def require(condition, message):
    """Raise a RuntimeError if the condition is false."""
    if not condition:
        raise RuntimeError(message)


def validate_mechanics(env):
    model, data = env.model, env.data
    head = model.geom("bolt_head_collision").id
    hinge_dof = model.joint("nut_hinge").dofadr[0]

    for torque in (0.0, 0.1, -0.1):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        data.qfrc_applied[hinge_dof] = torque
        max_residual = 0.0
        max_downward_motion = 0.0
        touched_head = False
        for _ in range(5000):
            mujoco.mj_step(model, data)
            max_residual = max(max_residual, abs(env.residual()))
            max_downward_motion = max(max_downward_motion, -data.qpos[env.slide])
            touched_head |= any(
                head in contact.geom and any(g in env.nut_geoms for g in contact.geom)
                for contact in data.contact[:data.ncon]
            )
            if torque and np.sign(torque) * data.qpos[env.hinge] >= TURN:
                break
        require(max_residual <= RESIDUAL_LIMIT, f"Torque {torque}: coupling exceeded 0.1 mm.")
        require(not touched_head, f"Torque {torque}: nut touched the bolt head.")
        if torque:
            expected = np.sign(torque) * 0.002
            require(np.sign(torque) * data.qpos[env.hinge] >= TURN, "Nut did not complete a turn.")
            require(abs(data.qpos[env.slide] - expected) <= RESIDUAL_LIMIT, "Travel missed the pitch.")
        else:
            require(max_downward_motion < 5e-5, "Gravity moved the nut down by 0.05 mm or more.")
        print(f"Torque {torque:+.2f} N m: travel {data.qpos[env.slide]*1000:+.4f} mm, "
              f"peak residual {max_residual*1000:.4f} mm")


def check_contacts(env):
    for c in env.data.contact:
        if env.exempt_contacts[c.geom1, c.geom2]:
            continue
        require(env.nut_geoms.intersection(c.geom) and set(env.tips).intersection(c.geom),
                f"Unexpected collision between geoms {c.geom}")


def finger_margin(env):
    lo, hi = env.finger_position_limits
    q = env.start_finger_position
    return np.min(np.minimum(q - lo, hi - q) / (hi - lo))


def palm_reference(env):
    model, data = env.model, env.data
    mujoco.mj_resetDataKeyframe(model, data, env.pregrasp.id)
    mujoco.mj_kinematics(model, data)
    palm = data.body("hand_palm")
    return palm.xpos.copy(), palm.xquat.copy()


def check_palm(env, reference):
    position, orientation = reference
    palm = env.data.body("hand_palm")
    position_error = np.linalg.norm(palm.xpos - position)
    delta = np.zeros(3)
    mujoco.mju_subQuat(delta, palm.xquat, orientation)
    rotation_error = np.linalg.norm(delta)
    require(position_error <= PALM_POSITION_LIMIT_M, "Palm moved more than 0.01 mm.")
    require(rotation_error <= PALM_ROTATION_LIMIT_RAD, "Palm rotated more than 0.01 degrees.")
    return position_error, rotation_error


def validate_resets(env, *, verbose=True):
    reference = palm_reference(env)
    retries = 0
    minimum = 1.0
    for seed in range(100):
        env.reset(seed=seed)
        check_palm(env, reference)
        retries += env.grasp_retries > 0
        check_contacts(env)
        minimum = min(minimum, finger_margin(env))
    if verbose:
        print(f"{env.pregrasp.name}: {100-retries}/100 first attempts, minimum margin {minimum:.3%}")
    require(retries <= 1, "First-attempt success below 99%")
    require(minimum >= 0.08, "Less than 8% finger travel remaining")
    env.reset(seed=0)
    for _ in range(round(3 / (10 * env.model.opt.timestep))):
        _, _, terminated, truncated, info = env.step(np.zeros(9))
        require(not (terminated or truncated or info["warning_count"] or info["nonfinite_substeps"]),
                "Unexpected termination or instability during zero-action hold")
        check_palm(env, reference)
        require(env.tip_contacts().all(), "Lost contact during zero-action hold")
        check_contacts(env)
        require(env.max_residual <= RESIDUAL_LIMIT, "Excessive coupling residual during hold")
    if verbose:
        print(f"3 s zero-action hold: nut rotation {np.degrees(info['turn_rad']):+.3f}°")
    return minimum


def validate_load(env, *, verbose=True):
    model, data = env.model, env.data
    reference = palm_reference(env)
    rotations = []
    for tangential_force in (0.0, 2.0):
        env.reset(seed=0)
        loaded = False
        max_residual = env.max_residual
        max_palm_position_error = 0.0
        max_palm_rotation_error = 0.0
        for _ in range(400):
            mujoco.mj_forward(model, data)
            if env.scene == "primitive":
                check_contacts(env)
            loaded |= env.tip_contacts().sum() >= 2
            env.hold_arm()
            env.preload_fingers(tangential_force)
            mujoco.mj_step(model, data)
            max_residual = max(max_residual, abs(env.residual()))
            mujoco.mj_kinematics(model, data)
            position_error, rotation_error = check_palm(env, reference)
            max_palm_position_error = max(max_palm_position_error, position_error)
            max_palm_rotation_error = max(max_palm_rotation_error, rotation_error)
        require(loaded, "Fingertips did not contact the nut during the load test.")
        require(max_residual <= RESIDUAL_LIMIT, "Fingertip loading exceeded 0.1 mm residual.")
        rotations.append(float(data.qpos[env.hinge] - env.start_angle))
        if verbose:
            print(f"Tangential fingertip force {tangential_force:.1f} N: "
                  f"rotation {rotations[-1]:+.4f} rad, peak residual {max_residual*1000:.4f} mm, "
                  f"peak palm drift {max_palm_position_error*1000:.6f} mm / "
                  f"{np.rad2deg(max_palm_rotation_error):.6f} deg")
    require(rotations[1] < -0.01 and rotations[0] - rotations[1] > 0.01,
            "Fingertip pushing did not drive clockwise rotation.")
    return rotations[0] - rotations[1]


def validate(scene="mesh", grasp_pose="default"):
    with ScrewEnv(scene=scene, grasp_pose=grasp_pose) as env:
        validate_mechanics(env)
        if grasp_pose == "optimized":
            validate_resets(env)
        turn = validate_load(env)
    if grasp_pose == "optimized":
        with ScrewEnv(scene=scene, grasp_pose="right") as baseline:
            reference = validate_load(baseline, verbose=False)
        print(f"Net clockwise rotation: optimized {np.degrees(turn):.3f}°, right {np.degrees(reference):.3f}°")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="mesh")
    parser.add_argument("--grasp-pose", choices=GRASP_KEYS, default="default")
    args = parser.parse_args()
    validate(args.scene, args.grasp_pose)
