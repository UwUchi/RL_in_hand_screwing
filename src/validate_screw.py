"""Dynamic acceptance checks for the screw scene."""

import argparse

import mujoco
import numpy as np

from src.screw import SCENES, RESIDUAL_LIMIT, TURN, ScrewEnv


PALM_POSITION_LIMIT_M = 1e-5
PALM_ROTATION_LIMIT_RAD = np.deg2rad(0.01)


def require(condition, message):
    """Raise a RuntimeError if the condition is false."""
    if not condition:
        raise RuntimeError(message)


def validate(scene="mesh"):
    env = ScrewEnv(scene=scene)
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

    palm = model.body("hand_palm").id
    mujoco.mj_resetDataKeyframe(model, data, env.pregrasp.id)
    mujoco.mj_kinematics(model, data)
    pregrasp_position = data.xpos[palm].copy()
    pregrasp_orientation = data.xquat[palm].copy()
    orientation_error = np.zeros(3)
    rotations = []
    for tangential_force in (0.0, 2.0):
        env.reset()
        loaded = False
        max_residual = env.max_residual
        max_palm_position_error = 0.0
        max_palm_rotation_error = 0.0
        for _ in range(400):
            mujoco.mj_forward(model, data)
            loaded |= env.tip_contacts().sum() >= 2
            env.hold_arm()
            env.preload_fingers(tangential_force)
            mujoco.mj_step(model, data)
            max_residual = max(max_residual, abs(env.residual()))
            mujoco.mj_kinematics(model, data)
            position_error = np.linalg.norm(data.xpos[palm] - pregrasp_position)
            mujoco.mju_subQuat(orientation_error, data.xquat[palm], pregrasp_orientation)
            rotation_error = np.linalg.norm(orientation_error)
            require(position_error <= PALM_POSITION_LIMIT_M, "Palm moved more than 0.01 mm.")
            require(rotation_error <= PALM_ROTATION_LIMIT_RAD, "Palm rotated more than 0.01 degrees.")
            max_palm_position_error = max(max_palm_position_error, position_error)
            max_palm_rotation_error = max(max_palm_rotation_error, rotation_error)
        require(loaded, "Fingertips did not contact the nut during the load test.")
        require(max_residual <= RESIDUAL_LIMIT, "Fingertip loading exceeded 0.1 mm residual.")
        rotations.append(float(data.qpos[env.hinge] - env.start_angle))
        print(f"Tangential fingertip force {tangential_force:.1f} N: "
              f"rotation {rotations[-1]:+.4f} rad, peak residual {max_residual*1000:.4f} mm, "
              f"peak palm drift {max_palm_position_error*1000:.6f} mm / "
              f"{np.rad2deg(max_palm_rotation_error):.6f} deg")
    require(rotations[1] < -0.01 and rotations[0] - rotations[1] > 0.01,
            "Fingertip pushing did not drive clockwise rotation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="mesh")
    validate(parser.parse_args().scene)
