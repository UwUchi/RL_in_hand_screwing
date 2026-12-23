"""Print MJCF pregrasp keys for the primitive scene, using damped IK."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=float, default=3)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    for side, angle in (("left", args.degrees), ("right", -args.degrees)):
        qpos, ctrl = tilted_grasp(model, angle)
        print(f'    <key name="screw_tilt_{side}"')
        print(f'         qpos="{" ".join(map(str, qpos))}"')
        print(f'         ctrl="{" ".join(map(str, ctrl))}"/>')
