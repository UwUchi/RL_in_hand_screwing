"""MuJoCo environment and PPO entry point for one clockwise turn."""

import argparse
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


SCENE = Path(__file__).resolve().parents[1] / "assets" / "MJCF" / "scene_screw.xml"
RESIDUAL_LIMIT = 1e-4  # m
TURN = 2.0 * np.pi
POSITION_INCREMENT = 0.05  # rad per control step
POSITION_KP = 4.0
POSITION_KD = 0.10
ACTION_MODES = ("position", "torque")


class ScrewEnv(gym.Env):
    """Hold the arm at the pregrasp pose and control nine finger joints."""

    def __init__(self, action_mode="position"):
        super().__init__()
        if action_mode not in ACTION_MODES:
            raise ValueError(f"Unknown action mode: {action_mode}")
        self.action_mode = action_mode
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        model = self.model
        self.arm = [model.actuator(f"joint{i}").id for i in range(1, 8)]
        self.fingers = [model.actuator(f"joint_{i}_0").id for i in range(9)]
        self.arm_dofs = [model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        finger_joints = [model.joint(f"joint_{i}_0") for i in range(9)]
        self.finger_dofs = [joint.dofadr[0] for joint in finger_joints]
        self.finger_qpos = [joint.qposadr[0] for joint in finger_joints]
        self.finger_position_limits = model.jnt_range[[joint.id for joint in finger_joints]].T
        self.slide = model.joint("nut_slide").qposadr[0]
        self.hinge = model.joint("nut_hinge").qposadr[0]
        self.nut = model.geom("nut_collision").id
        self.nut_body = model.body("nut").id
        self.tips = [
            geom for geom in range(model.ngeom)
            if model.geom_group[geom] == 3
            and model.geom_dataid[geom] == model.mesh("f4").id
            and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        ]
        self.pitch_coefficient = model.eq_data[model.equality("nut_screw").id, 1]
        self.pregrasp = model.key("screw_pregrasp")
        self.finger_torque_limits = model.actuator_ctrlrange[self.fingers].T
        self.torque_limit = self.finger_torque_limits[1]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(9,), dtype=np.float32)
        size = model.nq + model.nv + len(self.tips) + len(self.fingers)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.tip_jacobian = np.zeros((3, model.nv))

    def residual(self):
        return float(self.data.qpos[self.slide] - self.pitch_coefficient * self.data.qpos[self.hinge])

    def tip_contacts(self):
        contacting = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.geom1 == self.nut:
                contacting.add(contact.geom2)
            elif contact.geom2 == self.nut:
                contacting.add(contact.geom1)
        return np.array([tip in contacting for tip in self.tips])

    def hold_arm(self):
        model, data = self.model, self.data
        # Compensate bias through the existing position servo's force law.
        target = self.pregrasp.ctrl[self.arm] + (
            data.qfrc_bias[self.arm_dofs] / model.actuator_gainprm[self.arm, 0]
        )
        data.ctrl[self.arm] = np.clip(target, *model.actuator_ctrlrange[self.arm].T)

    def preload_fingers(self, tangential_force=0.0):
        model, data = self.model, self.data
        torque = data.qfrc_bias[self.finger_dofs] - 0.1 * data.qvel[self.finger_dofs]
        for tip in self.tips:
            radial = data.geom_xpos[tip] - data.xpos[self.nut_body]
            radial[2] = 0.0
            radial /= np.linalg.norm(radial)
            tangent = np.array([radial[1], -radial[0], 0.0])
            force = -3.0 * radial + tangential_force * tangent
            mujoco.mj_jacGeom(model, data, self.tip_jacobian, None, tip)
            torque += self.tip_jacobian[:, self.finger_dofs].T @ force
        data.ctrl[self.fingers] = np.clip(torque, -self.torque_limit, self.torque_limit)

    def observation(self):
        return np.concatenate((
            self.data.qpos, self.data.qvel, self.tip_contacts(),
            self.data.ctrl[self.fingers] / self.torque_limit,
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        model, data = self.model, self.data
        # Keyframe reset preserves externally applied forces from the previous run.
        mujoco.mj_resetData(model, data)
        mujoco.mj_resetDataKeyframe(model, data, self.pregrasp.id)
        max_residual = 0.0
        for _ in range(100):
            mujoco.mj_forward(model, data)
            self.hold_arm()
            self.preload_fingers()
            mujoco.mj_step(model, data)
            max_residual = max(max_residual, abs(self.residual()))
        mujoco.mj_forward(model, data)
        if not self.tip_contacts().all() or max_residual > RESIDUAL_LIMIT:
            raise RuntimeError("The screw pregrasp failed to settle with three fingertip contacts.")
        self.start_angle = float(data.qpos[self.hinge])
        self.start_slide = float(data.qpos[self.slide])
        self.preload_torque = data.ctrl[self.fingers].copy()
        self.position_torque_offset = self.preload_torque + POSITION_KD * data.qvel[self.finger_dofs]
        self.max_residual = max_residual
        self.steps = 0
        return self.observation(), {"max_coupling_residual_m": max_residual}

    def step(self, action):
        model, data = self.model, self.data
        action = np.clip(action, -1.0, 1.0)
        if self.action_mode == "position":
            target_position = np.clip(
                data.qpos[self.finger_qpos] + POSITION_INCREMENT * action,
                *self.finger_position_limits,
            )
        else:
            # Preserve the initial preload at zero and expose the full motor range.
            available = self.torque_limit - np.sign(action) * self.preload_torque
            torque = self.preload_torque + action * available
        previous_angle = float(data.qpos[self.hinge])
        warning_counts = data.warning.number.copy()
        # Smooth abrupt torque changes at first contact (50 ms time constant).
        blend = -np.expm1(-model.opt.timestep / 0.05)
        invalid = False
        for _ in range(10):
            mujoco.mj_forward(model, data)
            self.hold_arm()
            if self.action_mode == "position":
                torque = np.clip(
                    self.position_torque_offset
                    + POSITION_KP * (target_position - data.qpos[self.finger_qpos])
                    - POSITION_KD * data.qvel[self.finger_dofs],
                    *self.finger_torque_limits,
                )
            data.ctrl[self.fingers] += blend * (torque - data.ctrl[self.fingers])
            mujoco.mj_step(model, data)
            residual = abs(self.residual())
            self.max_residual = max(self.max_residual, residual)
            invalid = (
                not np.isfinite(residual)
                or residual > RESIDUAL_LIMIT
                or np.any(data.warning.number > warning_counts)
            )
            if invalid:
                break

        mujoco.mj_forward(model, data)
        self.steps += 1
        turn = self.start_angle - data.qpos[self.hinge]
        travel = self.start_slide - data.qpos[self.slide]
        expected_travel = self.pitch_coefficient * TURN
        success = not invalid and turn >= TURN and abs(travel - expected_travel) <= RESIDUAL_LIMIT
        reward = -1.0 if invalid else (previous_angle - data.qpos[self.hinge]) / TURN
        if success:
            reward += 1.0
        info = {
            "is_success": bool(success),
            "simulation_anomaly": bool(invalid),
            "turn_rad": float(turn),
            "travel_m": float(travel),
            "max_coupling_residual_m": self.max_residual,
        }
        terminated = bool(success or invalid)
        truncated = self.steps >= 800 and not terminated
        return self.observation(), float(reward), terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--action-mode", choices=ACTION_MODES, default="position")
    parser.add_argument("--output", type=Path, help="Defaults to runs/screw_<action-mode>.")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    from src.validate_screw import validate

    validate()
    output = args.output if args.output is not None else Path("runs") / f"screw_{args.action_mode}"
    output.mkdir(parents=True, exist_ok=True)
    metrics = ("is_success", "simulation_anomaly", "turn_rad", "travel_m", "max_coupling_residual_m")
    env = Monitor(ScrewEnv(args.action_mode), str(output / "episodes"), info_keywords=metrics)
    agent = PPO(
        "MlpPolicy", env, seed=args.seed, device="cpu", n_steps=256, batch_size=64,
        policy_kwargs={"log_std_init": -2.0}, verbose=1,
    )
    try:
        agent.learn(total_timesteps=args.steps, log_interval=4)
        agent.save(output / "ppo_screw")
    finally:
        env.close()


if __name__ == "__main__":
    main()
