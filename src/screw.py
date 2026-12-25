"""MuJoCo environment and PPO entry point for clockwise screw rotation."""

from math import ceil
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


if __package__:
    from .grasp_poses import GRASP_KEYS, MAX_RETRIES, RANDOM_POSES
    from .self_collision import PAIR_NAMES, hand_geometry, update_timers
else:
    from grasp_poses import GRASP_KEYS, MAX_RETRIES, RANDOM_POSES
    from self_collision import PAIR_NAMES, hand_geometry, update_timers

SCENE = Path(__file__).resolve().parents[1] / "assets" / "MJCF" / "scene_screw.xml"
SCENES = {"mesh": SCENE, "primitive": SCENE.with_name("scene_screw_primitive.xml")}
RESIDUAL_LIMIT = 1e-4  # m
TURN = 2.0 * np.pi
FULL_TURN_DEG = 360.0
INITIAL_PHASE_LIMIT = np.deg2rad(15.0)
# RL env
MIN_EPISODE_STEPS = 1900
EPISODE_STEPS_REFERENCE_GOAL_DEG = 60.0
CURRICULUM_GOALS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 150, 170, 190, 260, 360)
CURRICULUM_MIN_STEPS = 5120
CURRICULUM_WINDOW = 30
CURRICULUM_MIN_SUCCESSES = 24
## action space
POSITION_INCREMENT = 0.05  # rad per control step
POSITION_KP = 4.0
POSITION_KD = 0.10
## observation space
TIP_POSITION_SCALE = 0.05  # m
TIP_FORCE_SCALE = 3.0  # N

# reward
ROTATION_SCALE = np.deg2rad(30.0)
REW_ROT_MAX = 0.008  # 0.24 degrees of forward rotation per control step
DRIVE_TORQUE_REFERENCE = 0.10  # N m, calibrated against the 105-degree policy replay
POSE_PENALTY_WEIGHT = 1e-5  # reward per rad squared
DRIVE_REWARD_WEIGHT = 5e-5  # per finger, for a total ceiling of 1.5e-4 per step
ENERGY_REWARD_WEIGHT = 0.01 * 5 # reward per joule of absolute finger work
TORQUE_REWARD_WEIGHT = 3e-5  # reward per squared newton-meter
REWARD_MODES = ("base", "relational")



class ScrewEnv(gym.Env):
    """Hold the arm at the pregrasp pose and control nine finger joints."""

    def __init__(self, goal_deg=FULL_TURN_DEG,
                 *, max_episode_steps=None, reward_mode="base", scene="mesh", grasp_pose="default"):
        super().__init__()
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward mode: {reward_mode}")
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("The episode step limit must be positive.")
        self.reward_mode = reward_mode
        self.scene = scene
        self._fixed_max_episode_steps = max_episode_steps
        self.set_goal_degrees(goal_deg)
        self.model = mujoco.MjModel.from_xml_path(str(SCENES[scene]))
        self.data = mujoco.MjData(self.model)
        model = self.model
        arm_names = [f"joint{i}" for i in range(1, 8)]
        arm_joints = [model.joint(name) for name in arm_names]
        self.arm = [model.actuator(name).id for name in arm_names]
        self.fingers = [model.actuator(f"joint_{i}_0").id for i in range(9)]
        self.arm_dofs = [joint.dofadr[0] for joint in arm_joints]
        finger_joints = [model.joint(f"joint_{i}_0") for i in range(9)]
        self.finger_dofs = [joint.dofadr[0] for joint in finger_joints]
        self.finger_qpos = [joint.qposadr[0] for joint in finger_joints]
        self.finger_position_limits = model.jnt_range[[joint.id for joint in finger_joints]].T
        self.slide = model.joint("nut_slide").qposadr[0]
        hinge_joint = model.joint("nut_hinge")
        self.hinge = hinge_joint.qposadr[0]
        self.hinge_joint_id = hinge_joint.id
        self.nut_body = model.body("nut").id
        self.nut_geoms = {
            i for i, body in enumerate(model.geom_bodyid)
            if body == self.nut_body and (model.geom_contype[i] or model.geom_conaffinity[i])
        }
        owners, self.collision_lookup = hand_geometry(model)
        self.finger_by_geom = {i: finger for i, finger in enumerate(owners) if 0 <= finger < 3}
        self.contact_steps = np.zeros(len(PAIR_NAMES), dtype=np.int32)
        self.gap_steps = np.zeros_like(self.contact_steps)
        if scene == "primitive":
            self.tips = [model.geom(f"tip_{i}_collision").id for i in range(1, 4)]
        else:
            tip_mesh = model.mesh("f4").id
            self.tips = [
                geom for geom in range(model.ngeom)
                if model.geom_group[geom] == 3
                and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                and model.geom_dataid[geom] == tip_mesh
            ]
        self.pitch_coefficient = model.eq_data[model.equality("nut_screw").id, 1]
        if grasp_pose not in ("random", *GRASP_KEYS) or (scene != "primitive" and grasp_pose != "default"):
            raise ValueError(f"Unsupported grasp pose {grasp_pose} for {scene}")
        self.grasp_pose = grasp_pose
        self.arm_locks = [model.equality(f"lock_{name}").id for name in arm_names]
        self.arm_qpos = [joint.qposadr[0] for joint in arm_joints]
        self._select_grasp("default" if grasp_pose == "random" else grasp_pose)
        self.finger_torque_limits = model.actuator_ctrlrange[self.fingers].T
        self.torque_limit = self.finger_torque_limits[1]
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(9,), dtype=np.float32)
        size = model.nq + model.nv + len(self.tips) + len(self.fingers)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.tip_jacobian = np.zeros((3, model.nv))

    def residual(self):
        return float(self.data.qpos[self.slide] - self.pitch_coefficient * self.data.qpos[self.hinge])

    def set_goal_degrees(self, goal_deg):
        """Set the target for the next reset."""
        if not 0.0 < goal_deg <= FULL_TURN_DEG:
            raise ValueError("The goal angle must be greater than 0 and at most 360 degrees.")
        self.next_goal_deg = float(goal_deg)

    def tip_contacts(self):
        contacting = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.geom1 in self.nut_geoms:
                contacting.add(contact.geom2)
            elif contact.geom2 in self.nut_geoms:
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
        # 1. 基础广义力：抵消重力/科氏力偏置 + 阻尼项
        torque = data.qfrc_bias[self.finger_dofs] - 0.1 * data.qvel[self.finger_dofs]

        for tip in self.tips:
            # 2. 构造期望的末端笛卡尔力
            radial = data.geom_xpos[tip] - data.xpos[self.nut_body]
            radial[2] = 0.0                        # 只取水平面内方向
            radial /= np.linalg.norm(radial)       # 指向螺母外侧的单位向量
            tangent = np.array([radial[1], -radial[0], 0.0])   # 顺时针切向（radial × z）
            force = -3.0 * radial + tangential_force * tangent # 3N 向内握力 + 可选切向力
            # 3. 雅可比转置：末端力 → 手指关节广义力矩
            mujoco.mj_jacGeom(model, data, self.tip_jacobian, None, tip)
            torque += self.tip_jacobian[:, self.finger_dofs].T @ force

        # 4. 限幅后写入执行器控制量（gear=1，ctrl 即关节力矩）
        data.ctrl[self.fingers] = np.clip(torque, -self.torque_limit, self.torque_limit)

    def tip_normal_forces(self):
        forces = dict.fromkeys(self.tips, 0.0)
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            if contact.efc_address < 0:
                continue
            if contact.geom1 in self.nut_geoms:
                tip = contact.geom2
            elif contact.geom2 in self.nut_geoms:
                tip = contact.geom1
            else:
                continue
            if tip in forces:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                forces[tip] += wrench[0]
        return np.array([forces[tip] for tip in self.tips])

    def finger_drive_torques(self):
        """Return each finger's signed torque on the nut, positive clockwise."""
        data = self.data
        axis = -data.xaxis[self.hinge_joint_id]
        anchor = data.xanchor[self.hinge_joint_id]
        torques = np.zeros(3)
        wrench = np.zeros(6)
        for index, contact in enumerate(data.contact[:data.ncon]):
            if contact.efc_address < 0:
                continue
            # MuJoCo reports the wrench on geom2 in the contact frame.
            if contact.geom2 in self.nut_geoms:
                finger = self.finger_by_geom.get(contact.geom1)
                sign = 1.0
            elif contact.geom1 in self.nut_geoms:
                finger = self.finger_by_geom.get(contact.geom2)
                sign = -1.0
            else:
                continue
            if finger is None:
                continue
            mujoco.mj_contactForce(self.model, data, index, wrench)
            force, moment = wrench.reshape(2, 3) @ contact.frame.reshape(3, 3)
            lever_arm = contact.pos - anchor
            torques[finger] += sign * (axis @ (np.cross(lever_arm, force) + moment))
        return torques

    def observation(self):
        data = self.data
        features = [
            data.qpos, data.qvel, self.tip_contacts(),
            data.ctrl[self.fingers] / self.torque_limit,
        ]
        return np.concatenate(features).astype(np.float32)

    def _select_grasp(self, pose):
        model = self.model
        self.pregrasp = model.key(GRASP_KEYS[pose])
        model.eq_data[self.arm_locks, 0] = (
            self.pregrasp.qpos[self.arm_qpos] - model.qpos0[self.arm_qpos]
        )

    def _settle_grasp(self):
        model, data = self.model, self.data
        # Keyframe reset preserves externally applied forces from the previous run.
        mujoco.mj_resetData(model, data)
        mujoco.mj_resetDataKeyframe(model, data, self.pregrasp.id)
        phase_offset = self.np_random.uniform(-INITIAL_PHASE_LIMIT, INITIAL_PHASE_LIMIT)
        data.qpos[self.hinge] += phase_offset
        data.qpos[self.slide] += self.pitch_coefficient * phase_offset
        data.eq_active[self.arm_locks] = True
        max_residual = 0.0
        for _ in range(100):
            mujoco.mj_forward(model, data)
            self.hold_arm()
            self.preload_fingers()
            mujoco.mj_step(model, data)
            max_residual = max(max_residual, abs(self.residual()))
        mujoco.mj_forward(model, data)
        return max_residual

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.goal_deg = self.next_goal_deg
        self.max_episode_steps = self._fixed_max_episode_steps
        if self.max_episode_steps is None:
            self.max_episode_steps = ceil(
                MIN_EPISODE_STEPS * max(1.0, self.goal_deg / EPISODE_STEPS_REFERENCE_GOAL_DEG)
            )
        self.goal_rad = np.deg2rad(self.goal_deg)
        self.expected_travel = self.pitch_coefficient * self.goal_rad
        model, data = self.model, self.data
        if self.grasp_pose == "random":
            self._select_grasp(self.np_random.choice(RANDOM_POSES))
        for self.grasp_retries in range(MAX_RETRIES + 1):
            max_residual = self._settle_grasp()
            contacts = self.tip_contacts()
            if contacts.all() and max_residual <= RESIDUAL_LIMIT:
                break
        else:
            raise RuntimeError(f"{self.pregrasp.name} failed after {MAX_RETRIES} retries: "
                               f"contacts={contacts}, residual={max_residual}")
        self.start_angle = float(data.qpos[self.hinge])
        self.start_slide = float(data.qpos[self.slide])
        self.start_finger_position = data.qpos[self.finger_qpos].copy()
        self.preload_torque = data.ctrl[self.fingers].copy()
        self.position_torque_offset = self.preload_torque + POSITION_KD * data.qvel[self.finger_dofs]
        self.max_residual = max_residual
        self.steps = 0
        self.contact_steps.fill(0)
        self.gap_steps.fill(0)
        self.reward_totals = np.zeros(6)
        return self.observation(), {"max_coupling_residual_m": max_residual}

    def self_contacts(self):
        hits = np.zeros(len(PAIR_NAMES), dtype=bool)
        for contact in self.data.contact:
            pair = self.collision_lookup[contact.geom1, contact.geom2]
            if pair >= 0 and contact.dist <= 0:
                hits[pair] = True
        return hits

    def step(self, action):
        model, data = self.model, self.data
        action = np.clip(action, -1.0, 1.0)
        target_position = np.clip(
            data.qpos[self.finger_qpos] + POSITION_INCREMENT * action,
            *self.finger_position_limits,
        )
        previous_angle = float(data.qpos[self.hinge])
        warning_counts = data.warning.number.copy()
        # Smooth abrupt torque changes at first contact (50 ms time constant).
        blend = -np.expm1(-model.opt.timestep / 0.05)
        nonfinite_steps = residual_exceedances = 0
        relational = self.reward_mode == "relational"
        finger_energy = 0.0
        finger_torque_squared_sum = 0.0
        physics_substeps = 10
        for _ in range(physics_substeps):
            mujoco.mj_forward(model, data)
            self.hold_arm()
            torque = np.clip(
                self.position_torque_offset
                + POSITION_KP * (target_position - data.qpos[self.finger_qpos])
                - POSITION_KD * data.qvel[self.finger_dofs],
                *self.finger_torque_limits,
            )
            data.ctrl[self.fingers] += blend * (torque - data.ctrl[self.fingers])
            if relational:
                finger_velocity = data.qvel[self.finger_dofs]
            mujoco.mj_step(model, data)
            if relational:
                # mj_step computes actuator torque at the start of the substep.
                finger_torque = data.qfrc_actuator[self.finger_dofs]
                finger_power = finger_torque * finger_velocity
                finger_energy += np.abs(finger_power).sum() * model.opt.timestep
                finger_torque_squared_sum += finger_torque @ finger_torque
            residual = abs(self.residual())
            self.max_residual = max(self.max_residual, residual)
            nonfinite_steps += int(not np.isfinite(residual) or
                                   not np.isfinite(data.qpos).all() or
                                   not np.isfinite(data.qvel).all())
            residual_exceedances += int(residual > RESIDUAL_LIMIT)

        # Sample the last physics substep, as in mjlab's termination manager.
        triggered = update_timers(self.contact_steps, self.gap_steps, self.self_contacts(),
                                  physics_substeps * model.opt.timestep)
        mujoco.mj_forward(model, data)
        invalid = False
        self.steps += 1
        turn = self.start_angle - data.qpos[self.hinge]
        travel = self.start_slide - data.qpos[self.slide]
        success = (
            not invalid
            and turn >= self.goal_rad
            # and abs(travel - self.expected_travel) <= RESIDUAL_LIMIT
        )
        reward_rotation = min((previous_angle - data.qpos[self.hinge]) / ROTATION_SCALE, REW_ROT_MAX)
        reward = -1.0 if invalid else reward_rotation
        contacts = self.tip_contacts()
        shaping = np.zeros(6)
        if relational and not invalid:
            # shaping[0] = -0.0002 * max(0, 2 - int(contacts.sum())) # reward_support
            shaping[0] = 0.0
            pose_error = data.qpos[self.finger_qpos] - self.start_finger_position
            shaping[1] = -POSE_PENALTY_WEIGHT * np.sum(pose_error ** 2)
            # shaping[2] = -0.00005 * (abs(self.residual()) / RESIDUAL_LIMIT) ** 2 # reward_residual
            shaping[2] = 0.0
            # drive_torques = np.maximum(0.0, self.finger_drive_torques())
            # shaping[3] = DRIVE_REWARD_WEIGHT * np.tanh(drive_torques / DRIVE_TORQUE_REFERENCE).sum()
            shaping[3] = 0.0
            shaping[4] = -ENERGY_REWARD_WEIGHT * finger_energy
            # shaping[5] = -TORQUE_REWARD_WEIGHT * (finger_torque_squared_sum / physics_substeps)
            shaping[5] = 0.0
            reward += float(shaping.sum())
            self.reward_totals += shaping
        collision = not success and bool(triggered.any())
        if success:
            reward += 1.0
        info = {
            "is_success": bool(success),
            "self_collision": collision,
            "self_collision_pairs": [PAIR_NAMES[i] for i in np.flatnonzero(triggered)] if collision else [],
            "simulation_anomaly": bool(invalid),
            "nonfinite_substeps": nonfinite_steps,
            "warning_count": int((data.warning.number - warning_counts).sum()),
            "residual_exceedances": residual_exceedances,
            "turn_rad": float(turn),
            "travel_m": float(travel),
            "max_coupling_residual_m": self.max_residual,
        }
        if relational:
            info.update(
                contact_count=int(contacts.sum()),
                reward_support=float(shaping[0]),
                reward_pose=float(shaping[1]),
                reward_residual=float(shaping[2]),
                reward_drive=float(shaping[3]),
                reward_energy=float(shaping[4]),
                reward_torque=float(shaping[5]),
                episode_reward_support=float(self.reward_totals[0]),
                episode_reward_pose=float(self.reward_totals[1]),
                episode_reward_residual=float(self.reward_totals[2]),
                episode_reward_drive=float(self.reward_totals[3]),
                episode_reward_energy=float(self.reward_totals[4]),
                episode_reward_torque=float(self.reward_totals[5]),
            )
        terminated = bool(success or invalid or collision)
        truncated = self.steps >= self.max_episode_steps and not terminated
        info.update(max_episode_steps=self.max_episode_steps, truncated=truncated)
        return self.observation(), float(reward), terminated, truncated, info
