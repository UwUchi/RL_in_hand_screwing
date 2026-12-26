"""Native MuJoCo environment for clockwise screw rotation."""

from math import ceil
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


if __package__:
    from . import finger_control as control
    from .grasp_poses import GRASP_KEYS, MAX_RETRIES, RANDOM_POSES
    from .self_collision import (
        PAIR_NAMES, PALM_PROXIMITY_METERS, hand_geometry, palm_box_geom, tips_near_palm,
        update_palm_proximity, update_timers,
    )
else:
    import finger_control as control
    from grasp_poses import GRASP_KEYS, MAX_RETRIES, RANDOM_POSES
    from self_collision import (
        PAIR_NAMES, PALM_PROXIMITY_METERS, hand_geometry, palm_box_geom, tips_near_palm,
        update_palm_proximity, update_timers,
    )

SCENE = Path(__file__).resolve().parents[1] / "assets" / "MJCF" / "scene_screw.xml"
SCENES = {"mesh": SCENE, "primitive": SCENE.with_name("scene_screw_primitive.xml")}
RESIDUAL_LIMIT = 1e-4  # m
TURN = 2.0 * np.pi
FULL_TURN_DEG = 360.0
# RL env
MIN_EPISODE_STEPS = 1900
EPISODE_STEPS_REFERENCE_GOAL_DEG = 60.0
CURRICULUM_GOALS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 150, 170, 190, 260, 360)
CURRICULUM_MIN_STEPS = 5120
CURRICULUM_WINDOW = 30
CURRICULUM_MIN_SUCCESSES = 24
## observation space
TIP_POSITION_SCALE = 0.05  # m
TIP_FORCE_SCALE = 3.0  # N


class PregraspError(RuntimeError):
    """The requested initialization could not establish a valid grasp."""


class ScrewEnv(gym.Env):
    """Hold the arm at the pregrasp pose and control nine finger joints."""

    def __init__(self, goal_deg=FULL_TURN_DEG,
                 *, max_episode_steps=None, scene="mesh", grasp_pose="default", phase_range_deg=15.0):
        super().__init__()
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("The episode step limit must be positive.")
        if not np.isfinite(phase_range_deg) or phase_range_deg < 0:
            raise ValueError("Phase range must be finite and nonnegative")
        self.phase_range_deg = phase_range_deg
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
        self.hinge = model.joint("nut_hinge").qposadr[0]
        self.nut_body = model.body("nut").id
        self.nut_geoms = {
            i for i, body in enumerate(model.geom_bodyid)
            if body == self.nut_body and (model.geom_contype[i] or model.geom_conaffinity[i])
        }
        self.collision_lookup, self.exempt_contacts = hand_geometry(model)
        self.contact_steps = np.zeros(len(PAIR_NAMES), dtype=np.int32)
        self.gap_steps = np.zeros_like(self.contact_steps)
        if scene == "primitive":
            self.tips = [model.geom(f"tip_{i}_collision").id for i in range(1, 4)]
            self.palm_box = palm_box_geom(model)
            self.tip_palm_pairs = self.collision_lookup[self.tips, self.palm_box]
            self.tip_radii_with_margin = model.geom_size[self.tips, 0] + PALM_PROXIMITY_METERS
            self.palm_proximity_steps = np.zeros(len(self.tips), dtype=np.int32)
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

    def _settle_grasp(self, phase_deg):
        model, data = self.model, self.data
        # Keyframe reset preserves externally applied forces from the previous run.
        mujoco.mj_resetData(model, data)
        mujoco.mj_resetDataKeyframe(model, data, self.pregrasp.id)
        phase_offset = np.deg2rad(phase_deg)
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
        fixed = (options or {}).get("phase_deg")
        if fixed is not None and not np.isfinite(fixed):
            raise ValueError("Phase must be finite")
        retries = MAX_RETRIES if fixed is None and self.phase_range_deg else 0
        for self.grasp_retries in range(retries + 1):
            self.phase_deg = (self.np_random.uniform(-self.phase_range_deg, self.phase_range_deg)
                              if fixed is None else fixed)
            max_residual = self._settle_grasp(self.phase_deg)
            contacts = self.tip_contacts()
            if contacts.all() and max_residual <= RESIDUAL_LIMIT:
                break
        else:
            raise PregraspError(f"{self.pregrasp.name} failed at {self.phase_deg} deg after {retries} retries: "
                               f"contacts={contacts}, residual={max_residual}")
        self.start_angle = float(data.qpos[self.hinge])
        self.start_slide = float(data.qpos[self.slide])
        self.start_finger_position = data.qpos[self.finger_qpos].copy()
        self.preload_torque = data.ctrl[self.fingers].copy()
        self.grip_torque = control.grip_torque(
            self.preload_torque, data.qvel[self.finger_dofs], data.qfrc_bias[self.finger_dofs],
        )
        self.grip_scale = np.ones(len(self.tips))
        self.max_residual = max_residual
        self.steps = 0
        self.contact_steps.fill(0)
        self.gap_steps.fill(0)
        if self.scene == "primitive":
            self.palm_proximity_steps.fill(0)
        return self.observation(), {"phase_deg": self.phase_deg, "max_coupling_residual_m": max_residual}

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
            data.qpos[self.finger_qpos] + control.POSITION_INCREMENT * action,
            *self.finger_position_limits,
        )
        warning_counts = data.warning.number.copy()
        physics_substeps = 10
        step_dt = physics_substeps * model.opt.timestep
        self.grip_scale = control.update_grip(self.grip_scale, self.tip_contacts(), step_dt)
        grip = self.grip_torque * self.grip_scale.repeat(3)
        blend = control.blend(model.opt.timestep, control.TORQUE_TAU)
        nonfinite_steps = residual_exceedances = 0
        for _ in range(physics_substeps):
            mujoco.mj_forward(model, data)
            self.hold_arm()
            torque = np.clip(
                control.target_torque(
                    data.qfrc_bias[self.finger_dofs], grip, target_position,
                    data.qpos[self.finger_qpos], data.qvel[self.finger_dofs],
                ),
                *self.finger_torque_limits,
            )
            data.ctrl[self.fingers] += blend * (torque - data.ctrl[self.fingers])
            mujoco.mj_step(model, data)
            residual = abs(self.residual())
            self.max_residual = max(self.max_residual, residual)
            nonfinite_steps += int(not np.isfinite(residual) or
                                   not np.isfinite(data.qpos).all() or
                                   not np.isfinite(data.qvel).all())
            residual_exceedances += int(residual > RESIDUAL_LIMIT)

        # Sample the last physics substep, as in mjlab's termination manager.
        triggered = update_timers(self.contact_steps, self.gap_steps, self.self_contacts(), step_dt)
        if self.scene == "primitive":
            near_palm = tips_near_palm(
                data.geom_xpos[self.tips], self.tip_radii_with_margin,
                data.geom_xpos[self.palm_box], data.geom_xmat[self.palm_box].reshape(3, 3),
                model.geom_size[self.palm_box],
            )
            triggered[self.tip_palm_pairs] |= update_palm_proximity(
                self.palm_proximity_steps, near_palm, step_dt,
            )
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
        collision = not success and bool(triggered.any())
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
            "contact_count": int(self.tip_contacts().sum()),
        }
        terminated = bool(success or invalid or collision)
        truncated = self.steps >= self.max_episode_steps and not terminated
        info.update(max_episode_steps=self.max_episode_steps, truncated=truncated)
        return self.observation(), 0.0, terminated, truncated, info
