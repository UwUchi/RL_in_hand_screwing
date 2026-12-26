"""Clockwise screw rotation. Run with uv run src/screw_mjlab.py train or play."""

import argparse
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
    MjlabOnPolicyRunner, RslRlModelCfg, RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.viewer import ViewerConfig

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

SCENE = Path(__file__).resolve().parents[1] / "assets/MJCF/scene_screw_primitive.xml"
GOALS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 150, 170, 190, 260, 360)
DT = 0.001
DECIMATION = 10
MAX_STD = 1.0
ARM = [f"joint{i}" for i in range(1, 8)]
FINGERS = [f"joint_{i}_0" for i in range(9)]


def screw_spec():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    # mjlab merges just one key per entity. Other poses are loaded separately.
    for key in list(spec.keys):
        if key.name != GRASP_KEYS["default"]:
            spec.delete(key)
    # The base observation reads physical state directly. Unnamed XML sensors
    # cannot be registered by mjlab and no controller uses them.
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    model = spec.compile()
    key = model.key("screw_pregrasp")
    for name in ARM:
        index = model.joint(name).qposadr[0]
        lock = spec.equality("lock_" + name)
        lock.data[0] = key.qpos[index] - model.qpos0[index]
        lock.active = True
    return spec


@dataclass(kw_only=True)
class ScrewActionCfg(ActionTermCfg):
    goal_deg: float
    max_steps: int | None
    curriculum: bool
    relational: bool
    grasp_pose: str
    phase_range_deg: float = 15.0

    def build(self, env):
        return ScrewAction(self, env)


class ScrewAction(ActionTerm):
    action_dim = 9

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        model = env.sim.mj_model
        prefix = cfg.entity_name + "/"

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(x, dtype=dtype, device=self.device)

        def joints(names):
            return [model.joint(prefix + name).id for name in names]

        arm, fingers = joints(ARM), joints(FINGERS)
        self.arm_dof = tensor(model.jnt_dofadr[arm], torch.long)
        self.finger_dof = tensor(model.jnt_dofadr[fingers], torch.long)
        self.finger_pos = tensor(model.jnt_qposadr[fingers], torch.long)
        self.finger_joints = tensor(fingers, torch.long)
        lookup, _ = hand_geometry(model, prefix)
        self.collision_lookup = tensor(lookup, torch.long)
        self.contact_steps = torch.zeros(self.num_envs, len(PAIR_NAMES), dtype=torch.int32, device=self.device)
        self.gap_steps = torch.zeros_like(self.contact_steps)
        self.triggered_pairs = torch.zeros_like(self.contact_steps, dtype=torch.bool)
        self.limits = tensor(model.jnt_range[fingers]).T
        self.slide, self.hinge = model.jnt_qposadr[joints(["nut_slide", "nut_hinge"])].tolist()
        self.pitch = float(model.equality(prefix + "nut_screw").data[1])
        self.nut = model.body(prefix + "nut").id
        tips = [model.geom(prefix + f"tip_{i}_collision").id for i in range(1, 4)]
        self.tips = tensor(tips, torch.long)
        self.palm_box = palm_box_geom(model, prefix)
        self.tip_palm_pairs = tensor(lookup[tips, self.palm_box], torch.long)
        self.tip_radii_with_margin = tensor(model.geom_size[tips, 0] + PALM_PROXIMITY_METERS)
        self.palm_half_size = tensor(model.geom_size[self.palm_box])
        self.palm_proximity_steps = torch.zeros(
            self.num_envs, len(tips), dtype=torch.int32, device=self.device,
        )
        self.nut_geom = tensor((model.geom_bodyid == self.nut) &
                               ((model.geom_contype | model.geom_conaffinity) != 0), torch.bool)
        self.arm = tensor([model.actuator(prefix + n).id for n in ARM], torch.long)
        self.fingers = tensor([model.actuator(prefix + n).id for n in FINGERS], torch.long)
        ctrl_range = tensor(model.actuator_ctrlrange)
        self.arm_range = ctrl_range[self.arm].T
        self.torque_range = ctrl_range[self.fingers].T
        self.gain = tensor(model.actuator_gainprm[:, 0])[self.arm]
        # The scene contains a single entity, with the same joint and actuator order.
        spec = mujoco.MjSpec.from_file(str(SCENE))
        keys = [spec.key(name) for name in GRASP_KEYS.values()]
        self.q0 = tensor([list(key.qpos) for key in keys])
        self.ctrl0 = tensor([list(key.ctrl) for key in keys])
        self.locks = tensor([model.equality(prefix + "lock_" + n).id for n in ARM], torch.long)
        self.lock_targets = (self.q0 - tensor(model.qpos0))[:, model.jnt_qposadr[arm]]
        self.arm_targets = self.ctrl0[:, self.arm]
        self.pose = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.preload_pose = torch.empty_like(self.pose)
        self.blend = control.blend(DT, control.TORQUE_TAU)

        self._raw = torch.zeros(self.num_envs, 9, device=self.device)
        self.target = torch.zeros_like(self._raw)
        self.start_pos = torch.zeros_like(self._raw)
        self.grip_torque = torch.zeros_like(self._raw)
        self.grip_scale = torch.ones(self.num_envs, 3, device=self.device)
        self.start_angle = torch.zeros(self.num_envs, device=self.device)
        self.previous = torch.zeros_like(self.start_angle)
        self.energy = torch.zeros_like(self.start_angle)
        self.goal = torch.zeros_like(self.start_angle)
        self.limit = torch.zeros_like(self.goal, dtype=torch.long)
        goals = GOALS if cfg.curriculum else [cfg.goal_deg]
        self.stages = tensor(goals)
        self.stage_limits = tensor([
            cfg.max_steps or math.ceil(1900 * max(1, deg / 60)) for deg in goals
        ], torch.long)
        self.stage_angles = torch.deg2rad(self.stages)
        self.stage = tensor(GOALS.index(cfg.goal_deg) if cfg.curriculum else 0, torch.long)
        self.stage_steps = tensor(0, torch.long)
        self.recent = tensor([], torch.bool)
        # Generate independent settled states in batches, consuming each only once.
        self.preload = Simulation(self.num_envs, env.cfg.sim, model, self.device)
        for sim in (env.sim, self.preload):
            sim.expand_model_fields(("eq_data",))
        self.available = 0

    @property
    def raw_action(self):
        return self._raw

    def contacts(self, sim):
        data = sim.data
        contact = data.contact
        pair = contact.geom.long().clamp(0, self.nut_geom.numel() - 1)
        a, b = pair.unbind(-1)
        valid = torch.arange(a.numel(), device=self.device) < data.nacon[0]
        tip = torch.where(self.nut_geom[a], b, torch.where(self.nut_geom[b], a, -1))
        hits = (tip[:, None] == self.tips) & valid[:, None]
        counts = torch.zeros(self.num_envs, 3, device=self.device)
        counts.index_add_(0, contact.worldid.long().clamp(0, self.num_envs - 1), hits.float())
        return counts > 0

    def self_contacts(self):
        data = self._env.sim.data
        contact = data.contact
        a, b = contact.geom.long().clamp(0, self.collision_lookup.shape[0] - 1).unbind(-1)
        pair = self.collision_lookup[a, b]
        valid = torch.arange(pair.numel(), device=self.device) < data.nacon[0]
        valid &= (pair >= 0) & (contact.dist <= 0)
        world = contact.worldid.long().clamp(0, self.num_envs - 1)
        index = world * len(PAIR_NAMES) + pair.clamp_min(0)
        counts = torch.zeros_like(self.contact_steps)
        counts.view(-1).scatter_add_(0, index, valid.int())
        return counts > 0

    def palm_proximity(self):
        data = self._env.sim.data
        return tips_near_palm(
            data.geom_xpos[:, self.tips], self.tip_radii_with_margin,
            data.geom_xpos[:, self.palm_box], data.geom_xmat[:, self.palm_box], self.palm_half_size,
        )

    def hold_arm(self, data, pose):
        target = self.arm_targets[pose] + data.qfrc_bias[:, self.arm_dof] / self.gain
        data.ctrl[:, self.arm] = target.clamp(*self.arm_range)

    def settle(self):
        if self.cfg.grasp_pose == "random":
            self.preload_pose.random_(len(RANDOM_POSES))
        else:
            self.preload_pose.fill_(tuple(GRASP_KEYS).index(self.cfg.grasp_pose))
        sim = self.preload
        sim.model.eq_data[:, self.locks, 0] = self.lock_targets[self.preload_pose]
        limit = math.radians(self.cfg.phase_range_deg)
        phase = torch.empty_like(self.goal).uniform_(-limit, limit)
        for attempt in range(MAX_RETRIES + 1):
            self._settle_batch(phase)
            contacts = self.contacts(sim)
            failed = ~contacts.all(dim=1)
            if not failed.any():
                self.available = self.num_envs
                return
            if not limit or attempt == MAX_RETRIES:
                idx = failed.nonzero()[0, 0]
                pose = tuple(GRASP_KEYS)[self.preload_pose[idx].item()]
                raise RuntimeError(f"Pregrasp {pose} failed after {attempt} retries: "
                                   f"contacts={contacts[idx].tolist()}")
            # Replay identical inputs for successful worlds in the batched simulator.
            phase[failed] = torch.empty_like(phase[failed]).uniform_(-limit, limit)

    def _settle_batch(self, phase):
        sim = self.preload
        sim.reset()
        d = sim.data
        d.qpos[:] = self.q0[self.preload_pose]
        d.ctrl[:] = self.ctrl0[self.preload_pose]
        d.qpos[:, self.hinge] += phase
        d.qpos[:, self.slide] += self.pitch * phase
        for _ in range(100):
            sim.forward()
            self.hold_arm(d, self.preload_pose)
            tips = d.geom_xpos[:, self.tips]
            radial = tips - d.xpos[:, self.nut, None]
            radial[..., 2] = 0
            force = -3 * torch.nn.functional.normalize(radial, dim=-1)
            # Three serial hinge joints per tip. Jp_i = axis_i x (tip - anchor_i).
            lever = tips.repeat_interleave(3, dim=1) - d.xanchor[:, self.finger_joints]
            jac = torch.linalg.cross(d.xaxis[:, self.finger_joints], lever)
            torque = d.qfrc_bias[:, self.finger_dof] - 0.1 * d.qvel[:, self.finger_dof]
            torque += (jac * force.repeat_interleave(3, dim=1)).sum(-1)
            d.ctrl[:, self.fingers] = torque.clamp(*self.torque_range)
            sim.step()
        sim.forward()

    def reset_grasp(self, ids):
        if ids.numel() > self.available:
            self.settle()
        self.available -= ids.numel()
        batch = slice(self.available, self.available + ids.numel())
        d = self._env.sim.data
        self.pose[ids] = self.preload_pose[batch]
        self._env.sim.model.eq_data[ids[:, None], self.locks, 0] = self.lock_targets[self.pose[ids]]
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time"):
            getattr(d, name)[ids] = getattr(self.preload.data, name)[batch]
        self.start_angle[ids] = d.qpos[ids, self.hinge]
        self.start_pos[ids] = d.qpos[ids[:, None], self.finger_pos]
        # The active simulation has not run forward for the reset states yet.
        settled = self.preload.data
        self.grip_torque[ids] = control.grip_torque(
            settled.ctrl[batch, self.fingers], settled.qvel[batch, self.finger_dof],
            settled.qfrc_bias[batch, self.finger_dof],
        )
        self.grip_scale[ids] = 1
        self._raw[ids] = 0
        self.contact_steps[ids] = 0
        self.gap_steps[ids] = 0
        self.palm_proximity_steps[ids] = 0
        self.goal[ids] = self.stage_angles[self.stage]
        self.limit[ids] = self.stage_limits[self.stage]

    def process_actions(self, actions):
        self._raw.copy_(actions)
        d = self._env.sim.data
        self.previous.copy_(d.qpos[:, self.hinge])
        self.target = (
            d.qpos[:, self.finger_pos] + control.POSITION_INCREMENT * actions.clamp(-1, 1)
        ).clamp(*self.limits)
        self.grip_scale = control.update_grip(
            self.grip_scale, self.contacts(self._env.sim), self._env.step_dt,
        )
        self.grip = self.grip_torque * self.grip_scale.repeat_interleave(3, dim=1)
        self.energy.zero_()
        if self.cfg.curriculum:
            current = self.stage_angles.gather(0, self.stage.view(1))
            self.stage_steps += (self.goal == current).sum()

    def apply_actions(self):
        sim = self._env.sim
        sim.forward()
        d = sim.data
        self.hold_arm(d, self.pose)
        torque = control.target_torque(
            d.qfrc_bias[:, self.finger_dof], self.grip, self.target,
            d.qpos[:, self.finger_pos], d.qvel[:, self.finger_dof],
        )
        ctrl = d.ctrl[:, self.fingers]
        d.ctrl[:, self.fingers] = torch.lerp(ctrl, torque.clamp(*self.torque_range), self.blend)


def screw(env) -> ScrewAction:
    return env.action_manager.get_term("screw")


def reset_grasp(env, env_ids):
    screw(env).reset_grasp(env_ids)


def observation(env):
    s, d = screw(env), env.sim.data
    return torch.cat((d.qpos[:], d.qvel[:], s.contacts(env.sim).float(),
                      d.ctrl[:, s.fingers] / s.torque_range[1]), dim=-1)


def turn(env):
    s = screw(env)
    return s.start_angle - env.sim.data.qpos[:, s.hinge]


def success(env):
    return turn(env) >= screw(env).goal


def self_collision(env):
    s = screw(env)
    # Keep this step's result through auto-reset for batched replay.
    s.triggered_pairs = update_timers(s.contact_steps, s.gap_steps, s.self_contacts(), env.step_dt)
    s.triggered_pairs[:, s.tip_palm_pairs] |= update_palm_proximity(
        s.palm_proximity_steps, s.palm_proximity(), env.step_dt,
    )
    return s.triggered_pairs.any(dim=1) & ~success(env)


def timeout(env):
    # The preceding termination terms have already run for this step.
    ended = env.termination_manager.get_term("success") | env.termination_manager.get_term("self_collision")
    return (env.episode_length_buf >= screw(env).limit) & ~ended


def rotation(env):
    s = screw(env)
    rotation_speed_saturation = 18.0
    return ((s.previous - env.sim.data.qpos[:, s.hinge]) / math.radians(30)).clamp_max(rotation_speed_saturation * env.step_dt / 30.0)


def support_error(env):
    contacts = screw(env).contacts(env.sim)
    return (2 - contacts.sum(dim=1)).clamp_min(0).float()


def pose_error(env):
    s = screw(env)
    return (env.sim.data.qpos[:, s.finger_pos] - s.start_pos).square().sum(1)


def power(env):
    s, d = screw(env), env.sim.data
    watts = (d.qfrc_actuator[:, s.finger_dof] * d.qvel[:, s.finger_dof]).abs().sum(1)
    s.energy += watts * DT
    return watts


def advance_stage(env, env_ids):
    s = screw(env)
    current = s.stage_angles[s.stage]
    finished = (env.episode_length_buf[env_ids] > 0) & (s.goal[env_ids] == current)
    results = success(env)[env_ids][finished]
    if results.numel():
        s.recent = torch.cat((s.recent, results))[-30:]
        if (s.recent.numel() == 30 and s.stage_steps >= 5120 and
                s.recent.sum() >= 24 and s.stage < len(GOALS) - 1):
            s.stage += 1
            s.stage_steps.zero_()
            s.recent = s.recent[:0]
    return s.stages[s.stage]


def env_cfg(args):
    relational = args.reward_mode == "relational"
    rewards = {
        "rotation": RewardTermCfg(func=rotation, weight=1.0),
        "success": RewardTermCfg(func=lambda env: success(env).float(), weight=1.0),
    }
    metrics = {
        "turn_rad": MetricsTermCfg(func=turn, reduce="last"),
        "success": MetricsTermCfg(func=lambda env: success(env).float(), reduce="last"),
    }
    if relational:
        metrics["power"] = MetricsTermCfg(func=power, per_substep=True)
        rewards["support"] = RewardTermCfg(func=support_error, weight=-0.0004)
        rewards["pose"] = RewardTermCfg(func=pose_error, weight=-3e-5)
        rewards["energy"] = RewardTermCfg(func=lambda env: screw(env).energy, weight=-0.1)

    limit = args.max_episode_steps or math.ceil(1900 * max(1, args.goal_deg / 60))
    if args.curriculum and not args.max_episode_steps:
        limit = 11400
    entity = EntityCfg(spec_fn=screw_spec, init_state=EntityCfg.InitialStateCfg(joint_pos=None))
    return ManagerBasedRlEnvCfg(
        seed=args.seed, decimation=DECIMATION, episode_length_s=limit * DT * DECIMATION,
        scene=SceneCfg(num_envs=args.num_envs, entities={"task": entity}),
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD,
                            lookat=(0.5, 0.0, 0.18), distance=0.42,
                            elevation=-20.0, azimuth=-130.0),
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=DT, integrator="implicitfast",
                                           cone="elliptic", impratio=10.0)),
        actions={"screw": ScrewActionCfg(entity_name="task", goal_deg=args.goal_deg,
                                         max_steps=args.max_episode_steps, grasp_pose=args.grasp_pose,
                                         phase_range_deg=args.phase_range_deg,
                                         curriculum=args.curriculum, relational=relational)},
        events={"pregrasp": EventTermCfg(func=reset_grasp, mode="reset")},
        observations={"actor": ObservationGroupCfg(terms={"base": ObservationTermCfg(func=observation)})},
        rewards=rewards, metrics=metrics, scale_rewards_by_dt=False,
        terminations={"success": TerminationTermCfg(func=success),
                      "self_collision": TerminationTermCfg(func=self_collision),
                      "timeout": TerminationTermCfg(func=timeout, time_out=True)},
        curriculum={"goal_deg": CurriculumTermCfg(func=advance_stage)} if args.curriculum else {},
    )


def actor_cfg():
    return RslRlModelCfg(
        hidden_dims=(64, 64), activation="tanh",
        distribution_cfg={
            "class_name": "GaussianDistribution", "init_std": math.exp(-0.5), "std_type": "log",
        },
    )


def ppo_cfg(args):
    samples = args.num_envs * args.rollout_length
    batches = max(n for n in range(1, 9) if samples % n == 0 and samples // n >= 2)
    actor = actor_cfg()
    return RslRlOnPolicyRunnerCfg(
        seed=args.seed, num_steps_per_env=args.rollout_length,
        max_iterations=args.iterations, save_interval=args.save_interval,
        experiment_name="screw", logger="tensorboard", upload_model=False,
        obs_groups={"actor": ("actor",), "critic": ("actor",)},
        actor=actor,
        critic=RslRlModelCfg(hidden_dims=actor.hidden_dims, activation=actor.activation),
        algorithm=RslRlPpoAlgorithmCfg(
            gamma=0.99, lam=0.95, num_learning_epochs=5, num_mini_batches=batches,
            learning_rate=1e-3, schedule="fixed", entropy_coef=0.005, max_grad_norm=0.5,
            value_loss_coef=0.5, use_clipped_value_loss=False, clip_param=0.2,
            normalize_advantage_per_mini_batch=True,
        ),
    )


class ScrewRunner(MjlabOnPolicyRunner):
    """Include the shared curriculum in every periodic and final checkpoint."""

    def limit_action_std(self):
        log_std = self.alg.actor.distribution.log_std_param

        @torch.no_grad()
        def clamp_std():
            log_std.clamp_(max=math.log(MAX_STD))

        # Bound restored parameters before sampling and after every PPO minibatch.
        clamp_std()
        self.alg.optimizer.register_step_post_hook(lambda *_: clamp_std())

    def save(self, path, infos=None):
        s = screw(self.env.unwrapped)
        task = dict(goal_deg=s.stages[s.stage].item(), curriculum=s.cfg.curriculum,
                    reward_mode="relational" if s.cfg.relational else "base",
                    grasp_pose=s.cfg.grasp_pose, phase_range_deg=s.cfg.phase_range_deg,
                    max_episode_steps=s.cfg.max_steps, stage_steps=s.stage_steps, recent=s.recent)
        super().save(path, {**(infos or {}), "screw": task})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "play"))
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--rollout-length", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=1000, help="Additional PPO iterations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/screw_mjlab"))
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--grasp-pose", choices=("random", *GRASP_KEYS),
                        help="Initial grasp (default: random for new training, saved pose for checkpoints)")
    parser.add_argument("--phase-range-deg", type=float,
                        help="Initial phase half-width in degrees (default 15, 0 fixes phase)")
    parser.add_argument("--reward-mode", choices=("base", "relational"))
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--goal-deg", type=float)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--curriculum-start-deg", type=int, choices=GOALS)
    parser.add_argument("--headless", action="store_true", help="Play one episode without a viewer")
    parser.add_argument("--backend", choices=("mujoco", "mjlab"),
                        help="Replay with native MuJoCo CPU (single environment) or mjlab")
    parser.add_argument("--speed", type=float, help="Native viewer playback rate (default 1.0)")
    args = parser.parse_args()
    play = args.mode == "play"
    if play and not args.checkpoint:
        parser.error("play requires --checkpoint")
    if args.num_envs is None:
        args.num_envs = 1 if play else 1024
    if not play and (args.backend or args.speed is not None):
        parser.error("--backend and --speed are replay options")
    if play and not args.backend:
        args.backend = "mujoco" if args.num_envs == 1 else "mjlab"
    if args.backend == "mujoco" and args.num_envs != 1:
        parser.error("Native MuJoCo replay requires --num-envs 1")
    if args.speed is not None:
        if args.backend != "mujoco" or args.headless:
            parser.error("--speed requires the native MuJoCo viewer")
        if not math.isfinite(args.speed) or args.speed <= 0:
            parser.error("--speed must be finite and positive")
    else:
        args.speed = 1.0
    if min(args.num_envs, args.rollout_length, args.iterations, args.save_interval) <= 0:
        parser.error("Environment, rollout, iteration and save counts must be positive")
    if args.backend != "mujoco" and args.num_envs * args.rollout_length < 2:
        parser.error("PPO requires at least two samples per rollout")
    task = {}
    if args.checkpoint:
        if args.checkpoint.suffix != ".pt" or not args.checkpoint.is_file():
            parser.error("Expected an existing .pt checkpoint")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        task = checkpoint["infos"]["screw"]
        if args.backend == "mujoco":
            args.actor_state = checkpoint["actor_state_dict"]
    args.grasp_pose = args.grasp_pose or (task.get("grasp_pose", "default") if args.checkpoint else "random")
    if args.phase_range_deg is None:
        args.phase_range_deg = task.get("phase_range_deg", 15.0)
    if not math.isfinite(args.phase_range_deg) or args.phase_range_deg < 0:
        parser.error("--phase-range-deg must be finite and nonnegative")
    args.reward_mode = args.reward_mode or task.get("reward_mode", "base")
    if args.max_episode_steps is None:
        args.max_episode_steps = task.get("max_episode_steps")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    if play and args.curriculum:
        parser.error("Use --goal-deg to select a fixed replay goal")
    args.curriculum = not play and (args.curriculum or task.get("curriculum", False))
    if args.curriculum_start_deg and not args.curriculum:
        parser.error("--curriculum-start-deg requires --curriculum")
    if args.curriculum:
        if args.goal_deg is not None:
            parser.error("Use --curriculum-start-deg to choose a curriculum stage")
        args.goal_deg = args.curriculum_start_deg or (task["goal_deg"] if task.get("curriculum") else GOALS[0])
    elif args.goal_deg is None:
        args.goal_deg = task.get("goal_deg", 360)
    if not math.isfinite(args.goal_deg) or args.goal_deg <= 0:
        parser.error("Goal must be finite and positive")
    return args


def cpu_policy(args, env):
    """Restore just the deterministic RSL-RL actor, without constructing a runner."""
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    cfg = actor_cfg()
    obs = TensorDict({"actor": torch.zeros(1, *env.observation_space.shape)}, batch_size=[1])
    actor = MLPModel(obs, {"actor": ["actor"]}, "actor", env.action_space.shape[0],
                     hidden_dims=cfg.hidden_dims, activation=cfg.activation,
                     distribution_cfg=cfg.distribution_cfg)
    actor.load_state_dict(args.actor_state)
    return actor.eval().as_jit()


@torch.inference_mode()
def play_mujoco(args):
    from mujoco.viewer import launch_passive
    if __package__:
        from .screw import ScrewEnv
    else:
        from screw import ScrewEnv

    with ScrewEnv(scene="primitive", grasp_pose=args.grasp_pose, phase_range_deg=args.phase_range_deg,
                  goal_deg=args.goal_deg, max_episode_steps=args.max_episode_steps) as env:
        policy = cpu_policy(args, env)
        obs, _ = env.reset(seed=args.seed)
        dt = env.model.opt.timestep * DECIMATION
        if args.headless:
            session = nullcontext()
        else:
            # The scene's 8192px shadow map is expensive on software renderers.
            env.model.vis.quality.shadowsize = 1024
            session = launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        with session as viewer:
            if viewer is not None:
                viewer.cam.lookat[:] = env.data.xpos[env.nut_body]
                viewer.cam.distance = 0.42
                viewer.cam.azimuth = -130
                viewer.cam.elevation = -20
            started = last_frame = time.perf_counter()
            while viewer is None or viewer.is_running():
                action = policy(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                elapsed = env.steps * dt
                now = time.perf_counter()
                if viewer is not None:
                    delay = started + elapsed / args.speed - now
                    # Catch up after slow syncs by skipping frames, never control steps.
                    since_frame = now - last_frame
                    if not done and since_frame < 0.25 and (delay < 0 or since_frame + delay < 1 / 60):
                        continue
                    if delay > 0:
                        time.sleep(delay)
                    last_frame = now = time.perf_counter()
                elif not done:
                    continue

                angle = math.degrees(info["turn_rad"])
                rate = elapsed / (now - started)
                status = "SUCCESS" if info["is_success"] else "TIMEOUT" if truncated else "RUNNING"
                if info["self_collision"]:
                    status = "SELF_COLLISION " + ", ".join(info["self_collision_pairs"])
                if viewer is not None:
                    viewer.set_texts((
                        None, None, "Rotation\nProgress\nStep\nSim Time\nActual RT\nStatus",
                        f"{angle:.2f} / {args.goal_deg:g} deg\n{100 * angle / args.goal_deg:.2f}%\n"
                        f"{env.steps} / {env.max_episode_steps}\n{elapsed:.2f} s\n{rate:.2f}x\n{status}",
                    ))
                    viewer.sync(state_only=True)
                if done:
                    print(f"{status} | {angle:.2f} / {args.goal_deg:g} deg | "
                          f"{env.steps} steps | {elapsed:.2f} s sim | {rate:.2f}x", flush=True)
                    if viewer is None:
                        return
                    time.sleep(1)
                    if not viewer.is_running():
                        return
                    obs, _ = env.reset()
                    started = last_frame = time.perf_counter()


def main():
    args = parse_args()
    if args.backend == "mujoco":
        play_mujoco(args)
        return
    train = args.mode == "train"
    env = ManagerBasedRlEnv(env_cfg(args), device=args.device)
    try:
        vec = RslRlVecEnvWrapper(env)
        runner = ScrewRunner(vec, asdict(ppo_cfg(args)), str(args.output) if train else None,
                             device=args.device)
        if args.checkpoint:
            task = runner.load(str(args.checkpoint), map_location=args.device)["screw"]
            # RSL-RL stores the zero-based index of the last completed update.
            runner.current_learning_iteration += 1
            if args.curriculum and task["curriculum"] and not args.curriculum_start_deg:
                s = screw(env)
                s.stage_steps.copy_(task["stage_steps"])
                s.recent = task["recent"].to(env.device)
        if train:
            runner.limit_action_std()
            runner.learn(num_learning_iterations=args.iterations)
            return

        policy = runner.get_inference_policy(device=args.device)
        if not args.headless:
            from mjlab.viewer import NativeMujocoViewer
            NativeMujocoViewer(vec, policy).run()
            return
        with torch.inference_mode():
            obs = vec.get_observations()
            done = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
            won = torch.zeros_like(done)
            collisions = torch.zeros_like(screw(env).triggered_pairs)
            while not done.all():
                obs, _, ends, _ = vec.step(policy(obs))
                won |= ~done & env.termination_manager.get_term("success")
                failed = ~done & env.termination_manager.get_term("self_collision")
                collisions |= failed[:, None] & screw(env).triggered_pairs
                done |= ends.bool()
            if collisions.any():
                counts = collisions.sum(dim=0).tolist()
                pairs = ", ".join(f"{name}={n}" for name, n in zip(PAIR_NAMES, counts) if n)
                print(f"SELF_COLLISION {collisions.any(dim=1).sum().item()}/{args.num_envs} | {pairs}")
            print(f"Success: {won.sum().item()}/{args.num_envs} at {args.goal_deg:g} degrees")
    finally:
        env.close()


if __name__ == "__main__":
    main()
