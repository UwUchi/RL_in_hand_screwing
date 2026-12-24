"""Replay a PPO policy saved under runs/ in the screw scene."""

import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO

from src.screw import SCENES, FULL_TURN_DEG, OBSERVATION_MODES, ScrewEnv


# ScrewEnv.step() advances ten physics steps per control step.
PHYSICS_STEPS_PER_CONTROL = 10
CONTACT_CONFIRMATION_STEPS = 3
CONTACT_FOLLOWUP_STEPS = 10


def focus_camera(viewer, env):
    """Point the free camera at the nut instead of the whole cell."""
    viewer.cam.lookat[:] = env.data.xpos[env.nut_body]
    viewer.cam.distance = 0.6
    viewer.cam.azimuth = -110.0
    viewer.cam.elevation = -30.0


def play_episode(index, env, agent, obs, viewer):
    control_dt = env.model.opt.timestep * PHYSICS_STEPS_PER_CONTROL
    next_frame = time.perf_counter()
    total_reward = 0.0
    steps = 0
    info = {}
    truncated = False
    if viewer is not None:
        viewer.sync()
    while viewer is None or viewer.is_running():
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if viewer is not None:
            viewer.sync()
            # Keep the replay at 100 Hz without accumulating drift.
            next_frame += control_dt
            delay = next_frame - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
            else:
                next_frame = time.perf_counter()
        if terminated or truncated:
            break
    if not steps:
        print(f"Episode {index}: viewer closed before the first step.")
        return None
    if info["is_success"]:
        reason = "success"
    elif info["self_collision"]:
        reason = "SELF_COLLISION " + ", ".join(info["self_collision_pairs"])
    elif info["simulation_anomaly"]:
        reason = "simulation anomaly"
    elif truncated:
        reason = "truncated"
    else:
        reason = "terminated"
    print(
        f"Episode {index}: steps={steps}, reward={total_reward:+.3f}, end={reason}, "
        f"turn={info['turn_rad']:+.4f} rad, travel={1e3 * info['travel_m']:+.4f} mm, "
        f"residual={1e3 * info['max_coupling_residual_m']:.4f} mm"
    )
    return {"success": bool(info["is_success"]), "anomaly": bool(info["simulation_anomaly"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="mesh")
    parser.add_argument("--model-path", type=Path, required=True,
                        help="Path to the trained model file.")
    parser.add_argument("--observation-mode", choices=OBSERVATION_MODES,
                        help="Defaults to relative for run names containing _relative, otherwise base.")
    parser.add_argument("--goal-deg", type=float, default=FULL_TURN_DEG,
                        help="Clockwise target angle in degrees (default: 360).")
    parser.add_argument("--max-episode-steps", type=int,
                        help="Fixed control steps per episode (default: scaled by goal angle).")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of episodes to replay.")
    parser.add_argument("--no-viewer", action="store_true",
                        help="Run without the interactive MuJoCo viewer.")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    if not 0.0 < args.goal_deg <= FULL_TURN_DEG:
        parser.error("--goal-deg must be greater than 0 and at most 360.")

    model_path = args.model_path
    if not model_path.is_file():
        parser.error(f"Model file not found: {model_path}")

    observation_mode = args.observation_mode or ("relative" if "relative" in model_path.parent.name.split("_") else "base")
    env = ScrewEnv(observation_mode, scene=args.scene, goal_deg=args.goal_deg,
                   max_episode_steps=args.max_episode_steps)
    agent = PPO.load(str(model_path), device="cpu")
    if agent.observation_space.shape != env.observation_space.shape:
        raise SystemExit(
            f"Model observation shape {agent.observation_space.shape} does not match "
            f"the {observation_mode!r} environment shape {env.observation_space.shape}. "
            "Set --observation-mode to match training."
        )
    obs, _ = env.reset()
    print(f"Loaded {model_path.with_suffix('.zip')} ({agent.num_timesteps} timesteps); "
          f"observation mode: {observation_mode}, "
          f"goal: {env.goal_deg:g} degrees, episode limit: {env.max_episode_steps} steps.")

    results = []
    if args.no_viewer:
        for episode in range(1, args.episodes + 1):
            if episode > 1:
                obs, _ = env.reset()
            summary = play_episode(episode, env, agent, obs, None)
            if summary is not None:
                results.append(summary)
    else:
        try:
            import mujoco.viewer
        except ImportError as error:
            raise SystemExit(
                f"MuJoCo viewer is unavailable ({error}); rerun with --no-viewer."
            ) from None
        try:
            session = mujoco.viewer.launch_passive(env.model, env.data)
        except Exception as error:
            raise SystemExit(
                f"Could not open the MuJoCo viewer ({error}); rerun with --no-viewer."
            ) from None
        with session as viewer:
            focus_camera(viewer, env)
            for episode in range(1, args.episodes + 1):
                if episode > 1:
                    obs, _ = env.reset()
                summary = play_episode(episode, env, agent, obs, viewer)
                if summary is not None:
                    results.append(summary)
                if not viewer.is_running():
                    break

    successes = sum(result["success"] for result in results)
    anomalies = sum(result["anomaly"] for result in results)
    print(f"Replayed {len(results)} episode(s): {successes} success, "
          f"{anomalies} simulation anomaly.")


if __name__ == "__main__":
    main()
