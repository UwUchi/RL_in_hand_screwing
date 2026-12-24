# 基于强化学习的多指手旋拧操作动作生成

## 切换旋拧场景的碰撞模型

训练、验证和回放默认使用 `--scene mesh`。选择 `--scene primitive` 时，`scene_screw_primitive.xml` 引入 `robot_primitive.xml`，保留视觉网格，使用圆柱、胶囊、球和盒子计算碰撞。三个球形指尖抓取由六个盒子围成的螺母。可在 MuJoCo Viewer 中查看第 3 组碰撞体。

在项目根目录运行以下命令。请为两种场景指定不同的输出目录，回放和续训时显式选择训练时的场景。

```powershell
python -m src.validate_screw --scene primitive
python -m src.screw --scene primitive --steps 200000 --output runs/screw_primitive
python -m src.replay_screw --scene primitive --model-path runs/screw_primitive/ppo_screw.zip
```

# Current Scope
- Simulator: MuJoCo
- Robot: Flexiv Rizon 4s + Allegro Hand V5 3 Finger
- Task: 通过灵巧操作旋拧固定轴物体，如阀门、螺母、灯泡等
- RL algorithm: PPO
- Training framework: Gymnasium + Stable-Baselines3
- Real-world deployment: Future objective

## 环境配置（uv）

项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 3.12 与依赖，`pyproject.toml` 和 `uv.lock` 是环境来源。例外是 `src/screw_mjlab.py`：它通过脚本顶部的 PEP 723 内联依赖创建独立的脚本环境（见下文 `mjlab 旋拧训练`）。

```powershell
uv sync
uv run python -m src.validate_screw
```

`uv sync` 会在仓库内创建 `.venv`，并按 `uv.lock` 安装 `mujoco`、`gymnasium`、`stable-baselines3`、`torch`（CPU 版）和 `numpy`。本机没有 Python 3.12 时 uv 会自动下载。

`uv run python -m ...` 无需预先激活虚拟环境。若已在 shell 中激活 `.venv`，也可以直接使用下文原有的 `python -m ...` 命令。

国内网络可先设置镜像再同步：

```powershell
$env:UV_DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
uv sync
```

## File Structure
```text
assets/
    meshes/ ##网格文件
    MJCF/
        robot.xml
        scene_screw.xml
        scene.xml
src/
.python-version
pyproject.toml
README.md
uv.lock
```

## 螺母旋拧训练

在仓库根目录运行以下命令。训练入口会先复查重力、正反转和指尖加载。

```powershell
python -m pip install mujoco stable-baselines3
python -m src.validate_screw
python -m src.screw --steps 200000 --seed 0
python -m src.screw --observation-mode relative --steps 200000 --seed 0 --output runs/screw_position_relative_seed0
python -m src.screw --curriculum --steps 200000 --seed 0 --output runs/screw_position_curriculum_seed0
python -m src.screw --curriculum --steps 200000 --max-episode-steps 800 --seed 0 --output runs/screw_curriculum_legacy_800
```

机械臂保持预抓取姿态。每回合先建立三指接触，随后 PPO 以 100 Hz 控制九个手指关节。对于 `动作空间`，这里采用位置控制，将九维动作缩放为最多 ±0.05 rad 的关节位置增量，由带限矩和力矩滤波的 PD 控制器执行。顺时针转满一圈且下降约 2 mm 即成功。耦合残差超过 0.1 mm 时终止回合，并记录为仿真异常。

`--steps` 是训练总环境步数。默认的单回合控制步数上限为 `ceil(1900 × max(1, 目标角度 / 60°))`。60° 及以下用 1,900 步，120° 用 3,800 步，360° 用 11,400 步。每次重置时应用当前目标的上限。显式传入 `--max-episode-steps 800` 或 `--max-episode-steps 1900` 可用固定上限复现实验。

两种模式默认分别输出到 `runs/screw_position` 和 `runs/screw_torque`，可用 `--output` 指定目录。输出包含 PPO 模型和回合日志，日志记录成功标志、仿真异常、累计转角、轴向位移、峰值耦合残差、实际步数上限 `max_episode_steps` 和超时标志 `truncated`。

默认的 `--observation-mode base` 使用原有 48 维观测。`relative` 追加 14 维，依次为三个指尖碰撞几何中心在螺母坐标系中的坐标（除以 0.05 m）、各指与螺母接触的法向力之和（除以 3 N）、剩余顺时针转角与剩余下降行程的归一化比例。相对观测的默认输出目录为 `runs/screw_<action-mode>_relative`。

`--curriculum` 依次训练 10°、20°、30°、40°、50°、60°、80°、120° 和 360°。每一级至少采样 5,120 步，且最近 20 个回合至少成功 16 次，在下一回合升阶。成功要求达到目标角度，且下降行程距该角度对应的螺距目标不超过 0.1 mm。回合日志记录 `goal_deg`，`curriculum_stages.csv` 记录各级采样步数、完结回合、成功次数、异常次数和达标状态。课程的默认输出目录在原目录名后加 `_curriculum`。

`--reward-mode relational` 在原有转角和成功奖励上加入两指支撑、接触指根关节限位和螺旋副残差惩罚。默认的 `base` 保持原奖励。复现 60° 奖励对照可运行 `python -m src.compare_reward_modes --reward-mode base` 和 `python -m src.compare_reward_modes --reward-mode relational`。两组从同一个 30° 模型续训，各用 1,900 步回合上限与 100,096 训练步，输出在 `runs/screw_position_60_reward_<模式>_seed0`。检查点评估和独立回放结果分别写入 `checkpoint_evaluations.csv` 与 `held_out_evaluation.csv`。

## mjlab 旋拧训练

`src/screw_mjlab.py` 使用顶部 PEP 723 内联依赖创建独立的脚本环境（其中 `mjlab==1.3.0` 与 `warp-lang==1.12.1` 配套；若 `warp-lang` 升到 1.13 及以上，`mjlab 1.3.0` 会因缺少 `warp.context` 而报错）。请用 `uv run src/screw_mjlab.py ...` 调用，不要使用会走项目 `.venv` 的 `uv run python src/screw_mjlab.py ...`。

```powershell
uv run src/screw_mjlab.py train --num-envs 1024 --rollout-length 32 --iterations 1000 --seed 0 --output runs/screw_mjlab --save-interval 100 --reward-mode relational --curriculum
uv run src/screw_mjlab.py play --checkpoint runs/screw_mjlab/<run>/model_<iter>.pt
```

首次运行会自动构建脚本环境并下载依赖。`play` 如需无窗口回放可加 `--headless`。

### 持续自碰撞终止

原生 MuJoCo 和 mjlab 都按 100 Hz 检测三组手指互碰和三组手指与手掌接触。每组独立计时，所有指节和指尖均计入，同一控制步的多个接触点只计一次。分离期间暂停计时，连续分离超过 0.2 秒才清零。任一组累计接触达到 2 秒就以 `SELF_COLLISION` 提前结束回合，计为失败，不额外扣分。仅脱离螺母不会触发此规则。

同一步达到旋转目标时优先判成功，自碰撞优先于超时。该规则也适用于旧模型回放。mjlab 日志中的 `Episode_Termination/self_collision` 记录自碰撞终止次数。

### 预抓握姿态

新训练默认使用 `--grasp-pose random`。每个环境在重置时独立、等概率选择 `default`、`left`、`right` 中的一个姿态，再随机化螺母相位（±15°）。回合内机械臂锁定，策略只控制九个手指关节。预紧 100 个物理步后若未建立三指接触，保留所选姿态，最多重新采样 5 次螺母相位。

| `--grasp-pose` | MJCF 关键帧 | 相对原姿态的变化 |
|---|---|---|
| `default` | `screw_pregrasp` | 原始姿态 |
| `left` | `screw_tilt_left` | 以螺母中心为支点，绕世界 X 轴旋转 +3° |
| `right` | `screw_tilt_right` | 绕同一轴旋转 −3° |
| `optimized` | `screw_optimized` | 联合优化手掌位姿和九个手指关节，仅显式选择时使用 |

`optimized` 的训练默认写入 `runs/screw_mjlab_optimized`，可用 `--output` 覆盖。生成命令只打印 XML。验证命令检查 100 次重置、3 秒零动作保持和加载时的手掌漂移，并比较新旧抓姿在 2 N 切向加载下扣除无切向力漂移后的转角。

```bash
uv run python -m src.generate_grasps --optimized
uv run python -m src.validate_screw --scene primitive --grasp-pose optimized
uv run src/screw_mjlab.py train --grasp-pose optimized --reward-mode relational --curriculum --rollout-length 32
```

续训和回放默认继承 checkpoint 的姿态设置，旧 checkpoint 默认使用 `default`。可显式指定姿态覆盖该设置。单环境默认用原生 MuJoCo 回放，也可指定 `--backend mjlab`。

```bash
uv run src/screw_mjlab.py train --grasp-pose default --output runs/screw_fixed
uv run src/screw_mjlab.py train --grasp-pose random --output runs/screw_random
uv run src/screw_mjlab.py play --checkpoint runs/screw_random/model_999.pt --grasp-pose left
uv run src/screw_mjlab.py play --checkpoint runs/screw_random/model_999.pt --grasp-pose right
```

用相同的种子、目标角度和训练步数对比两组策略，分别固定三个姿态回放，观察换指时的抖动、接触和旋拧进度。`uv run python src/generate_grasps.py --degrees 3` 可从原始关键帧重新计算并打印两个倾斜姿态的 XML，保留手指初始关节角。

## 回放

```powershell
python -m src.replay_screw --run runs/screw_position --episodes 3 --max-episode-steps 800
python -m src.replay_screw --run runs/screw_torque --episodes 1 --max-episode-steps 800
python -m src.replay_screw --run runs/screw_position --episodes 1 --no-viewer --max-episode-steps 800
python -m src.replay_screw --run runs/screw_position_curriculum_seed0 --goal-deg 30 --no-viewer --max-episode-steps 800
```

回放默认按 360° 判定成功。可用 `--goal-deg` 指定顺时针目标角度。

回放采用与训练相同的角度计算规则，并显示实际步数上限。复现已有模型的原始评估结果时，指定与训练一致的 `--max-episode-steps`。

回放使用确定性动作，默认打开 MuJoCo 窗口按 100 Hz 实时播放。`--no-viewer` 在终端打印每回合结果。
