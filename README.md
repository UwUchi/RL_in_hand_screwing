# 基于强化学习的多指手旋拧操作动作生成

本项目在 MuJoCo 中用 Flexiv Rizon 4s 机械臂和三指 Allegro Hand V5 顺时针旋拧螺母。机械臂在回合内保持预抓姿态，策略以 100 Hz 控制九个手指关节。训练使用 mjlab 和 RSL-RL 的 PPO，单环境回放默认使用原生 MuJoCo。

## 环境配置与物理验证

在仓库根目录运行以下命令。项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 3.12，依赖版本由 `pyproject.toml` 和 `uv.lock` 指定。

```sh
uv sync
uv run python -m src.validate_screw
```

验证脚本检查重力作用下的螺母位移、正反向施加力矩时的螺旋耦合，以及指尖切向加载能否带动螺母顺时针旋转。

## 训练与续训

`src/screw_mjlab.py train` 是 PPO 训练入口。下面的示例启用 `relational` 奖励和课程学习。

```sh
uv run src/screw_mjlab.py train --reward-mode relational --curriculum --output runs/screw_mjlab
```

新训练默认使用 1,024 个并行环境，每轮每环境采样 32 步，共训练 1,000 轮。可用 `--num-envs`、`--rollout-length`、`--iterations`、`--seed` 和 `--device` 调整。检测到 CUDA 时默认用 `cuda:0`，否则选用 `cpu`。

TensorBoard 日志和 `model_<迭代编号>.pt` 检查点直接写入 `--output` 指定的目录。训练每 50 轮保存一次，并在结束时保存最后一轮的检查点。续训时，`--iterations` 指定追加的迭代数，默认继承检查点中的任务设置和课程进度。

```sh
uv run src/screw_mjlab.py train --checkpoint runs/screw_mjlab/model_999.pt --iterations 100 --output runs/screw_mjlab_resume
```

### 奖励与课程

九维动作对应最多 ±0.05 rad 的关节位置增量，由带力矩限幅和平滑的 PD 控制器执行。观测包含关节位置与速度、三指与螺母的接触状态，以及归一化后的手指驱动力矩。

- `--reward-mode base` 为新训练的默认配置，使用顺时针旋转进度和成功奖励。
- `--reward-mode relational` 在此基础上增加接触支撑不足、手指偏离初始姿态和累计能耗的惩罚。
- 固定目标默认是 360°，可用 `--goal-deg` 设置。开启 `--curriculum` 后，目标依次为 10°、20°、30°、40°、50°、60°、70°、80°、90°、100°、110°、120°、130°、150°、170°、190°、260° 和 360°。可用 `--curriculum-start-deg` 从指定级别开始。
- 当前级别至少累计 5,120 个环境步，且最近 30 个该级别的已结束回合中至少成功 24 次，后续重置的环境才使用下一级目标。

### 回合结束

累计顺时针转角达到目标即判成功。默认控制步数上限为 `ceil(1900 × max(1, 目标角度 / 60°))`，例如 60° 为 1,900 步，360° 为 11,400 步。可用 `--max-episode-steps` 设定固定上限。

原生 MuJoCo 和 mjlab 都以 100 Hz 检查三组手指互碰和三组手指与手掌的接触。每根手指最靠近手掌的两段连杆与手掌接触时，物理接触力仍正常计算，加载验证和自碰撞计时会跳过这类接触。其余受监测的接触按组独立计时，连续分离超过 0.2 秒后清零，累计达到 2 秒就触发自碰撞终止。在 `primitive` 场景中，每根指尖还独立累计与手掌碰撞盒表面距离小于 1 mm 的时间，拉开后暂停累计，回合重置时清零，累计超过 2 秒同样触发自碰撞终止。同一步的判定顺序为成功、自碰撞、超时。mjlab 在 `Episode_Termination/self_collision` 中记录自碰撞终止次数。

## 策略回放

`play` 需要指定已有的 `.pt` 检查点，默认使用保存的目标角度、回合步数上限和抓姿。单环境默认打开原生 MuJoCo 窗口。加 `--headless` 可运行一个回合并在终端查看结果。

```sh
uv run src/screw_mjlab.py play --checkpoint runs/screw_mjlab/model_999.pt
uv run src/screw_mjlab.py play --checkpoint runs/screw_mjlab/model_999.pt --headless
```

可用 `--goal-deg`、`--max-episode-steps` 或 `--grasp-pose` 覆盖检查点设置。原生窗口可用 `--speed` 调整播放速度。指定 `--backend mjlab` 可使用 mjlab 回放，多个环境时默认选择该后端。例如对同一个检查点做 16 环境的无窗口回放：

```sh
uv run src/screw_mjlab.py play --checkpoint runs/screw_mjlab/model_999.pt --num-envs 16 --headless
```

## 碰撞场景与预抓姿态

物理验证默认使用 `mesh`（`scene_screw.xml`）。mjlab 训练和两种回放后端均使用 `primitive`（`scene_screw_primitive.xml`）。`primitive` 保留视觉网格，使用基本几何体计算碰撞，三个球形指尖抓取由六个盒子围成的螺母。可在 MuJoCo Viewer 中查看第 3 组碰撞体。

新训练默认为 `--grasp-pose random`，每次重置等概率选择 `default`、`left`、`right` 中的一个姿态，默认在 ±15° 内随机采样螺母相位。`--phase-range-deg` 指定相位偏移半宽，设为 0 时固定为关键帧相位。续训和回放默认继承检查点配置，旧检查点按 15° 处理。预紧 100 个物理步后若尚未建立三指接触，保留已选姿态，随机相位最多重采样五次，固定相位直接报告失败。

| `--grasp-pose` | MJCF 关键帧 | 姿态 |
| --- | --- | --- |
| `default` | `screw_pregrasp` | 原始预抓姿态 |
| `left` | `screw_tilt_left` | 以螺母中心为支点，绕世界 X 轴旋转 +3° |
| `right` | `screw_tilt_right` | 绕同一轴旋转 −3° |
| `optimized` | `screw_optimized` | 联合优化手掌位姿与九个手指关节，需显式选择 |

抓姿生成脚本将关键帧 XML 打印到终端。验证脚本可显式选择 `primitive` 场景和固定抓姿。

```sh
uv run python -m src.generate_grasps --degrees 3
uv run python -m src.generate_grasps --optimized
uv run python -m src.validate_screw --scene primitive
uv run python -m src.validate_screw --scene primitive --grasp-pose optimized
```

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [src/screw_mjlab.py](src/screw_mjlab.py) | mjlab 任务、PPO 训练、续训与策略回放 |
| [src/screw.py](src/screw.py) | 原生 MuJoCo 环境，用于物理验证和单环境回放 |
| [src/validate_screw.py](src/validate_screw.py)、[src/generate_grasps.py](src/generate_grasps.py) | 物理验证和抓姿生成脚本 |
| [assets/MJCF/](assets/MJCF/)、[assets/meshes/](assets/meshes/) | 机器人、旋拧场景和网格资源 |
| [docs/](docs/) | 物理环境、决策过程、奖励、训练和评估等项目文档 |
| [pyproject.toml](pyproject.toml)、[uv.lock](uv.lock)、[.python-version](.python-version) | Python 版本与依赖配置 |
| [runs/](runs/) | 存放本地生成的训练日志和检查点 |

## 实验

[初始相位随机化消融实验](docs/实验.md)给出两组课程训练和配对测试方案。用 `uv run python -m src.phase_ablation --dry-run` 预览命令。[训练过程](docs/训练过程.md)介绍 PPO 采样与策略更新，[策略评估](docs/策略评估.md)说明训练曲线、相位扫描和指标统计。
