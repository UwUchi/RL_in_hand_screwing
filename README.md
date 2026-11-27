# 基于强化学习的多指手旋拧操作动作生成

# Current Scope
- Simulator: MuJoCo
- Robot: Flexiv Rizon 4s + Allegro Hand V5 3 Finger
- Task: 通过灵巧操作旋拧固定轴物体，如阀门、螺母、灯泡等
- RL algorithm: PPO
- Training framework: Gymnasium + Stable-Baselines3
- Real-world deployment: Future objective

## 螺母旋拧训练

在仓库根目录运行以下命令。训练入口会先复查重力、正反转和指尖加载。

```powershell
python -m pip install mujoco stable-baselines3
python -m src.validate_screw
python -m src.screw --steps 200000 --seed 0
python -m src.screw --action-mode torque --steps 200000 --seed 0
python -m src.screw --observation-mode relative --steps 200000 --seed 0 --output runs/screw_position_relative_seed0
python -m src.screw --curriculum --steps 200000 --seed 0 --output runs/screw_position_curriculum_seed0
```

机械臂保持预抓取姿态。每回合先建立三指接触，随后 PPO 以 100 Hz 控制九个手指关节。默认的 `position` 模式将九维动作缩放为最多 ±0.05 rad 的关节位置增量，由带限矩和力矩滤波的 PD 控制器执行。`torque` 模式使用原有的力矩动作。顺时针转满一圈且下降约 2 mm 即成功。耦合残差超过 0.1 mm 时终止回合，并记录为仿真异常。

两种模式默认分别输出到 `runs/screw_position` 和 `runs/screw_torque`，可用 `--output` 指定目录。输出包含 PPO 模型和回合日志，日志记录成功标志、仿真异常、累计转角、轴向位移和峰值耦合残差。

默认的 `--observation-mode base` 使用原有 48 维观测。`relative` 追加 14 维，依次为三个指尖碰撞几何中心在螺母坐标系中的坐标（除以 0.05 m）、各指与螺母接触的法向力之和（除以 3 N）、剩余顺时针转角与剩余下降行程的归一化比例。相对观测的默认输出目录为 `runs/screw_<action-mode>_relative`。

`--curriculum` 依次训练 10°、30°、60°、120° 和 360°。每一级至少采样 5,120 步，且最近 20 个回合至少成功 16 次，在下一回合升阶。成功要求达到目标角度，且下降行程距该角度对应的螺距目标不超过 0.1 mm。回合日志记录 `goal_deg`，`curriculum_stages.csv` 记录各级采样步数、完结回合、成功次数、异常次数和达标状态。课程的默认输出目录在原目录名后加 `_curriculum`。

## 回放

```powershell
python -m src.replay_screw --run runs/screw_position --episodes 3
python -m src.replay_screw --run runs/screw_torque --episodes 1
python -m src.replay_screw --run runs/screw_position --episodes 1 --no-viewer
python -m src.replay_screw --run runs/screw_position_relative_seed0 --no-viewer --trace-contacts
python -m src.replay_screw --run runs/screw_position_curriculum_seed0 --goal-deg 30 --no-viewer
```

回放时使用与训练相同的动作与观测模式。以 `_position` 结尾或以 `screw_position_` 开头的目录使用位置模式，其余目录使用力矩模式。目录名含 `relative` 字段时使用相对观测。自定义目录可用 `--action-mode` 和 `--observation-mode` 显式指定。

回放默认按 360° 判定成功。可用 `--goal-deg` 指定顺时针目标角度。

回放使用确定性动作，默认打开 MuJoCo 窗口按 100 Hz 实时播放。`--no-viewer` 在终端打印每回合结果。`--trace-contacts` 额外报告逐指重新接触事件。连续 3 步脱离、随后连续 3 步接触记为一次事件，并报告确认后的最多 10 步内螺母转角的净变化。
