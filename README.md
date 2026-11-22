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
```

机械臂保持预抓取姿态。每回合先建立三指接触，随后 PPO 以 100 Hz 控制九个手指关节。默认的 `position` 模式将九维动作缩放为最多 ±0.05 rad 的关节位置增量，由带限矩和力矩滤波的 PD 控制器执行。`torque` 模式使用原有的力矩动作。顺时针转满一圈且下降约 2 mm 即成功。耦合残差超过 0.1 mm 时终止回合，并记录为仿真异常。

两种模式默认分别输出到 `runs/screw_position` 和 `runs/screw_torque`，可用 `--output` 指定目录。输出包含 PPO 模型和回合日志，日志记录成功标志、仿真异常、累计转角、轴向位移和峰值耦合残差。

## 回放

```powershell
python -m src.replay_screw --run runs/screw_position --episodes 3
python -m src.replay_screw --run runs/screw_torque --episodes 1
python -m src.replay_screw --run runs/screw_position --episodes 1 --no-viewer
```

回放时使用与训练相同的动作模式。脚本按目录名推断：`*_position` 使用位置模式，其余（含旧的 `runs/screw`）使用力矩模式；也可用 `--action-mode` 显式指定。两种模式的观测与动作维度相同，脚本无法根据模型本身判断模式，覆盖时需自行确保与训练一致。回放使用确定性动作，默认打开 MuJoCo 窗口按 100 Hz 实时播放；`--no-viewer` 不弹窗，只打印每回合的步数、回报、结束原因、转角、轴向位移和峰值耦合残差。
