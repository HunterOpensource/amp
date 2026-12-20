# Hunter130 AMP

[English README](README.md)

本仓库提供适用于 mjlab 和 rsl_rl 的 Hunter130、Hunter130S 机器人模型和 AMP 参考动作。共用 AMP 实现通过动作判别器和延迟重置机制，让一个策略学习速度跟踪与跌倒恢复。

## 安装

使用 Linux 和 Python 3.11–3.13。在已激活的 Python 环境中，从仓库根目录安装。

```bash
python -m pip install -e .
```

开发 AMP 环境时，需将[观测管理器补丁](mjlab_patch/mjlab/managers/observation_manager.py)应用到已安装的 mjlab。共用 AMP 配置使用该补丁按时间顺序展开历史观测。

```bash
mjlab_dir="$(python -c 'from pathlib import Path; import mjlab; print(Path(mjlab.__file__).parent)')"
cp mjlab_patch/mjlab/managers/observation_manager.py "$mjlab_dir/managers/observation_manager.py"
```

## 机器人模型

可以从 `src.assets.robots` 导入各型号的配置函数和关节动作缩放系数。

| 型号 | 配置函数 | 动作缩放系数 |
| --- | --- | --- |
| `hunter130_25dof` | `get_hunter130_25dof_robot_cfg()` | `HUNTER130_25DOF_ACTION_SCALE` |
| `hunter130_29dof` | `get_hunter130_29dof_robot_cfg()` | `HUNTER130_29DOF_ACTION_SCALE` |
| `hunter130s` | `get_hunter130s_robot_cfg()` | `HUNTER130S_ACTION_SCALE` |

25 自由度的 Hunter130 采用EncosTech 的完整原厂模型。29 自由度的 Hunter130 在 Hunter130 的左右肘关节处接入 Hunter130S 小臂，两侧各多出腕俯仰和腕偏航两个关节。可用以下代码编译模型并检查执行器数量。

```python
from mjlab.entity import Entity
from src.assets.robots import get_hunter130_25dof_robot_cfg

robot = Entity(get_hunter130_25dof_robot_cfg())
model = robot.spec.compile()
print(model.nu)  # 25
```

## 参考动作

每个型号有 18 段 50 Hz 动作。`WalkandRun` 包含走路、慢跑和转向共 17 段，`Recovery` 包含 1 段跌倒后起身动作。NPZ 按对应型号的关节和连杆顺序保存关节位置、速度，以及世界坐标系中的连杆位姿和速度。

AMP 专家采样跨训练轮次轮流取用各片段。

Hunter130S 平地和崎岖地形训练中，每次重采样将 10% 分给纯前进，10% 分给纯后退，站立、纯横移、原地旋转各 10%，混合指令占 50%。直行指令从 0.15 m/s 到当前阶段的对应方向速度上限均匀取样，横向速度与偏航角速度均为零。

| 型号 | 动作目录 |
| --- | --- |
| `hunter130_25dof` | [`src/assets/motions/hunter130_25dof/amp`](src/assets/motions/hunter130_25dof/amp) |
| `hunter130_29dof` | [`src/assets/motions/hunter130_29dof/amp`](src/assets/motions/hunter130_29dof/amp) |
| `hunter130s` | [`src/assets/motions/hunter130s/amp`](src/assets/motions/hunter130s/amp) |

## 训练

应用观测管理器补丁后，从仓库根目录运行对应型号和地形的命令。以下示例使用 256 个并行环境。

### 平地

```bash
python -m scripts.train Hunter130-25DoF-AMP-Flat --env.scene.num-envs=256
python -m scripts.train Hunter130-29DoF-AMP-Flat --env.scene.num-envs=256
python -m scripts.train Hunter130S-AMP-Flat --env.scene.num-envs=256
```

### 崎岖地形

```bash
python -m scripts.train Hunter130-25DoF-AMP-Rough --env.scene.num-envs=256
python -m scripts.train Hunter130-29DoF-AMP-Rough --env.scene.num-envs=256
python -m scripts.train Hunter130S-AMP-Rough --env.scene.num-envs=256
```

Hunter 崎岖地形采用 `0.25 m` 的高度场网格间距。

训练日志和检查点保存在 `logs/rsl_rl/<robot>_amp_<terrain>/<run>/`。任务会自动选择对应的模型、关节动作缩放系数和动作目录。 [任务注册](src/tasks/amp_loco/config/hunter/__init__.py)

| 配置项 | 路径 |
| --- | --- |
| `amp_motion_files` | `src/assets/motions/<robot>/amp` |
| `init_motion_loader.motion_dir` 和 `reset_from_motion.motion_dir` | `src/assets/motions/<robot>/amp/WalkandRun` |
| `init_motion_loader.recovery_dir` | `src/assets/motions/<robot>/amp/Recovery` |

共用 AMP 实现通过速度指令采样训练速度跟踪，并用恢复动作初始化启用延迟重置的环境。训练和回放入口通过已注册的任务 ID 选择配置。 [训练入口](scripts/train.py) · [回放入口](scripts/play.py)

## 致谢

- 感谢 [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 的作者分享开源实现。
- 本仓库的 rsl_rl AMP 实现参考了 [TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab)。
