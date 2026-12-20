# Hunter130 AMP

[中文 README](README_zh.md)

Hunter130 and Hunter130S robot models and AMP reference motions for mjlab and rsl_rl. The shared AMP implementation trains one policy for velocity tracking and fall recovery using a motion discriminator and delayed resets for a subset of environments.

## Installation

Use Linux and Python 3.11–3.13. Run the following from the repository root in your Python environment.

```bash
python -m pip install -e .
```

For AMP environment development, apply the [observation manager patch](mjlab_patch/mjlab/managers/observation_manager.py) to the installed mjlab package. The shared AMP configuration uses the patch to flatten observation history in time order.

```bash
mjlab_dir="$(python -c 'from pathlib import Path; import mjlab; print(Path(mjlab.__file__).parent)')"
cp mjlab_patch/mjlab/managers/observation_manager.py "$mjlab_dir/managers/observation_manager.py"
```

## Robot models

Import the configuration factory and action scales from `src.assets.robots`.

| Model | Configuration factory | Action scales |
| --- | --- | --- |
| `hunter130_25dof` | `get_hunter130_25dof_robot_cfg()` | `HUNTER130_25DOF_ACTION_SCALE` |
| `hunter130_29dof` | `get_hunter130_29dof_robot_cfg()` | `HUNTER130_29DOF_ACTION_SCALE` |
| `hunter130s` | `get_hunter130s_robot_cfg()` | `HUNTER130S_ACTION_SCALE` |

The 25-DoF Hunter130 uses EncosTech's complete stock model. The 29-DoF Hunter130 mounts the Hunter130S forearms at the Hunter130 elbow joints. To check that a model loads in MuJoCo, compile its entity and inspect the actuator count.

```python
from mjlab.entity import Entity
from src.assets.robots import get_hunter130_25dof_robot_cfg

robot = Entity(get_hunter130_25dof_robot_cfg())
model = robot.spec.compile()
print(model.nu)  # 25
```

## Reference motions

Each model includes 18 motion clips at 50 Hz. The `WalkandRun` directory contains 17 locomotion clips with walking, jogging, and turning. The `Recovery` directory contains one fall-and-get-up clip. Each NPZ contains joint positions and velocities and world-frame link poses and velocities in the corresponding model's order.

The expert sampler cycles through the clips across PPO updates.

Hunter130S flat and rough training assign 10% each to straight forward, straight backward, standing, lateral-only and in-place turning commands. Mixed commands take the remaining 50%. Straight commands sample uniformly from 0.15 m/s to the current directional speed limit with zero lateral velocity and yaw rate.

| Model | Motion directory |
| --- | --- |
| `hunter130_25dof` | [`src/assets/motions/hunter130_25dof/amp`](src/assets/motions/hunter130_25dof/amp) |
| `hunter130_29dof` | [`src/assets/motions/hunter130_29dof/amp`](src/assets/motions/hunter130_29dof/amp) |
| `hunter130s` | [`src/assets/motions/hunter130s/amp`](src/assets/motions/hunter130s/amp) |

## Training

Apply the observation manager patch and run the command for your model and terrain from the repository root. These examples use 256 parallel environments.

### Flat terrain

```bash
python -m scripts.train Hunter130-25DoF-AMP-Flat --env.scene.num-envs=256
python -m scripts.train Hunter130-29DoF-AMP-Flat --env.scene.num-envs=256
python -m scripts.train Hunter130S-AMP-Flat --env.scene.num-envs=256
```

### Rough terrain

```bash
python -m scripts.train Hunter130-25DoF-AMP-Rough --env.scene.num-envs=256
python -m scripts.train Hunter130-29DoF-AMP-Rough --env.scene.num-envs=256
python -m scripts.train Hunter130S-AMP-Rough --env.scene.num-envs=256
```

Hunter rough terrain uses 0.25 m spacing for the MuJoCo heightfields.

Logs and checkpoints are saved to `logs/rsl_rl/<robot>_amp_<terrain>/<run>/`. The task selects its model, action scales, and motion directories automatically. [Task registration](src/tasks/amp_loco/config/hunter/__init__.py)

| Configuration field | Path |
| --- | --- |
| `amp_motion_files` | `src/assets/motions/<robot>/amp` |
| `init_motion_loader.motion_dir` and `reset_from_motion.motion_dir` | `src/assets/motions/<robot>/amp/WalkandRun` |
| `init_motion_loader.recovery_dir` | `src/assets/motions/<robot>/amp/Recovery` |

The shared AMP implementation samples speed commands for velocity tracking and uses the recovery clips to initialize environments with delayed resets. The training and playback entry points accept registered task IDs. [Training entry point](scripts/train.py) · [Playback entry point](scripts/play.py)

## Acknowledgements

- Thanks to the authors of [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) for their open-source work.
- The rsl_rl AMP implementation draws on [TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab).
