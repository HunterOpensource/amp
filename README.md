# Hunter130 AMP

[中文 README](README_zh.md)

This repository provides the Hunter130 robot model and AMP reference motions for mjlab and rsl_rl. The shared AMP implementation trains one policy for velocity tracking and fall recovery using a motion discriminator and delayed resets for a subset of environments.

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

## Robot model

Import the configuration factory and action scales from `src.assets.robots`.

| Model | Configuration factory | Action scales |
| --- | --- | --- |
| `hunter130` | `get_hunter130_robot_cfg()` | `HUNTER130_ACTION_SCALE` |

Hunter130 uses EncosTech's complete stock model with 25 degrees of freedom. To check that a model loads in MuJoCo, compile its entity and inspect the actuator count.

```python
from mjlab.entity import Entity
from src.assets.robots import get_hunter130_robot_cfg

robot = Entity(get_hunter130_robot_cfg())
model = robot.spec.compile()
print(model.nu)  # 25
```

## Reference motions

The [Hunter130 motion library](src/assets/motions/hunter130/amp) includes 18 motion clips at 50 Hz. The `WalkandRun` directory contains 17 locomotion clips with walking, jogging, and turning. The `Recovery` directory contains one fall-and-get-up clip. Each NPZ contains joint positions and velocities and world-frame link poses and velocities in Hunter130 joint and link order.

The expert sampler cycles through the clips across PPO updates.

## Training

Apply the observation manager patch and run the command for your terrain from the repository root. These examples use 256 parallel environments.

### Flat terrain

```bash
python -m scripts.train Hunter130-AMP-Flat --env.scene.num-envs=256
```

### Rough terrain

```bash
python -m scripts.train Hunter130-AMP-Rough --env.scene.num-envs=256
```

Hunter130 rough terrain uses 0.25 m spacing for the MuJoCo heightfields.

Logs and checkpoints are saved to `logs/rsl_rl/hunter130_amp_<terrain>/<run>/`. The task selects its model, action scales, and motion directories automatically. [Task registration](src/tasks/amp_loco/config/hunter/__init__.py)

| Configuration field | Path |
| --- | --- |
| `amp_motion_files` | `src/assets/motions/hunter130/amp` |
| `init_motion_loader.motion_dir` and `reset_from_motion.motion_dir` | `src/assets/motions/hunter130/amp/WalkandRun` |
| `init_motion_loader.recovery_dir` | `src/assets/motions/hunter130/amp/Recovery` |

The shared AMP implementation samples speed commands for velocity tracking and uses the recovery clips to initialize environments with delayed resets. The training and playback entry points accept registered task IDs. [Training entry point](scripts/train.py) · [Playback entry point](scripts/play.py)

## Acknowledgements

- Thanks to the authors of [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) for their open-source work.
- The rsl_rl AMP implementation draws on [TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab).
