"""Register flat and rough AMP tasks for Hunter130."""

from mjlab.tasks.registry import register_mjlab_task

from src.assets.robots import HUNTER130_ACTION_SCALE, get_hunter130_robot_cfg
from src.tasks.amp_loco.config.env_cfgs import AMP_BODY_NAMES, AMP_MOTIONS_ROOT
from src.tasks.amp_loco.config.rl_cfg import humanoid_amp_ppo_runner_cfg
from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .env_cfgs import hunter_amp_env_cfg

MESH_FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")
HUNTER130_BODY_NAMES = tuple(
  name.replace("_wrist_yaw_link", "_wrist_roll_link") for name in AMP_BODY_NAMES
)
MOTION_DIR = AMP_MOTIONS_ROOT / "hunter130" / "amp"


def _env_cfg(*, flat: bool, play: bool = False):
  return hunter_amp_env_cfg(
    get_hunter130_robot_cfg(),
    HUNTER130_ACTION_SCALE,
    MESH_FOOT_GEOMS,
    MOTION_DIR,
    flat=flat,
    play=play,
    body_names=HUNTER130_BODY_NAMES,
  )


for terrain in ("Flat", "Rough"):
  flat = terrain == "Flat"
  register_mjlab_task(
    task_id=f"Hunter130-AMP-{terrain}",
    env_cfg=_env_cfg(flat=flat),
    play_env_cfg=_env_cfg(flat=flat, play=True),
    rl_cfg=humanoid_amp_ppo_runner_cfg(
      experiment_name=f"hunter130_amp_{terrain.lower()}",
      motion_dir=MOTION_DIR,
      num_actions=len(HUNTER130_ACTION_SCALE),
      body_names=HUNTER130_BODY_NAMES,
    ),
    runner_cls=AMPOnPolicyRunner,
  )
