"""Register flat and rough AMP tasks for the Hunter variants."""

from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task

from src.assets.robots import (
  HUNTER130_25DOF_ACTION_SCALE,
  HUNTER130_29DOF_ACTION_SCALE,
  HUNTER130S_ACTION_SCALE,
  get_hunter130_25dof_robot_cfg,
  get_hunter130_29dof_robot_cfg,
  get_hunter130s_robot_cfg,
)
from src.tasks.amp_loco.config.env_cfgs import AMP_BODY_NAMES, AMP_MOTIONS_ROOT
from src.tasks.amp_loco.config.rl_cfg import humanoid_amp_ppo_runner_cfg
from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .env_cfgs import hunter_amp_env_cfg

MESH_FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")
HUNTER130_25DOF_BODY_NAMES = tuple(
  name.replace("_wrist_yaw_link", "_wrist_roll_link") for name in AMP_BODY_NAMES
)
VARIANTS = (
  (
    "Hunter130-25DoF",
    "hunter130_25dof",
    get_hunter130_25dof_robot_cfg,
    HUNTER130_25DOF_ACTION_SCALE,
    MESH_FOOT_GEOMS,
    HUNTER130_25DOF_BODY_NAMES,
  ),
  (
    "Hunter130-29DoF",
    "hunter130_29dof",
    get_hunter130_29dof_robot_cfg,
    HUNTER130_29DOF_ACTION_SCALE,
    MESH_FOOT_GEOMS,
    AMP_BODY_NAMES,
  ),
  (
    "Hunter130S",
    "hunter130s",
    get_hunter130s_robot_cfg,
    HUNTER130S_ACTION_SCALE,
    MESH_FOOT_GEOMS,
    AMP_BODY_NAMES,
  ),
)

for task_prefix, robot_name, factory, scale, feet, body_names in VARIANTS:
  motion_dir = AMP_MOTIONS_ROOT / robot_name / "amp"
  for terrain in ("Flat", "Rough"):
    flat = terrain == "Flat"
    env_cfg = hunter_amp_env_cfg(
      factory(), scale, feet, motion_dir, flat=flat, body_names=body_names
    )
    if robot_name == "hunter130s":
      env_cfg.commands["twist"] = replace(
        env_cfg.commands["twist"], rel_forward_envs=0.10, rel_backward_envs=0.10
      )
    play_env_cfg = hunter_amp_env_cfg(
      factory(), scale, feet, motion_dir, flat=flat, play=True, body_names=body_names
    )
    rl_cfg = humanoid_amp_ppo_runner_cfg(
      experiment_name=f"{robot_name}_amp_{terrain.lower()}",
      motion_dir=motion_dir,
      num_actions=len(scale),
      body_names=body_names,
    )
    register_mjlab_task(
      task_id=f"{task_prefix}-AMP-{terrain}",
      env_cfg=env_cfg,
      play_env_cfg=play_env_cfg,
      rl_cfg=rl_cfg,
      runner_cls=AMPOnPolicyRunner,
    )
    if robot_name == "hunter130s":
      register_mjlab_task(
        task_id=f"Hunter130S-29DoF-AMP-{terrain}",
        env_cfg=env_cfg,
        play_env_cfg=play_env_cfg,
        rl_cfg=replace(
          rl_cfg, experiment_name=f"hunter130s_29dof_amp_{terrain.lower()}"
        ),
        runner_cls=AMPOnPolicyRunner,
      )
