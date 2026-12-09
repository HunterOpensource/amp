"""Unitree G1 AMP locomotion environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg

from src.assets.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from src.tasks.amp_loco.config.env_cfgs import (
  AMP_MOTIONS_ROOT,
  CAPSULE_FOOT_GEOMS,
  humanoid_amp_env_cfg,
)


def _g1_amp_env_cfg(*, flat: bool, play: bool) -> ManagerBasedRlEnvCfg:
  return humanoid_amp_env_cfg(
    get_g1_robot_cfg(),
    G1_ACTION_SCALE,
    CAPSULE_FOOT_GEOMS,
    AMP_MOTIONS_ROOT / "g1" / "amp",
    flat=flat,
    play=play,
  )


def g1_amp_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _g1_amp_env_cfg(flat=False, play=play)


def g1_amp_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _g1_amp_env_cfg(flat=True, play=play)
