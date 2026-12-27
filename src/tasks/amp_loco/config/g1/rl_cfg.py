"""Unitree G1 AMP runner configuration."""

from src.tasks.amp_loco.config.env_cfgs import AMP_MOTIONS_ROOT
from src.tasks.amp_loco.config.rl_cfg import (
  RslRlAmpRunnerCfg,
  humanoid_amp_ppo_runner_cfg,
)


def g1_amp_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  return humanoid_amp_ppo_runner_cfg(
    experiment_name="g1_amp_locomotion",
    motion_dir=AMP_MOTIONS_ROOT / "g1" / "amp",
    num_actions=29,
  )
