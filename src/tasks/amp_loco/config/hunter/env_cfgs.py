"""Hunter terrain settings for AMP locomotion."""

from dataclasses import replace
from pathlib import Path

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import (
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  HfWaveTerrainCfg,
)

from src.tasks.amp_loco.config.env_cfgs import AMP_BODY_NAMES, humanoid_amp_env_cfg


def hunter_amp_env_cfg(
  robot_cfg: EntityCfg,
  action_scale: dict[str, float],
  foot_geoms: tuple[str, ...],
  motion_dir: Path,
  *,
  flat: bool,
  play: bool = False,
  body_names: tuple[str, ...] = AMP_BODY_NAMES,
) -> ManagerBasedRlEnvCfg:
  cfg = humanoid_amp_env_cfg(
    robot_cfg,
    action_scale,
    foot_geoms,
    motion_dir,
    flat=flat,
    play=play,
    body_names=body_names,
  )
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  if generator is not None:
    # Rough terrain can start with more than 48 mesh contacts. Let Warp size
    # its contact buffers from the generated terrain and initial contact count.
    cfg.sim.nconmax = None
    # Keep Hunter's mesh contacts within Warp's per-heightfield collision budget.
    generator.sub_terrains = {
      name: replace(terrain, horizontal_scale=0.25)
      if isinstance(
        terrain,
        (HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg, HfWaveTerrainCfg),
      )
      else terrain
      for name, terrain in generator.sub_terrains.items()
    }
  return cfg
