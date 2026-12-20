"""Velocity commands for AMP locomotion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["AmpVelocityCommand", "AmpVelocityCommandCfg"]


class AmpVelocityCommand(UniformVelocityCommand):
  cfg: AmpVelocityCommandCfg

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    turn_probability = self.cfg.rel_turn_in_place_envs
    sideways_end = turn_probability + self.cfg.rel_sideways_envs
    forward_end = sideways_end + self.cfg.rel_forward_envs
    single_axis_probability = forward_end + self.cfg.rel_backward_envs
    if single_axis_probability == 0.0:
      super()._resample_command(env_ids)
      return

    sample = torch.rand(len(env_ids), device=self.device)
    turn = sample < turn_probability
    single_axis = sample < single_axis_probability
    regular_ids = env_ids[~single_axis]
    super()._resample_command(regular_ids)
    # Reserve the configured share of all commands for standing.
    standing = sample[~single_axis] >= 1.0 - self.cfg.rel_standing_envs
    self.is_standing_env[regular_ids] = standing
    self.vel_command_b[regular_ids[standing]] = 0.0
    self._sample_single_axis(env_ids[turn], 2, self.cfg.ranges.ang_vel_z)
    sideways = (sample >= turn_probability) & (sample < sideways_end)
    self._sample_single_axis(env_ids[sideways], 1, self.cfg.ranges.lin_vel_y)
    lower, upper = self.cfg.ranges.lin_vel_x
    if self.cfg.rel_forward_envs:
      forward = (sample >= sideways_end) & (sample < forward_end)
      self._sample_straight(env_ids[forward], max(0.0, lower), upper, 1)
    if self.cfg.rel_backward_envs:
      backward = (sample >= forward_end) & single_axis
      self._sample_straight(env_ids[backward], max(0.0, -upper), -lower, -1)

    if self.cfg.init_velocity_prob > 0.0:
      init = torch.rand_like(sample) < self.cfg.init_velocity_prob
      self._initialize_single_axis_velocity(env_ids[single_axis & init])

  def _sample_straight(
    self, env_ids: torch.Tensor, lo: float, hi: float, sign: int
  ) -> None:
    if hi <= 0 or hi < lo:
      raise ValueError("The active lin_vel_x range excludes a requested direction.")
    # Include slow walking while avoiding near-zero commands.
    minimum = max(lo, min(self.cfg.min_straight_speed, hi))
    speed = torch.empty(len(env_ids), device=self.device).uniform_(minimum, hi)
    self._set_single_axis(env_ids, 0, sign * speed)

  def _sample_single_axis(
    self, env_ids: torch.Tensor, axis: int, limits: tuple[float, float]
  ) -> None:
    lower, upper = limits
    sample = torch.rand(len(env_ids), device=self.device)
    if lower < 0.0 < upper:
      outer = torch.where(sample < 0.5, lower, upper)
    else:
      outer = torch.full_like(sample, lower if upper <= 0.0 else upper)
    # Respect one-sided ranges that exclude values below half the outer bound.
    inner = (0.5 * outer).clamp(min=lower, max=upper)
    self._set_single_axis(env_ids, axis, torch.lerp(inner, outer, torch.rand_like(sample)))

  def _set_single_axis(
    self, env_ids: torch.Tensor, axis: int, values: torch.Tensor
  ) -> None:
    self.vel_command_b[env_ids] = 0.0
    self.vel_command_b[env_ids, axis] = values
    self.is_heading_env[env_ids] = False
    self.is_standing_env[env_ids] = False

  def _initialize_single_axis_velocity(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    quat = self.robot.data.root_link_quat_w[env_ids]
    lin_vel_b = self.robot.data.root_link_lin_vel_b[env_ids]
    ang_vel_b = self.robot.data.root_link_ang_vel_b[env_ids]
    lin_vel_b[:, :2] = self.vel_command_b[env_ids, :2]
    ang_vel_b[:, 2] = self.vel_command_b[env_ids, 2]
    velocity = torch.cat(
      (quat_apply(quat, lin_vel_b), quat_apply(quat, ang_vel_b)), dim=-1
    )
    self.robot.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)


@dataclass(kw_only=True)
class AmpVelocityCommandCfg(UniformVelocityCommandCfg):
  rel_turn_in_place_envs: float = 0.0
  rel_sideways_envs: float = 0.0
  rel_forward_envs: float = 0.0
  rel_backward_envs: float = 0.0
  min_straight_speed: float = 0.15

  def __post_init__(self) -> None:
    super().__post_init__()
    shares = (self.rel_turn_in_place_envs, self.rel_sideways_envs,
              self.rel_forward_envs, self.rel_backward_envs, self.rel_standing_envs)
    if not (all(p >= 0.0 for p in shares) and sum(shares) <= 1.0):
      raise ValueError("Command probabilities must be nonnegative and sum to at most 1.")
    if not self.min_straight_speed > 0.0:
      raise ValueError("min_straight_speed must be positive.")

  def build(self, env: ManagerBasedRlEnv) -> AmpVelocityCommand:
    return AmpVelocityCommand(self, env)
