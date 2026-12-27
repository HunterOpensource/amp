"""Left-right reflection for the AMP actor's observations and actions."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import GridPatternCfg
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils.symmetry import AXIAL_VECTOR_SIGNS, POLAR_VECTOR_SIGNS, joint_mirror


class AmpPolicyMirror:
  def __init__(self, env: ManagerBasedRlEnv, device: str):
    robot = env.scene["robot"]
    joint_indices, joint_signs = joint_mirror(robot, robot.joint_names, device)
    action = env.action_manager.get_term("joint_pos")
    self.action_indices, self.action_signs = joint_mirror(robot, action.target_names, device)
    term_maps = {
      "base_ang_vel": (torch.arange(3, device=device), AXIAL_VECTOR_SIGNS),
      "projected_gravity": (torch.arange(3, device=device), POLAR_VECTOR_SIGNS),
      "command": (torch.arange(3, device=device), (1, -1, -1)),
      "joint_pos": (joint_indices, joint_signs),
      "joint_vel": (joint_indices, joint_signs),
      "actions": (self.action_indices, self.action_signs),
    }
    manager = env.observation_manager
    if "height_scan" in manager.active_terms["actor"]:
      pattern = env.scene["terrain_scan"].cfg.pattern
      assert isinstance(pattern, GridPatternCfg)
      # GridPatternCfg flattens rays with x varying fastest. Reverse the y rows.
      nx, ny = (round(size / pattern.resolution) + 1 for size in pattern.size)
      indices = torch.arange(nx * ny, device=device).reshape(ny, nx).flip(0).flatten()
      term_maps["height_scan"] = (indices, torch.ones_like(indices))

    frame_indices = []
    frame_signs = []
    offset = 0
    group = env.cfg.observations["actor"]
    history = group.history_length
    for name, dims in zip(
      manager.active_terms["actor"], manager.group_obs_term_dim["actor"], strict=True
    ):
      indices, signs = term_maps[name]
      width = len(indices)
      if group.history_ordering != "time" or dims != (history, width):
        raise ValueError(f"Unexpected AMP actor observation layout for {name}: {dims}.")
      frame_indices.append(indices + offset)
      frame_signs.append(torch.as_tensor(signs, device=device, dtype=torch.float32))
      offset += width
    frame_offsets = torch.arange(history, device=device)[:, None] * offset
    self.obs_indices = (torch.cat(frame_indices) + frame_offsets).flatten()
    self.obs_signs = torch.cat(frame_signs).repeat(history)

  def observations(self, obs: torch.Tensor) -> torch.Tensor:
    return obs.index_select(-1, self.obs_indices) * self.obs_signs

  def augment(self, *, obs, actions, env, obs_type):
    """Return original samples followed by their mirror for AMPPPO's actor loss."""
    if obs_type != "policy":
      raise ValueError("AMP mirror loss uses actor observations only.")
    if obs is not None:
      obs = torch.cat((obs, self.observations(obs)))
    if actions is not None:
      reflected = actions.index_select(-1, self.action_indices) * self.action_signs
      actions = torch.cat((actions, reflected))
    return obs, actions


class MirrorObservationNormalization(EmpiricalNormalization):
  """Keep actor normalization compatible with left-right reflection."""

  def __init__(self, normalizer: EmpiricalNormalization, mirror: AmpPolicyMirror):
    super().__init__(normalizer.mean.shape, eps=normalizer.eps, until=normalizer.until)
    self.to(normalizer.count.device)
    self.load_state_dict(normalizer.state_dict())
    self.mirror = mirror

    # Restore symmetry when continuing from running statistics saved by older code.
    mirrored_mean = mirror.observations(self._mean)
    mirrored_var = self._var.index_select(-1, mirror.obs_indices)
    mean_delta = (self._mean - mirrored_mean) * 0.5
    self._mean.copy_((self._mean + mirrored_mean) * 0.5)
    self._var.copy_((self._var + mirrored_var) * 0.5 + mean_delta.square())
    self._std.copy_(self._var.sqrt())

  def update(self, obs: torch.Tensor) -> None:
    super().update(torch.cat((obs, self.mirror.observations(obs))))
