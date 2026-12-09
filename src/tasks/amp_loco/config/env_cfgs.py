"""Shared AMP environment configuration for the supported humanoids."""

from pathlib import Path

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp

from src import SRC_PATH
from src.tasks.amp_loco.amp_env_cfg import make_amp_env_cfg
from src.tasks.amp_loco.mdp.command import AmpVelocityCommandCfg

AMP_MOTIONS_ROOT = SRC_PATH / "assets" / "motions"
AMP_ANCHOR_NAME = "torso_link"
AMP_BODY_NAMES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
CAPSULE_FOOT_GEOMS = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)


def humanoid_amp_env_cfg(
  robot_cfg: EntityCfg,
  action_scale: dict[str, float],
  foot_geoms: tuple[str, ...],
  motion_dir: Path,
  *,
  flat: bool,
  play: bool = False,
  body_names: tuple[str, ...] = AMP_BODY_NAMES,
) -> ManagerBasedRlEnvCfg:
  """Set the robot, contact geometry, and reference clips for an AMP task."""
  cfg = make_amp_env_cfg()
  cfg.scene.entities = {"robot": robot_cfg}
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 48

  root_name = "pelvis"
  anchor = (AMP_ANCHOR_NAME,)
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = root_name

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=root_name, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=root_name, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

  terrain = cfg.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = action_scale
  cfg.viewer.body_name = AMP_ANCHOR_NAME

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, AmpVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_geoms
  cfg.events["base_com"].params["asset_cfg"].body_names = anchor
  walk_dir = str(motion_dir / "WalkandRun")
  cfg.events["init_motion_loader"].params.update(
    motion_dir=walk_dir,
    recovery_dir=str(motion_dir / "Recovery"),
    delay_reset_env_ratio=0.4,
    max_delay_steps=250,
  )
  cfg.events["reset_from_motion"].params["motion_dir"] = walk_dir

  cfg.rewards["track_anchor_linear_velocity"].params["anchor_cfg"].body_names = anchor
  cfg.rewards["track_anchor_angular_velocity"].params["anchor_cfg"].body_names = anchor
  cfg.rewards["walking_torso_upright"].params["asset_cfg"].body_names = anchor
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = ("left_foot", "right_foot")
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )
  cfg.rewards["body_ang_vel_xy_l2"].params["body_cfg"].body_names = (root_name,)

  for group in ("critic", "amp"):
    for term in cfg.observations[group].terms.values():
      if "body_cfg" in term.params:
        term.params["anchor_cfg"].body_names = anchor
        term.params["body_cfg"].body_names = body_names
        term.params["body_cfg"].preserve_order = True

  if play:
    cfg.episode_length_s = int(1e9)
    final_stage = cfg.curriculum["command_vel"].params["velocity_stages"][-1]
    twist_cmd.ranges.lin_vel_x = final_stage["lin_vel_x"]
    twist_cmd.ranges.lin_vel_y = final_stage["lin_vel_y"]
    twist_cmd.ranges.ang_vel_z = final_stage["ang_vel_z"]
    twist_cmd.rel_turn_in_place_envs = 0.0
    twist_cmd.rel_sideways_envs = 0.0
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0
    terrain.terrain_generator.curriculum = False
    terrain.terrain_generator.num_cols = 5
    terrain.terrain_generator.num_rows = 5
    terrain.terrain_generator.border_width = 10.0

  if flat:
    cfg.sim.njmax = 640
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 256
    cfg.sim.nconmax = None
    terrain.terrain_type = "plane"
    terrain.terrain_generator = None
    cfg.scene.sensors = tuple(
      sensor for sensor in (cfg.scene.sensors or ()) if sensor.name != "terrain_scan"
    )
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    cfg.curriculum.pop("terrain_levels", None)

  return cfg
