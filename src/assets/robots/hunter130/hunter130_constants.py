"""Configuration for Hunter130."""

import json
import math
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TypedDict

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

HUNTER130_XML = Path(__file__).parent / "xmls" / "hunter130.xml"
_FOOT_GEOMS = r"^(left|right)_foot_collision$"


class _MotorParameters(TypedDict):
  stiffness: float
  damping: float
  armature: float
  effort: float
  action_scale: float


def _read_motors(path: Path) -> dict[str, _MotorParameters]:
  motors: dict[str, _MotorParameters] = json.loads(path.read_text())
  if len(motors) != 25:
    raise ValueError(f"{path} must describe the 25 Hunter130 hinge joints")
  for name, motor in motors.items():
    for key in ("stiffness", "damping", "armature", "effort", "action_scale"):
      value = motor[key]
      if (
        not math.isfinite(value)
        or value < 0
        or (value == 0 and key in ("stiffness", "effort", "action_scale"))
      ):
        raise ValueError(f"Invalid Hunter130 motor setting {name}.{key}: {value}")
  return motors


_MOTORS = _read_motors(HUNTER130_XML.with_name("motors.json"))
HUNTER130_ACTION_SCALE = {
  name: motor["action_scale"] for name, motor in _MOTORS.items()
}

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.651),  # Match G1's foot clearance with Hunter130's geometry.
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    ".*_elbow_joint": 0.6,  # Measured from the 90-degree elbow zero position.
  },
)

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_FOOT_GEOMS: 3, ".*_collision": 1},
  priority={_FOOT_GEOMS: 1, ".*": 0},
  friction={_FOOT_GEOMS: (0.6,)},
)


def _get_spec(xml: Path, motors: dict[str, _MotorParameters]) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml.resolve()))
  joints = [joint for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_HINGE]
  if motors.keys() != {joint.name for joint in joints}:
    raise ValueError(f"Motor joint names do not match the Hunter130 model at {xml}")
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  for joint in joints:
    # The net actuator effort is also capped at the joint in MuJoCo.
    effort = motors[joint.name]["effort"]
    joint.actfrcrange = (-effort, effort)
    joint.actfrclimited = True
  return spec


def _robot_cfg(
  xml: Path,
  motors: dict[str, _MotorParameters],
) -> EntityCfg:
  return EntityCfg(
    init_state=deepcopy(HOME_KEYFRAME),
    collisions=(deepcopy(FULL_COLLISION),),
    spec_fn=partial(_get_spec, xml, motors),
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(
        BuiltinPositionActuatorCfg(
          target_names_expr=(name,),
          stiffness=motor["stiffness"],
          damping=motor["damping"],
          armature=motor["armature"],
          effort_limit=motor["effort"],
        )
        for name, motor in motors.items()
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
    sort_actuators=True,
  )


def get_hunter130_robot_cfg() -> EntityCfg:
  """Return the Hunter130 configuration."""
  return _robot_cfg(HUNTER130_XML, _MOTORS)
