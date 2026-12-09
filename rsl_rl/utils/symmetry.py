"""Left-right reflection across the robot's sagittal plane (y=0)."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.entity import Entity


POLAR_VECTOR_SIGNS = (1, -1, 1)
AXIAL_VECTOR_SIGNS = (-1, 1, -1)
QUATERNION_SIGNS = (1, -1, 1, -1)  # wxyz


def left_right_permutation(
    names: Sequence[str], device: str | torch.device
) -> torch.Tensor:
    """Return the source index of each name after swapping left and right."""
    opposite = {"left_": "right_", "right_": "left_"}
    indices = {name: i for i, name in enumerate(names)}
    partners = []
    for name in names:
        side, separator, suffix = name.partition("_")
        prefix = side + separator
        partner = opposite[prefix] + suffix if prefix in opposite else name
        if partner not in indices:
            raise ValueError(f"Missing mirror partner {partner!r} for {name!r}.")
        partners.append(indices[partner])
    return torch.tensor(partners, dtype=torch.long, device=device)


def joint_mirror(
    robot: "Entity", names: Sequence[str], device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the permutation and signs for hinge joint coordinates."""
    indices = left_right_permutation(names, device)
    axes = {joint.name.rsplit("/", 1)[-1]: joint.axis for joint in robot.spec.joints}
    joint_axes = torch.tensor([axes[name].tolist() for name in names], device=device)
    reflected = joint_axes[indices] * joint_axes.new_tensor(AXIAL_VECTOR_SIGNS)
    alignment = (joint_axes * reflected).sum(dim=-1)
    if not torch.allclose(alignment.abs(), torch.ones_like(alignment)):
        raise ValueError("AMP mirror requires aligned left and right joint axes.")
    return indices, alignment.sign()
