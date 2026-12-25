"""Hand self-contact classification and timers shared by MuJoCo and mjlab."""

from itertools import combinations
from math import floor

import mujoco
import numpy as np

PARTS = ("finger_1", "finger_2", "finger_3", "palm")
PAIRS = tuple(combinations(range(len(PARTS)), 2))
PAIR_NAMES = tuple(f"{PARTS[a]}-{PARTS[b]}" for a, b in PAIRS)
CONTACT_SECONDS = 2.0
GAP_SECONDS = 0.2
PALM_PROXIMITY_METERS = 0.001
PALM_PROXIMITY_SECONDS = 2.0


def hand_geometry(model, prefix=""):
    """Build the self-contact group lookup and the proximal-to-palm exemption mask."""
    roots = [model.joint(f"{prefix}joint_{i}_0").id for i in (0, 3, 6)]
    parts = np.full(model.nbody, -1, dtype=int)
    parts[model.jnt_bodyid[roots]] = np.arange(3)
    for body, parent in enumerate(model.body_parentid):
        if parts[body] == -1:
            parts[body] = parts[parent]
    # Only the palm itself counts, not the wrist or other attached bodies.
    palm_body = model.body(prefix + "hand_palm").id
    parts[palm_body] = 3
    owners = parts[model.geom_bodyid]
    # The final row/column (-1) ignores non-hand geometry.
    lookup = np.full((len(PARTS) + 1, len(PARTS) + 1), -1, dtype=int)
    for index, (a, b) in enumerate(PAIRS):
        lookup[a, b] = lookup[b, a] = index
    pairs = lookup[owners[:, None], owners[None, :]]

    proximal_joints = [model.joint(f"{prefix}joint_{i}_0").id for i in (0, 1, 3, 4, 6, 7)]
    proximal = np.isin(model.geom_bodyid, model.jnt_bodyid[proximal_joints])
    palm = model.geom_bodyid == palm_body
    exempt = (proximal[:, None] & palm[None, :]) | (palm[:, None] & proximal[None, :])
    pairs[exempt] = -1
    return pairs, exempt


def palm_box_geom(model, prefix=""):
    palm = model.body(prefix + "hand_palm").id
    is_box = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
    collidable = (model.geom_contype | model.geom_conaffinity) != 0
    return np.flatnonzero((model.geom_bodyid == palm) & is_box & collidable).item()


def tips_near_palm(tip_positions, tip_radii_with_margin, palm_position, palm_rotation, palm_half_size):
    """Check sphere-to-box proximity for NumPy or batched Torch arrays."""
    relative_positions = tip_positions - palm_position[..., None, :]
    # Keep full float32 precision when mjlab enables TF32 matrix multiplication.
    local_positions = (relative_positions[..., None] * palm_rotation[..., None, :, :]).sum(-2)
    offsets = (abs(local_positions) - palm_half_size).clip(0, None)
    return (offsets ** 2).sum(-1) < tip_radii_with_margin ** 2


def update_palm_proximity(proximity_steps, hits, step_dt):
    """Count near samples over the whole episode, independently for each tip."""
    proximity_steps += hits
    return proximity_steps > floor(PALM_PROXIMITY_SECONDS / step_dt)


def update_timers(contact_steps, gap_steps, hits, step_dt):
    """Update NumPy arrays or Torch tensors once per control step, in place."""
    gap_steps += 1
    gap_steps *= ~hits
    contact_steps *= gap_steps <= round(GAP_SECONDS / step_dt)
    contact_steps += hits
    return contact_steps >= round(CONTACT_SECONDS / step_dt)
