"""Hand self-contact classification and timers shared by MuJoCo and mjlab."""

from itertools import combinations

import numpy as np

PARTS = ("finger_1", "finger_2", "finger_3", "palm")
PAIRS = tuple(combinations(range(len(PARTS)), 2))
PAIR_NAMES = tuple(f"{PARTS[a]}-{PARTS[b]}" for a, b in PAIRS)
CONTACT_SECONDS = 2.0
GAP_SECONDS = 0.2


def hand_geometry(model, prefix=""):
    """Map every finger descendant to its root, including fixed fingertip bodies."""
    roots = [model.joint(f"{prefix}joint_{i}_0").id for i in (0, 3, 6)]
    parts = np.full(model.nbody, -1, dtype=int)
    parts[model.jnt_bodyid[roots]] = np.arange(3)
    for body, parent in enumerate(model.body_parentid):
        if parts[body] == -1:
            parts[body] = parts[parent]
    # Only the palm itself counts, not the wrist or other attached bodies.
    parts[model.body(prefix + "hand_palm").id] = 3
    owners = parts[model.geom_bodyid]
    # The final row/column (-1) ignores non-hand geometry.
    lookup = np.full((len(PARTS) + 1, len(PARTS) + 1), -1, dtype=int)
    for index, (a, b) in enumerate(PAIRS):
        lookup[a, b] = lookup[b, a] = index
    return owners, lookup[owners[:, None], owners[None, :]]


def update_timers(contact_steps, gap_steps, hits, step_dt):
    """Update NumPy arrays or Torch tensors once per control step, in place."""
    gap_steps += 1
    gap_steps *= ~hits
    contact_steps *= gap_steps <= round(GAP_SECONDS / step_dt)
    contact_steps += hits
    return contact_steps >= round(CONTACT_SECONDS / step_dt)
