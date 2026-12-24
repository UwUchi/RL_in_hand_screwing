"""Named pregrasp keyframes shared by the native and batched simulators."""

GRASP_KEYS = {
    "default": "screw_pregrasp",
    "left": "screw_tilt_left",
    "right": "screw_tilt_right",
}
RANDOM_POSES = tuple(GRASP_KEYS)
GRASP_KEYS["optimized"] = "screw_optimized"
MAX_RETRIES = 5
