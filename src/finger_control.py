"""Shared finger controller for native MuJoCo and mjlab. Times are in seconds."""

import math

POSITION_INCREMENT = 0.05
POSITION_KP = 4.0
POSITION_KD = 0.10
FREE_GRIP = 0.8
RELEASE_TAU = 0.010
RECOVERY_TAU = 0.030
TORQUE_TAU = 0.020


def blend(dt, tau):
    return -math.expm1(-dt / tau)


def update_grip(scale, contacts, dt):
    """Advance one control period per finger, for NumPy or torch arrays."""
    release = blend(dt, RELEASE_TAU)
    recover = blend(dt, RECOVERY_TAU)
    target = FREE_GRIP + contacts * (1.0 - FREE_GRIP)
    rate = release + contacts * (recover - release)
    return scale + rate * (target - scale)


def grip_torque(ctrl, velocity, bias):
    """Remove the settled state's dynamics compensation from the preload."""
    return ctrl + POSITION_KD * velocity - bias


def target_torque(bias, grip, target, position, velocity):
    return bias + grip + POSITION_KP * (target - position) - POSITION_KD * velocity
