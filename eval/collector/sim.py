"""Failure-state restoration used by the recovery evaluator."""
from typing import Any

import numpy as np


def gripper_command_before(trajectory: dict[str, np.ndarray], state_index: int) -> float:
    """Gripper command in force at a state: the last executed action's gripper, else open."""
    actions = trajectory["env_action"]
    if state_index <= 0 or len(actions) == 0:
        return -1.0
    return 1.0 if float(actions[min(state_index, len(actions)) - 1][6]) > 0 else -1.0


GRIPPER_SPEED = 0.01


def gripper_controller_state(actions: np.ndarray, state_index: int, substeps: int,
                             initial: np.ndarray | None = None) -> np.ndarray:
    """Rebuild robosuite's integrated gripper command (PandaGripper.current_action).

    robosuite integrates the gripper command by speed*sign(action) on every
    physics substep. It lives in Python, not in the MuJoCo state, so restoring a
    sim_state alone leaves it wrong. Rollouts must start each episode from zero
    (see reset_gripper_controller), which makes the value a pure function of the
    executed actions. A saved takeover attempt starts mid-trajectory: replay it from
    its sim_state[0] with `initial` = its saved gripper_controller_initial.
    """
    value = np.zeros(1) if initial is None else np.asarray(initial, dtype=np.float64).reshape(-1).copy()
    for gripper_action in np.asarray(actions)[:state_index, 6]:
        step = np.array([-1.0, 1.0]) * GRIPPER_SPEED * np.sign(gripper_action)
        for _ in range(substeps):
            value = np.clip(value + step, -1.0, 1.0)
    return value


def substeps_per_control_step(env: Any) -> int:
    inner = getattr(env, "env", env)
    return int(round(inner.control_timestep / inner.model_timestep))


def canonical_restore(env: Any, state: np.ndarray, gripper_state: np.ndarray) -> dict[str, Any]:
    """Deterministic restore used for every takeover and every evaluation start.

    Exact MuJoCo state + rebuilt gripper controller state; solver warm start and
    actuator commands cleared; arm controller refreshed from the restored state.
    Restoring the same state twice and applying the same actions gives identical
    trajectories. In contact-rich phases the continuation is a valid physical
    continuation but not bitwise identical to the original rollout's future.
    """
    inner = getattr(env, "env", env)
    if hasattr(inner, "timestep"):
        inner.timestep = 0
    if hasattr(inner, "done"):
        inner.done = False
    observation = env.regenerate_obs_from_state(np.asarray(state))
    robot = inner.robots[0]
    robot.gripper.current_action = np.array(gripper_state, dtype=np.float64).copy()
    inner.sim.data.qacc_warmstart[:] = 0.0
    inner.sim.data.ctrl[:] = 0.0
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    return observation
