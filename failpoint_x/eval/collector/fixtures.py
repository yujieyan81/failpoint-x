"""Fixture layout: the placement of LIBERO-X fixtures (cabinets, racks, drainers, ...) that a restore needs.

LIBERO-X samples fixture placements at every reset (L1 about +-1 cm, L2+ up to ~15 cm) and writes them into the
MuJoCo *model* (body_pos / body_quat). A saved `sim_state` holds only time/qpos/qvel, so restoring it into an env
that was reset with another seed puts objects back but leaves the fixtures where that other reset put them: objects
then rest on nothing or sit inside a cabinet. A restore must therefore apply the rollout's own fixture layout.

The layout of a recorded rollout is recovered once (`recover_fixture_layout`): reset with the rollout's seed and
accept the result only if the reset reproduces the recorded start state exactly. LIBERO-X appends articulation
samplers to `object_property_initializers` on every hard reset, so the start can depend on how many resets the
generating env had done before; the search replays 0..max_history earlier resets from a fresh snapshot.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LAYOUT_VERSION = 1


def _inner(env: Any) -> Any:
    return getattr(env, "env", env)


def fixture_names(env: Any) -> list[str]:
    return sorted(_inner(env).fixtures_dict)


def needs_fixture_layout(env: Any) -> bool:
    """True when the scene has fixtures besides the table (only those are placed per reset)."""
    return any(not name.endswith("_table") for name in fixture_names(env))


def fixture_layout(env: Any) -> dict[str, Any]:
    inner = _inner(env)
    model = inner.sim.model._model
    bodies = {}
    for name in fixture_names(env):
        body = inner.obj_body_id[name]
        bodies[name] = {
            "pos": [float(v) for v in model.body_pos[body]],
            "quat": [float(v) for v in model.body_quat[body]],
        }
    return {"version": LAYOUT_VERSION, "bodies": bodies}


def apply_fixture_layout(env: Any, layout: dict[str, Any] | None) -> None:
    """Put every fixture where `layout` says; refuses a layout that does not name exactly this env's fixtures."""
    if not layout or layout.get("version") != LAYOUT_VERSION:
        raise ValueError("missing or unsupported fixture layout")
    inner = _inner(env)
    if sorted(layout["bodies"]) != fixture_names(env):
        raise ValueError(
            f"fixture layout names {sorted(layout['bodies'])} do not match the scene {fixture_names(env)}"
        )
    model = inner.sim.model._model
    for name, pose in layout["bodies"].items():
        body = inner.obj_body_id[name]
        model.body_pos[body] = np.asarray(pose["pos"], dtype=np.float64)
        model.body_quat[body] = np.asarray(pose["quat"], dtype=np.float64)
    inner.sim.forward()


def apply_rollout_layout(env: Any, rollout: dict[str, Any]) -> None:
    """Apply a registry rollout's layout; refuse a scene with movable fixtures when the rollout has none."""
    layout = rollout.get("fixture_layout")
    if layout is not None:
        apply_fixture_layout(env, layout)
    elif needs_fixture_layout(env):
        raise RuntimeError(
            f"rollout {rollout.get('rollout_id')} has no fixture layout; its scene has movable fixtures. "
            "Run scripts/attach_fixture_layouts.py on this data_root"
        )


def snapshot_initializers(env: Any) -> list:
    """Call right after the env is created: the history-free state of the articulation sampler list."""
    return list(_inner(env).object_property_initializers)


def recover_fixture_layout(
    env: Any, snapshot: list, seed: int, start_state: np.ndarray, max_history: int = 200
) -> tuple[dict[str, Any], int]:
    """Layout of the rollout whose recorded first state is `start_state`, and the reset history that reproduced it.

    Raises RuntimeError if no history up to `max_history` reproduces the start bit for bit.
    """
    inner = _inner(env)
    target = np.asarray(start_state, dtype=np.float64)
    for history in range(max_history + 1):
        inner.object_property_initializers[:] = snapshot
        for _ in range(history):
            env.reset()
        env.seed(int(seed))
        env.reset()
        inner = _inner(env)
        state = inner.sim.get_state().flatten()
        if state.shape == target.shape and np.array_equal(state, target):
            layout = fixture_layout(env)
            inner.object_property_initializers[:] = snapshot
            return layout, history
    inner.object_property_initializers[:] = snapshot
    raise RuntimeError(
        f"seed {seed}: no reset history up to {max_history} reproduces the recorded start state"
    )
