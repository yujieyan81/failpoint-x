"""Detect MuJoCo 2.3.0 contact glitches in LIBERO-X scenes (FailPoint-X validity rule, 2026-10-16 amendment).

In the study scenes a thin book box lying flat on the table box hits a degenerate case of MuJoCo 2.3.0's box-box
collider: a static scene suddenly gets a contact with ~1 m spurious penetration, objects are launched (7-400 m/s), or
the acceleration blows up and MuJoCo silently calls mj_resetData (time jumps back, robot to its zero pose). Fixed in
MuJoCo >= 3.1; LIBERO-X pins 2.3.0, so episodes are checked instead:

  * after every physics substep: a new MuJoCo instability warning (BADQACC / BADQVEL / BADQPOS), simulated time going
    backwards (auto-reset), a contact involving a free (movable) object deeper than `penetration_limit`, or a free
    object translating faster than `speed_limit` (checked per substep: a launch can peak and decay inside one
    control interval).

Calibration (2026-10-16, 58 recorded pi0.5 rollouts replayed + 30 hold-still starts): normal manipulation reaches
1.6 cm penetration (p99 1.5 cm) and about 2 m/s; every glitch showed 1.3-1.85 m penetration and 7-400 m/s. Limits:
0.2 m and 6 m/s (a free fall reaches 6 m/s only after 1.8 m, more than table height plus a lifted object). Scope:
these catch the catastrophic box-box events; slower glitches with no warning, angular-only explosions and motion of
jointed fixtures (drawers, doors) are not covered. Only mujoco and numpy are needed, so the same
file serves the rollout generator and the collector.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

SPEED_LIMIT = 6.0  # m/s, free-object linear speed
PENETRATION_LIMIT = 0.2  # m, contact depth involving a free object
_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQPOS,
)


class PhysicsGuard:
    """Attach to a LIBERO/robosuite env after every env.reset() (a hard reset rebuilds the sim)."""

    def __init__(
        self, env: Any, speed_limit: float = SPEED_LIMIT, penetration_limit: float = PENETRATION_LIMIT
    ):
        self.env = env
        self.speed_limit = float(speed_limit)
        self.penetration_limit = float(penetration_limit)
        self.reason: str | None = None
        self.max_penetration = 0.0
        self.max_speed = 0.0
        self._sim = None

    # ----- attach / detach -----
    def attach(self) -> "PhysicsGuard":
        inner = getattr(self.env, "env", self.env)
        sim = inner.sim
        if self._sim is sim:
            return self
        self.detach()
        self._sim = sim
        self.model, self.data = sim.model._model, sim.data._data
        m = self.model
        free_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self._free_dofs = np.array([m.jnt_dofadr[j] for j in free_joints], dtype=int)
        self._lin = (
            (self._free_dofs[:, None] + np.arange(3)[None, :]) if len(free_joints) else None
        )  # translational dofs
        self._free_names = [m.body(m.jnt_bodyid[j]).name for j in free_joints]
        free_roots = {int(m.body_rootid[m.jnt_bodyid[j]]) for j in free_joints}
        self._geom_free = np.array(
            [int(m.body_rootid[m.geom_bodyid[g]]) in free_roots for g in range(m.ngeom)]
        )
        self._warn = [int(self.data.warning[w].number) for w in _WARNINGS]
        self._time = float(self.data.time)
        original = sim.step

        def step(*args, **kwargs):
            out = original(*args, **kwargs)
            self._after_substep()
            return out

        self._original_step = original
        sim.step = step  # instance attribute shadows MjSim.step; robosuite calls self.sim.step() per substep
        return self

    def detach(self) -> None:
        if self._sim is not None and getattr(self, "_original_step", None) is not None:
            try:
                del self._sim.step
            except AttributeError:
                pass
        self._sim = None

    def reset_status(self) -> None:
        """Clear the verdict (e.g. after a canonical restore) and resynchronise counters."""
        self.reason, self.max_penetration, self.max_speed = None, 0.0, 0.0
        if self._sim is not None:
            self._warn = [int(self.data.warning[w].number) for w in _WARNINGS]
            self._time = float(self.data.time)

    # ----- checks -----
    def _flag(self, why: str) -> None:
        if self.reason is None:
            self.reason = why

    def _after_substep(self) -> None:
        d = self.data
        for i, w in enumerate(_WARNINGS):
            n = int(d.warning[w].number)
            if n > self._warn[i]:
                self._flag(f"mujoco_warning:{mujoco.mjtWarning(w).name} t={d.time:.3f}")
            self._warn[i] = n
        if d.time < self._time - 1e-9:
            self._flag(f"auto_reset t={self._time:.3f}->{d.time:.3f}")
        self._time = float(d.time)
        if self._lin is not None:
            speeds = np.linalg.norm(d.qvel[self._lin], axis=1)
            k = int(np.argmax(speeds))
            self.max_speed = max(self.max_speed, float(speeds[k]))
            if speeds[k] > self.speed_limit:
                self._flag(f"speed {speeds[k]:.1f}m/s {self._free_names[k]} t={d.time:.3f}")
        if d.ncon:
            dist = np.asarray(d.contact.dist)[: d.ncon]
            g1 = np.asarray(d.contact.geom1)[: d.ncon]
            g2 = np.asarray(d.contact.geom2)[: d.ncon]
            involved = self._geom_free[g1] | self._geom_free[g2]
            if involved.any():
                deepest = float(-dist[involved].min())
                self.max_penetration = max(self.max_penetration, deepest)
                if deepest > self.penetration_limit:
                    k = int(np.flatnonzero(involved)[np.argmin(dist[involved])])
                    m = self.model
                    pair = f"{m.body(m.geom_bodyid[g1[k]]).name}<->{m.body(m.geom_bodyid[g2[k]]).name}"
                    self._flag(f"penetration {deepest:.3f}m {pair} t={d.time:.3f}")

    def check_step(self) -> str | None:
        """Call after each env.step(); returns the first glitch reason (sticky) or None. All checks run per substep."""
        return self.reason

    def summary(self) -> dict[str, Any]:
        return {
            "physics_glitch": self.reason,
            "max_penetration_m": round(self.max_penetration, 5),
            "max_object_speed_mps": round(self.max_speed, 3),
        }


def settle_check(
    env: Any, seconds: float = 2.0, control_hz: int = 20, gripper: float = -1.0
) -> dict[str, Any]:
    """Start-validity pre-check: from the current (just reset) state, hold still for `seconds` and report the guard
    verdict. The caller re-seeds and resets afterwards to start the real episode from the same placement."""
    guard = PhysicsGuard(env).attach()
    hold = [0.0] * 6 + [gripper]
    try:
        for _ in range(int(round(seconds * control_hz))):
            env.step(hold)
            if guard.check_step():
                break
        return guard.summary()
    finally:
        guard.detach()
