"""#3 HITCH loop (SPEC section 2). Imports only the language + interfaces: never a concrete
physics model or robot."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hitch.interfaces import Observer, PhysicsModel, RobotCalibration
from hitch.ir import Interaction, ObjectState, rotation_angle_between, wrap_angle


@dataclass(frozen=True)
class PlanarGoal:
    xy_W: tuple[float, float]           # target COM position on the table, world, m
    yaw_rad: float                      # target heading of object +x, CCW from +x_W, rad
    pos_tol_m: float = 0.01
    yaw_tol_rad: float = np.deg2rad(5.0)
    yaw_weight_m_per_rad: float = 0.05  # cost = pos_err + w * |yaw_err|  (rad -> m)

    def errors(self, s: ObjectState) -> tuple[float, float]:
        pos_err = float(np.linalg.norm(s.pos_W[:2] - np.asarray(self.xy_W)))
        return pos_err, abs(wrap_angle(s.yaw() - self.yaw_rad))

    def cost(self, s: ObjectState) -> float:
        p, y = self.errors(s)
        return p + self.yaw_weight_m_per_rad * y

    def reached(self, s: ObjectState) -> bool:
        p, y = self.errors(s)
        return p <= self.pos_tol_m and y <= self.yaw_tol_rad


@dataclass
class StepRecord:
    k: int
    n_options: int
    chosen: Interaction
    state_at_contact: ObjectState
    predicted: ObjectState
    actual: ObjectState
    cost_before: float
    cost_predicted: float
    cost_actual: float
    pos_residual_m: float      # |actual - predicted| COM position, m
    rot_residual_rad: float    # geodesic angle between actual and predicted orientation, rad
    force_requested_O: np.ndarray
    force_felt_O: np.ndarray

    def to_dict(self) -> dict:
        return {
            "k": self.k, "n_options": self.n_options, "chosen": self.chosen.to_dict(),
            "state_at_contact": self.state_at_contact.to_dict(),
            "predicted": self.predicted.to_dict(), "actual": self.actual.to_dict(),
            "cost_before": self.cost_before, "cost_predicted": self.cost_predicted,
            "cost_actual": self.cost_actual, "pos_residual_m": self.pos_residual_m,
            "rot_residual_rad": self.rot_residual_rad,
            "force_requested_O": self.force_requested_O.tolist(),
            "force_felt_O": self.force_felt_O.tolist(),
        }


@dataclass
class TaskResult:
    success: bool
    reason: str
    start: ObjectState
    final: ObjectState
    steps: list[StepRecord] = field(default_factory=list)


def run_task(physics: PhysicsModel, robot: RobotCalibration, observer: Observer, goal: PlanarGoal,
             max_steps: int = 30, settle_s: float = 0.5, min_progress_m: float = 5e-4) -> TaskResult:
    # settle_s: wait after each push so every step starts and ends with the object at rest.
    # Physics predicts at horizon = duration + settle_s; ASSUMPTION: the object is at rest by then,
    # so the robot's extra brake time does not change the compared state.
    start = observer.observe()
    steps: list[StepRecord] = []

    def done(ok: bool, reason: str) -> TaskResult:
        return TaskResult(ok, reason, start, observer.observe(), steps)

    for k in range(max_steps):
        s0 = observer.observe()
        if goal.reached(s0):
            return done(True, f"goal reached after {k} steps")
        c0 = goal.cost(s0)
        options = robot.menu(s0)
        if not options:
            return done(False, "robot cannot touch the object")
        # HITCH does the inverse by search: ask physics about every option the robot offers.
        scored = sorted(
            ((goal.cost(physics.predict(s0, it, it.duration_s + settle_s).state), i, it)
             for i, it in enumerate(options)), key=lambda x: (x[0], x[1]))
        best_cost, _, best = scored[0]
        if best_cost >= c0 - min_progress_m:
            return done(False, f"no option makes progress (best predicted cost {best_cost:.4f} "
                               f">= current {c0:.4f})")
        if not robot.reach(best, s0):
            return done(False, "robot failed to reach the contact")
        s_contact = observer.observe()
        # re-predict from the state actually at contact (reach may nudge the object slightly)
        pred = physics.predict(s_contact, best, best.duration_s + settle_s)
        fb = robot.apply(best, s_contact)
        observer.wait(settle_s)
        s1 = observer.observe()
        physics.update(s_contact, best, fb, s1)
        steps.append(StepRecord(
            k=k, n_options=len(options), chosen=best, state_at_contact=s_contact,
            predicted=pred.state, actual=s1, cost_before=goal.cost(s_contact),
            cost_predicted=goal.cost(pred.state), cost_actual=goal.cost(s1),
            pos_residual_m=float(np.linalg.norm(s1.pos_W - pred.state.pos_W)),
            rot_residual_rad=rotation_angle_between(s1.quat_WO, pred.state.quat_WO),
            force_requested_O=best.touches[0].force_O.copy(),
            force_felt_O=fb.touches_felt[0].force_O.copy()))
    s = observer.observe()
    return done(goal.reached(s), f"stopped at max_steps={max_steps}")
