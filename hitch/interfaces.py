"""What each side must answer (SPEC.md section 2). Only hitch.ir types cross these boundaries."""

from __future__ import annotations

from abc import ABC, abstractmethod

from hitch.ir import Feedback, Interaction, ObjectState, Prediction


class PhysicsModel(ABC):
    """#1. Knows how objects respond to touches. Never sees a robot, joints or the goal."""

    @abstractmethod
    def predict(self, state: ObjectState, interaction: Interaction, horizon_s: float) -> Prediction:
        """Forces act for interaction.duration_s, then the object coasts until horizon_s."""

    def update(self, state_before: ObjectState, interaction: Interaction, feedback: Feedback,
               state_after: ObjectState) -> None:
        """What really happened. Default: ignore (online correction is a later item)."""


class RobotCalibration(ABC):
    """#2. Knows what this body can do to an object. Never sees the goal or the physics model."""

    @abstractmethod
    def menu(self, state: ObjectState) -> list[Interaction]:
        """Every interaction this body can make on the object right now."""

    @abstractmethod
    def reach(self, interaction: Interaction, state: ObjectState) -> bool:
        """Get into contact for this interaction without moving the object. False = failed."""

    @abstractmethod
    def apply(self, interaction: Interaction, state: ObjectState) -> Feedback:
        """Push for interaction.duration_s, then let go. state = object state at contact."""


class Observer(ABC):
    """Camera / tracker stand-in. Also owns the clock (in sim, waiting = stepping)."""

    @abstractmethod
    def observe(self) -> ObjectState: ...

    @abstractmethod
    def wait(self, seconds: float) -> None: ...
