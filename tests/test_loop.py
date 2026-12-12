"""#3 HITCH loop end to end (MuJoCo physics + single-motor slider), plus the separation rule."""

import ast
import pathlib

import numpy as np

from hitch.loop import PlanarGoal, run_task
from hitch.objects import BoxSpec
from hitch.physics_mujoco import MujocoPhysics
from hitch.robots.slider import SliderCalibration, SliderSpec
from hitch.world import SimWorld

ROOT = pathlib.Path(__file__).resolve().parents[1] / "hitch"


def _run(rail_y, goal):
    truth, rs = BoxSpec(), SliderSpec(rail_y=rail_y)
    w = SimWorld(truth, rs.body_mjcf(), rs.actuator_mjcf())
    r = SliderCalibration(w, rs, truth.half_extents)
    w.wait(0.5)
    return run_task(MujocoPhysics(BoxSpec()), r, w, goal)


def test_push_to_goal_succeeds():
    res = _run(0.0, PlanarGoal((0.30, 0.0), 0.0))
    assert res.success, res.reason
    assert 1 <= len(res.steps) <= 5
    assert abs(res.final.pos_W[0] - 0.30) < 0.01 and abs(res.final.yaw()) < 1e-3
    for s in res.steps:
        assert s.cost_actual < s.cost_before  # every executed step made real progress


def test_goal_behind_is_refused_without_touching():
    res = _run(0.0, PlanarGoal((-0.20, 0.0), 0.0))
    assert not res.success and "no option makes progress" in res.reason
    assert res.steps == []
    assert np.linalg.norm(res.final.pos_W - res.start.pos_W) < 1e-6


def test_already_at_goal_does_nothing():
    res = _run(0.0, PlanarGoal((0.0, 0.0), 0.0))
    assert res.success and res.steps == []


def _imports(path):
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
    return out


def test_separation_rule():
    # physics never sees robots/loop; robots never see physics/loop; loop sees only ir + interfaces
    phys = _imports(ROOT / "physics_mujoco.py")
    assert not any(m.startswith(("hitch.robots", "hitch.loop", "hitch.world")) for m in phys)
    rob = _imports(ROOT / "robots" / "slider.py")
    assert not any(m.startswith(("hitch.physics", "hitch.loop")) for m in rob)
    loop = {m for m in _imports(ROOT / "loop.py") if m.startswith("hitch")}
    assert loop <= {"hitch.ir", "hitch.interfaces"}
