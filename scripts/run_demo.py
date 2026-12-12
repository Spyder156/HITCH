"""Demo: MuJoCo physics (#1) + single-motor slider (#2) + HITCH loop (#3) on 3 tasks.

Writes runs/<timestamp>/: log.json, topdown.png, <task>.mp4
Run: MUJOCO_GL=egl ~/miniconda3/envs/hitch/bin/python scripts/run_demo.py
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hitch.loop import PlanarGoal, run_task  # noqa: E402
from hitch.objects import BoxSpec  # noqa: E402
from hitch.physics_mujoco import MujocoPhysics  # noqa: E402
from hitch.robots.slider import SliderCalibration, SliderSpec  # noqa: E402
from hitch.world import SimWorld  # noqa: E402

TASKS = {
    "push_to_goal": dict(rail_y=0.0, goal=PlanarGoal((0.30, 0.0), 0.0)),
    "goal_behind": dict(rail_y=0.0, goal=PlanarGoal((-0.20, 0.0), 0.0)),
    "offset_rail": dict(rail_y=0.02, goal=PlanarGoal((0.30, 0.0), 0.0)),
}


def box_outline(xy, yaw, half=0.05):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]])
    return pts @ np.array([[c, s], [-s, c]]) + np.asarray(xy)


def main():
    out = pathlib.Path(__file__).resolve().parents[1] / "runs" / datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    log, results = {}, {}
    for name, cfg in TASKS.items():
        truth, rs = BoxSpec(), SliderSpec(rail_y=cfg["rail_y"])
        w = SimWorld(truth, rs.body_mjcf(), rs.actuator_mjcf(), record_fps=30)
        robot = SliderCalibration(w, rs, truth.half_extents)
        w.wait(0.5)
        res = run_task(MujocoPhysics(BoxSpec()), robot, w, cfg["goal"])
        results[name] = (res, cfg)
        imageio.mimsave(out / f"{name}.mp4", w.frames, fps=30)
        log[name] = {"rail_y": cfg["rail_y"], "goal": {"xy_W": cfg["goal"].xy_W,
                     "yaw_rad": cfg["goal"].yaw_rad}, "success": res.success,
                     "reason": res.reason, "start": res.start.to_dict(),
                     "final": res.final.to_dict(), "steps": [s.to_dict() for s in res.steps]}
        print(f"\n== {name} (rail_y={cfg['rail_y']}) -> success={res.success}: {res.reason}")
        for s in res.steps:
            print(f"  step {s.k}: |F| {np.linalg.norm(s.force_requested_O):.1f} N for "
                  f"{s.chosen.duration_s} s | cost {s.cost_before:.4f} -> predicted "
                  f"{s.cost_predicted:.4f}, actual {s.cost_actual:.4f} | residual "
                  f"{1000 * s.pos_residual_m:.1f} mm, {np.degrees(s.rot_residual_rad):.1f} deg | "
                  f"felt F_O {np.round(s.force_felt_O, 2)}")
    (out / "log.json").write_text(json.dumps(log, indent=1))

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2))
    for ax, (name, (res, cfg)) in zip(axes, results.items()):
        g = cfg["goal"]
        ax.plot(*box_outline(g.xy_W, g.yaw_rad).T, color="tab:green", lw=2, label="goal")
        ax.plot(*box_outline(res.start.pos_W[:2], res.start.yaw()).T, color="0.5", lw=1.5,
                label="start")
        for i, s in enumerate(res.steps):
            ax.plot(*box_outline(s.predicted.pos_W[:2], s.predicted.yaw()).T, "--",
                    color="tab:blue", lw=1, label="predicted" if i == 0 else None)
            ax.plot(*box_outline(s.actual.pos_W[:2], s.actual.yaw()).T, color="tab:red", lw=1,
                    label="actual" if i == 0 else None)
            ax.annotate(str(s.k), s.actual.pos_W[:2], color="tab:red", fontsize=8)
        ax.axhline(cfg["rail_y"], color="tab:purple", lw=0.8, ls=":", label="pusher rail")
        ax.set_title(f"{name}\n{'SUCCESS' if res.success else 'STOP'}: {res.reason[:48]}",
                     fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlabel("x_W [m]")
        ax.set_ylabel("y_W [m]")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "topdown.png", dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
