"""Evaluate a touch-conditioned video model on held-out simulated pokes (ground truth from MuJoCo).

  prepare <data_dir> <out_dir> <n_test> <n_ood> : conditioning frames + fp_runner job JSONs
  analyze <data_dir> <out_dir> <sub>            : track the box in <out_dir>/<sub>/*.npy vs truth

Clip timing (authors' loader): model clip frame k = video frame 10 + k, k = 0..48. So the
conditioning image is video frame 10 and the truth for the clip's last frame is video frame 58.
Each clip has its own camera (jittered), stored in its JSON; tracking uses that camera.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402

from experiments.touch_model.gen_pokes import PROMPT  # noqa: E402
from experiments.vm_probe.scene import CameraSpec  # noqa: E402
from experiments.vm_probe.tracker import track, unwrap_mod90  # noqa: E402

FRAME0, FRAME_END = 10, 58


def _clips(data_dir: pathlib.Path, split: str, n: int):
    metas = sorted((data_dir / split / "videos").glob("*.json"))[: int(n)]
    return [(split, m.stem, json.loads(m.read_text())) for m in metas]


def prepare(data_dir, out_dir, n_test, n_ood):
    data, out = pathlib.Path(data_dir), pathlib.Path(out_dir)
    (out / "cond").mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, name, m in _clips(data, "test", n_test) + _clips(data, "test_ood", n_ood):
        v = iio.imread(data / split / "videos" / f"{name}.mp4")
        png = out / "cond" / f"{name}.png"
        iio.imwrite(png, v[FRAME0])
        jobs.append({"name": name, "split": split, "image": str(png), "poke_uv": m["uv"],
                     "angle_deg": m["angle_deg"], "force": m["force"], "prompt": PROMPT,
                     "seed": 42, "controlnet_weight": 1.0})
    (out / "eval_jobs.json").write_text(json.dumps({"out_dir": "", "steps": 50, "jobs": jobs}, indent=1))
    print(f"{len(jobs)} eval jobs -> {out / 'eval_jobs.json'}")


def _cam(m):
    return CameraSpec(**m["cam"])


def analyze(data_dir, out_dir, sub, jobs_file="eval_jobs.json"):
    data, out = pathlib.Path(data_dir), pathlib.Path(out_dir)
    jobs = json.loads((out / jobs_file).read_text())["jobs"]
    rows = []
    for j in jobs:
        f = out / sub / f"{j['name']}.npy"
        if not f.exists():
            f = f.with_suffix(".mp4")  # small lossy copy; the yellow-plate tracker is robust to it
        if not f.exists():
            continue
        m = json.loads((data / j["split"] / "videos" / f"{j['name']}.json").read_text())
        cam, P = _cam(m), np.array(m["poses"])
        frames = np.load(f) if f.suffix == ".npy" else iio.imread(f)
        res = [track(fr, cam, m["plate_z"]) for fr in frames]
        ok = np.array([r.ok for r in res])
        xy = np.array([r.xy_W if r.ok else [np.nan, np.nan] for r in res])
        d_true = P[FRAME_END, :2] - P[FRAME0, :2]
        yaw_true = np.degrees(P[FRAME_END, 2] - P[FRAME0, 2])
        d_model = np.nanmedian(xy[-3:], axis=0) - xy[0]
        yaw_model = float("nan")
        if ok.all():
            yw = unwrap_mod90([r.yaw_mod90 for r in res])
            yaw_model = float(np.degrees(np.median(yw[-3:]) - yw[0]))
        nt, nm = float(np.linalg.norm(d_true)), float(np.linalg.norm(d_model))
        cos = float(d_true @ d_model / (nt * nm)) if nt > 5e-3 and nm > 5e-3 else float("nan")
        rows.append({"name": j["name"], "split": j["split"], "force": j["force"],
                     "track_ok": float(ok.mean()), "true_dist": nt, "model_dist": nm,
                     "dir_err": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))),
                     "true_yaw": yaw_true, "model_yaw": yaw_model,
                     "end_err": float(np.linalg.norm(d_model - d_true))})
    (out / f"metrics_{sub}.json").write_text(json.dumps(rows, indent=1))
    for split in ("test", "test_ood", "test_shapes"):
        R = [r for r in rows if r["split"] == split]
        if not R:
            continue
        mv = [r for r in R if r["true_dist"] > 5e-3]
        still = [r for r in R if r["true_dist"] <= 5e-3]
        moved_ok = sum(r["model_dist"] > 5e-3 for r in mv)
        de = np.array([r["dir_err"] for r in mv if not np.isnan(r["dir_err"])])
        ee = np.array([r["end_err"] for r in mv])
        dt, dm = np.array([r["true_dist"] for r in mv]), np.array([r["model_dist"] for r in mv])
        rk = lambda a: np.argsort(np.argsort(a))  # noqa: E731
        rho = float(np.corrcoef(rk(dt), rk(dm))[0, 1]) if len(mv) > 2 and dm.std() > 0 else float("nan")
        turn = [r for r in mv if abs(r["true_yaw"]) > 5 and not np.isnan(r["model_yaw"])]
        sign = sum(np.sign(r["true_yaw"]) == np.sign(r["model_yaw"]) and abs(r["model_yaw"]) > 2
                   for r in turn)
        yerr = np.array([abs(r["model_yaw"] - r["true_yaw"]) for r in mv if not np.isnan(r["model_yaw"])])
        print(f"== {sub} / {split}: {len(R)} clips ({len(mv)} pushed, {len(still)} no-push)")
        print(f"   moves when pushed: {moved_ok}/{len(mv)} | no-push clips that stayed still: "
              f"{sum(r['model_dist'] <= 5e-3 for r in still)}/{len(still)}")
        if len(de):
            print(f"   direction error median {np.median(de):.1f} deg | end-position error median "
                  f"{100 * np.median(ee):.1f} cm (true push median {100 * np.median(dt):.1f} cm)")
        print(f"   distance rank corr {rho:.2f} | distance ratio model/true median "
              f"{np.median(dm / dt):.2f}")
        print(f"   turn: right sign {sign}/{len(turn)} (|true| > 5 deg) | yaw error median "
              f"{np.median(yerr) if len(yerr) else float('nan'):.1f} deg")


if __name__ == "__main__":
    {"prepare": prepare, "analyze": analyze}[sys.argv[1]](*sys.argv[2:])
