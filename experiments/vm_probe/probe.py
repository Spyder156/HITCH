"""Video-model probe: can a pretrained video model predict how a poked box moves?

  prepare <run_dir> : render the start image, simulate ground truth for every poke, write jobs JSON
  analyze <run_dir> : track the box in each generated video, compare with ground truth

Units: meters, N*s, radians (degrees only in printed/JSON summaries). World frame W: z up.
Image poke encoding (model input, see poke_to_image):
  pixel  = projection of a point on the box TOP face, 1.5 cm inside the pushed edge, above the
           contact point (ASSUMPTION: the model needs the blob ON the object it should push)
  angle  = image-plane direction of the world push direction at that point (0 = right, 90 = up)
  force  = impulse / J_PER_UNIT_FORCE (ASSUMPTION: linear map; its scale is unknown, so the
           analysis fits one global scale instead of trusting it)
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import imageio  # noqa: E402
import imageio.v3  # noqa: E402
import numpy as np  # noqa: E402

from experiments.vm_probe.scene import CameraSpec, Scene  # noqa: E402
from experiments.vm_probe.tracker import PLATE_AREA_TRUE, track, unwrap_mod90  # noqa: E402
from experiments.vm_probe.truth import Poke, simulate_poke  # noqa: E402
from hitch.objects import BoxSpec  # noqa: E402

FPS, NF = 8, 49                 # Force Prompting output: 49 frames at 8 fps
J_PER_UNIT_FORCE = 0.75         # N*s mapped to force = 1.0
S = 1 / np.sqrt(2)
POKES = [
    Poke("P01_px_center_J0.25", (-0.05, 0.0, 0.0), (1, 0), 0.25),
    Poke("P02_px_center_J0.40", (-0.05, 0.0, 0.0), (1, 0), 0.40),
    Poke("P03_px_center_J0.55", (-0.05, 0.0, 0.0), (1, 0), 0.55),
    Poke("P04_mx_center_J0.40", (0.05, 0.0, 0.0), (-1, 0), 0.40),
    Poke("P05_py_center_J0.40", (0.0, -0.05, 0.0), (0, 1), 0.40),
    Poke("P06_my_center_J0.40", (0.0, 0.05, 0.0), (0, -1), 0.40),
    Poke("P07_px_offy+2_J0.30", (-0.05, 0.02, 0.0), (1, 0), 0.30),
    Poke("P08_px_offy-2_J0.30", (-0.05, -0.02, 0.0), (1, 0), 0.30),
    Poke("P09_py_offx+2_J0.30", (0.02, -0.05, 0.0), (0, 1), 0.30),
    Poke("P10_diag_corner_J0.40", (-0.05, -0.05, 0.0), (S, S), 0.40),  # line passes the COM
]
PROMPT = ("A small blue box with a yellow top sits on a wooden table. The box is pushed and slides "
          "across the smooth wooden tabletop, then comes to rest. The camera is static and looks down "
          "at the table from above at an angle. Soft indoor lighting, realistic, high detail.")
EXTRA_SEEDS = {"P02_px_center_J0.40": [7], "P07_px_offy+2_J0.30": [7]}
NO_FORCE_CONTROL = ["P02_px_center_J0.40"]


def poke_to_image(cam: CameraSpec, box: BoxSpec, poke: Poke, plate_z: float):
    """returns: (u, v) top-left pixel, angle_deg (image, 0 = right, 90 = up), force in [0, 1]."""
    d = np.array([poke.dir_W[0], poke.dir_W[1], 0.0])
    d /= np.linalg.norm(d)
    p = np.array(poke.point_O, float)          # box starts at the origin, yaw 0 -> O == W (xy)
    p_top = np.array([p[0], p[1], plate_z]) + 0.015 * d
    uv0 = cam.project(p_top)
    uv1 = cam.project(p_top + 0.03 * d)
    ang = np.degrees(np.arctan2(-(uv1[1] - uv0[1]), uv1[0] - uv0[0])) % 360.0
    return uv0, float(ang), float(poke.impulse / J_PER_UNIT_FORCE)


def prepare(run_dir: str):
    run = pathlib.Path(run_dir)
    (run / "truth").mkdir(parents=True, exist_ok=True)
    box, cam = BoxSpec(), CameraSpec()
    sc = Scene(box, cam)
    plate_z = sc.top_plate_z
    for _ in range(300):
        import mujoco
        mujoco.mj_step(sc.m, sc.d)
    start_png = run / "start.png"
    imageio.imwrite(start_png, sc.render())
    jobs, truth = [], {}
    for pk in POKES:
        tr = simulate_poke(box, cam, pk, duration_s=(NF - 1) / FPS, fps=FPS)
        assert len(tr.frames) == NF, len(tr.frames)
        imageio.mimsave(run / "truth" / f"{pk.name}.mp4", tr.frames, fps=FPS)
        np.save(run / "truth" / f"{pk.name}.npy", np.stack(tr.frames))
        uv, ang, f = poke_to_image(cam, box, pk, plate_z)
        truth[pk.name] = {"poke": pk.__dict__, "uv": uv.tolist(), "angle_deg": ang, "force": f,
                          "final_xy_W": tr.final_xy_W.tolist(), "final_yaw": tr.final_yaw,
                          "xy_W": tr.xy_W.tolist(), "yaw": tr.yaw.tolist()}
        base = {"image": str(start_png), "poke_uv": uv.tolist(), "angle_deg": ang, "force": f,
                "prompt": PROMPT, "controlnet_weight": 1.0}
        jobs.append({"name": f"{pk.name}__s42", "seed": 42, **base})
        for s in EXTRA_SEEDS.get(pk.name, []):
            jobs.append({"name": f"{pk.name}__s{s}", "seed": s, **base})
        if pk.name in NO_FORCE_CONTROL:
            jobs.append({"name": f"{pk.name}__s42__noforce", "seed": 42,
                         **{**base, "controlnet_weight": 0.0}})
        print(f"{pk.name}: uv={np.round(uv, 1)} angle={ang:.1f} force={f:.3f} | truth final "
              f"xy={np.round(tr.final_xy_W, 4)} yaw={np.degrees(tr.final_yaw):.1f} deg")
    (run / "truth.json").write_text(json.dumps(truth, indent=1))
    (run / "jobs.json").write_text(json.dumps({"out_dir": str(run / "fp"), "steps": 50,
                                               "jobs": jobs}, indent=1))
    print(f"{len(jobs)} jobs -> {run / 'jobs.json'}")


def track_video(frames: np.ndarray, cam: CameraSpec, plate_z: float):
    res = [track(f, cam, plate_z) for f in frames]
    ok = np.array([r.ok for r in res])
    area = np.array([r.area_m2 / PLATE_AREA_TRUE if r.ok else 0.0 for r in res])
    xy = np.array([r.xy_W if r.ok else [np.nan, np.nan] for r in res])
    yaw = np.full(len(res), np.nan)
    if ok.all():
        yaw = unwrap_mod90([r.yaw_mod90 for r in res])
    return xy, yaw, ok, area


def analyze(run_dir: str, sub: str = "fp", jobs_file: str = "jobs.json", cam_wh: str = "720x480"):
    """Track the box in <run_dir>/<sub>/<job>.npy and compare with ground truth.
    Metrics are unit-free where the model's force/velocity scale is unknown:
      dir_err_deg      angle between true and model COM displacement (only if model moved > 5 mm)
      yaw sign         does the model turn the box the same way (only if |true turn| > 5 deg)
      rank / scale     Spearman of distances; one global scale a* = argmin sum (a*d_model - d_true)^2
    Final pose = median of the last 5 frames, start = frame 0 (both from the tracker)."""
    run = pathlib.Path(run_dir)
    w, h = (int(x) for x in cam_wh.split("x"))
    box, cam = BoxSpec(), CameraSpec(width=w, height=h)  # same pose + fovy, image size per model
    plate_z = Scene(box, cam).top_plate_z
    truth = json.loads((run / "truth.json").read_text())
    jobs = json.loads((run / jobs_file).read_text())["jobs"]
    rows = []
    for j in jobs:
        vid = run / sub / f"{j['name']}.npy"
        if not vid.exists():
            vid = vid.with_suffix(".mp4")
        pk = j["name"].split("__")[0]
        if not vid.exists() or pk not in truth:
            continue
        t = truth[pk]
        frames = np.load(vid) if vid.suffix == ".npy" else imageio.v3.imread(vid)
        assert frames.shape[1:3] == (h, w), (vid, frames.shape)
        xy, yaw, ok, area = track_video(frames, cam, plate_z)
        d_true = np.array(t["final_xy_W"]) - np.array(t["xy_W"])[0]
        dyaw_true = t["final_yaw"] - t["yaw"][0]
        tail = slice(-5, None)
        d_model = np.nanmedian(xy[tail], axis=0) - xy[0]
        dyaw_model = float(np.median(yaw[tail]) - yaw[0]) if ok.all() else float("nan")
        n_t, n_m = np.linalg.norm(d_true), np.linalg.norm(d_model)
        cosang = float(d_true @ d_model / (n_t * n_m)) if n_m > 5e-3 else float("nan")
        rows.append({
            "job": j["name"], "poke": pk, "control_weight": j.get("controlnet_weight", 1.0),
            "seed": j.get("seed", 42), "track_ok_frac": float(ok.mean()),
            "area_ratio_min": float(area.min()), "area_ratio_max": float(area.max()),
            "start_err_mm": float(1000 * np.linalg.norm(xy[0])),
            "true_dxy_m": d_true.tolist(), "model_dxy_m": d_model.tolist(),
            "true_dist_m": float(n_t), "model_dist_m": float(n_m),
            "dir_err_deg": float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
            "true_dyaw_deg": float(np.degrees(dyaw_true)),
            "model_dyaw_deg": float(np.degrees(dyaw_model)),
        })
    (run / f"metrics_{sub}.json").write_text(json.dumps(rows, indent=1))
    print(f"== {sub}: {len(rows)} videos")
    print(f"{'job':34s} {'trk':>4s} {'area':>9s} {'true cm':>7s} {'model cm':>8s} {'dir err':>7s} "
          f"{'true yaw':>8s} {'model yaw':>9s}")
    for r in rows:
        print(f"{r['job']:34s} {r['track_ok_frac']:4.2f} {r['area_ratio_min']:4.2f}-"
              f"{r['area_ratio_max']:4.2f} {100 * r['true_dist_m']:7.1f} {100 * r['model_dist_m']:8.1f} "
              f"{r['dir_err_deg']:7.1f} {r['true_dyaw_deg']:8.1f} {r['model_dyaw_deg']:9.1f}")
    main = [r for r in rows if r["seed"] == 42 and r["control_weight"] > 0]
    if not main:
        return
    moved = [r for r in main if r["model_dist_m"] > 5e-3]
    print(f"-- main runs (seed 42, signal on): {len(main)}")
    print(f"   box moved > 5 mm: {len(moved)}/{len(main)}")
    if moved:
        de = np.array([r["dir_err_deg"] for r in moved])
        print(f"   direction error, moved runs: median {np.median(de):.1f} deg, max {de.max():.1f} deg")
    turn = [r for r in main if abs(r["true_dyaw_deg"]) > 5]
    if turn:
        agree = sum(np.sign(r["model_dyaw_deg"]) == np.sign(r["true_dyaw_deg"])
                    and abs(r["model_dyaw_deg"]) > 2 for r in turn)
        print(f"   turns the right way (|model| > 2 deg): {agree}/{len(turn)}")
    dt = np.array([r["true_dist_m"] for r in main])
    dm = np.array([r["model_dist_m"] for r in main])
    if len(main) >= 3 and dm.std() > 0:
        rk = lambda a: np.argsort(np.argsort(a))
        rho = np.corrcoef(rk(dt), rk(dm))[0, 1]
        a = float(dm @ dt / (dm @ dm)) if dm @ dm > 0 else float("nan")
        rel = np.abs(a * dm - dt) / dt
        print(f"   distance rank corr (Spearman): {rho:.2f}; best scale {a:.2f}; rel. error after "
              f"scale: median {np.median(rel):.2f}")
    ctl = [r for r in rows if r["control_weight"] == 0]
    for r in ctl:
        print(f"   control without signal ({r['job']}): moved {100 * r['model_dist_m']:.1f} cm")
    for pk in {r["poke"] for r in rows if r["seed"] != 42}:
        same = [r for r in rows if r["poke"] == pk and r["control_weight"] > 0]
        print(f"   seed spread {pk}: " + ", ".join(
            f"s{r['seed']}={100 * r['model_dist_m']:.1f}cm/{r['model_dyaw_deg']:.0f}deg" for r in same))


# ---------------------------------------------------------------------------------------------
# KineMask inputs: an initial-velocity mask (first frame only is used by their pipeline).
# Encoding measured from 30 of their training videos (235 object-frames, see README):
#   background RGB ~ (124, 126, 123) = zero velocity
#   G - 126 ~ +K * (rightward image velocity)          corr 0.91, R^2 0.83   (solid)
#   B - 123 ~ +K * (velocity toward the camera)        corr 0.45, R^2 0.19   ASSUMPTION (weak)
#   R unused for sliding objects (constant within +-2)
# Our camera sits on the -y side looking +y, so image-right = world +x and toward-camera = world -y.
# K maps m/s to color levels; the true scale vs their Blender units is unknown, so (like Force
# Prompting's force) only direction and relative size are meaningful. K = 90 puts our speeds
# (0.5-1.1 m/s) at offsets 45-100, inside the 54-105 range of their own examples.
KM_BG = np.array([124.0, 126.0, 123.0])
KM_K = 90.0


def km_mask_frame(seg_box: np.ndarray, v0_W: np.ndarray) -> np.ndarray:
    # seg_box: (H, W) bool box pixels; v0_W: (2,) initial COM velocity, world, m/s.
    img = np.tile(KM_BG, seg_box.shape + (1,))
    col = KM_BG + np.array([0.0, KM_K * v0_W[0], KM_K * (-v0_W[1])])
    img[seg_box] = col
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def prepare_km(run_dir: str):
    import mujoco
    run = pathlib.Path(run_dir)
    (run / "km_masks").mkdir(exist_ok=True)
    box, cam = BoxSpec(), CameraSpec()
    sc = Scene(box, cam)
    for _ in range(300):
        mujoco.mj_step(sc.m, sc.d)
    sc.renderer.enable_segmentation_rendering()
    sc.renderer.update_scene(sc.d, camera="probe_cam")
    seg = sc.renderer.render()  # (H, W, 2): [object id, object type]
    sc.renderer.disable_segmentation_rendering()
    gids = {mujoco.mj_name2id(sc.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("object_geom", "top_plate")}
    box_px = np.isin(seg[..., 0], list(gids)) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    jobs = []
    for pk in POKES:
        d = np.array(pk.dir_W, float)
        d /= np.linalg.norm(d)
        v0 = (pk.impulse / box.mass_kg) * d  # linear momentum J = m v0, whatever the contact point
        frame = km_mask_frame(box_px, v0)
        mp4 = run / "km_masks" / f"{pk.name}.mp4"
        imageio.mimsave(mp4, [frame] * NF, fps=FPS, quality=10, macro_block_size=1)
        base = {"image": str(run / "start.png"), "mask": str(mp4), "prompt": PROMPT}
        jobs.append({"name": f"{pk.name}__s42", "seed": 42, "controlnet_weight": 0.5, **base})
        for s in EXTRA_SEEDS.get(pk.name, []):
            jobs.append({"name": f"{pk.name}__s{s}", "seed": s, "controlnet_weight": 0.5, **base})
        if pk.name in NO_FORCE_CONTROL:
            jobs.append({"name": f"{pk.name}__s42__noforce", "seed": 42, "controlnet_weight": 0.0,
                         **base})
        print(f"{pk.name}: v0_W={np.round(v0, 3)} -> box color {frame[box_px][0]}")
    print(f"box mask pixels: {int(box_px.sum())}")
    (run / "km_jobs.json").write_text(json.dumps({"out_dir": str(run / "km"), "steps": 50,
                                                  "jobs": jobs}, indent=1))
    print(f"{len(jobs)} KineMask jobs -> {run / 'km_jobs.json'}")


# ---------------------------------------------------------------------------------------------
# PhyCo inputs (CVPR'26, Cosmos-Predict2-2B + force ControlNet branch). Conventions from its code:
#   image: landscape 16:9 -> 768x432 (VIDEO_RES_SIZE_INFO["480"]); we render natively at 768x432
#   masks: pickle list [{"segmentation_mask_rle": {"data": {"counts", "size": [h, w]},
#          "mask_shape": [h, w]}}], uncompressed COCO RLE (column-major runs, zeros first)
#   dir_angle: degrees, atan2(dv, du) in PIXELS with v pointing DOWN (315 = up-right)
#   force: force_magnitude normalised by [force_magnitude_min, force_magnitude_max] = [0, 1]
#   The force is a uniform blob over the object: the contact point (off-center pokes) is NOT encoded.
PHYCO_CAM = CameraSpec(width=768, height=432)


def mask_to_uncompressed_rle(mask: np.ndarray) -> dict:
    flat = mask.astype(bool).T.ravel()  # column-major, like pycocotools / their rle_to_mask
    counts, prev, run = [], False, 0
    for v in flat:
        if v == prev:
            run += 1
        else:
            counts.append(run)
            prev, run = v, 1
    counts.append(run)
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def rle_to_mask(rle: dict) -> np.ndarray:  # copied from their examples/physprop_kubric_video2world.py
    h, w = rle["size"]
    m = np.empty(h * w, dtype=bool)
    idx, parity = 0, False
    for count in rle["counts"]:
        m[idx: idx + count] = parity
        idx += count
        parity ^= True
    return m.reshape(w, h).transpose()


def prepare_phyco(run_dir: str):
    import pickle

    import mujoco
    run = pathlib.Path(run_dir)
    out = run / "phyco_in"
    out.mkdir(exist_ok=True)
    box, cam = BoxSpec(), PHYCO_CAM
    sc = Scene(box, cam)
    for _ in range(300):
        mujoco.mj_step(sc.m, sc.d)
    img_png = out / "start_768x432.png"
    imageio.imwrite(img_png, sc.render())
    sc.renderer.enable_segmentation_rendering()
    sc.renderer.update_scene(sc.d, camera="probe_cam")
    seg = sc.renderer.render()
    sc.renderer.disable_segmentation_rendering()
    gids = {mujoco.mj_name2id(sc.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("object_geom", "top_plate")}
    box_px = np.isin(seg[..., 0], list(gids)) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    entries = []
    for i, m in enumerate([~box_px, box_px]):  # segment 0 = table (background), 1 = box
        rle = mask_to_uncompressed_rle(m)
        assert np.array_equal(rle_to_mask(rle), m), "RLE round trip failed"
        entries.append({"phrase": f"segment_{i}", "area": int(m.sum()),
                        "segmentation_mask_rle": {"data": rle, "mask_shape": rle["size"]}})
    pkl = out / "start_768x432_masks.pkl"
    with open(pkl, "wb") as f:
        pickle.dump(entries, f)
    plate_z = sc.top_plate_z
    center = np.array([0.0, 0.0, plate_z])
    items = []
    for k, pk in enumerate(POKES):
        d = np.array([pk.dir_W[0], pk.dir_W[1], 0.0])
        d /= np.linalg.norm(d)
        uv0, uv1 = cam.project(center), cam.project(center + 0.03 * d)
        ang = float(np.degrees(np.arctan2(uv1[1] - uv0[1], uv1[0] - uv0[0])) % 360.0)  # v down
        f = float(pk.impulse / J_PER_UNIT_FORCE)
        items.append({"id": k, "input_video": str(img_png), "prompt": PROMPT,
                      "segmentation_pkl": str(pkl), "needed_segmentation_ids": [0, 1],
                      "fg_seg_ids": [1], "bg_seg_id": 0, "fg_object_types": ["rigid"],
                      "output_video": f"{pk.name}.mp4", "force_magnitude": f,
                      "force_magnitude_max": 1.0, "force_magnitude_min": 0.0,
                      "props_of_interest": ["force"], "dir_angle": ang,
                      "use_text_encoder": True, "is_kubric_generated": False})
        print(f"{pk.name}: dir_angle={ang:.1f} (v down) force={f:.3f}")
    (out / "phyco_batch.json").write_text(json.dumps(items, indent=1))
    print(f"box px {int(box_px.sum())}; {len(items)} items -> {out / 'phyco_batch.json'}")


if __name__ == "__main__":
    {"prepare": prepare, "prepare_km": prepare_km, "prepare_phyco": prepare_phyco,
     "analyze": analyze}[sys.argv[1]](*sys.argv[2:])
