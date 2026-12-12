"""Ground-truth pushes for NEXUS-Dreamer, written in NEXUS's own .npz episode format.

Scene (MuJoCo, exact rigid-body physics with Coulomb friction mu = 0.4):
  box A (pushed) and box B (sometimes in A's path) on a table. Touch = a push force at a contact
  patch on one side face of A, for a few frames: the HITCH Touch expressed as a force, which is
  NEXUS's native external input (extra_force + extra_mask on the touched particles).

Conversion to NEXUS conventions (checked against their builder and dataset):
  - y-up: (x, y, z)_nexus = s * (x, z, -y)_mujoco   (right-handed: det = +1), s = 1 / box-A diagonal
  - time unchanged: dt = 1/24 s, T = 49 stored states (48 transitions)
  - particle mass 1: an acceleration a (m/s^2) becomes a force s * a per particle
    gravity force per object particle = (0, -9.81 s, 0); push force = (F / M) * s * N_obj / n_patch per
    patch particle, so the total push gives box A the same scaled acceleration as in MuJoCo
  - 128 particles per box (jittered grid inside the box, fixed in the body frame), 1024 floor
    particles on y = 0 with normals (0, 1, 0); object_id -1 and type 1 for floor particles
Usage: python gen_nexus.py <out_dir> <n_episodes> <seed> [--episodes_per_npz 64] [--shapes]
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

DT, T, SUB = 1.0 / 24.0, 49, 1          # NEXUS frame step, stored states
SIM_DT = 0.001
MU, G = 0.4, 9.81
N_EACH, N_ENV = 128, 1024
PATCH = 12                              # touched particles (~10% of 128, as NEXUS's local_patch)
M2N = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # mujoco -> nexus axes (y-up)


def box_particles(half, r_phys, rng):
    """128 points on a jittered grid inside the box (body frame), fixed for the episode.
    Inset from every face by r_phys = NEXUS particle radius / s, so a box resting on the floor (or
    touching another box) sits exactly at NEXUS's contact distance (r from floor, 2r between boxes)."""
    n = int(np.ceil(N_EACH ** (1 / 3))) + 1
    inner = np.maximum(np.asarray(half) - r_phys, 1e-3)
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[rng.choice(len(g), N_EACH, replace=False)]
    g = np.clip(g + rng.uniform(-0.25, 0.25, (N_EACH, 3)) / (n - 1), -1, 1)
    return g * inner


def sample(rng, shapes):
    def size():
        if shapes and rng.uniform() < 0.5:
            return (rng.uniform(0.08, 0.10), rng.uniform(0.02, 0.03), rng.uniform(0.03, 0.04))
        return (rng.uniform(0.035, 0.065), rng.uniform(0.035, 0.065), rng.uniform(0.03, 0.055))
    hA, hB = size(), size()
    yawA = rng.uniform(-np.pi, np.pi)
    face = int(rng.integers(4))
    off = rng.uniform(-0.7, 0.7)
    delta = np.deg2rad(rng.uniform(-25, 25))
    # B: 50% placed ahead of A along the push line (collision likely), else somewhere aside
    dur = int(rng.integers(3, 8))
    massA = 500.0 * 8 * np.prod(hA)
    v0 = rng.uniform(0.3, 1.0)                     # box speed at the end of the push, m/s
    F = massA * (v0 / (dur * DT) + MU * G)         # push force over `dur` frames, N (beats friction)
    return dict(hA=hA, hB=hB, yawA=yawA, yawB=rng.uniform(-np.pi, np.pi), face=face, off=off,
                delta=delta, F=F, v0=v0, start=int(rng.integers(3, 10)),
                dur=dur, ahead=bool(rng.uniform() < 0.5),
                gapB=rng.uniform(0.01, 0.06), sideB=rng.uniform(-0.25, 0.25))


def contact_point(hA, face, off, delta):
    hx, hy, _ = hA
    nrm, pt = {0: ((1, 0), (-hx, off * hy)), 1: ((-1, 0), (hx, off * hy)),
               2: ((0, 1), (off * hx, -hy)), 3: ((0, -1), (off * hx, hy))}[face]
    c, s = np.cos(delta), np.sin(delta)
    return np.array([pt[0], pt[1], 0.0]), np.array([c * nrm[0] - s * nrm[1], s * nrm[0] + c * nrm[1], 0.0])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def simulate(p):
    hA, hB = p["hA"], p["hB"]
    massA = 500.0 * 8 * np.prod(hA)
    massB = 500.0 * 8 * np.prod(hB)
    c_O, n_O = contact_point(hA, p["face"], p["off"], p["delta"])
    dirW = rot_z(p["yawA"]) @ n_O
    if p["ahead"]:
        posB = dirW * (max(hA[:2]) + max(hB[:2]) + p["gapB"]) + np.cross([0, 0, 1], dirW) * p["sideB"] * 0.3
    else:
        ang = np.arctan2(dirW[1], dirW[0]) + np.pi / 2 * np.sign(p["sideB"] + 1e-9)
        posB = np.array([np.cos(ang), np.sin(ang), 0.0]) * (max(hA[:2]) + max(hB[:2]) + 0.06 + abs(p["sideB"]))
    xml = f"""<mujoco><option timestep="{SIM_DT}" gravity="0 0 -{G}"/><worldbody>
      <geom type="plane" size="3 3 0.1" friction="{MU} 0.005 0.0001"/>
      <body name="A" pos="0 0 {hA[2]}" quat="{np.cos(p['yawA']/2)} 0 0 {np.sin(p['yawA']/2)}"><freejoint/>
        <geom type="box" size="{hA[0]} {hA[1]} {hA[2]}" mass="{massA}" friction="{MU} 0.005 0.0001"/></body>
      <body name="B" pos="{posB[0]} {posB[1]} {hB[2]}" quat="{np.cos(p['yawB']/2)} 0 0 {np.sin(p['yawB']/2)}"><freejoint/>
        <geom type="box" size="{hB[0]} {hB[1]} {hB[2]}" mass="{massB}" friction="{MU} 0.005 0.0001"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    a, b = m.body("A").id, m.body("B").id
    for _ in range(200):  # settle
        mujoco.mj_step(m, d)
    steps = int(round(DT / SIM_DT))
    poses = []  # per frame: (pos A, R A, pos B, R B)
    contact_AB = -1
    gA, gB = m.geom_bodyid.tolist().index(a), m.geom_bodyid.tolist().index(b)
    for t in range(T):
        poses.append((d.xpos[a].copy(), d.xmat[a].reshape(3, 3).copy(),
                      d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()))
        if t == T - 1:
            break
        for _ in range(steps):
            if p["start"] <= t < p["start"] + p["dur"]:
                R = d.xmat[a].reshape(3, 3)
                pW = d.xpos[a] + R @ c_O
                fW = p["F"] * (R @ n_O)
                d.xfrc_applied[a, :3] = fW
                d.xfrc_applied[a, 3:] = np.cross(pW - d.xipos[a], fW)
            else:
                d.xfrc_applied[a] = 0.0
            mujoco.mj_step(m, d)
            if contact_AB < 0 and any({d.contact[i].geom1, d.contact[i].geom2} == {gA, gB}
                                      for i in range(d.ncon)):
                contact_AB = t + 1
    return poses, massA, c_O, n_O, contact_AB


def episode(p, rng):
    poses, massA, c_O, n_O, contact_AB = simulate(p)
    s = 1.0 / (2 * np.linalg.norm(p["hA"]))                     # box-A diagonal -> 1
    r_phys = 0.04 / s                                          # NEXUS particle_radius in metres
    pA, pB = box_particles(p["hA"], r_phys, rng), box_particles(p["hB"], r_phys, rng)
    origin = poses[0][0] * np.array([1, 1, 0])                  # centre on A's start (x, y)
    to_n = lambda X: (s * (X - origin)) @ M2N.T                 # noqa: E731  mujoco world -> nexus
    pos = np.zeros((T, 2 * N_EACH, 3), np.float32)
    for t, (xa, Ra, xb, Rb) in enumerate(poses):
        pos[t, :N_EACH] = to_n(xa + pA @ Ra.T)
        pos[t, N_EACH:] = to_n(xb + pB @ Rb.T)
    g = np.stack(np.meshgrid(np.linspace(-4.0, 4.0, 32), np.linspace(-4.0, 4.0, 32), indexing="ij"), -1).reshape(-1, 2)
    floor = np.stack([g[:, 0], np.zeros(N_ENV), g[:, 1]], -1).astype(np.float32)
    pos = np.concatenate([pos, np.repeat(floor[None], T, 0)], 1)
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) / DT
    vel[0] = vel[1] * 0.0
    n_tot = pos.shape[1]
    # touch -> per-particle force on the PATCH particles of A nearest the contact point (body frame)
    dist = np.linalg.norm(pA - c_O, axis=1)
    patch = np.argsort(dist)[:PATCH]
    extra_force = np.zeros((T, n_tot, 3), np.float32)
    extra_mask = np.zeros((T, n_tot), np.float32)
    a_scaled = (p["F"] / massA) * s * N_EACH / PATCH            # per-patch-particle force (mass 1)
    for t in range(p["start"], p["start"] + p["dur"]):
        Ra = poses[t][1]
        f_n = (Ra @ n_O) @ M2N.T * a_scaled                      # body-fixed push direction, nexus axes
        extra_force[t, patch] = f_n
        extra_mask[t, patch] = 1.0
    gravity_force = np.zeros_like(extra_force)
    gravity_mask = np.zeros_like(extra_mask)
    gravity_force[:, : 2 * N_EACH] = np.array([0.0, -G * s, 0.0], np.float32)
    gravity_mask[:, : 2 * N_EACH] = 1.0
    types = np.concatenate([np.zeros(2 * N_EACH), np.ones(N_ENV)]).astype(np.int64)
    object_id = np.concatenate([np.zeros(N_EACH), np.ones(N_EACH), -np.ones(N_ENV)]).astype(np.int64)
    k = np.array([500.0, 500.0], np.float32)                   # rigid boxes: NEXUS's stiffest setting
    tot_f, tot_m = extra_force + gravity_force, ((extra_mask > 0) | (gravity_mask > 0)).astype(np.float32)
    first_contact = int(contact_AB)
    ep = {
        "pos": pos, "vel": vel, "vel_inst": vel, "types": types, "object_id": object_id,
        "x_init": pos[0].copy(), "k_values": k, "k_triplet": k, "k": k, "E": k,
        "extra_force": extra_force, "extra_mask": extra_mask, "gravity_force": gravity_force,
        "gravity_mask": gravity_mask, "total_force": tot_f, "total_mask": tot_m,
        "ext_force": extra_force, "ext_mask": extra_mask, "floor_height": np.float32(0.0),
        "env_normals": np.tile(np.array([0, 1, 0], np.float32), (N_ENV, 1)),
        "has_floor": np.int64(1), "has_gravity": np.int64(1), "has_external_force": np.int64(1),
        "n_obj": np.int64(2 * N_EACH), "n_env": np.int64(N_ENV), "n_obj_each": np.int64(N_EACH),
        "group_index": np.int64(p["gid"]), "multi_index": np.int64(p["gid"]), "repeat_index": np.int64(0),
        "k_tuple_index": np.int64(0), "shape_indices": np.array([0, 1], np.int64),
        "layout": np.asarray("push"), "target_contact_time": np.float32(max(first_contact, 0) * DT),
        "relative_speed": np.float32(0.0), "first_obj_obj_contact_frame": np.int64(first_contact),
        "first_floor_contact_frame": np.int64(0), "first_any_contact_frame": np.int64(0),
        "diag_max_pair_penetration_full": np.float32(0), "diag_max_floor_penetration_full": np.float32(0),
        "rms_strain_max": np.float32(0), "spring_edges": np.zeros((1, 2), np.int64),
        "spring_rest_lengths": np.zeros((1,), np.float32), "spring_edge_coef_k1": np.zeros((1,), np.float32),
        "spring_edge_object_id": np.zeros((1,), np.int64), "force_active": np.int64(1),
        "force_start": np.int64(p["start"]), "force_end": np.int64(p["start"] + p["dur"]),
        "force_magnitude": np.float32(a_scaled), "force_target_objects": np.array([0, -1], np.int64),
    }
    meta = {"scale": s, "origin": origin.tolist(), "massA": massA, "contact_O": c_O.tolist(),
            "dir_O": n_O.tolist(), "pA_body": pA.tolist(), "pB_body": pB.tolist(),
            **{k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in p.items()}}
    return ep, meta


def save_chunk(out, cid, eps, n_obj=2):
    o = {}
    for key in eps[0]:
        vals = [e[key] for e in eps]
        o[key] = vals[0] if key in {"types", "object_id", "env_normals"} else np.stack(vals, 0)
    o.update(dt=np.float32(DT), particle_radius=np.float32(0.04), n_objects=np.int64(n_obj),
             num_stored_states=np.int64(T), num_transitions=np.int64(T - 1))
    np.savez_compressed(os.path.join(out, f"dataset_multiobj2_chunk_{cid:04d}.npz"), **o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("n", type=int); ap.add_argument("seed", type=int)
    ap.add_argument("--episodes_per_npz", type=int, default=64)
    ap.add_argument("--shapes", action="store_true")
    ap.add_argument("--chunk_offset", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    eps, metas, cid = [], [], a.chunk_offset
    for i in range(a.n):
        p = sample(rng, a.shapes)
        p["gid"] = a.seed * 100000 + i
        ep, meta = episode(p, rng)
        eps.append(ep)
        metas.append(meta)
        if len(eps) == a.episodes_per_npz or i == a.n - 1:
            save_chunk(a.out, cid, eps)
            with open(os.path.join(a.out, f"meta_chunk_{cid:04d}.json"), "w") as f:
                json.dump(metas, f)
            eps, metas, cid = [], [], cid + 1
    print(f"{a.n} episodes -> {a.out}")


if __name__ == "__main__":
    main()
