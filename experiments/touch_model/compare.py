"""Paired before/after table: metrics_<a>.json vs metrics_<b>.json on the clips both have.
Usage: python compare.py <eval_dir> <sub_a> <sub_b> [<sub_c> ...]"""
import json
import sys

import numpy as np


def summ(R):
    mv = [r for r in R if r["true_dist"] > 5e-3]
    dt, dm = np.array([r["true_dist"] for r in mv]), np.array([r["model_dist"] for r in mv])
    rk = lambda a: np.argsort(np.argsort(a))  # noqa: E731
    de = [r["dir_err"] for r in mv if not np.isnan(r["dir_err"])]
    turn = [r for r in mv if abs(r["true_yaw"]) > 5 and not np.isnan(r["model_yaw"])]
    yerr = [abs(r["model_yaw"] - r["true_yaw"]) for r in mv if not np.isnan(r["model_yaw"])]
    still = [r for r in R if r["true_dist"] <= 5e-3]
    return {"moves": f"{int((dm > 5e-3).sum())}/{len(mv)}",
            "dir err (deg)": f"{np.median(de):.1f}" if de else "-",
            "end err (cm)": f"{100 * np.median([r['end_err'] for r in mv]):.1f}",
            "dist ratio": f"{np.median(dm / dt):.2f}",
            "dist rank corr": f"{np.corrcoef(rk(dt), rk(dm))[0, 1]:.2f}" if len(mv) > 2 and dm.std() > 0 else "-",
            "turn sign ok": f"{sum(np.sign(r['true_yaw']) == np.sign(r['model_yaw']) and abs(r['model_yaw']) > 2 for r in turn)}/{len(turn)}",
            "turn err (deg)": f"{np.median(yerr):.1f}" if yerr else "-",
            "no-push still": f"{sum(r['model_dist'] <= 5e-3 for r in still)}/{len(still)}",
            "true push (cm)": f"{100 * np.median(dt):.1f}"}


def main(d, subs):
    M = {s: {r["name"]: r for r in json.load(open(f"{d}/metrics_{s}.json"))} for s in subs}
    common = set.intersection(*(set(m) for m in M.values()))
    for split in ("test", "test_ood", "test_shapes"):
        names = sorted(n for n in common if M[subs[0]][n]["split"] == split)
        if not names:
            continue
        S = {s: summ([M[s][n] for n in names]) for s in subs}
        print(f"== {split}: {len(names)} paired clips")
        print(f"   {'':16s}" + "".join(f"{s:>12s}" for s in subs))
        for k in S[subs[0]]:
            print(f"   {k:16s}" + "".join(f"{S[s][k]:>12s}" for s in subs))
    a, b = subs[0], subs[-1]
    pushed = [n for n in common if M[a][n]["true_dist"] > 5e-3]
    w = sum(M[b][n]["end_err"] < M[a][n]["end_err"] for n in pushed)
    print(f"per clip: {b} closer to the true end position than {a} on {w}/{len(pushed)} pushed clips")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
