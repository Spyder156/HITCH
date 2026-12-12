"""Add sliding friction to NEXUS, inside its own energy/dissipation formulation (HITCH extension).

NEXUS's floor contact has a penalty energy U = 1/2 k_c phi^2 (normal) and a Rayleigh damping
on CLOSING normal velocity only, so nothing resists sliding along the floor. We add a
Rayleigh-type dissipation for tangential slip:

    R_fric = sum_contacts w * mu * N * sqrt(|v_t|^2 + eps^2),   N = k_c * phi (contact normal force)
    -dR/dv = -mu * N * v_t / sqrt(|v_t|^2 + eps^2)           (smoothed Coulomb friction)

mu = mu_max * sigmoid(MLP(contact features) + logit(mu0 / mu_max)), learned per contact; the MLP's
last layer starts at zero, so training starts from mu = mu0 everywhere.
Stability: near zero slip the friction acts like damping mu*N/eps; with N ~ 3e2 (per contact,
NEXUS units), eps = 0.8 and 8 substeps (h = dt/8), mu*N/eps*h < 2 for mu <= 1 -> semi-implicit
Euler stays stable. Both NEXUS variants are run with --n_substeps 8 for a fair comparison.

Usage: python patch_friction.py <path to NEXUS repo>   (edits nexus/model_multi_object.py and
nexus/train_multi_object.py in place; idempotent; flag --floor_friction turns it on)
"""

import pathlib
import sys

root = pathlib.Path(sys.argv[1])
mp, tp = root / "nexus/model_multi_object.py", root / "nexus/train_multi_object.py"
m, t = mp.read_text(), tp.read_text()
if "use_floor_friction" in m:
    print("already patched")
    sys.exit(0)


def rep(s, old, new):
    assert s.count(old) == 1, f"anchor not unique/missing: {old[:60]!r} ({s.count(old)})"
    return s.replace(old, new)


m = rep(m, '        damping_param: str = "learned",\n',
        '        damping_param: str = "learned",\n'
        '        use_floor_friction: bool = False,\n'
        '        floor_friction_mu0: float = 0.5,\n'
        '        floor_friction_mu_max: float = 1.0,\n'
        '        friction_eps: float = 0.8,\n')
m = rep(m, '        self.contact_c_net = MLP(contact_in, 1, hidden=hidden, depth=mlp_depth, zero_last=True)\n',
        '        self.contact_c_net = MLP(contact_in, 1, hidden=hidden, depth=mlp_depth, zero_last=True)\n'
        '        self.use_floor_friction = bool(use_floor_friction)\n'
        '        self.floor_friction_mu0 = float(floor_friction_mu0)\n'
        '        self.floor_friction_mu_max = float(floor_friction_mu_max)\n'
        '        self.friction_eps = float(friction_eps)\n'
        '        if self.use_floor_friction:\n'
        '            self.contact_mu_net = MLP(contact_in, 1, hidden=hidden, depth=mlp_depth, zero_last=True)\n')
anchor = ('                        R_floor = torch.sum(w * active * 0.5 * c_c * v_app.pow(2))\n'
          '                        R = R + R_floor\n')
m = rep(m, anchor, anchor +
        '                    if self.use_floor_friction:\n'
        '                        # HITCH: smoothed Coulomb sliding friction as Rayleigh-type dissipation\n'
        '                        n_pl = normals[col]\n'
        '                        rel = v[row] - v[col]\n'
        '                        v_t = rel - torch.sum(rel * n_pl, dim=-1, keepdim=True) * n_pl\n'
        '                        r0 = self.floor_friction_mu0 / self.floor_friction_mu_max\n'
        '                        bias = float(torch.logit(torch.tensor(r0)))\n'
        '                        mu = self.floor_friction_mu_max * torch.sigmoid(self.contact_mu_net(contact_feat).squeeze(-1) + bias)\n'
        '                        normal_f = (k_c * phi).clamp_min(0.0)\n'
        '                        slip = torch.sqrt(torch.sum(v_t * v_t, dim=-1) + self.friction_eps ** 2)\n'
        '                        act_f = (phi.detach() > 0).to(dtype)\n'
        '                        R_fric = torch.sum(w * act_f * mu * normal_f * slip)\n'
        '                        R = R + R_fric\n'
        '                        diag["R_floor_friction_tensor"] = R_fric\n'
        '                        diag["floor_friction_mu_mean"] = mu.detach().mean()\n')
t = rep(t, '        floor_contact_damping_scale=args.floor_contact_damping_scale,\n',
        '        floor_contact_damping_scale=args.floor_contact_damping_scale,\n'
        '        use_floor_friction=bool(getattr(args, "floor_friction", False)),\n'
        '        floor_friction_mu0=float(getattr(args, "floor_friction_mu0", 0.5)),\n'
        '        floor_friction_mu_max=float(getattr(args, "floor_friction_mu_max", 1.0)),\n'
        '        friction_eps=float(getattr(args, "friction_eps", 0.8)),\n')
t = rep(t, '    p.add_argument("--floor_contact_damping_scale", type=float, default=150.0)\n',
        '    p.add_argument("--floor_contact_damping_scale", type=float, default=150.0)\n'
        '    p.add_argument("--floor_friction", action="store_true", help="HITCH: learned sliding friction")\n'
        '    p.add_argument("--floor_friction_mu0", type=float, default=0.5)\n'
        '    p.add_argument("--floor_friction_mu_max", type=float, default=1.0)\n'
        '    p.add_argument("--friction_eps", type=float, default=0.8)\n')
mp.write_text(m)
tp.write_text(t)
print("patched", mp, tp)
