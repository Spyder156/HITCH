"""Object + table description, shared as MJCF snippets by the sim world (truth) and the MuJoCo
physics plugin (belief). Two separate BoxSpec instances let truth and belief differ later."""

from __future__ import annotations

from dataclasses import dataclass

# Both sim models use the same step + integrator. ASSUMPTION: 1 ms is fine enough for
# box-on-plane sliding (checked against the analytic slide distance in tests/test_physics.py).
SIM_OPTION = '<option timestep="0.001" gravity="0 0 -9.81"/>'


@dataclass(frozen=True)
class BoxSpec:
    half_extents: tuple[float, float, float] = (0.05, 0.05, 0.05)  # m, along object x, y, z
    mass_kg: float = 0.5
    # mu: sliding friction coefficient of the box against everything it touches (table and robot).
    # The box geom gets priority=1, so MuJoCo uses the box's friction for all its contacts.
    mu: float = 0.4


def floor_mjcf() -> str:
    # Table = plane at z = 0, normal +z. Its own friction is overridden by the box's (priority).
    return '<geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>'


def box_body_mjcf(spec: BoxSpec, pos=(0.0, 0.0, None), quat=(1.0, 0.0, 0.0, 0.0)) -> str:
    # Body frame origin = geometric center = COM (uniform solid box). Object frame O == body frame.
    hx, hy, hz = spec.half_extents
    z = hz if pos[2] is None else pos[2]
    return (
        f'<body name="object" pos="{pos[0]} {pos[1]} {z}" quat="{" ".join(map(str, quat))}">'
        '<freejoint name="object_free"/>'
        f'<geom name="object_geom" type="box" size="{hx} {hy} {hz}" mass="{spec.mass_kg}" '
        f'friction="{spec.mu} 0.005 0.0001" priority="1" rgba="0.85 0.3 0.2 1"/>'
        '</body>'
    )
