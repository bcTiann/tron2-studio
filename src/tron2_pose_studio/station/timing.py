"""Simulation-only timing for verified joint polylines. No device or transport."""

import json
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from ..client import PROTOCOL_JOINT_NAMES
from ..reach.world import SLICES

# Illustrative common bounds in deg/s, deg/s² and deg/s³. No device rating implied.
SIM_CAPS = (90, 180, 900)
CHECK_STEP = 0.005


@dataclass(frozen=True)
class Trajectory:
    vertices: np.ndarray
    knots: np.ndarray
    phases: np.ndarray
    # Initial position through jerk for each phase, in joints or scalar spline progress.
    coefficients: np.ndarray
    spline: BSpline | None = None
    percent: int = 100
    mount_pairs: tuple = field(default=(), kw_only=True)  # Server-computed, never supplied by a browser or imported path.

    @property
    def times(self):
        return self.knots * (100 / self.percent)

    @property
    def duration(self):
        return float(self.times[-1])

    def scaled(self, percent):
        if type(percent) is not int or not 10 <= percent <= 100:
            raise ValueError("Expected 10 to 100 percent")
        return replace(self, percent=percent)

    def sample(self, seconds):
        """Scalar or batch evaluation. Jerk is right-continuous at phase boundaries."""
        t = np.clip(np.asarray(seconds, dtype=float), 0, self.duration)
        if not np.all(np.isfinite(t)):
            raise ValueError("Nonfinite time")
        rate = self.percent / 100
        starts = self.phases * (100 / self.percent)
        i = np.searchsorted(starts, t, side="right") - 1
        dt = ((t - starts[i]) * rate)[..., None]
        q, v, a, j = np.moveaxis(self.coefficients[i], -2, 0)
        position, velocity, acceleration, jerk = (
            q + dt * (v + dt * (a / 2 + dt * j / 6)),
            rate * (v + dt * (a + dt * j / 2)),
            rate**2 * (a + dt * j),
            rate**3 * j,
        )

        if self.spline is None:
            return position, velocity, acceleration, jerk
        u = np.clip(position[..., 0], 0, 1)
        p, dp, ddp, dddp = (self.spline(u, nu=i) for i in range(4))
        return (
            p,
            dp * velocity,
            ddp * velocity**2 + dp * acceleration,
            dddp * velocity**3 + 3 * ddp * velocity * acceleration + dp * jerk,
        )

    @property
    def mode(self):
        if self.spline is not None:
            return "spline"
        return "stops" if len(self.vertices) > 2 else "direct"

    def chart(self, order):
        grid = np.linspace(0, self.duration, 241)
        values = self.sample(grid)[order]
        # Display sampled peaks. The solver uses conservative analytic bounds.
        probes = np.union1d(np.linspace(0, self.duration, 2001), self.phases * (100 / self.percent))
        peaks = [float(np.max(abs(x))) for x in self.sample(probes)[1:]]
        return {
            "times": self.times.tolist(),
            "samples": np.round(np.rad2deg(values), 3).T.tolist(),
            "order": order,
            "mode": self.mode,
            "percent": self.percent,
            "peaks": np.rad2deg(peaks).round(2).tolist(),
            "caps": SIM_CAPS,
        }

    def export(self, scene, side, kind):
        axes = slice(0, 14) if self.vertices.shape[1] == 14 else SLICES[side]
        phases = self.phases * (100 / self.percent)
        if self.duration > 600:
            raise OverflowError("Preview export exceeds 600 seconds")
        seconds = np.union1d(np.union1d(np.arange(0, self.duration, 0.01), phases), self.times)
        fields = ["q_rad", "dq_rad_s", "ddq_rad_s2", "jerk_rad_s3"]
        data = {
            "schema": "tron2.simulation.v1",
            "simulation_only": True,
            "kind": kind,
            "interpolation": self.mode,
            "waypoints_rad": self.vertices.tolist(),
            "phase_initial_q_v_a_j": (
                self.coefficients * ((self.percent / 100) ** np.arange(4))[None, :, None]
            ).tolist(),
            "progress_spline": None
            if self.spline is None
            else {
                "knots": self.spline.t.tolist(),
                "control_points_rad": self.spline.c.tolist(),
                "degree": self.spline.k,
            },
            "active": "both" if self.vertices.shape[1] == 14 else side,
            "joint_names": list(PROTOCOL_JOINT_NAMES[:16]),
            "gripper_opening_percent": list(scene.openings),
            "speed_percent": self.percent,
            "simulation_caps_deg_s_s2_s3": SIM_CAPS,
            "collision_sample_step_rad": CHECK_STEP,
            "waypoint_times_s": self.times.tolist(),
            "phase_start_s": phases.tolist(),
            "duration_s": self.duration,
            "time_s": seconds.tolist(),
        }
        # Full state at 10 ms intervals plus all phase changes and the exact endpoint.
        for order, values in enumerate(self.sample(seconds)):
            full = np.zeros((len(seconds), 16))
            if order == 0:
                full[:] = scene.start
            full[:, axes] = values
            data[fields[order]] = full.tolist()
        return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def progress_curve(distance, limits):
    import ruckig

    inp = ruckig.InputParameter(1)
    inp.max_velocity, inp.max_acceleration, inp.max_jerk = [[float(x)] for x in limits]
    inp.target_position = [float(distance)]
    curve = ruckig.Trajectory(1)
    if ruckig.Ruckig(1).calculate(inp, curve) != ruckig.Result.Working or not curve.duration > 0:
        raise ValueError("No timing profile")
    return curve


def phases(curve, origin, direction, elapsed, starts, rows):
    profile = curve.profiles[0][0]
    for i, width in enumerate(profile.t):
        if width > 0:
            starts.append(elapsed)
            rows.append(
                [
                    origin + direction * profile.p[i],
                    direction * profile.v[i],
                    direction * profile.a[i],
                    direction * profile.j[i],
                ]
            )
            elapsed += width
    return elapsed


def rounded(q, check):
    # Centripetal knots reduce oscillations at unevenly spaced vertices.
    lengths = np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1))
    u = np.r_[0.0, np.cumsum(lengths)]
    u /= u[-1]
    if np.min(np.diff(u)) < 1e-6:
        return None
    spline = make_interp_spline(u, q, k=3, bc_type="natural")
    # A B-spline lies in the convex hull of its controls. Bound every joint
    # derivative w.r.t. progress, then use the chain rule for physical time.
    m1, m2, m3 = [max(1e-12, float(np.max(abs(spline.derivative(i).c)))) for i in range(1, 4)]
    n = int(np.ceil(m1 / CHECK_STEP))
    if n > 20000:
        return None
    grid = np.union1d(u, np.linspace(0, 1, n + 1))
    trace = spline(grid)
    if not check(trace, CHECK_STEP):
        return None
    v, a, j = np.deg2rad(SIM_CAPS)
    # Allocate part of the acceleration and jerk budgets to path curvature.
    du = min(v / m1, np.sqrt(0.55 * a / m2), np.cbrt(0.35 * j / m3))
    ddu = min((a - m2 * du**2) / m1, 0.35 * j / (3 * m2 * du))
    dddu = (j - m3 * du**3 - 3 * m2 * du * ddu) / m1
    curve = progress_curve(1.0, (du, ddu, dddu))
    starts, rows = [], []
    duration = phases(curve, np.zeros(1), np.ones(1), 0.0, starts, rows)
    starts.append(duration)
    rows.append([[1.0], [0.0], [0.0], [0.0]])
    knots = np.array(
        [0.0, *[curve.get_first_time_at_position(0, float(x)) for x in u[1:-1]], duration], dtype=float
    )
    if not np.all(np.diff(knots) > 0):
        return None
    return Trajectory(q, knots, np.asarray(starts), np.asarray(rows), spline), trace


def parameterize(path, check=None):
    """Preserve the reviewed polyline unless a faster spline passes a fresh review."""
    q = np.asarray(path, dtype=float)
    if q.ndim != 2 or len(q) < 2 or q.shape[1] not in (7, 14) or not np.isfinite(q).all():
        raise ValueError("Invalid polyline")
    q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]]
    if len(q) == 1:
        q = np.repeat(q, 2, axis=0)
        hold = np.zeros((2, 4, q.shape[1]))
        hold[:, 0] = q
        return Trajectory(q, np.array([0.0, 0.1]), np.array([0.0, 0.1]), hold), q
    knots, starts, rows = [0.0], [], []
    for origin, delta in zip(q[:-1], np.diff(q, axis=0)):
        distance = float(np.max(abs(delta)))
        curve = progress_curve(distance, np.deg2rad(SIM_CAPS))
        knots.append(phases(curve, origin, delta / distance, knots[-1], starts, rows))
    starts.append(knots[-1])
    rows.append([q[-1], *np.zeros((3, len(q[0])))])
    route = Trajectory(q, np.asarray(knots), np.asarray(starts), np.asarray(rows))
    if (
        not np.all(np.diff(route.phases) > 0)
        or not np.isfinite(route.coefficients).all()
        or np.any(abs(route.coefficients[:, 1:]) > np.deg2rad(SIM_CAPS)[None, :, None] + 1e-8)
    ):
        raise ValueError("Invalid timing bounds")
    if len(q) > 2 and check is not None:
        alternative = rounded(q, check)
        if alternative and alternative[0].duration < route.duration:
            return alternative
    return route, q
