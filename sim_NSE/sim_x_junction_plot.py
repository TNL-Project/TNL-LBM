"""Render streamlines and the crossing slice of the X-junction from its ADIOS2 output.

Reads the last step of ``output_3D.bp`` (``wall``, ``velocity_x``, ``velocity_y``,
``velocity_z`` in physical units (m/s), ``TIME``) produced by
``sim_x_junction.py`` from a results directory or directly from a BP5 path, and
writes:

- ``--out-3d``: standalone 3D streamline view with a grey wireframe outline of
  both serpentine pipes,
- ``--out-flow``: 4-panel flow summary (full 3D view, crossing zoom colored by
  inlet origin, slice x = 0.5 at the crossing, and the four mouth
  normal-velocity profiles).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import adios2
import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from scipy.interpolate import RegularGridInterpolator

mpl.use("Agg")
import matplotlib.pyplot as plt

# geometry shared with sim_x_junction.py (normalized to the unit cube)
DUCT_RADIUS = 0.03125
MARGIN = 0.05
TRIM = 0.6
LEG_X = (MARGIN, 0.5, 1.0 - MARGIN)
RADIUS = (0.5 - MARGIN) / 2
TURN_CENTERS = ((MARGIN + RADIUS, 1.0 - MARGIN - RADIUS), (0.5 + RADIUS, MARGIN + RADIUS))

# physical scales shared with sim_x_junction.py (reference speed of one lattice velocity unit)
PHYS_LENGTH = 1e-3
PHYS_VISCOSITY = 1e-6
LBM_VISCOSITY = 5e-3

# D3Q27_BC_All::GEO enum values (include/lbm3d/d3q27/bc.h)
GEO_FLUID = 0
GEO_INFLOW_MOMENT = 3
GEO_OUTFLOW_RIGHT_INTERP = 8

OUTPUT_NAME = "output_3D.bp"

CUBE_LINES = [
    ([0, 1], [0, 0], [0, 0]),
    ([0, 1], [0, 0], [1, 1]),
    ([0, 1], [1, 1], [0, 0]),
    ([0, 1], [1, 1], [1, 1]),
    ([0, 0], [0, 1], [0, 0]),
    ([0, 0], [0, 1], [1, 1]),
    ([1, 1], [0, 1], [0, 0]),
    ([1, 1], [0, 1], [1, 1]),
    ([0, 0], [0, 0], [0, 1]),
    ([0, 0], [1, 1], [0, 1]),
    ([1, 1], [0, 0], [0, 1]),
    ([1, 1], [1, 1], [0, 1]),
]


@dataclass(frozen=True)
class MouthSpec:
    name: str
    kind: int
    axis: int
    plane: int
    x_center: float
    color: str
    sign: int


def lattice_velocity_unit(n: int) -> float:
    phys_dl = PHYS_LENGTH / n
    phys_dt = LBM_VISCOSITY / PHYS_VISCOSITY * phys_dl * phys_dl
    return phys_dl / phys_dt


class FlowField:
    """Physical velocity field (m/s), cell classification and RK4 streamline tracer."""

    def __init__(self, n: int, wall: np.ndarray, vel: np.ndarray) -> None:
        self.n = n
        self.wall = wall
        self.lattice_velocity_unit = lattice_velocity_unit(n)
        self.speed_floor = 1e-4 * self.lattice_velocity_unit
        inlet = wall == GEO_INFLOW_MOMENT
        outlet = wall == GEO_OUTFLOW_RIGHT_INTERP
        self.inside = (wall == GEO_FLUID) | inlet | outlet
        self.centers = (np.argwhere(self.inside) + 0.5) / n
        self.masked_vel = vel.copy()
        self.masked_vel[~self.inside] = 0.0
        self.interp = RegularGridInterpolator(
            (np.arange(n, dtype=float),) * 3,
            self.masked_vel,
            bounds_error=False,
            fill_value=0.0,
        )

    def in_domain(self, u: np.ndarray) -> bool:
        idx = np.rint(u).astype(int)
        if np.any(idx < 0) or np.any(idx >= self.n):
            return False
        return bool(self.inside[idx[0], idx[1], idx[2]])

    def trace(self, seed_idx: np.ndarray, ds: float = 4.0, max_steps: int = 4000) -> tuple[np.ndarray, np.ndarray]:
        u = np.array(seed_idx, dtype=float)
        pts = [u.copy()]
        for _ in range(max_steps):
            k1 = self.interp(u)[0]
            if float(np.linalg.norm(k1)) < self.speed_floor:
                break
            k2 = self.interp(u + 0.5 * ds * k1)[0]
            k3 = self.interp(u + 0.5 * ds * k2)[0]
            k4 = self.interp(u + ds * k3)[0]
            u_next = u + ds / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not self.in_domain(u_next):
                break
            u = u_next
            pts.append(u.copy())
        arr = np.array(pts)
        spd = np.linalg.norm(self.interp(arr), axis=1)
        return (arr + 0.5) / self.n, spd


def load_output(path: Path) -> tuple[int, float, np.ndarray, np.ndarray]:
    bp_path = path if path.name == OUTPUT_NAME else path / OUTPUT_NAME
    names = ("TIME", "wall", "velocity_x", "velocity_y", "velocity_z")
    with adios2.FileReader(str(bp_path)) as reader:
        available = reader.available_variables()
        missing = [name for name in names if name not in available]
        if missing:
            raise RuntimeError(f"missing variables in {bp_path}: {missing}")
        last = reader.num_steps() - 1
        if last < 0:
            raise RuntimeError(f"no steps written to {bp_path}")
        fields = {name: np.asarray(reader.read(name, step_selection=[last, 1])) for name in names}
    wall_zyx = fields["wall"]
    if wall_zyx.ndim != 3 or len(set(wall_zyx.shape)) != 1:
        raise RuntimeError(f"expected a cubic 3D wall map in {bp_path}, got shape {wall_zyx.shape}")
    n = wall_zyx.shape[2]
    # ADIOS2 ImageData dimensions are {Z, Y, X}; transpose to [x, y, z] index order
    wall = wall_zyx.astype(np.int16, copy=False).transpose(2, 1, 0)
    vel = np.stack(
        [fields[name].transpose(2, 1, 0) for name in ("velocity_x", "velocity_y", "velocity_z")],
        axis=-1,
    ).astype(np.float64, copy=False)
    time = float(np.asarray(fields["TIME"]).flat[0])
    return n, time, wall, vel


def mouth_specs(n: int) -> list[MouthSpec]:
    plane_060 = int(TRIM * n)
    plane_040 = int((1.0 - TRIM) * n)
    return [
        MouthSpec("R0 inlet", GEO_INFLOW_MOMENT, 2, plane_060, LEG_X[0], "crimson", -1),
        MouthSpec("R1 inlet", GEO_INFLOW_MOMENT, 2, plane_040, LEG_X[2], "crimson", 1),
        MouthSpec("B0 outlet", GEO_OUTFLOW_RIGHT_INTERP, 1, plane_040, LEG_X[0], "royalblue", 1),
        MouthSpec("B1 outlet", GEO_OUTFLOW_RIGHT_INTERP, 1, plane_060, LEG_X[2], "royalblue", -1),
    ]


def mouth_cells(field: FlowField, spec: MouthSpec) -> np.ndarray:
    xyz = np.nonzero(field.wall == spec.kind)
    keep = xyz[spec.axis] == spec.plane
    cells = np.stack([index[keep] for index in xyz], axis=1)
    if cells.shape[0] == 0:
        raise RuntimeError(f"mouth {spec.name} has no cells on plane {spec.plane} (axis {spec.axis})")
    return cells


def inlet_seeds(field: FlowField, spec: MouthSpec) -> np.ndarray:
    cells = mouth_cells(field, spec)
    tangential = [d for d in range(3) if d != spec.axis]
    du = cells[:, tangential[0]] - (spec.x_center * field.n - 0.5)
    dv = cells[:, tangential[1]] - (0.5 * field.n - 0.5)
    r = np.hypot(du, dv)
    return cells[(r >= 1.4) & (r <= 2.6)]


def red_serpentine() -> tuple[np.ndarray, np.ndarray]:
    rx: list[float] = []
    rz: list[float] = []
    z_top = TURN_CENTERS[0][1]
    z_bot = TURN_CENTERS[1][1]
    for z in np.linspace(TRIM, z_top, 50):
        rx.append(LEG_X[0])
        rz.append(z)
    for th in np.linspace(np.pi, 0.0, 80):
        rx.append(TURN_CENTERS[0][0] + RADIUS * np.cos(th))
        rz.append(z_top + RADIUS * np.sin(th))
    for z in np.linspace(z_top, z_bot, 90):
        rx.append(LEG_X[1])
        rz.append(z)
    for th in np.linspace(np.pi, 2.0 * np.pi, 80):
        rx.append(TURN_CENTERS[1][0] + RADIUS * np.cos(th))
        rz.append(z_bot + RADIUS * np.sin(th))
    for z in np.linspace(z_bot, 1.0 - TRIM, 50):
        rx.append(LEG_X[2])
        rz.append(z)
    return np.array(rx), np.array(rz)


def tube_wireframe(rx: np.ndarray, rz: np.ndarray, azimuths: int = 8) -> list[np.ndarray]:
    """Longitudinal lines on the circular tube surface around the planar centerline (rx, rz)."""
    tx = np.gradient(rx)
    tz = np.gradient(rz)
    length = np.hypot(tx, tz)
    tx = tx / length
    tz = tz / length
    curves: list[np.ndarray] = []
    for phi in np.linspace(0.0, 2.0 * np.pi, azimuths, endpoint=False):
        # in-plane normal (-tz, tx) and binormal (0, 1, 0) span the circular cross-section
        cos_phi = np.cos(phi)
        curves.append(
            np.stack(
                [
                    rx - DUCT_RADIUS * tz * cos_phi,
                    np.full_like(rx, 0.5 + DUCT_RADIUS * np.sin(phi)),
                    rz + DUCT_RADIUS * tx * cos_phi,
                ],
                axis=1,
            )
        )
    return curves


def blue_rotation(points: np.ndarray) -> np.ndarray:
    """Map RED pipe points by the rigid rotation (x, y, z) -> (x, 1 - z, y)."""
    return np.stack([points[:, 0], 1.0 - points[:, 2], points[:, 1]], axis=1)


def draw_cube(ax: Axes3D, alpha: float) -> None:
    for xs, ys, zs in CUBE_LINES:
        ax.plot(xs, ys, zs, color="0.55", lw=0.8, alpha=alpha)


def draw_pipe_outline(ax: Axes3D, alpha: float) -> None:
    rx, rz = red_serpentine()
    red_curves = tube_wireframe(rx, rz)
    for curve in red_curves + [blue_rotation(points) for points in red_curves]:
        ax.plot(curve[:, 0], curve[:, 1], curve[:, 2], color="0.4", lw=0.8, alpha=alpha)


def draw_reference_geometry(ax: Axes3D, faint: bool = True) -> None:
    draw_cube(ax, 0.35 if faint else 0.8)
    draw_pipe_outline(ax, 0.5 if faint else 0.65)


def draw_mouths(ax: Axes3D, field: FlowField, specs: list[MouthSpec], labels: bool = False) -> None:
    inlet_cells = np.concatenate([mouth_cells(field, spec) for spec in specs if spec.kind == GEO_INFLOW_MOMENT])
    outlet_cells = np.concatenate([mouth_cells(field, spec) for spec in specs if spec.kind == GEO_OUTFLOW_RIGHT_INTERP])
    inlet_centers = (inlet_cells + 0.5) / field.n
    outlet_centers = (outlet_cells + 0.5) / field.n
    point_size = 22 if labels else 6
    ax.scatter(
        inlet_centers[:, 0],
        inlet_centers[:, 1],
        inlet_centers[:, 2],  # pyright: ignore[reportArgumentType]
        color="crimson",
        s=point_size,
        alpha=0.85,
        depthshade=False,
    )
    ax.scatter(
        outlet_centers[:, 0],
        outlet_centers[:, 1],
        outlet_centers[:, 2],  # pyright: ignore[reportArgumentType]
        color="royalblue",
        s=point_size,
        alpha=0.85,
        depthshade=False,
    )
    if not labels:
        return
    for spec in specs:
        c = ((mouth_cells(field, spec) + 0.5) / field.n).mean(axis=0)
        ax.text(c[0], c[1], c[2] + 0.055, spec.name.split()[0], color=spec.color, fontsize=8, ha="center")


def add_speed_streamlines(ax: Axes3D, lines: list[tuple[np.ndarray, np.ndarray]], norm: Normalize) -> Line3DCollection:
    segments: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for pts, spd in lines:
        if len(pts) < 2:
            continue
        segments.append(np.stack([pts[:-1], pts[1:]], axis=1))
        values.append(0.5 * (spd[:-1] + spd[1:]))
    collection = Line3DCollection(
        np.concatenate(segments, axis=0),
        cmap=plt.get_cmap("turbo"),
        norm=norm,
        linewidths=1.15,
        alpha=0.95,
    )
    collection.set_array(np.concatenate(values))
    ax.add_collection3d(collection)
    return collection


def setup_3d_axes(ax: Axes3D, lo: float, hi: float) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-52)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def plot_standalone(
    field: FlowField,
    time: float,
    specs: list[MouthSpec],
    lines: list[tuple[np.ndarray, np.ndarray]],
    norm: Normalize,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(10.5, 9.5))
    ax = cast(Axes3D, fig.add_subplot(111, projection="3d"))
    draw_reference_geometry(ax)
    collection = add_speed_streamlines(ax, lines, norm)
    draw_mouths(ax, field, specs, labels=True)
    setup_3d_axes(ax, 0.0, 1.0)
    ax.set_title(
        f"X-junction streamlines at t = {time:g} s (seeded on the two inlet discs, colored by |v|)",
        fontsize=11,
    )
    colorbar = fig.colorbar(collection, ax=ax, shrink=0.62, pad=0.06, extend="max")
    colorbar.set_label("|v| (m/s)")
    ax.text2D(0.02, 0.97, "red: inflow serpentine (inlet regions R0/R1)", transform=ax.transAxes, color="crimson", fontsize=8)
    ax.text2D(
        0.02,
        0.935,
        "blue: outflow serpentine (outflow regions B0/B1)",
        transform=ax.transAxes,
        color="royalblue",
        fontsize=8,
    )
    ax.text2D(
        0.02,
        0.9,
        "grey wireframe: circular duct outline (radius)",
        transform=ax.transAxes,
        color="0.4",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_flow_summary(
    field: FlowField,
    time: float,
    specs: list[MouthSpec],
    lines_r0: list[tuple[np.ndarray, np.ndarray]],
    lines_r1: list[tuple[np.ndarray, np.ndarray]],
    norm: Normalize,
    out_path: Path,
) -> None:
    n = field.n
    all_lines = lines_r0 + lines_r1
    fig = plt.figure(figsize=(21, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.0, 1.0], hspace=0.25, wspace=0.2)

    ax_a = cast(Axes3D, fig.add_subplot(gs[:, 0], projection="3d"))
    draw_reference_geometry(ax_a)
    collection_a = add_speed_streamlines(ax_a, all_lines, norm)
    draw_mouths(ax_a, field, specs, labels=True)
    setup_3d_axes(ax_a, 0.0, 1.0)
    ax_a.set_title("A: 3D view, streamlines colored by |v|", fontsize=11)
    colorbar_a = fig.colorbar(collection_a, ax=ax_a, shrink=0.55, pad=0.06, extend="max")
    colorbar_a.set_label("|v| (m/s)")

    ax_b = cast(Axes3D, fig.add_subplot(gs[0, 1], projection="3d"))
    for pts, _ in lines_r0:
        if len(pts) >= 2:
            ax_b.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="green", lw=1.2, alpha=0.9)
    for pts, _ in lines_r1:
        if len(pts) >= 2:
            ax_b.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="purple", lw=1.2, alpha=0.9)
    draw_pipe_outline(ax_b, 0.65)
    ax_b.plot([0.5, 0.5], [0.5, 0.5], [0.36, 0.64], color="0.6", lw=0.8, ls="--")
    ax_b.plot([0.5, 0.5], [0.36, 0.64], [0.5, 0.5], color="0.6", lw=0.8, ls="--")
    ax_b.plot([0.5], [0.5], [0.5], color="k", marker="x", linestyle="none", markersize=7)
    ax_b.plot([], [], color="green", lw=1.5, label="from inlet R0 (z = 0.6)")
    ax_b.plot([], [], color="purple", lw=1.5, label="from inlet R1 (z = 0.4)")
    setup_3d_axes(ax_b, 0.36, 0.64)
    ax_b.set_title("B: central crossing zoom, streamlines colored by inlet origin", fontsize=11)
    ax_b.legend(loc="upper left", fontsize=8)

    ax_c = fig.add_subplot(gs[0, 2])
    x_slice = n // 2
    ys, zs = np.nonzero(field.wall[x_slice] == GEO_FLUID)
    spd_map = np.full((n, n), np.nan)
    v_y_map = np.zeros((n, n))
    v_z_map = np.zeros((n, n))
    spd_map[ys, zs] = np.linalg.norm(field.masked_vel[x_slice, ys, zs], axis=-1)
    v_y_map[ys, zs] = field.masked_vel[x_slice, ys, zs, 1]
    v_z_map[ys, zs] = field.masked_vel[x_slice, ys, zs, 2]
    cmap_slice = plt.get_cmap("turbo").copy()
    cmap_slice.set_bad("0.9")
    zoom_lo, zoom_hi = 0.36, 0.64
    image_c = ax_c.imshow(spd_map.T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap_slice, norm=norm, interpolation="nearest")
    sub = (ys % 2 == 0) & (zs % 2 == 0)
    quiver = ax_c.quiver(
        (ys[sub] + 0.5) / n,
        (zs[sub] + 0.5) / n,
        v_y_map[ys[sub], zs[sub]],
        v_z_map[ys[sub], zs[sub]],
        color="k",
        scale=2.0 * field.lattice_velocity_unit,
        width=0.004,
        headwidth=3.8,
    )
    key_speed = 0.05 * field.lattice_velocity_unit
    ax_c.quiverkey(quiver, 0.9, 1.04, key_speed, f"{key_speed:.3g} m/s", labelpos="E", coordinates="axes")
    ax_c.set_xlim(zoom_lo, zoom_hi)
    ax_c.set_ylim(zoom_lo, zoom_hi)
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("y")
    ax_c.set_ylabel("z")
    ax_c.set_title("C: slice x = 0.5 at the crossing", fontsize=10, pad=14)
    colorbar_c = fig.colorbar(image_c, ax=ax_c, shrink=0.82, pad=0.04, extend="max")
    colorbar_c.set_label("|v| (m/s)")

    sgs = gs[1, 1:].subgridspec(2, 2, wspace=0.35, hspace=0.45)
    mouth_axes: list[Axes] = []
    vn_max = 0.0
    mouth_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for spec in specs:
        cells = mouth_cells(field, spec)
        axis_vel = field.masked_vel[cells[:, 0], cells[:, 1], cells[:, 2], spec.axis]
        vn = -spec.sign * axis_vel if spec.kind == GEO_INFLOW_MOMENT else spec.sign * axis_vel
        tangential = [d for d in range(3) if d != spec.axis]
        du = cells[:, tangential[0]] - (spec.x_center * n - 0.5)
        dv = cells[:, tangential[1]] - (0.5 * n - 0.5)
        vn_max = max(vn_max, float(vn.max()))
        mouth_data.append((spec.name, du, dv, vn))

    vn_norm = Normalize(vmin=0.0, vmax=max(0.08 * field.lattice_velocity_unit, vn_max))
    vn_cmap = plt.get_cmap("viridis")
    for idx, (name, du, dv, vn) in enumerate(mouth_data):
        axm = fig.add_subplot(sgs[idx // 2, idx % 2])
        mouth_axes.append(axm)
        axm.scatter(du, dv, c=vn, cmap=vn_cmap, norm=vn_norm, marker="s", s=120, edgecolors="none")
        axm.add_patch(Circle((0, 0), DUCT_RADIUS * n, fill=False, color="0.4", lw=0.8))
        axm.set_xlim(-4.8, 4.8)
        axm.set_ylim(-4.8, 4.8)
        axm.set_aspect("equal")
        axm.set_xticks([-4, 0, 4])
        axm.set_yticks([-4, 0, 4])
        axm.set_xlabel("offset u (cells)", fontsize=8)
        axm.set_ylabel("offset v (cells)", fontsize=8)
        axm.tick_params(labelsize=8)
        axm.set_title(f"{name}: mean $v_n$ = {vn.mean():.3f} m/s", fontsize=9)
    sm = ScalarMappable(norm=vn_norm, cmap=vn_cmap)
    colorbar_d = fig.colorbar(sm, ax=mouth_axes, location="right", shrink=0.75, pad=0.03)
    colorbar_d.set_label("normal velocity (m/s)", fontsize=8)
    fig.suptitle(f"X-junction flow at t = {time:g} s (N = {n})", fontsize=13)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render(field: FlowField, time: float, out_3d: Path, out_flow: Path) -> None:
    specs = mouth_specs(field.n)
    norm = Normalize(vmin=0.0, vmax=0.12 * field.lattice_velocity_unit, clip=True)
    seeds_r0 = inlet_seeds(field, specs[0])
    seeds_r1 = inlet_seeds(field, specs[1])
    lines_r0 = [field.trace(cell) for cell in seeds_r0]
    lines_r1 = [field.trace(cell) for cell in seeds_r1]
    stream_speeds = np.concatenate([spd for _, spd in lines_r0 + lines_r1])
    plot_standalone(field, time, specs, lines_r0 + lines_r1, norm, out_3d)
    plot_flow_summary(field, time, specs, lines_r0, lines_r1, norm, out_flow)
    print(
        f"streamlines: R0 {len(lines_r0)} ({sum(len(p) for p, _ in lines_r0)} pts), "
        f"R1 {len(lines_r1)} ({sum(len(p) for p, _ in lines_r1)} pts)"
    )
    print(f"streamline speed range: {stream_speeds.min():.4f} .. {stream_speeds.max():.4f} m/s")
    print(f"saved {out_3d}")
    print(f"saved {out_flow}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render streamlines and slices of the X-junction from its ADIOS2 output.")
    parser.add_argument(
        "path",
        type=Path,
        help="results directory containing output_3D.bp (or the BP5 path itself)",
    )
    parser.add_argument(
        "--out-3d",
        type=Path,
        default=Path("general_bc_x_junction_streamlines.png"),
        help="output path of the standalone 3D streamline figure (default: %(default)s)",
    )
    parser.add_argument(
        "--out-flow",
        type=Path,
        default=Path("general_bc_x_junction_flow.png"),
        help="output path of the 4-panel flow summary figure (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    n, time, wall, vel = load_output(args.path)
    field = FlowField(n, wall, vel)
    render(field, time, args.out_3d, args.out_flow)


if __name__ == "__main__":
    main()
