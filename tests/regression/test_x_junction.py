"""X-junction regression tests (general BC interface in a Python example).

End-to-end coverage of the general BC interface through ``sim_NSE/sim_x_junction.py``:
a cube ``[0, 1]^3`` with two immersed serpentine ducts crossing at the centre.
The two RED mouths are authored UNIFORM inlet regions on interior planes and
the two BLUE mouths are interior outflow regions tagged
``GEO_OUTFLOW_RIGHT_INTERP``; the module is pattern-agnostic and must pass
against both the A-B (build) and A-A (build-aa) trees:

- Inlet region plane report: the two authored inlet regions land on the expected
  planes (axis=2, sign -1/+1, offsets 76/51) with 52 claimed cells each and no
  discovered complement.
- Outflow interior plane report: the two outflow regions are enumerated as
  interior planes (axis=1, sign -1/+1, offsets 76/51) with 52 cells each and
  nothing else.
- Inlet fluxes: both UNIFORM inlet regions impose the authored velocity on the
  plane (flux matches the target).
- Outflow symmetry and mass balance: the two outflow fluxes are positive and
  symmetric, and the mass flux rho * v is balanced between the two inlets and
  the two outlets.
- ADIOS2 3D output: the last step of ``results_*/output_3D.bp`` carries the full
  cube fields and the wall map with the expected cell classes, and the inlet
  and outlet mouth planes carry the authored and developed normal velocities.
- Parametrized inflow: a short ``--inflow-profile parabolic`` run with unequal
  ``--flow-rate-r0`` / ``--flow-rate-r1`` imposes the respective target fluxes
  and a non-uniform paraboloid normal-velocity profile at each mouth.

Calibrated at resolution 1 (D3Q27, final time 2e-3); measured bands on sm_120 in
both patterns are cited per check.
"""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.lbmtest import ADIOS_CONFIG, BUILD_DIR, PROJECT_ROOT, run_sim
from tests.regression.bp5 import read_last_step

if TYPE_CHECKING:
    import pathlib

pytestmark = pytest.mark.slow

RESOLUTION = 1
FINAL_TIME = "2e-3"
N = 128  # cells per cube edge at resolution 1
MOUTH_CELLS = 52  # circular duct footprint (radius 4 cells) at resolution 1
PLANE_060 = int(0.6 * N)  # 76: BC layer just outside the z >= 0.6 duct cut
PLANE_040 = int(0.4 * N)  # 51: BC layer just outside the z <= 0.4 duct cut
FLUID_CELLS = 27368  # duct fluid cells of both pipes at resolution 1 (measured)
# D3Q27_BC_All::GEO enum values (must match include/lbm3d/d3q27/bc.h)
GEO_FLUID = 0
GEO_INFLOW_MOMENT = 3
GEO_OUTFLOW_RIGHT_INTERP = 8

INLET_REPORT_RE = re.compile(r"plane \(axis=(\d+) sign=([+-]\d+) offset=(\d+)\): authored=(\d+) discovered=(\d+) cells=(\d+)")
OUTFLOW_PLANE_RE = re.compile(r"plane \(axis=(\d+) sign=([+-]\d+) offset=(\d+)\): cells=(\d+)")
INLET_FLUX_RE = re.compile(r"inlet_region_flux\[(\d+)\]\s*=\s*([-\d.e+]+)")
INLET_TARGET_RE = re.compile(r"inlet_region_target\[(\d+)\]\s*=\s*([-\d.e+]+)")
INLET_FLOW_RATE_RE = re.compile(r"inlet_flow_rate\[(\d+)\]\s*=\s*([-\d.e+]+)\s*m\^3/s")
INLET_MASS_RE = re.compile(r"inlet_mass_flux\[(\d+)\]\s*=\s*([-\d.e+]+)")
# physical volumetric flow rate per lattice flux unit at resolution 1: dx^3/dt
PHYSICAL_FLOW_SCALE = 1.5625e-9
# physical velocity per lattice velocity unit at resolution 1: dx/dt
PHYSICAL_VELOCITY_SCALE = 25.6
OUTFLOW_FLUX_RE = re.compile(r"outflow_flux\[(\d+)\]\s*=\s*([-\d.e+]+)")
OUTFLOW_MASS_RE = re.compile(r"outflow_mass_flux\[(\d+)\]\s*=\s*([-\d.e+]+)")
FLUX_BALANCE_RE = re.compile(r"flux_balance\s*=\s*([-\d.e+]+)")


class SimRun:
    """Captured output of the X-junction simulation run."""

    def __init__(self, directory: pathlib.Path, stdout: str) -> None:
        self.directory = directory
        self.stdout = stdout


def _pythonpath() -> str:
    """PYTHONPATH selecting pytnl_lbm from BUILD_DIR over the script's build fallback."""
    paths = [
        str(BUILD_DIR / "pytnl_lbm"),
        str(BUILD_DIR / "_deps" / "pytnl-build" / "src"),
    ]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    return os.pathsep.join(paths)


@pytest.fixture(scope="module")
def x_junction_results(workspace: pathlib.Path) -> SimRun:
    """Run the X-junction Python simulation once per module."""
    workdir = workspace / "x_junction"
    workdir.mkdir()
    stdout = run_sim(
        [
            sys.executable,
            str(PROJECT_ROOT / "sim_NSE" / "sim_x_junction.py"),
            "--adios-config",
            str(ADIOS_CONFIG),
            "--resolution",
            str(RESOLUTION),
            "--final-time",
            FINAL_TIME,
        ],
        workdir=workdir,
        env={"PYTHONPATH": _pythonpath()},
    )
    candidates = sorted(workdir.glob("results_sim_x_junction_py_res*_np*"))
    assert candidates, "the X-junction simulation produced no results directory"
    return SimRun(candidates[0], stdout)


@pytest.fixture(scope="module")
def x_junction_parabolic_results(workspace: pathlib.Path) -> SimRun:
    """Run the X-junction briefly with a parabolic profile and unequal flow rates."""
    workdir = workspace / "x_junction_parabolic"
    workdir.mkdir()
    stdout = run_sim(
        [
            sys.executable,
            str(PROJECT_ROOT / "sim_NSE" / "sim_x_junction.py"),
            "--adios-config",
            str(ADIOS_CONFIG),
            "--resolution",
            str(RESOLUTION),
            "--final-time",
            "2e-4",
            "--inflow-profile",
            "parabolic",
            "--flow-rate-r0",
            str(2.6 * PHYSICAL_FLOW_SCALE),
            "--flow-rate-r1",
            str(1.3 * PHYSICAL_FLOW_SCALE),
        ],
        workdir=workdir,
        env={"PYTHONPATH": _pythonpath()},
    )
    candidates = sorted(workdir.glob("results_sim_x_junction_py_res*_np*"))
    assert candidates, "the X-junction parabolic simulation produced no results directory"
    return SimRun(candidates[0], stdout)


class TestBoundaryReports:
    """The inlet region and interior outflow plane reports list the four mouths."""

    def test_inlet_region_plane_report(self, x_junction_results: SimRun) -> None:
        stdout = x_junction_results.stdout
        assert "inlet regions: per-plane discovery report" in stdout
        planes = {
            (int(axis), int(sign), int(offset)): (int(authored), int(discovered), int(cells))
            for axis, sign, offset, authored, discovered, cells in INLET_REPORT_RE.findall(stdout)
        }
        # measured at resolution 1: R0 on z = 76 (outward -z) and R1 on z = 51 (outward +z),
        # one authored inlet region of 52 cells each and no discovered complement
        assert planes == {
            (2, -1, PLANE_060): (1, 0, MOUTH_CELLS),
            (2, 1, PLANE_040): (1, 0, MOUTH_CELLS),
        }

    def test_outflow_interior_plane_report(self, x_junction_results: SimRun) -> None:
        stdout = x_junction_results.stdout
        assert "outflow regions: interior planes report" in stdout
        planes = {
            (int(axis), int(sign), int(offset)): int(cells) for axis, sign, offset, cells in OUTFLOW_PLANE_RE.findall(stdout)
        }
        # measured at resolution 1: B0 on y = 51 (outward +y) and B1 on y = 76 (outward -y),
        # 52 outflow cells each -- exactly the two interior mouth planes
        assert planes == {
            (1, 1, PLANE_040): MOUTH_CELLS,
            (1, -1, PLANE_060): MOUTH_CELLS,
        }


class TestInletRegionFluxes:
    """Both UNIFORM inlet regions impose their authored velocity on the mouth planes."""

    def test_flux_matches_target(self, x_junction_results: SimRun) -> None:
        stdout = x_junction_results.stdout
        fluxes = {int(k): float(v) for k, v in INLET_FLUX_RE.findall(stdout)}
        targets = {int(k): float(v) for k, v in INLET_TARGET_RE.findall(stdout)}
        flow_rates = {int(k): float(v) for k, v in INLET_FLOW_RATE_RE.findall(stdout)}
        assert fluxes.keys() == targets.keys() == flow_rates.keys() == {0, 1}, (
            f"expected inlet_region_flux/target/flow_rate lines for inlet regions 0 and 1, got {fluxes} / {targets}"
        )
        # measured at resolution 1, final time 2e-3: relative error 1.5e-8 in both patterns;
        # design cap 1e-3
        for k in (0, 1):
            rel = abs(fluxes[k] - targets[k]) / abs(targets[k])
            assert rel <= 1e-3, (
                f"inlet_region_flux[{k}]={fluxes[k]:.6e} deviates from target "
                f"{targets[k]:.6e} by {rel:.2e} (tol=1e-3, measured <1e-7)"
            )
            assert flow_rates[k] == pytest.approx(2.6 * PHYSICAL_FLOW_SCALE, rel=1e-12)


class TestOutflowFluxesAndMassBalance:
    """The two outflow regions release the flow symmetrically and conserve mass."""

    def test_outflow_fluxes_symmetric(self, x_junction_results: SimRun) -> None:
        stdout = x_junction_results.stdout
        fluxes = {int(k): float(v) for k, v in OUTFLOW_FLUX_RE.findall(stdout)}
        assert fluxes.keys() == {0, 1}, f"expected outflow_flux lines for outflow regions 0 and 1, got {fluxes}"
        # measured at resolution 1, final time 2e-3: both outflow fluxes are positive and
        # equal to 8 printed digits (3.40079895) in both patterns; design cap 1e-6
        assert all(v > 0 for v in fluxes.values()), f"expected positive outflow fluxes, got {fluxes}"
        assert abs(fluxes[0] - fluxes[1]) <= 1e-6 * abs(fluxes[0]), f"outflow fluxes are not symmetric: {fluxes}"

    def test_mass_flux_balance(self, x_junction_results: SimRun) -> None:
        stdout = x_junction_results.stdout
        inlet_mass = {int(k): float(v) for k, v in INLET_MASS_RE.findall(stdout)}
        outflow_mass = {int(k): float(v) for k, v in OUTFLOW_MASS_RE.findall(stdout)}
        balance = float(FLUX_BALANCE_RE.findall(stdout)[-1])
        assert inlet_mass.keys() == outflow_mass.keys() == {0, 1}, (
            f"expected inlet_mass_flux/outflow_mass_flux lines for regions 0 and 1, got {inlet_mass} / {outflow_mass}"
        )
        assert all(v > 0 for v in inlet_mass.values()), f"expected positive inlet mass fluxes, got {inlet_mass}"
        assert all(v > 0 for v in outflow_mass.values()), f"expected positive outflow mass fluxes, got {outflow_mass}"
        # measured at resolution 1, final time 2e-3: mass-flux imbalance 4.3e-3 in both patterns
        # (the velocity fluxes differ by ~31% because the moment BC imposes the inlet velocity at
        # the local density while the outflow BC pins the outlet density to 1); design cap 2e-2
        assert balance <= 2e-2, f"flux_balance={balance:.2e} (tol=2e-2, measured 4.3e-3)"


class TestAdiosOutput:
    """The regular ADIOS2 3D output carries the final fields and the wall map."""

    def test_last_step_fields_and_wall_map(self, x_junction_results: SimRun) -> None:
        bp_path = x_junction_results.directory / "output_3D.bp"
        data = read_last_step(
            bp_path,
            ["TIME", "wall", "lbm_density", "velocity_x", "velocity_y", "velocity_z"],
        )
        # ADIOS2 ImageData dimensions are {Z, Y, X}; every field covers the full cube
        assert data["wall"].shape == (N, N, N)
        assert all(data[name].shape == (N, N, N) for name in ("lbm_density", "velocity_x", "velocity_y", "velocity_z"))
        assert np.isfinite(data["lbm_density"]).all()
        values, counts = np.unique(data["wall"], return_counts=True)
        histogram = {int(value): int(count) for value, count in zip(values, counts, strict=True)}
        assert histogram[GEO_FLUID] == FLUID_CELLS
        assert histogram[GEO_INFLOW_MOMENT] == 2 * MOUTH_CELLS
        assert histogram[GEO_OUTFLOW_RIGHT_INTERP] == 2 * MOUTH_CELLS
        assert float(np.asarray(data["TIME"]).flat[0]) == pytest.approx(float(FINAL_TIME), abs=1e-6)

    def test_mouth_velocities(self, x_junction_results: SimRun) -> None:
        bp_path = x_junction_results.directory / "output_3D.bp"
        data = read_last_step(bp_path, ["wall", "velocity_y", "velocity_z"])
        wall = data["wall"]
        # R0 lies on z = PLANE_060 (inward +z) and R1 on z = PLANE_040 (inward -z);
        # the moment BC imposes the authored inflow velocity on the claimed cells
        r0 = wall[PLANE_060] == GEO_INFLOW_MOMENT
        r1 = wall[PLANE_040] == GEO_INFLOW_MOMENT
        assert int(r0.sum()) == int(r1.sum()) == MOUTH_CELLS
        assert float(np.mean(data["velocity_z"][PLANE_060][r0])) == pytest.approx(0.05 * PHYSICAL_VELOCITY_SCALE, abs=1e-6)
        assert float(np.mean(data["velocity_z"][PLANE_040][r1])) == pytest.approx(-0.05 * PHYSICAL_VELOCITY_SCALE, abs=1e-6)
        # B0 lies on y = PLANE_040 (outward +y) and B1 on y = PLANE_060 (outward -y);
        # measured at resolution 1: the developed profile has mean normal velocity
        # 0.0654 lattice units with the expected signs
        b0 = wall[:, PLANE_040, :] == GEO_OUTFLOW_RIGHT_INTERP
        b1 = wall[:, PLANE_060, :] == GEO_OUTFLOW_RIGHT_INTERP
        assert int(b0.sum()) == int(b1.sum()) == MOUTH_CELLS
        assert float(np.mean(data["velocity_y"][:, PLANE_040, :][b0])) == pytest.approx(
            0.0654 * PHYSICAL_VELOCITY_SCALE, rel=1e-2
        )
        assert float(np.mean(data["velocity_y"][:, PLANE_060, :][b1])) == pytest.approx(
            -0.0654 * PHYSICAL_VELOCITY_SCALE, rel=1e-2
        )


class TestParabolicInflowAndFlowRates:
    """PARABOLIC inflow and independent per-mouth flow rates are imposed exactly."""

    def test_profile_targets_and_fluxes(self, x_junction_parabolic_results: SimRun) -> None:
        stdout = x_junction_parabolic_results.stdout
        assert "inlet profile: parabolic" in stdout
        fluxes = {int(k): float(v) for k, v in INLET_FLUX_RE.findall(stdout)}
        targets = {int(k): float(v) for k, v in INLET_TARGET_RE.findall(stdout)}
        flow_rates = {int(k): float(v) for k, v in INLET_FLOW_RATE_RE.findall(stdout)}
        assert fluxes.keys() == targets.keys() == flow_rates.keys() == {0, 1}
        for k, expected in ((0, 2.6), (1, 1.3)):
            assert targets[k] == pytest.approx(expected, rel=1e-12)
            assert flow_rates[k] == pytest.approx(expected * PHYSICAL_FLOW_SCALE, rel=1e-12)
            rel = abs(fluxes[k] - targets[k]) / abs(targets[k])
            assert rel <= 1e-3, (
                f"inlet_region_flux[{k}]={fluxes[k]:.6e} deviates from target {targets[k]:.6e} by {rel:.2e} (tol=1e-3)"
            )

    def test_parabolic_mouth_velocities(self, x_junction_parabolic_results: SimRun) -> None:
        bp_path = x_junction_parabolic_results.directory / "output_3D.bp"
        data = read_last_step(bp_path, ["wall", "velocity_z"])
        wall = data["wall"]
        vz = data["velocity_z"]
        r0 = wall[PLANE_060] == GEO_INFLOW_MOMENT
        r1 = wall[PLANE_040] == GEO_INFLOW_MOMENT
        assert int(r0.sum()) == int(r1.sum()) == MOUTH_CELLS
        v0 = vz[PLANE_060][r0]
        v1 = vz[PLANE_040][r1]
        assert float(np.sum(v0)) == pytest.approx(2.6 * PHYSICAL_VELOCITY_SCALE, rel=1e-6)
        assert float(np.sum(v1)) == pytest.approx(-1.3 * PHYSICAL_VELOCITY_SCALE, rel=1e-6)
        assert float(np.mean(v0)) == pytest.approx(0.05 * PHYSICAL_VELOCITY_SCALE, abs=1e-6)
        assert float(np.mean(v1)) == pytest.approx(-0.025 * PHYSICAL_VELOCITY_SCALE, abs=1e-6)
        # the product paraboloid peaks above the mean and stays inward everywhere
        assert float(np.min(v0)) > 0.0
        assert float(np.max(v0)) > 1.5 * float(np.mean(v0))
        assert float(np.max(v1)) < 0.0
        assert float(np.min(v1)) < 1.5 * float(np.mean(v1))
