"""Python twin of sim_inlet_regions.cu: square channel with an authored parabolic
inlet region on the interior plane x=1, driven through the pytnl_lbm
bindings (uses the inlet-region-capable State_SP_D3Q27_CUM_InletRegions).

At the final time the script integrates the axial velocity over the inlet region
cells and prints inlet_region_flux and its relative error against the authored
target flux, exactly like the C++ sim. The initial and final 3D fields are
written in the regular ADIOS2 format to ``results_<id>/output_3D.bp`` (variables
``lbm_density``, ``velocity_x``, ``velocity_y``, ``velocity_z``; velocities in
physical units).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytnl
import pytnl._containers
from mpi4py import MPI

PROJECT_DIR = Path(__file__).parent.parent

sys.path.append(str(PROJECT_DIR / "build/_deps/pytnl-build/src"))
sys.path.append(str(PROJECT_DIR / "build/pytnl_lbm/"))

from pytnl_lbm import (  # noqa: E402
    OUT3D,
    PRINT,
    PROBE1,
    InletRegionsState,
    Lattice_3_double_long,
    LBM_BLOCK_SP_D3Q27_CUM_InletRegions,
    ProfileType,
    UniformDataWriter,
    addInletRegion,
    execute,
    finalizeInletRegions,
    getMacroView,
    macro_view_SP_D3Q27_CUM_ConstInflow,
)
from pytnl_lbm import State_SP_D3Q27_CUM_InletRegions as State  # noqa: E402


# Define the StateLocal class in Python
class StateLocal(State):
    def __init__(
        self,
        id: str,
        communicator: MPI.Intracomm,
        lat: Lattice_3_double_long,
        adiosConfigPath: str = "adios2.xml",
    ) -> None:
        super().__init__(id, communicator, lat, adiosConfigPath)
        self.regions = InletRegionsState()
        # authored target flux through the inlet region (unit cell area), resolved
        # by sim() before execute() starts reset()
        self.inlet_region_flux = 0.0
        # inlet region cross-section bounds on y/z (fluid interior of the channel),
        # resolved from the lattice in setupBoundaries
        self.open_lo = 2
        self.open_hi_y = 0
        self.open_hi_z = 0

    def setupBoundaries(self) -> None:
        nse = self.nse
        lat = nse.lat
        self.open_hi_y = lat.global_.y - 3
        self.open_hi_z = lat.global_.z - 3

        # base imposed velocity (unit base that PARABOLIC shapes through the
        # precomputed site velocities)
        for block in nse.blocks:
            block.data.inflow_vx = 1

        lat_t = State.lat_t
        addInletRegion(
            nse,
            self.regions,
            0,
            -1,
            1,
            lat_t.CoordinatesType((1, self.open_lo, self.open_lo)),
            lat_t.CoordinatesType((1, self.open_hi_y, self.open_hi_z)),
            ProfileType.PARABOLIC,
            self.inlet_region_flux,
        )

        nse.setBoundaryX(lat.global_.x - 2, nse.BC.GEO_OUTFLOW_RIGHT_INTERP)  # right

        nse.setBoundaryZ(1, nse.BC.GEO_WALL)  # bottom
        nse.setBoundaryZ(lat.global_.z - 2, nse.BC.GEO_WALL)  # top
        nse.setBoundaryY(1, nse.BC.GEO_WALL)  # front
        nse.setBoundaryY(lat.global_.y - 2, nse.BC.GEO_WALL)  # back

        # extra layer needed due to A-A pattern
        nse.setBoundaryX(0, nse.BC.GEO_NOTHING)  # left
        nse.setBoundaryX(lat.global_.x - 1, nse.BC.GEO_NOTHING)  # right
        nse.setBoundaryZ(0, nse.BC.GEO_NOTHING)  # bottom
        nse.setBoundaryZ(lat.global_.z - 1, nse.BC.GEO_NOTHING)  # top
        nse.setBoundaryY(0, nse.BC.GEO_NOTHING)  # front
        nse.setBoundaryY(lat.global_.y - 1, nse.BC.GEO_NOTHING)  # back

        finalizeInletRegions(nse, self.regions)

    def getOutputDataNames(self) -> list[str]:
        # return all quantity names used in outputData
        return [
            "lbm_density",
            "velocity_x",
            "velocity_y",
            "velocity_z",
        ]

    def outputData(
        self,
        writer: UniformDataWriter,
        block: LBM_BLOCK_SP_D3Q27_CUM_InletRegions,
        begin: pytnl._containers.StaticVector_3_int,
        end: pytnl._containers.StaticVector_3_int,
    ) -> None:
        # DistributedNDArray: cannot use NumPy's array directly because it
        # does not work with overlaps. Note that UniformDataWriter may write
        # data from overlaps to hide visual gaps between blocks in ParaView.
        use_distributed_view = hasattr(block.hmacro, "getLocalView")
        # Non-distributed computing: use NumPy's array directly
        hmacro_np = None if use_distributed_view else np.from_dlpack(block.hmacro)  # pyright: ignore[reportArgumentType,reportAssignmentType]

        def get_macro_view(macro: int) -> np.ndarray | macro_view_SP_D3Q27_CUM_ConstInflow:
            if use_distributed_view:
                return getMacroView(block.hmacro, int(macro))
            assert hmacro_np is not None
            return hmacro_np[macro, :, :, :]

        writer.write("lbm_density", get_macro_view(self.nse.MACRO.e_rho), begin, end)
        velocity_scale = self.nse.lat.lbm2physVelocity(1.0)
        writer.write("velocity_x", get_macro_view(self.nse.MACRO.e_vx), velocity_scale, begin, end)
        writer.write("velocity_y", get_macro_view(self.nse.MACRO.e_vy), velocity_scale, begin, end)
        writer.write("velocity_z", get_macro_view(self.nse.MACRO.e_vz), velocity_scale, begin, end)

    def AfterSimFinished(self) -> None:
        # final-time check: the PROBE1 counter keeps the device macro current;
        # refresh the host copy and integrate the axial velocity over the
        # inlet region cells (the moment BC imposes exactly the authored paraboloid
        # there, so the flux approaches the amplitude)
        nse = self.nse
        nse.copyMacroToHost()

        local_flux = 0.0
        e_vx = int(nse.MACRO.e_vx)
        for block in nse.blocks:
            if not block.isLocalX(1):
                continue
            vx = getMacroView(block.hmacro, e_vx)
            for j in range(self.open_lo, self.open_hi_y + 1):
                for k in range(self.open_lo, self.open_hi_z + 1):
                    if block.isLocalIndex(1, j, k):
                        local_flux += vx[1, j, k]

        flux = MPI.COMM_WORLD.allreduce(local_flux, op=MPI.SUM)
        rel_error = abs(flux - self.inlet_region_flux) / abs(self.inlet_region_flux) if self.inlet_region_flux != 0 else 0.0
        if nse.rank == 0:
            print(f"inlet_region_flux = {flux:.8e}")
            print(f"flux_rel_error = {rel_error:.8e}")

        super().AfterSimFinished()


# Define the simulation function in Python
def sim(adiosConfigPath: str = "adios2.xml", RESOLUTION: int = 1, final_time: float = 1.0) -> None:
    point_t = State.point_t
    lat_t = State.lat_t

    block_size = 32
    X = 128 * RESOLUTION  # width in pixels
    Y = block_size * RESOLUTION  # height in pixels --- top and bottom walls 1px
    Z = Y  # height in pixels --- top and bottom walls 1px
    LBM_VISCOSITY = 1e-4
    PHYS_HEIGHT = 0.41  # [m] domain height (physical)
    PHYS_VISCOSITY = 1.5e-5  # [m^2/s] fluid viscosity
    PHYS_DL = PHYS_HEIGHT / (Y - 2)
    PHYS_DT = LBM_VISCOSITY / PHYS_VISCOSITY * PHYS_DL * PHYS_DL
    PHYS_ORIGIN = point_t((0.0, 0.0, 0.0))

    # PHYS_VELOCITY is the target centerline (peak) velocity of the paraboloid
    PHYS_VELOCITY = 1.0

    # Initialize the lattice
    lat = lat_t()
    lat.global_ = lat_t.CoordinatesType((X, Y, Z))
    lat.physOrigin = PHYS_ORIGIN
    lat.physDl = PHYS_DL
    lat.physDt = PHYS_DT
    lat.physViscosity = PHYS_VISCOSITY

    state_id = f"sim_inlet_regions_py_res{RESOLUTION:02d}_np{MPI.COMM_WORLD.size:03d}"
    state = StateLocal(state_id, MPI.COMM_WORLD, lat, adiosConfigPath)

    if not state.canCompute():
        return

    # Problem parameters
    u_peak_lbm = lat.phys2lbmVelocity(PHYS_VELOCITY)
    Re = PHYS_VELOCITY * PHYS_HEIGHT / PHYS_VISCOSITY
    Ma = u_peak_lbm * 3**0.5

    # authored amplitude = target flux through the inlet region: the peak velocity
    # times the sum of the cell-centered paraboloid weights over the inlet region
    # cross-section (mirrors the C++ sim's accumulation)
    open_lo = 2
    open_hi_y = Y - 3
    open_hi_z = Z - 3
    nu = open_hi_y - open_lo + 1
    nv = open_hi_z - open_lo + 1
    weight_sum = 0.0
    for k in range(open_lo, open_hi_z + 1):
        eta = (k - open_lo + 0.5) / nv
        w_z = 1 - (2 * eta - 1) ** 2
        for j in range(open_lo, open_hi_y + 1):
            xi = (j - open_lo + 0.5) / nu
            weight_sum += (1 - (2 * xi - 1) ** 2) * w_z
    state.inlet_region_flux = u_peak_lbm * weight_sum

    print(f"PHYS_VELOCITY (centerline) = {PHYS_VELOCITY:e} m/s")
    print(f"authored inlet region flux = {state.inlet_region_flux:e}")
    print(f"Re = {Re:e} (based on centerline velocity and channel height)")
    print(f"Ma = {Ma:e} (based on lattice centerline velocity, c_s = 1/sqrt(3))")

    # Set up simulation parameters
    state.nse.physFinalTime = final_time
    state.cnt[PRINT].period = 0.1
    # the PROBE1 cadence keeps the device macro fresh; OUT3D writes the initial
    # and final 3D fields in the regular ADIOS2 format
    state.cnt[PROBE1].period = 0.1
    state.cnt[OUT3D].period = final_time

    execute(state)


# Define the main function
def main() -> None:
    parser = argparse.ArgumentParser(description="Square channel with an authored parabolic inflow on plane x=1.")
    parser.add_argument(
        "--adios-config",
        type=str,
        default="adios2.xml",
        help="path to ADIOS2 configuration file (default: %(default)s)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=1,
        help="resolution of the lattice (default: %(default)s)",
    )
    parser.add_argument(
        "--final-time",
        type=float,
        default=1.0,
        help="final time of the simulation in physical units (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.resolution < 1:
        raise ValueError("CLI error: resolution must be at least 1")
    if args.final_time <= 0:
        raise ValueError("CLI error: final-time must be positive")

    sim(args.adios_config, args.resolution, args.final_time)


if __name__ == "__main__":
    main()
