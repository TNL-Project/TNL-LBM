"""X-junction of two serpentine ducts in a cube, driven through the pytnl_lbm
bindings (general BC interface of the inlet-region-capable
State_SP_D3Q27_CUM_InletRegions).

The unit cube [0, 1]^3 carries two immersed circular ducts of radius r: a cell
is fluid when its center lies within r of the clipped serpentine centerline.
Cell i has its center at (i + 0.5) / N and spans [i / N, (i + 1) / N]; every
predicate below is evaluated at the cell center.

- RED inflow pipe in the plane y = 0.5: a double-U serpentine in the x-z plane
  with legs along z at x = 0.05, 0.5, 0.95 and two U-turns of radius 0.225 bulging
  to z = 0.95 and z = 0.05 (the cube is the tight bounding box of the pipes,
  leaving one wall and one ghost layer at resolution 1). Both RED mouths are
  authored inlet regions on interior planes: R0 on the plane z = 0.6 at
  (x = 0.05, y = 0.5) with outward normal -z and R1 on the plane z = 0.4 at
  (x = 0.95, y = 0.5) with outward normal +z. The authored claim rect is the
  tangential bounding box of the round footprint; its corners outside the disc
  are restored to wall (dead claims).
- BLUE outflow pipe: the RED shape rotated by +90 degrees about the x-axis
  through the cube center, (x, y, z) -> (x, 1 - z, y), i.e. a serpentine in the
  x-y plane at z = 0.5. Both BLUE mouths are interior outflow regions tagged
  GEO_OUTFLOW_RIGHT_INTERP whose face is detected at runtime: B0 on the plane
  y = 0.4 at (x = 0.05, z = 0.5) with outward normal +y and B1 on the plane
  y = 0.6 at (x = 0.95, z = 0.5) with outward normal -y.

The pipes meet only in the central X-junction at (0.5, 0.5, 0.5). Both inlet
regions share the profile selected by ``--inflow-profile uniform|parabolic``
(default uniform) and take independent target volumetric flow rates in physical
units (m^3/s) via ``--flow-rate-r0`` and ``--flow-rate-r1``; each defaults to the
uniform lattice-velocity 0.05 times the mouth cell count times dx^3/dt
(4.0625e-9 m^3/s at resolution 1). The rates are rescaled to lattice flux units
before the simulation. UNIFORM converts the lattice rate to the mean imposed
velocity, while PARABOLIC passes the positive target inward lattice flux and
shapes the velocity with the binding's product paraboloid. Different flow rates make the two RED
streams collide asymmetrically in the junction before leaving through the two
BLUE mouths.

At the final time the script integrates the normal velocity over the four mouth
footprints and prints the flux of every inlet region with its target and the
flux of every outflow region. The mass flux rho * v is integrated as well:
it is the conserved quantity of the weakly compressible model, because the
moment BC imposes the inlet velocity at the local density while the outflow BC
pins the outlet density to 1, so the steady-state velocity fluxes disagree by
the density ratio across the serpentine. ``flux_balance`` is the relative
mass-flux defect between the two inlet regions and the two outflow regions.
The initial and final 3D fields are written in the regular ADIOS2 format to
``results_<id>/output_3D.bp`` (variables ``lbm_density`` and ``wall``, plus
``velocity_x``, ``velocity_y``, ``velocity_z`` in physical units (m/s));
``sim_x_junction_plot.py`` renders streamlines and the crossing slice from that
file.
"""

import argparse
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass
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

BLOCK_SIZE = 32  # the lattice dimensions must be a multiple of it
DUCT_RADIUS = 0.03125  # radius of the circular duct cross-section (4 cells radius, 8 across at resolution 1)
DEFAULT_INFLOW_VELOCITY = 0.05  # default mean inflow velocity in lattice units

Cell = tuple[int, int, int]


@dataclass(frozen=True)
class Mouth:
    """Cell footprint of one duct end on a single interior plane.

    ``axis``/``sign``/``offset`` identify the plane (axis 0/1/2 = x/y/z, sign is
    the outward normal pointing away from the fluid); ``footprint`` holds the
    crossed cross-section cells on the plane and ``lo``/``hi`` its tangential
    bounding rect (both lie on the plane).
    """

    name: str
    axis: int
    sign: int
    offset: int
    footprint: tuple[Cell, ...]
    lo: Cell
    hi: Cell

    @property
    def cells(self) -> int:
        """Number of cells in the footprint."""
        return len(self.footprint)

    @property
    def inward(self) -> int:
        """Cell index along the axis of the fluid layer adjacent to the plane."""
        return self.offset - self.sign

    @property
    def outward(self) -> int:
        """Cell index along the axis of the one-cell layer outside the duct."""
        return self.offset + self.sign

    def layer_cells(self, plane: int) -> Iterator[Cell]:
        """Iterate the footprint cells shifted to ``plane`` along the axis."""
        for x, y, z in self.footprint:
            cell = [x, y, z]
            cell[self.axis] = plane
            yield (cell[0], cell[1], cell[2])

    def rect_cells(self) -> Iterator[Cell]:
        """Iterate the tangential bounding rect of the footprint on its plane."""
        for x in range(self.lo[0], self.hi[0] + 1):
            for y in range(self.lo[1], self.hi[1] + 1):
                for z in range(self.lo[2], self.hi[2] + 1):
                    yield (x, y, z)


class SerpentineJunction:
    """Voxelized X-junction of two serpentine ducts on the unit cube.

    Pure cell-index arithmetic without any lattice state: it builds the fluid
    cell sets of both ducts and the four mouth footprints, and it checks the
    geometry invariants (complete mouth footprints, the single central crossing,
    wall clearance between the ducts away from it, mouths strictly inside the
    domain) before the simulation stamps any tag.
    """

    MARGIN = 0.05  # centerline extreme distance from the cube faces (tight bbox at resolution 1)
    LEG_X = (MARGIN, 0.5, 1.0 - MARGIN)  # centerline x of the three legs
    RADIUS = (0.5 - MARGIN) / 2  # U-turn radius spanning the gap between adjacent legs
    TRIM = 0.6  # mouth coordinate of leg 1 (the leg 3 mouth lies at 1 - TRIM)
    # (x, z) of the two U-turns: the outer arc apex sits MARGIN from the cube face
    TURN_CENTERS = ((MARGIN + RADIUS, 1.0 - MARGIN - RADIUS), (0.5 + RADIUS, MARGIN + RADIUS))
    AXIS_X, AXIS_Y, AXIS_Z = 0, 1, 2

    def __init__(self, n: int, radius: float) -> None:
        self.n = n
        self.radius = radius
        self.red_cells: set[Cell] = set()
        self.blue_cells: set[Cell] = set()
        self.inlet_mouths: list[Mouth] = []
        self.outflow_mouths: list[Mouth] = []
        # cell ranges of the central crossing (leg 2 cross-section of both pipes)
        center_range = self._cell_range(0.5 - radius, 0.5 + radius)
        self.crossing_box = (center_range, center_range, center_range)
        self._build_cells()
        self._build_mouths()
        self._check_invariants()

    # Cell-index helpers: the cell containing coordinate c has index c * n

    def _center(self, i: int) -> float:
        return (i + 0.5) / self.n

    def _cell_index(self, c: float) -> int:
        return int(c * self.n)

    def _cell_range(self, c_lo: float, c_hi: float) -> tuple[int, int]:
        """First and last cell index whose center lies within [c_lo, c_hi]."""
        lo = 0
        while self._center(lo) < c_lo:
            lo += 1
        hi = self.n - 1
        while self._center(hi) > c_hi:
            hi -= 1
        return lo, hi

    def _inside_leg(self, x: float, y: float, z: float, leg_x: float, z_lo: float, z_hi: float) -> bool:
        """Point lies within a circular cross-section of the leg running along z at x = leg_x for z in [z_lo, z_hi]."""
        return z_lo <= z <= z_hi and (x - leg_x) ** 2 + (y - 0.5) ** 2 <= self.radius * self.radius

    def _inside_turn(self, x: float, y: float, z: float, turn: int) -> bool:
        """Point lies within a circular cross-section of the U-turn ``turn`` (0 bulges to +z, 1 to -z)."""
        radius = self.RADIUS
        cx, cz = self.TURN_CENTERS[turn]
        if (z - cz) * (1 if turn == 0 else -1) < 0:
            return False  # outside the angular range of the semicircle
        rho = math.hypot(x - cx, z - cz)
        return (y - 0.5) ** 2 + (rho - radius) ** 2 <= self.radius * self.radius

    def red_footprint(self, x: float, y: float, z: float) -> bool:
        """RED centerline neighborhood: the point lies within a circular cross-section of the tube."""
        leg_x = self.LEG_X
        trim = self.TRIM
        z_bottom = self.TURN_CENTERS[1][1]
        z_top = self.TURN_CENTERS[0][1]
        # leg 1 (x = LEG_X[0], z TRIM..z_top), leg 2 (x = 0.5, z z_bottom..z_top),
        # leg 3 (x = LEG_X[2], z z_bottom..1 - TRIM)
        if self._inside_leg(x, y, z, leg_x[0], trim, z_top):
            return True
        if self._inside_leg(x, y, z, leg_x[1], z_bottom, z_top):
            return True
        if self._inside_leg(x, y, z, leg_x[2], z_bottom, 1.0 - trim):
            return True
        # U-turns: semicircles centered at TURN_CENTERS[0] bulging to +z and TURN_CENTERS[1] bulging to -z
        return self._inside_turn(x, y, z, 0) or self._inside_turn(x, y, z, 1)

    def _build_cells(self) -> None:
        """Fluid cells of both ducts: circular cross-sections voxelized around the RED centerline."""
        xy_range = self._cell_range(self.MARGIN - self.radius, 1.0 - self.MARGIN + self.radius)
        y_range = self._cell_range(0.5 - self.radius, 0.5 + self.radius)
        for x_idx in range(xy_range[0], xy_range[1] + 1):
            x = self._center(x_idx)
            for z_idx in range(xy_range[0], xy_range[1] + 1):
                z = self._center(z_idx)
                for y_idx in range(y_range[0], y_range[1] + 1):
                    if self.red_footprint(x, self._center(y_idx), z):
                        self.red_cells.add((x_idx, y_idx, z_idx))
        # BLUE: the RED map (x, y, z) -> (x, 1 - z, y) is a rigid rotation, so it preserves
        # the circular cross-section
        self.blue_cells = {(x_idx, self.n - 1 - z_idx, y_idx) for x_idx, y_idx, z_idx in self.red_cells}

    def _disc_cells(self, axis: int, offset: int, cu: float, cv: float) -> tuple[Cell, ...]:
        """Circular mouth cells on the plane (axis, offset), centered at (cu, cv) on the tangential axes."""
        tangential = [d for d in range(3) if d != axis]
        u, v = tangential[0], tangential[1]
        u_range = self._cell_range(cu - self.radius, cu + self.radius)
        v_range = self._cell_range(cv - self.radius, cv + self.radius)
        radius_sq = self.radius * self.radius
        cells: list[Cell] = []
        for iu in range(u_range[0], u_range[1] + 1):
            du = self._center(iu) - cu
            for iv in range(v_range[0], v_range[1] + 1):
                dv = self._center(iv) - cv
                if du * du + dv * dv <= radius_sq:
                    index = [0, 0, 0]
                    index[axis] = offset
                    index[u] = iu
                    index[v] = iv
                    cells.append((index[0], index[1], index[2]))
        return tuple(cells)

    def _make_mouth(self, name: str, axis: int, sign: int, offset: int, cu: float, cv: float) -> Mouth:
        footprint = self._disc_cells(axis, offset, cu, cv)
        lo = (min(c[0] for c in footprint), min(c[1] for c in footprint), min(c[2] for c in footprint))
        hi = (max(c[0] for c in footprint), max(c[1] for c in footprint), max(c[2] for c in footprint))
        return Mouth(name, axis, sign, offset, footprint, lo, hi)

    def _build_mouths(self) -> None:
        leg_x = self.LEG_X
        trim = self.TRIM
        plane_trim = self._cell_index(trim)
        plane_1_trim = self._cell_index(1.0 - trim)
        # RED inlet regions: plane z = TRIM at x = LEG_X[0] (fluid towards +z) and plane z = 1 - TRIM
        # at x = LEG_X[2] (fluid towards -z); sign is the outward normal
        self.inlet_mouths = [
            self._make_mouth("R0", self.AXIS_Z, -1, plane_trim, leg_x[0], 0.5),
            self._make_mouth("R1", self.AXIS_Z, 1, plane_1_trim, leg_x[2], 0.5),
        ]
        # BLUE outflow regions: plane y = 1 - TRIM at x = LEG_X[0] (fluid towards -y) and plane y = TRIM
        # at x = LEG_X[2] (fluid towards +y)
        self.outflow_mouths = [
            self._make_mouth("B0", self.AXIS_Y, 1, plane_1_trim, leg_x[0], 0.5),
            self._make_mouth("B1", self.AXIS_Y, -1, plane_trim, leg_x[2], 0.5),
        ]

    # Geometry invariants (every violation raises before any map stamp)

    def _crossing_distance(self, cell: Cell) -> int:
        """Chebyshev distance of a cell from the crossing box (0 inside)."""
        return max(max(self.crossing_box[d][0] - cell[d], cell[d] - self.crossing_box[d][1], 0) for d in range(3))

    def _check_mouth(self, mouth: Mouth, cells: set[Cell]) -> None:
        """The mouth footprint is a complete duct cross-section and lies strictly inside the domain."""
        sizes = [mouth.hi[d] - mouth.lo[d] + 1 for d in range(3) if d != mouth.axis]
        if min(sizes) < 2:
            raise RuntimeError(f"mouth {mouth.name} bounding rect has {sizes} cells per tangential side, expected at least 2")
        indices = [*mouth.lo, *mouth.hi, mouth.inward, mouth.outward]
        if min(indices) < 1 or max(indices) > self.n - 2:
            raise RuntimeError(f"mouth {mouth.name} touches the ghost frame of the domain")
        missing = [cell for cell in mouth.layer_cells(mouth.inward) if cell not in cells]
        if missing:
            raise RuntimeError(
                f"mouth {mouth.name} footprint is not a complete duct cross-section: {len(missing)} cells are not fluid"
            )

    def _check_crossing(self) -> None:
        """The ducts overlap only in the central leg-2 crossing and stay one wall cell apart away from it."""
        cx, cy, cz = self.crossing_box
        radius_sq = self.radius * self.radius
        expected = {
            (x, y, z)
            for x in range(cx[0], cx[1] + 1)
            for y in range(cy[0], cy[1] + 1)
            for z in range(cz[0], cz[1] + 1)
            if (self._center(x) - 0.5) ** 2 + (self._center(y) - 0.5) ** 2 <= radius_sq
            and (self._center(x) - 0.5) ** 2 + (self._center(z) - 0.5) ** 2 <= radius_sq
        }
        overlap = self.red_cells & self.blue_cells
        if overlap != expected:
            raise RuntimeError(f"the ducts overlap in {len(overlap)} cells but the central crossing has {len(expected)} cells")
        # cells next to the crossing box form the junction itself; everywhere else no RED cell
        # (including the RED mouth planes) may share a D3Q27 link with a BLUE cell
        # (including the BLUE mouth planes and their outward layers)
        red = self.red_cells | {cell for mouth in self.inlet_mouths for cell in mouth.footprint}
        blue = self.blue_cells | {
            cell
            for mouth in self.outflow_mouths
            for plane in (mouth.offset, mouth.outward)
            for cell in mouth.layer_cells(plane)
        }
        far_blue = {cell for cell in blue if self._crossing_distance(cell) > 1}
        for cell in red:
            if self._crossing_distance(cell) <= 1:
                continue
            for neighbor in self._neighbors26(cell):
                if neighbor in far_blue:
                    raise RuntimeError(f"RED cell {cell} touches BLUE cell {neighbor} away from the crossing")

    @staticmethod
    def _neighbors26(cell: Cell) -> Iterator[Cell]:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx or dy or dz:
                        yield (cell[0] + dx, cell[1] + dy, cell[2] + dz)

    def _check_invariants(self) -> None:
        for mouth in self.inlet_mouths:
            self._check_mouth(mouth, self.red_cells)
        for mouth in self.outflow_mouths:
            self._check_mouth(mouth, self.blue_cells)
        self._check_crossing()
        edge = [cell for cell in self.red_cells | self.blue_cells if 0 in cell or self.n - 1 in cell]
        if edge:
            raise RuntimeError(f"{len(edge)} duct cells sit on the outermost layer reserved for the ghost frame")

    def summary(self) -> str:
        """One line with the lattice size, the duct radius and the four mouth planes."""
        r0, r1 = self.inlet_mouths
        b0, b1 = self.outflow_mouths
        return (
            f"N = {self.n} cells per side, duct radius = {self.radius} ({r0.cells} cells per mouth), "
            f"mouth planes: R0 z = {r0.offset}, R1 z = {r1.offset}, B0 y = {b0.offset}, B1 y = {b1.offset}"
        )


# Define the StateLocal class in Python
class StateLocal(State):
    def __init__(
        self,
        id: str,
        communicator: MPI.Intracomm,
        lat: Lattice_3_double_long,
        adiosConfigPath: str = "adios2.xml",
        geometry: SerpentineJunction | None = None,
    ) -> None:
        super().__init__(id, communicator, lat, adiosConfigPath)
        self.regions = InletRegionsState()
        # inlet profile and per-mouth target volumetric flow rates (lattice
        # flux units and physical m^3/s), resolved by sim() before execute()
        # starts reset()
        self.inlet_profile = ProfileType.UNIFORM
        self.inlet_flow_rates = [0.0, 0.0]
        self.inlet_flow_rates_physical = [0.0, 0.0]
        # voxelized duct geometry (identical on every rank)
        self.geometry = geometry if geometry is not None else SerpentineJunction(lat.global_.x, DUCT_RADIUS)

    def setupBoundaries(self) -> None:
        nse = self.nse
        lat = nse.lat
        bc = nse.BC
        geo = self.geometry

        nse.resetMap(bc.GEO_WALL)
        # extra layer needed due to A-A pattern (the ducts never reach it, checked in SerpentineJunction)
        nse.setBoundaryX(0, bc.GEO_NOTHING)  # left
        nse.setBoundaryX(lat.global_.x - 1, bc.GEO_NOTHING)  # right
        nse.setBoundaryY(0, bc.GEO_NOTHING)  # front
        nse.setBoundaryY(lat.global_.y - 1, bc.GEO_NOTHING)  # back
        nse.setBoundaryZ(0, bc.GEO_NOTHING)  # bottom
        nse.setBoundaryZ(lat.global_.z - 1, bc.GEO_NOTHING)  # top

        # carve both ducts out of the wall, then tag the BLUE mouths as interior
        # outflow regions whose outward one-cell layer becomes the ghost layer
        # the runtime face detection reads (the outward layers of the RED inlet
        # regions are carved from the wall by finalizeInletRegions below)
        fluid_cells = geo.red_cells | geo.blue_cells
        for block in nse.blocks:
            for cell in fluid_cells:
                block.setMap(*cell, bc.GEO_FLUID)
            for mouth in geo.outflow_mouths:
                for cell in mouth.footprint:
                    block.setMap(*cell, bc.GEO_OUTFLOW_RIGHT_INTERP)
                for cell in mouth.layer_cells(mouth.outward):
                    block.setMap(*cell, bc.GEO_NOTHING)

        self._setupInletRegions()

    def _setupInletRegions(self) -> None:
        nse = self.nse
        bc = nse.BC
        geo = self.geometry
        # PARABOLIC scales the DATA inflow defaults by the resolved profile
        # weights; both inlet planes are z planes, so the shared base points
        # along +z and the scale normalization uses its inward-normal
        # component (-mouth.sign * base_z)
        if self.inlet_profile == ProfileType.PARABOLIC:
            for block in nse.blocks:
                block.data.inflow_vz = 1
        lat_t = State.lat_t
        for k, mouth in enumerate(geo.inlet_mouths):
            flow_rate = self.inlet_flow_rates[k]
            # UNIFORM takes the mean imposed velocity; PARABOLIC takes the
            # positive target inward volumetric flux
            amplitude = flow_rate / mouth.cells if self.inlet_profile == ProfileType.UNIFORM else flow_rate
            addInletRegion(
                nse,
                self.regions,
                mouth.axis,
                mouth.sign,
                mouth.offset,
                lat_t.CoordinatesType(mouth.lo),
                lat_t.CoordinatesType(mouth.hi),
                self.inlet_profile,
                amplitude,
            )
            # the claim rect is the tangential bounding box of the round footprint:
            # restoring the corners to wall makes those claims dead (the wall stamp
            # wins over the claim; finalizeInletRegions skips claimed cells that are
            # not tagged as inflow)
            footprint = set(mouth.footprint)
            for block in nse.blocks:
                for cell in mouth.rect_cells():
                    if cell not in footprint:
                        block.setMap(*cell, bc.GEO_WALL)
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

    def mouth_flux(self, mouth: Mouth, mass: bool = False) -> float:
        """Normal velocity (or mass flux rho * v) summed over the local footprint cells."""
        macro_ids = (int(self.nse.MACRO.e_vx), int(self.nse.MACRO.e_vy), int(self.nse.MACRO.e_vz))
        rho_id = int(self.nse.MACRO.e_rho)
        local_flux = 0.0
        for block in self.nse.blocks:
            velocity = getMacroView(block.hmacro, macro_ids[mouth.axis])
            density = getMacroView(block.hmacro, rho_id) if mass else None
            for cell in mouth.footprint:
                if block.isLocalIndex(*cell):
                    value = velocity[cell]
                    if density is not None:
                        value *= density[cell]
                    local_flux += value
        return local_flux

    def AfterSimFinished(self) -> None:
        # final-time check: the PROBE1 counter keeps the device macro current;
        # refresh the host copy and integrate the normal velocity and the mass
        # flux rho * v over the four mouth footprints (the moment BC imposes the
        # authored velocity on the inlet region cells, so their velocity flux
        # meets the target; the outflow regions report whatever leaves the
        # junction). ``flux_balance`` tracks the mass flux: the moment BC
        # imposes the inlet velocity at the local density while the outflow BC
        # pins the outlet density to 1, so the velocity fluxes alone differ by
        # the density ratio across the serpentine at steady state.
        nse = self.nse
        nse.copyMacroToHost()
        geo = self.geometry

        # the mouth normal points outward: inlet regions draw fluid in against
        # it, outflow regions release fluid along it
        inlet_flux = [-mouth.sign * MPI.COMM_WORLD.allreduce(self.mouth_flux(mouth), op=MPI.SUM) for mouth in geo.inlet_mouths]
        outlet_flux = [
            mouth.sign * MPI.COMM_WORLD.allreduce(self.mouth_flux(mouth), op=MPI.SUM) for mouth in geo.outflow_mouths
        ]
        inlet_mass = [
            -mouth.sign * MPI.COMM_WORLD.allreduce(self.mouth_flux(mouth, mass=True), op=MPI.SUM) for mouth in geo.inlet_mouths
        ]
        outlet_mass = [
            mouth.sign * MPI.COMM_WORLD.allreduce(self.mouth_flux(mouth, mass=True), op=MPI.SUM) for mouth in geo.outflow_mouths
        ]
        inlet_total = sum(inlet_mass)
        outlet_total = sum(outlet_mass)
        flux_balance = abs(outlet_total - inlet_total) / abs(inlet_total) if inlet_total != 0 else 0.0

        if nse.rank == 0:
            for k in range(len(geo.inlet_mouths)):
                print(f"inlet_region_flux[{k}] = {inlet_flux[k]:.8e}")
                print(f"inlet_region_target[{k}] = {self.inlet_flow_rates[k]:.8e}")
                print(f"inlet_flow_rate[{k}] = {self.inlet_flow_rates_physical[k]:.8e} m^3/s")
                print(f"inlet_mass_flux[{k}] = {inlet_mass[k]:.8e}")
            for k in range(len(geo.outflow_mouths)):
                print(f"outflow_flux[{k}] = {outlet_flux[k]:.8e}")
                print(f"outflow_mass_flux[{k}] = {outlet_mass[k]:.8e}")
            print(f"flux_balance = {flux_balance:.8e}")

        super().AfterSimFinished()


# Define the simulation function in Python
def sim(
    adiosConfigPath: str = "adios2.xml",
    RESOLUTION: int = 1,
    final_time: float = 2.0e-3,
    inflow_profile: str = "uniform",
    flow_rate_r0: float | None = None,
    flow_rate_r1: float | None = None,
) -> None:
    point_t = State.point_t
    lat_t = State.lat_t

    profiles = {"uniform": ProfileType.UNIFORM, "parabolic": ProfileType.PARABOLIC}
    if inflow_profile not in profiles:
        raise ValueError(f"inflow_profile must be one of {', '.join(profiles)}")
    profile = profiles[inflow_profile]
    for name, rate in (("flow_rate_r0", flow_rate_r0), ("flow_rate_r1", flow_rate_r1)):
        if rate is not None and rate < 0:
            raise ValueError(f"{name} must be non-negative")

    N = 4 * BLOCK_SIZE * RESOLUTION  # cells per cube edge (128 at resolution 1)
    LBM_VISCOSITY = 5e-3
    PHYS_LENGTH = 1e-3  # [m] cube edge (physical)
    PHYS_VISCOSITY = 1e-6  # [m^2/s] fluid viscosity
    PHYS_DL = PHYS_LENGTH / N
    PHYS_DT = LBM_VISCOSITY / PHYS_VISCOSITY * PHYS_DL * PHYS_DL
    PHYS_ORIGIN = point_t((0.0, 0.0, 0.0))

    # Initialize the lattice
    lat = lat_t()
    lat.global_ = lat_t.CoordinatesType((N, N, N))
    lat.physOrigin = PHYS_ORIGIN
    lat.physDl = PHYS_DL
    lat.physDt = PHYS_DT
    lat.physViscosity = PHYS_VISCOSITY

    # physical volumetric flow rate per lattice flux unit: sum_cells(v_lbm) *
    # dx^3 / dt, where dx = PHYS_DL and dt = PHYS_DT
    physical_flow_scale = PHYS_DL**3 / PHYS_DT
    geometry = SerpentineJunction(N, DUCT_RADIUS)
    requested_rates = (flow_rate_r0, flow_rate_r1)
    flow_rates_physical = [
        DEFAULT_INFLOW_VELOCITY * mouth.cells * physical_flow_scale if rate is None else rate
        for mouth, rate in zip(geometry.inlet_mouths, requested_rates, strict=True)
    ]
    flow_rates = [rate / physical_flow_scale for rate in flow_rates_physical]
    state_id = (
        f"sim_x_junction_py_res{RESOLUTION:02d}_np{MPI.COMM_WORLD.size:03d}"
        f"_{inflow_profile}_r0_{flow_rates_physical[0]:g}_r1_{flow_rates_physical[1]:g}"
    )
    state = StateLocal(state_id, MPI.COMM_WORLD, lat, adiosConfigPath, geometry)

    if not state.canCompute():
        return

    # Problem parameters
    mean_velocities = [rate / mouth.cells for mouth, rate in zip(geometry.inlet_mouths, flow_rates, strict=True)]
    u_inflow_lbm = max(mean_velocities)
    Ma = u_inflow_lbm * 3**0.5
    Re = u_inflow_lbm * N / LBM_VISCOSITY

    print(f"geometry: {geometry.summary()}")
    print(f"inlet profile: {inflow_profile}")
    for mouth, rate_phys, rate_lbm, mean_lbm in zip(
        geometry.inlet_mouths, flow_rates_physical, flow_rates, mean_velocities, strict=True
    ):
        print(
            f"inlet {mouth.name}: flow_rate = {rate_phys:.6e} m^3/s ({rate_lbm:.6e} l.u.), "
            f"mean_velocity = {lat.lbm2physVelocity(mean_lbm):.6e} m/s ({mean_lbm:.6e} l.u.)"
        )
    print(f"PHYS_VELOCITY (inflow, max mean) = {lat.lbm2physVelocity(u_inflow_lbm):e} m/s")
    print(f"Re = {Re:e} (based on the maximum mean inflow velocity and the cube edge)")
    print(f"Ma = {Ma:e} (based on the maximum lattice mean inflow velocity, c_s = 1/sqrt(3))")

    # Set up simulation parameters
    state.inlet_profile = profile
    state.inlet_flow_rates = flow_rates
    state.inlet_flow_rates_physical = flow_rates_physical
    state.nse.physFinalTime = final_time
    # the PROBE1 cadence keeps the device macro fresh; OUT3D writes the initial
    # and final 3D fields in the regular ADIOS2 format
    state.cnt[PRINT].period = final_time / 10
    state.cnt[PROBE1].period = final_time / 200
    state.cnt[OUT3D].period = final_time

    execute(state)


# Define the main function
def main() -> None:
    parser = argparse.ArgumentParser(
        description="X-junction of two serpentine ducts with two inlet regions and two interior outflow regions."
    )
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
        default=2.0e-3,
        help="final time of the simulation in physical units (default: %(default)s)",
    )
    parser.add_argument(
        "--inflow-profile",
        type=str,
        choices=("uniform", "parabolic"),
        default="uniform",
        help="inflow profile for both inlet mouths (default: %(default)s)",
    )
    parser.add_argument(
        "--flow-rate-r0",
        type=float,
        default=None,
        help="target volumetric flow rate of inlet mouth R0 in m^3/s (default: 0.05 * mouth cells * dx^3/dt)",
    )
    parser.add_argument(
        "--flow-rate-r1",
        type=float,
        default=None,
        help="target volumetric flow rate of inlet mouth R1 in m^3/s (default: 0.05 * mouth cells * dx^3/dt)",
    )
    args = parser.parse_args()

    if args.resolution < 1:
        raise ValueError("CLI error: resolution must be at least 1")
    if args.final_time <= 0:
        raise ValueError("CLI error: final-time must be positive")
    for name, rate in (("flow-rate-r0", args.flow_rate_r0), ("flow-rate-r1", args.flow_rate_r1)):
        if rate is not None and rate < 0:
            raise ValueError(f"CLI error: {name} must be non-negative")

    sim(
        args.adios_config,
        args.resolution,
        args.final_time,
        args.inflow_profile,
        args.flow_rate_r0,
        args.flow_rate_r1,
    )


if __name__ == "__main__":
    main()
