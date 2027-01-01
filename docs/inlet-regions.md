# Inlet and outflow regions

The inlet-region layer manages multiple inflow patches on bounding or interior planes, with one profile and amplitude per patch.
It is layered on top of the moment inflow boundary condition described in
[`moment-bc-derivation.md`](./moment-bc-derivation.md), but the region bookkeeping itself is independent of that reconstruction:
it only needs an inflow boundary tag and the per-cell `DATA::inflow` velocity hook.
The current implementation is wired to `GEO_INFLOW_MOMENT`.

Without inlet regions, all moment-inflow cells share the selected `DATA::inflow` behavior;
`NSE_Data_ConstInflow` assigns the same velocity to every cell, and the unfinalized `NSE_Data_InletRegions`
base-velocity fallback provides the same uniform-inflow behavior (also in the Python bindings, which expose
only the inlet-region-capable configuration).
Real geometries need more: several inflows sharing a face (T-junctions), interior inlets away from the bounding box
(the inlet of an S-shaped pipe voxelized inside its bounding box), and a profile and amplitude per inlet region.
The *inlet region* is the unit that provides all three, layered on top of the unchanged moment reconstruction.

## Concept: planes and inlet regions

An inflow boundary lives on a directed lattice **plane**: the triple (`axis`, `sign`, `planeOffset`), where `planeOffset`
indexes the plane perpendicular to `axis` and `sign` ($\pm 1$) is the outward normal of the boundary (the imposed flow
points along `-sign`).
Bounding-box faces are the planes with `planeOffset` at the domain boundary.
Interior planes sit anywhere in $[0, N_{axis})$.
An **inlet region** is a cell set on one plane carrying one profile and one amplitude;
discovered inlet regions are specifically 4-connected components.
The resolution rules never mix cells across planes, which structurally prevents cross-plane merge hazards.

## Data model

`LBM_INLET_REGION<TRAITS>` is a plain HOST-side record:
`id` (index into the inlet regions vector), `axis`/`sign`/`planeOffset` (plane identity),
`lo`/`hi` (the touching rect on the plane, in global coordinates; the bounding rect for discovered regions),
`amplitude`, `profile` (`ProfileType::UNIFORM` or `ProfileType::PARABOLIC`), `scale` (the resolved normalization,
computed at init), and `origin` (`InletRegionOrigin::AUTHORED` or `InletRegionOrigin::DISCOVERED`).
Records live only in the sim-side `InletRegionsState` (see *Kernel integration*); nothing is uploaded to the device.
The per-cell claim map (`int` site id, `-1` elsewhere, distributed per block exactly like `hmap`) and the compressed
velocity table carry everything the kernel needs.

## Authored API and resolution rules

`addInletRegion(nse, os, axis, sign, planeOffset, lo, hi, profile, amplitude)` (a universal free function) registers one
inlet region in `os.regions` and immediately claims its rect: every local block stamps `hmap` (`GEO_INFLOW_MOMENT`) and the
claim map (the inlet region id, re-stamped to the site id at finalize) over its share of the rect, last-write-wins exactly
like `setBoundary*`.
The explicit (`axis`, `sign`) is authoritative provenance, mandatory for interior planes, because interior geometry cannot
infer the flow direction (a T-junction ties, and both sides of the plane are fluid).
The intended call site is the simulation's `setupBoundaries()` override inside its `StateLocal`, which `State::reset()`
invokes between `resetMap(GEO_FLUID)` and `copyMapToDevice()`.
The same override ends with `finalizeInletRegions(nse, os)`, which first carves the authored outward layers into
`GEO_NOTHING` (walls and existing `GEO_NOTHING` layers yield; anything else throws) and then validates every live claimed
cell against the boundary contract:
interior inward neighbor, ghost/out-of-domain outward neighbor, and a detected face matching the inlet region's own
(axis, sign), throwing `std::runtime_error` on any violation.

Discovery then labels the complement: per boundary plane, 4-connected components of inflow-tagged cells claimed by no
authored inlet region become `DISCOVERED` inlet regions with the default UNIFORM profile and zero amplitude.
The resolution rules, in order:

1. **R1**: Resolution is scoped per plane. Authored and discovered inlet regions coexist on a plane only on disjoint cells.
2. **R2**: Authored claims stamp immediately. Overlapping authored rects resolve last-write-wins.
3. **R3**: Discovery labels 4-connected components of unclaimed inflow cells, per plane.
4. **R4**: The `discover` flag on the sim's `InletRegionsState` (default true) controls the complement discovery pass; it
   cannot permit unclaimed inflow cells on interior planes without authored provenance. When false, unclaimed cells on
   bounding or authored planes retain the base-velocity behavior; with no authored regions, this preserves the legacy
   uniform-inflow behavior.
5. **R5**: Rank 0 reports each plane containing authored, discovered, or legacy-fallback cells. Configurations that never
   call `finalizeInletRegions`, including plain `sim2d_2`, emit no inlet-region report:

```
inlet regions: per-plane discovery report
  plane (axis=0 sign=-1 offset=1): authored=1 discovered=0 cells=<n> (<n> authored, 0 discovered)
```

## Normalization and velocity resolution

The imposed velocity at a claimed cell is precomputed on the host and stored in the compressed table. In the kernel it is
a pure array read.
For **UNIFORM** inlet regions the stored velocity is the authored amplitude along the inward normal (`-sign` along the plane
axis) and the `NSE_Data_InletRegions::inflow_vx/vy/vz` defaults on the other components.
A zero amplitude preserves the full DATA base velocity verbatim (including discovered regions).
For **PARABOLIC** inlet regions the amplitude is the target volumetric inward flux across the inlet region (unit cell
area), and the stored velocity is defaults * `scale` * profile weight, with the scale resolved at init; zero amplitude
produces zero scaled velocities when the base normal component is nonzero:

$$\mathrm{scale} = \frac{\mathrm{amplitude}}{\sum_c (-s \, v^{\mathrm{base}}_{\mathrm{axis}}) \, w_c}$$

where $s = \pm 1$ is the region's outward sign and the sum runs over the inlet region's claimed cells.
A nonzero denominator is required whenever the region claims live cells, and a base with zero normal component is rejected.
Both the sum and the velocity resolution run on the replicated plane pictures, so every rank produces bitwise-identical
values. After plane replication, normalization and velocity resolution require no further collectives.
The cell weight $w_c$ is the product paraboloid in cell-centered normalized coordinates over the inlet region's tangential
bounds $[u_0, u_1] \times [v_0, v_1]$ (the `inletRegionProfileWeight` host helper):

$$\xi = \frac{u - u_0 + 1/2}{u_1 - u_0 + 1}, \qquad \eta = \frac{v - v_0 + 1/2}{v_1 - v_0 + 1}, \qquad w = (1 - (2\xi - 1)^2)(1 - (2\eta - 1)^2)$$

Cell-centered normalization makes a rect that is a single cell wide along a tangential direction contribute factor 1 along
that direction.

## Kernel integration

Every per-cell quantity is resolved at init on the host; the kernel reads no records, evaluates no profile and multiplies
no factors.
The only device-side inlet regions state lives on the inlet-region-capable DATA struct `NSE_Data_InletRegions` (legacy DATA
structs carry nothing, keeping every other kernel's argument block layout unchanged):
a per-cell **site id** map (`int`, `-1` = no inlet region, allocated per block by the `has_inlet_regions_v` trait) and one
**compressed velocity table** (`sites * D` values, `site * D + component`), precomputed by `finalizeInletRegions`.
`NSE_Data_InletRegions::inflow()` is then just: claimed cell -> `KS.velocity = table[site]`; unclaimed cell -> the
struct's `inflow_vx/vy/vz` defaults.
The fused `GEO_INFLOW_MOMENT` case keeps exactly the legacy shape (`SD.inflow(...)`, `detectBCFace`, body) and on legacy
simulations the kernel binary is bit-identical to the pre-feature one.
All the init-time management is sim-side and universal: the sim's `StateLocal` owns an `InletRegionsState` (records,
discovery flag, host/device velocity arrays) and calls the universal free functions:
`addInletRegion` to stamp claims in `setupBoundaries()`, then `finalizeInletRegions` at the end of `setupBoundaries()`,
after all other boundary stamps, which performs the outward-ghost carve, the detector-mirror validation, the optional
discovery, and the site/velocity resolution.
The dispatch face comes from `detectBCFace` for claimed and unclaimed cells alike: the boundary contract gives every inlet
region an interior inward side and a `GEO_NOTHING` outward side or the domain edge, so the detector's interior-side scan
(also its form before this feature) resolves the face from the map alone and placement on the bounding box versus an
interior plane does not matter.
The dispatch shapes in [`moment-bc-derivation.md`](./moment-bc-derivation.md#bitwise-compatibility-and-dispatch) are
preserved: D2Q9 keeps the `inflowMoment<AXIS, SIGN>` per-face instantiations behind a `switch (face)`, while D3Q27 keeps
its single runtime body `inflowMoment(face, KS)`.

## Boundary contract: the outward ghost layer and face provenance

Every inflow boundary (authored or discovered, bounding-plane or interior) must present the fluid domain on its inward side
and a non-interior outward side (a `GEO_NOTHING` layer inside the domain, or the domain edge on bounding planes), which is
what makes `detectBCFace` total.
For authored claims, `finalizeInletRegions` enforces the stronger outward-layer contract on the final stamped map in two
passes before any discovery:

1. **Carve**: each authored inlet region whose outward side lies inside the domain has that one-cell layer converted to
   `GEO_NOTHING`.
   The layer may only contain `GEO_WALL` (carved away) or an existing `GEO_NOTHING` (idempotent).
   Interior tags, other boundary stamps, or claims on the outward side mean the plane is not a boundary of the fluid domain
   and abort init with a rank-uniform `std::runtime_error`.
   Call `finalizeInletRegions` at the end of `setupBoundaries()`, after the other boundary stamps. The carve overrides
   earlier wall tags on each authored region's outward layer. On inlet cells, `addInletRegion` and subsequent wall stamps
   still follow last-write-wins; a later wall stamp makes the affected claim dead.
2. **Detector mirror**: for every live authored claim the validator replays `detectBCFace` on the host (first interior side
   in the kernel's fixed axis order, face = its opposite) and requires an interior inward neighbor, a ghost (or
   out-of-domain) outward neighbor, and the detected face equal to the inlet region's own (axis, sign) bit.
   A mismatch means the map would dispatch the cell to another face than the authored one (for example two inlet regions
   whose carved layers meet at a corner) and aborts init with the cell position and both face bits.

## Discovery specifics

- The per-plane labeling is gather-based: each rank packs its owned tagged cells as coordinate triplets and one
  `MPI_Allgatherv` reconstructs the global plane picture.
  Disjoint ownership yields a byte-identical picture and identical component ids on every rank.
- Connectivity is 4-connected: cells touching only diagonally do not merge (8-connectivity would merge inlet regions that
  meet at a corner), and authored inlet regions are the override for inlet regions that meet at an edge.
- Interior provenance is mandatory: a `GEO_INFLOW_MOMENT`-tagged cell on no bounding-face plane and no authored plane
  throws on every rank (the violation bit is folded into the same collective as the face-existence bits), with a message
  pointing at `addInletRegion`. Interior inflow planes require explicit provenance via `addInletRegion`; `discover`
  controls only complement labeling on bounding and authored planes and cannot accept unclaimed interior cells.

## Outflow parity

Interior outflow planes (an S-pipe outlet) get the same enumeration and report: `State::discoverOutflowPlanes` groups each
rank's owned outflow cells by (axis, sign, plane offset) with a face-detection rule mirroring the inflow pass, merged
through the same collective pattern, and rank 0 prints `outflow regions: interior planes report` with one
`plane (axis=... sign=... offset=...): cells=...` line per plane.
Execution needs nothing new: interior outflow cells are already covered by the `updateOutflowPassRegion` rectangle cover
that feeds the outflow pass kernel.
The report is interior-only: a plane counts as interior when the coordinate one step outward lies strictly inside
$(0, N_{axis} - 1)$.
Direct stamps on the bounding plane and ghost-idiom stamps on plane `1`/`N-2` are bounding-plane geometry, already known to
the legacy path, and print nothing.

## Known limitations (v1)

- Automatic discovery without authored provenance is limited to bounding planes `0`/`N-1`. Unclaimed
  `GEO_INFLOW_MOMENT` cells on other planes (including ghost-idiom cells at `1`/`N-2`, the convention used by legacy C++
  simulations) are rejected; author their plane explicitly. Complementary regions on authored interior planes are still
  discovered.
  A follow-up candidate treats the face-adjacent ghost plane as the discovery plane when the bounding plane carries no
  tags.
- On restart, `SimInit()` calls `setupBoundaries()` after `loadState()` and device allocation for inlet-region-capable
  DATA. This rebuilds derived inlet-region claims, scales, and device velocities from the simulation's boundary
  definitions without recomputing the loaded DFs or macroscopic fields.
  Inlet regions remain derived configuration, not checkpoint state.
- Slanted (staircase) inlets: a staircase-voxelized oblique inlet becomes one inlet region per plane step, each normalized
  independently; there is no cross-plane profile continuity.
- A future `FROM_ARRAY` profile could populate the compressed per-site velocity table from user-provided arrays.

## Coverage

- Unit: three dedicated doctest suites, `inlet_regions_labeling` (component labeling),
  `inlet_regions_weight` (the profile-weight helper), and `inlet_regions_state` (bounding-plane discovery
  and discover-false fallback, parabolic normalization, outermost-layer rejection, one-shot finalization,
  and multi-rank cross-rank validation).
- Integration: `test_checkpoint` drives an authored inlet region through continuous and restarted runs at np1/np2,
  requiring bitwise-identical fields.
- Regression: `test_x_junction` covers parabolic inflow and physical flow-rate scaling; a dedicated pytest module drives
  the 2D and 3D inlet regions demos in both streaming patterns:
  `TestParabolicPoiseuilleD2Q9` (a flux-matched PARABOLIC inlet region recovers the `sim2d_2` Poiseuille error band),
  `TestDualInletRegionAmplitudesD2Q9` (two UNIFORM inlet regions impose their per-inlet region amplitudes exactly, plus the
  outlet flux balance),
  `TestParabolicFluxD3Q27` (the inlet-region flux integrated over the plane recovers the authored flux),
  and `TestLegacyNoInletRegionsSilence` (plain `sim2d_2` prints no inlet region lines).
