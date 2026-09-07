#pragma once

// Inlet regions on an LBM lattice: the sim-side state is fully managed by
// the universal free functions in this header (addInletRegion,
// finalizeInletRegions); the simulation's StateLocal just owns an
// InletRegionsState and calls them from its setupBoundaries() override, in
// the order: stamp claims (add*), finish all other setBoundary* stamps, then
// finalizeInletRegions() to carve the outward ghost layers, validate the
// map, discover unclaimed inlet regions, resolve the precomputed velocities
// and publish everything into the kernel DATA.
//
// Device-facing contract (see NSE_Data_InletRegions in lbm_data.h): the
// kernel reads a per-cell site id (>= 0) from the claim map and the imposed
// velocity from one compressed array indexed by it - computed entirely on the
// host, so the kernel never reads an inlet region record and never normalizes a
// profile.

#include <limits>
#include <vector>

#include <fmt/core.h>
#include <spdlog/spdlog.h>

#include "defs.h"
#include "lbm.h"
#include "lbm_data.h"
#include "inlet_regions.h"

// Sim-side owner for everything the inlet regions need to outlive the
// setupBoundaries() call: the region records (host), the discovery control
// flag, and the replicated compressed velocity array whose device pointer is
// published into every block's kernel DATA by finalizeInletRegions(). None
// of this is kernel-argument space.
template <typename TRAITS>
struct InletRegionsState
{
	using dreal = typename TRAITS::dreal;

	std::vector<LBM_INLET_REGION<TRAITS>> regions;
	bool discover = true;
	// one-shot guard: finalizeInletRegions() replaces per-cell region-id claims
	// with compressed site ids; the authored records remain, but a second
	// finalize cannot reconstruct the original per-cell region-id claims from
	// those site ids unambiguously
	bool finalized = false;

	TNL::Containers::Array<dreal, TNL::Devices::Host> hvelocities;
	TNL::Containers::Array<dreal, DeviceType> dvelocities;
};

// Register one authored inlet region on the plane (axis, sign, planeOffset)
// and immediately claim its rect's cells on the host.
//
// Parameters:
//   axis, sign, planeOffset - plane identity and outward normal.
//   lo, hi                  - single-plane global rect with
//                             lo[axis] == hi[axis] == planeOffset; tangential
//                             bounds are clamped to the domain.
//   profile                 - velocity profile (default UNIFORM).
//   amplitude               - UNIFORM: imposed inward-normal velocity; zero
//                             preserves the full DATA base velocity;
//                             PARABOLIC: target volumetric inward flux; zero
//                             produces zero scaled velocities when the base
//                             normal component is nonzero.
//
// Every local block intersecting the rect stamps hmap (GEO_INFLOW_MOMENT) and
// the claim map with the region id, using the same last-write-wins rule as
// setBoundary*. The explicit (axis, sign) is authoritative provenance: it
// drives the outward ghost carve in finalizeInletRegions and the detectBCFace
// mirror validation. It is mandatory for interior planes (for example a
// voxelized pipe inlet away from the bounding box), where the flow direction
// cannot be inferred from the neighbors. See docs/inlet-regions.md,
// "Boundary contract".
//
// Throws:
//   std::invalid_argument - invalid plane or rect, an outermost plane under a
//                           ghost-layer streaming pattern, or the inlet-region
//                           limit (4096) being reached.
//   std::logic_error      - the inlet-regions state is already finalized.
template <typename CONFIG>
LBM_INLET_REGION<typename CONFIG::TRAITS>& addInletRegion(
	LBM<CONFIG>& nse,
	InletRegionsState<typename CONFIG::TRAITS>& os,
	short axis,
	short sign,
	typename CONFIG::TRAITS::idx planeOffset,
	typename CONFIG::TRAITS::idx3d lo,
	typename CONFIG::TRAITS::idx3d hi,
	ProfileType profile = ProfileType::UNIFORM,
	typename CONFIG::TRAITS::dreal amplitude = 0
)
{
	static_assert(has_inlet_regions_v<typename CONFIG::DATA>, "addInletRegion requires an inlet-region-capable DATA struct (NSE_Data_InletRegions)");

	using TRAITS = typename CONFIG::TRAITS;
	using idx = typename TRAITS::idx;
	using idx3d = typename TRAITS::idx3d;

	if (os.finalized)
		throw std::logic_error(
			"addInletRegion: the inlet-regions state was already finalized; register all regions before calling finalizeInletRegions"
		);
	if (axis < 0 || axis > 2)
		throw std::invalid_argument(fmt::format("addInletRegion: axis {} is outside [0, 2]", axis));
	if (sign != -1 && sign != 1)
		throw std::invalid_argument(fmt::format("addInletRegion: sign {} is neither -1 nor +1", sign));
	if (planeOffset < 0 || planeOffset >= nse.lat.global[axis])
		throw std::invalid_argument(
			fmt::format("addInletRegion: planeOffset {} is outside the global extent [0, {}) on axis {}", planeOffset, nse.lat.global[axis], axis)
		);
	if constexpr (requires_ghost_layer_v<typename CONFIG::STREAMING>) {
		if (nse.lat.global[axis] > 1 && (planeOffset == 0 || planeOffset == nse.lat.global[axis] - 1))
			throw std::invalid_argument(
				fmt::format(
					"addInletRegion: planeOffset {} on axis {} is an outermost lattice layer, which is reserved for GEO_NOTHING under "
					"ghost-layer streaming; place inflow BC cells on layer 1 or N-2 instead",
					planeOffset,
					axis
				)
			);
	}
	// v1: authored claims cover single-plane rects only
	if (lo[axis] != planeOffset || hi[axis] != planeOffset)
		throw std::invalid_argument(
			fmt::format(
				"addInletRegion: lo/hi on the plane axis must equal planeOffset {} (single-plane rect), got {}/{}", planeOffset, lo[axis], hi[axis]
			)
		);

	// clamp the tangential rect to the global domain
	for (int d = 0; d < 3; d++) {
		if (d == axis)
			continue;
		if (lo[d] < 0)
			lo[d] = 0;
		if (hi[d] >= nse.lat.global[d])
			hi[d] = nse.lat.global[d] - 1;
		if (lo[d] > hi[d])
			throw std::invalid_argument(fmt::format("addInletRegion: empty rect after clamping on axis {} ({} > {})", d, lo[d], hi[d]));
	}

	LBM_INLET_REGION<TRAITS> region;
	region.id = int(os.regions.size());
	region.axis = axis;
	region.sign = sign;
	region.planeOffset = planeOffset;  // the record keeps the GLOBAL plane coordinates
	region.lo = lo;
	region.hi = hi;
	region.profile = profile;
	region.amplitude = amplitude;
	region.scale = 1;
	region.origin = InletRegionOrigin::AUTHORED;

	// claim stamp holds a plain id; anything >= 4096 is a programming error
	// (the sites are also bounded by the 32-bit map but the cap keeps the
	// replicated book-keeping small)
	if (os.regions.size() >= 4096)
		throw std::invalid_argument(fmt::format("addInletRegion: {} inlet regions reach the claim id limit of 4096", os.regions.size()));
	os.regions.push_back(region);

	// claim the cells on the host: per-block intersection of the global rect
	// with the block's owned range in GLOBAL coordinates (setBoundary* loop
	// arithmetic); the setter's isLocalIndex guard is the exact ownership test.
	// Later calls overwrite earlier claims on overlap (last-write-wins).
	for (auto& block : nse.blocks) {
		idx3d begin = lo;
		idx3d end = hi;
		for (int d = 0; d < 3; d++) {
			if (begin[d] < block.offset[d])
				begin[d] = block.offset[d];
			if (end[d] >= block.offset[d] + block.local[d])
				end[d] = block.offset[d] + block.local[d] - 1;
		}
		for (idx gx = begin.x(); gx <= end.x(); gx++)
			for (idx gy = begin.y(); gy <= end.y(); gy++)
				for (idx gz = begin.z(); gz <= end.z(); gz++) {
					block.setMap(gx, gy, gz, CONFIG::BC::GEO_INFLOW_MOMENT);
					block.setInletRegionMap(gx, gy, gz, region.id);
				}
	}

	return os.regions.back();
}

// Complete inlet-region initialization once per InletRegionsState, after all
// region registrations and other boundary stamps (at the end of setupBoundaries).
// A second call cannot reconstruct the original region-id claims from the
// compressed site ids.
//
// Phases:
//   1. Carve: convert each authored outward layer to GEO_NOTHING; walls and
//      existing GEO_NOTHING layers yield, and anything else throws.
//   2. Validate: mirror detectBCFace per live authored claim (interior inward
//      neighbor, ghost or out-of-domain outward neighbor, detected face ==
//      plane face).
//   3. Discover: enumerate the remaining inflow planes, label 4-connected
//      unclaimed components, and append them as DISCOVERED inlet regions when
//      os.discover is enabled. Unclaimed inflow cells on interior planes
//      without authored provenance are rejected before discovery; discover
//      controls only complement labeling on bounding and authored planes.
//   4. Resolve: compute site velocities on the replicated plane pictures, so
//      every rank produces bitwise-identical arrays without further
//      collectives:
//        UNIFORM   - amplitude along the inward normal, base components
//                    elsewhere; zero amplitude preserves the full DATA base
//                    velocity, including for DISCOVERED regions;
//        PARABOLIC - base * scale * profileWeight with
//                    scale = amplitude / sum(base inward-normal component *
//                    profile weight) over the region's cells; zero amplitude
//                    yields zero scaled velocities when the base normal
//                    component is nonzero.
//      Then re-stamp the claim map with site ids and publish the velocities
//      into every block's kernel DATA; the map reaches the device through the
//      normal map upload.
//
// Throws:
//   std::logic_error      - if already finalized.
//   std::invalid_argument - for a PARABOLIC region with zero base normal
//                           velocity.
//   std::runtime_error    - for boundary-contract violations, conflicting
//                           plane directions, or capacity/index limits.
template <typename CONFIG>
void finalizeInletRegions(LBM<CONFIG>& nse, InletRegionsState<typename CONFIG::TRAITS>& os)
{
	using TRAITS = typename CONFIG::TRAITS;
	using idx = typename TRAITS::idx;
	using idx3d = typename TRAITS::idx3d;
	using dreal = typename TRAITS::dreal;
	using map_t = typename TRAITS::map_t;
	using BC = typename CONFIG::BC;

	if (os.finalized)
		throw std::logic_error(
			"finalizeInletRegions: the inlet-regions state was already finalized; register all regions before calling finalizeInletRegions once"
		);

	const idx3d global = nse.lat.global;
	constexpr map_t INFLOW_TAG = BC::GEO_INFLOW_MOMENT;
	using InletRegion = LBM_INLET_REGION<TRAITS>;

	// (1) outward-layer carve: inside the domain the boundary contract requires
	// an interior (fluid/symmetry) inward side and a GEO_NOTHING outward layer
	// owning the runtime face detection; anything else on the outward layer
	// throws; bounding planes use the out-of-domain edge
	if (! os.regions.empty()) {
		int violation = 0;
		idx3d violation_pos = 0;
		short violation_axis = 0;
		short violation_sign = 0;
		idx violation_plane = 0;
		int violation_tag = -1;
		for (const auto& region : os.regions) {
			const idx outward = region.planeOffset + region.sign;
			if (outward < 0 || outward >= global[region.axis])
				continue;  // bounding plane: the domain edge is the outward side
			for (const auto& block : nse.blocks) {
				if (outward < block.offset[region.axis] || outward >= block.offset[region.axis] + block.local[region.axis])
					continue;
				idx3d begin = region.lo;
				idx3d end = region.hi;
				for (int d = 0; d < 3; d++) {
					begin[d] = TNL::max(begin[d], block.offset[d]);
					end[d] = TNL::min(end[d], block.offset[d] + block.local[d] - 1);
				}
				if (begin.x() > end.x() || begin.y() > end.y() || begin.z() > end.z())
					continue;
				begin[region.axis] = end[region.axis] = outward;
				for (idx gx = begin.x(); gx <= end.x(); gx++)
					for (idx gy = begin.y(); gy <= end.y(); gy++)
						for (idx gz = begin.z(); gz <= end.z(); gz++) {
							const map_t tag = block.hmap(gx, gy, gz);
							const int claim = block.hinlet_region_map(gx, gy, gz);
							if ((tag == BC::GEO_WALL || tag == BC::GEO_NOTHING) && claim < 0)
								continue;  // carveable: wall stamps yield, ghost layers are idempotent
							if (violation)
								continue;  // one violation example per rank is enough
							violation = 1;
							violation_pos = idx3d{gx, gy, gz};
							violation_axis = region.axis;
							violation_sign = region.sign;
							violation_plane = region.planeOffset;
							violation_tag = tag;
						}
			}
		}
		const bool local_carve_example = violation != 0;
#ifdef HAVE_MPI
		// settle the verdict on all ranks before any throw, so no rank blocks
		// in a later collective while a sibling aborts
		MPI_Allreduce(MPI_IN_PLACE, &violation, 1, MPI_INT, MPI_BOR, nse.communicator);
#endif
		if (violation) {
			const char* rule = "an inlet region's outward layer may only contain walls or ghost layers; interior tags, boundary stamps, or "
							   "overlapping claims on the outward side mean the plane is not a boundary of the fluid domain";
			if (local_carve_example)
				throw std::runtime_error(
					fmt::format(
						"finalizeInletRegions: authored inlet region (axis={}, sign={:+d}, planeOffset={}) cannot carve its outward layer: "
						"cell ({},{},{}) carries boundary tag {}: {}",
						violation_axis,
						violation_sign,
						violation_plane,
						violation_pos.x(),
						violation_pos.y(),
						violation_pos.z(),
						violation_tag,
						rule
					)
				);
			throw std::runtime_error(
				fmt::format("finalizeInletRegions: an authored inlet region's outward layer on another rank cannot be carved: {}", rule)
			);
		}

		// carve pass (no throws below): converts the outward wall layer into
		// the one-cell GEO_NOTHING ghost the runtime detector reads
		for (const auto& region : os.regions) {
			const idx outward = region.planeOffset + region.sign;
			if (outward < 0 || outward >= global[region.axis])
				continue;
			for (auto& block : nse.blocks) {
				if (outward < block.offset[region.axis] || outward >= block.offset[region.axis] + block.local[region.axis])
					continue;
				idx3d begin = region.lo;
				idx3d end = region.hi;
				for (int d = 0; d < 3; d++) {
					begin[d] = TNL::max(begin[d], block.offset[d]);
					end[d] = TNL::min(end[d], block.offset[d] + block.local[d] - 1);
				}
				if (begin.x() > end.x() || begin.y() > end.y() || begin.z() > end.z())
					continue;
				begin[region.axis] = end[region.axis] = outward;
				for (idx gx = begin.x(); gx <= end.x(); gx++)
					for (idx gy = begin.y(); gy <= end.y(); gy++)
						for (idx gz = begin.z(); gz <= end.z(); gz++)
							block.setMap(gx, gy, gz, BC::GEO_NOTHING);
			}
		}

#ifdef HAVE_MPI
		if (nse.nproc > 1) {
			// populate the host map halos from the owning ranks so the detector
			// mirror sees the same cross-rank neighbor tags as the runtime kernel
			nse.copyMapToDevice();
			nse.synchronizeMapDevice();
			nse.copyMapToHost();
		}
#endif

		// (2) detector-mirror boundary contract: reproduces the runtime
		// detectBCFace on the host (first interior side in the kernel's
		// fixed order, face = its opposite) for every live claimed cell
		// and requires (i) an interior inward neighbor, (ii) a GEO_NOTHING
		// (or out-of-domain, for bounding planes) outward neighbor, and
		// (iii) the detected face equal to the plane's face bit
		short mirror_axis[6] = {0, 0, 1, 1, 2, 2};
		short mirror_dir[6] = {-1, 1, -1, 1, -1, 1};
		violation = 0;
		// -1 = outside the domain
		int violation_inward_tag = -1;
		int violation_outward_tag = -1;
		int violation_detected = -1;
		int violation_expected = -1;
		for (const auto& block : nse.blocks) {
			for (idx lz = 0; lz < block.local.z(); lz++)
				for (idx ly = 0; ly < block.local.y(); ly++)
					for (idx lx = 0; lx < block.local.x(); lx++) {
						idx3d g = 0;
						g[0] = block.offset.x() + lx;
						g[1] = block.offset.y() + ly;
						g[2] = block.offset.z() + lz;
						const int claim = block.hinlet_region_map(g[0], g[1], g[2]);
						if (claim < 0)
							continue;  // no authored claim (discovery stamps nothing before this point)
						if (block.hmap(g[0], g[1], g[2]) != INFLOW_TAG)
							continue;  // dead claim: a later setBoundary* stamp won the cell
						const auto& region = os.regions[static_cast<std::size_t>(claim)];

						int tags[6];
						bool interior[6];
						for (int k = 0; k < 6; k++) {
							const idx hn = g[mirror_axis[k]] + mirror_dir[k];
							tags[k] = -1;
							if (hn >= 0 && hn < global[mirror_axis[k]]) {
								idx3d gn = g;
								gn[mirror_axis[k]] = hn;
								tags[k] = block.hmap(gn[0], gn[1], gn[2]);
							}
							interior[k] = tags[k] >= 0 && BC::isOutflowInterior(static_cast<map_t>(tags[k]));
						}
						int detected = -1;
						for (int k = 0; k < 6 && detected < 0; k++)
							if (interior[k])
								detected = 1 << (2 * mirror_axis[k] + (mirror_dir[k] > 0 ? 1 : 0));
						const int expected = 1 << (2 * region.axis + (region.sign > 0 ? 0 : 1));

						// inward side: (axis, -sign) neighbor must be interior
						const int inward_k = 2 * region.axis + (region.sign < 0 ? 1 : 0);
						const bool inward_ok = interior[inward_k];
						// outward side: (axis, +sign) neighbor must be the ghost layer (or the domain edge)
						const int outward_k = 2 * region.axis + (region.sign > 0 ? 1 : 0);
						const bool outward_ok = tags[outward_k] < 0 || tags[outward_k] == BC::GEO_NOTHING;

						if (inward_ok && outward_ok && detected == expected)
							continue;
						if (violation)
							continue;  // one violation example per rank is enough
						violation = 1;
						violation_pos = g;
						violation_axis = region.axis;
						violation_sign = region.sign;
						violation_plane = region.planeOffset;
						violation_inward_tag = tags[inward_k];
						violation_outward_tag = tags[outward_k];
						violation_detected = detected;
						violation_expected = expected;
					}
		}
		const bool local_example = violation != 0;
#ifdef HAVE_MPI
		MPI_Allreduce(MPI_IN_PLACE, &violation, 1, MPI_INT, MPI_BOR, nse.communicator);
#endif
		if (violation) {
			const char* rule = "inflow BC cells must have an interior (fluid/symmetry) inward neighbor and a GEO_NOTHING (or out-of-domain) "
							   "outward neighbor, and runtime face detection must resolve the cell to the inlet region's own (axis, sign)";
			if (local_example)
				throw std::runtime_error(
					fmt::format(
						"finalizeInletRegions: authored inlet region (axis={}, sign={:+d}, planeOffset={}) claims cell ({},{},{}) whose "
						"neighborhood violates the inflow boundary contract (inward tag {}, outward tag {}, detected face {:#06x}, "
						"expected {:#06x}; -1 means outside the domain): {}",
						violation_axis,
						violation_sign,
						violation_plane,
						violation_pos.x(),
						violation_pos.y(),
						violation_pos.z(),
						violation_inward_tag,
						violation_outward_tag,
						violation_detected,
						violation_expected,
						rule
					)
				);
			throw std::runtime_error(
				fmt::format("finalizeInletRegions: an authored inlet region claim on another rank violates the inflow boundary contract: {}", rule)
			);
		}
	}

	// (3) plane enumeration + per-plane gather/label; the per-plane
	// workspace (replicated plane picture + component labels) is what the
	// resolve pass consumes, so it outlives the loop
	struct PlaneWork
	{
		short axis, sign;
		idx plane;
		int authored = 0;
		int discovered = 0;
		int authored_cells = 0;
		int discovered_cells = 0;
		idx U = 0, V = 0;
		std::vector<int> plane_tc;
		std::vector<int> comp_ids;
		int base_id = 0;
		int fallback_cells = 0;
	};
	std::vector<PlaneWork> planes;

	struct PlaneKey
	{
		short axis, sign;
		idx plane;
	};
	std::vector<PlaneKey> authored_planes;
	for (const auto& region : os.regions) {
		for (const auto& s : authored_planes)
			if (s.axis == region.axis && s.plane == region.planeOffset && s.sign != region.sign)
				throw std::runtime_error(
					fmt::format(
						"finalizeInletRegions: authored inlet regions on the same plane (axis={}, planeOffset={}) disagree on sign "
						"({} vs {}); one plane must have a single (axis, sign) direction",
						region.axis,
						region.planeOffset,
						s.sign,
						region.sign
					)
				);
		bool known = false;
		for (const auto& s : authored_planes)
			if (s.axis == region.axis && s.sign == region.sign && s.plane == region.planeOffset)
				known = true;
		if (! known)
			authored_planes.push_back({region.axis, region.sign, region.planeOffset});
	}

	// single sweep over owned inflow-tagged cells: boundary-face existence
	// (bits 0-5 in the fixed XP,XM,YP,YM,ZP,ZM order), any tagged cell
	// (bit 6) and the interior-provenance check (bit 7 = violation)
	int local_mask = 0;
	idx3d violation_pos = 0;
	bool local_outer_violation = false;
	idx3d outer_violation_pos = 0;
	for (const auto& block : nse.blocks) {
		for (idx lz = 0; lz < block.local.z(); lz++)
			for (idx ly = 0; ly < block.local.y(); ly++)
				for (idx lx = 0; lx < block.local.x(); lx++) {
					idx3d g = 0;
					g[0] = block.offset.x() + lx;
					g[1] = block.offset.y() + ly;
					g[2] = block.offset.z() + lz;
					if (block.hmap(g[0], g[1], g[2]) != INFLOW_TAG)
						continue;
					local_mask |= 1 << 6;
					if constexpr (requires_ghost_layer_v<typename CONFIG::STREAMING>) {
						if (! local_outer_violation) {
							for (int d = 0; d < 3; d++)
								if (global[d] > 1 && (g[d] == 0 || g[d] == global[d] - 1)) {
									local_outer_violation = true;
									outer_violation_pos = g;
									break;
								}
						}
					}
					// tagged cell ON a bounding plane; degenerate axes
					// (global <= 1, e.g. z in D2Q9) carry no real face
					if (global.x() > 1) {
						if (g[0] == 0)
							local_mask |= 1 << 1;  // XM
						if (g[0] == global.x() - 1)
							local_mask |= 1 << 0;  // XP
					}
					if (global.y() > 1) {
						if (g[1] == 0)
							local_mask |= 1 << 3;  // YM
						if (g[1] == global.y() - 1)
							local_mask |= 1 << 2;  // YP
					}
					if (global.z() > 1) {
						if (g[2] == 0)
							local_mask |= 1 << 5;  // ZM
						if (g[2] == global.z() - 1)
							local_mask |= 1 << 4;  // ZP
					}
					if (block.hinlet_region_map(g[0], g[1], g[2]) != -1)
						continue;  // authored claims are exempt from the provenance check
					if (local_mask & (1 << 7))
						continue;  // one violation example is enough
					// unclaimed: covered on a bounding plane or an authored plane
					bool covered = false;
					for (int d = 0; d < 3; d++)
						if (global[d] > 1 && (g[d] == 0 || g[d] == global[d] - 1))
							covered = true;
					for (const auto& s : authored_planes)
						if (s.plane == g[s.axis])
							covered = true;
					if (covered)
						continue;
					local_mask |= 1 << 7;
					violation_pos = g;
				}
	}

#ifdef HAVE_MPI
	// merge the face-existence bits and the flag indicating whether any rank
	// found a provenance violation in one collective
	MPI_Allreduce(MPI_IN_PLACE, &local_mask, 1, MPI_INT, MPI_BOR, nse.communicator);
#endif
	int outer_violation = local_outer_violation ? 1 : 0;
#ifdef HAVE_MPI
	MPI_Allreduce(MPI_IN_PLACE, &outer_violation, 1, MPI_INT, MPI_BOR, nse.communicator);
#endif
	if (outer_violation) {
		const char* rule =
			"ghost-layer streaming patterns reserve the outermost lattice layer for GEO_NOTHING; inflow BC cells must sit on layer 1 or N-2";
		if (local_outer_violation)
			throw std::runtime_error(
				fmt::format(
					"finalizeInletRegions: inflow BC cell at ({},{},{}) lies on an outermost lattice layer: {}",
					outer_violation_pos.x(),
					outer_violation_pos.y(),
					outer_violation_pos.z(),
					rule
				)
			);
		throw std::runtime_error(fmt::format("finalizeInletRegions: an inflow BC cell on another rank lies on an outermost lattice layer: {}", rule));
	}
	if (local_mask & (1 << 7))
		throw std::runtime_error(
			fmt::format(
				"finalizeInletRegions: inflow BC cells at ({},{},{}) sit on no bounding face and no authored plane - "
				"interior inflow planes require explicit provenance via addInletRegion; discover controls only "
				"complement labeling on bounding and authored planes",
				violation_pos.x(),
				violation_pos.y(),
				violation_pos.z()
			)
		);

	// nothing tagged anywhere: the legacy uniform inflow path stays untouched
	if (! (local_mask & (1 << 6)) && os.regions.empty())
		return;

	// bounding-face planes in the fixed XP,XM,YP,YM,ZP,ZM bit order (bit
	// value XP..ZM); degenerate axes never set their bits above
	for (int bit = 0; bit < 6; bit++)
		if (local_mask & (1 << bit)) {
			// face bit order XP,XM,YP,YM,ZP,ZM -> axis = bit/2, sign = +1 for even
			const short axis = static_cast<short>(bit / 2);
			const short sign = (bit % 2 == 0) ? 1 : -1;
			const idx plane = (sign > 0) ? global[axis] - 1 : 0;
			planes.push_back({axis, sign, plane, 0, 0, 0, 0, 0, 0, {}, {}, 0});
		}

	// authored planes appended sorted by (axis, sign, plane)
	std::sort(
		authored_planes.begin(),
		authored_planes.end(),
		[](const PlaneKey& A, const PlaneKey& B)
		{
			if (A.axis != B.axis)
				return A.axis < B.axis;
			if (A.sign != B.sign)
				return A.sign < B.sign;
			return A.plane < B.plane;
		}
	);
	for (const auto& s : authored_planes) {
		bool duplicate = false;
		for (const auto& w : planes)
			if (w.axis == s.axis && w.sign == s.sign && w.plane == s.plane)
				duplicate = true;
		if (! duplicate)
			planes.push_back({s.axis, s.sign, s.plane, 0, 0, 0, 0, 0, 0, {}, {}, 0});
	}
	for (auto& w : planes)
		for (const auto& region : os.regions)
			if (region.axis == w.axis && region.sign == w.sign && region.planeOffset == w.plane)
				w.authored++;

	// tangential axes per plane axis, ascending axis order (u is the faster
	// grid index on the plane)
	const short u_axis[3] = {1, 0, 0};
	const short v_axis[3] = {2, 2, 1};

	for (auto& w : planes) {
		const short ua = u_axis[w.axis];
		const short va = v_axis[w.axis];
		w.U = global[ua];
		w.V = global[va];
		const idx U = w.U;
		const idx V = w.V;

		// pack owned tagged cells of the plane as (u, v, tc) triplets;
		// tc = 1 for tagged-unclaimed, 2 + id for authored claims
		std::vector<int> triplets;
		for (const auto& block : nse.blocks) {
			if (w.plane < block.offset[w.axis] || w.plane >= block.offset[w.axis] + block.local[w.axis])
				continue;
			for (idx lv = 0; lv < block.local[va]; lv++)
				for (idx lu = 0; lu < block.local[ua]; lu++) {
					idx3d g = 0;
					g[w.axis] = w.plane;
					g[ua] = block.offset[ua] + lu;
					g[va] = block.offset[va] + lv;
					if (block.hmap(g[0], g[1], g[2]) != INFLOW_TAG)
						continue;
					const int claim = block.hinlet_region_map(g[0], g[1], g[2]);
					triplets.push_back(static_cast<int>(g[ua]));
					triplets.push_back(static_cast<int>(g[va]));
					// tagAndClaim widened to int: one payload type, one Allgatherv
					triplets.push_back(claim < 0 ? 1 : 2 + claim);
				}
		}

		std::vector<int> all_triplets;
#ifdef HAVE_MPI
		// rebuild the identical global plane picture on every rank: counts
		// first, then one Allgatherv of the local slices
		std::vector<int> counts(nse.nproc);
		std::vector<int> displs(nse.nproc);
		int my_count = static_cast<int>(triplets.size());
		MPI_Allgather(&my_count, 1, MPI_INT, counts.data(), 1, MPI_INT, nse.communicator);
		int total = 0;
		for (int r = 0; r < nse.nproc; r++) {
			displs[r] = total;
			total += counts[r];
		}
		all_triplets.resize(total);
		MPI_Allgatherv(triplets.data(), my_count, MPI_INT, all_triplets.data(), counts.data(), displs.data(), MPI_INT, nse.communicator);
#else
		all_triplets = std::move(triplets);
#endif

		// untagged cells stay 0; duplicate (u,v) entries cannot occur because
		// cell ownership is disjoint across ranks
		w.plane_tc.assign(static_cast<std::size_t>(U) * static_cast<std::size_t>(V), 0);
		for (std::size_t i = 0; i < all_triplets.size(); i += 3) {
			const std::size_t uv =
				static_cast<std::size_t>(all_triplets[i + 1]) * static_cast<std::size_t>(U) + static_cast<std::size_t>(all_triplets[i]);
			w.plane_tc[uv] = all_triplets[i + 2];
		}
		for (const int tc : w.plane_tc) {
			if (tc == 1) {
				if (os.discover)
					w.discovered_cells++;
				else
					w.fallback_cells++;
			}
			else if (tc >= 2) {
				w.authored_cells++;
			}
		}

		if (! os.discover)
			continue;

		// candidates = tagged cells claimed by no authored inlet region
		auto isCandidate = [&w, U](int u, int v)
		{
			return w.plane_tc[static_cast<std::size_t>(v) * static_cast<std::size_t>(U) + static_cast<std::size_t>(u)] == 1;
		};
		auto components = labelComponents2D(static_cast<int>(U), static_cast<int>(V), isCandidate);
		w.comp_ids = std::move(components.first);
		const auto& comp_rects = components.second;

		// claim ids are plain 32-bit values; all inputs are replicated
		// identically, so the cap verdict is identical on every rank
		// (the throw follows Allgatherv, no rank hangs)
		const std::size_t would = os.regions.size() + comp_rects.size();
		if (would >= 4096)
			throw std::runtime_error(
				fmt::format(
					"finalizeInletRegions: plane (axis={} sign={:+d} offset={}) adds {} discovered inlet regions to {} existing ones, "
					"reaching {} and exceeding the claim id limit of 4096",
					w.axis,
					w.sign,
					w.plane,
					comp_rects.size(),
					os.regions.size(),
					would
				)
			);

		// append DISCOVERED inlet regions: the components already ascend in
		// row-major order, so ids continue deterministically
		for (const auto& rect : comp_rects) {
			InletRegion region;
			region.id = static_cast<int>(os.regions.size());
			region.axis = w.axis;
			region.sign = w.sign;
			region.planeOffset = w.plane;
			region.lo[w.axis] = region.hi[w.axis] = w.plane;
			region.lo[ua] = rect.lo_u;
			region.hi[ua] = rect.hi_u;
			region.lo[va] = rect.lo_v;
			region.hi[va] = rect.hi_v;
			region.profile = ProfileType::UNIFORM;
			region.amplitude = 0;
			region.scale = 1;
			region.origin = InletRegionOrigin::DISCOVERED;
			os.regions.push_back(region);
			w.discovered++;
		}
		w.base_id = static_cast<int>(os.regions.size()) - w.discovered;

		// stamp the discovered claims (complement only: claimed cells were
		// never candidates); the setter's isLocalIndex guard writes only the
		// share owned by this rank, hmap is NOT touched. Discovered components
		// can lie on bounding planes or authored interior planes; non-restart
		// initialization later validates the single-interior-neighbor contract
		// for every face-detecting BC site in State::SimInit().
		for (idx v = 0; v < V; v++)
			for (idx u = 0; u < U; u++) {
				const int c = w.comp_ids[static_cast<std::size_t>(v) * static_cast<std::size_t>(U) + static_cast<std::size_t>(u)];
				if (c < 0)
					continue;
				idx3d g = 0;
				g[w.axis] = w.plane;
				g[ua] = u;
				g[va] = v;
				for (auto& block : nse.blocks)
					block.setInletRegionMap(g[0], g[1], g[2], w.base_id + c);
			}
	}

	// R5: init report, once per run; planes with authored, discovered, or
	// legacy-fallback cells are reported (configurations that never call
	// finalizeInletRegions, such as plain sim2d_2, print nothing)
	if (nse.rank == 0) {
		bool any = false;
		for (const auto& w : planes)
			if (w.authored > 0 || w.discovered > 0 || w.fallback_cells > 0)
				any = true;
		if (any) {
			spdlog::info("inlet regions: per-plane discovery report");
			for (const auto& w : planes) {
				if (w.authored == 0 && w.discovered == 0 && w.fallback_cells == 0)
					continue;
				const int cells = w.authored_cells + w.discovered_cells + w.fallback_cells;
				if (w.fallback_cells > 0)
					spdlog::info(
						"  plane (axis={} sign={:+d} offset={}): authored={} discovered={} cells={} ({} authored, {} discovered, {} legacy)",
						w.axis,
						w.sign,
						w.plane,
						w.authored,
						w.discovered,
						cells,
						w.authored_cells,
						w.discovered_cells,
						w.fallback_cells
					);
				else
					spdlog::info(
						"  plane (axis={} sign={:+d} offset={}): authored={} discovered={} cells={} ({} authored, {} discovered)",
						w.axis,
						w.sign,
						w.plane,
						w.authored,
						w.discovered,
						cells,
						w.authored_cells,
						w.discovered_cells
					);
			}
		}
	}

	// base imposed velocity (DATA defaults, replicated on every rank)
	dreal base[3] = {0, 0, 0};
	if (! nse.blocks.empty()) {
		base[0] = nse.blocks.front().data.inflow_vx;
		base[1] = nse.blocks.front().data.inflow_vy;
		base[2] = nse.blocks.front().data.inflow_vz;
	}

	// (4) resolve the per-inlet region scales (PARABOLIC only) on the replicated
	// plane pictures; every rank computes the identical sums without further
	// collectives
	for (auto& region : os.regions) {
		region.scale = 1;
		if (region.profile != ProfileType::PARABOLIC)
			continue;
		const double base_normal = -static_cast<double>(region.sign) * static_cast<double>(base[region.axis]);
		for (const auto& w : planes) {
			if (w.axis != region.axis || w.sign != region.sign || w.plane != region.planeOffset)
				continue;
			const short ua = u_axis[w.axis];
			const short va = v_axis[w.axis];
			double sum_w = 0;
			for (idx v = 0; v < w.V; v++)
				for (idx u = 0; u < w.U; u++) {
					const int tc = w.plane_tc[static_cast<std::size_t>(v) * static_cast<std::size_t>(w.U) + static_cast<std::size_t>(u)];
					if (tc < 2 || tc - 2 != region.id)
						continue;
					sum_w += inletRegionProfileWeight<idx, double>(
						region.profile,
						static_cast<double>(region.lo[ua]),
						static_cast<double>(region.hi[ua]),
						static_cast<double>(region.lo[va]),
						static_cast<double>(region.hi[va]),
						static_cast<double>(u),
						static_cast<double>(v)
					);
				}
			// a degenerate (fully overwritten) claim rect has sum_w == 0 and
			// gets a zero scale; a zero amplitude also produces scale == 0
			if (sum_w == 0) {
				region.scale = 0;
				continue;
			}
			const double denom = base_normal * sum_w;
			if (denom == 0)
				throw std::invalid_argument(
					fmt::format(
						"finalizeInletRegions: PARABOLIC inlet region {} on plane (axis={}, sign={:+d}, offset={}) requires a nonzero "
						"base normal velocity component on axis {}; sum of profile weights is {}",
						region.id,
						region.axis,
						region.sign,
						region.planeOffset,
						region.axis,
						sum_w
					)
				);
			region.scale = static_cast<dreal>(static_cast<double>(region.amplitude) / denom);
		}
	}

	// site numbering: plane order (bounding bits then sorted authored
	// planes), cells row-major within each plane - replicated everywhere
	int sites = 0;
	std::vector<std::vector<int>> plane_site;
	plane_site.resize(planes.size());
	for (std::size_t wi = 0; wi < planes.size(); wi++) {
		const auto& w = planes[wi];
		plane_site[wi].assign(static_cast<std::size_t>(w.U) * static_cast<std::size_t>(w.V), -1);
		for (idx v = 0; v < w.V; v++)
			for (idx u = 0; u < w.U; u++) {
				const std::size_t uv = static_cast<std::size_t>(v) * static_cast<std::size_t>(w.U) + static_cast<std::size_t>(u);
				if (w.plane_tc[uv] == 0)
					continue;
				plane_site[wi][uv] = sites++;
			}
	}

	// overflow guard on the SETUP side: the kernel indexes the compressed
	// table as site * D + c in int arithmetic and the claim map stores the
	// site id as int, so the number of claimed sites must fit the int domain
	// with a factor of D headroom (unreachable on any allocatable lattice,
	// but this is the only place a violation can be diagnosed cleanly)
	if (static_cast<long long>(sites) * CONFIG::D > std::numeric_limits<int>::max())
		throw std::runtime_error(
			fmt::format(
				"finalizeInletRegions: {} claimed sites overflow the int site indexing (the limit is {} at D={})",
				sites,
				std::numeric_limits<int>::max() / CONFIG::D,
				CONFIG::D
			)
		);

	// store the resolved velocity per site (site-major compressed layout
	// site * D + c: UNIFORM imposes the authored amplitude along the inward
	// normal and keeps the DATA base velocity elsewhere and when the amplitude
	// is zero, including for DISCOVERED regions; PARABOLIC stores
	// base * scale * profile weight, which is zero when the amplitude is zero)
	os.hvelocities.setSize(static_cast<std::size_t>(sites) * static_cast<std::size_t>(CONFIG::D));
	for (std::size_t wi = 0; wi < planes.size(); wi++) {
		const auto& w = planes[wi];
		const short ua = u_axis[w.axis];
		const short va = v_axis[w.axis];
		for (idx v = 0; v < w.V; v++)
			for (idx u = 0; u < w.U; u++) {
				const std::size_t uv = static_cast<std::size_t>(v) * static_cast<std::size_t>(w.U) + static_cast<std::size_t>(u);
				const int site = plane_site[wi][uv];
				if (site < 0)
					continue;
				const int tc = w.plane_tc[uv];
				dreal vel[3] = {base[0], base[1], base[2]};
				if (tc == 1 && ! os.discover) {
					// legacy uniform inflow cells keep the base velocity verbatim
				}
				else {
					const int oid = (tc >= 2) ? tc - 2 : w.base_id + w.comp_ids[uv];
					const InletRegion& region = os.regions[static_cast<std::size_t>(oid)];
					if (region.profile == ProfileType::UNIFORM) {
						if (region.amplitude != 0)
							vel[region.axis] = static_cast<dreal>(-region.sign * static_cast<double>(region.amplitude));
					}
					else {
						const double weight = inletRegionProfileWeight<idx, double>(
							region.profile,
							static_cast<double>(region.lo[ua]),
							static_cast<double>(region.hi[ua]),
							static_cast<double>(region.lo[va]),
							static_cast<double>(region.hi[va]),
							static_cast<double>(u),
							static_cast<double>(v)
						);
						for (int c = 0; c < 3; c++)
							vel[c] = static_cast<dreal>(static_cast<double>(base[c]) * static_cast<double>(region.scale) * weight);
					}
				}
				for (int c = 0; c < CONFIG::D; c++)
					os.hvelocities[static_cast<std::size_t>(site) * CONFIG::D + static_cast<std::size_t>(c)] = vel[c];
			}
	}

	// re-stamp the claim map with the site ids (per-block ownership already
	// covers the shared claim setter's guard)
	for (std::size_t wi = 0; wi < planes.size(); wi++) {
		const auto& w = planes[wi];
		const short ua = u_axis[w.axis];
		const short va = v_axis[w.axis];
		for (idx v = 0; v < w.V; v++)
			for (idx u = 0; u < w.U; u++) {
				const int site = plane_site[wi][static_cast<std::size_t>(v) * static_cast<std::size_t>(w.U) + static_cast<std::size_t>(u)];
				if (site < 0)
					continue;
				idx3d g = 0;
				g[w.axis] = w.plane;
				g[ua] = u;
				g[va] = v;
				for (auto& block : nse.blocks)
					block.setInletRegionMap(g[0], g[1], g[2], site);
			}
	}

	// upload and publish into every block's kernel DATA (with zero claimed
	// sites the empty array publishes a null pointer, which the inflow() hook
	// treats as the legacy uniform path)
	os.dvelocities = os.hvelocities;
	for (auto& block : nse.blocks)
		block.data.inlet_region_velocities = os.dvelocities.getData();
	os.finalized = true;
}
