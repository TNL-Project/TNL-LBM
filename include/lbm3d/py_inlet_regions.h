#pragma once

#include <nanobind/nanobind.h>
#include <pytnl/pytnl.h>

#include "inlet_regions_lbm.h"
#include "lbm.h"

// Python surface of the inlet-regions management: the sim-side state is an
// InletRegionsState instance owned by the Python StateLocal, and the same
// universal free functions the C++ sims call (addInletRegion to stamp claims,
// finalizeInletRegions to carve/validate/discover/publish) operate on the
// State's LBM and that instance. The kernel-facing DATA is untouched; whether
// a CONFIG has inlet-region state is controlled by the has_inlet_regions_v
// trait.
template <typename CONFIG>
void export_InletRegions(nb::module_& m)
{
	using TRAITS = typename CONFIG::TRAITS;
	using OS = InletRegionsState<TRAITS>;
	using idx = typename TRAITS::idx;
	using idx3d = typename TRAITS::idx3d;
	using dreal = typename TRAITS::dreal;

	nb::enum_<ProfileType>(m, "ProfileType").value("UNIFORM", ProfileType::UNIFORM).value("PARABOLIC", ProfileType::PARABOLIC);

	nb::class_<OS>(m, "InletRegionsState")
		.def(nb::init<>())
		.def_rw("discover", &OS::discover, "Enable complementary inlet-region discovery (default: True).");

	m.def(
		"addInletRegion",
		[](LBM<CONFIG>& nse, OS& os, short axis, short sign, idx planeOffset, idx3d lo, idx3d hi, ProfileType profile, dreal amplitude)
		{
			return addInletRegion(nse, os, axis, sign, planeOffset, lo, hi, profile, amplitude).id;
		},
		nb::arg("nse"),
		nb::arg("regions"),
		nb::arg("axis"),
		nb::arg("sign"),
		nb::arg("plane_offset"),
		nb::arg("lo"),
		nb::arg("hi"),
		nb::arg("profile") = ProfileType::UNIFORM,
		nb::arg("amplitude") = 0.0,
		"Register an inlet region on a directed plane. `sign` is the outward normal; UNIFORM amplitude is the "
		"inward-normal velocity (zero preserves the full DATA base velocity), while PARABOLIC amplitude is the "
		"positive target inward volumetric flux (zero yields zero scaled velocities when the base normal component "
		"is nonzero). Returns the region id."
	);
	m.def(
		"finalizeInletRegions",
		[](LBM<CONFIG>& nse, OS& os)
		{
			finalizeInletRegions(nse, os);
		},
		nb::arg("nse"),
		nb::arg("regions"),
		"Finalize once: carve and validate authored boundaries, optionally discover the complement, and "
		"upload precomputed per-site velocities."
	);
}
