#include <doctest/doctest.h>

#include <cstdlib>
#include <string>
#include <stdexcept>

#include <TNL/Containers/Array.h>

#include "lbm3d/inlet_regions_lbm.h"
#include "lbm3d/d2q9/bc.h"
#include "lbm3d/d2q9/col_srt.h"
#include "lbm3d/d2q9/macro.h"
#include "lbm3d/d2q9/streaming_AA.h"
#include "lbm3d/d2q9/streaming_AB_PULL.h"

using TRAITS = Traits<double, double, int>;
using COLL = D2Q9_SRT<TRAITS>;
using CONFIG_AB = LBM_CONFIG<
	TRAITS,
	D2Q9_KernelStruct,
	NSE_Data_InletRegions,
	COLL,
	COLL::EQ,
	D2Q9_STREAMING_AB_PULL<TRAITS>,
	D2Q9_BC_All,
	D2Q9_MACRO_Default<TRAITS>>;
using CONFIG_GHOST =
	LBM_CONFIG<TRAITS, D2Q9_KernelStruct, NSE_Data_InletRegions, COLL, COLL::EQ, D2Q9_STREAMING_AA<TRAITS>, D2Q9_BC_All, D2Q9_MACRO_Default<TRAITS>>;

using idx = TRAITS::idx;
using idx3d = TRAITS::idx3d;
using lat_t = Lattice<3, TRAITS::real, idx>;

static lat_t makeLat(idx nx, idx ny)
{
	lat_t lat;
	lat.global = lat_t::CoordinatesType(nx, ny, 1);
	lat.physDl = 1;
	lat.physDt = 1;
	lat.physViscosity = 1;
	return lat;
}

template <typename CONFIG>
static void setBoundaryMap(LBM<CONFIG>& nse, idx nx, idx ny, bool ghost_x)
{
	using BC = typename CONFIG::BC;
	nse.resetMap(BC::GEO_FLUID);
	if (ghost_x) {
		nse.setBoundaryX(0, BC::GEO_NOTHING);
		nse.setBoundaryX(nx - 1, BC::GEO_NOTHING);
	}
	nse.setBoundaryY(0, BC::GEO_WALL);
	nse.setBoundaryY(ny - 1, BC::GEO_WALL);
}

TEST_SUITE_BEGIN("inlet_regions_state");

TEST_CASE("discover-false-unclaimed-base-fallback")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	using BC = CONFIG_AB::BC;
	setBoundaryMap(nse, nx, ny, true);
	nse.blocks.front().data.inflow_vx = 0.5;
	nse.blocks.front().data.inflow_vy = 0.1;
	nse.blocks.front().data.inflow_vz = 0;

	InletRegionsState<TRAITS> os;
	os.discover = false;
	addInletRegion(nse, os, 0, -1, 1, idx3d{1, 1, 0}, idx3d{1, 2, 0}, ProfileType::UNIFORM, 0.2);
	nse.setMap(1, 3, 0, BC::GEO_INFLOW_MOMENT);
	finalizeInletRegions(nse, os);

	REQUIRE(os.hvelocities.getSize() == 3U * CONFIG_AB::D);
	for (std::size_t c = 0; c < CONFIG_AB::D; c++)
		for (std::size_t s = 0; s < 2; s++)
			CHECK(os.hvelocities[s * CONFIG_AB::D + c] == (c == 0 ? 0.2 : 0.1));
	for (std::size_t c = 0; c < CONFIG_AB::D; c++)
		CHECK(os.hvelocities[2 * CONFIG_AB::D + c] == (c == 0 ? 0.5 : 0.1));

	CHECK_THROWS_AS(finalizeInletRegions(nse, os), std::logic_error);
	CHECK_THROWS_AS(addInletRegion(nse, os, 0, -1, 1, idx3d{1, 1, 0}, idx3d{1, 1, 0}), std::logic_error);
}

TEST_CASE("discover-bounding-plane")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	using BC = CONFIG_AB::BC;
	setBoundaryMap(nse, nx, ny, false);
	for (idx y = 1; y < ny - 1; y++)
		nse.setMap(0, y, 0, BC::GEO_INFLOW_MOMENT);
	nse.blocks.front().data.inflow_vx = 0.5;
	nse.blocks.front().data.inflow_vy = 0.1;

	InletRegionsState<TRAITS> os;
	finalizeInletRegions(nse, os);

	REQUIRE(os.regions.size() == 1U);
	CHECK(os.regions[0].origin == InletRegionOrigin::DISCOVERED);
	CHECK(os.regions[0].axis == 0);
	CHECK(os.regions[0].sign == -1);
	CHECK(os.regions[0].planeOffset == 0);
	REQUIRE(os.hvelocities.getSize() == 3U * CONFIG_AB::D);
	for (std::size_t c = 0; c < CONFIG_AB::D; c++)
		for (std::size_t s = 0; s < 3; s++)
			CHECK(os.hvelocities[s * CONFIG_AB::D + c] == (c == 0 ? 0.5 : 0.1));
}

TEST_CASE("discover-false-bounding-plane-fallback")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	using BC = CONFIG_AB::BC;
	setBoundaryMap(nse, nx, ny, false);
	for (idx y = 1; y < ny - 1; y++)
		nse.setMap(0, y, 0, BC::GEO_INFLOW_MOMENT);
	nse.blocks.front().data.inflow_vx = 0.5;
	nse.blocks.front().data.inflow_vy = 0.1;

	InletRegionsState<TRAITS> os;
	os.discover = false;
	finalizeInletRegions(nse, os);

	CHECK(os.regions.empty());
	REQUIRE(os.hvelocities.getSize() == 3U * CONFIG_AB::D);
	for (std::size_t c = 0; c < CONFIG_AB::D; c++)
		for (std::size_t s = 0; s < 3; s++)
			CHECK(os.hvelocities[s * CONFIG_AB::D + c] == (c == 0 ? 0.5 : 0.1));
}

TEST_CASE("discover-complement-component")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	using BC = CONFIG_AB::BC;
	setBoundaryMap(nse, nx, ny, true);
	nse.blocks.front().data.inflow_vx = 0.5;
	nse.blocks.front().data.inflow_vy = 0.1;

	InletRegionsState<TRAITS> os;
	addInletRegion(nse, os, 0, -1, 1, idx3d{1, 1, 0}, idx3d{1, 2, 0}, ProfileType::UNIFORM, 0.2);
	nse.setMap(1, 3, 0, BC::GEO_INFLOW_MOMENT);
	finalizeInletRegions(nse, os);

	REQUIRE(os.regions.size() == 2U);
	CHECK(os.regions[1].origin == InletRegionOrigin::DISCOVERED);
	REQUIRE(os.hvelocities.getSize() == 3U * CONFIG_AB::D);
	for (std::size_t c = 0; c < CONFIG_AB::D; c++)
		CHECK(os.hvelocities[2 * CONFIG_AB::D + c] == (c == 0 ? 0.5 : 0.1));
}

TEST_CASE("parabolic-non-unit-base-target-flux")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	setBoundaryMap(nse, nx, ny, true);
	nse.blocks.front().data.inflow_vx = 2.0;
	nse.blocks.front().data.inflow_vy = 0;
	nse.blocks.front().data.inflow_vz = 0;

	InletRegionsState<TRAITS> os;
	os.discover = false;
	addInletRegion(nse, os, 0, -1, 1, idx3d{1, 1, 0}, idx3d{1, 2, 0}, ProfileType::PARABOLIC, 0.3);
	finalizeInletRegions(nse, os);

	REQUIRE(os.hvelocities.getSize() == 2U * CONFIG_AB::D);
	CHECK(os.hvelocities[0] == doctest::Approx(0.15));
	CHECK(os.hvelocities[1] == doctest::Approx(0.0));
	CHECK(os.hvelocities[CONFIG_AB::D] == doctest::Approx(0.15));
	CHECK(os.hvelocities[CONFIG_AB::D + 1] == doctest::Approx(0.0));
	CHECK(os.hvelocities[0] + os.hvelocities[CONFIG_AB::D] == doctest::Approx(0.3));
}

TEST_CASE("parabolic-zero-normal-base-rejected")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	setBoundaryMap(nse, nx, ny, true);
	nse.blocks.front().data.inflow_vx = 0;
	nse.blocks.front().data.inflow_vy = 1;

	InletRegionsState<TRAITS> os;
	os.discover = false;
	addInletRegion(nse, os, 0, -1, 1, idx3d{1, 1, 0}, idx3d{1, 2, 0}, ProfileType::PARABOLIC, 0.3);
	CHECK_THROWS_AS(finalizeInletRegions(nse, os), std::invalid_argument);
}

TEST_CASE("ghost-layer-outermost-inflow-rejected")
{
	constexpr idx nx = 6;
	constexpr idx ny = 5;
	LBM<CONFIG_GHOST> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	nse.allocateHostData();
	using BC = CONFIG_GHOST::BC;
	setBoundaryMap(nse, nx, ny, true);

	InletRegionsState<TRAITS> os;
	CHECK_THROWS_AS(addInletRegion(nse, os, 0, -1, 0, idx3d{0, 1, 0}, idx3d{0, 2, 0}, ProfileType::UNIFORM, 0.1), std::invalid_argument);

	nse.setMap(0, 2, 0, BC::GEO_INFLOW_MOMENT);
	bool threw = false;
	try {
		finalizeInletRegions(nse, os);
	}
	catch (const std::runtime_error& err) {
		threw = std::string(err.what()).find("outermost") != std::string::npos;
	}
	CHECK(threw);
}

TEST_CASE("inlet-regions multi-rank np4 cross-rank-plane")
{
	if (TNL::MPI::GetSize(MPI_COMM_WORLD) != 4)
		return;
	setenv("TNL_LBM_FORCE_DECOMPOSITION", "2,2,1", 1);

	constexpr idx nx = 6;
	constexpr idx ny = 6;
	LBM<CONFIG_AB> nse(MPI_COMM_WORLD, makeLat(nx, ny));
	unsetenv("TNL_LBM_FORCE_DECOMPOSITION");
	nse.allocateHostData();
	nse.allocateDeviceData();
	using BC = CONFIG_AB::BC;
	setBoundaryMap(nse, nx, ny, true);
	nse.setBoundaryX(2, BC::GEO_NOTHING);
	nse.setMap(2, 1, 0, BC::GEO_NOTHING);
	nse.blocks.front().data.inflow_vx = 0;
	nse.blocks.front().data.inflow_vy = 0;

	InletRegionsState<TRAITS> os;
	addInletRegion(nse, os, 0, -1, 3, idx3d{3, 1, 0}, idx3d{3, 4, 0}, ProfileType::UNIFORM, 0.2);
	finalizeInletRegions(nse, os);

	REQUIRE(os.hvelocities.getSize() == 4U * CONFIG_AB::D);
	for (std::size_t s = 0; s < 4; s++)
		CHECK(os.hvelocities[s * CONFIG_AB::D] == doctest::Approx(0.2));
}

TEST_SUITE_END();
