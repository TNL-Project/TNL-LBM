#pragma once

#include <cstdint>
#include <future>
#include <vector>
#include <string>

#include <sys/stat.h>
#include <sys/wait.h>

#include <TNL/Containers/Array.h>
#include <TNL/Containers/StaticVector.h>
#include <TNL/Timer.h>
#include <adios2.h>
#include <fmt/core.h>
#include <spdlog/spdlog.h>

#include "lbm.h"
#include "lbm_block.h"
#include "checkpoint.h"

#include "DataManager.h"
#include "UniformDataWriter.h"

// ibm: lagrangian filament/surface
#include "lagrange_3D.h"

// sparse box origin+length where to plot - can be just a part of the domain
template <typename IDX>
struct probe3Dcut
{
	IDX ox, oy, oz;	 // lower left front point
	IDX lx, ly, lz;	 // length
	std::string name;
	int cycle;
};

template <typename IDX>
struct probe2Dcut
{
	int type;  // 0=X, 1=Y, 2=Z
	std::string name;
	IDX position;  // x/y/z ... LBM units ... int
	int cycle;
};

// for print/stat/write/reset counters
template <typename REAL>
struct counter
{
	int count = 0;
	REAL period = -1.0;
	bool action(REAL time)
	{
		return period > 0 && time >= count * period;
	}
};

enum Actions : std::uint8_t
{
	STAT_RESET,
	STAT2_RESET,
	PRINT,
	OUT2D,
	OUT3D,
	OUT3DCUT,
	PROBE1,
	PROBE2,
	PROBE3,
	SAVESTATE,
	MAX_COUNTER,
};

template <typename NSE>
struct State
{
	using NSE_type = NSE;
	using TRAITS = typename NSE::TRAITS;
	using BLOCK_NSE = LBM_BLOCK<NSE>;
	using Lagrange3D = ::Lagrange3D<LBM<NSE>>;

	using map_t = typename TRAITS::map_t;
	using idx = typename TRAITS::idx;
	using dreal = typename TRAITS::dreal;
	using real = typename TRAITS::real;
	using point_t = typename TRAITS::point_t;
	using idx3d = typename TRAITS::idx3d;
	using lat_t = typename LBM<NSE>::lat_t;

	using T_PROBE3DCUT = probe3Dcut<idx>;
	using T_PROBE2DCUT = probe2Dcut<idx>;
	using T_COUNTER = counter<real>;

	std::string id;

	adios2::ADIOS adios;
	DataManager dataManager;
	CheckpointManager checkpoint;

	LBM<NSE> nse;

	// Generated once on demand from discovered output variables (Fides JSON for Catalyst)
	bool fidesJsonGenerated = false;

	std::array<T_COUNTER, MAX_COUNTER> cnt;
	std::vector<T_PROBE3DCUT> probe3Dvec;
	std::vector<T_PROBE2DCUT> probe2Dvec;

	// Immersed boundary method
	Lagrange3D ibm;

	// Attributes for incremental GLUPS calculation
	int glups_prev_iterations = 0;
	double glups_prev_time = 0;

	// Pending async I/O from AfterSimUpdate (single-process overlap with SimUpdate)
	std::future<void> pendingIO_;
	bool asyncIOAllowed = true;
	bool probe_needs_macro_on_host = true;
	// Ranks sharing this node; filled by SimInit() so the virtual memory
	// estimate does not need MPI collectives (0 means unknown, treated as 1).
	int ranksPerNode = 0;
	void waitForPendingIO();

	// Timers for profiling
	TNL::Timer timer_SimInit, timer_SimUpdate, timer_AfterSimUpdate, timer_compute, timer_compute_overlaps, timer_wait_communication,
		timer_wait_computation, timer_wait_io;

	// Constructors
	State() = delete;

	template <typename... ARGS>
	State(const std::string& id, const TNL::MPI::Comm& communicator, lat_t lat, const std::string& adiosConfigPath = "adios2.xml", ARGS&&... args);

	// Destructor
	virtual ~State();

	void writePoints(const char* name, real time, int cycle);
	void writePoints(const char* name, real time, int cycle, const typename Lagrange3D::HLPVECTOR& hLL_lat);

	// how often to probe/print/write/stat
	virtual void probe1() {}
	virtual void probe2() {}
	virtual void probe3() {}
	virtual void statReset() {}
	virtual void stat2Reset() {}

	// data output
	void write2D(real time, int cycle);
	template <typename... ARGS>
	void add2Dcut_X(idx x, const char* fmt, ARGS... args);
	template <typename... ARGS>
	void add2Dcut_Y(idx y, const char* fmt, ARGS... args);
	template <typename... ARGS>
	void add2Dcut_Z(idx z, const char* fmt, ARGS... args);

	void write3D(real time, int cycle);

	virtual void predefineOutputVariables(
		const std::string& ioName, const BLOCK_NSE& block, const adios2::Dims& shape, const adios2::Dims& start, const adios2::Dims& count
	);
	void predefine3D(const std::string& ioName, const BLOCK_NSE& block);
	void predefine2D(const std::string& ioName, const BLOCK_NSE& block, int cutType);
	void predefine3Dcut(const std::string& ioName, const BLOCK_NSE& block, const T_PROBE3DCUT& probe);

	void ensureFidesJsonModel(const std::string& dimsVariable, const std::vector<std::string>& fields);

	// 3D cuts
	void write3Dcut(real time, int cycle);
	template <typename... ARGS>
	void add3Dcut(idx ox, idx oy, idx oz, idx lx, idx ly, idx lz, const char* fmt, ARGS... args);

	// "internal" method which outputs implicit variables (e.g. TIME and wall)
	virtual void outputDataPhase1(UniformDataWriter<TRAITS>& writer, std::size_t block_index, const idx3d& begin, const idx3d& end, real time);

	// main entry points for extending in derived classes
	[[nodiscard]] virtual std::vector<std::string> getOutputDataNames() const
	{
		return {};
	}
	virtual void outputData(UniformDataWriter<TRAITS>& writer, const BLOCK_NSE& block, const idx3d& begin, const idx3d& end) {}

	bool projectPNG_X(
		const std::string& filename,
		idx x0,
		bool rotate = false,
		bool mirror = false,
		bool flip = false,
		real amin = 0,
		real amax = 1,
		real bmin = 0,
		real bmax = 1
	);	// amin, amax, bmin, bmax ... used for cropping, see the code
	bool projectPNG_Y(
		const std::string& filename,
		idx y0,
		bool rotate = false,
		bool mirror = false,
		bool flip = false,
		real amin = 0,
		real amax = 1,
		real bmin = 0,
		real bmax = 1
	);	// amin, amax, bmin, bmax ... used for cropping, see the code
	bool projectPNG_Z(
		const std::string& filename,
		idx z0,
		bool rotate = false,
		bool mirror = false,
		bool flip = false,
		real amin = 0,
		real amax = 1,
		real bmin = 0,
		real bmax = 1
	);	// amin, amax, bmin, bmax ... used for cropping, see the code

	// simulation control
	virtual bool estimateMemoryDemands();  // called from State constructor
	virtual void reset();
	virtual void resetDFs();				  // called from State::reset -- sets the initial DFs on GPU
	virtual void setupBoundaries() {}		  // called from State::reset and, for inlet-region-capable DATA, on restart from State::SimInit
	virtual void SimInit();					  // called from core.h -- before time loop
	virtual void updateKernelData();		  // called from core.h -- calls updateKernelData on all LBM blocks
	virtual void updateKernelVelocities() {}  // called from core.h -- setup current velocity profile for the Kernel
	virtual void SimUpdate();				  // called from core.h -- from the time loop, once per time step
	virtual void AfterSimUpdate();			  // called from core.h -- once before the time loop and then after each SimUpdate() call
	virtual void AfterSimFinished();		  // called from core.h -- at the end of the simulation (after the time loop)
	virtual void computeBeforeLBMKernel() {}  // called from core.h just before the main LBMKernel -- extra kernels e.g. for the non-Newtonian model
	virtual void computeAfterLBMKernel() {}	  // called from core.h after the main LBMKernel -- extra kernels e.g. for the coupled LBM-MHFEM solver
	virtual void copyAllToDevice();			  // called from SimInit -- copy the initial state to the GPU
	virtual void copyAllToHost();			  // called from core.h -- inside the time loop before saving state

	/* Checks if the solver can compute the requested simulation. The following
	 * factors are considered:
	 *
	 * 1. If there is another instance of the solver running on the same
	 *    `results_{id}` directory, this function returns `false`. Otherwise,
	 * 	  this instance locks the `results_{id}` directory using `flock`.
	 * 2. If the "loadstate" flag exists in the `results_{id}`, this function
	 *	  returns `true`.
	 * 3. If either "finished" or "terminated" flag exists in the `results_{id}`,
	 *	  this function return `false`.
	 * 4. Otherwise, this function returns `true`.
	 *
	 * All conditions are checked by rank 0 and broadcast to all other ranks.
	 * Hence, the result is consistent across all MPI ranks.
	 *
	 * The "loadstate" flag is checked in `State::SimInit` and created/deleted
	 * in the `execute` function in `core.h`. The "finished" and "terminated"
	 * flags are created in the `execute` function in `core.h`.
	 */
	bool canCompute();
	int lock_fd = -1;

	void flagCreate(const char* flagname);
	void flagDelete(const char* flagname);
	bool flagExists(const char* flagname);

	// checkpoint data in the main State class
	void checkpointState(adios2::Mode mode);
	// checkpoint additional data in subclasses of State
	virtual void checkpointStateLocal(adios2::Mode mode) {}
	// called periodically through cnt[SAVESTATE]
	void saveState();
	void loadState();

	// timers for walltime, GLUPS and ETA calculations
	TNL::Timer timer_total;
	long wallTime = -1;	 // maximum allowed wallTime in seconds, use negative value to disable wall time check
	bool wallTimeReached();
	double getWallTime(
		bool collective = false
	);	// collective: must be true when called by all MPI ranks and false otherwise (e.g. when called only by rank 0)

private:
	// Enumerate and report interior outflow regions.
	//
	// Groups outflow-tagged cells (the BC::isOutflowPassBC tag set seen by the
	// outflow-pass machinery) by detected (axis, sign) and plane offset, then
	// merges per-rank counts with one Allgather/Allgatherv round. Disjoint cell
	// ownership makes the sums partition-independent.
	//
	// Report-only: nothing is stamped and no map is written. Execution coverage
	// of interior outflow comes from updateOutflowPassRegion() in
	// copyMapToDevice().
	//
	// Rank 0 reports only interior planes; bounding planes (direct stamps at
	// 0/N-1 and ghost-layer idiom at 1/N-2) are legacy-known and stay silent so
	// legacy stdout is unchanged. Runs unconditionally (independent of the
	// inflow discovery flag) and exits early when no rank owns outflow-tagged
	// cells.
	//
	// Invoked from reset() after setupBoundaries() and host-map halo
	// synchronization, when the host hmap is final.
	void discoverOutflowPlanes();
};

#include "state.hpp"
