#pragma once

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

#include <nlohmann/json.hpp>
#include <png.h>
#include <TNL/Timer.h>

#include "state.h"
#include "kernels.h"
#include "UnstructuredPointsWriter.h"

#include "../lbm_common/cgroup.h"
#include "../lbm_common/fileutils.h"
#include "../lbm_common/logging.h"
#include "../lbm_common/png_tool.h"

template <typename NSE>
template <typename... ARGS>
State<NSE>::State(const std::string& id, const TNL::MPI::Comm& communicator, lat_t lat, const std::string& adiosConfigPath, ARGS&&... args)
: id(id),
#ifdef HAVE_MPI
  adios(adiosConfigPath, communicator),
#else
  adios(adiosConfigPath),
#endif
  dataManager(&adios),
  checkpoint(dataManager),
  nse(communicator, lat, std::forward<ARGS>(args)...),
  ibm(nse, id)
{
	// Try to lock the results directory
	if (nse.rank == 0) {
		const std::string lock_filename = fmt::format("results_{}/lock", id);
		create_parent_directories(lock_filename.c_str());
		lock_fd = tryLockFile(lock_filename.c_str());
	}

	// let all ranks know if we have a lock
	bool have_lock = lock_fd >= 0;
	TNL::MPI::Bcast(&have_lock, 1, 0, communicator);

	// initialize default spdlog logger (check the lock to avoid writing
	// to log files opened by another instance)
	if (have_lock)
		init_logging(id, communicator);

#ifdef HAVE_MPI
	int mpi_thread_support = MPI_THREAD_SINGLE;
	MPI_Query_thread(&mpi_thread_support);
	asyncIOAllowed = mpi_thread_support >= MPI_THREAD_MULTIPLE;
	if (TNL::MPI::GetRank(communicator) == 0) {
		spdlog::info("MPI thread support provided: {} (MPI_THREAD_MULTIPLE={})", mpi_thread_support, static_cast<int>(MPI_THREAD_MULTIPLE));
		if (! asyncIOAllowed)
			spdlog::warn("Disabling std::async I/O because MPI did not provide MPI_THREAD_MULTIPLE.");
	}
#endif

	if (dataManager.isPluginEngine()) {
		dataManager.setPluginDataModelPath(fmt::format("results_{}/lbm-fides.json", id));
	}

	// Start the timer for the simulation
	timer_total.start();
}

template <typename NSE>
State<NSE>::~State()
{
	deinit_logging();
	releaseLock(lock_fd);
}

template <typename NSE>
void State<NSE>::ensureFidesJsonModel(const std::string& dimsVariable, const std::vector<std::string>& fields)
{
	// Only needed for the Catalyst plugin engine.
	if (! dataManager.isPluginEngine()) {
		return;
	}

	if (fidesJsonGenerated) {
		return;
	}

	// Generate once per run
	fidesJsonGenerated = true;

	// Write the generated json model next to the simulation outputs.
	const std::string jsonPath =
		! dataManager.getPluginDataModelPath().empty() ? dataManager.getPluginDataModelPath() : fmt::format("results_{}/lbm-fides.json", id);
	if (nse.rank == 0) {
		using nlohmann::json;

		// Make sure parent directories exist
		create_parent_directories(jsonPath.c_str());

		const std::string dimVar = dimsVariable.empty() ? std::string("wall") : dimsVariable;

		json model;
		model["data_sources"] = json::array({json{{"name", "source"}, {"filename_mode", "input"}}});
		model["step_information"] = json{{"data_source", "source"}, {"variable", "TIME"}};

		const auto origin = nse.lat.lbm2physPoint(0, 0, 0);
		const double dl = static_cast<double>(nse.lat.physDl);

		model["coordinate_system"] = json{
			{
				"array",
				json{
					{"array_type", "uniform_point_coordinates"},
					{"dimensions", json{{"source", "variable_dimensions"}, {"data_source", "source"}, {"variable", dimVar}}},
					{"origin", json{{"source", "array"}, {"values", json::array({origin.x(), origin.y(), origin.z()})}}},
					{"spacing", json{{"source", "array"}, {"values", json::array({dl, dl, dl})}}},
				},
			},
		};

		model["cell_set"] = json{
			{"cell_set_type", "structured"},
			{"dimensions", json{{"source", "variable_dimensions"}, {"data_source", "source"}, {"variable", dimVar}}},
		};

		json fieldsArr = json::array();
		for (const auto& f : fields) {
			fieldsArr.push_back(
				json{
					{"name", f},
					{"association", "points"},
					{"array", json{{"array_type", "basic"}, {"data_source", "source"}, {"variable", f}}},
				}
			);
		}
		model["fields"] = std::move(fieldsArr);

		json root;
		root["LBM-Cartesian-grid"] = std::move(model);

		std::ofstream out(jsonPath);
		if (! out) {
			throw std::runtime_error(fmt::format("Failed to open Fides JSON file for writing: {}", jsonPath));
		}
		out << std::setw(2) << root << "\n";
	}

	TNL::MPI::Barrier();
}

template <typename NSE>
void State<NSE>::flagCreate(const char* flagname)
{
	if (nse.rank != 0)
		return;

	const std::string fname = fmt::format("results_{}/flag.{}", id, flagname);
	create_file(fname.c_str());
}

template <typename NSE>
void State<NSE>::flagDelete(const char* flagname)
{
	if (nse.rank != 0)
		return;

	const std::string fname = fmt::format("results_{}/flag.{}", id, flagname);
	if (fileExists(fname.c_str()))
		remove(fname.c_str());
}

template <typename NSE>
bool State<NSE>::flagExists(const char* flagname)
{
	const std::string fname = fmt::format("results_{}/flag.{}", id, flagname);
	return fileExists(fname.c_str());
}

template <typename NSE>
bool State<NSE>::canCompute()
{
	bool result;
	if (nse.rank == 0) {
		if (lock_fd < 0) {
			spdlog::warn("Failed to lock the results_{} directory. Is there another instance of the solver running?", id);
			result = false;
		}
		else if (flagExists("loadstate")) {
			result = true;
		}
		else if (flagExists("finished")) {
			spdlog::info("The simulation results directory is in finished state, there is nothing to compute.");
			result = false;
		}
		else if (flagExists("terminated")) {
			spdlog::warn("The simulation results directory is in terminated state, there is nothing to compute.");
			result = false;
		}
		else {
			result = true;
		}
	}
	TNL::MPI::Bcast(&result, 1, 0, nse.communicator);
	return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// UNSTRUCTURED POINTS
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
void State<NSE>::writePoints(const char* name, real time, int cycle)
{
	if (! ibm.allocated)
		ibm.convertLagrangianPoints();

	// synchronize hLL_lat if points movement is computed on the GPU
	if (ibm.use_LL_velocity_in_solution && ibm.computeVariant != IbmCompute::CPU) {
		ibm.hLL_lat = ibm.dLL_lat;
		ibm.hLL_velocity_lat = ibm.dLL_velocity_lat;
	}

	writePoints(name, time, cycle, ibm.hLL_lat);
}

template <typename NSE>
void State<NSE>::writePoints(const char* name, real time, int cycle, const typename Lagrange3D::HLPVECTOR& hLL_lat)
{
	const std::string fname = fmt::format("results_{}/output_points/{}", id, name);
	create_parent_directories(fname.c_str());

	const std::string& coordinates_variable = "points";
	const std::string& connectivity_variable = "connectivity";
	const std::string cell_types_variable = "cell_types";

	dataManager.prepareIO(fname);
	if (! dataManager.isVariableDefined<real>("TIME", fname)) {
		// Define all variables before creating an engine
		// TODO: make it distributed
		adios2::Dims shape3{static_cast<std::size_t>(hLL_lat.getSize()), static_cast<std::size_t>(3)};
		adios2::Dims start3{static_cast<std::size_t>(0), static_cast<std::size_t>(0)};
		adios2::Dims count3{static_cast<std::size_t>(hLL_lat.getSize()), static_cast<std::size_t>(3)};
		// NOLINTNEXTLINE(readability-suspicious-call-argument) heuristic flags the (name, ioName) pair though the order is correct
		dataManager.template defineData<float>(coordinates_variable, shape3, start3, count3, fname);

		adios2::Dims shape{static_cast<std::size_t>(hLL_lat.getSize()), static_cast<std::size_t>(1)};
		adios2::Dims start{static_cast<std::size_t>(0), static_cast<std::size_t>(0)};
		adios2::Dims count{static_cast<std::size_t>(hLL_lat.getSize()), static_cast<std::size_t>(1)};
		dataManager.template defineData<idx>(connectivity_variable, shape, start, count, fname);

		// NOLINTNEXTLINE(readability-suspicious-call-argument) heuristic flags the (name, ioName) pair though the order is correct
		dataManager.template defineData<std::uint32_t>(cell_types_variable, fname);
		dataManager.template defineData<idx>("number_of_points", fname);
		dataManager.template defineData<real>("TIME", fname);
	}
	if (! dataManager.isEngineOpen(fname)) {
		// Open as Append after the first cycle
		const auto mode = (cycle == 0) ? adios2::Mode::Write : adios2::Mode::Append;
		dataManager.openEngine(fname, mode);
	}
	dataManager.beginStep(fname);

	UnstructuredPointsWriter<TRAITS> writer(dataManager, fname, coordinates_variable, connectivity_variable, cell_types_variable);

	std::vector<float> points_data;
	std::vector<idx> connectivity_data;
	for (idx i = 0; i < hLL_lat.getSize(); i++) {
		const point_t phys = nse.lat.lbm2physPoint(hLL_lat[i]);
		points_data.push_back(phys.x());
		points_data.push_back(phys.y());
		points_data.push_back(phys.z());
		// vertices are not connected so connectivity_data contains only vertex indices
		connectivity_data.push_back(i);
	}
	writer.write(coordinates_variable, points_data, 3, hLL_lat.getSize());
	writer.write(connectivity_variable, connectivity_data, 1, hLL_lat.getSize());

	// This is only for the ADIOS2VTXReader
	const std::uint32_t cell_type = 1;	// VTK_VERTEX
	writer.write(cell_types_variable, cell_type);

	// This is only for the ADIOS2VTXReader
	const idx npoints = hLL_lat.getSize();
	writer.write("number_of_points", npoints);

	writer.write("TIME", time);

	dataManager.endStep(fname);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// 3D OUTPUT
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
void State<NSE>::outputDataPhase1(UniformDataWriter<TRAITS>& writer, std::size_t block_index, const idx3d& begin, const idx3d& end, real time)
{
	writer.write("TIME", time);
	writer.write("wall", nse.blocks[block_index].hmap, begin, end);
	this->outputData(writer, nse.blocks[block_index], begin, end);
}

template <typename NSE>
void State<NSE>::write3D(real time, int cycle)
{
	const std::string fname = fmt::format("results_{}/output_3D", id);
	create_parent_directories(fname.c_str());

	dataManager.prepareIO(fname);
	predefine3D(fname, nse.blocks.front());
	if (! dataManager.isEngineOpen(fname)) {
		// Open as Append after the first cycle
		const auto mode = (cycle == 0) ? adios2::Mode::Write : adios2::Mode::Append;
		dataManager.openEngine(fname, mode);
	}
	dataManager.beginStep(fname);

	TNL::Timer timer;
	timer.start();
	for (std::size_t i = 0; i < nse.blocks.size(); i++) {
		const auto& block = nse.blocks[i];
		const point_t origin = nse.lat.lbm2physPoint(0, 0, 0);

		// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
		// for PointData between subdomains in Paraview
		// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
		idx3d overlap = {0, 0, 0};
		if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
			overlap.x() = 1;
		if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
			overlap.y() = 1;
		if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
			overlap.z() = 1;
		idx3d local_size = block.local + overlap;

		UniformDataWriter<TRAITS> writer(block.global, local_size, block.offset, origin, nse.lat.physDl, dataManager, fname);
		idx3d begin = block.offset;
		idx3d end = block.offset + local_size;
		outputDataPhase1(writer, i, begin, end, time);
	}

	dataManager.endStep(fname);
	spdlog::info("Output {} written, time {:f}, cycle {:d}", fname, time, cycle);

	timer.stop();
	spdlog::info("write3D saved in: {:.2f} seconds", timer.getRealTime());
}

template <typename NSE>
void State<NSE>::predefineOutputVariables(
	const std::string& ioName, const BLOCK_NSE& block, const adios2::Dims& shape, const adios2::Dims& start, const adios2::Dims& count
)
{
	// Check if already predefined
	if (dataManager.isVariableDefined<real>("TIME", ioName))
		return;

	// Build a field list for auto-generation of the Fides JSON data model.
	std::vector<std::string> fidesFields;
	fidesFields.reserve(16);
	fidesFields.emplace_back("wall");
	std::string dimsVariable;

	dataManager.defineData<real>("TIME", ioName);
	spdlog::info("Defined variable 'TIME'");

	dataManager.defineData<map_t>("wall", shape, start, count, ioName);
	spdlog::info("Predefined output variable 'wall'");

	for (const std::string& varName : getOutputDataNames()) {
		dataManager.defineData<dreal>(varName, shape, start, count, ioName);
		spdlog::info("Predefined output variable '{}'", varName);

		fidesFields.push_back(varName);
		if (dimsVariable.empty() || varName == "lbm_density") {
			dimsVariable = varName;
		}
	}

	ensureFidesJsonModel(dimsVariable, fidesFields);
}

template <typename NSE>
void State<NSE>::predefine3D(const std::string& ioName, const BLOCK_NSE& block)
{
	// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
	// for PointData between subdomains in Paraview
	// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
	idx3d overlap = {0, 0, 0};
	if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
		overlap.x() = 1;
	if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
		overlap.y() = 1;
	if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
		overlap.z() = 1;
	idx3d local_size = block.local + overlap;

	const adios2::Dims shape{
		static_cast<std::size_t>(block.global.z()),
		static_cast<std::size_t>(block.global.y()),
		static_cast<std::size_t>(block.global.x()),
	};
	const adios2::Dims start{
		static_cast<std::size_t>(block.offset.z()),
		static_cast<std::size_t>(block.offset.y()),
		static_cast<std::size_t>(block.offset.x()),
	};
	const adios2::Dims count{
		static_cast<std::size_t>(local_size.z()),
		static_cast<std::size_t>(local_size.y()),
		static_cast<std::size_t>(local_size.x()),
	};

	predefineOutputVariables(ioName, block, shape, start, count);
}

template <typename NSE>
void State<NSE>::predefine2D(const std::string& ioName, const BLOCK_NSE& block, int cutType)
{
	adios2::Dims shape;
	adios2::Dims start;
	adios2::Dims count;

	// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
	// for PointData between subdomains in Paraview
	// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
	idx3d overlap = {0, 0, 0};
	if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
		overlap.x() = 1;
	if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
		overlap.y() = 1;
	if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
		overlap.z() = 1;
	idx3d local_size = block.local + overlap;

	// NOTE: ADIOS2 dims are in {Z, Y, X} order for ImageData writer
	switch (cutType) {
		case 0:	 // X cut (Y-Z plane)
			shape = {static_cast<std::size_t>(block.global.z()), static_cast<std::size_t>(block.global.y()), static_cast<std::size_t>(1)};
			start = {static_cast<std::size_t>(block.offset.z()), static_cast<std::size_t>(block.offset.y()), static_cast<std::size_t>(0)};
			count = {static_cast<std::size_t>(local_size.z()), static_cast<std::size_t>(local_size.y()), static_cast<std::size_t>(1)};
			break;
		case 1:	 // Y cut (X-Z plane)
			shape = {static_cast<std::size_t>(block.global.z()), static_cast<std::size_t>(1), static_cast<std::size_t>(block.global.x())};
			start = {static_cast<std::size_t>(block.offset.z()), static_cast<std::size_t>(0), static_cast<std::size_t>(block.offset.x())};
			count = {static_cast<std::size_t>(local_size.z()), static_cast<std::size_t>(1), static_cast<std::size_t>(local_size.x())};
			break;
		case 2:	 // Z cut (X-Y plane)
			shape = {static_cast<std::size_t>(1), static_cast<std::size_t>(block.global.y()), static_cast<std::size_t>(block.global.x())};
			start = {static_cast<std::size_t>(0), static_cast<std::size_t>(block.offset.y()), static_cast<std::size_t>(block.offset.x())};
			count = {static_cast<std::size_t>(1), static_cast<std::size_t>(local_size.y()), static_cast<std::size_t>(local_size.x())};
			break;
		default:
			throw std::invalid_argument("predefine2D: invalid cut type");
	}

	predefineOutputVariables(ioName, block, shape, start, count);
}

template <typename NSE>
void State<NSE>::predefine3Dcut(const std::string& ioName, const BLOCK_NSE& block, const T_PROBE3DCUT& probe)
{
	// Mirrors the domain intersection logic in write3Dcut()
	idx ox = probe.ox;
	idx oy = probe.oy;
	idx oz = probe.oz;
	idx3d cut_global = {probe.lx, probe.ly, probe.lz};

	const bool is_local =
		! (ox + cut_global.x() <= block.offset.x() || block.offset.x() + block.local.x() <= ox	   //
		   || oy + cut_global.y() <= block.offset.y() || block.offset.y() + block.local.y() <= oy  //
		   || oz + cut_global.z() <= block.offset.z() || block.offset.z() + block.local.z() <= oz);
	if (! is_local) {
		// No data from this rank/block for this cut
		return;
	}

	// intersection of the local domain with the box
	idx3d cut_local;
	cut_local.x() = TNL::min(ox + cut_global.x(), block.offset.x() + block.local.x()) - TNL::max(ox, block.offset.x());
	cut_local.y() = TNL::min(oy + cut_global.y(), block.offset.y() + block.local.y()) - TNL::max(oy, block.offset.y());
	cut_local.z() = TNL::min(oz + cut_global.z(), block.offset.z() + block.local.z()) - TNL::max(oz, block.offset.z());

	idx3d cut_offset;
	cut_offset.x() = TNL::max(0, block.offset.x() - ox);
	cut_offset.y() = TNL::max(0, block.offset.y() - oy);
	cut_offset.z() = TNL::max(0, block.offset.z() - oz);

	// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
	// for PointData between subdomains in Paraview
	// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
	idx3d overlap = {0, 0, 0};
	if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
		overlap.x() = 1;
	if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
		overlap.y() = 1;
	if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
		overlap.z() = 1;
	cut_local += overlap;

	// NOTE: ADIOS2 dims are in {Z, Y, X} order for ImageData writer
	const adios2::Dims shape{
		static_cast<std::size_t>(cut_global.z()),
		static_cast<std::size_t>(cut_global.y()),
		static_cast<std::size_t>(cut_global.x()),
	};
	const adios2::Dims start{
		static_cast<std::size_t>(cut_offset.z()),
		static_cast<std::size_t>(cut_offset.y()),
		static_cast<std::size_t>(cut_offset.x()),
	};
	const adios2::Dims count{
		static_cast<std::size_t>(cut_local.z()),
		static_cast<std::size_t>(cut_local.y()),
		static_cast<std::size_t>(cut_local.x()),
	};

	predefineOutputVariables(ioName, block, shape, start, count);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// 3D CUT OUTPUT
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
template <typename... ARGS>
void State<NSE>::add3Dcut(idx ox, idx oy, idx oz, idx lx, idx ly, idx lz, const char* fmts, ARGS... args)
{
	probe3Dvec.push_back(T_PROBE3DCUT());
	int last = probe3Dvec.size() - 1;

	probe3Dvec[last].name = fmt::format(fmts, args...);

	probe3Dvec[last].ox = ox;
	probe3Dvec[last].oy = oy;
	probe3Dvec[last].oz = oz;
	probe3Dvec[last].lx = lx;
	probe3Dvec[last].ly = ly;
	probe3Dvec[last].lz = lz;
	probe3Dvec[last].cycle = 0;
}

template <typename NSE>
void State<NSE>::write3Dcut(real time, int cycle)
{
	if (probe3Dvec.size() <= 0)
		return;

	// browse all 3D cuts
	for (auto& probevec : probe3Dvec) {
		const std::string fname = fmt::format("results_{}/output_3Dcut_{}", id, probevec.name);
		create_parent_directories(fname.c_str());

		dataManager.prepareIO(fname);
		predefine3Dcut(fname, nse.blocks.front(), probevec);
		if (! dataManager.isEngineOpen(fname)) {
			// Open as Append after the first cycle
			const auto mode = (cycle == 0) ? adios2::Mode::Write : adios2::Mode::Append;
			dataManager.openEngine(fname, mode);
		}
		dataManager.beginStep(fname);

		idx ox = probevec.ox;
		idx oy = probevec.oy;
		idx oz = probevec.oz;
		idx3d cut_global = {probevec.lx, probevec.ly, probevec.lz};

		for (std::size_t i = 0; i < nse.blocks.size(); i++) {
			const auto& block = nse.blocks[i];

			const bool is_local =
				! (ox + cut_global.x() <= block.offset.x() || block.offset.x() + block.local.x() <= ox	   //
				   || oy + cut_global.y() <= block.offset.y() || block.offset.y() + block.local.y() <= oy  //
				   || oz + cut_global.z() <= block.offset.z() || block.offset.z() + block.local.z() <= oz);
			if (! is_local)
				continue;

			// intersection of the local domain with the box
			idx3d cut_local;
			cut_local.x() = TNL::min(ox + cut_global.x(), block.offset.x() + block.local.x()) - TNL::max(ox, block.offset.x());
			cut_local.y() = TNL::min(oy + cut_global.y(), block.offset.y() + block.local.y()) - TNL::max(oy, block.offset.y());
			cut_local.z() = TNL::min(oz + cut_global.z(), block.offset.z() + block.local.z()) - TNL::max(oz, block.offset.z());

			idx3d cut_offset;
			cut_offset.x() = TNL::max(0, block.offset.x() - ox);
			cut_offset.y() = TNL::max(0, block.offset.y() - oy);
			cut_offset.z() = TNL::max(0, block.offset.z() - oz);

			// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
			// for PointData between subdomains in Paraview
			// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
			idx3d overlap = {0, 0, 0};
			if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
				overlap.x() = 1;
			if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
				overlap.y() = 1;
			if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
				overlap.z() = 1;
			cut_local += overlap;

			const point_t origin = nse.lat.lbm2physPoint(ox, oy, oz);
			UniformDataWriter<TRAITS> writer(cut_global, cut_local, cut_offset, origin, nse.lat.physDl, dataManager, fname);

			idx3d begin = {TNL::max(ox, block.offset.x()), TNL::max(oy, block.offset.y()), TNL::max(oz, block.offset.z())};
			idx3d end = begin + cut_local;
			outputDataPhase1(writer, i, begin, end, time);
		}

		dataManager.endStep(fname);
		spdlog::info("Output {} written, time {:f}, cycle {:d}", fname, time, cycle);
		probevec.cycle = cycle + 1;
	}
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// 2D CUT OUTPUT
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
template <typename... ARGS>
void State<NSE>::add2Dcut_X(idx x, const char* fmts, ARGS... args)
{
	probe2Dvec.push_back(T_PROBE2DCUT());

	int last = probe2Dvec.size() - 1;

	probe2Dvec[last].name = fmt::format(fmts, args...);

	probe2Dvec[last].type = 0;
	probe2Dvec[last].cycle = 0;
	probe2Dvec[last].position = x;
	//const std::string fname = fmt::format("results_{}/output_2D_{}", id, probe2Dvec[last].name);
	// create_parent_directories(fname.c_str());
	// dataManager.initEngine(fname);
}

template <typename NSE>
template <typename... ARGS>
void State<NSE>::add2Dcut_Y(idx y, const char* fmts, ARGS... args)
{
	probe2Dvec.push_back(T_PROBE2DCUT());
	int last = probe2Dvec.size() - 1;

	probe2Dvec[last].name = fmt::format(fmts, args...);

	probe2Dvec[last].type = 1;
	probe2Dvec[last].cycle = 0;
	probe2Dvec[last].position = y;
	//const std::string fname = fmt::format("results_{}/output_2D_{}", id, probe2Dvec[last].name);
	// create_parent_directories(fname.c_str());
	// dataManager.initEngine(fname);
}

template <typename NSE>
template <typename... ARGS>
void State<NSE>::add2Dcut_Z(idx z, const char* fmts, ARGS... args)
{
	probe2Dvec.push_back(T_PROBE2DCUT());
	int last = probe2Dvec.size() - 1;

	probe2Dvec[last].name = fmt::format(fmts, args...);

	probe2Dvec[last].type = 2;
	probe2Dvec[last].cycle = 0;
	probe2Dvec[last].position = z;

	// const std::string fname = fmt::format("results_{}/output_2D_{}", id, probe2Dvec[last].name);
	// create_parent_directories(fname.c_str());
	// dataManager.initEngine(fname);
}

template <typename NSE>
void State<NSE>::write2D(real time, int cycle)
{
	if (probe2Dvec.size() <= 0)
		return;

	// browse all 2D cuts
	for (auto& probevec : probe2Dvec) {
		const std::string fname = fmt::format("results_{}/output_2D_{}", id, probevec.name);
		create_parent_directories(fname.c_str());

		dataManager.prepareIO(fname);
		predefine2D(fname, nse.blocks.front(), probevec.type);
		if (! dataManager.isEngineOpen(fname)) {
			// Open as Append after the first cycle
			const auto mode = (cycle == 0) ? adios2::Mode::Write : adios2::Mode::Append;
			dataManager.openEngine(fname, mode);
		}
		dataManager.beginStep(fname);

		for (std::size_t i = 0; i < nse.blocks.size(); i++) {
			const auto& block = nse.blocks[i];

			point_t cut_origin;
			idx3d cut_global;
			idx3d cut_local;
			idx3d cut_offset;
			idx3d begin;
			idx3d end;

			// write 1 level of overlaps *between the subdomains* to avoid visual "gaps"
			// for PointData between subdomains in Paraview
			// https://github.com/ornladios/ADIOS2-Examples/issues/90#issuecomment-2640788765
			idx3d overlap = {0, 0, 0};
			if (block.is_distributed().x() && block.offset.x() + block.local.x() < nse.lat.global.x())
				overlap.x() = 1;
			if (block.is_distributed().y() && block.offset.y() + block.local.y() < nse.lat.global.y())
				overlap.y() = 1;
			if (block.is_distributed().z() && block.offset.z() + block.local.z() < nse.lat.global.z())
				overlap.z() = 1;

			switch (probevec.type) {
				case 0:
					if (! block.isLocalX(probevec.position))
						continue;
					cut_origin = nse.lat.lbm2physPoint(probevec.position, 0, 0);
					cut_global = {1, block.global.y(), block.global.z()};
					cut_local = {1, block.local.y() + overlap.y(), block.local.z() + overlap.z()};
					cut_offset = {0, block.offset.y(), block.offset.z()};
					begin = {probevec.position, block.offset.y(), block.offset.z()};
					end = begin + cut_local;
					break;
				case 1:
					if (! block.isLocalY(probevec.position))
						continue;
					cut_origin = nse.lat.lbm2physPoint(0, probevec.position, 0);
					cut_global = {block.global.x(), 1, block.global.z()};
					cut_local = {block.local.x() + overlap.x(), 1, block.local.z() + overlap.z()};
					cut_offset = {block.offset.x(), 0, block.offset.z()};
					begin = {block.offset.x(), probevec.position, block.offset.z()};
					end = begin + cut_local;
					break;
				case 2:
					if (! block.isLocalZ(probevec.position))
						continue;
					cut_origin = nse.lat.lbm2physPoint(0, 0, probevec.position);
					cut_global = {block.global.x(), block.global.y(), 1};
					cut_local = {block.local.x() + overlap.x(), block.local.y() + overlap.y(), 1};
					cut_offset = {block.offset.x(), block.offset.y(), 0};
					begin = {block.offset.x(), block.offset.y(), probevec.position};
					end = begin + cut_local;
					break;
				default:
					throw std::invalid_argument(fmt::format("Invalid 2D cut type: {}", probevec.type));
			}

			UniformDataWriter<TRAITS> writer(cut_global, cut_local, cut_offset, cut_origin, nse.lat.physDl, dataManager, fname);
			outputDataPhase1(writer, i, begin, end, time);
		}

		dataManager.endStep(fname);
		spdlog::info("Output {} written, time {:f}, cycle {:d}", fname, time, cycle);
		probevec.cycle = cycle + 1;
	}
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// PNG PROJECTION
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
bool State<NSE>::projectPNG_X(const std::string& filename, idx x0, bool rotate, bool mirror, bool flip, real amin, real amax, real bmin, real bmax)
{
	if (! fileExists(filename.c_str())) {
		fmt::print(stderr, "file {} does not exist\n", filename);
		return false;
	}
	PNGTool P(filename.c_str());

	for (auto& block : nse.blocks) {
		if (! block.isLocalX(x0))
			continue;

		// plane y-z
		idx x = x0;
		for (idx z = block.offset.z(); z < block.offset.z() + block.local.z(); z++) {
			real a = (real) z / (real) (nse.lat.global.z() - 1);  // a in [0,1]
			a = amin + a * (amax - amin);						  // a in [amin, amax]
			if (mirror)
				a = 1.0 - a;
			for (idx y = block.offset.y(); y < block.offset.y() + block.local.y(); y++) {
				real b = (real) y / (real) (nse.lat.global.y() - 1);  // b in [0,1]
				b = bmin + b * (bmax - bmin);						  // b in [bmin, bmax]
				if (flip)
					b = 1.0 - b;
				if (rotate) {
					if (P.intensity(b, a) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
				else {
					if (P.intensity(a, b) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
			}
		}
	}
	return true;
}

template <typename NSE>
bool State<NSE>::projectPNG_Y(const std::string& filename, idx y0, bool rotate, bool mirror, bool flip, real amin, real amax, real bmin, real bmax)
{
	if (! fileExists(filename.c_str())) {
		fmt::print(stderr, "file {} does not exist\n", filename);
		return false;
	}
	PNGTool P(filename.c_str());

	for (auto& block : nse.blocks) {
		if (! block.isLocalY(y0))
			continue;

		// plane x-z
		idx y = y0;
		for (idx z = block.offset.z(); z < block.offset.z() + block.local.z(); z++) {
			real a = (real) z / (real) (nse.lat.global.z() - 1);  // a in [0,1]
			a = amin + a * (amax - amin);						  // a in [amin, amax]
			if (mirror)
				a = 1.0 - a;
			for (idx x = block.offset.x(); x < block.offset.x() + block.local.x(); x++) {
				real b = (real) x / (real) (nse.lat.global.x() - 1);  // b in [0,1]
				b = bmin + b * (bmax - bmin);						  // b in [bmin, bmax]
				if (flip)
					b = 1.0 - b;
				if (rotate) {
					if (P.intensity(b, a) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
				else {
					if (P.intensity(a, b) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
			}
		}
	}
	return true;
}

template <typename NSE>
bool State<NSE>::projectPNG_Z(const std::string& filename, idx z0, bool rotate, bool mirror, bool flip, real amin, real amax, real bmin, real bmax)
{
	if (! fileExists(filename.c_str())) {
		fmt::print(stderr, "file {} does not exist\n", filename);
		return false;
	}
	PNGTool P(filename.c_str());

	for (auto& block : nse.blocks) {
		if (! block.isLocalZ(z0))
			continue;

		// plane x-y
		idx z = z0;
		for (idx x = block.offset.x(); x < block.offset.x() + block.local.x(); x++) {
			real a = (real) x / (real) (nse.lat.global.x() - 1);  // a in [0,1]
			a = amin + a * (amax - amin);						  // a in [amin, amax]
			if (mirror)
				a = 1.0 - a;
			for (idx y = block.offset.y(); y < block.offset.y() + block.local.y(); y++) {
				real b = (real) y / (real) (nse.lat.global.y() - 1);  // b in [0,1]
				b = bmin + b * (bmax - bmin);						  // b in [bmin, bmax]
				if (flip)
					b = 1.0 - b;
				if (rotate) {
					if (P.intensity(b, a) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
				else {
					if (P.intensity(a, b) > 0)
						block.setMap(x, y, z, NSE::BC::GEO_WALL);
				}
			}
		}
	}
	return true;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// SAVE & LOAD STATE
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
void State<NSE>::checkpointState(adios2::Mode mode)
{
	checkpoint.saveLoadAttribute("LBM_total_blocks", nse.total_blocks);
	checkpoint.saveLoadAttribute("LBM_physCharLength", nse.physCharLength);
	checkpoint.saveLoadAttribute("LBM_physFinalTime", nse.physFinalTime);
	checkpoint.saveLoadAttribute("LBM_iterations", nse.iterations);

	// TODO: save/load nse.lat ?

	// save/load all counter states
	for (int c = 0; c < MAX_COUNTER; c++) {
		const std::string name = fmt::format("State_counter_{}", c);
		checkpoint.saveLoadAttribute(name + "_count", cnt[c].count);
		checkpoint.saveLoadAttribute(name + "_period", cnt[c].period);
	}

	// save/load probes
	for (std::size_t i = 0; i < probe3Dvec.size(); i++) {
		const std::string name = fmt::format("State_probe3D_{}_cycle", i);
		checkpoint.saveLoadAttribute(name, probe3Dvec[i].cycle);
	}
	for (std::size_t i = 0; i < probe2Dvec.size(); i++) {
		const std::string name = fmt::format("State_probe2D_{}_cycle", i);
		checkpoint.saveLoadAttribute(name, probe2Dvec[i].cycle);
	}

	for (auto& block : nse.blocks) {
		// save/load map
		checkpoint.saveLoadVariable("LBM_map", block, block.hmap);

		// save/load DFs
		for (int dfty = 0; dfty < NSE::DFMAX; dfty++) {
			const std::string name = fmt::format("LBM_df_{}", dfty);
			checkpoint.saveLoadVariable(name, block, block.hfs[dfty]);
		}

		// save/load macro
		if constexpr (NSE::MACRO::N > 0)
			checkpoint.saveLoadVariable("LBM_macro", block, block.hmacro);

		// TODO: save/load other arrays that were added later to LBM_BLOCK
	}

	if (mode == adios2::Mode::Read) {
		// set physStartTime based on the loaded values - used for ETA calculation only
		nse.physStartTime = nse.physTime();
		// set startIterations based on the loaded values - used for GLUPS calculation only
		nse.startIterations = nse.iterations;
		glups_prev_iterations = nse.startIterations;
		glups_prev_time = timer_total.getRealTime();
	}
}

template <typename NSE>
void State<NSE>::saveState()
{
	// Add before starting the checkpoint
	std::filesystem::create_directories(fmt::format("results_{}", id));
	// checkpoint to a staging file first to not break the previous checkpoint if we fail to create another one
	const std::string filename_tmp = fmt::format("results_{}/checkpoint_tmp", id);
	spdlog::info("Saving checkpoint in {}", filename_tmp);
	checkpoint.start(filename_tmp, adios2::Mode::Write);
	checkpointState(adios2::Mode::Write);
	checkpointStateLocal(adios2::Mode::Write);
	checkpoint.finalize();

	if (nse.rank == 0) {
		const std::string filename = fmt::format("results_{}/checkpoint", id);
		std::string src_path = filename_tmp + ".bp";
		std::string dst_path = filename + ".bp";

		// Check if the directory exists with .bp extension
		if (! std::filesystem::exists(src_path) && std::filesystem::exists(filename_tmp)) {
			// If not, use paths without .bp extension
			src_path = filename_tmp;
			dst_path = filename;
		}

		spdlog::info("Moving checkpoint {} to {}", src_path, dst_path);

		int status = rename_exchange(src_path.c_str(), dst_path.c_str());
		if (status != 0) {
			spdlog::error("rename_exchange(\"{}\", \"{}\") failed: {}", src_path, dst_path, strerror(errno));
			return;
		}
		// update the modification timestamp on the checkpoint directory
		// (it would be weird to keep the old timestamp of a moved directory)
		status = utimensat(AT_FDCWD, dst_path.c_str(), nullptr, 0);
		if (status != 0) {
			spdlog::error("touch(\"{}\") failed: {}", dst_path, strerror(errno));
		}
	}

	// Indicate that state can be loaded after restart (e.g. after a
	// failed/cancelled run or running over the walltime limit). The flag will
	// be deleted from core.h when a finished/terminated flag is created.
	flagCreate("loadstate");
}

template <typename NSE>
void State<NSE>::loadState()
{
	const std::string filename = fmt::format("results_{}/checkpoint", id);
	spdlog::info("Loading data from checkpoint in {}", filename);

	checkpoint.setDataManager(dataManager);
	checkpoint.start(filename, adios2::Mode::Read);
	checkpointState(adios2::Mode::Read);
	checkpointStateLocal(adios2::Mode::Read);

	checkpoint.finalize();

	nse.physStartTime = nse.physTime();

	nse.startIterations = nse.iterations;
	glups_prev_iterations = nse.startIterations;
	glups_prev_time = timer_total.getRealTime();

	//dataManager.ChangeEnginesToAppend();

	spdlog::info("Checkpoint loaded successfully: {} iterations, physical time: {}", nse.iterations, nse.physTime());
}

template <typename NSE>
bool State<NSE>::wallTimeReached()
{
	bool local_result = false;
	if (wallTime > 0) {
		long actualtimediff = timer_total.getRealTime();
		if (actualtimediff >= wallTime) {
			spdlog::info("wallTime reached: {} / {} [sec]", actualtimediff, wallTime);
			local_result = true;
		}
	}
	return TNL::MPI::reduce(local_result, MPI_LOR, nse.communicator);
}

template <typename NSE>
double State<NSE>::getWallTime(bool collective)
{
	double result = 0;
	if (! collective || nse.rank == 0) {
		result = timer_total.getRealTime();
	}
	if (collective) {
		// collective operation - make sure that all MPI processes return the same walltime (taken from rank 0)
		TNL::MPI::Bcast(&result, 1, 0, nse.communicator);
	}
	return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
// LBM RELATED
//                                                                                                                                                                                                                //
//                                                                                                                                                                                                                //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename NSE>
bool State<NSE>::estimateMemoryDemands()
{
	const auto toMiB = [](long long bytes)
	{
		return bytes / 1024 / 1024;
	};

	long long memDFs = 0;
	long long memMacro = 0;
	long long memMap = 0;
	for (const auto& block : nse.blocks) {
		const long long XYZ = block.local.x() * block.local.y() * block.local.z();
		memDFs += XYZ * sizeof(dreal) * NSE::Q;
		memMacro += XYZ * sizeof(dreal) * NSE::MACRO::N;
		memMap += XYZ * sizeof(map_t);
	}

	const long long CPUDFs = NSE::DFMAX * memDFs;

	// UniformDataWriter allocates one host step buffer per field and block (held
	// until EndStep), and DataWriter::finalize() calls PerformPuts(), which makes
	// BP5 copy all deferred data before EndStep; both copies coexist.
	long long outputPayload = 0;
	if (cnt[OUT3D].period > 0) {
		const long long num_fields = static_cast<long long>(getOutputDataNames().size());
		for (const auto& block : nse.blocks) {
			const long long XYZ = block.local.x() * block.local.y() * block.local.z();
			outputPayload += XYZ * (num_fields * sizeof(dreal) + sizeof(map_t));
		}
	}
	const EngineOptions outputOptions = dataManager.getEngineOptions();
	const auto saturatingAdd = [](long long a, long long b) -> long long
	{
		if (b > 0 && a > std::numeric_limits<long long>::max() - b) {
			return std::numeric_limits<long long>::max();
		}
		return a + b;
	};
	const auto saturatingMul = [](long long a, long long b) -> long long
	{
		if (a <= 0 || b <= 0) {
			return 0;
		}
		if (a > std::numeric_limits<long long>::max() / b) {
			return std::numeric_limits<long long>::max();
		}
		return a * b;
	};
	const long long outputExtra = saturatingMul(2, outputPayload);

	// saveState() writes map + DFMAX DF arrays + macro that are already resident
	// on the host, so it stays zero-copy unless AsyncWrite/DirectIO forces a copy.
	const long long checkpointFullPayload = memMap + CPUDFs + memMacro;
	const long long checkpointPayload = (cnt[SAVESTATE].period > 0 || wallTime > 0) ? checkpointFullPayload : 0;
	const EngineOptions checkpointOptions = dataManager.getEngineOptions("Checkpoint");
	const long long checkpointExtra = checkpointOptions.copiesDeferredData() ? checkpointPayload : 0;

	// TwoLevelShm allocates one shared-memory segment per node-local aggregator
	// chain (2 * largest rank payload, capped by MaxShmSize). The node-local
	// maximum is approximated by this rank's payload (balanced decompositions).
	const int ranks_per_node = (ranksPerNode > 0) ? ranksPerNode : 1;
	const auto sharedMemoryPerNode = [&](const EngineOptions& options, long long payload) -> long long
	{
		const long long segments = options.sharedMemorySegmentsPerNode(ranks_per_node, nse.nproc);
		if (segments <= 0 || payload <= 0) {
			return 0;
		}
		const auto capLimit = static_cast<std::size_t>(std::numeric_limits<long long>::max());
		const long long maxShmCap = static_cast<long long>(std::min(options.maxShmSize, capLimit));
		return saturatingMul(segments, std::min(saturatingMul(2, payload), maxShmCap));
	};
	const long long outputShm = sharedMemoryPerNode(outputOptions, outputPayload);
	// Independent checkpoint writers (e.g. adjoint macro saves) can run even
	// when periodic state saving is disabled, so use the full payload for SHM.
	const long long checkpointShm = sharedMemoryPerNode(checkpointOptions, checkpointFullPayload);
	// Synchronous output is finished before checkpointing; with BP5 AsyncWrite
	// the write future can still hold its output segment, so sum both.
	const long long shmPerNode = outputOptions.asyncWrite ? saturatingAdd(outputShm, checkpointShm) : std::max(outputShm, checkpointShm);

	// The scheduler usually enforces the budget through a cgroup, not the whole
	// physical RAM of the node that sysconf(_SC_PHYS_PAGES) reports.
	long long nodeLimit = readCgroupMemoryLimit();
	if (nodeLimit <= 0) {
		const long pages = sysconf(_SC_PHYS_PAGES);
		const long pageSize = sysconf(_SC_PAGE_SIZE);
		nodeLimit = (pages > 0 && pageSize > 0) ? static_cast<long long>(pages) * static_cast<long long>(pageSize) : 0;
	}

	const long long perRankPersistent = CPUDFs + memMacro + memMap;
	const long long perRankPeak = saturatingAdd(saturatingAdd(perRankPersistent, outputExtra), checkpointExtra);
	const long long perNode = saturatingAdd(saturatingMul(perRankPeak, ranks_per_node), shmPerNode);

	spdlog::info("Local memory budget analysis / estimation for MPI rank {}", nse.rank);
	spdlog::info("CPU RAM for DFs:   {:d} MiB", toMiB(CPUDFs));
	spdlog::info("CPU RAM for map:   {:d} MiB", toMiB(memMap));
	spdlog::info("CPU RAM for macro: {:d} MiB", toMiB(memMacro));
	spdlog::info(
		"CPU RAM for 3D output buffers: {:d} MiB (engine {}, async={})", toMiB(outputExtra), outputOptions.engineType, outputOptions.asyncWrite
	);
	spdlog::info(
		"CPU RAM for checkpoint buffers: {:d} MiB (engine {}, async={}, deferred copy={})",
		toMiB(checkpointExtra),
		checkpointOptions.engineType,
		checkpointOptions.asyncWrite,
		checkpointOptions.copiesDeferredData()
	);
	spdlog::info("CPU RAM for ADIOS2 shared-memory aggregation (per node): {:d} MiB", toMiB(shmPerNode));
	spdlog::info(
		"TOTAL CPU RAM per rank: {:d} MiB, per node ({} ranks): {:d} MiB of {:d} MiB ({:6.4f}%)",
		toMiB(perRankPeak),
		ranks_per_node,
		toMiB(perNode),
		toMiB(nodeLimit),
		(nodeLimit > 0) ? 100.0 * static_cast<double>(perNode) / static_cast<double>(nodeLimit) : 0.0
	);

#ifdef USE_CUDA
	long long GPUavail = 0;
	long long GPUtotal_hw = 0;
	long long GPUtotal = NSE::DFMAX * memDFs + memMacro + memMap;

	const int gpu_id = TNL::Backend::getDevice();
	const std::string gpu_name = TNL::Backend::getDeviceName(gpu_id);
	spdlog::info("Rank {} uses GPU id {}: {}", nse.rank, gpu_id, gpu_name);
	const std::size_t free = TNL::Backend::getFreeGlobalMemory();
	const std::size_t total = TNL::Backend::getGlobalMemorySize(gpu_id);
	GPUavail += free;
	GPUtotal_hw += total;
	spdlog::info("GPU RAM for DFs:   {:d} MiB", NSE::DFMAX * memDFs / 1024 / 1024);
	spdlog::info("GPU RAM for map:   {:d} MiB", memMap / 1024 / 1024);
	spdlog::info("GPU RAM for macro: {:d} MiB", memMacro / 1024 / 1024);
	spdlog::info(
		"TOTAL GPU RAM {:d} MiB estimated needed, {:d} MiB available ({:6.4f}%), total GPU RAM: {:d} MiB",
		GPUtotal / 1024 / 1024,
		GPUavail / 1024 / 1024,
		100.0 * GPUtotal / GPUavail,
		GPUtotal_hw / 1024 / 1024
	);
	if (GPUavail <= GPUtotal)
		return false;
#endif
	if (nodeLimit > 0 && perNode >= nodeLimit) {
		spdlog::error(
			"Estimated CPU RAM per node ({:d} MiB for {} ranks) exceeds the limit ({:d} MiB); the run may be OOM-killed.",
			toMiB(perNode),
			ranks_per_node,
			toMiB(nodeLimit)
		);
		// The estimate is a heuristic (it does not model every ADIOS2 buffer or
		// output writer), so warn instead of aborting a possibly valid run.
	}
	return true;
}

template <typename NSE>
void State<NSE>::reset()
{
	// compute initial DFs and the initial macroscopic quantities on GPU
	resetDFs();

	nse.resetMap(NSE::BC::GEO_FLUID);

	// setup domain geometry after all resets, including setEquilibrium,
	// so it can override the defaults with different initial condition
	setupBoundaries();

#ifdef HAVE_MPI
	if (nse.nproc > 1) {
		// face detection on the host reads neighbor cells; synchronize the map
		// halos before discovering outflow planes
		nse.copyMapToDevice();
		nse.synchronizeMapDevice();
		nse.copyMapToHost();
	}
#endif

	// outflow parity: enumerate and report interior outflow planes
	// (report-only; execution coverage of interior outflow comes from
	// updateOutflowPassRegion inside copyMapToDevice below)
	discoverOutflowPlanes();

	nse.copyMapToDevice();

#ifdef HAVE_MPI
	if (nse.nproc > 1) {
		// finalize the initial layout-0 field on the subdomain overlaps
		// (resetDFs authors only each block's own sites; the exchange runs
		// at the parity that authors layout-0, set by resetDFs)
		nse.synchronizeDFsAndMacroDevice(df_cur, true);
	}
#endif

	// copy initial macroscopic quantities to CPU
	nse.copyMacroToHost();
}

template <typename NSE>
void State<NSE>::resetDFs()
{
	// compute initial DFs on GPU and copy to CPU
	nse.setEquilibrium(1, 0, 0, 0);	 // rho, vx, vy, vz
	nse.copyDFsToHost();
}

// One outflow plane: the set of outflow-tagged cells sharing the same
// detected face (axis, sign) and the same plane offset along that axis.
// sign is the OUTWARD normal of the outlet - it points away from the
// interior (fluid/symmetry) axis-neighbor, in the same sense as the bc_face
// constants the outflow pass dispatches on. cells counts the outflow cells
// attributed to the plane within the enumeration box that produced it (the
// caller merges per-rank boxes; cell ownership is disjoint, so summed counts
// are partition-independent).
struct OutflowPlane
{
	short axis = 0;	 // 0 = x, 1 = y, 2 = z
	short sign = 0;	 // outward normal, +1/-1
	int plane = 0;	 // cell coordinate along the axis
	int cells = 0;	 // attributed outflow cells
};

// Enumerates outflow planes over the sub-box [begin, end) (global
// coordinates, end exclusive) of a global_dim grid; isOutflowCell(x, y, z)
// decides the outflow tag-set membership (BC::isOutflowPassBC equivalent).
// Each tagged cell's face is detected with the same 6-neighbor rule as the
// inlet-regions discovery and LBM_BLOCK::validateFaceDetectedBC: the
// unique axis-neighbor acting as interior (isInteriorNeighbor(x, y, z), i.e.
// the BC::isOutflowInterior equivalent) marks the interior side, and the
// plane's outward normal points the other way. Neighbor positions outside
// the global grid count as non-interior (the ghost frame and degenerate axes
// like z in D2Q9 never yield a face). Cells with an ambiguous detection
// (zero or multiple interior axis-neighbors) are skipped - the strict
// verdict for such maps belongs to validateFaceDetectedBC, which runs later
// in State::SimInit() after reset() and device-map halo synchronization.
// The result is sorted by (axis, sign, plane).
template <typename F, typename G>
std::vector<OutflowPlane>
enumerateOutflowPlanes(const int global_dim[3], const int begin[3], const int end[3], F&& isOutflowCell, G&& isInteriorNeighbor)
{
	std::map<std::tuple<short, short, int>, int> counts;
	for (int z = begin[2]; z < end[2]; z++)
		for (int y = begin[1]; y < end[1]; y++)
			for (int x = begin[0]; x < end[0]; x++) {
				if (! isOutflowCell(x, y, z))
					continue;
				int det_axis = -1;
				int det_sign = 0;
				int interior_count = 0;
				for (int a = 0; a < 3 && interior_count <= 1; a++)
					for (int s = -1; s <= 1; s += 2) {
						int gn[3] = {x, y, z};
						gn[a] += s;
						bool interior = false;
						if (gn[a] >= 0 && gn[a] < global_dim[a])
							interior = isInteriorNeighbor(gn[0], gn[1], gn[2]);
						if (interior) {
							interior_count++;
							det_axis = a;
							det_sign = s;
						}
					}
				if (interior_count != 1)
					continue;
				const int g[3] = {x, y, z};
				counts[{static_cast<short>(det_axis), static_cast<short>(-det_sign), g[det_axis]}]++;
			}

	std::vector<OutflowPlane> planes;
	planes.reserve(counts.size());
	for (const auto& [key, cells] : counts)
		planes.push_back(OutflowPlane{std::get<0>(key), std::get<1>(key), std::get<2>(key), cells});
	return planes;
}

template <typename NSE>
void State<NSE>::discoverOutflowPlanes()
{
	// no outflow-pass machinery -> no outflow planes to enumerate (mirrors
	// the if constexpr guard of updateOutflowPassRegion; the discarded
	// branch keeps BCs without the isOutflowPassBC predicate compilable)
	if constexpr (NSE::BC::use_outflow_pass) {
		const idx3d global = nse.lat.global;

		// the gathered plane records pack the offset into int; the replicated
		// global extents bound every offset, checked here so all ranks throw
		// identically before any collective
		for (int d = 0; d < 3; d++)
			if (static_cast<long>(global[d]) > static_cast<long>(std::numeric_limits<int>::max()))
				throw std::runtime_error("discoverOutflowPlanes: global extent does not fit the int outflow-plane records");

		// per-rank plane counts over OWNED cells only (the enumeration
		// boxes are the blocks' owned ranges, which are disjoint); the
		// per-cell face detection reads block.hmap exactly like
		// validateFaceDetectedBC, which runs later in State::SimInit() after
		// reset() and device-map halo synchronization and guarantees exactly
		// one interior axis-neighbor per outflow cell on every map that
		// survives reset()
		std::map<std::tuple<short, short, int>, long> local_counts;
		for (const auto& block : nse.blocks) {
			const int global_dim[3] = {static_cast<int>(global.x()), static_cast<int>(global.y()), static_cast<int>(global.z())};
			const int begin[3] = {static_cast<int>(block.offset.x()), static_cast<int>(block.offset.y()), static_cast<int>(block.offset.z())};
			const int end[3] = {
				static_cast<int>(block.offset.x() + block.local.x()),
				static_cast<int>(block.offset.y() + block.local.y()),
				static_cast<int>(block.offset.z() + block.local.z()),
			};
			auto planes = enumerateOutflowPlanes(
				global_dim,
				begin,
				end,
				[&](int x, int y, int z)
				{
					return NSE::BC::isOutflowPassBC(block.hmap(x, y, z));
				},
				[&](int x, int y, int z)
				{
					return NSE::BC::isOutflowInterior(block.hmap(x, y, z));
				}
			);
			for (const auto& s : planes)
				local_counts[{s.axis, s.sign, s.plane}] += s.cells;
		}

		// one has-cells mask settles the fast exit on all ranks: zero
		// outflow-tagged cells anywhere -> nothing to gather, nothing to
		// report
		int has_cells = local_counts.empty() ? 0 : 1;
#ifdef HAVE_MPI
		MPI_Allreduce(MPI_IN_PLACE, &has_cells, 1, MPI_INT, MPI_BOR, nse.communicator);
#endif
		if (has_cells == 0)
			return;

		// fixed 4-int records (axis, sign, plane, count) feed ONE
		// Allgather+Allgatherv round; per-rank cells of one plane fit int
		// by construction (an allocated lattice cannot exceed 2^31 cells)
		std::vector<int> records;
		records.reserve(local_counts.size() * 4);
		for (const auto& [key, count] : local_counts) {
			records.push_back(static_cast<int>(std::get<0>(key)));
			records.push_back(static_cast<int>(std::get<1>(key)));
			records.push_back(std::get<2>(key));
			records.push_back(static_cast<int>(count));
		}

		std::vector<int> all_records;
#ifdef HAVE_MPI
		std::vector<int> counts(nse.nproc);
		std::vector<int> displs(nse.nproc);
		const int my_count = static_cast<int>(records.size());
		MPI_Allgather(&my_count, 1, MPI_INT, counts.data(), 1, MPI_INT, nse.communicator);
		int total = 0;
		for (int r = 0; r < nse.nproc; r++) {
			displs[r] = total;
			total += counts[r];
		}
		all_records.resize(total);
		MPI_Allgatherv(records.data(), my_count, MPI_INT, all_records.data(), counts.data(), displs.data(), MPI_INT, nse.communicator);
#else
		all_records = std::move(records);
#endif

		// sum the merged records per key (cell ownership is disjoint, so the
		// sums are identical for any rank partition); the map iteration is
		// the deterministic (axis, sign, plane) order, identical on every
		// rank - a cap violation therefore throws identically everywhere
		std::map<std::tuple<short, short, int>, long> merged;
		for (std::size_t i = 0; i + 3 < all_records.size(); i += 4)
			merged[{static_cast<short>(all_records[i]), static_cast<short>(all_records[i + 1]), all_records[i + 2]}] += all_records[i + 3];
		if (merged.size() > 4096)
			throw std::runtime_error(
				fmt::format("discoverOutflowPlanes: {} distinct outflow planes exceed the reporting cap of 4096", merged.size())
			);

		// bounding outflow planes are legacy-known - both the direct stamp
		// at offset 0/N-1 and the ghost-layer idiom at offset 1/N-2 keep
		// the outward coordinate outside [1, global-2]; only interior
		// planes are news, and without any the report stays silent so
		// legacy stdout is byte-identical
		if (nse.rank != 0)
			return;
		struct InteriorPlane
		{
			short axis, sign;
			int plane;
			long cells;
		};
		std::vector<InteriorPlane> interior;
		for (const auto& [key, cells] : merged) {
			const short axis = std::get<0>(key);
			const short sign = std::get<1>(key);
			const int plane = std::get<2>(key);
			const long outward = static_cast<long>(plane) + sign;
			if (outward > 0 && outward < static_cast<long>(global[axis]) - 1)
				interior.push_back(InteriorPlane{axis, sign, plane, cells});
		}
		if (interior.empty())
			return;
		spdlog::info("outflow regions: interior planes report");
		for (const auto& s : interior)
			spdlog::info("  plane (axis={} sign={:+d} offset={}): cells={}", s.axis, s.sign, s.plane, s.cells);
	}
}

template <typename NSE>
void State<NSE>::SimInit()
{
	glups_prev_time = glups_prev_iterations = 0;

	timer_SimInit.reset();
	timer_SimUpdate.reset();
	timer_AfterSimUpdate.reset();
	timer_compute.reset();
	timer_compute_overlaps.reset();
	timer_wait_communication.reset();
	timer_wait_computation.reset();
	timer_wait_io.reset();

	timer_SimInit.start();

#ifdef HAVE_MPI
	if (nse.nproc > 1) {
		const TNL::MPI::Comm local_comm =
			TNL::MPI::Comm::split_type(nse.communicator, MPI_COMM_TYPE_SHARED, TNL::MPI::GetRank(nse.communicator), MPI_INFO_NULL);
		ranksPerNode = local_comm.size();
	}
	else {
		ranksPerNode = 1;
	}
#else
	ranksPerNode = 1;
#endif

	bool local_estimate = estimateMemoryDemands();
	bool global_result = TNL::MPI::reduce(local_estimate, MPI_LAND, nse.communicator);
	if (! local_estimate)
		spdlog::error("Not enough memory available (CPU or GPU). [disable this check in lbm3d/state.h -> State constructor]");
	if (! global_result)
		throw std::runtime_error("Not enough memory available (CPU or GPU).");

	// Allocate host data after the estimate
	nse.allocateHostData();

	spdlog::info(
		"MPI info: rank={:d}, nproc={:d}, lat.global=[{:d},{:d},{:d}]",
		nse.rank,
		nse.nproc,
		nse.lat.global.x(),
		nse.lat.global.y(),
		nse.lat.global.z()
	);
	for (auto& block : nse.blocks)
		spdlog::info(
			"LBM block {:d}: local=[{:d},{:d},{:d}], offset=[{:d},{:d},{:d}]",
			block.id,
			block.local.x(),
			block.local.y(),
			block.local.z(),
			block.offset.x(),
			block.offset.y(),
			block.offset.z()
		);

	spdlog::info(
		"START: simulation NSE:{} lbmVisc {:e} physDl {:e} physDt {:e}", NSE::COLL::id, nse.lat.lbmViscosity(), nse.lat.physDl, nse.lat.physDt
	);

	// reset counters
	for (int c = 0; c < MAX_COUNTER; c++)
		cnt[c].count = 0;
	cnt[SAVESTATE].count = 1;  // skip initial save of state
	nse.iterations = 0;

	// check for loadState
	if (flagExists("loadstate")) {
		// load saved state into host memory
		loadState();
		// allocate device memory and copy the data
		nse.allocateDeviceData();
		if constexpr (has_inlet_regions_v<typename NSE::DATA>) {
			// rebuild derived inlet-region claims, scales, and device velocities
			// from the simulation's boundary definitions without recomputing the
			// loaded DFs or macroscopic fields
			setupBoundaries();
		}
		copyAllToDevice();
	}
	else {
		// allocate before reset - it might initialize on the GPU...
		nse.allocateDeviceData();

		// initialize map, DFs, and macro both in CPU and GPU memory
		reset();

#ifdef HAVE_MPI
		if (nse.nproc > 1) {
			// synchronize overlaps with MPI (initial synchronization can be synchronous)
			nse.synchronizeMapDevice();
		}
#endif

		// validate the face-detected BC sites in the complete device map
		// (the overlaps were synchronized above, single-rank maps need no sync)
		nse.validateFaceDetectedBC();
	}

	spdlog::info("Finished SimInit");
	timer_SimInit.stop();
}

template <typename NSE>
void State<NSE>::SimUpdate()
{
	timer_SimUpdate.start();

	// debug
	for (auto& block : nse.blocks)
		if (block.data.lbmViscosity == 0) {
			spdlog::error("error: LBM viscosity is 0");
			nse.terminate = true;
			return;
		}

	// NOTE: all Lagrangian points are assumed to be on the first GPU
	// TODO
	//	if (nse.data.rank == 0 && ibm.LL.size() > 0)
	if (ibm.LL.size() > 0) {
		for (auto& block : nse.blocks) {
#ifdef USE_CUDA
			const auto direction = TNL::Containers::SyncDirection::None;
			TNL::Backend::LaunchConfiguration launch_config;
			launch_config.blockSize = block.computeData.at(direction).blockSize;
			launch_config.gridSize = block.computeData.at(direction).gridSize;
			TNL::Backend::launchKernelAsync(cudaLBMComputeVelocitiesStarAndZeroForce<NSE>, launch_config, block.data, block.is_distributed());
#else
	#pragma omp parallel for schedule(static) collapse(2)
			for (idx x = 0; x < block.local.x(); x++)
				for (idx z = 0; z < block.local.z(); z++)
					for (idx y = 0; y < block.local.y(); y++)
						LBMComputeVelocitiesStarAndZeroForce<NSE>(block.data, x, y, z, block.is_distributed());
#endif
		}
		// synchronize the null-stream after all grids
		TNL::Backend::streamSynchronize(nullptr);

		ibm.computeForces(nse.physTime());
	}

	// call hook method (used e.g. for extra kernels in the non-Newtonian model)
	computeBeforeLBMKernel();

	// technically this should happen after the LBM kernel, but we need to
	// check actions beforehand
	nse.iterations++;

	// determine if macroscopic quantities computed in the LBM kernel will be
	// written in the dmacro array and synchronized on subdomain overlaps with MPI
	bool sync_macro = NSE::MACRO::use_syncMacro;
	for (int c = 0; c < MAX_COUNTER; c++)
		if (c != PRINT && c != SAVESTATE)
			if (cnt[c].action(nse.physTime()))
				sync_macro = true;
	bool compute_macro = NSE::MACRO::compute_in_each_iteration || sync_macro;

#ifdef HAVE_MPI
	constexpr std::uint8_t output_df = NSE::STREAMING::output_df;
#endif

#ifdef USE_CUDA
	#ifdef HAVE_MPI
	if (nse.nproc == 1) {
	#endif
		timer_compute.start();
		if constexpr (NSE::BC::use_outflow_pass) {
			// pass on the finalized previous-phase layout, before the main launch
			for (auto& block : nse.blocks) {
				for (const auto& box : block.outflow_boxes) {
					const auto direction = TNL::Containers::SyncDirection::None;
					TNL::Backend::LaunchConfiguration launch_config;
					launch_config.blockSize = block.computeData.at(direction).blockSize;
					launch_config.gridSize = block.getCudaGridSize(box.end - box.begin, launch_config.blockSize);
					TNL::Backend::launchKernelAsync(
						cudaLBMKernelOutflow<NSE>, launch_config, block.data, box.begin, box.end, block.is_distributed(), compute_macro
					);
				}
			}
			TNL::Backend::streamSynchronize(nullptr);
		}
		for (auto& block : nse.blocks) {
			const auto direction = TNL::Containers::SyncDirection::None;
			TNL::Backend::LaunchConfiguration launch_config;
			launch_config.blockSize = block.computeData.at(direction).blockSize;
			launch_config.gridSize = block.computeData.at(direction).gridSize;
			TNL::Backend::launchKernelAsync(
				cudaLBMKernel<NSE>, launch_config, block.data, idx3d{0, 0, 0}, block.local, block.is_distributed(), compute_macro
			);
		}
		// synchronize the null-stream after all grids
		TNL::Backend::streamSynchronize(nullptr);
		// copying of overlaps is not necessary for nproc == 1 (nproc is checked in streaming as well)
		timer_compute.stop();
	#ifdef HAVE_MPI
	}
	else {
		timer_compute.start();
		timer_compute_overlaps.start();

		if constexpr (NSE::BC::use_outflow_pass) {
			// pass on the finalized previous-phase state: the previous SimUpdate
			// synchronized all main-kernel computations and the overlap exchange
			for (auto& block : nse.blocks) {
				for (const auto& box : block.outflow_boxes) {
					const auto direction = TNL::Containers::SyncDirection::None;
					TNL::Backend::LaunchConfiguration launch_config;
					launch_config.blockSize = block.computeData.at(direction).blockSize;
					launch_config.gridSize = block.getCudaGridSize(box.end - box.begin, launch_config.blockSize);
					launch_config.stream = block.computeData.at(direction).stream;
					TNL::Backend::launchKernelAsync(
						cudaLBMKernelOutflow<NSE>, launch_config, block.data, box.begin, box.end, block.is_distributed(), compute_macro
					);
				}
			}
			for (auto& block : nse.blocks)
				TNL::Backend::streamSynchronize(block.computeData.at(TNL::Containers::SyncDirection::None).stream);
		}

		const auto boundary_directions = {
			TNL::Containers::SyncDirection::Bottom,
			TNL::Containers::SyncDirection::Top,
			TNL::Containers::SyncDirection::Back,
			TNL::Containers::SyncDirection::Front,
			TNL::Containers::SyncDirection::Left,
			TNL::Containers::SyncDirection::Right,
		};

		// compute on boundaries
		for (auto& block : nse.blocks) {
			for (auto direction : boundary_directions)
				if (auto search = block.neighborIDs.find(direction); search != block.neighborIDs.end() && search->second >= 0) {
					TNL::Backend::LaunchConfiguration launch_config;
					launch_config.blockSize = block.computeData.at(direction).blockSize;
					launch_config.gridSize = block.computeData.at(direction).gridSize;
					launch_config.stream = block.computeData.at(direction).stream;
					const idx3d offset = block.computeData.at(direction).offset;
					const idx3d size = block.computeData.at(direction).size;
					TNL::Backend::launchKernelAsync(
						cudaLBMKernel<NSE>, launch_config, block.data, offset, offset + size, block.is_distributed(), compute_macro
					);
				}
		}

		// compute on interior lattice sites
		for (auto& block : nse.blocks) {
			const auto direction = TNL::Containers::SyncDirection::None;
			TNL::Backend::LaunchConfiguration launch_config;
			launch_config.blockSize = block.computeData.at(direction).blockSize;
			launch_config.gridSize = block.computeData.at(direction).gridSize;
			launch_config.stream = block.computeData.at(direction).stream;
			const idx3d offset = block.computeData.at(direction).offset;
			const idx3d size = block.computeData.at(direction).size;
			TNL::Backend::launchKernelAsync(
				cudaLBMKernel<NSE>, launch_config, block.data, offset, offset + size, block.is_distributed(), compute_macro
			);
		}

		// wait for the computations on boundaries to finish
		// TODO: pipeline the stream synchronization with the MPI synchronizer (wait using CUDA stream events in the DistributedNDArraySynchronizer)
		for (auto& block : nse.blocks)
			for (auto direction : boundary_directions)
				if (auto search = block.neighborIDs.find(direction); search != block.neighborIDs.end() && search->second >= 0) {
					const auto& stream = block.computeData.at(direction).stream;
					TNL::Backend::streamSynchronize(stream);
				}
		timer_compute_overlaps.stop();

		// exchange the latest DFs and dmacro on overlaps between blocks
		// (it is important to wait for the communication before waiting for the computation, otherwise MPI won't progress)
		timer_wait_communication.start();
		nse.synchronizeDFsAndMacroDevice(output_df, sync_macro);
		timer_wait_communication.stop();

		// wait for the computation on the interior to finish
		timer_wait_computation.start();
		for (auto& block : nse.blocks) {
			const auto& stream = block.computeData.at(TNL::Containers::SyncDirection::None).stream;
			TNL::Backend::streamSynchronize(stream);
		}
		timer_wait_computation.stop();

		timer_compute.stop();
	}
	#endif
#else
	timer_compute.start();
	if constexpr (NSE::BC::use_outflow_pass) {
		for (auto& block : nse.blocks) {
			for (const auto& box : block.outflow_boxes) {
	#pragma omp parallel for schedule(static) collapse(2)
				for (idx x = box.begin.x(); x < box.end.x(); x++)
					for (idx z = box.begin.z(); z < box.end.z(); z++)
						for (idx y = box.begin.y(); y < box.end.y(); y++) {
							LBMKernelOutflow<NSE>(block.data, x, y, z, block.is_distributed(), compute_macro);
						}
			}
		}
	}
	for (auto& block : nse.blocks) {
	#pragma omp parallel for schedule(static) collapse(2)
		for (idx x = 0; x < block.local.x(); x++)
			for (idx z = 0; z < block.local.z(); z++)
				for (idx y = 0; y < block.local.y(); y++) {
					LBMKernel<NSE>(block.data, x, y, z, block.is_distributed(), compute_macro);
				}
	}
	timer_compute.stop();
	#ifdef HAVE_MPI
	if (nse.nproc > 1) {
		// TODO: overlap computation with synchronization, just like above
		timer_wait_communication.start();
		nse.synchronizeDFsAndMacroDevice(output_df, sync_macro);
		timer_wait_communication.stop();
	}
	#endif
#endif

	timer_SimUpdate.stop();
}

template <typename NSE>
void State<NSE>::waitForPendingIO()
{
	if (pendingIO_.valid())
		pendingIO_.get();
}

template <typename NSE>
void State<NSE>::AfterSimUpdate()
{
	timer_AfterSimUpdate.start();

	bool waited_for_pending_io = false;
	auto wait_for_pending_io_timed = [this, &waited_for_pending_io]()
	{
		if (waited_for_pending_io)
			return;
		timer_wait_io.start();
		waitForPendingIO();
		timer_wait_io.stop();
		waited_for_pending_io = true;
	};

	if (probe_needs_macro_on_host)
		wait_for_pending_io_timed();

	bool copy_macro = false;
	if (! probe_needs_macro_on_host) {
		for (int c = 0; c < MAX_COUNTER; c++)
			if (c != PRINT && c != SAVESTATE && c != PROBE1)
				if (cnt[c].action(nse.physTime()))
					copy_macro = true;
	}
	else {
		for (int c = 0; c < MAX_COUNTER; c++)
			if (c != PRINT && c != SAVESTATE)
				if (cnt[c].action(nse.physTime()))
					copy_macro = true;
	}

	if (copy_macro) {
		wait_for_pending_io_timed();
		nse.copyMacroToHost();
	}

	// call hook method (used e.g. for the coupled LBM-MHFEM solver)
	computeAfterLBMKernel();

	bool write_info = false;

	if (cnt[PRINT].action(nse.physTime()) || cnt[OUT2D].action(nse.physTime()) || cnt[OUT3D].action(nse.physTime())
		|| cnt[OUT3DCUT].action(nse.physTime()) || cnt[PROBE1].action(nse.physTime()) || cnt[PROBE2].action(nse.physTime())
		|| cnt[PROBE3].action(nse.physTime()))
	{
		write_info = true;
		cnt[PRINT].count++;
	}

	// check for NaN values, abusing the period of other actions
	bool nan_detected = false;
	if (nse.iterations > 1 && copy_macro && NSE::MACRO::e_rho < NSE::MACRO::N) {
		for (auto& block : nse.blocks) {
			auto data = block.data;
			auto check_nan = [=] __cuda_callable__(idx i) -> bool
			{
				auto value = data.dmacro[NSE::MACRO::e_rho * data.XYZ + i];
				return value != value;
			};
			bool result = TNL::Algorithms::reduce<DeviceType>(idx(0), data.XYZ, check_nan, TNL::LogicalOr{});
			if (result) {
				spdlog::error("NaN detected on rank {} block {}", block.rank, block.id);
				nan_detected = true;
			}
		}
		nan_detected = TNL::MPI::reduce(nan_detected, MPI_LOR);
		if (nan_detected) {
			spdlog::error("Detected NaN, terminating the simulation.");
			nse.terminate = true;
			// in order to save the proper data, we need to copy macros from device to host
			nse.copyMacroToHost();
		}
	}

	const bool do_probe1 = cnt[PROBE1].action(nse.physTime());
	const bool do_probe2 = cnt[PROBE2].action(nse.physTime());
	const bool do_probe3 = cnt[PROBE3].action(nse.physTime());
	const bool do_write3D = cnt[OUT3D].action(nse.physTime()) || nan_detected;
	const bool do_write3Dcut = cnt[OUT3DCUT].action(nse.physTime());
	const bool do_write2D = cnt[OUT2D].action(nse.physTime()) || nan_detected;
	const real output_time = nse.physTime();

	if (do_probe1) {
		probe1();
		cnt[PROBE1].count++;
	}
	if (do_probe2) {
		probe2();
		cnt[PROBE2].count++;
	}
	if (do_probe3) {
		probe3();
		cnt[PROBE3].count++;
	}
	if (do_write3Dcut) {
		const int write_cycle = cnt[OUT3DCUT].count;
		write3Dcut(output_time, write_cycle);
		cnt[OUT3DCUT].count++;
	}
	if (do_write2D) {
		const int write_cycle = cnt[OUT2D].count;
		write2D(output_time, write_cycle);
		cnt[OUT2D].count++;
	}
	if (do_write3D) {
		const real write_time = output_time;
		const int write_cycle = cnt[OUT3D].count;
		cnt[OUT3D].count++;
		const int gpu_id = TNL::Backend::getDevice();
		auto io_work = [this, gpu_id, write_time, write_cycle]()
		{
			TNL::Backend::setDevice(gpu_id);
			write3D(write_time, write_cycle);
		};
		if (asyncIOAllowed)
			pendingIO_ = std::async(std::launch::async, io_work);
		else
			io_work();
	}

	// statReset is called after all probes and output methods
	// copy macro from host to device after reset
	if (cnt[STAT_RESET].action(nse.physTime())) {
		waitForPendingIO();
		statReset();
		nse.copyMacroToDevice();
		cnt[STAT_RESET].count++;
	}
	if (cnt[STAT2_RESET].action(nse.physTime())) {
		waitForPendingIO();
		stat2Reset();
		nse.copyMacroToDevice();
		cnt[STAT2_RESET].count++;
	}

	// only the first process writes GLUPS
	// getting the rank from MPI_COMM_WORLD is intended here - other ranks may be redirected to a file when the ranks are reordered
	if (TNL::MPI::GetRank(MPI_COMM_WORLD) == 0)
		if (nse.iterations > 1)
			if (write_info) {
				// get time diff
				const double now = timer_total.getRealTime();
				const double timediff = TNL::max(1e-6, now - glups_prev_time);

				// to avoid numerical errors - split LUPS computation in two parts
				double LUPS = (nse.iterations - glups_prev_iterations) / timediff;
				LUPS *= nse.lat.global.x() * nse.lat.global.y() * nse.lat.global.z();

				// save prev time and iterations
				glups_prev_time = now;
				glups_prev_iterations = nse.iterations;

				// simple estimate of time of accomplishment
				double ETA =
					(getWallTime() - timer_SimInit.getRealTime()) * (nse.physFinalTime - nse.physTime()) / (nse.physTime() - nse.physStartTime);

				spdlog::info(
					"GLUPS={:.3f} iter={:d} t={:1.3f}s dt={:1.2e} lbmVisc={:1.2e} WT={:.0f}s ETA={:.0f}s",
					LUPS * 1e-9,
					nse.iterations,
					nse.physTime(),
					nse.lat.physDt,
					nse.lat.lbmViscosity(),
					getWallTime(),
					ETA
				);
			}

	timer_AfterSimUpdate.stop();
}

template <typename NSE>
void State<NSE>::AfterSimFinished()
{
	const int iterations = nse.iterations - nse.startIterations;

	// only the first process writes the info
	if (TNL::MPI::GetRank(MPI_COMM_WORLD) == 0)
		if (iterations > 1) {
			spdlog::info(
				"total walltime: {:.1f} s, SimInit time: {:.1f} s, SimUpdate time: {:.1f} s, AfterSimUpdate time: {:.1f} s",
				getWallTime(),
				timer_SimInit.getRealTime(),
				timer_SimUpdate.getRealTime(),
				timer_AfterSimUpdate.getRealTime()
			);
			spdlog::info(
				"compute time: {:.1f} s, compute overlaps time: {:.1f} s, wait for communication time: {:.1f} s, wait for computation time: {:.1f} "
				"s, wait for async I/O time: {:.1f} s",
				timer_compute.getRealTime(),
				timer_compute_overlaps.getRealTime(),
				timer_wait_communication.getRealTime(),
				timer_wait_computation.getRealTime(),
				timer_wait_io.getRealTime()
			);
			const double avgLUPS = nse.lat.global.x() * nse.lat.global.y() * nse.lat.global.z()
								 * (iterations / (timer_SimUpdate.getRealTime() + timer_AfterSimUpdate.getRealTime()));
			const double computeLUPS = nse.lat.global.x() * nse.lat.global.y() * nse.lat.global.z() * (iterations / timer_compute.getRealTime());
			spdlog::info(
				"final GLUPS: average (based on SimInit + SimUpdate + AfterSimUpdate time): {:.3f}, based on compute time: {:.3f}",
				avgLUPS * 1e-9,
				computeLUPS * 1e-9
			);
		}
}

template <typename NSE>
void State<NSE>::updateKernelData()
{
	nse.updateKernelData();

	// this is not in nse.updateKernelData so that it can be overridden for ADE
	for (auto& block : nse.blocks)
		block.data.lbmViscosity = nse.lat.lbmViscosity();
}

template <typename NSE>
void State<NSE>::copyAllToDevice()
{
	nse.copyMapToDevice();
	nse.copyDFsToDevice();
	nse.copyMacroToDevice();  // important when a state has been loaded
}

template <typename NSE>
void State<NSE>::copyAllToHost()
{
	nse.copyMapToHost();
	nse.copyDFsToHost();
	nse.copyMacroToHost();
}
