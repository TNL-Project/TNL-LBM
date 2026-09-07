#include <pytnl/exceptions.h>
#include <pytnl/pytnl.h>
#include <pytnl/containers/NDArray.h>
#include <pytnl/containers/DistributedNDArray.h>

#include "lbm3d/core.h"
#include "lbm3d/py_lattice.h"
#include "lbm3d/py_lbm_block.h"
#include "lbm3d/py_lbm_data.h"
#include "lbm3d/py_lbm.h"
#include "lbm3d/py_state.h"
#include "lbm3d/py_UniformDataWriter.h"
#include "lbm3d/py_inlet_regions.h"
#include "typedefs.h"

NB_MODULE(pytnl_lbm, m)
{
	register_exceptions(m);

	// import depending modules
	nb::module_::import_("pytnl._containers");
#ifdef USE_CUDA
	nb::module_::import_("pytnl._containers_cuda");
#endif

#ifdef HAVE_MPI
	nb::module_::import_("mpi4py.MPI");
	// Importing mpi4py.MPI does MPI_Init, but it does not handle GPU selection.
	// Calling selectGPU() from the module initialization ensures the same behavior
	// as the TNL::MPI::Initialize wrapper function.
	if (TNL::MPI::isInitialized())
		TNL::MPI::selectGPU();
#endif

	export_Lattice<3, float, int>(m, "Lattice_3_float_int");
	export_Lattice<3, float, long int>(m, "Lattice_3_float_long");
	export_Lattice<3, double, int>(m, "Lattice_3_double_int");
	export_Lattice<3, double, long int>(m, "Lattice_3_double_long");

	export_actions_enum(m);
	export_counter<float>(m, "counter_float");
	export_counter<double>(m, "counter_double");

	export_LBM_Data<SP_D3Q27_CUM_ConstInflow>(m, "LBM_Data_SP_D3Q27_CUM_ConstInflow");
	export_LBM_BLOCK<SP_D3Q27_CUM_ConstInflow>(m, "LBM_BLOCK_SP_D3Q27_CUM_ConstInflow");
	export_LBM<SP_D3Q27_CUM_ConstInflow>(m, "LBM_SP_D3Q27_CUM_ConstInflow");
	export_State<SP_D3Q27_CUM_ConstInflow>(m, "State_SP_D3Q27_CUM_ConstInflow");
	export_UniformDataWriter<TRAITS>(m, "UniformDataWriter");

	// inlet-region-capable instantiation: the macro arrays, the lattice, the
	// UniformDataWriter and getMacroView resolve to the same TRAITS-based
	// types already exported above, only the config-specific classes and the
	// inlet regions management are new (execute registers an overload dispatched
	// on the state's type)
	export_LBM_Data<SP_D3Q27_CUM_InletRegions>(m, "LBM_Data_SP_D3Q27_CUM_InletRegions");
	export_LBM_BLOCK<SP_D3Q27_CUM_InletRegions>(m, "LBM_BLOCK_SP_D3Q27_CUM_InletRegions");
	export_LBM<SP_D3Q27_CUM_InletRegions>(m, "LBM_SP_D3Q27_CUM_InletRegions");
	export_State<SP_D3Q27_CUM_InletRegions>(m, "State_SP_D3Q27_CUM_InletRegions");
	export_InletRegions<SP_D3Q27_CUM_InletRegions>(m);

	// release the GIL for the whole run: the C++ driver loops over the state and
	// the async 3D output thread may call back into Python virtual overrides
	// (e.g. getOutputDataNames/outputData), which must be able to acquire the GIL
	m.def("execute", execute<State<SP_D3Q27_CUM_ConstInflow>>, nb::call_guard<nb::gil_scoped_release>());
	m.def("execute", execute<State<SP_D3Q27_CUM_InletRegions>>, nb::call_guard<nb::gil_scoped_release>());
	m.def("getMacroView", getMacroView<SP_D3Q27_CUM_ConstInflow::TRAITS, SP_D3Q27_CUM_ConstInflow::TRAITS::hmacro_array_t>);

	using macro_indexer_t = SP_D3Q27_CUM_ConstInflow::TRAITS::__hmacro_array_t::IndexerType;
	using local_hmacro_array_t = SP_D3Q27_CUM_ConstInflow::TRAITS::__hmacro_array_t;
	using local_dmacro_array_t = SP_D3Q27_CUM_ConstInflow::TRAITS::__dmacro_array_t;
	export_NDArrayIndexer<macro_indexer_t>(m, "macro_indexer_SP_D3Q27_CUM_ConstInflow");
	export_NDArray<local_hmacro_array_t>(m, "hmacro_array_SP_D3Q27_CUM_ConstInflow");
	export_NDArray<local_dmacro_array_t>(m, "dmacro_array_SP_D3Q27_CUM_ConstInflow");
	export_NDArray<local_hmacro_array_t::ViewType>(m, "hmacro_view_SP_D3Q27_CUM_ConstInflow");
	export_NDArray<local_dmacro_array_t::ViewType>(m, "dmacro_view_SP_D3Q27_CUM_ConstInflow");

#ifdef HAVE_MPI
	using hmacro_array_t = SP_D3Q27_CUM_ConstInflow::TRAITS::hmacro_array_t;
	using dmacro_array_t = SP_D3Q27_CUM_ConstInflow::TRAITS::dmacro_array_t;
	export_DistributedNDArray<hmacro_array_t>(m, "dist_hmacro_array_SP_D3Q27_CUM_ConstInflow");
	export_DistributedNDArray<dmacro_array_t>(m, "dist_dmacro_array_SP_D3Q27_CUM_ConstInflow");

	// special subarray view used in outputData
	using special_macro_view_t = decltype(getMacroView<SP_D3Q27_CUM_ConstInflow::TRAITS, SP_D3Q27_CUM_ConstInflow::TRAITS::hmacro_array_t>(
		SP_D3Q27_CUM_ConstInflow::TRAITS::hmacro_array_t(), 0
	));
	export_DistributedNDArray<special_macro_view_t>(m, "macro_view_SP_D3Q27_CUM_ConstInflow");

	m.def("getLocalMacroView", getLocalMacroView<hmacro_array_t>);
#endif
}
