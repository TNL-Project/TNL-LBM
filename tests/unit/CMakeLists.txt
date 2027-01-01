# one doctest binary for all unit-test .cu files in this directory
# (doctest_main.cu carries the runner main function, the rest are test cases)
set(unit_test_sources
    test_outflow_cover.cu
    test_outflow_gather2d.cu
    test_outflow_gather3d.cu
    test_streaming_patterns.cu
    test_inflow_moment.cu
    test_inlet_regions.cu
    test_inlet_regions_state.cu
    test_decomposition.cu
    test_bc_symmetry.cu
    test_streaming_mpi.cu
    test_streaming_mpi_bc2d.cu
    test_streaming_mpi_bc3d.cu
    test_output_buffer_sync.cu
    test_engine_options.cu
    test_cgroup.cu
    doctest_main.cu
)

add_executable(test_cpp_units ${unit_test_sources})
target_link_libraries(test_cpp_units PUBLIC TNL::TNL_LBM PRIVATE doctest::doctest)

# the streaming-MPI BC-dispatch cases (test_streaming_mpi_bc2d.cu /
# test_streaming_mpi_bc3d.cu) live in separate translation units per lattice
# model: the per-pattern BC switch instantiations dominate the compile time,
# and the split lets ninja schedule the model TUs in parallel

# force language to HIP
if(TNL_LBM_BUILD_HIP)
    set_source_files_properties(${unit_test_sources} PROPERTIES LANGUAGE HIP)
endif()
