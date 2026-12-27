add_subdirectory(integration)
add_subdirectory(unit)

# clangd support: emit compile_commands.json entries for test headers via an
# OBJECT library that is never built (same trick as include/CMakeLists.txt)
if(CMAKE_EXPORT_COMPILE_COMMANDS)
    file(
        GLOB_RECURSE tnl_lbm_clangd_test_headers
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
    )
    if(tnl_lbm_clangd_test_headers)
        add_library(tnl_lbm_clangd_test_headers OBJECT EXCLUDE_FROM_ALL ${tnl_lbm_clangd_test_headers})
        if(CMAKE_CUDA_COMPILER)
            set_source_files_properties(${tnl_lbm_clangd_test_headers} PROPERTIES LANGUAGE CUDA)
        elseif(CMAKE_HIP_COMPILER)
            set_source_files_properties(${tnl_lbm_clangd_test_headers} PROPERTIES LANGUAGE HIP)
        else()
            set_source_files_properties(${tnl_lbm_clangd_test_headers} PROPERTIES LANGUAGE CXX)
        endif()
        target_link_libraries(tnl_lbm_clangd_test_headers PRIVATE TNL::TNL_LBM doctest::doctest)
    endif()
endif()
