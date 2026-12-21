include(ExternalProject)
include(ProcessorCount)
ProcessorCount(gtsim_available_cores)
if(NOT gtsim_available_cores)
  set(gtsim_available_cores 1)
endif()
set(GTSIM_NATIVE_BUILD_JOBS "${gtsim_available_cores}" CACHE STRING
    "Parallel jobs for the isolated native memory library build")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(flashlab_patched_source "${CMAKE_CURRENT_BINARY_DIR}/flashlab-source")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-sram.patch"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-megaplane.patch"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-online-static.patch"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-demand-priority.patch"
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/memory/prepare_native.py")
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/memory/prepare_native.py"
  --source "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/flashlab-sim"
  --output "${flashlab_patched_source}"
  --patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-sram.patch"
  --patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-megaplane.patch"
  --patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-online-static.patch"
  --patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/patches/flashlab-demand-priority.patch"
  COMMAND_ERROR_IS_FATAL ANY)

ExternalProject_Add(flashlab_native
  SOURCE_DIR "${flashlab_patched_source}"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/flashlab-integrated"
  CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
             -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target hbfsim_core --parallel ${GTSIM_NATIVE_BUILD_JOBS}
  BUILD_ALWAYS TRUE
  INSTALL_COMMAND ""
  BUILD_BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/flashlab-integrated/libhbfsim_core.a")
add_library(flashlab_core STATIC IMPORTED)
set_target_properties(flashlab_core PROPERTIES IMPORTED_LOCATION "${CMAKE_CURRENT_BINARY_DIR}/flashlab-integrated/libhbfsim_core.a"
  INTERFACE_INCLUDE_DIRECTORIES "${flashlab_patched_source}/src")
add_dependencies(flashlab_core flashlab_native)
target_sources(gtsim_core PRIVATE src/memory/flashlab.cpp)
target_link_libraries(gtsim_core PRIVATE flashlab_core)
