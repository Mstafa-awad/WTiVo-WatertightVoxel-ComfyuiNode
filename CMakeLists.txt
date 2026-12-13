# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.24)
project(WTiVoNative VERSION 1.1.1 LANGUAGES CXX)

if(NOT WIN32 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "WTiVo v1.1 native build currently supports Windows x64 and Linux x64 only")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "WTiVo requires a 64-bit compiler/toolchain")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _wtivo_pybind11_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _wtivo_pybind11_rc
    ERROR_QUIET
  )
  if(_wtivo_pybind11_rc EQUAL 0 AND EXISTS "${_wtivo_pybind11_dir}")
    list(APPEND CMAKE_PREFIX_PATH "${_wtivo_pybind11_dir}")
  endif()
  find_package(pybind11 CONFIG REQUIRED)
endif()
find_package(CGAL CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)
# OpenVDB historically installs a FindOpenVDB.cmake module, while some package
# managers also expose a config package. Support both forms so the source tree
# works across vcpkg on Windows and system packages on Linux.
find_package(OpenVDB CONFIG QUIET)
if(NOT TARGET OpenVDB::openvdb)
  if(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET)
    list(APPEND CMAKE_MODULE_PATH
      "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/openvdb")
  endif()
  if(UNIX)
    foreach(_vdb_dir
      "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/OpenVDB"
      "/usr/lib/cmake/OpenVDB"
      "/usr/lib64/cmake/OpenVDB"
      "/usr/local/lib/cmake/OpenVDB"
    )
      if(EXISTS "${_vdb_dir}")
        list(APPEND CMAKE_MODULE_PATH "${_vdb_dir}")
      endif()
    endforeach()
  endif()
  find_package(OpenVDB REQUIRED)
endif()
if(NOT TARGET OpenVDB::openvdb)
  message(FATAL_ERROR "OpenVDB was found but OpenVDB::openvdb is unavailable")
endif()

set(WTIVO_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/build" CACHE PATH "WTiVo Python extension output directory")
file(MAKE_DIRECTORY "${WTIVO_OUTPUT_DIR}")

pybind11_add_module(wtivo_core MODULE native/core/wtivo_core.cpp)
target_link_libraries(wtivo_core PRIVATE CGAL::CGAL TBB::tbb)
if(TARGET TBB::tbbmalloc)
  target_link_libraries(wtivo_core PRIVATE TBB::tbbmalloc)
endif()
target_compile_definitions(wtivo_core PRIVATE CGAL_LINKED_WITH_TBB)
if(WIN32)
  target_compile_definitions(wtivo_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

pybind11_add_module(wtivo_vdb MODULE native/vdb/wtivo_vdb.cpp)
target_link_libraries(wtivo_vdb PRIVATE OpenVDB::openvdb TBB::tbb)
if(WIN32)
  target_compile_definitions(wtivo_vdb PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(MSVC)
  # Keep floating-point behavior conservative. No /fp:fast.
  target_compile_options(wtivo_core PRIVATE /O2 /Ob2 /EHsc /bigobj /fp:precise)
  target_compile_options(wtivo_vdb PRIVATE /O2 /Ob2 /EHsc /bigobj /fp:precise)
else()
  # Keep floating-point behavior conservative. No -ffast-math.
  target_compile_options(wtivo_core PRIVATE -O3)
  target_compile_options(wtivo_vdb PRIVATE -O3)
endif()

foreach(t wtivo_core wtivo_vdb)
  set_target_properties(${t} PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${WTIVO_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${WTIVO_OUTPUT_DIR}"
  )
  foreach(cfg RELEASE RELWITHDEBINFO DEBUG MINSIZEREL)
    set_target_properties(${t} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY_${cfg} "${WTIVO_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_${cfg} "${WTIVO_OUTPUT_DIR}"
    )
  endforeach()
endforeach()

message(STATUS "WTiVo Python: ${Python3_EXECUTABLE}")
message(STATUS "WTiVo native modules: ${WTIVO_OUTPUT_DIR}")
message(STATUS "WTiVo CGAL package: GPL open-source path unless separately commercially licensed")
