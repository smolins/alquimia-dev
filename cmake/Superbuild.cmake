include(ExternalProject)

# Chemistry engines options
option(XSDK_WITH_PFLOTRAN "Enables support for the PFlotran chemistry engine [ON]." ON)
option(XSDK_WITH_CRUNCHFLOW "Enables support for the CrunchFlow chemistry engine [ON]." ON)
option(XSDK_WITH_PHREEQC "Enables support for the PhreeqcRM chemistry engine [ON]." ON)
option(XSDK_WITH_ONNX "Enables support for the ONNX Runtime chemistry engine [ON]." ON)
option(ALQUIMIA_BUILD_STANDALONE_ENGINES "Build standalone versions of requested chemistry engines [OFF]." OFF)

# Set the install directory for dependencies
set(INSTALL_DIR "${CMAKE_BINARY_DIR}/install")

# Pass down compiler/flags to external projects
set(COMMON_CMAKE_ARGS
    -DCMAKE_INSTALL_PREFIX=${INSTALL_DIR}
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_Fortran_COMPILER=${CMAKE_Fortran_COMPILER}
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    -DCMAKE_BUILD_RPATH=${INSTALL_DIR}/lib
)

if (NOT XSDK_WITH_PFLOTRAN AND NOT XSDK_WITH_CRUNCHFLOW AND NOT XSDK_WITH_PHREEQC AND NOT XSDK_WITH_ONNX)
  message(FATAL_ERROR "At least one chemistry engine must be enabled (XSDK_WITH_PFLOTRAN, XSDK_WITH_CRUNCHFLOW, XSDK_WITH_PHREEQC, or XSDK_WITH_ONNX).")
endif()

# Only search for and compile HDF5, BLAS, LAPACK, and PETSc if traditional physical
# engines are enabled. For PhreeqcRM-only or ONNX-only configurations, these are bypassed.
if (XSDK_WITH_PFLOTRAN OR XSDK_WITH_CRUNCHFLOW)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  # Detect system dependencies to avoid unnecessary downloads
  find_package(HDF5 QUIET)
  if(HDF5_FOUND)
    message(STATUS "Found system HDF5: ${HDF5_INCLUDE_DIRS}")
    set(PETSC_HDF5_ARGS "--with-hdf5=1")
  else()
    message(STATUS "HDF5 not found, will be downloaded by PETSc")
    if(ALQUIMIA_BUILD_STANDALONE_ENGINES)
      set(PETSC_HDF5_ARGS "--download-hdf5=1" "--with-hdf5-fortran-bindings=1")
    else()
      set(PETSC_HDF5_ARGS "--download-hdf5=1")
    endif()
  endif()

  find_package(BLAS QUIET)
  find_package(LAPACK QUIET)
  # TODO: System BLAS/LAPACK detection is temporarily disabled (AND FALSE) to
  # force PETSc to build fblaslapack and avoid linking issues with standalone engines.
  if(BLAS_FOUND AND LAPACK_FOUND AND FALSE)
    message(STATUS "Found system BLAS/LAPACK")
    set(PETSC_BLASLAPACK_ARGS "")
  else()
    message(STATUS "BLAS/LAPACK not found, will be downloaded by PETSc")
    set(PETSC_BLASLAPACK_ARGS "--download-fblaslapack=1")
  endif()

  if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(PETSC_DEBUG_ARG "--with-debugging=1")
  else()
    set(PETSC_DEBUG_ARG "--with-debugging=0")
  endif()

  # PETSc
  ExternalProject_Add(petsc
      GIT_REPOSITORY https://gitlab.com/petsc/petsc.git
      GIT_TAG v3.20.0
      PREFIX ${CMAKE_BINARY_DIR}/external/petsc
      BUILD_IN_SOURCE 1
      UPDATE_DISCONNECTED 1
      CONFIGURE_COMMAND ${Python3_EXECUTABLE} ./configure --prefix=${INSTALL_DIR} --with-mpi=1 ${PETSC_DEBUG_ARG} --with-shared-libraries=1 ${PETSC_HDF5_ARGS} ${PETSC_BLASLAPACK_ARGS}
      BUILD_COMMAND make
      INSTALL_COMMAND make install
  )
endif()

set(ALQUIMIA_DEPS)
set(ALQUIMIA_EXTRA_ARGS)

if (XSDK_WITH_PFLOTRAN OR XSDK_WITH_CRUNCHFLOW)
  list(APPEND ALQUIMIA_DEPS petsc)
endif()

# PFLOTRAN
if (XSDK_WITH_PFLOTRAN)
  ExternalProject_Add(pflotran
      DEPENDS petsc
      GIT_REPOSITORY https://bitbucket.org/pflotran/pflotran
      GIT_TAG v5.0.0
      PREFIX ${CMAKE_BINARY_DIR}/external/pflotran
      CONFIGURE_COMMAND ""
      UPDATE_DISCONNECTED 1
      BUILD_COMMAND make -C src/pflotran libpflotranchem.a PETSC_DIR=${INSTALL_DIR} PETSC_ARCH=""
      BUILD_IN_SOURCE 1
      INSTALL_COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/src/pflotran/libpflotranchem.a ${INSTALL_DIR}/lib/libpflotranchem.a
              COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/include/pflotran
              COMMAND ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/src/pflotran ${INSTALL_DIR}/include/pflotran
  )
  list(APPEND ALQUIMIA_DEPS pflotran)
  list(APPEND ALQUIMIA_EXTRA_ARGS 
       -DXSDK_WITH_PFLOTRAN=ON
       -DTPL_PFLOTRAN_LIBRARIES=${INSTALL_DIR}/lib/libpflotranchem.a
       -DTPL_PFLOTRAN_INCLUDE_DIRS=${INSTALL_DIR}/include/pflotran)

  if (ALQUIMIA_BUILD_STANDALONE_ENGINES)
    set(PFLOTRAN_STANDALONE_EXTRA_MAKE_ARGS "")
    if(HDF5_FOUND)
      # Extract library directories from HDF5_LIBRARIES to form HDF5_LIB
      set(HDF5_LDFLAGS_DIR "")
      foreach(lib ${HDF5_LIBRARIES})
        get_filename_component(lib_dir ${lib} DIRECTORY)
        if (HDF5_LDFLAGS_DIR STREQUAL "")
          set(HDF5_LDFLAGS_DIR "${lib_dir}")
        endif()
      endforeach()
      
      # Format includes into HDF5_INCLUDE flags
      # PFLOTRAN makefile does: MYFLAGS += -I$(HDF5_INCLUDE) -I$(HDF5_LIB) ${FC_DEFINE_FLAG}PETSC_HAVE_HDF5
      # We need HDF5_INCLUDE to be space separated with -I prefixes if there are multiple, or just the first one if the makefile only expects one.
      # But wait, looking at the makefile: MYFLAGS += -I$(HDF5_INCLUDE) -I$(HDF5_LIB) 
      # This means it prepends -I. If we have multiple includes, we should pass them through INC or something? No, let's just grab the first include dir or format it.
      # Wait, if we set HDF5_INCLUDE="/dir1 -I/dir2" then it expands to -I/dir1 -I/dir2
      set(HDF5_INCFLAGS "")
      foreach(inc ${HDF5_INCLUDE_DIRS})
        if (HDF5_INCFLAGS STREQUAL "")
          set(HDF5_INCFLAGS "${inc}")
        else()
          set(HDF5_INCFLAGS "${HDF5_INCFLAGS} -I${inc}")
        endif()
      endforeach()

      # Pass these flags to the make call
      # We override LIBS to include hdf5hl_fortran because system HDF5 might separate HL Fortran bindings
      # which the PFLOTRAN makefile doesn't link by default.
      set(PFLOTRAN_STANDALONE_EXTRA_MAKE_ARGS 
          "have_hdf5=1"
          "HDF5_LIB=${HDF5_LDFLAGS_DIR}"
          "HDF5_INCLUDE=${HDF5_INCFLAGS}"
          "LIBS=-L${HDF5_LDFLAGS_DIR} -lhdf5hl_fortran -lhdf5_hl -lhdf5_fortran -lhdf5 -lz")
    else()
      # PETSc downloaded and built HDF5, so it lives in our INSTALL_DIR
      set(PFLOTRAN_STANDALONE_EXTRA_MAKE_ARGS 
          "have_hdf5=1"
          "HDF5_LIB=${INSTALL_DIR}/lib"
          "HDF5_INCLUDE=${INSTALL_DIR}/include"
          "LIBS=-L${INSTALL_DIR}/lib -lhdf5hl_fortran -lhdf5_hl -lhdf5_fortran -lhdf5 -lz")
    endif()

    ExternalProject_Add(pflotran_standalone
        DEPENDS petsc
        GIT_REPOSITORY https://bitbucket.org/pflotran/pflotran
        GIT_TAG v5.0.0
        PREFIX ${CMAKE_BINARY_DIR}/external/pflotran_standalone
        CONFIGURE_COMMAND ""
        UPDATE_DISCONNECTED 1
        BUILD_COMMAND make -j4 -C src/pflotran pflotran PETSC_DIR=${INSTALL_DIR} PETSC_ARCH="" ${PFLOTRAN_STANDALONE_EXTRA_MAKE_ARGS}
        BUILD_IN_SOURCE 1
        INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/bin
                COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/src/pflotran/pflotran ${INSTALL_DIR}/bin/pflotran
    )
  endif()
else()
  list(APPEND ALQUIMIA_EXTRA_ARGS -DXSDK_WITH_PFLOTRAN=OFF)
endif()

# CrunchFlow
if (XSDK_WITH_CRUNCHFLOW)
  ExternalProject_Add(crunchflow
      DEPENDS petsc
      GIT_REPOSITORY https://bitbucket.org/crunchflow/crunchtope-dev
      GIT_TAG master
      PREFIX ${CMAKE_BINARY_DIR}/external/crunchflow
      CONFIGURE_COMMAND ""
      UPDATE_DISCONNECTED 1
      PATCH_COMMAND git apply --check source/MakefileForAlquimia.patch && git apply source/MakefileForAlquimia.patch || echo "Patch already applied or failed"
      BUILD_COMMAND make -j1 -C source libcrunchchem.a PETSC_DIR=${INSTALL_DIR} PETSC_ARCH=""
      BUILD_IN_SOURCE 1
      INSTALL_COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/source/libcrunchchem.a ${INSTALL_DIR}/lib/libcrunchchem.a
              COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/include/crunchflow
              COMMAND ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/source ${INSTALL_DIR}/include/crunchflow
  )
  list(APPEND ALQUIMIA_DEPS crunchflow)
  list(APPEND ALQUIMIA_EXTRA_ARGS 
       -DXSDK_WITH_CRUNCHFLOW=ON
       -DTPL_CRUNCHFLOW_LIBRARIES=${INSTALL_DIR}/lib/libcrunchchem.a
       -DTPL_CRUNCHFLOW_INCLUDE_DIRS=${INSTALL_DIR}/include/crunchflow)

  if (ALQUIMIA_BUILD_STANDALONE_ENGINES)
    ExternalProject_Add(crunchflow_standalone
        DEPENDS petsc
        GIT_REPOSITORY https://bitbucket.org/crunchflow/crunchtope-dev
        GIT_TAG master
        PREFIX ${CMAKE_BINARY_DIR}/external/crunchflow_standalone
        CONFIGURE_COMMAND ""
        UPDATE_DISCONNECTED 1
        PATCH_COMMAND perl -pi -e "s/chkopts//g" source/Makefile
        BUILD_COMMAND make -j1 -C source CrunchMain PETSC_DIR=${INSTALL_DIR} PETSC_ARCH=""
        BUILD_IN_SOURCE 1
        INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/bin
                COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/source/CrunchTope ${INSTALL_DIR}/bin/crunchflow
    )
  endif()
else()
  list(APPEND ALQUIMIA_EXTRA_ARGS -DXSDK_WITH_CRUNCHFLOW=OFF)
endif()

# PhreeqcRM
if (XSDK_WITH_PHREEQC)
  ExternalProject_Add(phreeqcrm
      GIT_REPOSITORY https://github.com/phreeqc-dev/phreeqcrm.git
      GIT_TAG v3.9.0
      PREFIX ${CMAKE_BINARY_DIR}/external/phreeqcrm
      CMAKE_ARGS
          ${COMMON_CMAKE_ARGS}
          -DBUILD_SHARED_LIBS=OFF
          -DPHREEQCRM_BUILD_MPI=OFF
          -DPHREEQCRM_DISABLE_OPENMP=ON
          -DCMAKE_POSITION_INDEPENDENT_CODE=ON
          -DCMAKE_INSTALL_LIBDIR=lib
  )
  if (ALQUIMIA_BUILD_STANDALONE_ENGINES)
    ExternalProject_Add(phreeqc_standalone
        GIT_REPOSITORY https://github.com/phreeqc-dev/phreeqc3.git
        GIT_TAG v3.9.0
        PREFIX ${CMAKE_BINARY_DIR}/external/phreeqc_standalone
        CMAKE_ARGS
            ${COMMON_CMAKE_ARGS}
            -DBUILD_TESTING=OFF
        INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/bin
                COMMAND ${CMAKE_COMMAND} -E copy <BINARY_DIR>/phreeqc ${INSTALL_DIR}/bin/phreeqc
    )
  endif()

  # PhreeqcRM appends the debug postfix "d" to its library in Debug builds.
  if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(PHREEQCRM_LIB_NAME libPhreeqcRMd.a)
  else()
    set(PHREEQCRM_LIB_NAME libPhreeqcRM.a)
  endif()

  list(APPEND ALQUIMIA_DEPS phreeqcrm)
  list(APPEND ALQUIMIA_EXTRA_ARGS
       -DXSDK_WITH_PHREEQC=ON
       -DTPL_PHREEQC_LIBRARIES=${INSTALL_DIR}/lib/${PHREEQCRM_LIB_NAME}
       -DTPL_PHREEQC_INCLUDE_DIRS=${INSTALL_DIR}/include)
else()
  list(APPEND ALQUIMIA_EXTRA_ARGS -DXSDK_WITH_PHREEQC=OFF)
endif()

# ==============================================================================
# ONNX Runtime Chemistry Engine Integration
# ==============================================================================
# This enables high-performance machine learning-based chemistry engines
# within the Alquimia framework. This block manages the automated retrieval
# and isolated filesystem packaging of ONNX Runtime's pre-built binaries.
# ==============================================================================
if (XSDK_WITH_ONNX)
  # cJSON publishes source archives rather than pre-built binaries. Build and
  # install its shared library into the same private prefix used for the ONNX
  # Runtime package so the inner Alquimia build sees one dependency boundary.
  ExternalProject_Add(cjson
      URL "https://github.com/DaveGamble/cJSON/archive/refs/tags/v1.7.19.tar.gz"
      URL_HASH SHA256=7fa616e3046edfa7a28a32d5f9eacfd23f92900fe1f8ccd988c1662f30454562
      PREFIX ${CMAKE_BINARY_DIR}/external/cjson
      CMAKE_ARGS
          ${COMMON_CMAKE_ARGS}
          -DBUILD_SHARED_LIBS=ON
          -DBUILD_SHARED_AND_STATIC_LIBS=OFF
          -DENABLE_CJSON_UTILS=OFF
          -DENABLE_CJSON_TEST=OFF
          -DENABLE_TARGET_EXPORT=OFF
          -DENABLE_CUSTOM_COMPILER_FLAGS=OFF
          -DCMAKE_INSTALL_LIBDIR=lib
          -DCMAKE_INSTALL_INCLUDEDIR=include
  )
  ExternalProject_Add_Step(cjson stage_license
      COMMAND ${CMAKE_COMMAND} -E make_directory
              ${INSTALL_DIR}/share/licenses/cjson
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              <SOURCE_DIR>/LICENSE
              ${INSTALL_DIR}/share/licenses/cjson/LICENSE
      DEPENDEES build
      DEPENDERS install
  )

  # ONNX Runtime pre-built binaries (no compilation). The primary source is
  # the GitHub release. If that download fails, the same version is taken from
  # the NuGet package Microsoft.ML.OnnxRuntime, pinned by hash; NuGet packages
  # cannot be deleted, only unlisted. The archive is fetched at configure time
  # so the fallback is decided before the build starts. To retry GitHub after
  # a fallback, delete ${CMAKE_BINARY_DIR}/external/onnx-download.
  set(ONNX_VERSION "1.27.0")
  set(ONNX_NUGET_SHA256 "c725e8cefdfe4de08befb9f79b3f218c162439cdcdb97cbbb5192888d58ea669")
  if (APPLE)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
      set(ONNX_PLATFORM "osx-arm64")
      set(ONNX_NUGET_RID "osx-arm64")
    else()
      set(ONNX_PLATFORM "osx-x86_64")
      set(ONNX_NUGET_RID "")  # NuGet ships no macOS x86_64 library.
    endif()
    set(ONNX_LIB_NAME "libonnxruntime.dylib")
    set(ONNX_VERSIONED_LIB_NAME "libonnxruntime.${ONNX_VERSION}.dylib")
    set(ONNX_SOVERSION_LIB_NAME "libonnxruntime.1.dylib")
  else()
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      set(ONNX_PLATFORM "linux-aarch64")
      set(ONNX_NUGET_RID "linux-arm64")
    else()
      set(ONNX_PLATFORM "linux-x64")
      set(ONNX_NUGET_RID "linux-x64")
    endif()
    set(ONNX_LIB_NAME "libonnxruntime.so")
    set(ONNX_VERSIONED_LIB_NAME "libonnxruntime.so.${ONNX_VERSION}")
    set(ONNX_SOVERSION_LIB_NAME "libonnxruntime.so.1")
  endif()

  set(ONNX_GITHUB_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-${ONNX_PLATFORM}-${ONNX_VERSION}.tgz")
  set(ONNX_NUGET_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNX_VERSION}/microsoft.ml.onnxruntime.${ONNX_VERSION}.nupkg")
  set(ONNX_DOWNLOAD_DIR ${CMAKE_BINARY_DIR}/external/onnx-download)
  set(ONNX_GITHUB_FILE ${ONNX_DOWNLOAD_DIR}/onnxruntime-${ONNX_PLATFORM}-${ONNX_VERSION}.tgz)
  # A .zip name so ExternalProject knows how to extract the .nupkg archive.
  set(ONNX_NUGET_FILE ${ONNX_DOWNLOAD_DIR}/microsoft.ml.onnxruntime.${ONNX_VERSION}.nupkg.zip)

  if (NOT EXISTS ${ONNX_GITHUB_FILE} AND NOT EXISTS ${ONNX_NUGET_FILE})
    message(STATUS "Downloading ONNX Runtime ${ONNX_VERSION} from GitHub")
    file(DOWNLOAD ${ONNX_GITHUB_URL} ${ONNX_GITHUB_FILE}.part STATUS ONNX_STATUS)
    list(GET ONNX_STATUS 0 ONNX_STATUS_CODE)
    if (ONNX_STATUS_CODE EQUAL 0)
      file(RENAME ${ONNX_GITHUB_FILE}.part ${ONNX_GITHUB_FILE})
    else()
      file(REMOVE ${ONNX_GITHUB_FILE}.part)
      list(GET ONNX_STATUS 1 ONNX_STATUS_MESSAGE)
      if (NOT ONNX_NUGET_RID)
        message(FATAL_ERROR "ONNX Runtime GitHub download failed (${ONNX_STATUS_MESSAGE}), and NuGet has no ${ONNX_PLATFORM} library to fall back on.")
      endif()
      message(STATUS "ONNX Runtime GitHub download failed (${ONNX_STATUS_MESSAGE}); falling back to NuGet")
      file(DOWNLOAD ${ONNX_NUGET_URL} ${ONNX_NUGET_FILE}.part
           EXPECTED_HASH SHA256=${ONNX_NUGET_SHA256} STATUS ONNX_STATUS)
      list(GET ONNX_STATUS 0 ONNX_STATUS_CODE)
      if (NOT ONNX_STATUS_CODE EQUAL 0)
        file(REMOVE ${ONNX_NUGET_FILE}.part)
        list(GET ONNX_STATUS 1 ONNX_STATUS_MESSAGE)
        message(FATAL_ERROR "ONNX Runtime NuGet download failed: ${ONNX_STATUS_MESSAGE}")
      endif()
      file(RENAME ${ONNX_NUGET_FILE}.part ${ONNX_NUGET_FILE})
    endif()
  endif()

  # The two archives lay out headers and libraries differently.
  if (EXISTS ${ONNX_GITHUB_FILE})
    message(STATUS "Using ONNX Runtime ${ONNX_VERSION} from GitHub release")
    set(ONNX_ARCHIVE ${ONNX_GITHUB_FILE})
    set(ONNX_ARCHIVE_HASH "")
    set(ONNX_INCLUDE_SUBDIR include)
    set(ONNX_INSTALL_LIB_COMMANDS
        COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/lib/${ONNX_LIB_NAME} ${INSTALL_DIR}/lib/${ONNX_LIB_NAME}
        COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/lib/${ONNX_VERSIONED_LIB_NAME} ${INSTALL_DIR}/lib/${ONNX_VERSIONED_LIB_NAME}
        COMMAND ${CMAKE_COMMAND} -E create_symlink ${ONNX_VERSIONED_LIB_NAME} ${INSTALL_DIR}/lib/${ONNX_SOVERSION_LIB_NAME})
  else()
    message(STATUS "Using ONNX Runtime ${ONNX_VERSION} from NuGet")
    set(ONNX_ARCHIVE ${ONNX_NUGET_FILE})
    set(ONNX_ARCHIVE_HASH URL_HASH SHA256=${ONNX_NUGET_SHA256})
    set(ONNX_INCLUDE_SUBDIR build/native/include)
    set(ONNX_INSTALL_LIB_COMMANDS
        COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/runtimes/${ONNX_NUGET_RID}/native/${ONNX_LIB_NAME} ${INSTALL_DIR}/lib/${ONNX_LIB_NAME}
        COMMAND ${CMAKE_COMMAND} -E create_symlink ${ONNX_LIB_NAME} ${INSTALL_DIR}/lib/${ONNX_SOVERSION_LIB_NAME})
  endif()

  ExternalProject_Add(onnx
      URL ${ONNX_ARCHIVE}
      ${ONNX_ARCHIVE_HASH}
      PREFIX ${CMAKE_BINARY_DIR}/external/onnx
      CONFIGURE_COMMAND ""
      BUILD_COMMAND ""
      INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/include/onnxruntime
              COMMAND ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/${ONNX_INCLUDE_SUBDIR} ${INSTALL_DIR}/include/onnxruntime
              COMMAND ${CMAKE_COMMAND} -E make_directory ${INSTALL_DIR}/lib
              ${ONNX_INSTALL_LIB_COMMANDS}
  )

  # Register 'onnx' as a hard dependency of Alquimia Core.
  # This ensures the ONNX Runtime assets are fully downloaded and organized
  # in the installation directory BEFORE the inner Alquimia build is configured.
  list(APPEND ALQUIMIA_DEPS cjson onnx)

  # Route the build arguments down to the inner-core Alquimia project.
  # This cleanly exposes ONNX integration flags and targets.
  list(APPEND ALQUIMIA_EXTRA_ARGS
       -DXSDK_WITH_ONNX=ON
       -DTPL_ONNX_LIBRARIES=${INSTALL_DIR}/lib/${ONNX_LIB_NAME}
       -DTPL_ONNX_INCLUDE_DIRS=${INSTALL_DIR}/include/onnxruntime
       -DTPL_CJSON_LIBRARIES=${INSTALL_DIR}/lib/libcjson${CMAKE_SHARED_LIBRARY_SUFFIX}
       -DTPL_CJSON_INCLUDE_DIRS=${INSTALL_DIR}/include/cjson)
else()
  # Gracefully report ONNX exclusion to the inner build system
  list(APPEND ALQUIMIA_EXTRA_ARGS -DXSDK_WITH_ONNX=OFF)
endif()

# Dynamic configuration arguments for PETSc forwarding
set(ALQUIMIA_CORE_PETSC_ARGS)
if (XSDK_WITH_PFLOTRAN OR XSDK_WITH_CRUNCHFLOW)
  set(ALQUIMIA_CORE_PETSC_ARGS
      -DPETSC_DIR=${INSTALL_DIR}
      -DPETSC_ARCH=.
  )
endif()

# Alquimia itself
ExternalProject_Add(alquimia_core
    DEPENDS ${ALQUIMIA_DEPS}
    SOURCE_DIR ${CMAKE_SOURCE_DIR}
    BINARY_DIR ${CMAKE_BINARY_DIR}/alquimia-build
    INSTALL_DIR ${INSTALL_DIR}
    CMAKE_ARGS
        ${COMMON_CMAKE_ARGS}
        ${ALQUIMIA_EXTRA_ARGS}
        ${ALQUIMIA_CORE_PETSC_ARGS}
        -DALQUIMIA_SUPERBUILD=OFF
)

# Forward the test target to the inner build
# We remove the dependency on alquimia_core so that 'make test' doesn't 
# trigger a re-check of all dependencies.
add_custom_target(test
    COMMAND ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=${INSTALL_DIR}/lib:$ENV{LD_LIBRARY_PATH} DYLD_LIBRARY_PATH=${INSTALL_DIR}/lib:$ENV{DYLD_LIBRARY_PATH} ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}/alquimia-build --target test
)

# Rule to install the contents of the local install directory to the final destination
install(DIRECTORY ${INSTALL_DIR}/ DESTINATION .)
