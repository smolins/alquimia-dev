# NOTE: Currently all the benchmarks are just smoke tests.

# Batch chemistry benchmarks.
add_subdirectory(batch_chem)

# Transport benchmarks.
add_subdirectory(transport)

# Sanity checks.
if (ALQUIMIA_HAVE_PFLOTRAN)
  add_custom_target(pflotran_batch_chem_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/batch_chem calcite-short-pc-pflotran.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/batch_chem/pflotran)
  add_custom_target(pflotran_transport_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/transport tracer-1d-pflotran.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/transport/pflotran)
  set(sanity_checks pflotran_batch_chem_sanity_check pflotran_transport_sanity_check)
endif()
if (ALQUIMIA_HAVE_CRUNCHFLOW)
  add_custom_target(crunchflow_batch_chem_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/batch_chem calcite-short-cc-crunch.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/batch_chem/crunchflow)
  add_custom_target(crunchflow_transport_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/transport tracer-1d-crunch.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/transport/crunchflow)
  set(sanity_checks ${sanity_checks} crunchflow_batch_chem_sanity_check crunchflow_transport_sanity_check)
endif()
if (ALQUIMIA_HAVE_ONNX)
  add_custom_target(onnx_batch_chem_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/batch_chem ex8-nn-batch1.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/batch_chem/onnx)
  set(sanity_checks ${sanity_checks} onnx_batch_chem_sanity_check)
endif()

if (ALQUIMIA_HAVE_PHREEQC)
  add_custom_target(phreeqc_batch_chem_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/batch_chem calcite-short-phreeqc.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/batch_chem/phreeqc)
  add_custom_target(phreeqc_transport_sanity_check ${CMAKE_INSTALL_PREFIX}/bin/transport tracer-1d-phreeqc.cfg
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/transport/phreeqc)
  set(sanity_checks ${sanity_checks} phreeqc_batch_chem_sanity_check phreeqc_transport_sanity_check)
endif()
add_custom_target(test_install ${CMAKE_COMMAND} -E echo "All sanity checks PASSED." DEPENDS ${sanity_checks})
