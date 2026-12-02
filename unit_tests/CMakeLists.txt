include(add_alquimia_unit_test)
add_alquimia_unit_test(test_alquimia_c_utils_exe test_alquimia_c_utils.c)
if (ALQUIMIA_HAVE_PHREEQC)
  add_alquimia_unit_test(test_alquimia_phreeqc_exe test_alquimia_phreeqc.c)
endif()

if (ALQUIMIA_HAVE_ONNX)
  # test_alquimia_onnx_mapping.c
  add_alquimia_unit_test(test_alquimia_onnx_mapping_exe
    test_alquimia_onnx_mapping.c onnx_test_utils.c)
  # Allows easy categorization when filtering tests via `ctest -L <label>`
  set_tests_properties(test_alquimia_onnx_mapping_exe PROPERTIES
    LABELS "onnx;unit;condition;integration")

  # Register a test case in ctest
  add_test(NAME test_alquimia_onnx_config
    COMMAND test_alquimia_onnx_mapping_exe config)
  set_tests_properties(test_alquimia_onnx_config PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    LABELS "onnx;unit;config;mapping")

  # test_alquimia_onnx_config_v2.c: schema version 2 parser
  add_alquimia_unit_test(test_alquimia_onnx_config_v2_exe
    test_alquimia_onnx_config_v2.c)
  set_tests_properties(test_alquimia_onnx_config_v2_exe PROPERTIES
    LABELS "onnx;unit;config")

  # test_alquimia_onnx_speciation.c: ONNX with PhreeqcRM as speciation engine
  if (ALQUIMIA_HAVE_PHREEQC)
    add_alquimia_unit_test(test_alquimia_onnx_speciation_exe
      test_alquimia_onnx_speciation.c)
    set_tests_properties(test_alquimia_onnx_speciation_exe PROPERTIES
      LABELS "onnx;phreeqc;unit;speciation")
  endif()

  # test_alquimia_onnx_failures.c
  add_alquimia_unit_test(test_alquimia_onnx_failures_exe
    test_alquimia_onnx_failures.c onnx_test_utils.c)
  set_tests_properties(test_alquimia_onnx_failures_exe PROPERTIES
    LABELS "onnx;unit;config;condition;resource")

  # ---------------------------------------------------------------------------
  # test_alquimia_onnx_inference_routing.c
  # Note: Cannot use add_alquimia_unit_test() here because this executable
  # provides multiple sub-test suites via CLI arguments ("routing" and "model-family"),
  # whereas add_alquimia_unit_test() rigidly registers a single no-argument test.
  # ---------------------------------------------------------------------------
  add_executable(test_alquimia_onnx_inference_routing_exe
    test_alquimia_onnx_inference_routing.c onnx_test_utils.c)
  target_link_libraries(test_alquimia_onnx_inference_routing_exe
    alquimia;${ALQUIMIA_TPLS})
  set_target_properties(test_alquimia_onnx_inference_routing_exe PROPERTIES
    COMPILE_FLAGS
      "-DCMAKE_CURRENT_SOURCE_DIR=\\\"${CMAKE_CURRENT_SOURCE_DIR}\\\"")
  if (ALQUIMIA_HAVE_PHREEQC)
    # PhreeqcRM is C++: link with the C++ compiler, which adds its runtime.
    set_target_properties(test_alquimia_onnx_inference_routing_exe PROPERTIES
      LINKER_LANGUAGE CXX)
  endif()

  add_test(NAME test_alquimia_onnx_inference_routing
    COMMAND test_alquimia_onnx_inference_routing_exe routing)
  set_tests_properties(test_alquimia_onnx_inference_routing PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    LABELS "onnx;unit;routing")

  add_test(NAME test_alquimia_onnx_model_family
    COMMAND test_alquimia_onnx_inference_routing_exe model-family)
  set_tests_properties(test_alquimia_onnx_model_family PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    LABELS "onnx;integration;model-family")
endif()
