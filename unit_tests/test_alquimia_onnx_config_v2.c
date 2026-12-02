/* -*-  mode: c; c-default-style: "google"; indent-tabs-mode: nil -*- */
/*
** Alquimia Copyright (c) 2013-2016, The Regents of the University of California,
** through Lawrence Berkeley National Laboratory (subject to receipt of any
** required approvals from the U.S. Dept. of Energy).  All rights reserved.
**
** Alquimia is available under a BSD license. See LICENSE.txt for more
** information.
*/
/* ****************************************************************************
**
** ONNX JSON schema version 2: parser and runtime tests.
**
** Notes:
**
**  * V01-V04 call OnnxAlquimiaLoadConfig directly; no ONNX model is loaded.
**  * V05 checks that speciation engine errors reach ONNX Setup.
**  * V06-V11 run the deterministic test models through the engine to check
**    unit conversion, constants, the derived total inventory and conserve.
**  * JSON is written with single quotes for readability and converted to
**    double quotes before parsing, so test strings must not contain '.
**  * Uses its own temporary file so it can run in parallel with the other
**    ONNX tests.
**
** ****************************************************************************
*/

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alquimia/alquimia_constants.h"
#include "alquimia/alquimia_interface.h"
#include "alquimia/alquimia_memory.h"

#if ALQUIMIA_HAVE_ONNX
#include "alquimia/onnx_alquimia_config.h"

#define TEMP_CONFIG "test_alquimia_onnx_config_v2_case.json"

static int num_failures = 0;

#define CHECK(condition)                                                  \
  do                                                                      \
  {                                                                       \
    if (!(condition))                                                     \
    {                                                                     \
      fprintf(stderr, "  FAILED %s:%d: %s\n", __FILE__, __LINE__,         \
              #condition);                                                \
      ++num_failures;                                                     \
    }                                                                     \
  } while (0)

/* Writes the single-quoted JSON to TEMP_CONFIG with double quotes. */
static bool WriteConfig(const char *single_quoted)
{
  FILE *file = fopen(TEMP_CONFIG, "wb");
  const char *c;
  if (file == NULL)
  {
    fprintf(stderr, "Unable to open '%s'.\n", TEMP_CONFIG);
    return false;
  }
  for (c = single_quoted; *c != '\0'; ++c)
  {
    fputc(*c == '\'' ? '"' : *c, file);
  }
  return fclose(file) == 0;
}

static bool Load(const char *json, OnnxAlquimiaConfig *config,
                 char *error_message, size_t size)
{
  bool ok;
  error_message[0] = '\0';
  if (!WriteConfig(json))
  {
    return false;
  }
  ok = OnnxAlquimiaLoadConfig(TEMP_CONFIG, config, error_message, size);
  remove(TEMP_CONFIG);
  return ok;
}

static void ExpectFailure(const char *name, const char *json,
                          const char *expected)
{
  OnnxAlquimiaConfig config;
  char message[512];
  if (Load(json, &config, message, sizeof(message)))
  {
    fprintf(stderr, "  FAILED %s: parsed unexpectedly.\n", name);
    OnnxAlquimiaFreeConfig(&config);
    ++num_failures;
    return;
  }
  if (strstr(message, expected) == NULL)
  {
    fprintf(stderr, "  FAILED %s: error '%s', expected '%s'.\n", name,
            message, expected);
    ++num_failures;
  }
}

/* ---------- building blocks (single-quoted JSON) ---------- */

#define V2_HEAD "{'schema_version':2,'model':'m.onnx',"
#define SPECIATION                                                         \
  "'speciation':{'engine':'phreeqc','input_file':'aq.pqi',"               \
  "'speciate':'total_inventory'},"
#define OUT_MOBILE                                                         \
  "'outputs':[{'tensor':'y','tensor_element_index':0,'feature':'U_aq',"   \
  "'alquimia_state':'total_mobile'}]}"
/* One input mapping with extra keys, then OUT_MOBILE. */
#define ONE_INPUT(keys)                                                    \
  "'inputs':[{'tensor':'x','tensor_element_index':0,'feature':'f'," keys   \
  "}]," OUT_MOBILE
/* No inputs and one output mapping with extra keys. */
#define ONE_OUTPUT(keys)                                                   \
  "'inputs':[],'outputs':[{'tensor':'y','tensor_element_index':0,"        \
  "'feature':'g'," keys "}]}"

/* The LSURF-like example: every version 2 input kind. */
static void TestV01SpeciationExample(void)
{
  const char *json =
      "{'schema_version':2,'description':'LSURF-like example',"
      "'model':'m.onnx',"
      "'speciation':{'engine':'phreeqc','input_file':'aq.pqi',"
      "'speciate':'total_inventory','description':'aqueous only'},"
      "'conditions':{'experiment_2':{'Site_Density':"
      "{'surface_site_density':1.974e-4}}},"
      "'inputs':["
      "{'tensor':'x','tensor_element_index':0,'feature':'uranium_total',"
      "'source':'derived','quantity':'total_inventory','component':'U',"
      "'basis':'water','units':'log10(mol/L water)','transform':'log10'},"
      "{'tensor':'x','tensor_element_index':1,'feature':'Site_Density',"
      "'alquimia_state':'surface_site_density','alquimia_state_index':0,"
      "'basis':'water','scale':36.25328738,'transform':'log10'},"
      "{'tensor':'x','tensor_element_index':2,'feature':'U_species14',"
      "'source':'speciation','species':'UO2(CO3)3----',"
      "'quantity':'log10_activity'},"
      "{'tensor':'x','tensor_element_index':3,'feature':'pH',"
      "'source':'speciation','quantity':'pH'}],"
      "'outputs':[{'tensor':'y','tensor_element_index':0,"
      "'feature':'U_aqueous','alquimia_state':'total_mobile',"
      "'component':'U','conserve':'total_inventory',"
      "'description':'linear mol/L'}]}";
  OnnxAlquimiaConfig config;
  char message[512];
  printf("V01 speciation example\n");
  if (!Load(json, &config, message, sizeof(message)))
  {
    fprintf(stderr, "  FAILED: %s\n", message);
    ++num_failures;
    return;
  }
  CHECK(config.schema_version == 2);
  CHECK(config.has_speciation);
  CHECK(strcmp(config.speciation_engine, "phreeqc") == 0);
  CHECK(strcmp(config.speciation_input_path, "aq.pqi") == 0);
  CHECK(config.speciate == kOnnxSpeciateTotalInventory);
  CHECK(config.num_inputs == 4 && config.num_outputs == 1);
  CHECK(config.num_conditions == 1);

  CHECK(config.inputs[0].source == kOnnxSourceDerived);
  CHECK(config.inputs[0].quantity == kOnnxQuantityTotalInventory);
  CHECK(config.inputs[0].alquimia_state == NULL);
  CHECK(strcmp(config.inputs[0].component, "U") == 0);
  CHECK(config.inputs[0].basis == kOnnxBasisWater);
  CHECK(config.inputs[0].transform == kOnnxTransformLog10);
  CHECK(config.inputs[0].scale == 1.0 && config.inputs[0].offset == 0.0);

  CHECK(config.inputs[1].source == kOnnxSourceState);
  CHECK(strcmp(config.inputs[1].alquimia_state, "surface_site_density") == 0);
  CHECK(config.inputs[1].alquimia_state_index == 0);
  CHECK(config.inputs[1].component == NULL);
  CHECK(config.inputs[1].basis == kOnnxBasisWater);
  CHECK(fabs(config.inputs[1].scale - 36.25328738) < 1e-12);

  CHECK(config.inputs[2].source == kOnnxSourceSpeciation);
  CHECK(strcmp(config.inputs[2].species, "UO2(CO3)3----") == 0);
  CHECK(config.inputs[2].quantity == kOnnxQuantityLog10Activity);
  CHECK(config.inputs[3].quantity == kOnnxQuantityPH);
  CHECK(config.inputs[3].species == NULL);

  CHECK(config.outputs[0].source == kOnnxSourceState);
  CHECK(strcmp(config.outputs[0].component, "U") == 0);
  CHECK(config.outputs[0].conserve_total_inventory);
  OnnxAlquimiaFreeConfig(&config);
}

/* A complete standalone model: state inputs only, plus a constant. */
static void TestV02StandaloneModel(void)
{
  const char *json =
      "{'schema_version':2,'model':'m.onnx',"
      "'conditions':{'c1':{'U_aq':1e-6,'porosity':0.3}},"
      "'inputs':["
      "{'tensor':'x','tensor_element_index':0,'feature':'U_aq',"
      "'alquimia_state':'total_mobile','units':'mol/L water'},"
      "{'tensor':'x','tensor_element_index':1,'feature':'porosity',"
      "'alquimia_state':'porosity'},"
      "{'tensor':'x','tensor_element_index':2,'feature':'source_kind',"
      "'source':'constant','value':7,'transform':'ln'},"
      "{'tensor':'x','tensor_element_index':3,'feature':'T_K',"
      "'source':'constant','value':25,'offset':273.15}],"
      "'outputs':[{'tensor':'y','tensor_element_index':0,'feature':'U_aq',"
      "'alquimia_state':'total_mobile','alquimia_state_index':2}]}";
  OnnxAlquimiaConfig config;
  char message[512];
  printf("V02 standalone model\n");
  if (!Load(json, &config, message, sizeof(message)))
  {
    fprintf(stderr, "  FAILED: %s\n", message);
    ++num_failures;
    return;
  }
  CHECK(!config.has_speciation);
  CHECK(config.inputs[0].alquimia_state_index == 0);  /* default */
  CHECK(config.inputs[2].source == kOnnxSourceConstant);
  CHECK(config.inputs[2].value == 7.0);
  CHECK(config.inputs[2].transform == kOnnxTransformLn);
  CHECK(config.inputs[3].offset == 273.15);
  CHECK(config.outputs[0].alquimia_state_index == 2);
  CHECK(!config.outputs[0].conserve_total_inventory);
  OnnxAlquimiaFreeConfig(&config);
}

/* Version 1 is unchanged and gets version 2 defaults. */
static void TestV03Version1Unchanged(void)
{
  const char *json =
      "{'schema_version':1,'model':'m.onnx',"
      "'inputs':[{'tensor':'x','tensor_element_index':0,'feature':'H',"
      "'alquimia_state':'total_mobile_immobile','alquimia_state_index':0}],"
      "'outputs':[{'tensor':'y','tensor_element_index':0,'feature':'H',"
      "'alquimia_state':'total_immobile','alquimia_state_index':0}]}";
  OnnxAlquimiaConfig config;
  char message[512];
  printf("V03 version 1 unchanged\n");
  if (!Load(json, &config, message, sizeof(message)))
  {
    fprintf(stderr, "  FAILED: %s\n", message);
    ++num_failures;
    return;
  }
  CHECK(config.schema_version == 1);
  CHECK(strcmp(config.inputs[0].alquimia_state, "total_mobile_immobile") == 0);
  CHECK(config.inputs[0].source == kOnnxSourceState);
  CHECK(config.inputs[0].scale == 1.0);
  CHECK(config.inputs[0].transform == kOnnxTransformNone);
  OnnxAlquimiaFreeConfig(&config);
}

static void TestV04Failures(void)
{
  printf("V04 invalid version 2 configs\n");

  /* Root and version. */
  ExpectFailure("version 3",
      "{'schema_version':3,'model':'m.onnx','inputs':[],'outputs':[]}",
      "schema_version");
  ExpectFailure("v1 description",
      "{'schema_version':1,'description':'d','model':'m.onnx',"
      "'inputs':[],'outputs':[]}",
      "Unknown property 'description'");
  ExpectFailure("v1 speciation",
      "{'schema_version':1,'model':'m.onnx'," SPECIATION
      "'inputs':[],'outputs':[]}",
      "Unknown property 'speciation'");
  ExpectFailure("v1 new mapping key",
      "{'schema_version':1,'model':'m.onnx',"
      "'inputs':[{'tensor':'x','tensor_element_index':0,'feature':'f',"
      "'alquimia_state':'porosity','alquimia_state_index':0,'scale':2}],"
      "'outputs':[]}",
      "Unknown property 'scale'");

  /* Speciation block. */
  ExpectFailure("speciate missing",
      V2_HEAD "'speciation':{'engine':'phreeqc','input_file':'aq.pqi'},"
      "'inputs':[],'outputs':[]}",
      "'speciate'");
  ExpectFailure("speciate unknown",
      V2_HEAD "'speciation':{'engine':'phreeqc','input_file':'aq.pqi',"
      "'speciate':'all'},'inputs':[],'outputs':[]}",
      "'speciate'");
  ExpectFailure("speciation engine ONNX",
      V2_HEAD "'speciation':{'engine':'Onnx','input_file':'aq.pqi',"
      "'speciate':'mobile'},'inputs':[],'outputs':[]}",
      "cannot be ONNX");
  ExpectFailure("speciation input_file missing",
      V2_HEAD "'speciation':{'engine':'phreeqc','speciate':'mobile'},"
      "'inputs':[],'outputs':[]}",
      "'input_file'");
  ExpectFailure("speciation unknown key",
      V2_HEAD "'speciation':{'engine':'phreeqc','input_file':'aq.pqi',"
      "'speciate':'mobile','database':'x'},'inputs':[],'outputs':[]}",
      "Unknown property 'database'");

  /* Sources and their keys. */
  ExpectFailure("unknown source",
      V2_HEAD ONE_INPUT("'source':'table'"), "'source'");
  ExpectFailure("speciation source without block",
      V2_HEAD ONE_INPUT("'source':'speciation','species':'UO2++',"
                        "'quantity':'activity'"),
      "requires a 'speciation' block");
  ExpectFailure("species with state source",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','species':'UO2++'"),
      "'species' is not allowed with source 'state'");
  ExpectFailure("alquimia_state with speciation source",
      V2_HEAD SPECIATION ONE_INPUT("'source':'speciation','species':'X',"
                                   "'quantity':'activity',"
                                   "'alquimia_state':'porosity'"),
      "'alquimia_state' is not allowed with source 'speciation'");
  ExpectFailure("state source without alquimia_state",
      V2_HEAD ONE_INPUT("'units':'mol/L'"), "'alquimia_state'");
  ExpectFailure("speciation without quantity",
      V2_HEAD SPECIATION ONE_INPUT("'source':'speciation','species':'X'"),
      "requires 'quantity'");
  ExpectFailure("speciation with derived quantity",
      V2_HEAD SPECIATION ONE_INPUT("'source':'speciation','species':'X',"
                                   "'quantity':'total_inventory'"),
      "'quantity'");
  ExpectFailure("pH with species",
      V2_HEAD SPECIATION ONE_INPUT("'source':'speciation','species':'H+',"
                                   "'quantity':'pH'"),
      "takes no 'species'");
  ExpectFailure("speciation without species",
      V2_HEAD SPECIATION ONE_INPUT("'source':'speciation',"
                                   "'quantity':'molality'"),
      "requires 'species'");
  ExpectFailure("derived without quantity",
      V2_HEAD ONE_INPUT("'source':'derived'"), "requires 'quantity'");
  ExpectFailure("derived with speciation quantity",
      V2_HEAD ONE_INPUT("'source':'derived','quantity':'activity'"),
      "'quantity'");
  ExpectFailure("constant without value",
      V2_HEAD ONE_INPUT("'source':'constant'"), "requires 'value'");
  ExpectFailure("constant with alquimia_state",
      V2_HEAD ONE_INPUT("'source':'constant','value':1,"
                        "'alquimia_state':'porosity'"),
      "not allowed with source 'constant'");
  ExpectFailure("constant log of nonpositive",
      V2_HEAD ONE_INPUT("'source':'constant','value':-1,'transform':'log10'"),
      "must be positive");

  /* Component, index, derived field names. */
  ExpectFailure("component without speciation",
      V2_HEAD ONE_INPUT("'alquimia_state':'total_mobile','component':'U'"),
      "requires a 'speciation' block");
  ExpectFailure("component and index",
      V2_HEAD SPECIATION ONE_INPUT("'alquimia_state':'total_mobile',"
                                   "'component':'U',"
                                   "'alquimia_state_index':0"),
      "not both");
  ExpectFailure("negative index",
      V2_HEAD ONE_INPUT("'alquimia_state':'total_mobile',"
                        "'alquimia_state_index':-1"),
      "nonnegative integer");
  ExpectFailure("total_mobile_immobile in v2",
      V2_HEAD ONE_INPUT("'alquimia_state':'total_mobile_immobile'"),
      "schema version 1 only");

  /* Unit conversion. */
  ExpectFailure("zero scale",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','scale':0"),
      "must be nonzero");
  ExpectFailure("unknown transform",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','transform':'exp'"),
      "'transform'");
  ExpectFailure("unknown basis",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','basis':'solid'"),
      "'basis'");
  ExpectFailure("nonnumeric offset",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','offset':'1'"),
      "'offset'");
  ExpectFailure("nonstring units",
      V2_HEAD ONE_INPUT("'alquimia_state':'porosity','units':1"),
      "'units'");

  /* Outputs. */
  ExpectFailure("output with source",
      V2_HEAD ONE_OUTPUT("'alquimia_state':'total_mobile',"
                         "'source':'state'"),
      "Unknown property 'source'");
  ExpectFailure("output conserve on other field",
      V2_HEAD ONE_OUTPUT("'alquimia_state':'surface_site_density',"
                         "'conserve':'total_inventory'"),
      "applies only to total_mobile or total_immobile");
  ExpectFailure("output unknown conserve",
      V2_HEAD ONE_OUTPUT("'alquimia_state':'total_mobile',"
                         "'conserve':'mass'"),
      "'conserve'");
  ExpectFailure("input with conserve",
      V2_HEAD ONE_INPUT("'alquimia_state':'total_mobile',"
                        "'conserve':'total_inventory'"),
      "Unknown property 'conserve'");

  /* Conditions must still cover state inputs. */
  ExpectFailure("condition misses a state input",
      V2_HEAD "'conditions':{'c1':{'other':1}},"
      ONE_INPUT("'alquimia_state':'porosity'"),
      "missing input feature 'f'");
}

/* Errors from the speciation engine are reported by ONNX Setup. */
static void TestV05SpeciationEngineErrors(void)
{
  static const struct
  {
    const char *name;
    const char *json;
    const char *expected;
  } cases[] = {
      /* PhreeqcRM is either not built ("is not available") or cannot open
      ** aq.pqi ("setup failed"); both name the speciation engine. */
      {"speciation engine error",
       V2_HEAD SPECIATION "'conditions':{'c1':{'f':1}},"
       ONE_INPUT("'alquimia_state':'porosity'"),
       "ONNX speciation engine 'phreeqc'"},
  };
  size_t i;
  printf("V05 speciation engine errors at setup\n");
  for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
  {
    AlquimiaInterface interface;
    AlquimiaEngineStatus status;
    AlquimiaEngineFunctionality functionality = {0};
    AlquimiaSizes sizes = {0};
    void *engine_state = NULL;

    AllocateAlquimiaEngineStatus(&status);
    CreateAlquimiaInterface("ONNX", &interface, &status);
    CHECK(status.error == kAlquimiaNoError);
    if (!WriteConfig(cases[i].json))
    {
      ++num_failures;
      FreeAlquimiaEngineStatus(&status);
      continue;
    }
    interface.Setup(TEMP_CONFIG, true, &engine_state, &sizes, &functionality,
                    &status);
    remove(TEMP_CONFIG);
    if (status.error == kAlquimiaNoError ||
        strstr(status.message, cases[i].expected) == NULL)
    {
      fprintf(stderr, "  FAILED %s: error %d '%s', expected '%s'.\n",
              cases[i].name, status.error, status.message, cases[i].expected);
      ++num_failures;
    }
    if (engine_state != NULL)
    {
      interface.Shutdown(&engine_state, &status);
    }
    FreeAlquimiaEngineStatus(&status);
  }
}

/* ---------- runtime: run small deterministic models ---------- */

#define MODEL_DIR CMAKE_CURRENT_SOURCE_DIR "/onnx_test_cases/deterministic/"
#define POROSITY 0.25
#define WATER_VOLUME (1000.0 * POROSITY)  /* saturation 1 */

typedef struct
{
  AlquimiaInterface interface;
  void *engine;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality functionality;
  AlquimiaEngineStatus status;
  AlquimiaState state;
  AlquimiaProperties properties;
  AlquimiaAuxiliaryData aux_data;
  bool allocated;
} ModelRun;

/* Writes the config (single-quoted JSON; %s is replaced by MODEL_DIR + model),
** sets up the engine and processes condition c1. */
static bool StartRun(ModelRun *run, const char *json_format, const char *model)
{
  char json[4096];
  char path[2048];
  AlquimiaGeochemicalCondition condition;

  memset(run, 0, sizeof(*run));
  AllocateAlquimiaEngineStatus(&run->status);
  CreateAlquimiaInterface("ONNX", &run->interface, &run->status);
  snprintf(path, sizeof(path), "%s%s", MODEL_DIR, model);
  snprintf(json, sizeof(json), json_format, path);
  if (run->status.error != kAlquimiaNoError || !WriteConfig(json))
  {
    return false;
  }
  run->interface.Setup(TEMP_CONFIG, true, &run->engine, &run->sizes,
                       &run->functionality, &run->status);
  remove(TEMP_CONFIG);
  if (run->status.error != kAlquimiaNoError)
  {
    return false;
  }
  AllocateAlquimiaState(&run->sizes, &run->state);
  AllocateAlquimiaProperties(&run->sizes, &run->properties);
  AllocateAlquimiaAuxiliaryData(&run->sizes, &run->aux_data);
  run->allocated = true;
  run->state.porosity = POROSITY;
  run->properties.saturation = 1.0;
  memset(&condition, 0, sizeof(condition));
  condition.name = (char *)"c1";
  run->interface.ProcessCondition(&run->engine, &condition, &run->properties,
                                  &run->state, &run->aux_data, &run->status);
  return run->status.error == kAlquimiaNoError;
}

static bool Step(ModelRun *run)
{
  run->interface.ReactionStepOperatorSplit(&run->engine, 1.0, &run->properties,
                                           &run->state, &run->aux_data, 0,
                                           &run->status);
  return run->status.error == kAlquimiaNoError;
}

static void EndRun(ModelRun *run)
{
  if (run->engine != NULL)
  {
    AlquimiaEngineStatus status;
    AllocateAlquimiaEngineStatus(&status);
    run->interface.Shutdown(&run->engine, &status);
    FreeAlquimiaEngineStatus(&status);
  }
  if (run->allocated)
  {
    FreeAlquimiaState(&run->state);
    FreeAlquimiaProperties(&run->properties);
    FreeAlquimiaAuxiliaryData(&run->aux_data);
  }
  FreeAlquimiaEngineStatus(&run->status);
}

static bool Near(double a, double b)
{
  return fabs(a - b) <= 1e-12 * fmax(1.0, fmax(fabs(a), fabs(b)));
}

#define CHECK_RUN(call)                                                   \
  do                                                                      \
  {                                                                       \
    if (!(call))                                                          \
    {                                                                     \
      fprintf(stderr, "  FAILED %s:%d: %s: %s\n", __FILE__, __LINE__,     \
              #call, run.status.message);                                 \
      ++num_failures;                                                     \
      EndRun(&run);                                                       \
      return;                                                             \
    }                                                                     \
  } while (0)

/* Identity model: one input element, one output element. */
#define IDENTITY_JSON(conditions, input_keys, output_keys)                \
  "{'schema_version':2,'model':'%s','conditions':{'c1':{" conditions      \
  "}},'inputs':[{'tensor':'input','tensor_element_index':0,"              \
  "'feature':'x'," input_keys "}],'outputs':[{'tensor':'output',"         \
  "'tensor_element_index':0,'feature':'y'," output_keys "}]}"

/* Input conversion: log10(scale * site density / water volume), the LSURF
** Site_Density feature, plus a constant, through add_two_inputs. */
static void TestV06InputConversion(void)
{
  ModelRun run;
  const char *json =
      "{'schema_version':2,'model':'%s',"
      "'conditions':{'c1':{'Site_Density':1.974e-4}},"
      "'inputs':[{'tensor':'left','tensor_element_index':0,"
      "'feature':'Site_Density','alquimia_state':'surface_site_density',"
      "'basis':'water','scale':36.25328738,'transform':'log10'},"
      "{'tensor':'right','tensor_element_index':0,'feature':'zero',"
      "'source':'constant','value':0}],"
      "'outputs':[{'tensor':'sum','tensor_element_index':0,'feature':'out',"
      "'alquimia_state':'total_mobile'}]}";
  printf("V06 input conversion (basis, scale, log10) and constant\n");
  CHECK_RUN(StartRun(&run, json, "add_two_inputs.onnx"));
  CHECK(run.sizes.num_surface_sites == 1);
  CHECK(run.state.surface_site_density.data[0] == 1.974e-4);
  CHECK_RUN(Step(&run));
  CHECK(Near(run.state.total_mobile.data[0],
             log10(36.25328738 * 1.974e-4 / WATER_VOLUME)));
  CHECK(fabs(run.state.total_mobile.data[0] - (-4.5432786)) < 1e-4);
  EndRun(&run);
}

/* Output inverse, and no implicit total_immobile conversion in version 2:
** y = 2 -> 10^2 / scale 2 = 50 mol/L water -> 50 * water volume. */
static void TestV07OutputInverse(void)
{
  ModelRun run;
  printf("V07 output inverse conversion into total_immobile\n");
  CHECK_RUN(StartRun(&run,
      IDENTITY_JSON("", "'source':'constant','value':2",
                    "'alquimia_state':'total_immobile','basis':'water',"
                    "'scale':2,'transform':'log10'"),
      "identity_double.onnx"));
  CHECK_RUN(Step(&run));
  CHECK(Near(run.state.total_immobile.data[0], 50.0 * WATER_VOLUME));
  EndRun(&run);
}

/* Offset: a constant 25 (deg C) read as 298.15 (K). */
static void TestV08Offset(void)
{
  ModelRun run;
  printf("V08 offset\n");
  CHECK_RUN(StartRun(&run,
      IDENTITY_JSON("", "'source':'constant','value':25,'offset':273.15",
                    "'alquimia_state':'total_mobile'"),
      "identity_double.onnx"));
  CHECK_RUN(Step(&run));
  CHECK(Near(run.state.total_mobile.data[0], 298.15));
  EndRun(&run);
}

/* Derived total inventory and conserve: the model returns half of T/Vw as
** the aqueous concentration, so half of the inventory sorbs. Repeated steps
** give the same split (the inventory does not change). */
static void TestV09DerivedInventoryAndConserve(void)
{
  ModelRun run;
  const double mobile = 1.0e-3;  /* mol/L water */
  const double immobile = 0.5;   /* mol/m^3 bulk */
  const double inventory = WATER_VOLUME * mobile + immobile;
  int step;
  printf("V09 derived total_inventory and conserve\n");
  CHECK_RUN(StartRun(&run,
      IDENTITY_JSON("'x':{'total_mobile':1e-3,'total_immobile':0.5}",
                    "'source':'derived','quantity':'total_inventory',"
                    "'basis':'water','scale':0.5",
                    "'alquimia_state':'total_mobile',"
                    "'conserve':'total_inventory'"),
      "identity_double.onnx"));
  CHECK(run.sizes.num_primary == 1 && run.sizes.num_sorbed == 1);
  CHECK(run.state.total_mobile.data[0] == mobile);
  CHECK(run.state.total_immobile.data[0] == immobile);
  for (step = 0; step < 3; ++step)
  {
    CHECK_RUN(Step(&run));
    CHECK(Near(run.state.total_mobile.data[0], 0.5 * inventory / WATER_VOLUME));
    CHECK(Near(run.state.total_immobile.data[0], 0.5 * inventory));
    CHECK(Near(WATER_VOLUME * run.state.total_mobile.data[0] +
               run.state.total_immobile.data[0], inventory));
  }
  EndRun(&run);
}

/* Without conserve, a version 2 output writes only its own field. */
static void TestV10NoConserve(void)
{
  ModelRun run;
  printf("V10 output without conserve\n");
  CHECK_RUN(StartRun(&run,
      IDENTITY_JSON("'x':{'total_mobile':1e-3,'total_immobile':0.5}",
                    "'source':'derived','quantity':'total_inventory',"
                    "'basis':'water'",
                    "'alquimia_state':'total_mobile'"),
      "identity_double.onnx"));
  CHECK_RUN(Step(&run));
  CHECK(Near(run.state.total_mobile.data[0], 1e-3 + 0.5 / WATER_VOLUME));
  CHECK(run.state.total_immobile.data[0] == 0.5);
  EndRun(&run);
}

/* Setup and step errors. */
static void TestV11RuntimeFailures(void)
{
  static const struct
  {
    const char *name;
    const char *json;
    const char *model;
    const char *expected;
  } setup_cases[] = {
      {"basis water on a per-water field",
       IDENTITY_JSON("'x':1", "'alquimia_state':'total_mobile','basis':'water'",
                     "'alquimia_state':'total_mobile','alquimia_state_index':1"),
       "identity_double.onnx", "needs a per-bulk field"},
      {"basis bulk on a per-bulk field",
       IDENTITY_JSON("'x':1",
                     "'alquimia_state':'surface_site_density','basis':'bulk'",
                     "'alquimia_state':'total_mobile'"),
       "identity_double.onnx", "needs a per-water field"},
      {"basis on a scalar",
       IDENTITY_JSON("'x':1", "'alquimia_state':'porosity','basis':'water'",
                     "'alquimia_state':'total_mobile'"),
       "identity_double.onnx", "not volume-based"},
      {"total_inventory named as a state field",
       IDENTITY_JSON("'x':1", "'alquimia_state':'total_inventory'",
                     "'alquimia_state':'total_mobile'"),
       "identity_double.onnx", "Unsupported AlquimiaState variable"},
      {"condition sets a constant",
       IDENTITY_JSON("'x':1", "'source':'constant','value':1",
                     "'alquimia_state':'total_mobile'"),
       "identity_double.onnx", "constant input"},
      {"condition bare number for a derived total",
       IDENTITY_JSON("'x':1", "'source':'derived','quantity':'total_inventory'",
                     "'alquimia_state':'total_mobile'"),
       "identity_double.onnx", "requires explicit state fields"},
      {"conserve with the other phase also an output",
       "{'schema_version':2,'model':'%s','conditions':{'c1':{'c':1,'d':1}},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'c',"
       "'alquimia_state':'total_mobile','alquimia_state_index':2},"
       "{'tensor':'input','tensor_element_index':1,'feature':'d',"
       "'alquimia_state':'total_mobile','alquimia_state_index':3}],"
       "'outputs':[{'tensor':'copy','tensor_element_index':0,'feature':'a',"
       "'alquimia_state':'total_mobile','conserve':'total_inventory'},"
       "{'tensor':'copy','tensor_element_index':1,'feature':'b',"
       "'alquimia_state':'total_mobile','alquimia_state_index':1},"
       "{'tensor':'shifted','tensor_element_index':0,'feature':'a',"
       "'alquimia_state':'total_immobile'},"
       "{'tensor':'shifted','tensor_element_index':1,'feature':'b',"
       "'alquimia_state':'total_immobile','alquimia_state_index':1}]}",
       "single_input_multiple_outputs.onnx", "also outputs the other phase"},
  };
  size_t i;
  ModelRun run;

  printf("V11 runtime failures\n");
  for (i = 0; i < sizeof(setup_cases) / sizeof(setup_cases[0]); ++i)
  {
    if (StartRun(&run, setup_cases[i].json, setup_cases[i].model) ||
        strstr(run.status.message, setup_cases[i].expected) == NULL)
    {
      fprintf(stderr, "  FAILED %s: error %d '%s', expected '%s'.\n",
              setup_cases[i].name, run.status.error, run.status.message,
              setup_cases[i].expected);
      ++num_failures;
    }
    EndRun(&run);
  }

  /* log10 of a zero input fails at the step, not at setup. */
  CHECK_RUN(StartRun(&run,
      IDENTITY_JSON("'x':0", "'alquimia_state':'total_mobile',"
                    "'transform':'log10'",
                    "'alquimia_state':'total_mobile','alquimia_state_index':1"),
      "identity_double.onnx"));
  if (Step(&run) || strstr(run.status.message, "needs a positive value") == NULL)
  {
    fprintf(stderr, "  FAILED log10 of zero: '%s'.\n", run.status.message);
    ++num_failures;
  }
  EndRun(&run);
}
#endif

int main(void)
{
#if ALQUIMIA_HAVE_ONNX
  setvbuf(stdout, NULL, _IONBF, 0);
  TestV01SpeciationExample();
  TestV02StandaloneModel();
  TestV03Version1Unchanged();
  TestV04Failures();
  TestV05SpeciationEngineErrors();
  TestV06InputConversion();
  TestV07OutputInverse();
  TestV08Offset();
  TestV09DerivedInventoryAndConserve();
  TestV10NoConserve();
  TestV11RuntimeFailures();
  if (num_failures != 0)
  {
    fprintf(stderr, "%d failure(s).\n", num_failures);
    return EXIT_FAILURE;
  }
  printf("All ONNX schema version 2 parser tests passed.\n");
#else
  printf("ONNX not enabled. Skipping ONNX schema version 2 tests.\n");
#endif
  return EXIT_SUCCESS;
}
