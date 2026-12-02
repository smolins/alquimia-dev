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
** ONNX engine with an optional speciation engine (PhreeqcRM): lifecycle.
**
** Notes:
**
**  * Built only when both ONNX and PhreeqcRM are enabled.
**  * Uses the public fixtures in onnx_test_cases/speciation: a small
**    Ca-Na-Cl-carbonate database and aqueous-only and non-aqueous inputs.
**  * JSON is written with single quotes (converted before parsing); the
**    first %s is the model path, the second the speciation input path.
**  * S01-S02, S04-S05 cover setup, metadata, condition forwarding and setup
**    errors. S03, S06, S07 cover the reaction step: the features are compared
**    with a separate, plain PhreeqcRM engine speciating the same totals.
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

#define TEMP_CONFIG "test_alquimia_onnx_speciation_case.json"
#define MODEL_DIR CMAKE_CURRENT_SOURCE_DIR "/onnx_test_cases/deterministic/"
#define SPECIATION_DIR CMAKE_CURRENT_SOURCE_DIR "/onnx_test_cases/speciation/"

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
  AlquimiaProblemMetaData meta_data;
  bool allocated;
} Run;

/* Writes the config with the model and speciation input paths filled in,
** sets up the ONNX engine and allocates the host containers. */
static bool Start(Run *run, const char *json_format, const char *model,
                  const char *speciation_input)
{
  char json[4096];
  char model_path[1024];
  char input_path[1024];
  FILE *file;
  const char *c;

  memset(run, 0, sizeof(*run));
  AllocateAlquimiaEngineStatus(&run->status);
  CreateAlquimiaInterface("ONNX", &run->interface, &run->status);
  if (run->status.error != kAlquimiaNoError)
  {
    return false;
  }
  snprintf(model_path, sizeof(model_path), "%s%s", MODEL_DIR, model);
  snprintf(input_path, sizeof(input_path), "%s%s", SPECIATION_DIR,
           speciation_input);
  snprintf(json, sizeof(json), json_format, model_path, input_path);
  file = fopen(TEMP_CONFIG, "wb");
  if (file == NULL)
  {
    return false;
  }
  for (c = json; *c != '\0'; ++c)
  {
    fputc(*c == '\'' ? '"' : *c, file);
  }
  fclose(file);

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
  AllocateAlquimiaProblemMetaData(&run->sizes, &run->meta_data);
  run->allocated = true;
  run->state.porosity = 0.25;
  run->state.temperature = 25.0;
  run->state.aqueous_pressure = 101325.0;
  run->state.water_density = 997.16;
  run->properties.volume = 1.0;
  run->properties.saturation = 1.0;
  run->interface.GetProblemMetaData(&run->engine, &run->meta_data,
                                    &run->status);
  return run->status.error == kAlquimiaNoError;
}

static bool Condition(Run *run, const char *name)
{
  AlquimiaGeochemicalCondition condition;
  memset(&condition, 0, sizeof(condition));
  condition.name = (char *)name;
  run->interface.ProcessCondition(&run->engine, &condition, &run->properties,
                                  &run->state, &run->aux_data, &run->status);
  return run->status.error == kAlquimiaNoError;
}

static void End(Run *run)
{
  if (run->engine != NULL)
  {
    AlquimiaEngineStatus status;
    AllocateAlquimiaEngineStatus(&status);
    run->interface.Shutdown(&run->engine, &status);
    CHECK(status.error == kAlquimiaNoError);
    CHECK(run->engine == NULL);
    FreeAlquimiaEngineStatus(&status);
  }
  if (run->allocated)
  {
    FreeAlquimiaState(&run->state);
    FreeAlquimiaProperties(&run->properties);
    FreeAlquimiaAuxiliaryData(&run->aux_data);
    FreeAlquimiaProblemMetaData(&run->meta_data);
  }
  FreeAlquimiaEngineStatus(&run->status);
}

static int FindName(const AlquimiaVectorString *names, const char *name)
{
  int i;
  for (i = 0; i < names->size; ++i)
  {
    if (strcmp(names->data[i], name) == 0)
    {
      return i;
    }
  }
  return -1;
}

#define REQUIRE_RUN(call)                                                 \
  do                                                                      \
  {                                                                       \
    if (!(call))                                                          \
    {                                                                     \
      fprintf(stderr, "  FAILED %s:%d: %s: %s\n", __FILE__, __LINE__,     \
              #call, run.status.message);                                 \
      ++num_failures;                                                     \
      End(&run);                                                          \
      return;                                                             \
    }                                                                     \
  } while (0)

/* add_two_inputs: a speciated activity plus the derived Ca inventory; the
** output conserves the Ca inventory. No JSON conditions are needed. */
static const char *kActivityConfig =
    "{'schema_version':2,'model':'%s',"
    "'speciation':{'engine':'phreeqc','input_file':'%s',"
    "'speciate':'total_inventory'},"
    "'inputs':[{'tensor':'left','tensor_element_index':0,"
    "'feature':'CaHCO3_activity','source':'speciation','species':'CaHCO3+',"
    "'quantity':'log10_activity'},"
    "{'tensor':'right','tensor_element_index':0,'feature':'Ca_total',"
    "'source':'derived','quantity':'total_inventory','component':'Ca',"
    "'basis':'water','transform':'log10'}],"
    "'outputs':[{'tensor':'sum','tensor_element_index':0,'feature':'Ca_aq',"
    "'alquimia_state':'total_mobile','component':'Ca',"
    "'conserve':'total_inventory'}]}";

/* Sizes and metadata come from the speciation engine. */
static void TestS01SetupAndMetadata(void)
{
  Run run;
  int i_ca;
  int i_h;
  printf("S01 setup and metadata from the speciation engine\n");
  REQUIRE_RUN(Start(&run, kActivityConfig, "add_two_inputs.onnx",
                    "aqueous.pqi"));
  /* PhreeqcRM components: H2O, H, O, Charge, C, Ca, Cl, Na. */
  CHECK(run.sizes.num_primary == 8);
  CHECK(run.sizes.num_sorbed == run.sizes.num_primary);
  CHECK(run.sizes.num_minerals == 0 && run.sizes.num_surface_sites == 0);
  CHECK(run.sizes.num_aux_integers > 0 && run.sizes.num_aux_doubles > 0);
  i_ca = FindName(&run.meta_data.primary_names, "Ca");
  i_h = FindName(&run.meta_data.primary_names, "H");
  CHECK(i_ca >= 0 && FindName(&run.meta_data.primary_names, "C") >= 0);
  CHECK(FindName(&run.meta_data.primary_names, "Ca_aq") < 0);
  CHECK(i_ca >= 0 && run.meta_data.positivity.data[i_ca] == 1);
  CHECK(i_h >= 0 && run.meta_data.positivity.data[i_h] == 0);
  End(&run);
}

/* The condition goes to PhreeqcRM (SOLUTION n); a JSON condition with the
** same name sets what the engine does not own (here a site density). */
static void TestS02ConditionForwarding(void)
{
  Run run;
  int i_ca;
  int i;
  const char *config =
      "{'schema_version':2,'model':'%s',"
      "'speciation':{'engine':'phreeqc','input_file':'%s',"
      "'speciate':'total_inventory'},"
      "'conditions':{'initial_1':{'sites':0.5}},"
      "'inputs':[{'tensor':'left','tensor_element_index':0,'feature':'pH',"
      "'source':'speciation','quantity':'pH'},"
      "{'tensor':'right','tensor_element_index':0,'feature':'sites',"
      "'alquimia_state':'surface_site_density','basis':'water'}],"
      "'outputs':[{'tensor':'sum','tensor_element_index':0,"
      "'feature':'Ca_aq','alquimia_state':'total_mobile','component':'Ca',"
      "'conserve':'total_inventory'}]}";
  printf("S02 condition forwarding\n");
  REQUIRE_RUN(Start(&run, config, "add_two_inputs.onnx", "aqueous.pqi"));
  i_ca = FindName(&run.meta_data.primary_names, "Ca");
  REQUIRE_RUN(i_ca >= 0);
  for (i = 0; i < run.sizes.num_primary; ++i)
  {
    run.state.total_immobile.data[i] = 9.0;  /* must be reset */
  }

  /* PhreeqcRM converts the input's mol/L through the solution density, so
  ** the totals are within 0.5% of the SOLUTION values. */
  REQUIRE_RUN(Condition(&run, "initial_1"));
  CHECK(fabs(run.state.total_mobile.data[i_ca] - 1.0e-3) < 5e-6);
  CHECK(run.state.surface_site_density.data[0] == 0.5);
  for (i = 0; i < run.sizes.num_primary; ++i)
  {
    CHECK(run.state.total_immobile.data[i] == 0.0);
  }
  CHECK(run.aux_data.aux_ints.data[0] < 0);  /* PhreeqcRM's condition key */

  /* No JSON condition named initial_2: only the engine sets the state. */
  REQUIRE_RUN(Condition(&run, "initial_2"));
  CHECK(fabs(run.state.total_mobile.data[i_ca] - 2.0e-3) < 1e-5);
  CHECK(run.state.surface_site_density.data[0] == 0.5);

  /* The engine's own rule: the name must end in a SOLUTION number. */
  CHECK(!Condition(&run, "no_number"));
  CHECK(strstr(run.status.message, "ONNX speciation engine 'phreeqc'") != NULL);
  End(&run);
}

/* ---------- reference: plain PhreeqcRM on the same totals ---------- */

typedef struct
{
  double pH;
  double activity;  /* molality * gamma of the requested species */
} Reference;

/* Speciates the given primary totals [mol/L] with a separate PhreeqcRM
** engine (same input and condition), and returns pH and the activity of a
** species: a primary name, or an aqueous complex name. */
static bool ReferenceSpeciation(const char *condition_name,
                                const AlquimiaVectorDouble *totals,
                                const char *species, Reference *ref)
{
  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AlquimiaSizes sizes = {0};
  AlquimiaEngineFunctionality functionality;
  AlquimiaState state;
  AlquimiaProperties properties;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaAuxiliaryOutputData aux_out;
  AlquimiaProblemMetaData meta;
  AlquimiaGeochemicalCondition condition;
  void *engine = NULL;
  bool ok = false;
  int i;

  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  chem.Setup(SPECIATION_DIR "aqueous.pqi", true, &engine, &sizes,
             &functionality, &status);
  if (status.error != kAlquimiaNoError)
  {
    fprintf(stderr, "  reference setup: %s\n", status.message);
    FreeAlquimiaEngineStatus(&status);
    return false;
  }
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaProperties(&sizes, &properties);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &aux_out);
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  state.porosity = 0.25;
  state.temperature = 25.0;
  state.aqueous_pressure = 101325.0;
  state.water_density = 997.16;
  properties.volume = 1.0;
  properties.saturation = 1.0;
  chem.GetProblemMetaData(&engine, &meta, &status);
  memset(&condition, 0, sizeof(condition));
  condition.name = (char *)condition_name;
  chem.ProcessCondition(&engine, &condition, &properties, &state, &aux_data,
                        &status);
  for (i = 0; i < sizes.num_primary; ++i)
  {
    state.total_mobile.data[i] = totals->data[i];
  }
  chem.ReactionStepOperatorSplit(&engine, 1.0, &properties, &state, &aux_data,
                                 0, &status);
  chem.GetAuxiliaryOutput(&engine, &properties, &state, &aux_data, &aux_out,
                          &status);
  if (status.error == kAlquimiaNoError)
  {
    int k = FindName(&meta.primary_names, species);
    ref->pH = aux_out.pH;
    if (k >= 0)
    {
      ref->activity = aux_out.primary_free_ion_concentration.data[k] *
                      aux_out.primary_activity_coeff.data[k];
      ok = true;
    }
    else if ((k = FindName(&meta.aqueous_complex_names, species)) >= 0)
    {
      ref->activity = aux_out.secondary_free_ion_concentration.data[k] *
                      aux_out.secondary_activity_coeff.data[k];
      ok = true;
    }
  }
  else
  {
    fprintf(stderr, "  reference: %s\n", status.message);
  }
  chem.Shutdown(&engine, &status);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&properties);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaAuxiliaryOutputData(&aux_out);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
  return ok;
}

static bool Step(Run *run)
{
  run->interface.ReactionStepOperatorSplit(&run->engine, 1.0, &run->properties,
                                           &run->state, &run->aux_data, 0,
                                           &run->status);
  return run->status.error == kAlquimiaNoError;
}

static bool Close(double a, double b, double rtol)
{
  return fabs(a - b) <= rtol * fmax(fabs(a), fabs(b));
}

/* A toy sorption model: aqueous Ca = activity of the free Ca ion, computed
** with all Ca back in solution; the rest of the Ca inventory sorbs. */
static const char *kCaActivityModel =
    "{'schema_version':2,'model':'%s',"
    "'speciation':{'engine':'phreeqc','input_file':'%s',"
    "'speciate':'%s'},"
    "'inputs':[{'tensor':'input','tensor_element_index':0,"
    "'feature':'Ca_activity','source':'speciation','species':'Ca',"
    "'quantity':'activity'}],"
    "'outputs':[{'tensor':'output','tensor_element_index':0,"
    "'feature':'Ca_aq','alquimia_state':'total_mobile','component':'Ca',"
    "'conserve':'total_inventory'}]}";

/* Fills the speciate mode into kCaActivityModel (one %s left for paths). */
static void CaModel(char *json, size_t size, const char *speciate)
{
  snprintf(json, size, kCaActivityModel, "%s", "%s", speciate);
}

/* speciate total_inventory: the feature equals PhreeqcRM's activity for the
** cell's whole inventory, mass is conserved, and steps repeat exactly. */
static void TestS03StepTotalInventory(void)
{
  Run run;
  char json[2048];
  Reference ref;
  AlquimiaVectorDouble totals;
  double water_volume = 1000.0 * 0.25;
  double inventory;
  double first_mobile = 0.0;
  int i_ca;
  int i;
  int step;
  printf("S03 step with speciate total_inventory\n");
  CaModel(json, sizeof(json), "total_inventory");
  REQUIRE_RUN(Start(&run, json, "identity_double.onnx", "aqueous.pqi"));
  REQUIRE_RUN(Condition(&run, "initial_1"));
  i_ca = FindName(&run.meta_data.primary_names, "Ca");
  /* Start with half of the Ca sorbed, so the inventory differs from the
  ** dissolved total. */
  run.state.total_immobile.data[i_ca] =
      0.5 * water_volume * run.state.total_mobile.data[i_ca];
  inventory = water_volume * run.state.total_mobile.data[i_ca] +
              run.state.total_immobile.data[i_ca];

  /* Reference: PhreeqcRM with Ca = inventory / Vw, the others as they are. */
  AllocateAlquimiaVectorDouble(run.sizes.num_primary, &totals);
  for (i = 0; i < run.sizes.num_primary; ++i)
  {
    totals.data[i] = run.state.total_mobile.data[i];
  }
  totals.data[i_ca] = inventory / water_volume;
  REQUIRE_RUN(ReferenceSpeciation("initial_1", &totals, "Ca", &ref));

  for (step = 0; step < 3; ++step)
  {
    REQUIRE_RUN(Step(&run));
    if (step == 0)
    {
      first_mobile = run.state.total_mobile.data[i_ca];
      CHECK(Close(first_mobile, ref.activity, 1e-10));
      CHECK(first_mobile < inventory / water_volume);
    }
    /* Equal to round-off: T/Vw is recomputed from the new split, and
    ** PhreeqcRM starts from the cell's previous solution (2e-14 seen). */
    CHECK(Close(run.state.total_mobile.data[i_ca], first_mobile, 1e-12));
    CHECK(Close(water_volume * run.state.total_mobile.data[i_ca] +
                    run.state.total_immobile.data[i_ca],
                inventory, 1e-13));
  }
  FreeAlquimiaVectorDouble(&totals);
  End(&run);
}

/* speciate mobile: each step speciates only the dissolved Ca, so with this
** toy model the aqueous Ca keeps decreasing; step 2 equals PhreeqcRM's
** activity for the dissolved Ca left after step 1. */
static void TestS06StepMobile(void)
{
  Run run;
  char json[2048];
  Reference ref;
  AlquimiaVectorDouble totals;
  double water_volume = 1000.0 * 0.25;
  double inventory;
  double after_first;
  int i_ca;
  int i;
  printf("S06 step with speciate mobile\n");
  CaModel(json, sizeof(json), "mobile");
  REQUIRE_RUN(Start(&run, json, "identity_double.onnx", "aqueous.pqi"));
  REQUIRE_RUN(Condition(&run, "initial_1"));
  i_ca = FindName(&run.meta_data.primary_names, "Ca");
  inventory = water_volume * run.state.total_mobile.data[i_ca];
  REQUIRE_RUN(Step(&run));
  after_first = run.state.total_mobile.data[i_ca];

  AllocateAlquimiaVectorDouble(run.sizes.num_primary, &totals);
  for (i = 0; i < run.sizes.num_primary; ++i)
  {
    totals.data[i] = run.state.total_mobile.data[i];
  }
  REQUIRE_RUN(ReferenceSpeciation("initial_1", &totals, "Ca", &ref));
  REQUIRE_RUN(Step(&run));
  CHECK(Close(run.state.total_mobile.data[i_ca], ref.activity, 1e-10));
  CHECK(run.state.total_mobile.data[i_ca] < after_first);
  CHECK(Close(water_volume * run.state.total_mobile.data[i_ca] +
                  run.state.total_immobile.data[i_ca],
              inventory, 1e-13));
  FreeAlquimiaVectorDouble(&totals);
  End(&run);
}

/* pH and the log10 activity of an aqueous complex as features. The model
** sums them into a site density (no conservation involved). */
static void TestS07ComplexAndPH(void)
{
  Run run;
  Reference ref;
  const char *config =
      "{'schema_version':2,'model':'%s',"
      "'speciation':{'engine':'phreeqc','input_file':'%s',"
      "'speciate':'mobile'},"
      "'inputs':[{'tensor':'left','tensor_element_index':0,'feature':'pH',"
      "'source':'speciation','quantity':'pH'},"
      "{'tensor':'right','tensor_element_index':0,'feature':'CaHCO3',"
      "'source':'speciation','species':'CaHCO3+',"
      "'quantity':'log10_activity'}],"
      "'outputs':[{'tensor':'sum','tensor_element_index':0,"
      "'feature':'out','alquimia_state':'surface_site_density'}]}";
  printf("S07 pH and complex log10 activity\n");
  REQUIRE_RUN(Start(&run, config, "add_two_inputs.onnx", "aqueous.pqi"));
  REQUIRE_RUN(Condition(&run, "initial_2"));
  REQUIRE_RUN(ReferenceSpeciation("initial_2", &run.state.total_mobile,
                                  "CaHCO3+", &ref));
  REQUIRE_RUN(Step(&run));
  CHECK(Close(run.state.surface_site_density.data[0],
              ref.pH + log10(ref.activity), 1e-12));
  CHECK(fabs(ref.pH - 6.5) < 0.01);  /* SOLUTION 2 sets pH 6.5 */
  End(&run);
}

/* Setup errors: non-aqueous inputs, unknown names, conditions that would
** overwrite the engine's totals. */
static void TestS04SetupErrors(void)
{
  static const struct
  {
    const char *name;
    const char *config;
    const char *input;
    const char *expected;
  } cases[] = {
      {"exchanger in the input", NULL, "exchange.pqi",
       "must be aqueous-only, but its input defines 1 ion exchange sites"},
      {"mineral in the input", NULL, "equilibrium_phases.pqi",
       "must be aqueous-only, but its input defines 1 minerals"},
      {"missing input file", NULL, "missing.pqi", "setup failed"},
      {"unknown species",
       "{'schema_version':2,'model':'%s',"
       "'speciation':{'engine':'phreeqc','input_file':'%s',"
       "'speciate':'mobile'},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'x',"
       "'source':'speciation','species':'UO2++','quantity':'activity'}],"
       "'outputs':[{'tensor':'output','tensor_element_index':0,"
       "'feature':'y','alquimia_state':'porosity'}]}",
       "aqueous.pqi", "species 'UO2++' is not known"},
      {"unknown component",
       "{'schema_version':2,'model':'%s',"
       "'speciation':{'engine':'phreeqc','input_file':'%s',"
       "'speciate':'mobile'},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'x',"
       "'alquimia_state':'total_mobile','component':'U'}],"
       "'outputs':[{'tensor':'output','tensor_element_index':0,"
       "'feature':'y','alquimia_state':'porosity'}]}",
       "aqueous.pqi", "component 'U' is not a primary species"},
      {"index past the primaries",
       "{'schema_version':2,'model':'%s',"
       "'speciation':{'engine':'phreeqc','input_file':'%s',"
       "'speciate':'mobile'},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'x',"
       "'alquimia_state':'total_mobile','alquimia_state_index':99}],"
       "'outputs':[{'tensor':'output','tensor_element_index':0,"
       "'feature':'y','alquimia_state':'porosity'}]}",
       "aqueous.pqi", "past the"},
      {"condition sets an aqueous total",
       "{'schema_version':2,'model':'%s',"
       "'speciation':{'engine':'phreeqc','input_file':'%s',"
       "'speciate':'mobile'},"
       "'conditions':{'initial_1':{'x':{'total_mobile':1}}},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'x',"
       "'source':'derived','quantity':'total_inventory','component':'Ca'}],"
       "'outputs':[{'tensor':'output','tensor_element_index':0,"
       "'feature':'y','alquimia_state':'porosity'}]}",
       "aqueous.pqi", "speciation engine sets the aqueous totals"},
      {"condition sets a speciation feature",
       "{'schema_version':2,'model':'%s',"
       "'speciation':{'engine':'phreeqc','input_file':'%s',"
       "'speciate':'mobile'},"
       "'conditions':{'initial_1':{'x':1}},"
       "'inputs':[{'tensor':'input','tensor_element_index':0,'feature':'x',"
       "'source':'speciation','quantity':'pH'}],"
       "'outputs':[{'tensor':'output','tensor_element_index':0,"
       "'feature':'y','alquimia_state':'porosity'}]}",
       "aqueous.pqi", "is a speciation input"},
  };
  size_t i;
  printf("S04 setup errors\n");
  for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
  {
    Run run;
    bool ok = Start(&run,
                    cases[i].config != NULL ? cases[i].config : kActivityConfig,
                    cases[i].config != NULL ? "identity_double.onnx"
                                            : "add_two_inputs.onnx",
                    cases[i].input);
    if (ok || strstr(run.status.message, cases[i].expected) == NULL)
    {
      fprintf(stderr, "  FAILED %s: error %d '%s', expected '%s'.\n",
              cases[i].name, run.status.error, run.status.message,
              cases[i].expected);
      ++num_failures;
    }
    End(&run);
  }
}

/* Several engines in one process: each ONNX engine owns its own PhreeqcRM
** instance. */
static void TestS05TwoEngines(void)
{
  Run a;
  Run b;
  int i_ca;
  printf("S05 two ONNX engines with their own speciation engines\n");
  if (!Start(&a, kActivityConfig, "add_two_inputs.onnx", "aqueous.pqi") ||
      !Start(&b, kActivityConfig, "add_two_inputs.onnx", "aqueous.pqi"))
  {
    fprintf(stderr, "  FAILED setup: '%s' / '%s'\n", a.status.message,
            b.status.message);
    ++num_failures;
  }
  else
  {
    i_ca = FindName(&a.meta_data.primary_names, "Ca");
    CHECK(Condition(&a, "initial_1") && Condition(&b, "initial_2"));
    CHECK(fabs(a.state.total_mobile.data[i_ca] - 1.0e-3) < 5e-6);
    CHECK(fabs(b.state.total_mobile.data[i_ca] - 2.0e-3) < 1e-5);
  }
  End(&a);
  End(&b);
}

int main(void)
{
  setvbuf(stdout, NULL, _IONBF, 0);
  TestS01SetupAndMetadata();
  TestS02ConditionForwarding();
  TestS03StepTotalInventory();
  TestS04SetupErrors();
  TestS05TwoEngines();
  TestS06StepMobile();
  TestS07ComplexAndPH();
  if (num_failures != 0)
  {
    fprintf(stderr, "%d failure(s).\n", num_failures);
    return EXIT_FAILURE;
  }
  printf("All ONNX speciation tests passed.\n");
  return EXIT_SUCCESS;
}
