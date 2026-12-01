/* -*-  mode: c++; c-default-style: "google"; indent-tabs-mode: nil -*- */

/* dup, dup2, fileno (stderr capture) under -std=c99 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "alquimia/alquimia_constants.h"
#include "alquimia/alquimia_containers.h"
#include "alquimia/alquimia_interface.h"
#include "alquimia/alquimia_memory.h"
#include "alquimia/alquimia_util.h"

static bool WriteTextFile(const char* path, const char* contents) {
  FILE* fp = fopen(path, "wb");
  if (fp == NULL) return false;
  size_t len = strlen(contents);
  size_t nwritten = fwrite(contents, 1, len, fp);
  fclose(fp);
  return (nwritten == len);
}

static int FindMetadataIndex(const AlquimiaVectorString* vec, const char* name) {
  for (int i = 0; i < vec->size; ++i) {
    if (vec->data[i] != NULL && strcmp(vec->data[i], name) == 0) {
      return i;
    }
  }
  return -1;
}

static const char* kTestDatabase =
    "SOLUTION_MASTER_SPECIES\n"
    "H       H+      -1.0  H       1.008\n"
    "H(0)    H2      0.0   H\n"
    "H(1)    H+      -1.0  H\n"
    "E       e-      0.0   0.0     0.0\n"
    "O       H2O     0.0   O       16.00\n"
    "O(0)    O2      0.0   O\n"
    "O(-2)   H2O     0.0   0.0\n"
    "C       CO3-2   2.0   HCO3    12.011\n"
    "Ca      Ca+2    0.0   Ca      40.08\n"
    "Na      Na+     0.0   Na      22.99\n"
    "Cl      Cl-     0.0   Cl      35.453\n"
    "A       A       0.0   A       10.0\n"
    "B       B       0.0   B       10.0\n"
    "\n"
    "SOLUTION_SPECIES\n"
    "H+ = H+\n"
    "  -gamma 9.0 0.0\n"
    "e- = e-\n"
    "H2O = H2O\n"
    "H2O = OH- + H+\n"
    "  -log_k -13.9951\n"
    "  -gamma 3.5 0.041\n"
    "2H2O = O2 + 4H+ + 4e-\n"
    "  -log_k -86.08\n"
    "2H+ + 2e- = H2\n"
    "  -log_k -3.15\n"
    "CO3-2 = CO3-2\n"
    "  -gamma 4.5 0.041\n"
    "CO3-2 + H+ = HCO3-\n"
    "  -log_k 10.3288\n"
    "  -gamma 4.0 0.041\n"
    "CO3-2 + 2H+ = CO2 + H2O\n"
    "  -log_k 16.6735\n"
    "Ca+2 = Ca+2\n"
    "  -gamma 6.0 0.041\n"
    "Ca+2 + H2O = CaOH+ + H+\n"
    "  -log_k -12.85\n"
    "  -gamma 4.0 0.041\n"
    "Ca+2 + CO3-2 + H+ = CaHCO3+\n"
    "  -log_k 11.3755\n"
    "  -gamma 4.0 0.041\n"
    "Ca+2 + CO3-2 = CaCO3\n"
    "  -log_k 3.3271\n"
    "Na+ = Na+\n"
    "  -gamma 4.0 0.041\n"
    "Cl- = Cl-\n"
    "  -gamma 3.0 0.041\n"
    "A = A\n"
    "B = B\n"
    "\n"
    "PHASES\n"
    "Calcite\n"
    "  CaCO3 = Ca+2 + CO3-2\n"
    "  -log_k -8.4801\n"
    "  -vm 36.934\n"
    "Halite\n"
    "  NaCl = Na+ + Cl-\n"
    "  -log_k 1.5855\n"
    "  -vm 27.015\n"
    "CO2(g)\n"
    "  CO2 = CO2\n"
    "  -log_k -1.468\n"
    "\n"
    "EXCHANGE_MASTER_SPECIES\n"
    "  X  X-\n"
    "EXCHANGE_SPECIES\n"
    "  X- = X-\n"
    "    -log_k 0.0\n"
    "  Na+ + X- = NaX\n"
    "    -log_k 0.0\n"
    "  Ca+2 + 2X- = CaX2\n"
    "    -log_k 0.8\n"
    "\n"
    "SURFACE_MASTER_SPECIES\n"
    "  Hfo_w  Hfo_wOH\n"
    "  Hfo_s  Hfo_sOH\n"
    "SURFACE_SPECIES\n"
    "  Hfo_wOH = Hfo_wOH\n"
    "    -log_k 0.0\n"
    "  Hfo_wOH + H+ = Hfo_wOH2+\n"
    "    -log_k 7.29\n"
    "  Hfo_wOH = Hfo_wO- + H+\n"
    "    -log_k -8.93\n"
    "  Hfo_wOH + Ca+2 = Hfo_wOHCa+2\n"
    "    -log_k 1.97\n"
    "  Hfo_sOH = Hfo_sOH\n"
    "    -log_k 0.0\n"
    "  Hfo_sOH + H+ = Hfo_sOH2+\n"
    "    -log_k 7.29\n"
    "  Hfo_sOH = Hfo_sO- + H+\n"
    "    -log_k -8.93\n"
    "  Hfo_sOH + Ca+2 = Hfo_sOCa+ + H+\n"
    "    -log_k -5.85\n"
    "END\n";

/* 1. Test Setup/Metadata/Database Master-Species/Unified Minerals/Unique Sites/Shutdown */
static void test_LifecycleAndMasterSpeciesMapping(void) {
  printf("  Running test_LifecycleAndMasterSpeciesMapping...\n");
  ALQUIMIA_ASSERT(WriteTextFile("ut_phreeqc_db.dat", kTestDatabase));

  /* Separate database where C master species is HCO3- (verifying database-driven
   * SOLUTION_MASTER_SPECIES lookup without any hardcoded C mapping). */
  const char* hco3_db =
      "SOLUTION_MASTER_SPECIES\n"
      "H       H+      -1.0  H       1.008\n"
      "H(0)    H2      0.0   H\n"
      "H(1)    H+      -1.0  H\n"
      "E       e-      0.0   0.0     0.0\n"
      "O       H2O     0.0   O       16.00\n"
      "O(0)    O2      0.0   O\n"
      "O(-2)   H2O     0.0   0.0\n"
      "C       HCO3-   1.0   HCO3    12.011\n"
      "Ca      Ca+2    0.0   Ca      40.08\n"
      "Na      Na+     0.0   Na      22.99\n"
      "Cl      Cl-     0.0   Cl      35.453\n"
      "A       A       0.0   A       10.0\n"
      "B       B       0.0   B       10.0\n"
      "SOLUTION_SPECIES\n"
      "H+ = H+\n"
      "  -gamma 9.0 0.0\n"
      "e- = e-\n"
      "H2O = H2O\n"
      "H2O = OH- + H+\n"
      "  -log_k -13.9951\n"
      "  -gamma 3.5 0.041\n"
      "2H2O = O2 + 4H+ + 4e-\n"
      "  -log_k -86.08\n"
      "2H+ + 2e- = H2\n"
      "  -log_k -3.15\n"
      "HCO3- = HCO3-\n"
      "  -gamma 4.0 0.041\n"
      "HCO3- = CO3-2 + H+\n"
      "  -log_k -10.3288\n"
      "  -gamma 4.5 0.041\n"
      "HCO3- + H+ = CO2 + H2O\n"
      "  -log_k 6.3447\n"
      "Ca+2 = Ca+2\n"
      "  -gamma 6.0 0.041\n"
      "Ca+2 + H2O = CaOH+ + H+\n"
      "  -log_k -12.85\n"
      "  -gamma 4.0 0.041\n"
      "Ca+2 + HCO3- = CaHCO3+\n"
      "  -log_k 1.0467\n"
      "  -gamma 4.0 0.041\n"
      "Ca+2 + HCO3- = CaCO3 + H+\n"
      "  -log_k -7.0017\n"
      "Na+ = Na+\n"
      "  -gamma 4.0 0.041\n"
      "Cl- = Cl-\n"
      "  -gamma 3.0 0.041\n"
      "A = A\n"
      "B = B\n"
      "PHASES\n"
      "Calcite\n"
      "  CaCO3 + H+ = Ca+2 + HCO3-\n"
      "  -log_k 1.8487\n"
      "  -vm 36.934\n"
      "Halite\n"
      "  NaCl = Na+ + Cl-\n"
      "  -log_k 1.5855\n"
      "  -vm 27.015\n"
      "EXCHANGE_MASTER_SPECIES\n"
      "  X  X-\n"
      "EXCHANGE_SPECIES\n"
      "  X- = X-\n"
      "    -log_k 0.0\n"
      "  Na+ + X- = NaX\n"
      "    -log_k 0.0\n"
      "  Ca+2 + 2X- = CaX2\n"
      "    -log_k 0.8\n"
      "SURFACE_MASTER_SPECIES\n"
      "  Hfo_w  Hfo_wOH\n"
      "  Hfo_s  Hfo_sOH\n"
      "SURFACE_SPECIES\n"
      "  Hfo_wOH = Hfo_wOH\n"
      "    -log_k 0.0\n"
      "  Hfo_wOH + H+ = Hfo_wOH2+\n"
      "    -log_k 7.29\n"
      "  Hfo_wOH = Hfo_wO- + H+\n"
      "    -log_k -8.93\n"
      "  Hfo_wOH + Ca+2 = Hfo_wOHCa+2\n"
      "    -log_k 4.97\n"
      "  Hfo_sOH = Hfo_sOH\n"
      "    -log_k 0.0\n"
      "  Hfo_sOH + H+ = Hfo_sOH2+\n"
      "    -log_k 7.29\n"
      "  Hfo_sOH = Hfo_sO- + H+\n"
      "    -log_k -8.93\n"
      "  Hfo_sOH + Ca+2 = Hfo_sOCa+ + H+\n"
      "    -log_k -5.85\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_phreeqc_hco3_db.dat", hco3_db));

  const char* pqi =
      "DATABASE ut_phreeqc_hco3_db.dat\n"
      "RATES\n"
      "  Calcite\n"
      "  -start\n"
      "  10 rate = 1.0e-8 * (1.0 - 10^SI(\"Calcite\"))\n"
      "  20 moles = rate * TIME\n"
      "  30 IF (moles > m) THEN moles = m\n"
      "  40 SAVE moles\n"
      "  -end\n"
      "  Decay_A\n"
      "  -start\n"
      "  10 rate = 1.0e-4 * TOT(\"A\") * TOT(\"water\")\n"
      "  20 SAVE rate * TIME\n"
      "  -end\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 8.0\n"
      "  Ca 1.0e-4\n"
      "  C  2.0e-3\n"
      "  Na 3.0e-3\n"
      "  Cl 1.2e-3 charge\n"
      "  A  1.0e-4\n"
      "  B  0.0\n"
      "EQUILIBRIUM_PHASES 1\n"
      "  Halite 0.0 0.0\n"
      "KINETICS 1\n"
      "  Calcite\n"
      "    -m0 1.0\n"
      "    -m  1.0\n"
      "  Decay_A\n"
      "    -formula A -1.0 B 1.0\n"
      "    -m0 1.0\n"
      "    -m  1.0\n"
      "EXCHANGE 1\n"
      "  X 0.01\n"
      "  -equilibrate 1\n"
      "SURFACE 1\n"
      "  Hfo_wOH 2.0e-3 600.0 1.0\n"
      "  Hfo_sOH 5.0e-4\n"
      "  -no_edl\n"
      "  -equilibrate 1\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_lifecycle.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("Phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_lifecycle.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(engine_state != NULL);

  /* Verify functionality flags and container sizes */
  ALQUIMIA_ASSERT(func.thread_safe == false);
  ALQUIMIA_ASSERT(func.operator_splitting == true);
  ALQUIMIA_ASSERT(func.global_implicit == false);
  ALQUIMIA_ASSERT(func.temperature_dependent == true);
  ALQUIMIA_ASSERT(func.pressure_dependent == true);
  ALQUIMIA_ASSERT(sizes.num_minerals == 2);          /* Halite (eq) + Calcite (kin) */
  ALQUIMIA_ASSERT(sizes.num_aqueous_kinetics == 1);  /* Decay_A only */
  ALQUIMIA_ASSERT(sizes.num_surface_sites == 2);     /* Deduplicated: Hfo_w, Hfo_s */
  ALQUIMIA_ASSERT(sizes.num_ion_exchange_sites == 1);/* Deduplicated: X */
  ALQUIMIA_ASSERT(sizes.num_sorbed == sizes.num_primary);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  chem.GetProblemMetaData(&engine_state, &meta, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.mineral_names, "Halite") >= 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.mineral_names, "Calcite") >= 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.aqueous_kinetic_names, "Decay_A") == 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.surface_site_names, "Hfo_w") >= 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.surface_site_names, "Hfo_s") >= 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.ion_exchange_names, "X") == 0);

  int idx_charge = FindMetadataIndex(&meta.primary_names, "Charge");
  int idx_h = FindMetadataIndex(&meta.primary_names, "H");
  int idx_o = FindMetadataIndex(&meta.primary_names, "O");
  int idx_c = FindMetadataIndex(&meta.primary_names, "C");
  int idx_ca = FindMetadataIndex(&meta.primary_names, "Ca");
  ALQUIMIA_ASSERT(idx_charge >= 0 && meta.positivity.data[idx_charge] == 0);
  ALQUIMIA_ASSERT(idx_h >= 0 && meta.positivity.data[idx_h] == 0);
  ALQUIMIA_ASSERT(idx_o >= 0 && meta.positivity.data[idx_o] == 0);
  ALQUIMIA_ASSERT(idx_c >= 0 && meta.positivity.data[idx_c] == 1);
  ALQUIMIA_ASSERT(idx_ca >= 0 && meta.positivity.data[idx_ca] == 1);

  /* Run ProcessCondition + 1 ReactionStep and verify C master species is HCO3- (not CO3-2) */
  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaAuxiliaryOutputData aux_out;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &aux_out);
  AllocateAlquimiaGeochemicalCondition(strlen("initial_1"), 0, 0, &cond);
  strcpy(cond.name, "initial_1");

  props.volume = 1.0;
  props.saturation = 1.0;
  state.water_density = 1000.0;
  state.porosity = 0.5;
  state.temperature = 25.0;
  state.aqueous_pressure = 101325.0;

  chem.ProcessCondition(&engine_state, &cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(status.message[0] == '\0'); /* Setup's "Success." is not left behind */

  chem.ReactionStepOperatorSplit(&engine_state, 10.0, &props, &state, &aux_data, 0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(status.message[0] == '\0');
  ALQUIMIA_ASSERT(status.converged == true);

  chem.GetAuxiliaryOutput(&engine_state, &props, &state, &aux_data, &aux_out, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* At pH ~ 8 with C_tot = 2e-3 M, HCO3- (~1.9e-3 m) >> CO3-2 (~1e-5 m) */
  ALQUIMIA_ASSERT(aux_out.primary_free_ion_concentration.data[idx_c] > 1.0e-3);
  ALQUIMIA_ASSERT(aux_out.primary_activity_coeff.data[idx_ca] > 0.5 &&
                  aux_out.primary_activity_coeff.data[idx_ca] <= 1.0);
  ALQUIMIA_ASSERT(aux_out.aqueous_kinetic_rate.data[0] > 0.0);

  chem.Shutdown(&engine_state, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(engine_state == NULL);

  /* Idempotent second Shutdown call on NULL engine_state */
  chem.Shutdown(&engine_state, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryOutputData(&aux_out);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
}

/* 2. Test cold-start GetAuxiliaryOutput at t=0 and porosity/volume scaling */
static void test_ColdStartAndPorosityScaling(void) {
  printf("  Running test_ColdStartAndPorosityScaling...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 8.0 charge\n"
      "  Ca 5.0e-4\n"
      "  C  1.0e-3\n"
      "EQUILIBRIUM_PHASES 1\n"
      "  Calcite 0.0 1.0\n"
      "EXCHANGE 1\n"
      "  X 0.02\n"
      "  -equilibrate 1\n"
      "SURFACE 1\n"
      "  Hfo_wOH 0.003 600.0 1.0\n"
      "  -no_edl\n"
      "  -equilibrate 1\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_coldstart.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_coldstart.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProperties props;
  AlquimiaState state_a, state_b;
  AlquimiaAuxiliaryData aux_a, aux_b;
  AlquimiaAuxiliaryOutputData out_a, out_b;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state_a);
  AllocateAlquimiaState(&sizes, &state_b);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_a);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_b);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &out_a);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &out_b);
  AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
  strcpy(cond.name, "1");

  props.volume = 1.0;
  props.saturation = 1.0;

  /* Condition at porosity = 0.25 */
  state_a.water_density = 1000.0;
  state_a.porosity = 0.25;
  state_a.temperature = 25.0;
  state_a.aqueous_pressure = 101325.0;
  chem.ProcessCondition(&engine_state, &cond, &props, &state_a, &aux_a, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Call GetAuxiliaryOutput BEFORE any ReactionStepOperatorSplit (cold-start t=0) */
  chem.GetAuxiliaryOutput(&engine_state, &props, &state_a, &aux_a, &out_a, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(out_a.pH > 7.0 && out_a.pH < 10.5);
  ALQUIMIA_ASSERT(fabs(out_a.mineral_saturation_index.data[0]) < 1.0e-6);
  ALQUIMIA_ASSERT(fabs(state_a.cation_exchange_capacity.data[0] - 20.0) < 1.0e-6);
  ALQUIMIA_ASSERT(fabs(state_a.surface_site_density.data[0] - 3.0) < 1.0e-6);

  /* Condition at porosity = 0.50: equilibrium pH and SI must match porosity = 0.25 */
  state_b.water_density = 1000.0;
  state_b.porosity = 0.50;
  state_b.temperature = 25.0;
  state_b.aqueous_pressure = 101325.0;
  chem.ProcessCondition(&engine_state, &cond, &props, &state_b, &aux_b, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  chem.GetAuxiliaryOutput(&engine_state, &props, &state_b, &aux_b, &out_b, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(fabs(out_a.pH - out_b.pH) < 0.05);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryOutputData(&out_b);
  FreeAlquimiaAuxiliaryOutputData(&out_a);
  FreeAlquimiaAuxiliaryData(&aux_b);
  FreeAlquimiaAuxiliaryData(&aux_a);
  FreeAlquimiaState(&state_b);
  FreeAlquimiaState(&state_a);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaEngineStatus(&status);
}

/* 2b. Test that a master species defined in an INCLUDE$ file is found as primary */
static void test_MasterSpeciesFromIncludeFile(void) {
  printf("  Running test_MasterSpeciesFromIncludeFile...\n");
  const char* include_dat =
      "SOLUTION_MASTER_SPECIES\n"
      "Tr      Tr+     0.0   Tr      1.0\n"
      "SOLUTION_SPECIES\n"
      "Tr+ = Tr+\n"
      "Tr+ + Cl- = TrCl\n"
      "  -log_k 0.5\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_include_tr.dat", include_dat));
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "INCLUDE$ ut_include_tr.dat\n"
      "SOLUTION 1\n"
      "  units mol/L\n"
      "  pH 7.0\n"
      "  Na 1.0e-3\n"
      "  Tr 1.0e-4\n"
      "  Cl 1.1e-3 charge\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_include.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_include.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  chem.GetProblemMetaData(&engine_state, &meta, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  int idx_tr = FindMetadataIndex(&meta.primary_names, "Tr");
  ALQUIMIA_ASSERT(idx_tr >= 0);

  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaAuxiliaryOutputData aux_out;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &aux_out);
  AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
  strcpy(cond.name, "1");

  props.volume = 1.0;
  props.saturation = 1.0;
  state.water_density = 1000.0;
  state.porosity = 0.5;
  state.temperature = 25.0;
  state.aqueous_pressure = 101325.0;
  chem.ProcessCondition(&engine_state, &cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  chem.GetAuxiliaryOutput(&engine_state, &props, &state, &aux_data, &aux_out, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Tr+ is the primary species of Tr: most of the 1e-4 M stays as the free ion */
  double tr_free = aux_out.primary_free_ion_concentration.data[idx_tr];
  ALQUIMIA_ASSERT(tr_free > 5.0e-5 && tr_free < 1.0e-4);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryOutputData(&aux_out);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
}

/* 3. Test multi-cell isolation, natural_id = 0 vs condition 0, and out-of-order AuxOutput */
static void test_MultiCellIsolationAndNaturalIdZero(void) {
  printf("  Running test_MultiCellIsolationAndNaturalIdZero...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "RATES\n"
      "  Calcite\n"
      "  -start\n"
      "  10 rate = 1.0e-6 * (1.0 - 10^SI(\"Calcite\"))\n"
      "  20 SAVE rate * TIME\n"
      "  -end\n"
      "SOLUTION 0\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 5.0\n"
      "  C  1.0e-3\n"
      "  Ca 1.0e-6\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "KINETICS 0\n"
      "  Calcite\n"
      "    -m0 2.0\n"
      "    -m  2.0\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 9.5\n"
      "  C  2.0e-3\n"
      "  Ca 2.0e-3\n"
      "  Na 1.0e-3\n"
      "  Cl 3.0e-3 charge\n"
      "KINETICS 1\n"
      "  Calcite\n"
      "    -m0 0.5\n"
      "    -m  0.5\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_multicell.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_multicell.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProperties props;
  AlquimiaState state0, state1;
  AlquimiaAuxiliaryData aux0, aux1;
  AlquimiaAuxiliaryOutputData out0, out1;
  AlquimiaGeochemicalCondition cond0, cond1;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state0);
  AllocateAlquimiaState(&sizes, &state1);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux0);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux1);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &out0);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &out1);
  AllocateAlquimiaGeochemicalCondition(strlen("cond_0"), 0, 0, &cond0);
  AllocateAlquimiaGeochemicalCondition(strlen("cond_1"), 0, 0, &cond1);
  strcpy(cond0.name, "cond_0");
  strcpy(cond1.name, "cond_1");

  props.volume = 1.0;
  props.saturation = 1.0;
  state0.water_density = state1.water_density = 1000.0;
  state0.porosity = state1.porosity = 0.5;
  state0.temperature = state1.temperature = 25.0;
  state0.aqueous_pressure = state1.aqueous_pressure = 101325.0;

  chem.ProcessCondition(&engine_state, &cond0, &props, &state0, &aux0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(aux0.aux_ints.data[0] == -1); /* condition 0 -> state_index -1 */

  chem.ProcessCondition(&engine_state, &cond1, &props, &state1, &aux1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(aux1.aux_ints.data[0] == -2); /* condition 1 -> state_index -2 */

  /* Advance cell 0 (undersaturated, dissolves) then cell 1 (supersaturated, precipitates) */
  chem.ReactionStepOperatorSplit(&engine_state, 10.0, &props, &state0, &aux0, 0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  chem.ReactionStepOperatorSplit(&engine_state, 10.0, &props, &state1, &aux1, 1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Query GetAuxiliaryOutput in reverse order (cell 0 AFTER cell 1 ran!) */
  chem.GetAuxiliaryOutput(&engine_state, &props, &state0, &aux0, &out0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  chem.GetAuxiliaryOutput(&engine_state, &props, &state1, &aux1, &out1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Cell 0 must remain acidic & dissolving; Cell 1 must remain alkaline & precipitating */
  ALQUIMIA_ASSERT(out0.pH < 6.5);
  ALQUIMIA_ASSERT(out1.pH > 8.5);
  ALQUIMIA_ASSERT(out0.mineral_saturation_index.data[0] < 0.0);
  ALQUIMIA_ASSERT(out1.mineral_saturation_index.data[0] > 0.0);
  ALQUIMIA_ASSERT(out0.mineral_reaction_rate.data[0] < 0.0);
  ALQUIMIA_ASSERT(out1.mineral_reaction_rate.data[0] > 0.0);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond1);
  FreeAlquimiaGeochemicalCondition(&cond0);
  FreeAlquimiaAuxiliaryOutputData(&out1);
  FreeAlquimiaAuxiliaryOutputData(&out0);
  FreeAlquimiaAuxiliaryData(&aux1);
  FreeAlquimiaAuxiliaryData(&aux0);
  FreeAlquimiaState(&state1);
  FreeAlquimiaState(&state0);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaEngineStatus(&status);
}

/* 3b. Test that TOTAL_TIME in RATES is cumulative per cell across reaction steps.
 * (Under PhreeqcRM, SIM_TIME is the time within the current step.) A source of
 * tracer A at rate k * (TOTAL_TIME + 10) with dt = 10 adds between k*100 (rate at
 * step start) and k*150 (exact integral) in step 1, and between k*300 and k*350 in
 * step 3, so the ratio is 7/3..3. A clock reset every step gives ratio 1, and one
 * engine-wide clock would make the second cell's first step differ from the first's. */
static void test_TotalTimeIsCumulativePerCell(void) {
  printf("  Running test_TotalTimeIsCumulativePerCell...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "RATES\n"
      "  Source\n"
      "  -start\n"
      "  10 SAVE 1.0e-9 * (TOTAL_TIME + 10.0) * TIME\n"
      "  -end\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 7.0\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "  A  1.0e-10\n"
      "KINETICS 1\n"
      "  Source\n"
      "    -formula A 1.0\n"
      "    -m0 1.0\n"
      "    -m  1.0\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_simtime.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_simtime.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  chem.GetProblemMetaData(&engine_state, &meta, &status);
  int idx_a = FindMetadataIndex(&meta.primary_names, "A");
  ALQUIMIA_ASSERT(idx_a >= 0);

  AlquimiaProperties props;
  AlquimiaState state0, state1;
  AlquimiaAuxiliaryData aux0, aux1;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state0);
  AllocateAlquimiaState(&sizes, &state1);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux0);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux1);
  AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
  strcpy(cond.name, "1");

  props.volume = 1.0;
  props.saturation = 1.0;
  state0.water_density = state1.water_density = 1000.0;
  state0.porosity = state1.porosity = 1.0;
  state0.temperature = state1.temperature = 25.0;
  state0.aqueous_pressure = state1.aqueous_pressure = 101325.0;

  chem.ProcessCondition(&engine_state, &cond, &props, &state0, &aux0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Cell 0 steps 0-10 and 10-20; then cell 1 starts its own clock at 0. */
  const double dt = 10.0;
  double a_prev = state0.total_mobile.data[idx_a];
  chem.ReactionStepOperatorSplit(&engine_state, dt, &props, &state0, &aux0, 0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  double added_step1 = state0.total_mobile.data[idx_a] - a_prev;
  chem.ReactionStepOperatorSplit(&engine_state, dt, &props, &state0, &aux0, 0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  chem.ProcessCondition(&engine_state, &cond, &props, &state1, &aux1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  a_prev = state1.total_mobile.data[idx_a];
  chem.ReactionStepOperatorSplit(&engine_state, dt, &props, &state1, &aux1, 1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  double added_cell1_step1 = state1.total_mobile.data[idx_a] - a_prev;

  /* Cell 0, third step (20-30) */
  a_prev = state0.total_mobile.data[idx_a];
  chem.ReactionStepOperatorSplit(&engine_state, dt, &props, &state0, &aux0, 0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  double added_step3 = state0.total_mobile.data[idx_a] - a_prev;

  ALQUIMIA_ASSERT(added_step1 > 0.0);
  ALQUIMIA_ASSERT(added_step3 / added_step1 > 2.0);
  ALQUIMIA_ASSERT(fabs(added_cell1_step1 / added_step1 - 1.0) < 1.0e-3);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryData(&aux1);
  FreeAlquimiaAuxiliaryData(&aux0);
  FreeAlquimiaState(&state1);
  FreeAlquimiaState(&state0);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
}

/* 4. Test strict Ca + C mass balance across aqueous + sorbed + kinetic mineral */
static void test_MassBalanceAndUnifiedMinerals(void) {
  printf("  Running test_MassBalanceAndUnifiedMinerals...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "RATES\n"
      "  Calcite\n"
      "  -start\n"
      "  10 rate = 5.0e-7 * (1.0 - 10^SI(\"Calcite\"))\n"
      "  20 SAVE rate * TIME\n"
      "  -end\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 7.5\n"
      "  Ca 1.0e-5\n"
      "  C  1.0e-4\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "KINETICS 1\n"
      "  Calcite\n"
      "    -m0 1.0\n"
      "    -m  1.0\n"
      "EXCHANGE 1\n"
      "  X 0.005\n"
      "  -equilibrate 1\n"
      "SURFACE 1\n"
      "  Hfo_wOH 0.001 600.0 1.0\n"
      "  -no_edl\n"
      "  -equilibrate 1\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_massbal.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_massbal.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  chem.GetProblemMetaData(&engine_state, &meta, &status);
  int idx_ca = FindMetadataIndex(&meta.primary_names, "Ca");
  int idx_c = FindMetadataIndex(&meta.primary_names, "C");
  ALQUIMIA_ASSERT(idx_ca >= 0 && idx_c >= 0);

  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
  strcpy(cond.name, "1");

  const double phi = 0.4;
  const double vm_calcite_m3_mol = 36.934e-6;
  props.volume = 1.0;
  props.saturation = 1.0;
  state.water_density = 1000.0;
  state.porosity = phi;
  state.temperature = 25.0;
  state.aqueous_pressure = 101325.0;

  chem.ProcessCondition(&engine_state, &cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Total bulk Ca & C [mol / m^3 bulk] = 1000 * phi * C_aq + C_immob + VF / V_m */
  double ca_init = 1000.0 * phi * state.total_mobile.data[idx_ca] +
                   state.total_immobile.data[idx_ca] +
                   state.mineral_volume_fraction.data[0] / vm_calcite_m3_mol;
  double c_init = 1000.0 * phi * state.total_mobile.data[idx_c] +
                  state.total_immobile.data[idx_c] +
                  state.mineral_volume_fraction.data[0] / vm_calcite_m3_mol;

  for (int step = 0; step < 5; ++step) {
    chem.ReactionStepOperatorSplit(&engine_state, 20.0, &props, &state, &aux_data, 0, &status);
    ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  }

  double ca_final = 1000.0 * phi * state.total_mobile.data[idx_ca] +
                    state.total_immobile.data[idx_ca] +
                    state.mineral_volume_fraction.data[0] / vm_calcite_m3_mol;
  double c_final = 1000.0 * phi * state.total_mobile.data[idx_c] +
                   state.total_immobile.data[idx_c] +
                   state.mineral_volume_fraction.data[0] / vm_calcite_m3_mol;

  ALQUIMIA_ASSERT(fabs(ca_final - ca_init) / ca_init < 1.0e-8);
  ALQUIMIA_ASSERT(fabs(c_final - c_init) / c_init < 1.0e-8);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
}

/* 5. Test GAS_PHASE concentration [mol/L gas] and partial pressure [bar] */
static void test_GasPhaseReadout(void) {
  printf("  Running test_GasPhaseReadout...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "SOLUTION 1\n"
      "  temp 25.0\n"
      "  units mol/L\n"
      "  pH 6.0 charge\n"
      "  C  1.0e-3\n"
      "GAS_PHASE 1\n"
      "  -fixed_volume\n"
      "  -volume 1.0\n"
      "  -temperature 25.0\n"
      "  CO2(g) 0.1\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_gas.pqi", pqi));

  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup("ut_gas.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(sizes.num_gases == 1);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&sizes, &meta);
  chem.GetProblemMetaData(&engine_state, &meta, &status);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.gas_names, "CO2(g)") == 0);

  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaAuxiliaryOutputData aux_out;
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaAuxiliaryOutputData(&sizes, &aux_out);
  AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
  strcpy(cond.name, "1");

  props.volume = 1.0;
  props.saturation = 0.8;
  state.water_density = 1000.0;
  state.porosity = 0.5;
  state.temperature = 25.0;
  state.aqueous_pressure = 101325.0;

  chem.ProcessCondition(&engine_state, &cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  chem.GetAuxiliaryOutput(&engine_state, &props, &state, &aux_data, &aux_out, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  ALQUIMIA_ASSERT(state.gas_concentration.data[0] > 1.0e-3);
  ALQUIMIA_ASSERT(aux_out.gas_partial_pressure.data[0] > 0.05 &&
                  aux_out.gas_partial_pressure.data[0] < 0.15);

  chem.Shutdown(&engine_state, &status);
  FreeAlquimiaGeochemicalCondition(&cond);
  FreeAlquimiaAuxiliaryOutputData(&aux_out);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaProblemMetaData(&meta);
  FreeAlquimiaEngineStatus(&status);
}

/* 6. Test error paths (missing file, dynamic constraints, negative natural_id, NULL engine) */
static void test_ErrorHandling(void) {
  printf("  Running test_ErrorHandling...\n");
  AlquimiaInterface chem;
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  CreateAlquimiaInterface("phreeqc", &chem, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;

  /* Missing input file */
  chem.Setup("nonexistent_file_xyz.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);
  ALQUIMIA_ASSERT(engine_state == NULL);

  /* No DATABASE line, and no SOLUTION_MASTER_SPECIES to serve as one */
  ALQUIMIA_ASSERT(WriteTextFile("ut_nodb.pqi", "SOLUTION 1\n  pH 7\nEND\n"));
  chem.Setup("ut_nodb.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);
  ALQUIMIA_ASSERT(strstr(status.message, "no DATABASE line") != NULL);
  ALQUIMIA_ASSERT(engine_state == NULL);

  /* DATABASE that does not exist */
  ALQUIMIA_ASSERT(WriteTextFile("ut_baddb.pqi", "DATABASE no_such_db.dat\nSOLUTION 1\nEND\n"));
  chem.Setup("ut_baddb.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);
  ALQUIMIA_ASSERT(strstr(status.message, "no_such_db.dat' not found") != NULL);
  ALQUIMIA_ASSERT(engine_state == NULL);

  /* NULL engine_state guard */
  chem.GetProblemMetaData(&engine_state, NULL, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaErrorEngineIntegrity);

  /* Valid setup for runtime error checks */
  chem.Setup("ut_coldstart.pqi", true, &engine_state, &sizes, &func, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
  AlquimiaGeochemicalCondition dyn_cond;
  AllocateAlquimiaProperties(&sizes, &props);
  AllocateAlquimiaState(&sizes, &state);
  AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
  AllocateAlquimiaGeochemicalCondition(strlen("dyn"), 1, 0, &dyn_cond);
  strcpy(dyn_cond.name, "dyn");

  /* Dynamic aqueous_constraints must return kAlquimiaErrorUnsupportedFunctionality */
  chem.ProcessCondition(&engine_state, &dyn_cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaErrorUnsupportedFunctionality);

  /* Negative natural_id must be rejected */
  chem.ReactionStepOperatorSplit(&engine_state, 1.0, &props, &state, &aux_data, -1, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaErrorEngineIntegrity);
  ALQUIMIA_ASSERT(status.converged == false);

  /* Nonexistent condition index (e.g. SOLUTION 99) must fail cleanly */
  AlquimiaGeochemicalCondition missing_cond;
  AllocateAlquimiaGeochemicalCondition(strlen("cond_99"), 0, 0, &missing_cond);
  strcpy(missing_cond.name, "cond_99");
  chem.ProcessCondition(&engine_state, &missing_cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);

  /* A condition name without a trailing number must not default to condition 1 */
  AlquimiaGeochemicalCondition unnumbered_cond;
  AllocateAlquimiaGeochemicalCondition(strlen("initial"), 0, 0, &unnumbered_cond);
  strcpy(unnumbered_cond.name, "initial");
  chem.ProcessCondition(&engine_state, &unnumbered_cond, &props, &state, &aux_data, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaErrorUnknownConstraintName);
  FreeAlquimiaGeochemicalCondition(&unnumbered_cond);

  chem.Shutdown(&engine_state, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  FreeAlquimiaGeochemicalCondition(&missing_cond);
  FreeAlquimiaGeochemicalCondition(&dyn_cond);
  FreeAlquimiaAuxiliaryData(&aux_data);
  FreeAlquimiaState(&state);
  FreeAlquimiaProperties(&props);
  FreeAlquimiaEngineStatus(&status);
}

/* Run Setup, ProcessCondition("1") and three 100 s steps on a .pqi with stderr
 * redirected to a file. Returns the number of bytes written to stderr; the status
 * of the last failing call (or the last step) is left in *status. */
static long RunCapturingStderr(const char* pqi_name, const char* pqi,
                               AlquimiaEngineStatus* status) {
  ALQUIMIA_ASSERT(WriteTextFile(pqi_name, pqi));
  fflush(stderr);
  int saved_fd = dup(fileno(stderr));
  FILE* capture = fopen("ut_stderr.txt", "wb");
  ALQUIMIA_ASSERT(saved_fd >= 0 && capture != NULL);
  dup2(fileno(capture), fileno(stderr));

  AlquimiaInterface chem;
  CreateAlquimiaInterface("phreeqc", &chem, status);
  void* engine_state = NULL;
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality func;
  chem.Setup(pqi_name, true, &engine_state, &sizes, &func, status);
  if (status->error == kAlquimiaNoError) {
    AlquimiaProperties props;
    AlquimiaState state;
    AlquimiaAuxiliaryData aux_data;
    AlquimiaGeochemicalCondition cond;
    AllocateAlquimiaProperties(&sizes, &props);
    AllocateAlquimiaState(&sizes, &state);
    AllocateAlquimiaAuxiliaryData(&sizes, &aux_data);
    AllocateAlquimiaGeochemicalCondition(strlen("1"), 0, 0, &cond);
    strcpy(cond.name, "1");
    props.volume = 1.0;
    props.saturation = 1.0;
    state.water_density = 1000.0;
    state.porosity = 1.0;
    state.temperature = 25.0;
    state.aqueous_pressure = 101325.0;

    chem.ProcessCondition(&engine_state, &cond, &props, &state, &aux_data, status);
    for (int step = 0; step < 3 && status->error == kAlquimiaNoError; ++step) {
      chem.ReactionStepOperatorSplit(&engine_state, 100.0, &props, &state, &aux_data, 0, status);
    }

    FreeAlquimiaGeochemicalCondition(&cond);
    FreeAlquimiaAuxiliaryData(&aux_data);
    FreeAlquimiaState(&state);
    FreeAlquimiaProperties(&props);
    AlquimiaEngineStatus shutdown_status;
    AllocateAlquimiaEngineStatus(&shutdown_status);
    chem.Shutdown(&engine_state, &shutdown_status);
    FreeAlquimiaEngineStatus(&shutdown_status);
  }

  fflush(stderr);
  long nbytes = ftell(capture);
  dup2(saved_fd, fileno(stderr));
  close(saved_fd);
  fclose(capture);
  return nbytes;
}

/* 7. PHREEQC warnings are off by default (they would be written to stderr for every
 * cell and step), PRINT -warnings in the input turns them on, and a failed step
 * reports PHREEQC's error text in status->message. */
static void test_WarningsAndErrorText(void) {
  printf("  Running test_WarningsAndErrorText...\n");
  /* Unknown element Zz warns in Setup; the fast sink drives A negative and warns
   * during the first reaction step. */
  const char* warn_pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "%s"
      "RATES\n"
      "  Sink\n"
      "  -start\n"
      "  10 SAVE -1.0 * TOT(\"A\") * TIME\n"
      "  -end\n"
      "SOLUTION 1\n"
      "  units mol/L\n"
      "  pH 7.0\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "  A  1.0e-6\n"
      "  Zz 1.0e-3\n"
      "KINETICS 1\n"
      "  Sink\n"
      "    -formula A 1.0\n"
      "    -m0 1.0\n"
      "END\n";
  char pqi[2048];
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);

  snprintf(pqi, sizeof(pqi), warn_pqi, "");
  long nbytes = RunCapturingStderr("ut_warn_off.pqi", pqi, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(nbytes == 0);

  snprintf(pqi, sizeof(pqi), warn_pqi, "PRINT\n  -warnings 5\n");
  nbytes = RunCapturingStderr("ut_warn_on.pqi", pqi, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(nbytes > 0);

  /* A BASIC runtime error once TOTAL_TIME > 150 s: setup and the first step pass */
  const char* fail_pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "RATES\n"
      "  Bad\n"
      "  -start\n"
      "  10 DIM q(2)\n"
      "  20 IF TOTAL_TIME > 150 THEN q(10) = 1\n"
      "  30 SAVE 0\n"
      "  -end\n"
      "SOLUTION 1\n"
      "  units mol/L\n"
      "  pH 7.0\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "KINETICS 1\n"
      "  Bad\n"
      "    -formula A 1.0\n"
      "    -m0 1.0\n"
      "END\n";
  RunCapturingStderr("ut_fail.pqi", fail_pqi, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);
  ALQUIMIA_ASSERT(strstr(status.message, "RM_RunCells failed") != NULL);
  ALQUIMIA_ASSERT(strstr(status.message, "Bad subscript") != NULL);

  FreeAlquimiaEngineStatus(&status);
}

/* Kinetic Calcite, an equilibrium phase, a non-mineral kinetic source, exchange, a
 * non-electrostatic surface and a fixed-volume gas phase: every kind of amount a
 * rebuild restores. */
static const char* kRestartPqi =
    "DATABASE ut_phreeqc_db.dat\n"
    "RATES\n"
    "  Calcite\n"
    "  -start\n"
    "  10 rate = 1.0e-7 * (1.0 - 10^SI(\"Calcite\"))\n"
    "  20 SAVE rate * TIME\n"
    "  -end\n"
    "  Source\n"
    "  -start\n"
    "  10 SAVE 1.0e-8 * TIME\n"
    "  -end\n"
    "SOLUTION 1\n"
    "  units mol/L\n"
    "  pH 6.5\n"
    "  Ca 1.0e-4\n"
    "  C  2.0e-3\n"
    "  Na 1.0e-3\n"
    "  Cl 1.0e-3 charge\n"
    "  A  1.0e-6\n"
    "EQUILIBRIUM_PHASES 1\n"
    "  Halite -3.0 0.0\n"
    "GAS_PHASE 1\n"
    "  -fixed_volume\n"
    "  -volume 0.1\n"
    "  CO2(g) 0.01\n"
    "KINETICS 1\n"
    "  Calcite\n"
    "    -m0 1.0\n"
    "    -m  1.0\n"
    "  Source\n"
    "    -formula A 1.0\n"
    "    -m0 1.0\n"
    "    -m  1.0\n"
    "EXCHANGE 1\n"
    "  X 0.005\n"
    "  -equilibrate 1\n"
    "SURFACE 1\n"
    "  Hfo_wOH 0.001 600.0 1.0\n"
    "  -no_edl\n"
    "  -equilibrate 1\n"
    "END\n";

typedef struct {
  AlquimiaInterface chem;
  void* engine_state;
  AlquimiaSizes sizes;
  AlquimiaProperties props;
  AlquimiaState state;
  AlquimiaAuxiliaryData aux_data;
} TestCell;

/* Setup an engine on pqi_name and allocate one cell (no ProcessCondition) */
static void OpenTestCell(const char* pqi_name, TestCell* cell, AlquimiaEngineStatus* status) {
  AlquimiaEngineFunctionality func;
  CreateAlquimiaInterface("phreeqc", &cell->chem, status);
  ALQUIMIA_ASSERT(status->error == kAlquimiaNoError);
  cell->engine_state = NULL;
  cell->chem.Setup(pqi_name, true, &cell->engine_state, &cell->sizes, &func, status);
  ALQUIMIA_ASSERT(status->error == kAlquimiaNoError);
  AllocateAlquimiaProperties(&cell->sizes, &cell->props);
  AllocateAlquimiaState(&cell->sizes, &cell->state);
  AllocateAlquimiaAuxiliaryData(&cell->sizes, &cell->aux_data);
  cell->props.volume = 1.0;
  cell->props.saturation = 1.0;
  cell->state.water_density = 1000.0;
  cell->state.porosity = 0.4;
  cell->state.temperature = 25.0;
  cell->state.aqueous_pressure = 101325.0;
}

static void ProcessTestCondition(TestCell* cell, const char* name, AlquimiaEngineStatus* status) {
  AlquimiaGeochemicalCondition cond;
  AllocateAlquimiaGeochemicalCondition(strlen(name), 0, 0, &cond);
  strcpy(cond.name, name);
  cell->chem.ProcessCondition(&cell->engine_state, &cond, &cell->props, &cell->state,
                              &cell->aux_data, status);
  FreeAlquimiaGeochemicalCondition(&cond);
}

static void StepTestCell(TestCell* cell, double dt, AlquimiaEngineStatus* status) {
  cell->chem.ReactionStepOperatorSplit(&cell->engine_state, dt, &cell->props, &cell->state,
                                       &cell->aux_data, 0, status);
}

static void CloseTestCell(TestCell* cell) {
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  cell->chem.Shutdown(&cell->engine_state, &status);
  FreeAlquimiaEngineStatus(&status);
  FreeAlquimiaAuxiliaryData(&cell->aux_data);
  FreeAlquimiaState(&cell->state);
  FreeAlquimiaProperties(&cell->props);
}

static double MaxRelDiff(const AlquimiaVectorDouble* a, const AlquimiaVectorDouble* b) {
  double mx = 0.0;
  for (int i = 0; i < a->size; ++i) {
    double scale = fmax(fabs(a->data[i]), fabs(b->data[i]));
    if (scale > 1.0e-20) mx = fmax(mx, fabs(a->data[i] - b->data[i]) / scale);
  }
  return mx;
}

/* 8. Restart: a new engine has none of PhreeqcRM's saved cell states. Stepping a cell
 * from checkpointed state + aux_data must continue the run (cell rebuilt from host
 * data), not fall back to the initial condition. The restarted engine also re-runs
 * ProcessCondition on a scratch cell first, as a host re-initializing would. */
static void test_RestartFromHostData(void) {
  printf("  Running test_RestartFromHostData...\n");
  ALQUIMIA_ASSERT(WriteTextFile("ut_restart.pqi", kRestartPqi));
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);

  /* Uninterrupted run: 3 steps, checkpoint, 2 more steps */
  TestCell a;
  OpenTestCell("ut_restart.pqi", &a, &status);
  ProcessTestCondition(&a, "1", &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  for (int step = 0; step < 3; ++step) {
    StepTestCell(&a, 3600.0, &status);
    ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  }
  AlquimiaState ckpt_state;
  AlquimiaAuxiliaryData ckpt_aux;
  AllocateAlquimiaState(&a.sizes, &ckpt_state);
  AllocateAlquimiaAuxiliaryData(&a.sizes, &ckpt_aux);
  CopyAlquimiaState(&a.state, &ckpt_state);
  CopyAlquimiaAuxiliaryData(&a.aux_data, &ckpt_aux);
  for (int step = 0; step < 2; ++step) {
    StepTestCell(&a, 3600.0, &status);
    ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  }

  /* Restarted run: new engine, condition processed again, then the checkpoint */
  TestCell b;
  OpenTestCell("ut_restart.pqi", &b, &status);
  ProcessTestCondition(&b, "1", &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  CopyAlquimiaState(&ckpt_state, &b.state);
  CopyAlquimiaAuxiliaryData(&ckpt_aux, &b.aux_data);
  for (int step = 0; step < 2; ++step) {
    StepTestCell(&b, 3600.0, &status);
    ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  }

  AlquimiaAuxiliaryOutputData out_a, out_b;
  AllocateAlquimiaAuxiliaryOutputData(&a.sizes, &out_a);
  AllocateAlquimiaAuxiliaryOutputData(&b.sizes, &out_b);
  a.chem.GetAuxiliaryOutput(&a.engine_state, &a.props, &a.state, &a.aux_data, &out_a, &status);
  b.chem.GetAuxiliaryOutput(&b.engine_state, &b.props, &b.state, &b.aux_data, &out_b, &status);

  double d_mobile = MaxRelDiff(&a.state.total_mobile, &b.state.total_mobile);
  double d_immobile = MaxRelDiff(&a.state.total_immobile, &b.state.total_immobile);
  double d_vf = MaxRelDiff(&a.state.mineral_volume_fraction, &b.state.mineral_volume_fraction);
  double d_gas = MaxRelDiff(&a.state.gas_concentration, &b.state.gas_concentration);
  double d_si = MaxRelDiff(&out_a.mineral_saturation_index, &out_b.mineral_saturation_index);
  double d_ph = fabs(out_a.pH - out_b.pH) / out_a.pH;
  ALQUIMIA_ASSERT(a.state.gas_concentration.size == 1 && a.state.gas_concentration.data[0] > 0.0);
  printf("    restart vs uninterrupted: mobile %.1e immobile %.1e vf %.1e gas %.1e si %.1e pH %.1e\n",
         d_mobile, d_immobile, d_vf, d_gas, d_si, d_ph);
  const double tol = 1.0e-6;
  ALQUIMIA_ASSERT(d_mobile < tol && d_immobile < tol && d_vf < tol && d_gas < tol &&
                  d_si < tol && d_ph < tol);
  /* and the run really moved away from the initial condition */
  ALQUIMIA_ASSERT(fabs(ckpt_aux.aux_doubles.data[ckpt_aux.aux_doubles.size - 1] - 3 * 3600.0) <
                  1.0e-9);

  FreeAlquimiaAuxiliaryOutputData(&out_b);
  FreeAlquimiaAuxiliaryOutputData(&out_a);
  FreeAlquimiaAuxiliaryData(&ckpt_aux);
  FreeAlquimiaState(&ckpt_state);
  CloseTestCell(&b);
  CloseTestCell(&a);
  FreeAlquimiaEngineStatus(&status);
}

/* 9. A mineral volume fraction changed by the host between steps is used */
static void test_HostMineralVolumeFractionIsUsed(void) {
  printf("  Running test_HostMineralVolumeFractionIsUsed...\n");
  ALQUIMIA_ASSERT(WriteTextFile("ut_restart.pqi", kRestartPqi));
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  TestCell a;
  OpenTestCell("ut_restart.pqi", &a, &status);
  ProcessTestCondition(&a, "1", &status);
  StepTestCell(&a, 3600.0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* Calcite is the only mineral present */
  int m = 0;
  for (int i = 1; i < a.state.mineral_volume_fraction.size; ++i) {
    if (a.state.mineral_volume_fraction.data[i] > a.state.mineral_volume_fraction.data[m]) m = i;
  }
  double vf_before = a.state.mineral_volume_fraction.data[m];
  ALQUIMIA_ASSERT(vf_before > 0.0);
  a.state.mineral_volume_fraction.data[m] = 0.5 * vf_before;
  StepTestCell(&a, 1.0, &status);  /* 1 s: the reaction itself changes VF negligibly */
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  double vf_after = a.state.mineral_volume_fraction.data[m];
  ALQUIMIA_ASSERT(fabs(vf_after / (0.5 * vf_before) - 1.0) < 1.0e-6);

  CloseTestCell(&a);
  FreeAlquimiaEngineStatus(&status);
}

/* 10. A cell that cannot be rebuilt (solid solutions) reports an error on restart */
static void test_RestartUnsupportedIsAnError(void) {
  printf("  Running test_RestartUnsupportedIsAnError...\n");
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "SOLUTION 1\n"
      "  units mol/L\n"
      "  pH 7.0\n"
      "  Ca 1.0e-4\n"
      "  C  1.0e-3\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "SOLID_SOLUTIONS 1\n"
      "  CalHal\n"
      "    -comp Calcite 1.0e-3\n"
      "    -comp Halite  1.0e-6\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_restart_ss.pqi", pqi));
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  TestCell a, b;
  OpenTestCell("ut_restart_ss.pqi", &a, &status);
  ProcessTestCondition(&a, "1", &status);
  StepTestCell(&a, 60.0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  OpenTestCell("ut_restart_ss.pqi", &b, &status);
  CopyAlquimiaState(&a.state, &b.state);
  CopyAlquimiaAuxiliaryData(&a.aux_data, &b.aux_data);
  StepTestCell(&b, 60.0, &status);
  ALQUIMIA_ASSERT(status.error != kAlquimiaNoError);
  ALQUIMIA_ASSERT(strstr(status.message, "solid solutions") != NULL);

  CloseTestCell(&b);
  CloseTestCell(&a);
  FreeAlquimiaEngineStatus(&status);
}

/* log10 activity of entry i of a free-ion/activity-coefficient vector pair */
static double Log10Activity(const AlquimiaVectorDouble* molality,
                            const AlquimiaVectorDouble* gamma, int i) {
  return log10(molality->data[i] * gamma->data[i]);
}

/* 11. Aqueous complex names: one per secondary species, primaries excluded, and in
 * the same order as the secondary vectors of the auxiliary output. The order is
 * checked through mass action: log a(complex) from the names must match the
 * database log K written in terms of the primary species and pH. */
static void test_AqueousComplexNames(void) {
  printf("  Running test_AqueousComplexNames...\n");
  ALQUIMIA_ASSERT(WriteTextFile("ut_phreeqc_db.dat", kTestDatabase));
  const char* pqi =
      "DATABASE ut_phreeqc_db.dat\n"
      "SOLUTION 1\n"
      "  units mol/L\n"
      "  pH 7.5\n"
      "  Ca 1.0e-3\n"
      "  C  2.0e-3\n"
      "  Na 1.0e-3\n"
      "  Cl 1.0e-3 charge\n"
      "END\n";
  ALQUIMIA_ASSERT(WriteTextFile("ut_complex_names.pqi", pqi));
  AlquimiaEngineStatus status;
  AllocateAlquimiaEngineStatus(&status);
  TestCell a;
  OpenTestCell("ut_complex_names.pqi", &a, &status);

  AlquimiaProblemMetaData meta;
  AllocateAlquimiaProblemMetaData(&a.sizes, &meta);
  a.chem.GetProblemMetaData(&a.engine_state, &meta, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);

  /* One name per secondary species; primary species are not listed */
  ALQUIMIA_ASSERT(a.sizes.num_aqueous_complexes > 0);
  ALQUIMIA_ASSERT(meta.aqueous_complex_names.size == a.sizes.num_aqueous_complexes);
  for (int i = 0; i < meta.aqueous_complex_names.size; ++i) {
    ALQUIMIA_ASSERT(meta.aqueous_complex_names.data[i] != NULL &&
                    meta.aqueous_complex_names.data[i][0] != '\0');
  }
  const char* expected[] = {"OH-", "HCO3-", "CO2", "CaOH+", "CaHCO3+", "CaCO3"};
  for (size_t k = 0; k < sizeof(expected) / sizeof(expected[0]); ++k) {
    ALQUIMIA_ASSERT(FindMetadataIndex(&meta.aqueous_complex_names, expected[k]) >= 0);
  }
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.aqueous_complex_names, "Ca+2") < 0);
  ALQUIMIA_ASSERT(FindMetadataIndex(&meta.aqueous_complex_names, "CO3-2") < 0);

  ProcessTestCondition(&a, "1", &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  StepTestCell(&a, 0.0, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  AlquimiaAuxiliaryOutputData out;
  AllocateAlquimiaAuxiliaryOutputData(&a.sizes, &out);
  a.chem.GetAuxiliaryOutput(&a.engine_state, &a.props, &a.state, &a.aux_data, &out, &status);
  ALQUIMIA_ASSERT(status.error == kAlquimiaNoError);
  ALQUIMIA_ASSERT(out.secondary_free_ion_concentration.size == meta.aqueous_complex_names.size);

  /* Primary species: component C is carried by CO3-2, Ca by Ca+2 */
  int idx_c = FindMetadataIndex(&meta.primary_names, "C");
  int idx_ca = FindMetadataIndex(&meta.primary_names, "Ca");
  ALQUIMIA_ASSERT(idx_c >= 0 && idx_ca >= 0);
  double la_co3 = Log10Activity(&out.primary_free_ion_concentration,
                                &out.primary_activity_coeff, idx_c);
  double la_ca = Log10Activity(&out.primary_free_ion_concentration,
                               &out.primary_activity_coeff, idx_ca);
  double la_h = -out.pH;

  /* CO3-2 + H+ = HCO3-        log K 10.3288
   * Ca+2 + CO3-2 + H+ = CaHCO3+  log K 11.3755 */
  int idx_hco3 = FindMetadataIndex(&meta.aqueous_complex_names, "HCO3-");
  int idx_cahco3 = FindMetadataIndex(&meta.aqueous_complex_names, "CaHCO3+");
  double la_hco3 = Log10Activity(&out.secondary_free_ion_concentration,
                                 &out.secondary_activity_coeff, idx_hco3);
  double la_cahco3 = Log10Activity(&out.secondary_free_ion_concentration,
                                   &out.secondary_activity_coeff, idx_cahco3);
  double err_hco3 = fabs(la_hco3 - (la_co3 + la_h + 10.3288));
  double err_cahco3 = fabs(la_cahco3 - (la_ca + la_co3 + la_h + 11.3755));
  printf("    mass action residuals: HCO3- %.1e CaHCO3+ %.1e\n", err_hco3, err_cahco3);
  ALQUIMIA_ASSERT(err_hco3 < 1.0e-6 && err_cahco3 < 1.0e-6);

  FreeAlquimiaAuxiliaryOutputData(&out);
  FreeAlquimiaProblemMetaData(&meta);
  CloseTestCell(&a);
  FreeAlquimiaEngineStatus(&status);
}

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;

  printf("Testing Alquimia PhreeqcRM interface.\n");
  test_LifecycleAndMasterSpeciesMapping();
  test_ColdStartAndPorosityScaling();
  test_MasterSpeciesFromIncludeFile();
  test_MultiCellIsolationAndNaturalIdZero();
  test_TotalTimeIsCumulativePerCell();
  test_MassBalanceAndUnifiedMinerals();
  test_GasPhaseReadout();
  test_ErrorHandling();
  test_WarningsAndErrorText();
  test_RestartFromHostData();
  test_HostMineralVolumeFractionIsUsed();
  test_RestartUnsupportedIsAnError();
  test_AqueousComplexNames();
  printf("All PhreeqcRM interface tests passed.\n");
  return EXIT_SUCCESS;
}
