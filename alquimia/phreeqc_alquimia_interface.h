/* -*-  mode: c++; c-default-style: "google"; indent-tabs-mode: nil -*- */

#ifndef PHREEQC_ALQUIMIA_INTERFACE_H_
#define PHREEQC_ALQUIMIA_INTERFACE_H_

#include "alquimia/alquimia_containers.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Structure to hold the internal state of the PhreeqcRM engine instance.
 * Passed back and forth as void* engine_state in the Alquimia API.
 */
typedef struct {
  int rm_id;  /* The PhreeqcRM instance ID */

  /* Cached dimensions */
  int num_primary;
  int num_sorbed;
  int total_species;
  int num_aqueous_complexes;
  int num_minerals;
  int num_aqueous_kinetics;
  int num_surface_sites;
  int num_ion_exchange_sites;
  int num_gases;

  /* Expected column count in SELECTED_OUTPUT 333 / USER_PUNCH 333 */
  int expected_sel_out_cols;

  /* Required size of per-cell aux_data->aux_doubles snapshot */
  int num_aux_doubles;

  /* Cached names & species index mappings */
  char** primary_names;          /* [num_primary] */
  int* primary_species_idx;      /* [num_primary] -> RM species index, or -1 */
  int* secondary_species_idx;    /* [num_aqueous_complexes] -> RM species index */

  char** mineral_names;          /* [num_minerals] (EQUILIBRIUM_PHASES + mineral KINETICS) */
  bool* mineral_is_kinetic;      /* [num_minerals] true = KINETICS, false = EQUILIBRIUM_PHASES */

  char** aqueous_kinetic_names;  /* [num_aqueous_kinetics] (non-mineral KINETICS) */
  char** surface_site_names;     /* [num_surface_sites] (unique surface site types) */
  char** ion_exchange_names;     /* [num_ion_exchange_sites] (unique exchange sites) */
  char** gas_names;              /* [num_gases] */

  /* Rebuilding a cell from host data (restart) */
  double* mineral_vm0;           /* [num_minerals] molar volume [cm^3/mol], 0 if undefined */
  int num_sorbed_species;        /* exchange + surface species */
  char** sorbed_species_names;   /* [num_sorbed_species] */
  int* sorbed_species_comp;      /* [num_sorbed_species] -> component index */
  double* sorbed_coefs;          /* [num_sorbed_species][num_primary + num_sorbed_comps]
                                    stoichiometry: components, then site elements */
  double* sorbed_species_z;      /* [num_sorbed_species] charge */
  int num_sorbed_comps;          /* exchange + surface components */
  char** sorbed_comp_sites;      /* [num_sorbed_comps] site element, e.g. "X", "Hfo_w" */
  char** sorbed_comp_charges;    /* [num_sorbed_comps] surface charge name, NULL for exchange */
  char** defined_comps;          /* "n KEYWORD name" and "n KEYWORD SITE site formula" */
  int num_defined_comps;
  int restart_col_base;          /* first SELECTED_OUTPUT 333 column of the restart block */
  int restart_aux_offset;        /* first aux_doubles slot of the restart block */
  char restart_unsupported[256]; /* non-empty: why a cell cannot be rebuilt */
} PhreeqcRMEngineState;

void phreeqc_alquimia_setup(const char* input_filename,
                            bool hands_off,
                            void* engine_state,
                            AlquimiaSizes* sizes,
                            AlquimiaEngineFunctionality* functionality,
                            AlquimiaEngineStatus* status);

void phreeqc_alquimia_shutdown(void* engine_state,
                               AlquimiaEngineStatus* status);

void phreeqc_alquimia_processcondition(void* engine_state,
                                       AlquimiaGeochemicalCondition* condition,
                                       AlquimiaProperties* props,
                                       AlquimiaState* state,
                                       AlquimiaAuxiliaryData* aux_data,
                                       AlquimiaEngineStatus* status);

void phreeqc_alquimia_reactionstepoperatorsplit(void* engine_state,
                                                double delta_t,
                                                AlquimiaProperties* props,
                                                AlquimiaState* state,
                                                AlquimiaAuxiliaryData* aux_data,
                                                int natural_id,
                                                AlquimiaEngineStatus* status);

void phreeqc_alquimia_getauxiliaryoutput(void* engine_state,
                                         AlquimiaProperties* props,
                                         AlquimiaState* state,
                                         AlquimiaAuxiliaryData* aux_data,
                                         AlquimiaAuxiliaryOutputData* aux_out,
                                         AlquimiaEngineStatus* status);

void phreeqc_alquimia_getproblemmetadata(void* engine_state,
                                         AlquimiaProblemMetaData* meta_data,
                                         AlquimiaEngineStatus* status);

#ifdef __cplusplus
}
#endif

#endif  /* PHREEQC_ALQUIMIA_INTERFACE_H_ */
