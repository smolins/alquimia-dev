/* -*-  mode: c; c-default-style: "google"; indent-tabs-mode: nil -*- */

/* Optional aqueous speciation engine used by the ONNX engine.
**
** The ONNX engine creates another Alquimia engine (PhreeqcRM, PFLOTRAN or
** CrunchFlow) only when its JSON config has a "speciation" block. It talks to
** it only through the generic AlquimiaInterface, so no engine is a build or
** run-time dependency of ONNX. Engines not compiled in are reported by
** CreateAlquimiaInterface as kAlquimiaErrorInvalidEngine.
**
** The engine is restricted to aqueous speciation by checking, at setup, that
** its input defines no minerals, surfaces, exchangers, isotherms, aqueous
** kinetics or gases. It has its own state, properties, auxiliary output and
** metadata; the host never sees them. */

#ifndef ALQUIMIA_ONNX_SPECIATION_H_
#define ALQUIMIA_ONNX_SPECIATION_H_

#include <stdbool.h>

#include "alquimia/alquimia_containers.h"
#include "alquimia/alquimia_interface.h"

typedef struct {
  char *engine_name;  /* owned copy, for messages */
  AlquimiaInterface interface;
  void *engine_state;  /* NULL until Setup succeeds */
  AlquimiaSizes sizes;
  AlquimiaEngineFunctionality functionality;
  AlquimiaState state;
  AlquimiaProperties properties;
  AlquimiaAuxiliaryOutputData aux_output;
  AlquimiaProblemMetaData meta_data;
  bool allocated;  /* containers above are allocated */
} OnnxSpeciation;

/* Creates the engine, runs its Setup, checks that it is aqueous-only,
** allocates its containers and reads its metadata. On failure the caller
** still calls OnnxSpeciationShutdown. */
bool OnnxSpeciationSetup(
    OnnxSpeciation *speciation,
    const char *engine_name,
    const char *input_path,
    bool hands_off,
    AlquimiaEngineStatus *status);

/* Forwards a condition to the speciation engine and copies its aqueous
** totals into the host state: total_mobile from the engine, total_immobile
** set to zero. Host scalars (porosity, temperature, pressure, water density)
** are copied to the engine first. aux_data is the host's, passed through. */
bool OnnxSpeciationProcessCondition(
    OnnxSpeciation *speciation,
    AlquimiaGeochemicalCondition *condition,
    AlquimiaProperties *host_properties,
    AlquimiaState *host_state,
    AlquimiaAuxiliaryData *aux_data,
    AlquimiaEngineStatus *status);

/* Speciates the totals the caller has put in speciation->state.total_mobile
** [mol/L water]: copies the host scalars, zeroes the engine's sorbed totals,
** runs the engine's reaction step (aqueous equilibrium only) for the cell
** natural_id with the host's aux_data, and reads its auxiliary output into
** speciation->aux_output. The engine's state is scratch: nothing is copied
** back to the host state. */
bool OnnxSpeciationStep(
    OnnxSpeciation *speciation,
    double delta_t,
    AlquimiaProperties *host_properties,
    const AlquimiaState *host_state,
    AlquimiaAuxiliaryData *aux_data,
    int natural_id,
    AlquimiaEngineStatus *status);

/* Index of a primary species name, or -1. */
int OnnxSpeciationFindPrimary(
    const OnnxSpeciation *speciation,
    const char *name);

/* Finds a species among the primaries, then the aqueous complexes. */
bool OnnxSpeciationFindSpecies(
    const OnnxSpeciation *speciation,
    const char *name,
    bool *is_complex,
    int *index);

/* Writes "a, b, c" (truncated to fit) for error messages. */
void OnnxSpeciationListNames(
    const AlquimiaVectorString *names,
    char *buffer,
    size_t buffer_size);

/* Shuts the engine down and frees everything; safe after a failed setup. */
void OnnxSpeciationShutdown(OnnxSpeciation *speciation);

#endif /* ALQUIMIA_ONNX_SPECIATION_H_ */
