/* -*-  mode: c; c-default-style: "google"; indent-tabs-mode: nil -*- */

/* Optional aqueous speciation engine used by the ONNX engine; see
** onnx_speciation.h. Only the generic AlquimiaInterface is used here. */

#include "alquimia/onnx_speciation.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alquimia/alquimia_constants.h"
#include "alquimia/alquimia_memory.h"
#include "alquimia/alquimia_util.h"

/* Prefixes the engine's own error message with the speciation context. */
static void PrefixMessage(
    const OnnxSpeciation *speciation,
    const char *what,
    AlquimiaEngineStatus *status)
{
  char original[kAlquimiaMaxStringLength];
  snprintf(original, sizeof(original), "%s", status->message);
  snprintf(status->message, kAlquimiaMaxStringLength,
           "ONNX speciation engine '%s' %s: %s",
           speciation->engine_name != NULL ? speciation->engine_name : "",
           what, original);
}

/* Rejects an engine input that defines anything beyond aqueous species. */
static bool CheckAqueousOnly(
    const OnnxSpeciation *speciation,
    AlquimiaEngineStatus *status)
{
  const AlquimiaSizes *sizes = &speciation->sizes;
  const struct
  {
    const char *what;
    int count;
  } counts[] = {
      {"minerals", sizes->num_minerals},
      {"surface sites", sizes->num_surface_sites},
      {"ion exchange sites", sizes->num_ion_exchange_sites},
      {"isotherm species", sizes->num_isotherm_species},
      {"aqueous kinetic reactions", sizes->num_aqueous_kinetics},
      {"gases", sizes->num_gases},
  };
  size_t i;

  if (sizes->num_primary <= 0)
  {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "ONNX speciation engine '%s' reports no primary species.",
             speciation->engine_name);
    return false;
  }
  for (i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i)
  {
    if (counts[i].count != 0)
    {
      status->error = kAlquimiaErrorEngineIntegrity;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "ONNX speciation engine '%s' must be aqueous-only, but its "
               "input defines %d %s.", speciation->engine_name,
               counts[i].count, counts[i].what);
      return false;
    }
  }
  return true;
}

bool OnnxSpeciationSetup(
    OnnxSpeciation *speciation,
    const char *engine_name,
    const char *input_path,
    bool hands_off,
    AlquimiaEngineStatus *status)
{
  memset(speciation, 0, sizeof(*speciation));
  speciation->engine_name = AlquimiaStringDup(engine_name);
  if (speciation->engine_name == NULL)
  {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "Memory allocation failed for the ONNX speciation engine.");
    return false;
  }

  /* Fails with kAlquimiaErrorInvalidEngine when the engine was not built. */
  CreateAlquimiaInterface(engine_name, &speciation->interface, status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "is not available", status);
    return false;
  }
  speciation->interface.Setup(input_path, hands_off, &speciation->engine_state,
                              &speciation->sizes, &speciation->functionality,
                              status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "setup failed", status);
    return false;
  }
  if (!CheckAqueousOnly(speciation, status))
  {
    return false;
  }

  AllocateAlquimiaState(&speciation->sizes, &speciation->state);
  AllocateAlquimiaProperties(&speciation->sizes, &speciation->properties);
  AllocateAlquimiaAuxiliaryOutputData(&speciation->sizes,
                                      &speciation->aux_output);
  AllocateAlquimiaProblemMetaData(&speciation->sizes, &speciation->meta_data);
  speciation->allocated = true;

  speciation->interface.GetProblemMetaData(&speciation->engine_state,
                                           &speciation->meta_data, status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "metadata failed", status);
    return false;
  }
  status->error = kAlquimiaNoError;
  status->message[0] = '\0';
  return true;
}

/* Copies the host's scalar state and properties into the engine's own. */
static void CopyHostScalars(
    OnnxSpeciation *speciation,
    const AlquimiaProperties *host_properties,
    const AlquimiaState *host_state)
{
  speciation->state.water_density = host_state->water_density;
  speciation->state.porosity = host_state->porosity;
  speciation->state.temperature = host_state->temperature;
  speciation->state.aqueous_pressure = host_state->aqueous_pressure;
  if (host_properties != NULL)
  {
    speciation->properties.volume = host_properties->volume;
    speciation->properties.saturation = host_properties->saturation;
  }
}

bool OnnxSpeciationProcessCondition(
    OnnxSpeciation *speciation,
    AlquimiaGeochemicalCondition *condition,
    AlquimiaProperties *host_properties,
    AlquimiaState *host_state,
    AlquimiaAuxiliaryData *aux_data,
    AlquimiaEngineStatus *status)
{
  int i;
  int num_primary = speciation->sizes.num_primary;

  if (host_state->total_mobile.size < num_primary ||
      host_state->total_immobile.size < num_primary)
  {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "ONNX speciation: the host state has fewer than %d primary "
             "species.", num_primary);
    return false;
  }
  CopyHostScalars(speciation, host_properties, host_state);
  speciation->interface.ProcessCondition(&speciation->engine_state, condition,
                                         &speciation->properties,
                                         &speciation->state, aux_data, status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "condition failed", status);
    return false;
  }
  for (i = 0; i < num_primary; ++i)
  {
    host_state->total_mobile.data[i] = speciation->state.total_mobile.data[i];
    host_state->total_immobile.data[i] = 0.0;
  }
  return true;
}

bool OnnxSpeciationStep(
    OnnxSpeciation *speciation,
    double delta_t,
    AlquimiaProperties *host_properties,
    const AlquimiaState *host_state,
    AlquimiaAuxiliaryData *aux_data,
    int natural_id,
    AlquimiaEngineStatus *status)
{
  int i;
  CopyHostScalars(speciation, host_properties, host_state);
  for (i = 0; i < speciation->state.total_immobile.size; ++i)
  {
    speciation->state.total_immobile.data[i] = 0.0;
  }
  speciation->interface.ReactionStepOperatorSplit(
      &speciation->engine_state, delta_t, &speciation->properties,
      &speciation->state, aux_data, natural_id, status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "speciation failed", status);
    return false;
  }
  speciation->interface.GetAuxiliaryOutput(
      &speciation->engine_state, &speciation->properties, &speciation->state,
      aux_data, &speciation->aux_output, status);
  if (status->error != kAlquimiaNoError)
  {
    PrefixMessage(speciation, "auxiliary output failed", status);
    return false;
  }
  return true;
}

/* Index of name in a metadata name vector, or -1. */
static int FindName(const AlquimiaVectorString *names, const char *name)
{
  int i;
  for (i = 0; names->data != NULL && i < names->size; ++i)
  {
    if (names->data[i] != NULL && strcmp(names->data[i], name) == 0)
    {
      return i;
    }
  }
  return -1;
}

int OnnxSpeciationFindPrimary(
    const OnnxSpeciation *speciation,
    const char *name)
{
  return FindName(&speciation->meta_data.primary_names, name);
}

bool OnnxSpeciationFindSpecies(
    const OnnxSpeciation *speciation,
    const char *name,
    bool *is_complex,
    int *index)
{
  *index = FindName(&speciation->meta_data.primary_names, name);
  *is_complex = false;
  if (*index >= 0)
  {
    return true;
  }
  *index = FindName(&speciation->meta_data.aqueous_complex_names, name);
  *is_complex = true;
  return *index >= 0;
}

void OnnxSpeciationListNames(
    const AlquimiaVectorString *names,
    char *buffer,
    size_t buffer_size)
{
  size_t used = 0;
  int i;
  buffer[0] = '\0';
  for (i = 0; names->data != NULL && i < names->size && used < buffer_size; ++i)
  {
    int n = snprintf(buffer + used, buffer_size - used, "%s%s",
                     i == 0 ? "" : ", ", names->data[i]);
    if (n < 0)
    {
      break;
    }
    used += (size_t)n;
  }
}

void OnnxSpeciationShutdown(OnnxSpeciation *speciation)
{
  if (speciation->engine_state != NULL)
  {
    char message[kAlquimiaMaxStringLength];
    AlquimiaEngineStatus status = {0};
    status.message = message;
    speciation->interface.Shutdown(&speciation->engine_state, &status);
  }
  if (speciation->allocated)
  {
    FreeAlquimiaState(&speciation->state);
    FreeAlquimiaProperties(&speciation->properties);
    FreeAlquimiaAuxiliaryOutputData(&speciation->aux_output);
    FreeAlquimiaProblemMetaData(&speciation->meta_data);
  }
  free(speciation->engine_name);
  memset(speciation, 0, sizeof(*speciation));
}
