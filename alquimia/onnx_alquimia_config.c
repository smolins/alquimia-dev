/* -*-  mode: c; c-default-style: "google"; indent-tabs-mode: nil -*- */

#include "alquimia/onnx_alquimia_config.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON.h"

/* cJSON is confined to this translation unit. The interface layer receives
** only Alquimia-owned structures whose strings remain valid after the parse
** tree is deleted. */

/* Size of the "input mapping '<feature>'" context used in errors. */
enum { kOnnxContextSize = 160 };

/* Returns a malloc'd copy of a cJSON-owned string, or NULL. */
static char *CopyString(const char *str_value)
{
  size_t length = strlen(str_value);
  char *copy = (char *)malloc(length + 1);
  if (copy != NULL)
  {
    memcpy(copy, str_value, length + 1);
  }
  return copy;
}

/* True when name exactly matches one of the allowed property names. */
static bool IsAllowedProperty(
    const char *name,
    const char *const *allowed_schema_fields,
    size_t num_allowed_schema_fields)
{
  size_t i;
  for (i = 0; i < num_allowed_schema_fields; ++i)
  {
    if (strcmp(name, allowed_schema_fields[i]) == 0)
    {
      return true;
    }
  }
  return false;
}

/**
 * @brief Rejects bad or duplicate member names in one JSON object.
 * @param[in] cjson_object Object whose direct members are checked.
 * @param[in] allowed Fixed schema property names, or NULL for objects whose
 *        member names are user-defined (conditions, features).
 * @param[in] num_allowed Number of entries in @p allowed.
 * @param[in] context Human-readable object name used in errors.
 * @param[out] error_message Destination for the first validation error.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when every name is allowed (or nonempty) and unique.
 *
 * cJSON accepts duplicate keys and its lookup returns only one of them, so
 * duplicates are found by scanning the member list.
 */
static bool ValidateMembers(
    const cJSON *cjson_object,
    const char *const *allowed,
    size_t num_allowed,
    const char *context,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_member;

  cJSON_ArrayForEach(cjson_member, cjson_object)
  {
    const char *name = cjson_member->string;
    const cJSON *cjson_other;

    if (allowed != NULL &&
        (name == NULL || !IsAllowedProperty(name, allowed, num_allowed)))
    {
      snprintf(error_message, error_message_size,
               "Unknown property '%s' in %s.", name == NULL ? "" : name,
               context);
      return false;
    }
    if (allowed == NULL && (name == NULL || name[0] == '\0'))
    {
      snprintf(error_message, error_message_size,
               "Every name in %s must be nonempty.", context);
      return false;
    }
    for (cjson_other = cjson_member->next; cjson_other != NULL;
         cjson_other = cjson_other->next)
    {
      if (cjson_other->string != NULL &&
          strcmp(name, cjson_other->string) == 0)
      {
        snprintf(error_message, error_message_size,
                 allowed != NULL ? "Duplicate property '%s' in %s."
                                 : "Duplicate name '%s' in %s.",
                 name, context);
        return false;
      }
    }
  }
  return true;
}

/**
 * @brief Reads and copies a required nonempty string property.
 * @param[in] cjson_object Object containing the property.
 * @param[in] name Exact property name.
 * @param[in] context Human-readable object name used in errors.
 * @param[out] str_value Receives C-allocator-owned storage on success.
 * @param[out] error_message Destination for validation or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when the property is a nonempty string and copying succeeds.
 *
 * Copying detaches the config representation from the cJSON tree lifetime.
 */
static bool GetRequiredString(
    const cJSON *cjson_object,
    const char *name,
    const char *context,
    char **str_value,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_item = cJSON_GetObjectItemCaseSensitive(cjson_object, name);
  if (!cJSON_IsString(cjson_item) || cjson_item->valuestring == NULL ||
      cjson_item->valuestring[0] == '\0')
  {
    snprintf(error_message, error_message_size,
             "Required property '%s' in %s must be a nonempty string.",
             name, context);
    return false;
  }
  *str_value = CopyString(cjson_item->valuestring);
  if (*str_value == NULL)
  {
    snprintf(error_message, error_message_size,
             "Memory allocation failed while loading ONNX config.");
    return false;
  }
  return true;
}

/**
 * @brief Reads a required integer representable as a nonnegative C int.
 * @param[in] cjson_object Object containing the property.
 * @param[in] name Exact property name.
 * @param[in] context Human-readable object name used in errors.
 * @param[out] int_value Receives the parsed integer on success.
 * @param[out] error_message Destination for validation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when the JSON number is integral and lies in [0, INT_MAX].
 *
 * cJSON stores numbers as double, so the round-trip comparison rejects
 * fractional values before conversion to the config's integer fields.
 */
static bool GetRequiredInteger(
    const cJSON *cjson_object,
    const char *name,
    const char *context,
    int *int_value,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_item = cJSON_GetObjectItemCaseSensitive(cjson_object, name);
  if (!cJSON_IsNumber(cjson_item) || cjson_item->valuedouble < 0.0 ||
      cjson_item->valuedouble > INT_MAX ||
      (double)(int)cjson_item->valuedouble != cjson_item->valuedouble)
  {
    snprintf(error_message, error_message_size,
             "Required property '%s' in %s must be a nonnegative integer.",
             name, context);
    return false;
  }
  *int_value = (int)cjson_item->valuedouble;
  return true;
}

/**
 * @brief Resolves a file entry of the config (model, speciation input) to an
 *        owned filesystem path.
 * @param[in] config_path Path used to open the config.
 * @param[in] model Nonempty file entry from the config.
 * @param[out] model_path Receives newly allocated path storage.
 * @param[out] error_message Destination for overflow or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when path construction succeeds.
 *
 * Absolute paths are preserved. Relative paths use the config's directory,
 * not the process working directory; existence is checked later by setup.
 */
static bool ResolveModelPath(
    const char *config_path,
    const char *model,
    char **model_path,
    char *error_message,
    size_t error_message_size)
{
  const char *last_separator;
  size_t directory_length;
  size_t model_length = strlen(model);

  if (model[0] == '/')
  {
    *model_path = CopyString(model);
  }
  else
  {
    last_separator = strrchr(config_path, '/');
    directory_length = last_separator == NULL ? 0 : (size_t)(last_separator - config_path) + 1;
    *model_path = (char *)malloc(directory_length + model_length + 1);
    if (*model_path != NULL)
    {
      memcpy(*model_path, config_path, directory_length);
      memcpy(*model_path + directory_length, model, model_length + 1);
    }
  }

  if (*model_path == NULL)
  {
    snprintf(error_message, error_message_size,
             "Memory allocation failed while resolving an ONNX config path.");
    return false;
  }
  return true;
}

/**
 * @brief Parses input or output mappings into owned config storage.
 * @param[in] cjson_array Validated JSON array from the config root.
 * @param[in] mapping_role Human-readable mapping role, such as "input".
 * @param[out] mappings Receives an allocated array and owned strings.
 * @param[out] num_mappings Receives the number of parsed mappings.
 * @param[out] error_message Destination for validation or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when every mapping satisfies the versioned contract.
 *
 * Input and output mapping objects have the same schema. Role-specific
 * behavior, such as condition coverage, is validated outside this parser.
 * On failure, the caller releases partially populated entries through
 * OnnxAlquimiaFreeConfig.
 */
static bool ParseMappings(
    const cJSON *cjson_array,
    const char *mapping_role,
    OnnxAlquimiaMapping **mappings,
    size_t *num_mappings,
    char *error_message,
    size_t error_message_size)
{
  static const char *const allowed_schema_fields[] = {
      "tensor", "tensor_element_index", "feature", "alquimia_state",
      "alquimia_state_index"};
  char mapping_context[32];
  cJSON *cjson_item;
  size_t i = 0;
  int count = cJSON_GetArraySize(cjson_array);

  snprintf(mapping_context, sizeof(mapping_context), "%s mapping", mapping_role);
  *num_mappings = (size_t)count;
  if (count > 0)
  {
    *mappings = (OnnxAlquimiaMapping *)calloc((size_t)count, sizeof(**mappings));
    if (*mappings == NULL)
    {
      snprintf(error_message, error_message_size,
               "Memory allocation failed for ONNX %s mappings.", mapping_role);
      return false;
    }
  }
  cJSON_ArrayForEach(cjson_item, cjson_array)
  {
    int tensor_element_index;
    OnnxAlquimiaMapping *mapping = &(*mappings)[i];
    if (!cJSON_IsObject(cjson_item))
    {
      snprintf(error_message, error_message_size,
               "Every ONNX %s mapping must be an object.", mapping_role);
      return false;
    }
    if (!ValidateMembers(cjson_item, allowed_schema_fields, 5, mapping_context,
                         error_message, error_message_size) ||
        !GetRequiredString(cjson_item, "tensor", mapping_context,
                           &mapping->tensor, error_message, error_message_size) ||
        !GetRequiredInteger(cjson_item, "tensor_element_index", mapping_context,
                            &tensor_element_index, error_message,
                            error_message_size) ||
        !GetRequiredString(cjson_item, "feature", mapping_context,
                           &mapping->feature, error_message, error_message_size) ||
        !GetRequiredString(cjson_item, "alquimia_state", mapping_context,
                           &mapping->alquimia_state, error_message,
                           error_message_size) ||
        !GetRequiredInteger(cjson_item, "alquimia_state_index", mapping_context,
                            &mapping->alquimia_state_index, error_message,
                            error_message_size))
    {
      return false;
    }
    mapping->tensor_element_index = (size_t)tensor_element_index;
    mapping->scale = 1.0;
    ++i;
  }
  return true;
}

/* ---------- schema version 2 ---------- */

/**
 * @brief Reads an optional nonempty string property.
 * @param[out] str_value Receives an owned copy, or is left NULL when absent.
 *        Pass NULL to validate without keeping the value (documentation keys).
 * @return False when present but not a nonempty string, or on allocation failure.
 */
static bool GetOptionalString(
    const cJSON *cjson_object,
    const char *name,
    const char *context,
    char **str_value,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_item = cJSON_GetObjectItemCaseSensitive(cjson_object, name);
  if (cjson_item == NULL)
  {
    return true;
  }
  if (!cJSON_IsString(cjson_item) || cjson_item->valuestring == NULL ||
      cjson_item->valuestring[0] == '\0')
  {
    snprintf(error_message, error_message_size,
             "Property '%s' in %s must be a nonempty string.", name, context);
    return false;
  }
  if (str_value == NULL)
  {
    return true;
  }
  *str_value = CopyString(cjson_item->valuestring);
  if (*str_value == NULL)
  {
    snprintf(error_message, error_message_size,
             "Memory allocation failed while loading ONNX config.");
    return false;
  }
  return true;
}

/* Reads an optional finite number; @p number_value keeps its default when absent. */
static bool GetOptionalNumber(
    const cJSON *cjson_object,
    const char *name,
    const char *context,
    double *number_value,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_item = cJSON_GetObjectItemCaseSensitive(cjson_object, name);
  if (cjson_item == NULL)
  {
    return true;
  }
  if (!cJSON_IsNumber(cjson_item) || !isfinite(cjson_item->valuedouble))
  {
    snprintf(error_message, error_message_size,
             "Property '%s' in %s must be a finite number.", name, context);
    return false;
  }
  *number_value = cjson_item->valuedouble;
  return true;
}

/**
 * @brief Reads an optional keyword property into its enum value.
 * @param[in] keywords Allowed keywords; keyword i maps to values[i].
 * @param[in,out] enum_value Keeps its default when the property is absent.
 * @return False when present but not one of @p keywords.
 */
static bool GetOptionalKeyword(
    const cJSON *cjson_object,
    const char *name,
    const char *context,
    const char *const *keywords,
    const int *values,
    size_t num_keywords,
    int *enum_value,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_item = cJSON_GetObjectItemCaseSensitive(cjson_object, name);
  size_t i;
  size_t used;
  if (cjson_item == NULL)
  {
    return true;
  }
  if (cJSON_IsString(cjson_item) && cjson_item->valuestring != NULL)
  {
    for (i = 0; i < num_keywords; ++i)
    {
      if (strcmp(cjson_item->valuestring, keywords[i]) == 0)
      {
        *enum_value = values[i];
        return true;
      }
    }
  }
  used = (size_t)snprintf(error_message, error_message_size,
                          "Property '%s' in %s must be one of:", name, context);
  for (i = 0; i < num_keywords && used < error_message_size; ++i)
  {
    used += (size_t)snprintf(error_message + used, error_message_size - used,
                             "%s '%s'", i == 0 ? "" : ",", keywords[i]);
  }
  return false;
}

static const char *SourceKeyword(OnnxAlquimiaSource source)
{
  switch (source)
  {
    case kOnnxSourceSpeciation: return "speciation";
    case kOnnxSourceDerived: return "derived";
    case kOnnxSourceConstant: return "constant";
    default: return "state";
  }
}

/**
 * @brief Rejects source-specific keys that do not belong to the mapping's source.
 *
 * Each source has its own keys: state reads a real field (alquimia_state,
 * index or component, basis); speciation reads species + quantity; derived
 * reads quantity + index or component, basis; constant reads value.
 */
static bool ValidateSourceKeys(
    const cJSON *cjson_item,
    OnnxAlquimiaSource source,
    const char *context,
    char *error_message,
    size_t error_message_size)
{
  static const char *const source_keys[] = {
      "alquimia_state", "alquimia_state_index", "component", "species",
      "quantity", "value", "basis"};
  /* allowed[source][key], in the order of source_keys */
  static const bool allowed[4][7] = {
      {true, true, true, false, false, false, true},     /* state */
      {false, false, false, true, true, false, false},   /* speciation */
      {false, true, true, false, true, false, true},     /* derived */
      {false, false, false, false, false, true, false}}; /* constant */
  size_t k;
  for (k = 0; k < sizeof(source_keys) / sizeof(source_keys[0]); ++k)
  {
    if (!allowed[source][k] &&
        cJSON_GetObjectItemCaseSensitive(cjson_item, source_keys[k]) != NULL)
    {
      snprintf(error_message, error_message_size,
               "Property '%s' is not allowed with source '%s' in %s.",
               source_keys[k], SourceKeyword(source), context);
      return false;
    }
  }
  return true;
}

/**
 * @brief Parses one schema version 2 input or output mapping.
 * @param[in] is_output Outputs take no source and may set conserve.
 * @param[in] has_speciation Whether the config has a speciation block;
 *        component and source speciation require it.
 *
 * Checks that need the state-field tables (field names, whether a basis
 * applies to the field) are left to the interface.
 */
static bool ParseMappingV2(
    const cJSON *cjson_item,
    bool is_output,
    bool has_speciation,
    const char *mapping_context,
    OnnxAlquimiaMapping *mapping,
    char *error_message,
    size_t error_message_size)
{
  static const char *const allowed_input_fields[] = {
      "tensor", "tensor_element_index", "feature", "description", "units",
      "source", "alquimia_state", "alquimia_state_index", "component",
      "species", "quantity", "value", "basis", "scale", "offset", "transform"};
  static const char *const allowed_output_fields[] = {
      "tensor", "tensor_element_index", "feature", "description", "units",
      "alquimia_state", "alquimia_state_index", "component", "basis",
      "scale", "offset", "transform", "conserve"};
  static const char *const source_keywords[] = {
      "state", "speciation", "derived", "constant"};
  static const int source_values[] = {
      kOnnxSourceState, kOnnxSourceSpeciation, kOnnxSourceDerived,
      kOnnxSourceConstant};
  static const char *const speciation_quantities[] = {
      "log10_activity", "activity", "molality", "log10_molality",
      "activity_coefficient", "pH"};
  static const int speciation_quantity_values[] = {
      kOnnxQuantityLog10Activity, kOnnxQuantityActivity, kOnnxQuantityMolality,
      kOnnxQuantityLog10Molality, kOnnxQuantityActivityCoefficient,
      kOnnxQuantityPH};
  static const char *const derived_quantities[] = {"total_inventory"};
  static const int derived_quantity_values[] = {kOnnxQuantityTotalInventory};
  static const char *const basis_keywords[] = {"water", "bulk"};
  static const int basis_values[] = {kOnnxBasisWater, kOnnxBasisBulk};
  static const char *const transform_keywords[] = {"none", "log10", "ln"};
  static const int transform_values[] = {
      kOnnxTransformNone, kOnnxTransformLog10, kOnnxTransformLn};
  static const char *const conserve_keywords[] = {"total_inventory"};
  static const int conserve_values[] = {1};
  char context[kOnnxContextSize];
  int tensor_element_index;
  int source = kOnnxSourceState;
  int quantity = kOnnxQuantityNone;
  int basis = kOnnxBasisNative;
  int transform = kOnnxTransformNone;
  int conserve = 0;
  bool has_index;
  const cJSON *cjson_feature;

  /* Name the feature in later errors when it is readable. */
  cjson_feature = cJSON_GetObjectItemCaseSensitive(cjson_item, "feature");
  if (cJSON_IsString(cjson_feature) && cjson_feature->valuestring != NULL)
  {
    snprintf(context, sizeof(context), "%s '%s'", mapping_context,
             cjson_feature->valuestring);
  }
  else
  {
    snprintf(context, sizeof(context), "%s", mapping_context);
  }

  if (!ValidateMembers(cjson_item,
                       is_output ? allowed_output_fields : allowed_input_fields,
                       is_output ? sizeof(allowed_output_fields) / sizeof(char *)
                                 : sizeof(allowed_input_fields) / sizeof(char *),
                       context, error_message, error_message_size) ||
      !GetRequiredString(cjson_item, "tensor", context, &mapping->tensor,
                         error_message, error_message_size) ||
      !GetRequiredInteger(cjson_item, "tensor_element_index", context,
                          &tensor_element_index, error_message,
                          error_message_size) ||
      !GetRequiredString(cjson_item, "feature", context, &mapping->feature,
                         error_message, error_message_size) ||
      !GetOptionalString(cjson_item, "description", context, NULL,
                         error_message, error_message_size) ||
      !GetOptionalString(cjson_item, "units", context, NULL, error_message,
                         error_message_size) ||
      !GetOptionalKeyword(cjson_item, "source", context, source_keywords,
                          source_values, 4, &source, error_message,
                          error_message_size) ||
      !ValidateSourceKeys(cjson_item, (OnnxAlquimiaSource)source, context,
                          error_message, error_message_size) ||
      !GetOptionalKeyword(cjson_item, "basis", context, basis_keywords,
                          basis_values, 2, &basis, error_message,
                          error_message_size) ||
      !GetOptionalNumber(cjson_item, "scale", context, &mapping->scale,
                         error_message, error_message_size) ||
      !GetOptionalNumber(cjson_item, "offset", context, &mapping->offset,
                         error_message, error_message_size) ||
      !GetOptionalKeyword(cjson_item, "transform", context, transform_keywords,
                          transform_values, 3, &transform, error_message,
                          error_message_size) ||
      !GetOptionalKeyword(cjson_item, "conserve", context, conserve_keywords,
                          conserve_values, 1, &conserve, error_message,
                          error_message_size))
  {
    return false;
  }
  mapping->tensor_element_index = (size_t)tensor_element_index;
  mapping->source = (OnnxAlquimiaSource)source;
  mapping->basis = (OnnxAlquimiaBasis)basis;
  mapping->transform = (OnnxAlquimiaTransform)transform;
  mapping->conserve_total_inventory = conserve != 0;
  if (mapping->scale == 0.0)
  {
    snprintf(error_message, error_message_size,
             "Property 'scale' in %s must be nonzero.", context);
    return false;
  }

  /* Source-specific keys. */
  if (source == kOnnxSourceState)
  {
    if (!GetRequiredString(cjson_item, "alquimia_state", context,
                           &mapping->alquimia_state, error_message,
                           error_message_size))
    {
      return false;
    }
    if (strcmp(mapping->alquimia_state, "total_mobile_immobile") == 0)
    {
      snprintf(error_message, error_message_size,
               "In %s, 'total_mobile_immobile' is schema version 1 only; use "
               "source 'derived' with quantity 'total_inventory'.", context);
      return false;
    }
  }
  else if (source == kOnnxSourceSpeciation)
  {
    if (!has_speciation)
    {
      snprintf(error_message, error_message_size,
               "Source 'speciation' in %s requires a 'speciation' block.",
               context);
      return false;
    }
    if (cJSON_GetObjectItemCaseSensitive(cjson_item, "quantity") == NULL)
    {
      snprintf(error_message, error_message_size,
               "Source 'speciation' in %s requires 'quantity'.", context);
      return false;
    }
    if (!GetOptionalKeyword(cjson_item, "quantity", context,
                            speciation_quantities, speciation_quantity_values,
                            6, &quantity, error_message, error_message_size) ||
        !GetOptionalString(cjson_item, "species", context, &mapping->species,
                           error_message, error_message_size))
    {
      return false;
    }
    if (quantity == kOnnxQuantityPH && mapping->species != NULL)
    {
      snprintf(error_message, error_message_size,
               "Quantity 'pH' in %s takes no 'species'.", context);
      return false;
    }
    if (quantity != kOnnxQuantityPH && mapping->species == NULL)
    {
      snprintf(error_message, error_message_size,
               "Source 'speciation' in %s requires 'species'.", context);
      return false;
    }
  }
  else if (source == kOnnxSourceDerived)
  {
    if (cJSON_GetObjectItemCaseSensitive(cjson_item, "quantity") == NULL)
    {
      snprintf(error_message, error_message_size,
               "Source 'derived' in %s requires 'quantity'.", context);
      return false;
    }
    if (!GetOptionalKeyword(cjson_item, "quantity", context,
                            derived_quantities, derived_quantity_values, 1,
                            &quantity, error_message, error_message_size))
    {
      return false;
    }
  }
  else /* constant */
  {
    if (cJSON_GetObjectItemCaseSensitive(cjson_item, "value") == NULL)
    {
      snprintf(error_message, error_message_size,
               "Source 'constant' in %s requires 'value'.", context);
      return false;
    }
    if (!GetOptionalNumber(cjson_item, "value", context, &mapping->value,
                           error_message, error_message_size))
    {
      return false;
    }
    if (transform != kOnnxTransformNone &&
        !(mapping->scale * mapping->value + mapping->offset > 0.0))
    {
      snprintf(error_message, error_message_size,
               "In %s, the constant value must be positive after scale and "
               "offset for a logarithmic transform.", context);
      return false;
    }
  }
  mapping->quantity = (OnnxAlquimiaQuantity)quantity;

  /* Vector entry: by component name (speciation only) or index (default 0). */
  if (source == kOnnxSourceState || source == kOnnxSourceDerived)
  {
    has_index = cJSON_GetObjectItemCaseSensitive(
                    cjson_item, "alquimia_state_index") != NULL;
    if (!GetOptionalString(cjson_item, "component", context,
                           &mapping->component, error_message,
                           error_message_size))
    {
      return false;
    }
    if (mapping->component != NULL && has_index)
    {
      snprintf(error_message, error_message_size,
               "In %s, give 'component' or 'alquimia_state_index', not both.",
               context);
      return false;
    }
    if (mapping->component != NULL && !has_speciation)
    {
      snprintf(error_message, error_message_size,
               "In %s, 'component' requires a 'speciation' block; use "
               "'alquimia_state_index' for a standalone model.", context);
      return false;
    }
    if (has_index &&
        !GetRequiredInteger(cjson_item, "alquimia_state_index", context,
                            &mapping->alquimia_state_index, error_message,
                            error_message_size))
    {
      return false;
    }
  }

  if (mapping->conserve_total_inventory &&
      strcmp(mapping->alquimia_state, "total_mobile") != 0 &&
      strcmp(mapping->alquimia_state, "total_immobile") != 0)
  {
    snprintf(error_message, error_message_size,
             "In %s, 'conserve' applies only to total_mobile or "
             "total_immobile.", context);
    return false;
  }
  return true;
}

/* Parses the version 2 input or output array; see ParseMappingV2. */
static bool ParseMappingsV2(
    const cJSON *cjson_array,
    bool is_output,
    bool has_speciation,
    OnnxAlquimiaMapping **mappings,
    size_t *num_mappings,
    char *error_message,
    size_t error_message_size)
{
  const char *mapping_role = is_output ? "output" : "input";
  char mapping_context[32];
  cJSON *cjson_item;
  size_t i = 0;
  int count = cJSON_GetArraySize(cjson_array);

  snprintf(mapping_context, sizeof(mapping_context), "%s mapping", mapping_role);
  *num_mappings = (size_t)count;
  if (count > 0)
  {
    *mappings = (OnnxAlquimiaMapping *)calloc((size_t)count, sizeof(**mappings));
    if (*mappings == NULL)
    {
      snprintf(error_message, error_message_size,
               "Memory allocation failed for ONNX %s mappings.", mapping_role);
      return false;
    }
  }
  cJSON_ArrayForEach(cjson_item, cjson_array)
  {
    OnnxAlquimiaMapping *mapping = &(*mappings)[i++];
    mapping->scale = 1.0;
    if (!cJSON_IsObject(cjson_item))
    {
      snprintf(error_message, error_message_size,
               "Every ONNX %s mapping must be an object.", mapping_role);
      return false;
    }
    if (!ParseMappingV2(cjson_item, is_output, has_speciation, mapping_context,
                        mapping, error_message, error_message_size))
    {
      return false;
    }
  }
  return true;
}

/**
 * @brief Parses the optional version 2 speciation block.
 *
 * "speciation": {"engine": "phreeqc", "input_file": "aq.pqi",
 *                "speciate": "total_inventory" | "mobile"}
 * The engine name is checked against the available engines at setup; only
 * the ONNX engine itself is rejected here.
 */
static bool ParseSpeciation(
    const char *config_path,
    const cJSON *cjson_speciation,
    OnnxAlquimiaConfig *onnx_config,
    char *error_message,
    size_t error_message_size)
{
  static const char *const allowed_fields[] = {
      "engine", "input_file", "speciate", "description"};
  static const char *const speciate_keywords[] = {"total_inventory", "mobile"};
  static const int speciate_values[] = {
      kOnnxSpeciateTotalInventory, kOnnxSpeciateMobile};
  char *input_file = NULL;
  int speciate = kOnnxSpeciateTotalInventory;
  bool ok;

  if (cjson_speciation == NULL)
  {
    return true;
  }
  if (!cJSON_IsObject(cjson_speciation))
  {
    snprintf(error_message, error_message_size,
             "ONNX config speciation must be an object.");
    return false;
  }
  onnx_config->has_speciation = true;
  if (!ValidateMembers(cjson_speciation, allowed_fields, 4, "speciation",
                       error_message, error_message_size) ||
      !GetRequiredString(cjson_speciation, "engine", "speciation",
                         &onnx_config->speciation_engine, error_message,
                         error_message_size) ||
      !GetOptionalString(cjson_speciation, "description", "speciation", NULL,
                         error_message, error_message_size))
  {
    return false;
  }
  if (cJSON_GetObjectItemCaseSensitive(cjson_speciation, "speciate") == NULL)
  {
    snprintf(error_message, error_message_size,
             "Required property 'speciate' in speciation must be "
             "'total_inventory' or 'mobile'.");
    return false;
  }
  if (!GetOptionalKeyword(cjson_speciation, "speciate", "speciation",
                          speciate_keywords, speciate_values, 2, &speciate,
                          error_message, error_message_size))
  {
    return false;
  }
  onnx_config->speciate = (OnnxAlquimiaSpeciate)speciate;
  /* Case-insensitive, as CreateAlquimiaInterface compares engine names. */
  {
    const char *e = onnx_config->speciation_engine;
    const char *o = "onnx";
    while (*e != '\0' && *o != '\0' && (*e | 0x20) == *o)
    {
      ++e;
      ++o;
    }
    if (*e == '\0' && *o == '\0')
    {
      snprintf(error_message, error_message_size,
               "The speciation engine cannot be ONNX.");
      return false;
    }
  }
  if (!GetRequiredString(cjson_speciation, "input_file", "speciation",
                         &input_file, error_message, error_message_size))
  {
    return false;
  }
  ok = ResolveModelPath(config_path, input_file,
                        &onnx_config->speciation_input_path, error_message,
                        error_message_size);
  free(input_file);
  return ok;
}

/* True when a condition must supply this input's feature. Version 2 inputs
** from speciation, derived quantities or constants are not set by
** conditions, and with a speciation engine the engine sets the aqueous
** totals. */
static bool ConditionMustCover(
    const OnnxAlquimiaConfig *onnx_config,
    const OnnxAlquimiaMapping *input)
{
  if (input->source != kOnnxSourceState)
  {
    return false;
  }
  if (onnx_config->has_speciation &&
      (strcmp(input->alquimia_state, "total_mobile") == 0 ||
       strcmp(input->alquimia_state, "total_immobile") == 0))
  {
    return false;
  }
  return true;
}

/**
 * @brief Verifies that every condition supplies every mapped input feature.
 * @param[in] onnx_config Config containing parsed inputs and conditions.
 * @param[out] error_message Destination for the first validation error.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when all mapped features exist in each condition.
 *
 * Conditions may contain additional features so a shared condition can serve
 * models with different input subsets. Version 2 inputs that conditions do
 * not set are skipped (see ConditionMustCover).
 */
static bool ValidateConditionFeature(
    const OnnxAlquimiaConfig *onnx_config,
    char *error_message,
    size_t error_message_size)
{
  size_t condition_index;
  size_t input_index;

  for (condition_index = 0;
       condition_index < onnx_config->num_conditions;
       ++condition_index)
  {
    const OnnxAlquimiaCondition *condition =
        &onnx_config->conditions[condition_index];
    for (input_index = 0; input_index < onnx_config->num_inputs; ++input_index)
    {
      const char *required_feature = onnx_config->inputs[input_index].feature;
      size_t item_index;
      bool found = false;
      if (!ConditionMustCover(onnx_config, &onnx_config->inputs[input_index]))
      {
        continue;
      }
      for (item_index = 0; item_index < condition->num_items; ++item_index)
      {
        if (strcmp(condition->items[item_index].feature,
                   required_feature) == 0)
        {
          found = true;
          break;
        }
      }
      if (!found)
      {
        snprintf(error_message, error_message_size,
                 "Condition '%s' is missing input feature '%s'.",
                 condition->name, required_feature);
        return false;
      }
    }
  }
  return true;
}

/**
 * @brief Parses optional named JSON initial conditions.
 * @param[in] cjson_conditions Conditions object from the config root.
 * @param[in,out] onnx_config Destination whose condition storage becomes owned.
 * @param[out] error_message Destination for validation or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when all names and numeric feature values are valid.
 */
static bool ParseConditions(
    const cJSON *cjson_conditions,
    OnnxAlquimiaConfig *onnx_config,
    char *error_message,
    size_t error_message_size)
{
  const cJSON *cjson_condition;
  size_t condition_index = 0;
  int condition_count;

  if (cjson_conditions == NULL)
  {
    return true;
  }
  
  /* "conditions": {"<name>": {"<feature>": <number>, or
  **                            "<feature>": {"<state field>": <number>, ...}}} */
  if (!cJSON_IsObject(cjson_conditions))
  {
    snprintf(error_message, error_message_size,
             "ONNX config conditions must be an object.");
    return false;
  }
  if (!ValidateMembers(cjson_conditions, NULL, 0, "conditions",
                            error_message, error_message_size))
  {
    return false;
  } 

  condition_count = cJSON_GetArraySize(cjson_conditions);

  onnx_config->num_conditions = (size_t)condition_count;
  if (condition_count > 0)
  {
    onnx_config->conditions = (OnnxAlquimiaCondition *)calloc(
        (size_t)condition_count, sizeof(*onnx_config->conditions));
    if (onnx_config->conditions == NULL)
    {
      snprintf(error_message, error_message_size,
               "Memory allocation failed for ONNX conditions.");
      return false;
    }
  }

  cJSON_ArrayForEach(cjson_condition, cjson_conditions)
  {
    OnnxAlquimiaCondition *condition =
        &onnx_config->conditions[condition_index];
    const cJSON *cjson_item;
    size_t item_index = 0;
    size_t item_count = 0;

    condition->name = CopyString(cjson_condition->string);
    if (condition->name == NULL)
    {
      snprintf(error_message, error_message_size,
               "Memory allocation failed for an ONNX condition name.");
      return false;
    }

    if (!cJSON_IsObject(cjson_condition))
    {
      snprintf(error_message, error_message_size,
               "Condition '%s' must be an object.", condition->name);
      return false;
    }

    if (!ValidateMembers(cjson_condition, NULL, 0, "condition feature values",
                              error_message, error_message_size))
    {
      return false;
    }

    /* Reserve one assignment per explicit field, or per scalar. */
    cJSON_ArrayForEach(cjson_item, cjson_condition)
    {
      size_t count = 1;
      if (cJSON_IsObject(cjson_item))
      {
        if (!ValidateMembers(cjson_item, NULL, 0, "condition fields",
                                  error_message, error_message_size))
        {
          return false;
        }
        count = (size_t)cJSON_GetArraySize(cjson_item);
        if (count == 0)
        {
          snprintf(error_message, error_message_size,
                   "Feature '%s' in condition '%s' has no fields.",
                   cjson_item->string, condition->name);
          return false;
        }
      }
      item_count += count;
    }
    condition->num_items = item_count;
    if (item_count > 0)
    {
      condition->items = (OnnxAlquimiaConditionItem *)calloc(
          (size_t)item_count, sizeof(*condition->items));
      if (condition->items == NULL)
      {
        snprintf(error_message, error_message_size,
                 "Memory allocation failed for ONNX condition values.");
        return false;
      }
    }
    cJSON_ArrayForEach(cjson_item, cjson_condition)
    {
      /* Nested form names the state field(s) explicitly, e.g.
      ** "Zn": {"total_mobile": 80, "total_immobile": 70}. */
      bool nested = cJSON_IsObject(cjson_item);
      const cJSON *value = nested ? cjson_item->child : cjson_item;
      do
      {
        OnnxAlquimiaConditionItem *item = &condition->items[item_index];
        if (!cJSON_IsNumber(value) || !isfinite(value->valuedouble))
        {
          snprintf(error_message, error_message_size,
                   "Feature '%s' in condition '%s' must be a finite number.",
                   cjson_item->string, condition->name);
          return false;
        }
        item->feature = CopyString(cjson_item->string);
        if (nested)
        {
          item->alquimia_state = CopyString(value->string);
        }
        if (item->feature == NULL || (nested && item->alquimia_state == NULL))
        {
          snprintf(error_message, error_message_size,
                   "Memory allocation failed for an ONNX condition field.");
          return false;
        }
        item->value = value->valuedouble;
        ++item_index;
        value = nested ? value->next : NULL;
      } while (value != NULL);
    }
    ++condition_index;
  }

  return ValidateConditionFeature(
      onnx_config, error_message, error_message_size);
}

/**
 * @brief Reads a complete config file into a null-terminated buffer.
 * @param[in] config_path config filesystem path.
 * @param[out] json_contents Returns newly allocated file json_contents.
 * @param[out] file_length Receives the file length, excluding the terminator.
 * @param[out] error_message Destination for read or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True on success; false after closing the file and freeing partial
 *         storage.
 *
 * This helper owns the FILE for its entire lifetime, keeping file cleanup out
 * of the parser's validation control flow.
 */
static bool ReadConfigJsonContents(
    const char *config_path,
    char **json_contents,
    size_t *file_length,
    char *error_message,
    size_t error_message_size)
{
  FILE *file;
  long file_size;
  size_t bytes_read;

  *json_contents = NULL;
  *file_length = 0;
  file = fopen(config_path, "rb");
  /* Size the buffer by seeking to the end. */
  if (file == NULL || fseek(file, 0, SEEK_END) != 0 ||
      (file_size = ftell(file)) < 0 || fseek(file, 0, SEEK_SET) != 0)
  {
    if (file != NULL)
    {
      fclose(file);
    }
    snprintf(error_message, error_message_size,
             "Unable to read ONNX config: %s", config_path);
    return false;
  }

  *json_contents = (char *)malloc((size_t)file_size + 1);
  if (*json_contents == NULL)
  {
    fclose(file);
    snprintf(error_message, error_message_size,
             "Memory allocation failed while reading ONNX config.");
    return false;
  }
  bytes_read = fread(*json_contents, 1, (size_t)file_size, file);
  fclose(file);
  if (bytes_read != (size_t)file_size)
  {
    free(*json_contents);
    *json_contents = NULL;
    snprintf(error_message, error_message_size,
             "Failed to read the complete ONNX config.");
    return false;
  }

  (*json_contents)[bytes_read] = '\0';
  *file_length = bytes_read;
  return true;
}

/**
 * @brief Validates the root object and populates owned config storage.
 * @param[in] config_path JSON config path used to resolve a relative model entry.
 * @param[in] cjson_root Parsed cJSON root; ownership remains with the caller.
 * @param[in,out] onnx_config Destination for copied paths and mapping specifications.
 * @param[out] error_message Destination for schema or allocation errors.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True when the root satisfies the complete version contract.
 */
static bool PopulateConfig(
    const char *config_path,
    const cJSON *cjson_root,
    OnnxAlquimiaConfig *onnx_config,
    char *error_message,
    size_t error_message_size)
{
  static const char *const allowed_v1_fields[] = {
      "schema_version", "model", "conditions", "inputs", "outputs"};
  static const char *const allowed_v2_fields[] = {
      "schema_version", "model", "conditions", "inputs", "outputs",
      "description", "speciation"};
  const cJSON *cjson_schema_version;
  const cJSON *cjson_model;
  const cJSON *cjson_conditions;
  const cJSON *cjson_inputs;
  const cJSON *cjson_outputs;
  bool is_v2;
  if (!cJSON_IsObject(cjson_root))
  {
    snprintf(error_message, error_message_size,
             "ONNX config root must be an object.");
    return false;
  }
  cjson_schema_version = cJSON_GetObjectItemCaseSensitive(cjson_root, "schema_version");
  if (!cJSON_IsNumber(cjson_schema_version) ||
      (cjson_schema_version->valuedouble != 1.0 &&
       cjson_schema_version->valuedouble != 2.0))
  {
    snprintf(error_message, error_message_size,
             "ONNX config schema_version must be integer 1 or 2.");
    return false;
  }
  is_v2 = cjson_schema_version->valuedouble == 2.0;
  onnx_config->schema_version = is_v2 ? 2 : 1;
  if (!ValidateMembers(cjson_root, is_v2 ? allowed_v2_fields : allowed_v1_fields,
                       is_v2 ? 7 : 5, "config root", error_message,
                       error_message_size))
  {
    return false;
  }

  cjson_model = cJSON_GetObjectItemCaseSensitive(cjson_root, "model");
  cjson_conditions = cJSON_GetObjectItemCaseSensitive(cjson_root, "conditions");
  cjson_inputs = cJSON_GetObjectItemCaseSensitive(cjson_root, "inputs");
  cjson_outputs = cJSON_GetObjectItemCaseSensitive(cjson_root, "outputs");
  if (!cJSON_IsString(cjson_model) || cjson_model->valuestring == NULL ||
      cjson_model->valuestring[0] == '\0')
  {
    snprintf(error_message, error_message_size,
             "ONNX config model must be a nonempty string.");
    return false;
  }
  if (!cJSON_IsArray(cjson_inputs) || !cJSON_IsArray(cjson_outputs))
  {
    snprintf(error_message, error_message_size,
             "ONNX config inputs and outputs must be arrays.");
    return false;
  }
  if (!ResolveModelPath(config_path, cjson_model->valuestring,
                        &onnx_config->model_path, error_message,
                        error_message_size))
  {
    return false;
  }
  if (is_v2)
  {
    /* The speciation block comes first: component and source speciation
    ** depend on it. */
    if (!GetOptionalString(cjson_root, "description", "config root", NULL,
                           error_message, error_message_size) ||
        !ParseSpeciation(config_path,
                         cJSON_GetObjectItemCaseSensitive(cjson_root, "speciation"),
                         onnx_config, error_message, error_message_size) ||
        !ParseMappingsV2(cjson_inputs, false, onnx_config->has_speciation,
                         &onnx_config->inputs, &onnx_config->num_inputs,
                         error_message, error_message_size) ||
        !ParseMappingsV2(cjson_outputs, true, onnx_config->has_speciation,
                         &onnx_config->outputs, &onnx_config->num_outputs,
                         error_message, error_message_size))
    {
      return false;
    }
  }
  /* Input and output arrays share one mapping schema. Conditions are parsed
  ** afterward because their coverage applies only to model inputs. */
  else if (!ParseMappings(cjson_inputs, "input", &onnx_config->inputs,
                          &onnx_config->num_inputs, error_message,
                          error_message_size) ||
           !ParseMappings(cjson_outputs, "output", &onnx_config->outputs,
                          &onnx_config->num_outputs, error_message,
                          error_message_size))
  {
    return false;
  }
  return ParseConditions(cjson_conditions, onnx_config, error_message,
                         error_message_size);
}

/* Frees a mapping array (may be NULL) and its strings. */
static void FreeMappings(
    OnnxAlquimiaMapping *mappings,
    size_t num_mappings)
{
  size_t i;

  for (i = 0; i < num_mappings; ++i)
  {
    free(mappings[i].tensor);
    free(mappings[i].feature);
    free(mappings[i].alquimia_state);
    free(mappings[i].component);
    free(mappings[i].species);
  }
  free(mappings);
}

/**
 * @brief Releases a complete or partially initialized config.
 * @param[in,out] onnx_config config whose owned paths, mappings, and strings are freed.
 *
 * The structure is zeroed after cleanup, making repeated cleanup and setup
 * failure paths safe.
 */
void OnnxAlquimiaFreeConfig(OnnxAlquimiaConfig *onnx_config)
{
  size_t i;
  if (onnx_config == NULL)
  {
    return;
  }
  free(onnx_config->model_path);
  free(onnx_config->speciation_engine);
  free(onnx_config->speciation_input_path);
  for (i = 0; onnx_config->conditions != NULL &&
              i < onnx_config->num_conditions; ++i)
  {
    size_t j;
    free(onnx_config->conditions[i].name);
    for (j = 0; onnx_config->conditions[i].items != NULL &&
                j < onnx_config->conditions[i].num_items; ++j)
    {
      free(onnx_config->conditions[i].items[j].feature);
      free(onnx_config->conditions[i].items[j].alquimia_state);
    }
    free(onnx_config->conditions[i].items);
  }
  free(onnx_config->conditions);
  FreeMappings(onnx_config->inputs, onnx_config->num_inputs);
  FreeMappings(onnx_config->outputs, onnx_config->num_outputs);
  memset(onnx_config, 0, sizeof(*onnx_config));
}

/**
 * @brief Loads and strictly validates a versioned ONNX sidecar config.
 * @param[in] config_path JSON filesystem path.
 * @param[in,out] onnx_config Returns owned model-path and mapping storage on success.
 * @param[out] error_message Destination for the first read, parse, or schema error.
 * @param[in] error_message_size Size of @p error_message in bytes.
 * @return True on success; false after releasing all partial allocations.
 *
 * Parsing is length-aware, requires one complete JSON document, and rejects
 * unknown or duplicate properties. No cJSON-owned pointer escapes this call.
 */
bool OnnxAlquimiaLoadConfig(
    const char *config_path,
    OnnxAlquimiaConfig *onnx_config,
    char *error_message,
    size_t error_message_size)
{
  char *json_contents = NULL;
  size_t bytes_read;
  const char *parse_end = NULL;
  cJSON *cjson_root = NULL;
  bool success;

  memset(onnx_config, 0, sizeof(*onnx_config));
  if (config_path == NULL || config_path[0] == '\0')
  {
    snprintf(error_message, error_message_size,
             "ONNX config file path not provided.");
    return false;
  }
  if (!ReadConfigJsonContents(config_path, &json_contents, &bytes_read,
                              error_message, error_message_size))
  {
    return false;
  }

  /* Requiring the terminator and checking parse_end rejects otherwise-valid
  ** JSON followed by non-whitespace trailing content. */
  cjson_root = cJSON_ParseWithLengthOpts(
      json_contents, bytes_read + 1, &parse_end, true);
  if (cjson_root == NULL || parse_end == NULL ||
      (size_t)(parse_end - json_contents) != bytes_read)
  {
    snprintf(error_message, error_message_size,
             "ONNX config is not valid strict JSON.");
    cJSON_Delete(cjson_root);
    free(json_contents);
    return false;
  }

  success = PopulateConfig(config_path, cjson_root, onnx_config,
                             error_message, error_message_size);
  cJSON_Delete(cjson_root);
  free(json_contents);
  if (!success)
  {
    OnnxAlquimiaFreeConfig(onnx_config);
  }
  return success;
}
