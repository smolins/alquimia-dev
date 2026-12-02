/* -*-  mode: c; c-default-style: "google"; indent-tabs-mode: nil -*- */

/* Private config types and helpers for parsing JSON mappings used by the
** ONNX Alquimia interface. config-owned storage is released after mappings
** are built or initialization fails. */

#ifndef ALQUIMIA_ONNX_ALQUIMIA_CONFIG_H_
#define ALQUIMIA_ONNX_ALQUIMIA_CONFIG_H_

#include <stdbool.h>
#include <stddef.h>

/* Where an input value comes from (schema version 2; version 1 is always state). */
typedef enum {
  kOnnxSourceState = 0,   /* a real AlquimiaState/AlquimiaProperties field */
  kOnnxSourceSpeciation,  /* computed by the speciation engine */
  kOnnxSourceDerived,     /* computed by the ONNX engine from real fields */
  kOnnxSourceConstant     /* a fixed value from the JSON */
} OnnxAlquimiaSource;

/* What a speciation or derived input reads. */
typedef enum {
  kOnnxQuantityNone = 0,
  kOnnxQuantityLog10Activity,
  kOnnxQuantityActivity,
  kOnnxQuantityMolality,
  kOnnxQuantityLog10Molality,
  kOnnxQuantityActivityCoefficient,
  kOnnxQuantityPH,
  /* derived: 1000*porosity*saturation*total_mobile + total_immobile [mol/m^3 bulk] */
  kOnnxQuantityTotalInventory
} OnnxAlquimiaQuantity;

/* Optional change of basis applied before scale/offset/transform. */
typedef enum {
  kOnnxBasisNative = 0,  /* the field's own Alquimia units */
  kOnnxBasisWater,       /* per-bulk value divided by 1000*porosity*saturation */
  kOnnxBasisBulk         /* per-water value multiplied by 1000*porosity*saturation */
} OnnxAlquimiaBasis;

typedef enum {
  kOnnxTransformNone = 0,
  kOnnxTransformLog10,
  kOnnxTransformLn
} OnnxAlquimiaTransform;

/* Which aqueous totals are handed to the speciation engine. */
typedef enum {
  kOnnxSpeciateTotalInventory = 0,  /* T/Vw for components the model conserves */
  kOnnxSpeciateMobile               /* the current total_mobile */
} OnnxAlquimiaSpeciate;

/* Maps one ONNX tensor element to its Alquimia source or destination.
 * Version 1: mobile, immobile, and total_mobile_immobile tensor values are
 * mol/L liquid water; other values use the field's native Alquimia units.
 * Version 2: no implicit conversion; a tensor value is
 * transform(scale * basis(x) + offset), and outputs use the exact inverse. */
typedef struct {
  /* Tensor names the model input or output tensor. */
  char *tensor;
  /* Tensor_element_index selects one flattened tensor element. */
  size_t tensor_element_index;
  /* Feature names the model input or output feature. */
  char *feature;
  /* Version 2 inputs only; outputs are always kOnnxSourceState. */
  OnnxAlquimiaSource source;
  /* Alquimia_state and alquimia_state_index identify its AlquimiaState
   * location. alquimia_state is NULL unless source is state. In version 2
   * the index defaults to 0. */
  char *alquimia_state;
  int alquimia_state_index;
  /* Primary species name used instead of the index (speciation only); or NULL. */
  char *component;
  /* Speciation species name, or NULL (also NULL for quantity pH). */
  char *species;
  OnnxAlquimiaQuantity quantity;
  /* Constant source value. */
  double value;
  /* Unit conversion; defaults native, 1, 0, none. */
  OnnxAlquimiaBasis basis;
  double scale;
  double offset;
  OnnxAlquimiaTransform transform;
  /* Outputs only: set the other phase so the total inventory is conserved. */
  bool conserve_total_inventory;
} OnnxAlquimiaMapping;

/* One condition assignment; nested feature objects are flattened into items. */
typedef struct {
  char *feature;
  /* NULL for scalar shorthand, otherwise the explicit state field. */
  char *alquimia_state;
  /* Native Alquimia units, also for scalar shorthand: total_mobile is mol/L
   * water and total_immobile is mol/m^3 bulk. Conditions do not use tensor units. */
  double value;
} OnnxAlquimiaConditionItem;

/* One condition selected by an exact .cfg initial_condition name. */
typedef struct {
  // Condition name in the .cfg file
  char *name;
  OnnxAlquimiaConditionItem *items;
  size_t num_items;
} OnnxAlquimiaCondition;

/* The input/output tensor would be >=1 */
typedef struct {
  /* 1 or 2. */
  int schema_version;
  char *model_path;
  /* Optional speciation engine (version 2). */
  bool has_speciation;
  char *speciation_engine;
  /* Speciation engine input, resolved relative to the JSON file. */
  char *speciation_input_path;
  OnnxAlquimiaSpeciate speciate;
  /* Optional named initial conditions retained for ProcessCondition. */
  OnnxAlquimiaCondition *conditions;
  size_t num_conditions;
  /* Store the respective input value in the JSON file */
  OnnxAlquimiaMapping *inputs;
  /* Number of the input tensor */
  size_t num_inputs;
  /* Store the respective output value in the JSON file */
  OnnxAlquimiaMapping *outputs;
  /* Number of the output tensor */
  size_t num_outputs;
} OnnxAlquimiaConfig;

/* Parse the JSON file */
bool OnnxAlquimiaLoadConfig(
    /* JSON file path */
    const char *config_path,
    /* Populates the config. On failure, resources are freed internally. 
    ** This can be assigned directly to an OnnxEngine's engine->config;
    ** on success, the interface manages its lifetime and release. */
    OnnxAlquimiaConfig *onnx_config,
    /* Write the error message in the AlquimiaEngineStatus: status*/
    char *error_message,
    /* Specify the error message size */
    size_t error_message_size);

void OnnxAlquimiaFreeConfig(OnnxAlquimiaConfig *config);

#endif /* ALQUIMIA_ONNX_ALQUIMIA_CONFIG_H_ */
