/* -*-  mode: c++; c-default-style: "google"; indent-tabs-mode: nil -*- */

#include "alquimia/phreeqc_alquimia_interface.h"
#include "alquimia/alquimia_memory.h"
#include "alquimia/alquimia_util.h"
#include "alquimia/alquimia_constants.h"
#include "RM_interface_C.h"
/* Name the union in IPhreeqc's VAR struct: anonymous unions are not valid C99
 * and are rejected by -pedantic-errors. */
#define NO_NAMELESS_UNION
#include "IPhreeqc.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Internal state of the PhreeqcRM engine instance, private to this file.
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
  char** aqueous_complex_names;  /* [num_aqueous_complexes] RM species names */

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

/* Unit conversion constants */
static const double kPaPerAtm = 101325.0;
static const double kBarPerAtm = 1.01325;
static const double kKgM3PerGCm3 = 1000.0;
static const double kLitersRVPerM3Bulk = 1000.0;
static const double kCm3PerLiterRV = 1000.0;
static const double kPhreeqcInactiveSentinel = 1.0e29;

/* Growable string buffer for constructing SELECTED_OUTPUT / USER_PUNCH blocks */
typedef struct {
  char* data;
  size_t len;
  size_t cap;
} PhreeqcStringBuffer;

static bool InitStringBuffer(PhreeqcStringBuffer* buf, size_t initial_cap) {
  buf->cap = (initial_cap > 256) ? initial_cap : 256;
  buf->len = 0;
  buf->data = (char*)malloc(buf->cap);
  if (buf->data == NULL) {
    buf->cap = 0;
    return false;
  }
  buf->data[0] = '\0';
  return true;
}

static void FreeStringBuffer(PhreeqcStringBuffer* buf) {
  free(buf->data);
  buf->data = NULL;
  buf->len = 0;
  buf->cap = 0;
}

static bool AppendFormat(PhreeqcStringBuffer* buf, const char* fmt, ...) {
  if (buf->data == NULL) return false;
  va_list args;
  va_start(args, fmt);
  va_list args_copy;
  va_copy(args_copy, args);
  int needed = vsnprintf(NULL, 0, fmt, args);
  va_end(args);
  if (needed < 0) {
    va_end(args_copy);
    return false;
  }
  size_t required = buf->len + (size_t)needed + 1;
  if (required > buf->cap) {
    size_t new_cap = buf->cap;
    while (new_cap < required) {
      new_cap *= 2;
    }
    char* new_data = (char*)realloc(buf->data, new_cap);
    if (new_data == NULL) {
      va_end(args_copy);
      return false;
    }
    buf->data = new_data;
    buf->cap = new_cap;
  }
  vsnprintf(buf->data + buf->len, buf->cap - buf->len, fmt, args_copy);
  va_end(args_copy);
  buf->len += (size_t)needed;
  return true;
}

static void FreeStringArray(char*** arr_ptr, int count) {
  if (arr_ptr == NULL || *arr_ptr == NULL) return;
  for (int i = 0; i < count; ++i) {
    free((*arr_ptr)[i]);
  }
  free(*arr_ptr);
  *arr_ptr = NULL;
}

static void FreePhreeqcEngineState(PhreeqcRMEngineState* engine) {
  if (engine == NULL) return;
  FreeStringArray(&engine->primary_names, engine->num_primary);
  free(engine->primary_species_idx);
  free(engine->secondary_species_idx);
  FreeStringArray(&engine->aqueous_complex_names, engine->num_aqueous_complexes);
  FreeStringArray(&engine->mineral_names, engine->num_minerals);
  free(engine->mineral_is_kinetic);
  FreeStringArray(&engine->aqueous_kinetic_names, engine->num_aqueous_kinetics);
  FreeStringArray(&engine->surface_site_names, engine->num_surface_sites);
  FreeStringArray(&engine->ion_exchange_names, engine->num_ion_exchange_sites);
  FreeStringArray(&engine->gas_names, engine->num_gases);
  free(engine->mineral_vm0);
  free(engine->sorbed_coefs);
  free(engine->sorbed_species_z);
  free(engine->sorbed_species_comp);
  FreeStringArray(&engine->sorbed_species_names, engine->num_sorbed_species);
  FreeStringArray(&engine->sorbed_comp_sites, engine->num_sorbed_comps);
  FreeStringArray(&engine->sorbed_comp_charges, engine->num_sorbed_comps);
  FreeStringArray(&engine->defined_comps, engine->num_defined_comps);
  free(engine);
}

/* Release a partially set-up engine. With a message, also set the status. */
static void AbortSetup(PhreeqcRMEngineState* engine, AlquimiaEngineStatus* status,
                       const char* msg) {
  if (msg != NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength, "phreeqc_alquimia_setup: %s", msg);
  }
  RM_Destroy(engine->rm_id);
  FreePhreeqcEngineState(engine);
}

static const char* const kOutOfMemory = "Out of memory.";

static bool StringArrayContains(char* const* arr, int count, const char* target) {
  for (int i = 0; i < count; ++i) {
    if (arr[i] != NULL && AlquimiaCaseInsensitiveStringCompare(arr[i], target)) {
      return true;
    }
  }
  return false;
}

static bool EndsWithGasSuffix(const char* name) {
  size_t len = strlen(name);
  if (len < 3) return false;
  const char* tail = name + (len - 3);
  return (strcmp(tail, "(g)") == 0 || strcmp(tail, "(G)") == 0);
}

/* Set status from a failed PhreeqcRM call, appending PHREEQC's error text. For
 * RM_RunCells the cause is only in the error string of worker 0 (the sole worker). */
static void SetRMError(AlquimiaEngineStatus* status, int rm_id, int code,
                       const char* what) {
  char rm_msg[1024];
  rm_msg[0] = '\0';
  RM_GetErrorString(rm_id, rm_msg, (int)sizeof(rm_msg));
  const char* worker_msg = GetErrorString(RM_GetIPhreeqcId(rm_id, 0));
  status->error = code;
  snprintf(status->message, kAlquimiaMaxStringLength, "%s %s%s", what,
           (worker_msg != NULL) ? worker_msg : "", rm_msg);
}

static bool FileExists(const char* path) {
  FILE* fp = fopen(path, "rb");
  if (fp == NULL) return false;
  fclose(fp);
  return true;
}

/* Replace worker cell 0 with the definitions numbered cond in InitialPhreeqc (SOLUTION
 * and every reactant with that number). */
static int LoadConditionIntoCell(int rm_id, int cond, const char* fn,
                                 AlquimiaEngineStatus* status) {
  char what[256];
  int rm_status = RM_RunString(rm_id, 1, 0, 0, "DELETE; -cell 0\n");
  if (rm_status < 0) {
    snprintf(what, sizeof(what), "%s: DELETE of cell 0 failed:", fn);
    SetRMError(status, rm_id, rm_status, what);
    return rm_status;
  }
  int module_cell = 0;
  rm_status = RM_InitialPhreeqcCell2Module(rm_id, cond, &module_cell, 1);
  if (rm_status < 0) {
    snprintf(what, sizeof(what),
             "%s: RM_InitialPhreeqcCell2Module failed for condition %d:", fn, cond);
    SetRMError(status, rm_id, rm_status, what);
  }
  return rm_status;
}

/* Read a PHREEQC input file, extract any top-level DATABASE directive (resolving
 * paths relative to input_filename's directory so the same file works in both
 * standalone PHREEQC and PhreeqcRM), load the database via RM_LoadDatabase,
 * and execute the remaining input via RM_RunString. */
static int LoadDatabaseAndRunInputFile(int rm_id,
                                       const char* input_filename,
                                       AlquimiaEngineStatus* status) {
  FILE* fp = fopen(input_filename, "rb");
  if (fp == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Unable to open input file '%s'.", input_filename);
    return -1;
  }

  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Unable to seek input file '%s'.", input_filename);
    return -1;
  }
  long file_len = ftell(fp);
  if (file_len < 0 || fseek(fp, 0, SEEK_SET) != 0) {
    fclose(fp);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Unable to read length of '%s'.", input_filename);
    return -1;
  }

  char* raw_buf = (char*)malloc((size_t)file_len + 1);
  if (raw_buf == NULL) {
    fclose(fp);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Out of memory reading '%s'.", input_filename);
    return -1;
  }
  size_t nread = fread(raw_buf, 1, (size_t)file_len, fp);
  fclose(fp);
  raw_buf[nread] = '\0';

  /* Extract directory prefix of input_filename for relative DATABASE paths */
  char input_dir[1024];
  input_dir[0] = '\0';
  const char* last_slash = strrchr(input_filename, '/');
  if (last_slash != NULL) {
    size_t dir_len = (size_t)(last_slash - input_filename);
    if (dir_len >= sizeof(input_dir)) dir_len = sizeof(input_dir) - 1;
    memcpy(input_dir, input_filename, dir_len);
    input_dir[dir_len] = '\0';
  }

  char db_path[1024];
  db_path[0] = '\0';
  bool has_inline_master_species = false;

  PhreeqcStringBuffer cleaned_input;
  if (!InitStringBuffer(&cleaned_input, nread + 64)) {
    free(raw_buf);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Out of memory preparing input buffer.");
    return -1;
  }

  /* PHREEQC writes each warning to stderr on every call, i.e. per cell and step.
   * Turn warnings off by default; a PRINT -warnings n in the input turns them on. */
  AppendFormat(&cleaned_input, "PRINT\n  -warnings 0\n");

  /* Scan line by line: extract DATABASE <path> (commenting it out for IPhreeqc) */
  const char* line = raw_buf;
  while (*line != '\0') {
    const char* eol = strchr(line, '\n');
    size_t line_len = (eol != NULL) ? (size_t)(eol - line) : strlen(line);

    const char* p = line;
    const char* line_end = line + line_len;
    while (p < line_end && (*p == ' ' || *p == '\t')) ++p;

    bool is_db_line = false;
    if ((size_t)(line_end - p) >= 8) {
      char kw[9];
      memcpy(kw, p, 8);
      kw[8] = '\0';
      if (AlquimiaCaseInsensitiveStringCompare(kw, "DATABASE") &&
          (p + 8 == line_end || isspace((unsigned char)p[8]))) {
        is_db_line = true;
        const char* arg = p + 8;
        while (arg < line_end && isspace((unsigned char)*arg)) ++arg;
        const char* arg_end = line_end;
        while (arg_end > arg &&
               (isspace((unsigned char)*(arg_end - 1)) || *(arg_end - 1) == '\r')) {
          --arg_end;
        }
        /* Strip optional surrounding quotes */
        if ((arg_end - arg) >= 2 &&
            ((*arg == '"' && *(arg_end - 1) == '"') ||
             (*arg == '\'' && *(arg_end - 1) == '\''))) {
          ++arg;
          --arg_end;
        }
        size_t plen = (size_t)(arg_end - arg);
        if (plen > 0 && plen < sizeof(db_path)) {
          memcpy(db_path, arg, plen);
          db_path[plen] = '\0';
        }
      }
    }
    if (!is_db_line && (size_t)(line_end - p) >= 23) {
      char kw23[24];
      memcpy(kw23, p, 23);
      kw23[23] = '\0';
      if (AlquimiaCaseInsensitiveStringCompare(kw23, "SOLUTION_MASTER_SPECIES")) {
        has_inline_master_species = true;
      }
    }

    if (is_db_line) {
      AppendFormat(&cleaned_input, "# ");
    }
    AppendFormat(&cleaned_input, "%.*s\n", (int)line_len, line);

    if (eol == NULL) break;
    line = eol + 1;
  }

  free(raw_buf);

  /* Resolve the database: relative to the input file's directory if it exists there,
   * else as given (absolute or CWD-relative). A file with no DATABASE line must define
   * its own SOLUTION_MASTER_SPECIES and is then loaded as its own database. */
  char resolved_db[2048];
  if (db_path[0] != '\0') {
    snprintf(resolved_db, sizeof(resolved_db), "%s/%s", input_dir, db_path);
    if (db_path[0] == '/' || input_dir[0] == '\0' || !FileExists(resolved_db)) {
      snprintf(resolved_db, sizeof(resolved_db), "%s", db_path);
    }
  } else if (has_inline_master_species) {
    snprintf(resolved_db, sizeof(resolved_db), "%s", input_filename);
  } else {
    FreeStringBuffer(&cleaned_input);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: '%s' has no DATABASE line (and no "
             "SOLUTION_MASTER_SPECIES of its own).", input_filename);
    return -1;
  }
  if (!FileExists(resolved_db)) {
    FreeStringBuffer(&cleaned_input);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Database '%s' not found.", resolved_db);
    return -1;
  }

  int db_status = RM_LoadDatabase(rm_id, resolved_db);
  if (db_status < 0) {
    FreeStringBuffer(&cleaned_input);
    SetRMError(status, rm_id, db_status, "phreeqc_alquimia_setup: RM_LoadDatabase failed:");
    return db_status;
  }

  int run_status = RM_RunString(rm_id, 1, 1, 1, cleaned_input.data);
  FreeStringBuffer(&cleaned_input);
  if (run_status < 0) {
    SetRMError(status, rm_id, run_status, "phreeqc_alquimia_setup: RM_RunString failed:");
    return run_status;
  }

  return 0;
}

/* Identify the primary (master) species of each component by asking PHREEQC.
 * A primary master species is defined by an identity reaction (e.g. CO3-2 = CO3-2),
 * so its log K is 0, and it contains exactly one element besides H and O. PHREEQC
 * always uses H+ for H and H2O for O. The query runs once on the Utility instance,
 * which already holds the database and input definitions. Fills
 * engine->primary_species_idx (-1 for H2O and Charge). */
static int FindPrimarySpecies(PhreeqcRMEngineState* engine,
                              char* const* species_names,
                              AlquimiaEngineStatus* status) {
  int util_id = RM_GetIPhreeqcId(engine->rm_id, RM_GetThreadCount(engine->rm_id) + 1);
  PhreeqcStringBuffer input;
  if (util_id < 0 || !InitStringBuffer(&input, 4096)) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Unable to access the PhreeqcRM Utility instance.");
    return -1;
  }

  /* For species i, punch the element it is the primary species of, or "" */
  bool ok = AppendFormat(&input, "SELECTED_OUTPUT 334\n  -reset false\nUSER_PUNCH 334\n  -headings");
  for (int i = 0; i < engine->total_species && ok; ++i) {
    ok = AppendFormat(&input, " s_%d", i);
  }
  ok = ok && AppendFormat(&input, "\n  -start\n");
  int line_no = 10;
  for (int i = 0; i < engine->total_species && ok; ++i) {
    const char* sp = species_names[i];
    const char* not_h_o =
        "(elt$(j) <> \"H\" AND elt$(j) <> \"O\" AND elt$(j) <> \"charge\")";
    ok = AppendFormat(&input,
                      "%d t$ = SPECIES_FORMULA$(\"%s\", cnt, elt$, coef)\n"
                      "%d e$ = \"\"\n"
                      "%d k = 0\n"
                      "%d FOR j = 1 TO cnt\n"
                      "%d IF %s THEN k = k + 1\n"
                      "%d IF %s THEN e$ = elt$(j)\n"
                      "%d NEXT j\n"
                      "%d IF (k <> 1 OR ABS(LK_SPECIES(\"%s\")) > 1e-12) THEN e$ = \"\"\n"
                      "%d PUNCH e$\n",
                      line_no, sp, line_no + 1, line_no + 2, line_no + 3,
                      line_no + 4, not_h_o, line_no + 5, not_h_o, line_no + 6,
                      line_no + 7, sp, line_no + 8);
    line_no += 10;
  }
  ok = ok && AppendFormat(&input, "  -end\nSOLUTION 1\nEND\n");

  if (!ok || RunString(util_id, input.data) != 0) {
    FreeStringBuffer(&input);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Primary species query failed: %s",
             ok ? GetErrorString(util_id) : "out of memory");
    return -1;
  }
  FreeStringBuffer(&input);
  SetCurrentSelectedOutputUserNumber(util_id, 334);

  for (int c = 0; c < engine->num_primary; ++c) {
    const char* comp = engine->primary_names[c];
    int match = -1;
    int num_matches = 0;
    for (int i = 0; i < engine->total_species; ++i) {
      bool is_primary;
      if (strcmp(comp, "H") == 0) {
        is_primary = (strcmp(species_names[i], "H+") == 0);
      } else if (strcmp(comp, "O") == 0) {
        is_primary = (strcmp(species_names[i], "H2O") == 0);
      } else {
        int vtype = TT_EMPTY;
        double dval = 0.0;
        char sval[256] = "";
        GetSelectedOutputValue2(util_id, 1, i, &vtype, &dval, sval, sizeof(sval));
        is_primary = (vtype == TT_STRING && strcmp(sval, comp) == 0);
      }
      if (is_primary) {
        match = i;
        ++num_matches;
      }
    }
    bool has_no_species = (strcmp(comp, "Charge") == 0 || strcmp(comp, "H2O") == 0);
    if (!has_no_species && num_matches != 1) {
      status->error = kAlquimiaErrorEngineIntegrity;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: Found %d primary species for component '%s' (expected 1).",
               num_matches, comp);
      return -1;
    }
    engine->primary_species_idx[c] = has_no_species ? -1 : match;
  }
  return 0;
}

static void SetRestartUnsupported(PhreeqcRMEngineState* engine, const char* why) {
  if (engine->restart_unsupported[0] == '\0') {
    snprintf(engine->restart_unsupported, sizeof(engine->restart_unsupported), "%s", why);
  }
}

/* Read the reactant definitions held by InitialPhreeqc from a DUMP. Records in
 * engine->defined_comps which components each definition number has ("n KEYWORD name"),
 * so a rebuild only modifies components the cell's condition defines, and, per definition,
 * the formula of each exchange / surface component ("n KEYWORD SITE site formula"), which
 * is what the _MODIFY keywords match on. A component belongs to the site element found in
 * its -totals (-component Hfo_wOH has Hfo_w); the same site may be written with different
 * formulas in different definitions (Hfo_w, Hfo_wOH). */
static void ReadInitialDefinitions(PhreeqcRMEngineState* engine) {
  int ip_id = RM_GetIPhreeqcId(engine->rm_id, RM_GetThreadCount(engine->rm_id));
  if (ip_id < 0) {
    SetRestartUnsupported(engine, "InitialPhreeqc instance not available");
    return;
  }
  SetDumpStringOn(ip_id, 1);
  int rc = RunString(ip_id,
                     "DUMP\n  -equilibrium_phases\n  -exchange\n  -surface\n"
                     "  -kinetics\n  -gas_phase\nEND\n");
  const char* dump = (rc == 0) ? GetDumpString(ip_id) : NULL;
  char* text = AlquimiaStringDup(dump != NULL ? dump : "");
  SetDumpStringOn(ip_id, 0);
  if (rc != 0 || text == NULL) {
    SetRestartUnsupported(engine, "DUMP of the reactant definitions failed");
    free(text);
    return;
  }

  int capacity = 0;
  char keyword[64] = "";
  int number = 0;
  char formula[256] = "";
  int comp_indent = -1;
  bool in_totals = false;
  for (char* line = strtok(text, "\n"); line != NULL; line = strtok(NULL, "\n")) {
    int indent = 0;
    while (line[indent] == ' ' || line[indent] == '\t') ++indent;
    const char* p = line + indent;
    const char* raw = strstr(p, "_RAW");
    if (raw != NULL && *p != '-' && *p != '#') {
      size_t len = (size_t)(raw - p);
      if (len >= sizeof(keyword)) len = sizeof(keyword) - 1;
      memcpy(keyword, p, len);
      keyword[len] = '\0';
      number = atoi(raw + 4);
      formula[0] = '\0';
      comp_indent = -1;
      in_totals = false;
      continue;
    }
    if (strncmp(p, "-dl_type", 8) == 0 && atoi(p + 8) != 0) {
      SetRestartUnsupported(engine, "surfaces with an explicit diffuse layer");
    }
    if (strncmp(p, "-component", 10) == 0) {
      formula[0] = '\0';
      sscanf(p + 10, "%255s", formula);
      comp_indent = indent;
      in_totals = false;
      if (engine->num_defined_comps == capacity) {
        capacity = (capacity == 0) ? 16 : 2 * capacity;
        char** grown = (char**)realloc(engine->defined_comps, (size_t)capacity * sizeof(char*));
        if (grown == NULL) {
          SetRestartUnsupported(engine, "out of memory reading the definitions");
          free(text);
          return;
        }
        engine->defined_comps = grown;
      }
      char entry[400];
      snprintf(entry, sizeof(entry), "%d %s %s", number, keyword, formula);
      engine->defined_comps[engine->num_defined_comps++] = AlquimiaStringDup(entry);
      continue;
    }
    bool sorbed = (strcmp(keyword, "EXCHANGE") == 0 || strcmp(keyword, "SURFACE") == 0);
    if (sorbed && formula[0] != '\0' && indent > comp_indent && strncmp(p, "-totals", 7) == 0) {
      in_totals = true;
      continue;
    }
    if (in_totals && (indent <= comp_indent || *p == '-' || *p == '#')) {
      in_totals = false;
    }
    if (!in_totals) continue;
    char elt[256] = "";
    sscanf(p, "%255s", elt);
    for (int c = 0; c < engine->num_sorbed_comps; ++c) {
      if (strcmp(engine->sorbed_comp_sites[c], elt) != 0) continue;
      if (engine->num_defined_comps == capacity) {
        capacity = (capacity == 0) ? 16 : 2 * capacity;
        char** grown = (char**)realloc(engine->defined_comps, (size_t)capacity * sizeof(char*));
        if (grown == NULL) {
          SetRestartUnsupported(engine, "out of memory reading the definitions");
          free(text);
          return;
        }
        engine->defined_comps = grown;
      }
      char entry[600];
      snprintf(entry, sizeof(entry), "%d %s SITE %s %s", number, keyword, elt, formula);
      engine->defined_comps[engine->num_defined_comps++] = AlquimiaStringDup(entry);
    }
  }
  free(text);
}

/* Formula of the component holding `site` in definition `number` of `keyword`
 * (EXCHANGE or SURFACE), or NULL if that definition has no such component */
static const char* SiteFormula(const PhreeqcRMEngineState* engine, int number,
                               const char* keyword, const char* site) {
  char prefix[400];
  int len = snprintf(prefix, sizeof(prefix), "%d %s SITE %s ", number, keyword, site);
  for (int i = 0; i < engine->num_defined_comps; ++i) {
    if (strncmp(engine->defined_comps[i], prefix, (size_t)len) == 0) {
      return engine->defined_comps[i] + len;
    }
  }
  return NULL;
}

/* True if definition `number` of `keyword` (e.g. KINETICS) has component `name` */
static bool IsDefined(const PhreeqcRMEngineState* engine, int number, const char* keyword,
                      const char* name) {
  char entry[400];
  snprintf(entry, sizeof(entry), "%d %s %s", number, keyword, name);
  return StringArrayContains(engine->defined_comps, engine->num_defined_comps, entry);
}

/* Columns of the sorbed species formula table: components, then site elements */
static int SorbedColumns(const PhreeqcRMEngineState* engine) {
  return engine->num_primary + engine->num_sorbed_comps;
}

static const char* SorbedColumnName(const PhreeqcRMEngineState* engine, int e) {
  return (e < engine->num_primary) ? engine->primary_names[e]
                                   : engine->sorbed_comp_sites[e - engine->num_primary];
}

/* Collect what RebuildCell needs: the molar volume of each mineral and, for every
 * exchange and surface species, its formula, charge and component. Problems that only
 * affect rebuilding are recorded in engine->restart_unsupported, not reported as errors. */
static int DiscoverRestartInfo(PhreeqcRMEngineState* engine, AlquimiaEngineStatus* status) {
  char name_buf[256];
  int n_ex = RM_GetExchangeSpeciesCount(engine->rm_id);
  int n_su = RM_GetSurfaceSpeciesCount(engine->rm_id);
  if (n_ex < 0) n_ex = 0;
  if (n_su < 0) n_su = 0;
  int n = n_ex + n_su;

  if (RM_GetSolidSolutionComponentsCount(engine->rm_id) > 0) {
    SetRestartUnsupported(engine, "solid solutions");
  }

  if (engine->num_minerals > 0) {
    engine->mineral_vm0 = (double*)calloc((size_t)engine->num_minerals, sizeof(double));
  }
  engine->num_sorbed_species = n;
  char** charges = NULL;
  char** sites = NULL;
  if (n > 0) {
    engine->sorbed_species_names = (char**)calloc((size_t)n, sizeof(char*));
    engine->sorbed_species_comp = (int*)calloc((size_t)n, sizeof(int));
    engine->sorbed_species_z = (double*)calloc((size_t)n, sizeof(double));
    engine->sorbed_comp_sites = (char**)calloc((size_t)n, sizeof(char*));
    engine->sorbed_comp_charges = (char**)calloc((size_t)n, sizeof(char*));
    sites = (char**)calloc((size_t)n, sizeof(char*));
    charges = (char**)calloc((size_t)n, sizeof(char*));
  }
  if ((engine->num_minerals > 0 && engine->mineral_vm0 == NULL) ||
      (n > 0 && (engine->sorbed_species_names == NULL || engine->sorbed_species_comp == NULL ||
                 engine->sorbed_species_z == NULL ||
                 engine->sorbed_comp_sites == NULL ||
                 engine->sorbed_comp_charges == NULL || sites == NULL || charges == NULL))) {
    FreeStringArray(&sites, n);
    FreeStringArray(&charges, n);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Out of memory collecting restart information.");
    return -1;
  }

  /* Species names, their site element, and (surfaces) the charge name */
  for (int i = 0; i < n; ++i) {
    bool is_ex = (i < n_ex);
    int j = is_ex ? i : i - n_ex;
    name_buf[0] = '\0';
    if (is_ex) RM_GetExchangeSpeciesName(engine->rm_id, j, name_buf, (int)sizeof(name_buf));
    else RM_GetSurfaceSpeciesName(engine->rm_id, j, name_buf, (int)sizeof(name_buf));
    engine->sorbed_species_names[i] = AlquimiaStringDup(name_buf);
    name_buf[0] = '\0';
    if (is_ex) RM_GetExchangeName(engine->rm_id, j, name_buf, (int)sizeof(name_buf));
    else RM_GetSurfaceType(engine->rm_id, j, name_buf, (int)sizeof(name_buf));
    sites[i] = AlquimiaStringDup(name_buf);
    if (!is_ex) {
      name_buf[0] = '\0';
      RM_GetSurfaceName(engine->rm_id, j, name_buf, (int)sizeof(name_buf));
      charges[i] = AlquimiaStringDup(name_buf);
    }
  }

  /* Components: one per site element */
  for (int i = 0; i < n; ++i) {
    int c = 0;
    while (c < engine->num_sorbed_comps && strcmp(engine->sorbed_comp_sites[c], sites[i]) != 0) {
      ++c;
    }
    if (c == engine->num_sorbed_comps) {
      engine->sorbed_comp_sites[c] = AlquimiaStringDup(sites[i]);
      engine->sorbed_comp_charges[c] = (charges[i] != NULL) ? AlquimiaStringDup(charges[i]) : NULL;
      engine->num_sorbed_comps++;
    }
    engine->sorbed_species_comp[i] = c;
  }
  FreeStringArray(&sites, n);
  FreeStringArray(&charges, n);

  /* Formula table: one row per sorbed species, columns are the components (Ca, H, O, ...)
   * followed by the site elements (X, Hfo_w, ...) */
  int ncols = SorbedColumns(engine);
  if (n > 0) {
    engine->sorbed_coefs = (double*)calloc((size_t)n * (size_t)ncols, sizeof(double));
    if (engine->sorbed_coefs == NULL) {
      status->error = kAlquimiaErrorEngineIntegrity;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: Out of memory storing sorbed species formulas.");
      return -1;
    }
  }

  /* Molar volumes and species formulas from the Utility instance */
  if (engine->num_minerals > 0 || n > 0) {
    int util_id = RM_GetIPhreeqcId(engine->rm_id, RM_GetThreadCount(engine->rm_id) + 1);
    PhreeqcStringBuffer input;
    if (util_id < 0 || !InitStringBuffer(&input, 4096)) {
      status->error = kAlquimiaErrorEngineIntegrity;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: Unable to access the PhreeqcRM Utility instance.");
      return -1;
    }
    bool ok = AppendFormat(&input, "SELECTED_OUTPUT 335\n  -reset false\nUSER_PUNCH 335\n  -headings");
    for (int i = 0; i < engine->num_minerals + n && ok; ++i) {
      ok = AppendFormat(&input, " c_%d", i);
    }
    ok = ok && AppendFormat(&input, "\n  -start\n");
    int line_no = 10;
    for (int m = 0; m < engine->num_minerals && ok; ++m) {
      ok = AppendFormat(&input, "%d PUNCH PHASE_VM(\"%s\")\n", line_no, engine->mineral_names[m]);
      line_no += 10;
    }
    for (int i = 0; i < n && ok; ++i) {
      ok = AppendFormat(&input,
                        "%d t$ = SPECIES_FORMULA$(\"%s\", cnt, elt$, coef)\n"
                        "%d f$ = \"\"\n"
                        "%d FOR j = 1 TO cnt\n"
                        "%d f$ = f$ + elt$(j) + \" \" + STR$(coef(j)) + \" \"\n"
                        "%d NEXT j\n"
                        "%d PUNCH f$\n",
                        line_no, engine->sorbed_species_names[i], line_no + 1, line_no + 2,
                        line_no + 3, line_no + 4, line_no + 5);
      line_no += 10;
    }
    ok = ok && AppendFormat(&input, "  -end\nSOLUTION 1\nEND\n");
    if (!ok || RunString(util_id, input.data) != 0) {
      FreeStringBuffer(&input);
      status->error = kAlquimiaErrorEngineIntegrity;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: Molar volume / sorbed species query failed: %s",
               ok ? GetErrorString(util_id) : "out of memory");
      return -1;
    }
    FreeStringBuffer(&input);
    SetCurrentSelectedOutputUserNumber(util_id, 335);

    for (int m = 0; m < engine->num_minerals; ++m) {
      int vtype = TT_EMPTY;
      double dval = 0.0;
      char sval[64] = "";
      GetSelectedOutputValue2(util_id, 1, m, &vtype, &dval, sval, sizeof(sval));
      engine->mineral_vm0[m] = (vtype == TT_DOUBLE && dval > 0.0) ? dval : 0.0;
    }
    for (int i = 0; i < n; ++i) {
      int vtype = TT_EMPTY;
      double dval = 0.0;
      char sval[1024] = "";
      GetSelectedOutputValue2(util_id, 1, engine->num_minerals + i, &vtype, &dval, sval,
                              sizeof(sval));
      /* "elt coef elt coef ..." -> row i of the formula table (charge kept apart) */
      double* row = &engine->sorbed_coefs[i * ncols];
      int nonzero = 0;
      for (char* elt = strtok(sval, " "); elt != NULL; elt = strtok(NULL, " ")) {
        char* coef = strtok(NULL, " ");
        if (coef == NULL) break;
        if (strcmp(elt, "charge") == 0) {
          engine->sorbed_species_z[i] = atof(coef);
          continue;
        }
        int e = 0;
        while (e < ncols && strcmp(SorbedColumnName(engine, e), elt) != 0) ++e;
        if (e == ncols) {
          SetRestartUnsupported(engine, "a sorbed species with an element that is not a component");
          break;
        }
        row[e] = atof(coef);
        ++nonzero;
      }
      /* The exchange master species (e.g. X-, only the site element) does not hold any
       * amount in PHREEQC (SYS("ex") skips it too); leave it out of the totals. */
      int site_col = engine->num_primary + engine->sorbed_species_comp[i];
      if (i < n_ex && nonzero == 1 && row[site_col] != 0.0) {
        row[site_col] = 0.0;
        engine->sorbed_species_z[i] = 0.0;
      }
    }
  }

  ReadInitialDefinitions(engine);
  return 0;
}

/* Build SELECTED_OUTPUT 333 and USER_PUNCH 333 on workers for deterministic readout */
static bool ConfigureSelectedOutput(PhreeqcRMEngineState* engine) {
  PhreeqcStringBuffer headings;
  PhreeqcStringBuffer code;
  if (!InitStringBuffer(&headings, 512) || !InitStringBuffer(&code, 1024)) {
    FreeStringBuffer(&headings);
    FreeStringBuffer(&code);
    return false;
  }

  int line_no = 10;
  int col_count = 0;
  bool ok = true;

  /* 1. pH */
  ok = ok && AppendFormat(&headings, "pH");
  ok = ok && AppendFormat(&code, "%d PUNCH -LA(\"H+\")\n", line_no);
  line_no += 10;
  col_count += 1;

  /* 2. Minerals (4 columns each: moles, delta_moles, molar_volume_cm3_mol, SI) */
  for (int m = 0; m < engine->num_minerals; ++m) {
    const char* mname = engine->mineral_names[m];
    const char* fn_moles = engine->mineral_is_kinetic[m] ? "KIN" : "EQUI";
    const char* fn_delta = engine->mineral_is_kinetic[m] ? "KIN_DELTA" : "EQUI_DELTA";
    ok = ok && AppendFormat(&headings, " m_%d_mol m_%d_dmol m_%d_vm m_%d_si", m, m, m, m);
    ok = ok && AppendFormat(&code, "%d PUNCH %s(\"%s\"), %s(\"%s\"), PHASE_VM(\"%s\"), SI(\"%s\")\n",
                            line_no, fn_moles, mname, fn_delta, mname, mname, mname);
    line_no += 10;
    col_count += 4;
  }

  /* 3. Non-mineral aqueous kinetics (1 column each: delta_moles) */
  for (int k = 0; k < engine->num_aqueous_kinetics; ++k) {
    ok = ok && AppendFormat(&headings, " kin_%d_dmol", k);
    ok = ok && AppendFormat(&code, "%d PUNCH KIN_DELTA(\"%s\")\n",
                            line_no, engine->aqueous_kinetic_names[k]);
    line_no += 10;
    col_count += 1;
  }

  /* 4. Unique surface sites (1 column each: total site moles in 1 L RV) */
  for (int s = 0; s < engine->num_surface_sites; ++s) {
    ok = ok && AppendFormat(&headings, " surf_%d_mol", s);
    ok = ok && AppendFormat(&code, "%d PUNCH TOT(\"%s\") * TOT(\"water\")\n",
                            line_no, engine->surface_site_names[s]);
    line_no += 10;
    col_count += 1;
  }

  /* 5. Unique ion-exchange sites (1 column each: total site moles in 1 L RV) */
  for (int x = 0; x < engine->num_ion_exchange_sites; ++x) {
    ok = ok && AppendFormat(&headings, " exch_%d_mol", x);
    ok = ok && AppendFormat(&code, "%d PUNCH TOT(\"%s\") * TOT(\"water\")\n",
                            line_no, engine->ion_exchange_names[x]);
    line_no += 10;
    col_count += 1;
  }

  /* 6. Sorbed totals per primary component (1 column each when num_sorbed > 0) */
  if (engine->num_sorbed > 0) {
    for (int c = 0; c < engine->num_primary; ++c) {
      const char* cname = engine->primary_names[c];
      ok = ok && AppendFormat(&headings, " sorb_%d_mol", c);
      if (AlquimiaCaseInsensitiveStringCompare(cname, "Charge") ||
          AlquimiaCaseInsensitiveStringCompare(cname, "H2O")) {
        ok = ok && AppendFormat(&code, "%d PUNCH 0.0\n", line_no);
        line_no += 10;
      } else {
        ok = ok && AppendFormat(
            &code,
            "%d t_sys = SYS(\"%s\", n_sys, nm_sys$, tp_sys$, m_sys)\n"
            "%d sorb_mol = 0.0\n"
            "%d FOR i_sys = 1 TO n_sys\n"
            "%d   IF (tp_sys$(i_sys) = \"ex\" OR tp_sys$(i_sys) = \"surf\" OR tp_sys$(i_sys) = \"diff\") THEN sorb_mol = sorb_mol + m_sys(i_sys)\n"
            "%d NEXT i_sys\n"
            "%d PUNCH sorb_mol\n",
            line_no, cname,
            line_no + 1,
            line_no + 2,
            line_no + 3,
            line_no + 4,
            line_no + 5);
        line_no += 10;
      }
      col_count += 1;
    }
  }

  /* 7. Restart block: moles of non-mineral kinetic reactants and of sorbed species */
  engine->restart_col_base = col_count;
  for (int k = 0; k < engine->num_aqueous_kinetics; ++k) {
    ok = ok && AppendFormat(&headings, " kin_%d_mol", k);
    ok = ok && AppendFormat(&code, "%d PUNCH KIN(\"%s\")\n",
                            line_no, engine->aqueous_kinetic_names[k]);
    line_no += 10;
    col_count += 1;
  }
  for (int i = 0; i < engine->num_sorbed_species; ++i) {
    ok = ok && AppendFormat(&headings, " sorbsp_%d_mol", i);
    ok = ok && AppendFormat(&code, "%d PUNCH MOL(\"%s\") * TOT(\"water\")\n",
                            line_no, engine->sorbed_species_names[i]);
    line_no += 10;
    col_count += 1;
  }

  PhreeqcStringBuffer block;
  ok = ok && InitStringBuffer(&block, headings.len + code.len + 256);
  ok = ok && AppendFormat(&block,
                          "SELECTED_OUTPUT 333\n"
                          "  -reset false\n"
                          "USER_PUNCH 333\n"
                          "  -headings %s\n"
                          "  -start\n"
                          "%s"
                          "  -end\n"
                          "END\n",
                          headings.data, code.data);

  int rm_status = -1;
  if (ok) {
    rm_status = RM_RunString(engine->rm_id, 1, 0, 0, block.data);
    if (rm_status >= 0) {
      RM_SetCurrentSelectedOutputUserNumber(engine->rm_id, 333);
      RM_SetSelectedOutputOn(engine->rm_id, 1);
      engine->expected_sel_out_cols = col_count;
    }
  }

  FreeStringBuffer(&headings);
  FreeStringBuffer(&code);
  FreeStringBuffer(&block);
  return (ok && rm_status >= 0);
}

/* Push cell thermodynamic and porous-media properties to PhreeqcRM */
static void ApplyAlquimiaPropertiesToRM(int rm_id,
                                        const AlquimiaProperties* props,
                                        const AlquimiaState* state) {
  double porosity = (state != NULL && state->porosity > 0.0) ? state->porosity : 1.0;
  double saturation = (props != NULL && props->saturation > 0.0) ? props->saturation : 1.0;
  double temperature = (state != NULL) ? state->temperature : 25.0;
  double pressure_atm =
      (state != NULL && state->aqueous_pressure > 0.0) ? (state->aqueous_pressure / kPaPerAtm) : 1.0;
  double rm_density =
      (state != NULL && state->water_density > 0.0) ? (state->water_density / kKgM3PerGCm3) : 1.0;

  RM_SetPorosity(rm_id, &porosity);
  RM_SetSaturationUser(rm_id, &saturation);
  RM_SetTemperature(rm_id, &temperature);
  RM_SetPressure(rm_id, &pressure_atm);
  RM_SetDensityUser(rm_id, &rm_density);
}

static double SanitizeRMValue(double val, double fallback) {
  if (!isfinite(val) || fabs(val) >= kPhreeqcInactiveSentinel) {
    return fallback;
  }
  return val;
}

/* The last aux_doubles slot holds the cell's elapsed time since ProcessCondition
 * (NULL if the host did not allocate aux_doubles). */
static double* ElapsedTimeSlot(PhreeqcRMEngineState* engine,
                               AlquimiaAuxiliaryData* aux_data) {
  if (aux_data == NULL || aux_data->aux_doubles.data == NULL ||
      aux_data->aux_doubles.size < engine->num_aux_doubles) {
    return NULL;
  }
  return &aux_data->aux_doubles.data[engine->num_aux_doubles - 1];
}

/* Extract AlquimiaState and pack per-cell auxiliary outputs into aux_data->aux_doubles
 * right after RM_RunCells has executed for the active cell on worker 0. */
static int ExtractStateAndPackAuxData(PhreeqcRMEngineState* engine,
                                      double delta_t,
                                      AlquimiaState* state,
                                      AlquimiaAuxiliaryData* aux_data) {
  /* 1. Mobile aqueous component concentrations [mol/L] */
  if (state != NULL && state->total_mobile.data != NULL && engine->num_primary > 0) {
    int rm_status = RM_GetConcentrations(engine->rm_id, state->total_mobile.data);
    if (rm_status < 0) return rm_status;
  }

  /* 2. Read SELECTED_OUTPUT 333 / USER_PUNCH 333 columns */
  int ncols = RM_GetSelectedOutputColumnCount(engine->rm_id);
  double* sel_out = NULL;
  if (ncols > 0) {
    sel_out = (double*)calloc((size_t)ncols, sizeof(double));
    if (sel_out == NULL) return -1;
    RM_GetSelectedOutput(engine->rm_id, sel_out);
  }

  double pH_val = 0.0;
  int col = 0;
  if (sel_out != NULL && ncols >= engine->expected_sel_out_cols) {
    pH_val = SanitizeRMValue(sel_out[col++], 0.0);

    /* Minerals: moles, delta_moles, vm0 [cm^3/mol], SI */
    int mineral_col_base = col;
    for (int m = 0; m < engine->num_minerals; ++m) {
      double moles = SanitizeRMValue(sel_out[mineral_col_base + 4 * m + 0], 0.0);
      double vm0 = SanitizeRMValue(sel_out[mineral_col_base + 4 * m + 2], 0.0);
      if (moles < 0.0) moles = 0.0;
      if (vm0 < 0.0) vm0 = 0.0;
      if (state != NULL && state->mineral_volume_fraction.data != NULL &&
          m < state->mineral_volume_fraction.size) {
        state->mineral_volume_fraction.data[m] = (moles * vm0) / kCm3PerLiterRV;
      }
    }
    col += 4 * engine->num_minerals;

    /* Skip non-mineral kinetic deltas for state extraction (used below for aux_doubles) */
    int kin_col_base = col;
    col += engine->num_aqueous_kinetics;

    /* Surface site densities [mol/m^3 bulk] */
    for (int s = 0; s < engine->num_surface_sites; ++s) {
      double site_moles = SanitizeRMValue(sel_out[col++], 0.0);
      if (site_moles < 0.0) site_moles = 0.0;
      if (state != NULL && state->surface_site_density.data != NULL &&
          s < state->surface_site_density.size) {
        state->surface_site_density.data[s] = site_moles * kLitersRVPerM3Bulk;
      }
    }

    /* Cation exchange capacities [mol/m^3 bulk] */
    for (int x = 0; x < engine->num_ion_exchange_sites; ++x) {
      double exch_moles = SanitizeRMValue(sel_out[col++], 0.0);
      if (exch_moles < 0.0) exch_moles = 0.0;
      if (state != NULL && state->cation_exchange_capacity.data != NULL &&
          x < state->cation_exchange_capacity.size) {
        state->cation_exchange_capacity.data[x] = exch_moles * kLitersRVPerM3Bulk;
      }
    }

    /* Total sorbed immobile concentrations [mol/m^3 bulk] */
    if (engine->num_sorbed > 0) {
      for (int c = 0; c < engine->num_primary; ++c) {
        double sorb_moles = SanitizeRMValue(sel_out[col++], 0.0);
        if (state != NULL && state->total_immobile.data != NULL &&
            c < state->total_immobile.size) {
          state->total_immobile.data[c] = sorb_moles * kLitersRVPerM3Bulk;
        }
      }
    }

    /* 3. Gas concentrations [mol/L gas] and partial pressures [bar] */
    double* gas_pressures_bar = NULL;
    double* gas_moles = NULL;
    double gas_vol_l = 0.0;
    if (engine->num_gases > 0) {
      gas_moles = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      double* gas_press_atm = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      gas_pressures_bar = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      if (gas_moles != NULL && gas_press_atm != NULL && gas_pressures_bar != NULL) {
        RM_GetGasCompMoles(engine->rm_id, gas_moles);
        RM_GetGasPhaseVolume(engine->rm_id, &gas_vol_l);
        RM_GetGasCompPressures(engine->rm_id, gas_press_atm);
        gas_vol_l = SanitizeRMValue(gas_vol_l, 0.0);
        for (int g = 0; g < engine->num_gases; ++g) {
          double gm = SanitizeRMValue(gas_moles[g], -1.0);
          double gp = SanitizeRMValue(gas_press_atm[g], -1.0);
          if (state != NULL && state->gas_concentration.data != NULL &&
              g < state->gas_concentration.size) {
            state->gas_concentration.data[g] =
                (gm >= 0.0 && gas_vol_l > 0.0) ? (gm / gas_vol_l) : 0.0;
          }
          gas_pressures_bar[g] = (gp >= 0.0) ? (gp * kBarPerAtm) : 0.0;
        }
      }
      free(gas_press_atm);
    }

    /* 4. Pack per-cell auxiliary output snapshot into aux_data->aux_doubles */
    if (aux_data != NULL && aux_data->aux_doubles.data != NULL &&
        aux_data->aux_doubles.size >= engine->num_aux_doubles) {
      double* out = aux_data->aux_doubles.data;
      int idx = 0;

      /* pH */
      out[idx++] = pH_val;

      /* Mineral saturation indices [-] */
      for (int m = 0; m < engine->num_minerals; ++m) {
        out[idx++] = SanitizeRMValue(sel_out[mineral_col_base + 4 * m + 3], 0.0);
      }

      /* Mineral reaction rates [mol/s/m^3 bulk] (< 0 dissolution, > 0 precipitation) */
      for (int m = 0; m < engine->num_minerals; ++m) {
        double dmoles = SanitizeRMValue(sel_out[mineral_col_base + 4 * m + 1], 0.0);
        out[idx++] = (delta_t > 0.0) ? (dmoles * kLitersRVPerM3Bulk / delta_t) : 0.0;
      }

      /* Non-mineral aqueous kinetic rates [mol/s/m^3 bulk] */
      for (int k = 0; k < engine->num_aqueous_kinetics; ++k) {
        double dmoles = SanitizeRMValue(sel_out[kin_col_base + k], 0.0);
        out[idx++] = (delta_t > 0.0) ? (-dmoles * kLitersRVPerM3Bulk / delta_t) : 0.0;
      }

      /* Aqueous species molalities [mol/kgw] and linear activity coefficients [-] */
      double* log10_molalities = NULL;
      double* log10_gammas = NULL;
      if (engine->total_species > 0) {
        log10_molalities = (double*)calloc((size_t)engine->total_species, sizeof(double));
        log10_gammas = (double*)calloc((size_t)engine->total_species, sizeof(double));
        if (log10_molalities != NULL && log10_gammas != NULL) {
          RM_GetSpeciesLog10Molalities(engine->rm_id, log10_molalities);
          RM_GetSpeciesLog10Gammas(engine->rm_id, log10_gammas);
        }
      }

      /* Primary master-species molalities */
      for (int i = 0; i < engine->num_primary; ++i) {
        int sp_idx = engine->primary_species_idx[i];
        if (sp_idx >= 0 && sp_idx < engine->total_species && log10_molalities != NULL) {
          double lm = SanitizeRMValue(log10_molalities[sp_idx], -100.0);
          out[idx++] = pow(10.0, lm);
        } else {
          out[idx++] = 0.0;
        }
      }

      /* Primary linear activity coefficients */
      for (int i = 0; i < engine->num_primary; ++i) {
        int sp_idx = engine->primary_species_idx[i];
        if (sp_idx >= 0 && sp_idx < engine->total_species && log10_gammas != NULL) {
          double lg = SanitizeRMValue(log10_gammas[sp_idx], 0.0);
          out[idx++] = pow(10.0, lg);
        } else {
          out[idx++] = 0.0;
        }
      }

      /* Secondary aqueous complex molalities */
      for (int i = 0; i < engine->num_aqueous_complexes; ++i) {
        int sp_idx = engine->secondary_species_idx[i];
        if (sp_idx >= 0 && sp_idx < engine->total_species && log10_molalities != NULL) {
          double lm = SanitizeRMValue(log10_molalities[sp_idx], -100.0);
          out[idx++] = pow(10.0, lm);
        } else {
          out[idx++] = 0.0;
        }
      }

      /* Secondary linear activity coefficients */
      for (int i = 0; i < engine->num_aqueous_complexes; ++i) {
        int sp_idx = engine->secondary_species_idx[i];
        if (sp_idx >= 0 && sp_idx < engine->total_species && log10_gammas != NULL) {
          double lg = SanitizeRMValue(log10_gammas[sp_idx], 0.0);
          out[idx++] = pow(10.0, lg);
        } else {
          out[idx++] = 0.0;
        }
      }

      free(log10_molalities);
      free(log10_gammas);

      /* Gas partial pressures [bar] */
      for (int g = 0; g < engine->num_gases; ++g) {
        out[idx++] = (gas_pressures_bar != NULL) ? gas_pressures_bar[g] : 0.0;
      }

      /* Restart block (raw moles in the 1 L cell): minerals, non-mineral kinetic
       * reactants, sorbed species, gas components, then gas phase volume [L] */
      idx = engine->restart_aux_offset;
      for (int m = 0; m < engine->num_minerals; ++m) {
        out[idx++] = SanitizeRMValue(sel_out[mineral_col_base + 4 * m + 0], 0.0);
      }
      int rcol = engine->restart_col_base;
      for (int k = 0; k < engine->num_aqueous_kinetics + engine->num_sorbed_species; ++k) {
        out[idx++] = SanitizeRMValue(sel_out[rcol++], 0.0);
      }
      for (int g = 0; g < engine->num_gases; ++g) {
        out[idx++] = (gas_moles != NULL) ? SanitizeRMValue(gas_moles[g], -1.0) : -1.0;
      }
      if (engine->num_gases > 0) out[idx++] = gas_vol_l;
    }

    free(gas_moles);
    free(gas_pressures_bar);
  }

  free(sel_out);
  return 0;
}

/* The restart block of aux_doubles (NULL if aux_doubles is missing or undersized) */
static double* RestartBlock(PhreeqcRMEngineState* engine, AlquimiaAuxiliaryData* aux_data) {
  if (aux_data == NULL || aux_data->aux_doubles.data == NULL ||
      aux_data->aux_doubles.size < engine->num_aux_doubles) {
    return NULL;
  }
  return &aux_data->aux_doubles.data[engine->restart_aux_offset];
}

/* Append KINETICS_MODIFY / EQUILIBRIUM_PHASES_MODIFY input for the minerals of condition
 * `cond` (-1: any). Moles come from the host's volume fraction when the phase has a
 * molar volume, otherwise from the restart block. With only_changed, a mineral is written
 * only if the host's volume fraction differs from the one the engine last wrote. */
static bool AppendMineralModify(PhreeqcRMEngineState* engine, AlquimiaState* state,
                                const double* rb, int cond, bool only_changed,
                                PhreeqcStringBuffer* buf) {
  bool ok = true;
  for (int pass = 0; pass < 2; ++pass) {
    bool kinetic = (pass == 0);
    const char* keyword = kinetic ? "KINETICS" : "EQUILIBRIUM_PHASES";
    bool header = false;
    for (int m = 0; m < engine->num_minerals && ok; ++m) {
      if (engine->mineral_is_kinetic[m] != kinetic) continue;
      if (cond >= 0 && !IsDefined(engine, cond, keyword, engine->mineral_names[m])) continue;
      double vm0 = engine->mineral_vm0[m];
      bool have_vf = (vm0 > 0.0 && state != NULL && state->mineral_volume_fraction.data != NULL &&
                      m < state->mineral_volume_fraction.size);
      double moles = rb[m];
      if (have_vf) {
        double vf = state->mineral_volume_fraction.data[m];
        double written = ((rb[m] > 0.0 ? rb[m] : 0.0) * vm0) / kCm3PerLiterRV;
        if (only_changed && vf == written) continue;
        moles = vf * kCm3PerLiterRV / vm0;
      } else if (only_changed) {
        continue;
      }
      if (!header) {
        ok = AppendFormat(buf, "%s_MODIFY 0\n", keyword);
        header = true;
      }
      ok = ok && AppendFormat(buf, "  -component %s\n    %s %.17g\n", engine->mineral_names[m],
                              kinetic ? "-m" : "-moles", moles);
    }
  }
  return ok;
}

/* Rebuild worker cell 0 from host data when PhreeqcRM holds no saved state for the cell
 * (after a restart): load the cell's condition for its structure and parameters, then set
 * the amounts from state (mineral volume fractions) and the aux_doubles restart block. */
static int RebuildCell(PhreeqcRMEngineState* engine, AlquimiaProperties* props,
                       AlquimiaState* state, AlquimiaAuxiliaryData* aux_data,
                       AlquimiaEngineStatus* status) {
  const char* fn = "phreeqc_alquimia_reactionstepoperatorsplit";
  double* rb = RestartBlock(engine, aux_data);
  if (engine->restart_unsupported[0] != '\0' || rb == NULL || aux_data->aux_ints.size < 1 ||
      aux_data->aux_ints.data == NULL || aux_data->aux_ints.data[0] >= 0) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "%s: No saved PhreeqcRM state for this cell and it cannot be rebuilt (%s).", fn,
             engine->restart_unsupported[0] != '\0' ? engine->restart_unsupported
                                                   : "aux data missing");
    return -1;
  }
  int cond = -aux_data->aux_ints.data[0] - 1;

  ApplyAlquimiaPropertiesToRM(engine->rm_id, props, state);
  int rm_status = LoadConditionIntoCell(engine->rm_id, cond, fn, status);
  if (rm_status < 0) return rm_status;

  PhreeqcStringBuffer text;
  if (!InitStringBuffer(&text, 1024)) return -1;
  bool ok = AppendMineralModify(engine, state, rb, cond, false, &text);

  /* Non-mineral kinetic reactants */
  const double* kin = rb + engine->num_minerals;
  bool header = false;
  for (int k = 0; k < engine->num_aqueous_kinetics && ok; ++k) {
    if (!IsDefined(engine, cond, "KINETICS", engine->aqueous_kinetic_names[k])) continue;
    if (!header) ok = AppendFormat(&text, "KINETICS_MODIFY 0\n");
    header = true;
    ok = ok && AppendFormat(&text, "  -component %s\n    -m %.17g\n",
                            engine->aqueous_kinetic_names[k], kin[k]);
  }

  /* Exchange and surface components: element totals and charge from species moles */
  const double* sp_moles = kin + engine->num_aqueous_kinetics;
  for (int pass = 0; pass < 2 && ok; ++pass) {
    bool surface = (pass == 1);
    const char* keyword = surface ? "SURFACE" : "EXCHANGE";
    header = false;
    for (int c = 0; c < engine->num_sorbed_comps && ok; ++c) {
      if ((engine->sorbed_comp_charges[c] != NULL) != surface) continue;
      const char* formula = SiteFormula(engine, cond, keyword, engine->sorbed_comp_sites[c]);
      if (formula == NULL) continue;
      if (!header) ok = AppendFormat(&text, "%s_MODIFY 0\n", keyword);
      header = true;
      ok = ok && AppendFormat(&text, "  -component %s\n    -totals\n", formula);
      /* Every element of the component's species is written, even when its total is 0,
       * so that totals left over from the condition are overwritten */
      int ncols = SorbedColumns(engine);
      for (int e = 0; e < ncols && ok; ++e) {
        bool used = false;
        double total = 0.0;
        for (int i = 0; i < engine->num_sorbed_species; ++i) {
          double coef = engine->sorbed_coefs[i * ncols + e];
          if (engine->sorbed_species_comp[i] != c || coef == 0.0) continue;
          used = true;
          total += coef * sp_moles[i];
        }
        if (used) ok = AppendFormat(&text, "      %s %.17g\n", SorbedColumnName(engine, e), total);
      }
      double charge = 0.0;
      for (int i = 0; i < engine->num_sorbed_species; ++i) {
        if (engine->sorbed_species_comp[i] == c) charge += engine->sorbed_species_z[i] * sp_moles[i];
      }
      ok = ok && AppendFormat(&text, "    -charge_balance %.17g\n", charge);
    }
    /* Surface charge: sum of its components' charge */
    for (int c = 0; surface && header && c < engine->num_sorbed_comps && ok; ++c) {
      const char* name = engine->sorbed_comp_charges[c];
      if (name == NULL ||
          SiteFormula(engine, cond, keyword, engine->sorbed_comp_sites[c]) == NULL) {
        continue;
      }
      bool first = true;
      for (int c2 = 0; c2 < c; ++c2) {
        if (engine->sorbed_comp_charges[c2] != NULL &&
            strcmp(engine->sorbed_comp_charges[c2], name) == 0) first = false;
      }
      if (!first) continue;
      double charge = 0.0;
      for (int i = 0; i < engine->num_sorbed_species; ++i) {
        int ci = engine->sorbed_species_comp[i];
        if (engine->sorbed_comp_charges[ci] != NULL &&
            strcmp(engine->sorbed_comp_charges[ci], name) == 0) {
          charge += engine->sorbed_species_z[i] * sp_moles[i];
        }
      }
      ok = AppendFormat(&text, "  -charge_component %s\n    -charge_balance %.17g\n", name,
                        charge);
    }
  }

  if (!ok) {
    FreeStringBuffer(&text);
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength, "%s: Rebuild: out of memory.", fn);
    return -1;
  }
  rm_status = (text.len > 0) ? RM_RunString(engine->rm_id, 1, 0, 0, text.data) : 0;
  FreeStringBuffer(&text);
  if (rm_status < 0) {
    SetRMError(status, engine->rm_id, rm_status, "Rebuild: setting reactant amounts failed:");
    return rm_status;
  }

  /* Gas phase */
  const double* gas = sp_moles + engine->num_sorbed_species;
  if (engine->num_gases > 0 && gas[0] >= 0.0) {
    double vol = gas[engine->num_gases];
    RM_SetGasCompMoles(engine->rm_id, (double*)gas);
    RM_SetGasPhaseVolume(engine->rm_id, &vol);
  }
  return 0;
}

void phreeqc_alquimia_setup(const char* input_filename,
                            bool hands_off,
                            void* pft_engine_state,
                            AlquimiaSizes* sizes,
                            AlquimiaEngineFunctionality* functionality,
                            AlquimiaEngineStatus* status) {
  (void)hands_off;

  if (pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: engine_state pointer is NULL.");
    return;
  }

  PhreeqcRMEngineState* engine =
      (PhreeqcRMEngineState*)calloc(1, sizeof(PhreeqcRMEngineState));
  if (!engine) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Memory allocation failed for engine state.");
    return;
  }

  /* Initialize a single PhreeqcRM instance (nxyz=1, nthreads=1) */
  int nxyz = 1;
  int nthreads = 1;
  engine->rm_id = RM_Create(nxyz, nthreads);
  if (engine->rm_id < 0) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Failed to create PhreeqcRM instance.");
    free(engine);
    return;
  }

  /* Set unit scaling properties */
  /* Mobile: mol / L solution */
  RM_SetUnitsSolution(engine->rm_id, 2);

  /* Immobile: mol / L of Representative Volume */
  RM_SetUnitsPPassemblage(engine->rm_id, 0);
  RM_SetUnitsExchange(engine->rm_id, 0);
  RM_SetUnitsSurface(engine->rm_id, 0);
  RM_SetUnitsGasPhase(engine->rm_id, 0);
  RM_SetUnitsKinetics(engine->rm_id, 0);
  RM_SetUnitsSSassemblage(engine->rm_id, 0);

  /* Force PhreeqcRM to strictly use our provided density and volume for conversions */
  RM_UseSolutionDensityVolume(engine->rm_id, 0);

  /* Set Representative Volume to 1 Liter so 1 L = 0.001 m^3_bulk mapping works cleanly */
  double rv = 1.0;
  RM_SetRepresentativeVolume(engine->rm_id, &rv);

  /* Save aqueous species concentrations and molalities/gammas */
  RM_SetSpeciesSaveOn(engine->rm_id, 1);

  /* Load thermodynamic database and execute input file definitions on
   * workers, InitialPhreeqc, and Utility instances. */
  int rm_status = LoadDatabaseAndRunInputFile(engine->rm_id, input_filename, status);
  if (rm_status < 0) {
    AbortSetup(engine, status, NULL);
    return;
  }

  /* Discover components, species, phases, surfaces, exchangers, gases, and kinetics */
  engine->num_primary = RM_FindComponents(engine->rm_id);
  if (engine->num_primary < 0) {
    SetRMError(status, engine->rm_id, engine->num_primary,
               "phreeqc_alquimia_setup: RM_FindComponents failed:");
    AbortSetup(engine, status, NULL);
    return;
  }

  char name_buf[256];

  /* 1. Primary component names */
  if (engine->num_primary > 0) {
    engine->primary_names = (char**)calloc((size_t)engine->num_primary, sizeof(char*));
    engine->primary_species_idx = (int*)malloc((size_t)engine->num_primary * sizeof(int));
    if (engine->primary_names == NULL || engine->primary_species_idx == NULL) {
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int i = 0; i < engine->num_primary; ++i) {
      name_buf[0] = '\0';
      RM_GetComponent(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      engine->primary_names[i] = AlquimiaStringDup(name_buf);
      engine->primary_species_idx[i] = -1;
    }
  }

  /* 2. Aqueous species partitioning into primary (master) and secondary species */
  engine->total_species = RM_GetSpeciesCount(engine->rm_id);
  if (engine->total_species < 0) engine->total_species = 0;
  if (engine->total_species > 0) {
    char** all_sp_names = (char**)calloc((size_t)engine->total_species, sizeof(char*));
    bool* claimed = (bool*)calloc((size_t)engine->total_species, sizeof(bool));
    if (all_sp_names == NULL || claimed == NULL) {
      free(all_sp_names);
      free(claimed);
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int i = 0; i < engine->total_species; ++i) {
      name_buf[0] = '\0';
      RM_GetSpeciesName(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      all_sp_names[i] = AlquimiaStringDup(name_buf);
    }

    if (FindPrimarySpecies(engine, all_sp_names, status) < 0) {
      FreeStringArray(&all_sp_names, engine->total_species);
      free(claimed);
      AbortSetup(engine, status, NULL);
      return;
    }
    for (int c = 0; c < engine->num_primary; ++c) {
      if (engine->primary_species_idx[c] >= 0) claimed[engine->primary_species_idx[c]] = true;
    }

    int sec_count = 0;
    for (int i = 0; i < engine->total_species; ++i) {
      if (!claimed[i]) ++sec_count;
    }
    engine->num_aqueous_complexes = sec_count;
    if (sec_count > 0) {
      engine->secondary_species_idx = (int*)malloc((size_t)sec_count * sizeof(int));
      engine->aqueous_complex_names = (char**)calloc((size_t)sec_count, sizeof(char*));
      if (engine->secondary_species_idx == NULL || engine->aqueous_complex_names == NULL) {
        FreeStringArray(&all_sp_names, engine->total_species);
        free(claimed);
        AbortSetup(engine, status, kOutOfMemory);
        return;
      }
      int pos = 0;
      for (int i = 0; i < engine->total_species; ++i) {
        if (!claimed[i]) {
          engine->secondary_species_idx[pos] = i;
          /* Take ownership of the name; it is not freed with all_sp_names. */
          engine->aqueous_complex_names[pos] = all_sp_names[i];
          all_sp_names[i] = NULL;
          ++pos;
        }
      }
    }

    FreeStringArray(&all_sp_names, engine->total_species);
    free(claimed);
  } else {
    engine->num_aqueous_complexes = 0;
  }

  /* 3. Gas component names */
  engine->num_gases = RM_GetGasComponentsCount(engine->rm_id);
  if (engine->num_gases < 0) engine->num_gases = 0;
  if (engine->num_gases > 0) {
    engine->gas_names = (char**)calloc((size_t)engine->num_gases, sizeof(char*));
    if (engine->gas_names == NULL) {
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int g = 0; g < engine->num_gases; ++g) {
      name_buf[0] = '\0';
      RM_GetGasComponentsName(engine->rm_id, g, name_buf, (int)sizeof(name_buf));
      engine->gas_names[g] = AlquimiaStringDup(name_buf);
    }
  }

  /* 4. Active database phase names (for identifying kinetic minerals vs aqueous kinetics) */
  int si_count = RM_GetSICount(engine->rm_id);
  if (si_count < 0) si_count = 0;
  char** si_phase_names = NULL;
  if (si_count > 0) {
    si_phase_names = (char**)calloc((size_t)si_count, sizeof(char*));
    if (si_phase_names == NULL) {
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int i = 0; i < si_count; ++i) {
      name_buf[0] = '\0';
      RM_GetSIName(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      si_phase_names[i] = AlquimiaStringDup(name_buf);
    }
  }

  /* 5. Unified minerals (EQUILIBRIUM_PHASES + mineral KINETICS) & non-mineral KINETICS */
  int eq_count = RM_GetEquilibriumPhasesCount(engine->rm_id);
  if (eq_count < 0) eq_count = 0;
  int raw_kin_count = RM_GetKineticReactionsCount(engine->rm_id);
  if (raw_kin_count < 0) raw_kin_count = 0;

  int max_minerals = eq_count + raw_kin_count;
  if (max_minerals > 0) {
    engine->mineral_names = (char**)calloc((size_t)max_minerals, sizeof(char*));
    engine->mineral_is_kinetic = (bool*)calloc((size_t)max_minerals, sizeof(bool));
  }
  if (raw_kin_count > 0) {
    engine->aqueous_kinetic_names = (char**)calloc((size_t)raw_kin_count, sizeof(char*));
  }
  if ((max_minerals > 0 &&
       (engine->mineral_names == NULL || engine->mineral_is_kinetic == NULL)) ||
      (raw_kin_count > 0 && engine->aqueous_kinetic_names == NULL)) {
    FreeStringArray(&si_phase_names, si_count);
    AbortSetup(engine, status, kOutOfMemory);
    return;
  }

  for (int i = 0; i < eq_count; ++i) {
    name_buf[0] = '\0';
    RM_GetEquilibriumPhasesName(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
    if (!StringArrayContains(engine->mineral_names, engine->num_minerals, name_buf)) {
      engine->mineral_names[engine->num_minerals] = AlquimiaStringDup(name_buf);
      engine->mineral_is_kinetic[engine->num_minerals] = false;
      engine->num_minerals++;
    }
  }

  for (int k = 0; k < raw_kin_count; ++k) {
    name_buf[0] = '\0';
    RM_GetKineticReactionsName(engine->rm_id, k, name_buf, (int)sizeof(name_buf));
    bool is_mineral_phase =
        StringArrayContains(si_phase_names, si_count, name_buf) &&
        !StringArrayContains(engine->gas_names, engine->num_gases, name_buf) &&
        !EndsWithGasSuffix(name_buf);
    if (is_mineral_phase &&
        !StringArrayContains(engine->mineral_names, engine->num_minerals, name_buf)) {
      engine->mineral_names[engine->num_minerals] = AlquimiaStringDup(name_buf);
      engine->mineral_is_kinetic[engine->num_minerals] = true;
      engine->num_minerals++;
    } else if (!StringArrayContains(engine->aqueous_kinetic_names,
                                    engine->num_aqueous_kinetics, name_buf)) {
      engine->aqueous_kinetic_names[engine->num_aqueous_kinetics] =
          AlquimiaStringDup(name_buf);
      engine->num_aqueous_kinetics++;
    }
  }

  FreeStringArray(&si_phase_names, si_count);

  /* 6. Deduplicate surface site types (e.g. Hfo_w, Hfo_s) */
  int surf_sp_count = RM_GetSurfaceSpeciesCount(engine->rm_id);
  if (surf_sp_count < 0) surf_sp_count = 0;
  if (surf_sp_count > 0) {
    engine->surface_site_names = (char**)calloc((size_t)surf_sp_count, sizeof(char*));
    if (engine->surface_site_names == NULL) {
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int i = 0; i < surf_sp_count; ++i) {
      name_buf[0] = '\0';
      RM_GetSurfaceType(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      if (name_buf[0] != '\0' &&
          !StringArrayContains(engine->surface_site_names, engine->num_surface_sites, name_buf)) {
        engine->surface_site_names[engine->num_surface_sites++] =
            AlquimiaStringDup(name_buf);
      }
    }
  }

  /* 7. Deduplicate ion-exchange site names (e.g. X) */
  int exch_sp_count = RM_GetExchangeSpeciesCount(engine->rm_id);
  if (exch_sp_count < 0) exch_sp_count = 0;
  if (exch_sp_count > 0) {
    engine->ion_exchange_names = (char**)calloc((size_t)exch_sp_count, sizeof(char*));
    if (engine->ion_exchange_names == NULL) {
      AbortSetup(engine, status, kOutOfMemory);
      return;
    }
    for (int i = 0; i < exch_sp_count; ++i) {
      name_buf[0] = '\0';
      RM_GetExchangeName(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      if (name_buf[0] != '\0' &&
          !StringArrayContains(engine->ion_exchange_names,
                               engine->num_ion_exchange_sites, name_buf)) {
        engine->ion_exchange_names[engine->num_ion_exchange_sites++] =
            AlquimiaStringDup(name_buf);
      }
    }
  }

  if (engine->num_surface_sites > 0 || engine->num_ion_exchange_sites > 0) {
    engine->num_sorbed = engine->num_primary;  /* Alquimia convention */
  } else {
    engine->num_sorbed = 0;
  }

  /* 8. What is needed to rebuild a cell from host data (restart) */
  if (DiscoverRestartInfo(engine, status) < 0) {
    AbortSetup(engine, status, NULL);
    return;
  }

  /* 9. Configure SELECTED_OUTPUT 333 / USER_PUNCH 333 on workers */
  if (!ConfigureSelectedOutput(engine)) {
    AbortSetup(engine, status, "Failed to configure SELECTED_OUTPUT / USER_PUNCH.");
    return;
  }

  /* Compute per-cell aux_doubles snapshot length */
  engine->num_aux_doubles = 1 +                              /* pH */
                            2 * engine->num_minerals +       /* SI + reaction rate */
                            engine->num_aqueous_kinetics +   /* kinetic rate */
                            2 * engine->num_primary +        /* primary molal + gamma */
                            2 * engine->num_aqueous_complexes + /* secondary molal + gamma */
                            engine->num_gases;               /* gas partial pressure */
  /* Restart block: mineral, kinetic reactant and sorbed species moles, gas moles + volume */
  engine->restart_aux_offset = engine->num_aux_doubles;
  engine->num_aux_doubles += engine->num_minerals + engine->num_aqueous_kinetics +
                             engine->num_sorbed_species + engine->num_gases +
                             (engine->num_gases > 0 ? 1 : 0);
  engine->num_aux_doubles += 1;                              /* elapsed time (last slot) */

  /* Pass cached sizes to Alquimia API */
  sizes->num_primary = engine->num_primary;
  sizes->num_sorbed = engine->num_sorbed;
  sizes->num_minerals = engine->num_minerals;
  sizes->num_aqueous_complexes = engine->num_aqueous_complexes;
  sizes->num_aqueous_kinetics = engine->num_aqueous_kinetics;
  sizes->num_surface_sites = engine->num_surface_sites;
  sizes->num_ion_exchange_sites = engine->num_ion_exchange_sites;
  sizes->num_isotherm_species = 0;  /* Not directly tracked via PhreeqcRM */
  sizes->num_gases = engine->num_gases;
  sizes->num_aux_integers = 1;      /* Stores negative initial-condition state index */
  sizes->num_aux_doubles = engine->num_aux_doubles;

  /* Setup functionality flags */
  functionality->thread_safe = false;  /* One RM cell is shared by all Alquimia cells */
  functionality->temperature_dependent = true;
  functionality->pressure_dependent = true;
  functionality->porosity_update = false;
  functionality->operator_splitting = true;
  functionality->global_implicit = false;
  functionality->index_base = 1;

  void** pft_engine_state_ptr = (void**)pft_engine_state;
  *pft_engine_state_ptr = (void*)engine;

  status->error = kAlquimiaNoError;
  snprintf(status->message, kAlquimiaMaxStringLength, "phreeqc_alquimia_setup: Success.");
}

void phreeqc_alquimia_shutdown(void* pft_engine_state,
                               AlquimiaEngineStatus* status) {
  if (pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_shutdown: engine_state pointer is NULL.");
    return;
  }
  void** pft_engine_state_ptr = (void**)pft_engine_state;
  if (*pft_engine_state_ptr == NULL) {
    status->error = kAlquimiaNoError;
    return;
  }

  PhreeqcRMEngineState* engine = (PhreeqcRMEngineState*)(*pft_engine_state_ptr);

  int rm_status = RM_Destroy(engine->rm_id);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_shutdown: RM_Destroy failed.");
  } else {
    status->error = kAlquimiaNoError;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_shutdown: Success.");
  }

  FreePhreeqcEngineState(engine);
  *pft_engine_state_ptr = NULL;
}

void phreeqc_alquimia_processcondition(void* pft_engine_state,
                                       AlquimiaGeochemicalCondition* condition,
                                       AlquimiaProperties* props,
                                       AlquimiaState* state,
                                       AlquimiaAuxiliaryData* aux_data,
                                       AlquimiaEngineStatus* status) {
  if (pft_engine_state == NULL || *(void**)pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: engine_state pointer is NULL.");
    return;
  }
  if (condition == NULL || condition->name == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: condition or condition->name is NULL.");
    return;
  }
  void** pft_engine_state_ptr = (void**)pft_engine_state;
  PhreeqcRMEngineState* engine = (PhreeqcRMEngineState*)(*pft_engine_state_ptr);

  /* PhreeqcRM requires geochemical conditions to be predefined in the PHREEQC input file */
  if (condition->aqueous_constraints.size > 0 || condition->mineral_constraints.size > 0) {
    status->error = kAlquimiaErrorUnsupportedFunctionality;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: PhreeqcRM does not support dynamic memory constraints. "
             "Please define conditions in the PHREEQC input file and use condition names ending in the index (e.g., 'initial_1').");
    return;
  }

  /* The condition number is the trailing digits of the name (e.g. "initial_1" -> 1) */
  const char* p = condition->name + strlen(condition->name);
  while (p > condition->name && isdigit((unsigned char)*(p - 1))) {
    p--;
  }
  long condition_index = (*p != '\0') ? strtol(p, NULL, 10) : -1;
  if (condition_index < 0 || condition_index > INT_MAX / 2) {
    status->error = kAlquimiaErrorUnknownConstraintName;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: Condition name '%s' must end in the number of "
             "its PHREEQC definitions (e.g. 'initial_1').", condition->name);
    return;
  }

  /* Set cell porosity, saturation, T, P, and water density BEFORE mapping initial entities
   * so PhreeqcRM scales solution volume (saturation * porosity * RV) consistently. */
  ApplyAlquimiaPropertiesToRM(engine->rm_id, props, state);

  int rm_status = LoadConditionIntoCell(engine->rm_id, (int)condition_index,
                                        "phreeqc_alquimia_processcondition", status);
  if (rm_status < 0) return;

  /* Run a zero-length reaction step (delta_t = 0) so initial speciation, equilibrium
   * phases, and SELECTED_OUTPUT 333 are computed at t = 0 without advancing kinetics. */
  RM_SetTime(engine->rm_id, 0.0);
  RM_SetTimeStep(engine->rm_id, 0.0);
  rm_status = RM_RunCells(engine->rm_id);
  if (rm_status < 0) {
    SetRMError(status, engine->rm_id, rm_status,
               "phreeqc_alquimia_processcondition: Initial RM_RunCells failed:");
    return;
  }

  /* Encode a strictly negative state index -(condition_index + 1) so condition 0
   * maps to -1 and never collides with non-negative cell natural_ids (>= 0). */
  int state_index = -((int)condition_index + 1);
  rm_status = RM_StateSave(engine->rm_id, state_index);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: RM_StateSave failed for state_index %d.",
             state_index);
    return;
  }

  if (aux_data != NULL && aux_data->aux_ints.size > 0 && aux_data->aux_ints.data != NULL) {
    aux_data->aux_ints.data[0] = state_index;
  }

  /* Populate AlquimiaState (mobile + immobile/minerals/sites/gases) and pack t=0 aux outputs */
  rm_status = ExtractStateAndPackAuxData(engine, 0.0, state, aux_data);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: Failed to extract initial state.");
    return;
  }

  /* Start this cell's clock (see ReactionStepOperatorSplit) */
  double* elapsed = ElapsedTimeSlot(engine, aux_data);
  if (elapsed != NULL) *elapsed = 0.0;

  status->error = kAlquimiaNoError;
  status->message[0] = '\0';
}

void phreeqc_alquimia_reactionstepoperatorsplit(void* pft_engine_state,
                                                double delta_t,
                                                AlquimiaProperties* props,
                                                AlquimiaState* state,
                                                AlquimiaAuxiliaryData* aux_data,
                                                int natural_id,
                                                AlquimiaEngineStatus* status) {
  if (pft_engine_state == NULL || *(void**)pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: engine_state pointer is NULL.");
    status->converged = false;
    return;
  }
  if (natural_id < 0) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: natural_id (%d) must be non-negative.",
             natural_id);
    status->converged = false;
    return;
  }
  void** pft_engine_state_ptr = (void**)pft_engine_state;
  PhreeqcRMEngineState* engine = (PhreeqcRMEngineState*)(*pft_engine_state_ptr);

  /* 0. Load the cell: its saved state from the previous step, the condition state on the
   * first step, or, when PhreeqcRM has neither (after a restart), rebuild it from state
   * and aux_data. */
  double* elapsed = ElapsedTimeSlot(engine, aux_data);
  int cond_key = (aux_data != NULL && aux_data->aux_ints.size > 0 &&
                  aux_data->aux_ints.data != NULL) ? aux_data->aux_ints.data[0] : 0;
  int rm_status = RM_StateApply(engine->rm_id, natural_id);
  if (rm_status < 0 && cond_key < 0 &&
      (elapsed == NULL || *elapsed == 0.0)) {
    rm_status = RM_StateApply(engine->rm_id, cond_key);
  }
  if (rm_status >= 0) {
    /* Minerals whose volume fraction the host changed since the last step */
    double* rb = RestartBlock(engine, aux_data);
    PhreeqcStringBuffer text;
    if (rb != NULL && InitStringBuffer(&text, 256)) {
      bool ok = AppendMineralModify(engine, state, rb, (cond_key < 0) ? -cond_key - 1 : -1,
                                    true, &text);
      if (ok && text.len > 0) rm_status = RM_RunString(engine->rm_id, 1, 0, 0, text.data);
      FreeStringBuffer(&text);
      if (rm_status < 0) {
        SetRMError(status, engine->rm_id, rm_status,
                   "phreeqc_alquimia_reactionstepoperatorsplit: setting mineral amounts failed:");
        status->converged = false;
        return;
      }
    }
  } else if (RebuildCell(engine, props, state, aux_data, status) < 0) {
    status->converged = false;
    return;
  }

  /* 1. Push time and thermodynamic / porous-media properties. Alquimia passes only
   * delta_t, so each cell's elapsed time since ProcessCondition is kept in its
   * aux_doubles. PhreeqcRM's time is the end of the step (the step runs from
   * time - delta_t), which makes SIM_TIME / TOTAL_TIME in RATES cumulative. */
  double end_time = ((elapsed != NULL) ? *elapsed : 0.0) + delta_t;
  RM_SetTime(engine->rm_id, end_time);
  RM_SetTimeStep(engine->rm_id, delta_t);
  ApplyAlquimiaPropertiesToRM(engine->rm_id, props, state);

  /* 2. Push mobile aqueous concentrations [mol/L] */
  rm_status = RM_SetConcentrations(engine->rm_id, state->total_mobile.data);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: RM_SetConcentrations failed.");
    status->converged = false;
    return;
  }

  /* 3. Execute reaction step */
  rm_status = RM_RunCells(engine->rm_id);
  if (rm_status < 0) {
    SetRMError(status, engine->rm_id, rm_status,
               "phreeqc_alquimia_reactionstepoperatorsplit: RM_RunCells failed:");
    status->converged = false;
    return;
  }

  /* 4. Persist updated cell state under natural_id */
  rm_status = RM_StateSave(engine->rm_id, natural_id);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: RM_StateSave failed for natural_id %d.",
             natural_id);
    status->converged = false;
    return;
  }

  /* 5. Extract updated AlquimiaState and pack auxiliary outputs into aux_data */
  rm_status = ExtractStateAndPackAuxData(engine, delta_t, state, aux_data);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: Failed to extract state after reaction step.");
    status->converged = false;
    return;
  }

  if (elapsed != NULL) *elapsed = end_time;

  status->error = kAlquimiaNoError;
  status->message[0] = '\0';
  status->converged = true;
  status->num_rhs_evaluations = 1;
  status->num_jacobian_evaluations = 1;
  status->num_newton_iterations = 1;
}

void phreeqc_alquimia_getauxiliaryoutput(void* pft_engine_state,
                                         AlquimiaProperties* props,
                                         AlquimiaState* state,
                                         AlquimiaAuxiliaryData* aux_data,
                                         AlquimiaAuxiliaryOutputData* aux_out,
                                         AlquimiaEngineStatus* status) {
  (void)props;
  (void)state;

  if (pft_engine_state == NULL || *(void**)pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getauxiliaryoutput: engine_state pointer is NULL.");
    return;
  }
  if (aux_out == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getauxiliaryoutput: aux_out pointer is NULL.");
    return;
  }
  void** pft_engine_state_ptr = (void**)pft_engine_state;
  PhreeqcRMEngineState* engine = (PhreeqcRMEngineState*)(*pft_engine_state_ptr);

  /* Unpack per-cell auxiliary output snapshot captured after ProcessCondition / ReactionStep */
  if (aux_data == NULL || aux_data->aux_doubles.data == NULL ||
      aux_data->aux_doubles.size < engine->num_aux_doubles) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getauxiliaryoutput: aux_data->aux_doubles is missing or undersized.");
    return;
  }

  const double* in = aux_data->aux_doubles.data;
  int idx = 0;

  /* pH */
  aux_out->pH = in[idx++];

  /* Mineral saturation indices */
  for (int m = 0; m < engine->num_minerals; ++m) {
    double val = in[idx++];
    if (aux_out->mineral_saturation_index.data != NULL &&
        m < aux_out->mineral_saturation_index.size) {
      aux_out->mineral_saturation_index.data[m] = val;
    }
  }

  /* Mineral reaction rates */
  for (int m = 0; m < engine->num_minerals; ++m) {
    double val = in[idx++];
    if (aux_out->mineral_reaction_rate.data != NULL &&
        m < aux_out->mineral_reaction_rate.size) {
      aux_out->mineral_reaction_rate.data[m] = val;
    }
  }

  /* Non-mineral aqueous kinetic rates */
  for (int k = 0; k < engine->num_aqueous_kinetics; ++k) {
    double val = in[idx++];
    if (aux_out->aqueous_kinetic_rate.data != NULL &&
        k < aux_out->aqueous_kinetic_rate.size) {
      aux_out->aqueous_kinetic_rate.data[k] = val;
    }
  }

  /* Primary free-ion molalities */
  for (int i = 0; i < engine->num_primary; ++i) {
    double val = in[idx++];
    if (aux_out->primary_free_ion_concentration.data != NULL &&
        i < aux_out->primary_free_ion_concentration.size) {
      aux_out->primary_free_ion_concentration.data[i] = val;
    }
  }

  /* Primary linear activity coefficients */
  for (int i = 0; i < engine->num_primary; ++i) {
    double val = in[idx++];
    if (aux_out->primary_activity_coeff.data != NULL &&
        i < aux_out->primary_activity_coeff.size) {
      aux_out->primary_activity_coeff.data[i] = val;
    }
  }

  /* Secondary aqueous complex molalities */
  for (int i = 0; i < engine->num_aqueous_complexes; ++i) {
    double val = in[idx++];
    if (aux_out->secondary_free_ion_concentration.data != NULL &&
        i < aux_out->secondary_free_ion_concentration.size) {
      aux_out->secondary_free_ion_concentration.data[i] = val;
    }
  }

  /* Secondary linear activity coefficients */
  for (int i = 0; i < engine->num_aqueous_complexes; ++i) {
    double val = in[idx++];
    if (aux_out->secondary_activity_coeff.data != NULL &&
        i < aux_out->secondary_activity_coeff.size) {
      aux_out->secondary_activity_coeff.data[i] = val;
    }
  }

  /* Gas partial pressures [bar] */
  for (int g = 0; g < engine->num_gases; ++g) {
    double val = in[idx++];
    if (aux_out->gas_partial_pressure.data != NULL &&
        g < aux_out->gas_partial_pressure.size) {
      aux_out->gas_partial_pressure.data[g] = val;
    }
  }

  status->error = kAlquimiaNoError;
  status->message[0] = '\0';
}

void phreeqc_alquimia_getproblemmetadata(void* pft_engine_state,
                                         AlquimiaProblemMetaData* meta_data,
                                         AlquimiaEngineStatus* status) {
  if (pft_engine_state == NULL || *(void**)pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getproblemmetadata: engine_state pointer is NULL.");
    return;
  }
  if (meta_data == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getproblemmetadata: meta_data pointer is NULL.");
    return;
  }
  void** pft_engine_state_ptr = (void**)pft_engine_state;
  PhreeqcRMEngineState* engine = (PhreeqcRMEngineState*)(*pft_engine_state_ptr);

  if (meta_data->primary_names.data != NULL) {
    for (int i = 0; i < engine->num_primary && i < meta_data->primary_names.size; ++i) {
      if (meta_data->primary_names.data[i]) free(meta_data->primary_names.data[i]);
      meta_data->primary_names.data[i] = AlquimiaStringDup(engine->primary_names[i]);
      if (meta_data->positivity.data != NULL && i < meta_data->positivity.size) {
        if (AlquimiaCaseInsensitiveStringCompare(engine->primary_names[i], "Charge") ||
            AlquimiaCaseInsensitiveStringCompare(engine->primary_names[i], "H") ||
            AlquimiaCaseInsensitiveStringCompare(engine->primary_names[i], "O")) {
          meta_data->positivity.data[i] = 0;
        } else {
          meta_data->positivity.data[i] = 1;
        }
      }
    }
  }

  if (meta_data->mineral_names.data != NULL) {
    for (int i = 0; i < engine->num_minerals && i < meta_data->mineral_names.size; ++i) {
      if (meta_data->mineral_names.data[i]) free(meta_data->mineral_names.data[i]);
      meta_data->mineral_names.data[i] = AlquimiaStringDup(engine->mineral_names[i]);
    }
  }

  if (meta_data->surface_site_names.data != NULL) {
    for (int i = 0; i < engine->num_surface_sites && i < meta_data->surface_site_names.size; ++i) {
      if (meta_data->surface_site_names.data[i]) free(meta_data->surface_site_names.data[i]);
      meta_data->surface_site_names.data[i] = AlquimiaStringDup(engine->surface_site_names[i]);
    }
  }

  if (meta_data->ion_exchange_names.data != NULL) {
    for (int i = 0; i < engine->num_ion_exchange_sites && i < meta_data->ion_exchange_names.size; ++i) {
      if (meta_data->ion_exchange_names.data[i]) free(meta_data->ion_exchange_names.data[i]);
      meta_data->ion_exchange_names.data[i] = AlquimiaStringDup(engine->ion_exchange_names[i]);
    }
  }

  if (meta_data->aqueous_kinetic_names.data != NULL) {
    for (int i = 0; i < engine->num_aqueous_kinetics && i < meta_data->aqueous_kinetic_names.size; ++i) {
      if (meta_data->aqueous_kinetic_names.data[i]) free(meta_data->aqueous_kinetic_names.data[i]);
      meta_data->aqueous_kinetic_names.data[i] = AlquimiaStringDup(engine->aqueous_kinetic_names[i]);
    }
  }

  if (meta_data->gas_names.data != NULL) {
    for (int i = 0; i < engine->num_gases && i < meta_data->gas_names.size; ++i) {
      if (meta_data->gas_names.data[i]) free(meta_data->gas_names.data[i]);
      meta_data->gas_names.data[i] = AlquimiaStringDup(engine->gas_names[i]);
    }
  }

  if (meta_data->aqueous_complex_names.data != NULL) {
    for (int i = 0; i < engine->num_aqueous_complexes &&
                    i < meta_data->aqueous_complex_names.size; ++i) {
      if (meta_data->aqueous_complex_names.data[i]) free(meta_data->aqueous_complex_names.data[i]);
      meta_data->aqueous_complex_names.data[i] = AlquimiaStringDup(engine->aqueous_complex_names[i]);
    }
  }

  status->error = kAlquimiaNoError;
  status->message[0] = '\0';
}
