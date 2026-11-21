/* -*-  mode: c++; c-default-style: "google"; indent-tabs-mode: nil -*- */

#include "alquimia/phreeqc_alquimia_interface.h"
#include "alquimia/alquimia_memory.h"
#include "alquimia/alquimia_util.h"
#include "alquimia/alquimia_constants.h"
#include "RM_interface_C.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
  FreeStringArray(&engine->mineral_names, engine->num_minerals);
  free(engine->mineral_is_kinetic);
  FreeStringArray(&engine->aqueous_kinetic_names, engine->num_aqueous_kinetics);
  FreeStringArray(&engine->surface_site_names, engine->num_surface_sites);
  FreeStringArray(&engine->ion_exchange_names, engine->num_ion_exchange_sites);
  FreeStringArray(&engine->gas_names, engine->num_gases);
  free(engine);
}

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

/* Dynamic table of <element> -> <master_species> parsed from SOLUTION_MASTER_SPECIES */
typedef struct {
  char** elements;
  char** species;
  int count;
  int cap;
} PhreeqcMasterSpeciesTable;

static void FreeMasterSpeciesTable(PhreeqcMasterSpeciesTable* tbl) {
  if (tbl == NULL) return;
  for (int i = 0; i < tbl->count; ++i) {
    free(tbl->elements[i]);
    free(tbl->species[i]);
  }
  free(tbl->elements);
  free(tbl->species);
  tbl->elements = NULL;
  tbl->species = NULL;
  tbl->count = 0;
  tbl->cap = 0;
}

static bool SetMasterSpeciesEntry(PhreeqcMasterSpeciesTable* tbl,
                                  const char* element,
                                  const char* species) {
  for (int i = 0; i < tbl->count; ++i) {
    if (strcmp(tbl->elements[i], element) == 0) {
      char* dup = AlquimiaStringDup(species);
      if (dup == NULL) return false;
      free(tbl->species[i]);
      tbl->species[i] = dup;
      return true;
    }
  }
  if (tbl->count == tbl->cap) {
    int new_cap = (tbl->cap > 0) ? (tbl->cap * 2) : 64;
    char** new_elems = (char**)realloc(tbl->elements, (size_t)new_cap * sizeof(char*));
    if (new_elems == NULL) return false;
    tbl->elements = new_elems;
    char** new_specs = (char**)realloc(tbl->species, (size_t)new_cap * sizeof(char*));
    if (new_specs == NULL) return false;
    tbl->species = new_specs;
    tbl->cap = new_cap;
  }
  tbl->elements[tbl->count] = AlquimiaStringDup(element);
  tbl->species[tbl->count] = AlquimiaStringDup(species);
  if (tbl->elements[tbl->count] == NULL || tbl->species[tbl->count] == NULL) {
    free(tbl->elements[tbl->count]);
    free(tbl->species[tbl->count]);
    return false;
  }
  tbl->count++;
  return true;
}

static const char* LookupMasterSpecies(const PhreeqcMasterSpeciesTable* tbl,
                                       const char* element) {
  if (tbl == NULL || element == NULL) return NULL;
  for (int i = 0; i < tbl->count; ++i) {
    if (strcmp(tbl->elements[i], element) == 0) {
      return tbl->species[i];
    }
  }
  return NULL;
}

/* Top-level PHREEQC input keywords (from PHREEQC Keywords.h) that delimit data blocks */
static bool IsPhreeqcBlockKeyword(const char* tok) {
  static const char* const kKeywords[] = {
      "ADVECTION",
      "CALCULATE_VALUES",
      "COPY",
      "DATABASE",
      "DELETE",
      "DUMP",
      "END",
      "EQUILIBRIUM_PHASES",
      "EQUILIBRIUM_PHASES_MIX",
      "EQUILIBRIUM_PHASES_MODIFY",
      "EQUILIBRIUM_PHASES_RAW",
      "EXCHANGE",
      "EXCHANGE_MASTER_SPECIES",
      "EXCHANGE_MIX",
      "EXCHANGE_MODIFY",
      "EXCHANGE_RAW",
      "EXCHANGE_SPECIES",
      "GAS_BINARY_PARAMETERS",
      "GAS_PHASE",
      "GAS_PHASE_MIX",
      "GAS_PHASE_MODIFY",
      "GAS_PHASE_RAW",
      "INCLUDE$",
      "INCREMENTAL_REACTIONS",
      "INVERSE_MODELING",
      "ISOTOPES",
      "ISOTOPE_ALPHAS",
      "ISOTOPE_RATIOS",
      "KINETICS",
      "KINETICS_MIX",
      "KINETICS_MODIFY",
      "KINETICS_RAW",
      "KNOBS",
      "LLNL_AQUEOUS_MODEL_PARAMETERS",
      "MEAN_GAMMAS",
      "MIX",
      "MIX_RAW",
      "NAMED_EXPRESSIONS",
      "PHASES",
      "PITZER",
      "PPASSEMBLAGE_MIX",
      "PRINT",
      "RATES",
      "RATE_PARAMETERS_HERMANSKA",
      "RATE_PARAMETERS_PK",
      "RATE_PARAMETERS_SVD",
      "REACTION",
      "REACTION_MODIFY",
      "REACTION_PRESSURE",
      "REACTION_PRESSURE_MODIFY",
      "REACTION_PRESSURE_RAW",
      "REACTION_RAW",
      "REACTION_TEMPERATURE",
      "REACTION_TEMPERATURE_MODIFY",
      "REACTION_TEMPERATURE_RAW",
      "RUN_CELLS",
      "SAVE",
      "SELECTED_OUTPUT",
      "SIT",
      "SOLID_SOLUTIONS",
      "SOLID_SOLUTIONS_MODIFY",
      "SOLID_SOLUTIONS_RAW",
      "SOLUTION",
      "SOLUTION_MASTER_SPECIES",
      "SOLUTION_MIX",
      "SOLUTION_MODIFY",
      "SOLUTION_RAW",
      "SOLUTION_SPECIES",
      "SOLUTION_SPREAD",
      "SSASSEMBLAGE_MIX",
      "SURFACE",
      "SURFACE_MASTER_SPECIES",
      "SURFACE_MIX",
      "SURFACE_MODIFY",
      "SURFACE_RAW",
      "SURFACE_SPECIES",
      "TITLE",
      "TRANSPORT",
      "USE",
      "USER_GRAPH",
      "USER_PRINT",
      "USER_PUNCH",
  };
  for (size_t i = 0; i < sizeof(kKeywords) / sizeof(kKeywords[0]); ++i) {
    if (AlquimiaCaseInsensitiveStringCompare(tok, kKeywords[i])) {
      return true;
    }
  }
  return false;
}

/* Parse all SOLUTION_MASTER_SPECIES blocks from PHREEQC database/input text */
static void ParseMasterSpeciesFromText(const char* text,
                                       PhreeqcMasterSpeciesTable* tbl) {
  if (text == NULL || tbl == NULL) return;
  bool in_master = false;
  const char* line = text;
  while (*line != '\0') {
    const char* eol = strchr(line, '\n');
    size_t phys_len = (eol != NULL) ? (size_t)(eol - line) : strlen(line);

    /* Strip '#' comment and trailing CR on the physical line */
    size_t clean_len = phys_len;
    for (size_t i = 0; i < phys_len; ++i) {
      if (line[i] == '#') {
        clean_len = i;
        break;
      }
    }
    while (clean_len > 0 && line[clean_len - 1] == '\r') {
      --clean_len;
    }

    /* Process ';'-separated logical statements within the physical line */
    const char* stmt = line;
    const char* phys_end = line + clean_len;
    while (stmt <= phys_end) {
      const char* semi = (const char*)memchr(stmt, ';', (size_t)(phys_end - stmt));
      const char* stmt_end = (semi != NULL) ? semi : phys_end;

      const char* p = stmt;
      while (p < stmt_end && isspace((unsigned char)*p)) ++p;
      if (p < stmt_end) {
        const char* t1_start = p;
        while (p < stmt_end && !isspace((unsigned char)*p)) ++p;
        size_t t1_len = (size_t)(p - t1_start);
        char tok1[128];
        if (t1_len > 0 && t1_len < sizeof(tok1)) {
          memcpy(tok1, t1_start, t1_len);
          tok1[t1_len] = '\0';

          if (AlquimiaCaseInsensitiveStringCompare(tok1, "SOLUTION_MASTER_SPECIES")) {
            in_master = true;
          } else if (IsPhreeqcBlockKeyword(tok1)) {
            in_master = false;
          } else if (in_master && tok1[0] != '-') {
            while (p < stmt_end && isspace((unsigned char)*p)) ++p;
            const char* t2_start = p;
            while (p < stmt_end && !isspace((unsigned char)*p)) ++p;
            size_t t2_len = (size_t)(p - t2_start);
            char tok2[128];
            if (t2_len > 0 && t2_len < sizeof(tok2)) {
              memcpy(tok2, t2_start, t2_len);
              tok2[t2_len] = '\0';
              SetMasterSpeciesEntry(tbl, tok1, tok2);
            }
          }
        }
      }

      if (semi == NULL) break;
      stmt = semi + 1;
    }

    if (eol == NULL) break;
    line = eol + 1;
  }
}

static void ParseMasterSpeciesFromFile(const char* filepath,
                                       PhreeqcMasterSpeciesTable* tbl) {
  if (filepath == NULL || tbl == NULL) return;
  FILE* fp = fopen(filepath, "rb");
  if (fp == NULL) return;
  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    return;
  }
  long flen = ftell(fp);
  if (flen < 0 || fseek(fp, 0, SEEK_SET) != 0) {
    fclose(fp);
    return;
  }
  char* buf = (char*)malloc((size_t)flen + 1);
  if (buf == NULL) {
    fclose(fp);
    return;
  }
  size_t nread = fread(buf, 1, (size_t)flen, fp);
  fclose(fp);
  buf[nread] = '\0';
  ParseMasterSpeciesFromText(buf, tbl);
  free(buf);
}

/* Read a PHREEQC input file, extract any top-level DATABASE directive (resolving
 * paths relative to input_filename's directory so the same file works in both
 * standalone PHREEQC and PhreeqcRM), load the database via RM_LoadDatabase,
 * record SOLUTION_MASTER_SPECIES definitions, and execute the remaining input
 * via RM_RunString. */
static int LoadDatabaseAndRunInputFile(int rm_id,
                                       const char* input_filename,
                                       PhreeqcMasterSpeciesTable* master_table,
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

  /* Resolve and load database */
  char resolved_db[2048];
  if (db_path[0] != '\0') {
    if (db_path[0] == '/' || input_dir[0] == '\0') {
      snprintf(resolved_db, sizeof(resolved_db), "%s", db_path);
    } else {
      snprintf(resolved_db, sizeof(resolved_db), "%s/%s", input_dir, db_path);
      FILE* test_fp = fopen(resolved_db, "rb");
      if (test_fp != NULL) {
        fclose(test_fp);
      } else {
        /* Fallback to CWD-relative path */
        snprintf(resolved_db, sizeof(resolved_db), "%s", db_path);
      }
    }
  } else if (has_inline_master_species) {
    /* Self-contained PHREEQC file defining its own SOLUTION_MASTER_SPECIES */
    int rm_status = RM_LoadDatabase(rm_id, input_filename);
    if (rm_status < 0) {
      FreeStringBuffer(&cleaned_input);
      status->error = rm_status;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: RM_LoadDatabase failed for self-contained '%s'.",
               input_filename);
      return rm_status;
    }
    int run_status = RM_RunString(rm_id, 1, 1, 1, cleaned_input.data);
    if (run_status >= 0) {
      ParseMasterSpeciesFromText(cleaned_input.data, master_table);
    }
    FreeStringBuffer(&cleaned_input);
    if (run_status < 0) {
      status->error = run_status;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_setup: RM_RunString failed for '%s'.", input_filename);
    }
    return run_status;
  } else {
    /* Default to phreeqc.dat in input_dir or CWD */
    if (input_dir[0] != '\0') {
      snprintf(resolved_db, sizeof(resolved_db), "%s/phreeqc.dat", input_dir);
      FILE* test_fp = fopen(resolved_db, "rb");
      if (test_fp != NULL) {
        fclose(test_fp);
      } else {
        snprintf(resolved_db, sizeof(resolved_db), "phreeqc.dat");
      }
    } else {
      snprintf(resolved_db, sizeof(resolved_db), "phreeqc.dat");
    }
  }

  int db_status = RM_LoadDatabase(rm_id, resolved_db);
  if (db_status < 0) {
    FreeStringBuffer(&cleaned_input);
    status->error = db_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: RM_LoadDatabase failed for '%s'.", resolved_db);
    return db_status;
  }
  ParseMasterSpeciesFromFile(resolved_db, master_table);

  int run_status = RM_RunString(rm_id, 1, 1, 1, cleaned_input.data);
  if (run_status >= 0) {
    ParseMasterSpeciesFromText(cleaned_input.data, master_table);
  }
  FreeStringBuffer(&cleaned_input);
  if (run_status < 0) {
    status->error = run_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: RM_RunString failed for '%s'.", input_filename);
    return run_status;
  }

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
    if (engine->num_gases > 0) {
      double* gas_moles = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      double* gas_press_atm = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      gas_pressures_bar = (double*)calloc((size_t)engine->num_gases, sizeof(double));
      double gas_vol_l = 0.0;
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
      free(gas_moles);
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
    }

    free(gas_pressures_bar);
  }

  free(sel_out);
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

  /* Load thermodynamic database, record SOLUTION_MASTER_SPECIES definitions, and
   * execute input file definitions on workers, InitialPhreeqc, and Utility instances. */
  PhreeqcMasterSpeciesTable master_table = {NULL, NULL, 0, 0};
  int rm_status = LoadDatabaseAndRunInputFile(engine->rm_id, input_filename, &master_table, status);
  if (rm_status < 0) {
    FreeMasterSpeciesTable(&master_table);
    RM_Destroy(engine->rm_id);
    FreePhreeqcEngineState(engine);
    return;
  }

  /* Discover components, species, phases, surfaces, exchangers, gases, and kinetics */
  engine->num_primary = RM_FindComponents(engine->rm_id);
  if (engine->num_primary < 0) {
    status->error = engine->num_primary;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: RM_FindComponents failed.");
    FreeMasterSpeciesTable(&master_table);
    RM_Destroy(engine->rm_id);
    FreePhreeqcEngineState(engine);
    return;
  }

  char name_buf[256];

  /* 1. Primary component names */
  if (engine->num_primary > 0) {
    engine->primary_names = (char**)calloc((size_t)engine->num_primary, sizeof(char*));
    engine->primary_species_idx = (int*)malloc((size_t)engine->num_primary * sizeof(int));
    for (int i = 0; i < engine->num_primary; ++i) {
      name_buf[0] = '\0';
      RM_GetComponent(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      engine->primary_names[i] = AlquimiaStringDup(name_buf);
      engine->primary_species_idx[i] = -1;
    }
  }

  /* 2. Aqueous species partitioning using SOLUTION_MASTER_SPECIES from the database */
  engine->total_species = RM_GetSpeciesCount(engine->rm_id);
  if (engine->total_species < 0) engine->total_species = 0;
  if (engine->total_species > 0) {
    char** all_sp_names = (char**)calloc((size_t)engine->total_species, sizeof(char*));
    bool* claimed = (bool*)calloc((size_t)engine->total_species, sizeof(bool));
    for (int i = 0; i < engine->total_species; ++i) {
      name_buf[0] = '\0';
      RM_GetSpeciesName(engine->rm_id, i, name_buf, (int)sizeof(name_buf));
      all_sp_names[i] = AlquimiaStringDup(name_buf);
    }

    for (int c = 0; c < engine->num_primary; ++c) {
      const char* master_sp = LookupMasterSpecies(&master_table, engine->primary_names[c]);
      if (master_sp != NULL) {
        for (int i = 0; i < engine->total_species; ++i) {
          if (!claimed[i] && strcmp(all_sp_names[i], master_sp) == 0) {
            engine->primary_species_idx[c] = i;
            claimed[i] = true;
            break;
          }
        }
      }
    }

    int sec_count = 0;
    for (int i = 0; i < engine->total_species; ++i) {
      if (!claimed[i]) ++sec_count;
    }
    engine->num_aqueous_complexes = sec_count;
    if (sec_count > 0) {
      engine->secondary_species_idx = (int*)malloc((size_t)sec_count * sizeof(int));
      int pos = 0;
      for (int i = 0; i < engine->total_species; ++i) {
        if (!claimed[i]) {
          engine->secondary_species_idx[pos++] = i;
        }
      }
    }

    FreeStringArray(&all_sp_names, engine->total_species);
    free(claimed);
  } else {
    engine->num_aqueous_complexes = 0;
  }
  FreeMasterSpeciesTable(&master_table);

  /* 3. Gas component names */
  engine->num_gases = RM_GetGasComponentsCount(engine->rm_id);
  if (engine->num_gases < 0) engine->num_gases = 0;
  if (engine->num_gases > 0) {
    engine->gas_names = (char**)calloc((size_t)engine->num_gases, sizeof(char*));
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

  /* 8. Configure SELECTED_OUTPUT 333 / USER_PUNCH 333 on workers */
  if (!ConfigureSelectedOutput(engine)) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_setup: Failed to configure SELECTED_OUTPUT / USER_PUNCH.");
    RM_Destroy(engine->rm_id);
    FreePhreeqcEngineState(engine);
    return;
  }

  /* Compute per-cell aux_doubles snapshot length */
  engine->num_aux_doubles = 1 +                              /* pH */
                            2 * engine->num_minerals +       /* SI + reaction rate */
                            engine->num_aqueous_kinetics +   /* kinetic rate */
                            2 * engine->num_primary +        /* primary molal + gamma */
                            2 * engine->num_aqueous_complexes + /* secondary molal + gamma */
                            engine->num_gases;               /* gas partial pressure */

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
  functionality->thread_safe = true;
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

  /* Parse trailing non-negative condition number from condition->name (defaults to 1) */
  int condition_index = 1;
  const char* p = condition->name + strlen(condition->name);
  while (p > condition->name && isdigit((unsigned char)*(p - 1))) {
    p--;
  }
  if (*p != '\0') {
    condition_index = atoi(p);
  }
  if (condition_index < 0) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: Invalid negative condition index %d parsed from '%s'.",
             condition_index, condition->name);
    return;
  }

  /* Set cell porosity, saturation, T, P, and water density BEFORE mapping initial entities
   * so PhreeqcRM scales solution volume (saturation * porosity * RV) consistently. */
  ApplyAlquimiaPropertiesToRM(engine->rm_id, props, state);

  /* Clear any previous reactants in worker cell 0, then transfer SOLUTION and all
   * matching reactants (EQUILIBRIUM_PHASES, EXCHANGE, SURFACE, GAS_PHASE,
   * SOLID_SOLUTIONS, KINETICS) defined for condition_index in InitialPhreeqc. */
  RM_RunString(engine->rm_id, 1, 0, 0, "DELETE; -cell 0\n");
  int module_cell = 0;
  int rm_status = RM_InitialPhreeqcCell2Module(engine->rm_id, condition_index, &module_cell, 1);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: RM_InitialPhreeqcCell2Module failed for condition '%s' (index %d).",
             condition->name, condition_index);
    return;
  }

  /* Run a zero-length reaction step (delta_t = 0) so initial speciation, equilibrium
   * phases, and SELECTED_OUTPUT 333 are computed at t = 0 without advancing kinetics. */
  RM_SetTime(engine->rm_id, 0.0);
  RM_SetTimeStep(engine->rm_id, 0.0);
  rm_status = RM_RunCells(engine->rm_id);
  if (rm_status < 0) {
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_processcondition: Initial RM_RunCells(dt=0) failed for condition '%s'.",
             condition->name);
    return;
  }

  /* Encode a strictly negative state index -(condition_index + 1) so condition 0
   * maps to -1 and never collides with non-negative cell natural_ids (>= 0). */
  int state_index = -(condition_index + 1);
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

  status->error = kAlquimiaNoError;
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

  /* 0. Restore cell state from previous time step, or cold-start condition on step 1 */
  int rm_status = RM_StateApply(engine->rm_id, natural_id);
  if (rm_status < 0) {
    if (aux_data != NULL && aux_data->aux_ints.size > 0 &&
        aux_data->aux_ints.data != NULL && aux_data->aux_ints.data[0] < 0) {
      rm_status = RM_StateApply(engine->rm_id, aux_data->aux_ints.data[0]);
    }
    if (rm_status < 0) {
      status->error = rm_status;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_reactionstepoperatorsplit: Failed to apply initial state for natural_id %d.",
               natural_id);
      status->converged = false;
      return;
    }
  }

  /* 1. Push time step and thermodynamic / porous-media properties */
  RM_SetTime(engine->rm_id, delta_t);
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
    status->error = rm_status;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_reactionstepoperatorsplit: RM_RunCells failed.");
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

  status->error = kAlquimiaNoError;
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
                                         int natural_id,
                                         AlquimiaEngineStatus* status) {
  (void)props;
  (void)state;

  if (pft_engine_state == NULL || *(void**)pft_engine_state == NULL) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getauxiliaryoutput: engine_state pointer is NULL.");
    return;
  }
  if (natural_id < 0) {
    status->error = kAlquimiaErrorEngineIntegrity;
    snprintf(status->message, kAlquimiaMaxStringLength,
             "phreeqc_alquimia_getauxiliaryoutput: natural_id (%d) must be non-negative.",
             natural_id);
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

  /* Validate that a state exists for natural_id (or cold-start condition at t = 0) */
  int rm_status = RM_StateApply(engine->rm_id, natural_id);
  if (rm_status < 0) {
    if (aux_data != NULL && aux_data->aux_ints.size > 0 &&
        aux_data->aux_ints.data != NULL && aux_data->aux_ints.data[0] < 0) {
      rm_status = RM_StateApply(engine->rm_id, aux_data->aux_ints.data[0]);
    }
    if (rm_status < 0) {
      status->error = rm_status;
      snprintf(status->message, kAlquimiaMaxStringLength,
               "phreeqc_alquimia_getauxiliaryoutput: RM_StateApply failed for natural_id %d.",
               natural_id);
      return;
    }
  }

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

  status->error = kAlquimiaNoError;
}
