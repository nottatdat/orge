/* orge as a DuckDB extension, on DuckDB's stable C extension API (v1.5.6: DuckDB 1.5.6 and all of 2.x). README.md describes the functions. */
#define DUCKDB_EXTENSION_NAME orge
#define DUCKDB_EXTENSION_API_VERSION_MAJOR 1
#define DUCKDB_EXTENSION_API_VERSION_MINOR 5
#define DUCKDB_EXTENSION_API_VERSION_PATCH 6
#include "duckdb_extension.h"
#include "orge_sql.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

DUCKDB_EXTENSION_EXTERN

/* ---- Reading DuckDB's vectors ---- */

typedef struct { duckdb_vector v; duckdb_logical_type type; duckdb_type id; const uint8_t *data; const uint64_t *valid; } Column;

static Column column(duckdb_vector v, duckdb_logical_type type) {
    return (Column){v, type, duckdb_get_type_id(type), duckdb_vector_get_data(v), duckdb_vector_get_validity(v)};
}

static bool valid(const Column *c, idx_t row) { return !c->valid || c->valid[row / 64] >> row % 64 & 1; }

static Str string_at(const Column *c, idx_t row) {
    const duckdb_string_t *s = (const duckdb_string_t *)c->data + row;
    return (Str){s->value.inlined.length <= 12 ? s->value.inlined.inlined : s->value.pointer.ptr, s->value.inlined.length};
}

static bool is_number(duckdb_type t) {
    switch (t) {
        case DUCKDB_TYPE_BOOLEAN: case DUCKDB_TYPE_TINYINT: case DUCKDB_TYPE_SMALLINT: case DUCKDB_TYPE_INTEGER: case DUCKDB_TYPE_BIGINT:
        case DUCKDB_TYPE_UTINYINT: case DUCKDB_TYPE_USMALLINT: case DUCKDB_TYPE_UINTEGER: case DUCKDB_TYPE_UBIGINT:
        case DUCKDB_TYPE_HUGEINT: case DUCKDB_TYPE_UHUGEINT: case DUCKDB_TYPE_FLOAT: case DUCKDB_TYPE_DOUBLE: case DUCKDB_TYPE_DECIMAL: case DUCKDB_TYPE_SQLNULL: return true;
        default: return false;
    }
}

static int kind_of_type(duckdb_type t) { return is_number(t) ? NUMBER : t == DUCKDB_TYPE_VARCHAR || t == DUCKDB_TYPE_ENUM ? TEXT : OTHER; }

/* Writes `n` numbers to every `step`th place of `out`; NULL becomes NaN. */
static void read_numbers(const Column *c, idx_t n, float *out, size_t step) {
    duckdb_type id = c->id;
    double unit = 1;
    if (id == DUCKDB_TYPE_DECIMAL) {
        id = duckdb_decimal_internal_type(c->type);
        for (int i = duckdb_decimal_scale(c->type); i--;) unit *= 10;
    }
#define EACH(T, VALUE) { const T *d = (const T *)c->data; for (idx_t i = 0; i < n; i++) out[i * step] = VALUE; break; }
    switch (id) {
        case DUCKDB_TYPE_BOOLEAN: EACH(bool, d[i])
        case DUCKDB_TYPE_TINYINT: EACH(int8_t, d[i])
        case DUCKDB_TYPE_SMALLINT: EACH(int16_t, d[i] / unit)
        case DUCKDB_TYPE_INTEGER: EACH(int32_t, d[i] / unit)
        case DUCKDB_TYPE_BIGINT: EACH(int64_t, d[i] / unit)
        case DUCKDB_TYPE_UTINYINT: EACH(uint8_t, d[i])
        case DUCKDB_TYPE_USMALLINT: EACH(uint16_t, d[i])
        case DUCKDB_TYPE_UINTEGER: EACH(uint32_t, d[i])
        case DUCKDB_TYPE_UBIGINT: EACH(uint64_t, d[i])
        case DUCKDB_TYPE_HUGEINT: EACH(duckdb_hugeint, duckdb_hugeint_to_double(d[i]) / unit)
        case DUCKDB_TYPE_UHUGEINT: EACH(duckdb_uhugeint, duckdb_uhugeint_to_double(d[i]))
        case DUCKDB_TYPE_FLOAT: EACH(float, d[i])
        case DUCKDB_TYPE_DOUBLE: EACH(double, d[i])
        default: for (idx_t i = 0; i < n; i++) out[i * step] = NAN; /* the type of a bare NULL */
    }
    if (c->valid) for (idx_t i = 0; i < n; i++) if (!valid(c, i)) out[i * step] = NAN;
}

/* Rows of features with the memory behind them. */
typedef struct { Rows rows; Schema *schema; char **labels; size_t label_count; } Features;

static void features_free(Features *f) {
    for (size_t i = 0; i < f->label_count; i++) duckdb_free(f->labels[i]);
    free(f->labels), free(f->rows.x), free(f->rows.text);
    schema_free(f->schema);
}

static uint32_t enum_code(const Column *c, idx_t row) {
    duckdb_type t = duckdb_enum_internal_type(c->type);
    return t == DUCKDB_TYPE_UTINYINT ? c->data[row] : t == DUCKDB_TYPE_USMALLINT ? ((const uint16_t *)c->data)[row] : ((const uint32_t *)c->data)[row];
}

static void read_text(Features *f, const Column *c, idx_t n, Str *out, size_t step) {
    char **labels = NULL;
    if (c->id == DUCKDB_TYPE_ENUM) {
        uint32_t size = duckdb_enum_dictionary_size(c->type);
        f->labels = realloc(f->labels, (f->label_count + size) * sizeof(char *));
        labels = f->labels + f->label_count;
        memset(labels, 0, size * sizeof(char *));
        f->label_count += size;
    }
    for (idx_t i = 0; i < n; i++) {
        Str s = {0};
        if (valid(c, i) && labels) {
            uint32_t code = enum_code(c, i);
            if (!labels[code]) labels[code] = duckdb_enum_dictionary_value(c->type, code);
            s = (Str){labels[code], strlen(labels[code])};
        } else if (valid(c, i)) s = string_at(c, i);
        out[i * step] = s;
    }
}

/* The columns of a STRUCT type. */
static Schema *struct_schema(duckdb_logical_type type) {
    Schema *s = schema_new(duckdb_struct_type_child_count(type), true);
    for (uint32_t i = 0; i < s->cols; i++) {
        char *name = duckdb_struct_type_child_name(type, i);
        duckdb_logical_type t = duckdb_struct_type_child_type(type, i);
        s->names[i] = strdup(name);
        s->kind[i] = kind_of_type(duckdb_get_type_id(t));
        s->texts += s->kind[i] == TEXT;
        duckdb_free(name);
        duckdb_destroy_logical_type(&t);
    }
    return s;
}

static bool read_struct(Features *f, const Column *c, idx_t n) {
    f->schema = struct_schema(c->type);
    uint32_t cols = f->schema->cols, texts = f->schema->texts;
    f->rows = (Rows){f->schema, n, malloc((n * cols + 1) * sizeof(float)), malloc((n * texts + 1) * sizeof(Str))};
    for (uint32_t i = 0, at = 0; i < cols; i++) {
        duckdb_logical_type t = duckdb_struct_type_child_type(c->type, i);
        Column child = column(duckdb_struct_vector_get_child(c->v, i), t);
        if (f->schema->kind[i] == NUMBER) read_numbers(&child, n, f->rows.x + i, cols);
        else for (idx_t r = 0; r < n; r++) f->rows.x[r * cols + i] = NAN;
        if (f->schema->kind[i] == TEXT) read_text(f, &child, n, f->rows.text + at++, texts);
        duckdb_destroy_logical_type(&t);
    }
    return true;
}

/* A LIST or an ARRAY of numbers or texts. */
static bool read_list(Features *f, const Column *c, idx_t n, char *err) {
    bool array = c->id == DUCKDB_TYPE_ARRAY;
    const duckdb_list_entry *entry = (const duckdb_list_entry *)c->data;
    uint64_t cols = array ? duckdb_array_type_array_size(c->type) : 0, size = array ? n * cols : duckdb_list_vector_get_size(c->v);
    for (idx_t i = 0, first = 1; i < n && !array; i++) {
        if (!valid(c, i)) continue;
        if (!first && entry[i].length != cols) return fail(err, "some rows have %llu features and others %llu", (unsigned long long)cols, (unsigned long long)entry[i].length);
        cols = entry[i].length, first = 0;
    }
    if (cols > INT32_MAX) return fail(err, "too many features");
    duckdb_logical_type t = array ? duckdb_array_type_child_type(c->type) : duckdb_list_type_child_type(c->type);
    Column child = column(array ? duckdb_array_vector_get_child(c->v) : duckdb_list_vector_get_child(c->v), t);
    int kind = kind_of_type(child.id);
    f->schema = schema_new(cols, false);
    memset(f->schema->kind, kind, cols);
    f->schema->texts = kind == TEXT ? cols : 0;
    f->rows = (Rows){f->schema, n, malloc((n * cols + 1) * sizeof(float)), malloc((kind == TEXT ? n * cols + 1 : 1) * sizeof(Str))};
    float *x = kind == NUMBER ? malloc((size + 1) * sizeof *x) : NULL;
    Str *text = kind == TEXT ? malloc((size + 1) * sizeof *text) : NULL;
    if (x) read_numbers(&child, size, x, 1);
    if (text) read_text(f, &child, size, text, 1);
    for (idx_t i = 0; i < n; i++) {
        uint64_t from = array ? i * cols : entry[i].offset;
        bool given = valid(c, i);
        if (given && x) memcpy(f->rows.x + i * cols, x + from, cols * sizeof *x);
        else for (uint64_t j = 0; j < cols; j++) f->rows.x[i * cols + j] = NAN;
        if (given && text) memcpy(f->rows.text + i * cols, text + from, cols * sizeof *text);
    }
    free(x), free(text);
    duckdb_destroy_logical_type(&t);
    return true;
}

static bool read_features(Features *f, const Column *c, idx_t n, char *err) {
    if (c->id == DUCKDB_TYPE_STRUCT) return read_struct(f, c, n);
    if (c->id == DUCKDB_TYPE_LIST || c->id == DUCKDB_TYPE_ARRAY) return read_list(f, c, n, err);
    return fail(err, "the features must be a STRUCT such as {'age': age, 'job': job}, or a list of numbers");
}

/* ---- orge_train ---- */

/* The third argument: per row the columns of Extras, and one text of name=value lines, `run[i]` for row i. */
typedef struct { Extras extras; Str *lines, *models; } Options;

static void options_free(Options *o, idx_t n) {
    for (idx_t i = 0; i < n && o->lines; i++) if (!i || o->lines[i].p != o->lines[i - 1].p) free((char *)o->lines[i].p);
    for (int i = 0; i < FLOATS; i++) free(o->extras.floats[i]);
    free(o->extras.group), free(o->extras.order), free(o->lines), free(o->models);
}

static const char *const floats[FLOATS] = {"label", "weight", "base_margin", "label_lower_bound", "label_upper_bound"};

/* Whole numbers of any type, also dates and times. */
static bool read_whole(const Column *c, idx_t n, const char *name, int64_t *out, char *err) {
    for (idx_t i = 0; i < n; i++) {
        if (!valid(c, i)) return fail(err, "`%s` is NULL in some row", name);
        switch (c->id) {
            case DUCKDB_TYPE_TINYINT: out[i] = ((int8_t *)c->data)[i]; break;
            case DUCKDB_TYPE_SMALLINT: out[i] = ((int16_t *)c->data)[i]; break;
            case DUCKDB_TYPE_INTEGER: case DUCKDB_TYPE_DATE: out[i] = ((int32_t *)c->data)[i]; break;
            case DUCKDB_TYPE_UTINYINT: out[i] = c->data[i]; break;
            case DUCKDB_TYPE_USMALLINT: out[i] = ((uint16_t *)c->data)[i]; break;
            case DUCKDB_TYPE_UINTEGER: out[i] = ((uint32_t *)c->data)[i]; break;
            case DUCKDB_TYPE_UBIGINT: out[i] = ((uint64_t *)c->data)[i] ^ 1ull << 63; break;
            case DUCKDB_TYPE_BIGINT: case DUCKDB_TYPE_TIMESTAMP: case DUCKDB_TYPE_TIMESTAMP_S: case DUCKDB_TYPE_TIMESTAMP_MS: case DUCKDB_TYPE_TIMESTAMP_NS:
            case DUCKDB_TYPE_TIMESTAMP_TZ: out[i] = ((int64_t *)c->data)[i]; break;
            default: return fail(err, "`%s` must be a whole number, a date or a timestamp", name);
        }
    }
    return true;
}

static uint64_t text_hash(Str s) {
    uint64_t h = 14695981039346656037u;
    for (size_t i = 0; i < s.len; i++) h = (h ^ (uint8_t)s.p[i]) * 1099511628211u;
    return h ^ h >> 31;
}

static bool equal_rows(const Column *c, idx_t a, idx_t b) {
    if (valid(c, a) != valid(c, b)) return false;
    if (!valid(c, a)) return true;
    duckdb_type id = c->id == DUCKDB_TYPE_DECIMAL ? duckdb_decimal_internal_type(c->type) : c->id;
    size_t size;
    switch (id) {
        case DUCKDB_TYPE_VARCHAR: case DUCKDB_TYPE_BLOB: {
            Str x = string_at(c, a), y = string_at(c, b);
            return x.len == y.len && (x.p == y.p || !memcmp(x.p, y.p, x.len));
        }
        case DUCKDB_TYPE_BOOLEAN: case DUCKDB_TYPE_TINYINT: case DUCKDB_TYPE_UTINYINT: size = 1; break;
        case DUCKDB_TYPE_SMALLINT: case DUCKDB_TYPE_USMALLINT: size = 2; break;
        case DUCKDB_TYPE_INTEGER: case DUCKDB_TYPE_UINTEGER: case DUCKDB_TYPE_FLOAT: size = 4; break;
        case DUCKDB_TYPE_BIGINT: case DUCKDB_TYPE_UBIGINT: case DUCKDB_TYPE_DOUBLE: size = 8; break;
        default: size = 16;
    }
    return !memcmp(c->data + a * size, c->data + b * size, size);
}

/* Appends name=value for one row; a NULL leaves the parameter out. */
static bool write_option(FILE *out, const char *name, const Column *c, idx_t row, char *err) {
    if (!valid(c, row) || c->id == DUCKDB_TYPE_SQLNULL) return true;
    fprintf(out, "%s=", name);
    duckdb_type id = c->id == DUCKDB_TYPE_DECIMAL ? duckdb_decimal_internal_type(c->type) : c->id;
    long long whole = 0;
    switch (id) {
        case DUCKDB_TYPE_VARCHAR: {
            Str s = string_at(c, row);
            if (memchr(s.p, '\n', s.len)) return fail(err, "the parameter `%s` contains a line break", name);
            fwrite(s.p, 1, s.len, out);
            fputc('\n', out);
            return true;
        }
        case DUCKDB_TYPE_FLOAT: fprintf(out, "%.9g\n", ((float *)c->data)[row]); return true;
        case DUCKDB_TYPE_DOUBLE: fprintf(out, "%.17g\n", ((double *)c->data)[row]); return true;
        case DUCKDB_TYPE_UBIGINT: fprintf(out, "%llu\n", (unsigned long long)((uint64_t *)c->data)[row]); return true;
        case DUCKDB_TYPE_BOOLEAN: case DUCKDB_TYPE_UTINYINT: whole = c->data[row]; break;
        case DUCKDB_TYPE_TINYINT: whole = ((int8_t *)c->data)[row]; break;
        case DUCKDB_TYPE_SMALLINT: whole = ((int16_t *)c->data)[row]; break;
        case DUCKDB_TYPE_USMALLINT: whole = ((uint16_t *)c->data)[row]; break;
        case DUCKDB_TYPE_INTEGER: whole = ((int32_t *)c->data)[row]; break;
        case DUCKDB_TYPE_UINTEGER: whole = ((uint32_t *)c->data)[row]; break;
        case DUCKDB_TYPE_BIGINT: whole = ((int64_t *)c->data)[row]; break;
        default: return fail(err, "the parameter `%s` must be a number or text", name);
    }
    int scale = c->id == DUCKDB_TYPE_DECIMAL ? duckdb_decimal_scale(c->type) : 0;
    if (scale) fprintf(out, "%llde-%d\n", whole, scale);
    else fprintf(out, "%lld\n", whole);
    return true;
}

static bool read_options(Options *o, const Column *c, idx_t n, char *err) {
    o->lines = calloc(n + 1, sizeof *o->lines), o->models = calloc(n + 1, sizeof *o->models);
    idx_t count = c ? duckdb_struct_type_child_count(c->type) : 0;
    char **names = calloc(count + 1, sizeof *names);
    duckdb_logical_type *types = calloc(count + 1, sizeof *types);
    Column *constant = calloc(count + 1, sizeof *constant);
    bool ok = true;
    idx_t constants = 0;
    const char *constant_names[count + 1];
    for (idx_t i = 0; i < count && ok; i++) {
        names[i] = duckdb_struct_type_child_name(c->type, i), types[i] = duckdb_struct_type_child_type(c->type, i);
        Column v = column(duckdb_struct_vector_get_child(c->v, i), types[i]);
        int f = WEIGHT;
        while (f < FLOATS && strcmp(names[i], floats[f])) f++;
        if (f < FLOATS) {
            if (!is_number(v.id)) { ok = fail(err, "`%s` must be a number", names[i]); break; }
            read_numbers(&v, n, o->extras.floats[f] = malloc((n + 1) * sizeof(float)), 1);
            for (idx_t r = 0; r < n && ok; r++) if (!isfinite(o->extras.floats[f][r])) ok = fail(err, "`%s` is NULL or not finite in some row", names[i]);
        } else if (!strcmp(names[i], "group")) {
            o->extras.group = malloc((n + 1) * sizeof(uint64_t));
            if (v.id == DUCKDB_TYPE_VARCHAR) for (idx_t r = 0; r < n && ok; r++) ok = valid(&v, r) ? (o->extras.group[r] = text_hash(string_at(&v, r)), true) : fail(err, "`group` is NULL in some row");
            else if ((ok = read_whole(&v, n, "group", (int64_t *)o->extras.group, err))) for (idx_t r = 0; r < n; r++) o->extras.group[r] ^= 1ull << 63;
        } else if (!strcmp(names[i], "order")) ok = read_whole(&v, n, "order", o->extras.order = malloc((n + 1) * sizeof(int64_t)), err);
        else if (!strcmp(names[i], "model")) {
            if (v.id != DUCKDB_TYPE_BLOB && v.id != DUCKDB_TYPE_SQLNULL) ok = fail(err, "`model`, the model to continue, must be a BLOB");
            else for (idx_t r = 0; r < n; r++) if (v.id == DUCKDB_TYPE_BLOB && valid(&v, r)) o->models[r] = string_at(&v, r);
        } else constant_names[constants] = names[i], constant[constants++] = v;
    }
    for (idx_t r = 0; r < n && ok; r++) {
        bool again = r;
        for (idx_t i = 0; i < constants && again; i++) again = equal_rows(&constant[i], r, r - 1);
        if (again) { o->lines[r] = o->lines[r - 1]; continue; }
        char *text = NULL;
        size_t len = 0;
        FILE *out = open_memstream(&text, &len);
        for (idx_t i = 0; i < constants && ok; i++) ok = write_option(out, constant_names[i], &constant[i], r, err);
        fclose(out);
        o->lines[r] = (Str){text, len};
    }
    for (idx_t i = 0; i < count; i++) duckdb_free(names[i]), duckdb_destroy_logical_type(&types[i]);
    free(names), free(types), free(constant);
    return ok;
}

/* A number per row, or a list of them for several targets. */
static bool read_label(Options *o, const Column *c, idx_t n, char *err) {
    Features f = {0};
    float **label = &o->extras.floats[LABEL];
    o->extras.label_cols = 1;
    if (is_number(c->id)) read_numbers(c, n, *label = malloc((n + 1) * sizeof(float)), 1);
    else {
        bool ok = (c->id == DUCKDB_TYPE_LIST || c->id == DUCKDB_TYPE_ARRAY) && read_list(&f, c, n, err);
        if (ok && !f.schema->texts && f.schema->cols) *label = f.rows.x, o->extras.label_cols = f.schema->cols, f.rows.x = NULL;
        else if (ok || !err[0]) ok = fail(err, "the label must be a number; number text labels first, for example with dense_rank");
        features_free(&f);
        if (!ok) return false;
    }
    bool bounds = o->extras.floats[LOWER] && o->extras.floats[UPPER];
    for (idx_t i = 0; i < n * o->extras.label_cols; i++) {
        if (isfinite((*label)[i])) continue;
        if (!bounds) return fail(err, "the label is NULL or not finite in some row; leave such rows out");
        (*label)[i] = 0; /* survival models read the bounds instead */
    }
    return true;
}

static bool check_features(const Rows *r, const Column *c, char *err) {
    uint32_t cols = r->schema->cols;
    if (!cols) return fail(err, "there are no features");
    for (uint32_t i = 0; i < cols; i++) {
        const char *name = r->schema->names ? r->schema->names[i] : "of the list";
        if (r->schema->kind[i] == OTHER) return fail(err, "the feature `%s` is neither number nor text; cast it", name);
        for (idx_t row = 0; row < r->rows; row++) if (isinf(r->x[row * cols + i])) return fail(err, "the feature `%s` is infinite or too large for a 32-bit float", name);
    }
    for (idx_t row = 0; row < r->rows; row++) if (!valid(c, row)) return fail(err, "the features are NULL in some row");
    return true;
}

static idx_t state_size(duckdb_function_info info) { (void)info; return sizeof(Table *); }
static void state_init(duckdb_function_info info, duckdb_aggregate_state state) { (void)info; *(Table **)state = NULL; }

static void state_destroy(duckdb_aggregate_state *states, idx_t count) {
    for (idx_t i = 0; i < count; i++) table_free(*(Table **)states[i]), *(Table **)states[i] = NULL;
}

static Table *table_of(duckdb_aggregate_state state) {
    Table **t = (Table **)state;
    if (!*t) *t = table_new();
    return *t;
}

static void train_update(duckdb_function_info info, duckdb_data_chunk chunk, duckdb_aggregate_state *states) {
    char err[ERR] = "";
    idx_t n = duckdb_data_chunk_get_size(chunk), args = duckdb_data_chunk_get_column_count(chunk);
    duckdb_logical_type types[3] = {0};
    Column c[3];
    for (idx_t i = 0; i < args; i++) {
        duckdb_vector v = duckdb_data_chunk_get_vector(chunk, i);
        types[i] = duckdb_vector_get_column_type(v);
        c[i] = column(v, types[i]);
    }
    Features f = {0};
    Options o = {0};
    bool ok = n == 0 || ((args < 3 || c[2].id == DUCKDB_TYPE_STRUCT || fail(err, "the parameters must be a STRUCT such as {'objective': 'binary:logistic', 'rounds': 100}")) &&
                         read_options(&o, args < 3 ? NULL : &c[2], n, err) && read_label(&o, &c[0], n, err) && read_features(&f, &c[1], n, err) && check_features(&f.rows, &c[1], err));
    for (idx_t from = 0, to; from < n && ok; from = to) {
        for (to = from + 1; to < n && states[to] == states[from] && o.lines[to].p == o.lines[from].p && o.models[to].p == o.models[from].p; to++) {}
        ok = table_add(table_of(states[from]), &f.rows, &o.extras, from, to, o.lines[from], o.models[from], err);
    }
    if (!ok) duckdb_aggregate_function_set_error(info, err);
    features_free(&f);
    options_free(&o, n);
    for (idx_t i = 0; i < args; i++) duckdb_destroy_logical_type(&types[i]);
}

static void train_combine(duckdb_function_info info, duckdb_aggregate_state *source, duckdb_aggregate_state *target, idx_t count) {
    char err[ERR];
    for (idx_t i = 0; i < count; i++) {
        const Table *from = *(Table **)source[i];
        if (from && !table_merge(table_of(target[i]), from, err)) return duckdb_aggregate_function_set_error(info, err);
    }
}

static void set_null(duckdb_vector v, idx_t row) {
    duckdb_vector_ensure_validity_writable(v);
    duckdb_validity_set_row_invalid(duckdb_vector_get_validity(v), row);
}

static void train_finalize(duckdb_function_info info, duckdb_aggregate_state *source, duckdb_vector result, idx_t count, idx_t offset) {
    char err[ERR];
    for (idx_t i = 0; i < count; i++) {
        const Table *t = *(Table **)source[i];
        if (!t || !table_rows(t)) { set_null(result, offset + i); continue; }
        size_t size;
        uint8_t *model = table_train(t, &size, err);
        if (!model) {
            state_destroy(source, count); /* DuckDB 1.5 does not do it after an error */
            return duckdb_aggregate_function_set_error(info, err);
        }
        duckdb_vector_assign_string_element_len(result, offset + i, (char *)model, size);
        free(model);
    }
}

/* ---- Functions on a model ---- */

typedef struct { int refs; Model *model; } Bound; /* the model from a file */

static void bound_free(void *p) {
    Bound *b = p;
    if (__atomic_sub_fetch(&b->refs, 1, __ATOMIC_ACQ_REL)) return;
    model_put(b->model);
    free(b);
}

static void *bound_copy(void *p) { __atomic_add_fetch(&((Bound *)p)->refs, 1, __ATOMIC_RELAXED); return p; }

/* Reads a file the way DuckDB's own functions do, with their restrictions. */
static char *read_file(duckdb_client_context context, const char *path, size_t *size, char *err) {
    duckdb_file_system fs = duckdb_client_context_get_file_system(context);
    duckdb_file_open_options options = duckdb_create_file_open_options();
    duckdb_file_open_options_set_flag(options, DUCKDB_FILE_FLAG_READ, true);
    duckdb_file_handle file = NULL;
    char *out = NULL;
    fail(err, "cannot read the model file `%s`", path);
    if (duckdb_file_system_open(fs, path, options, &file) == DuckDBSuccess) {
        int64_t want = duckdb_file_handle_size(file), got = 0, n = 1;
        out = malloc(want > 0 ? want : 1);
        while (got < want && (n = duckdb_file_handle_read(file, out + got, want - got)) > 0) got += n;
        *size = got;
        if (n < 0 || want < 0) free(out), out = NULL;
        duckdb_file_handle_close(file);
    } else {
        duckdb_error_data e = duckdb_file_system_error_data(fs);
        if (duckdb_error_data_has_error(e)) fail(err, "%s", duckdb_error_data_message(e));
        duckdb_destroy_error_data(&e);
    }
    if (file) duckdb_destroy_file_handle(&file);
    duckdb_destroy_file_open_options(&options);
    duckdb_destroy_file_system(&fs);
    return out;
}

static Model *model_at(duckdb_client_context context, duckdb_value path, char *err) {
    char *name = duckdb_get_varchar(path);
    size_t size;
    char *bytes = read_file(context, name, &size, err);
    Model *m = bytes ? model_get((Str){bytes, size}, err) : NULL;
    free(bytes);
    duckdb_free(name);
    return m;
}

/* Only for paths. Models as bytes are looked up while the query runs: DuckDB cannot hand over an argument that is a subquery here. */
static void model_bind(duckdb_bind_info info) {
    char err[ERR] = "";
    Bound *b = calloc(1, sizeof *b);
    b->refs = 1;
    duckdb_client_context context;
    duckdb_scalar_function_get_client_context(info, &context);
    duckdb_expression arg = duckdb_scalar_function_bind_get_argument(info, 0);
    if (duckdb_expression_is_foldable(arg)) {
        duckdb_value v = NULL;
        duckdb_error_data e = duckdb_expression_fold(context, arg, &v);
        if (duckdb_error_data_has_error(e)) fail(err, "%s", duckdb_error_data_message(e));
        else if (!duckdb_is_null_value(v)) b->model = model_at(context, v, err);
        if (b->model) err[0] = 0;
        duckdb_destroy_error_data(&e);
        if (v) duckdb_destroy_value(&v);
    } else fail(err, "the path of a model file must be a constant; for other cases use read_blob");
    if (err[0]) duckdb_scalar_function_bind_set_error(info, err);
    duckdb_scalar_function_set_bind_data(info, b, bound_free);
    duckdb_scalar_function_set_bind_data_copy(info, bound_copy);
    duckdb_destroy_expression(&arg);
    duckdb_destroy_client_context(&context);
}

/* The models that a thread met lately, so that a column of models is not looked up again for each chunk. */
enum { RECENT = 32 };
typedef struct { Model *models[RECENT]; uint32_t next; } Recent;

static void recent_free(void *p) {
    for (int i = 0; i < RECENT; i++) model_put(((Recent *)p)->models[i]);
    free(p);
}

static void recent_init(duckdb_init_info info) { duckdb_scalar_function_init_set_state(info, calloc(1, sizeof(Recent)), recent_free); }

typedef struct { const char *p; size_t len; idx_t row; } Use;

static int by_model(const void *a, const void *b) {
    const Use *x = a, *y = b;
    return x->p != y->p ? (x->p < y->p ? -1 : 1) : x->row < y->row ? -1 : x->row > y->row;
}

/* Calls `each` once for every model of the chunk, with its rows. Rows without a model or without features give NULL. */
typedef bool (*Each)(Model *m, const uint32_t *rows, uint32_t n, void *with, char *err);
static bool each_model(duckdb_function_info info, const Column *models, const Column *features, idx_t n, duckdb_vector out, Each each, void *with, char *err) {
    Bound *b = duckdb_scalar_function_get_bind_data(info);
    Recent *recent = duckdb_scalar_function_get_state(info);
    Use *use = malloc((n + 1) * sizeof *use);
    uint32_t *rows = malloc((n + 1) * sizeof *rows);
    idx_t used = 0;
    for (idx_t i = 0; i < n; i++) {
        if (!valid(models, i) || (features && !valid(features, i))) { set_null(out, i); continue; }
        Str s = b ? (Str){0} : string_at(models, i);
        use[used++] = (Use){s.p, s.len, i};
    }
    if (!b) qsort(use, used, sizeof *use, by_model);
    bool ok = true;
    for (idx_t from = 0, to; from < used && ok; from = to) {
        for (to = from; to < used && use[to].p == use[from].p; to++) rows[to - from] = use[to].row;
        Model *m = b ? b->model : NULL;
        if (!m) {
            if (!(m = model_get((Str){use[from].p, use[from].len}, err))) { ok = false; break; }
            Model **slot = &recent->models[recent->next++ % RECENT];
            model_put(*slot);
            *slot = m;
        }
        ok = each(m, rows, to - from, with, err);
    }
    free(use), free(rows);
    return ok;
}

/* ---- orge_predict, orge_predict_list ---- */

typedef struct { Rows *rows; duckdb_vector out; int kind; } Predict; /* what an Each gets */
enum { INFO_COLUMNS = 8 };

static bool predict_values(Model *m, const uint32_t *rows, uint32_t n, void *with, char *err) {
    Predict *p = with;
    if (p->kind > OUT_MARGIN) return fail(err, "orge_predict returns `value` or `margin`; use orge_predict_list for the rest");
    uint32_t *map = malloc((model_info(m)->features + 1) * sizeof *map);
    float *out = duckdb_vector_get_data(p->out);
    bool all = n == p->rows->rows, ok = model_match(m, p->rows->schema, map, err);
    if (ok && all) ok = model_predict_one(m, map, p->rows, NULL, n, p->kind, out, err);
    else if (ok) {
        float *some = malloc(n * sizeof *some);
        ok = model_predict_one(m, map, p->rows, rows, n, p->kind, some, err);
        for (uint32_t i = 0; i < n && ok; i++) out[rows[i]] = some[i];
        free(some);
    }
    free(map);
    return ok;
}

static bool predict_lists(Model *m, const uint32_t *rows, uint32_t n, void *with, char *err) {
    Predict *p = with;
    size_t width = model_width(m, p->kind);
    idx_t at = duckdb_list_vector_get_size(p->out);
    uint32_t *map = malloc((model_info(m)->features + 1) * sizeof *map);
    bool ok = model_match(m, p->rows->schema, map, err);
    if (ok && width * n > 1u << 30) ok = fail(err, "the result is too large: %zu values per row", width);
    if (ok) {
        duckdb_list_vector_reserve(p->out, at + n * width);
        float *values = duckdb_vector_get_data(duckdb_list_vector_get_child(p->out));
        ok = model_predict(m, map, p->rows, n == p->rows->rows ? NULL : rows, n, p->kind, values + at, err);
        duckdb_list_entry *entry = duckdb_vector_get_data(p->out);
        for (uint32_t i = 0; i < n; i++) entry[rows[i]] = (duckdb_list_entry){at + i * width, width};
        duckdb_list_vector_set_size(p->out, at + n * width);
    }
    free(map);
    return ok;
}

static void predict(duckdb_function_info info, duckdb_data_chunk chunk, duckdb_vector out) {
    char err[ERR] = "";
    idx_t n = duckdb_data_chunk_get_size(chunk), args = duckdb_data_chunk_get_column_count(chunk);
    duckdb_logical_type types[3] = {0};
    Column c[3];
    for (idx_t i = 0; i < args; i++) {
        duckdb_vector v = duckdb_data_chunk_get_vector(chunk, i);
        types[i] = duckdb_vector_get_column_type(v);
        c[i] = column(v, types[i]);
    }
    Predict p = {NULL, out, VALUE};
    Features f = {0};
    bool ok = true;
    for (idx_t i = 0; i < n && args > 2 && ok; i++) {
        int kind = valid(&c[2], i) ? kind_of(string_at(&c[2], i)) : -1;
        if (kind < 0) ok = fail(err, "unknown output; use value, margin, contribs, approx_contribs, interactions or leaf");
        else if (i && kind != p.kind) ok = fail(err, "the output must be the same for all rows");
        p.kind = kind;
    }
    if (ok && c[1].id != DUCKDB_TYPE_SQLNULL) ok = read_features(&f, &c[1], n, err);
    p.rows = &f.rows;
    ok = ok && each_model(info, &c[0], &c[1], n, out, duckdb_scalar_function_get_extra_info(info), &p, err);
    if (!ok) duckdb_scalar_function_set_error(info, err);
    features_free(&f);
    for (idx_t i = 0; i < args; i++) duckdb_destroy_logical_type(&types[i]);
}

/* ---- orge_model_info, orge_importance ---- */

static void set_string(duckdb_vector v, idx_t row, const char *s) { duckdb_vector_assign_string_element(v, row, s); }

/* Room for one more list of `n` elements in row `row`; returns the place of its first element in the child. */
static idx_t add_list(duckdb_vector v, idx_t row, idx_t n) {
    idx_t at = duckdb_list_vector_get_size(v);
    duckdb_list_vector_reserve(v, at + n);
    duckdb_list_vector_set_size(v, at + n);
    ((duckdb_list_entry *)duckdb_vector_get_data(v))[row] = (duckdb_list_entry){at, n};
    return at;
}

static bool info_of(Model *m, const uint32_t *rows, uint32_t n, void *with, char *err) {
    (void)err;
    duckdb_vector out = ((Predict *)with)->out, c[INFO_COLUMNS];
    for (int i = 0; i < INFO_COLUMNS; i++) c[i] = duckdb_struct_vector_get_child(out, i);
    const ModelInfo *info = model_info(m);
    static const char *reads[] = {"number", "text", "integer", "code"};
    for (uint32_t i = 0; i < n; i++) {
        set_string(c[0], rows[i], info->booster), set_string(c[1], rows[i], info->objective);
        ((int32_t *)duckdb_vector_get_data(c[2]))[rows[i]] = info->rounds;
        ((int32_t *)duckdb_vector_get_data(c[3]))[rows[i]] = info->trees;
        ((int32_t *)duckdb_vector_get_data(c[4]))[rows[i]] = info->outputs;
        ((int32_t *)duckdb_vector_get_data(c[5]))[rows[i]] = info->features;
        if (!info->names) set_null(c[6], rows[i]);
        else for (idx_t at = add_list(c[6], rows[i], info->features), f = 0; f < info->features; f++) set_string(duckdb_list_vector_get_child(c[6]), at + f, info->names[f]);
        for (idx_t at = add_list(c[7], rows[i], info->features), f = 0; f < info->features; f++) set_string(duckdb_list_vector_get_child(c[7]), at + f, reads[info->reads[f]]);
    }
    return true;
}

static bool importance_of(Model *m, const uint32_t *rows, uint32_t n, void *with, char *err) {
    duckdb_vector out = ((Predict *)with)->out;
    const ModelInfo *info = model_info(m);
    if (!info->importance) return fail(err, "orge_importance needs a model of trees");
    uint32_t used = 0;
    for (uint32_t f = 0; f < info->features; f++) used += info->importance[f].weight > 0;
    for (uint32_t i = 0; i < n; i++) {
        idx_t at = add_list(out, rows[i], used);
        duckdb_vector item = duckdb_list_vector_get_child(out);
        for (uint32_t f = 0; f < info->features; f++) {
            Importance x = info->importance[f];
            if (!(x.weight > 0)) continue;
            char name[16];
            snprintf(name, sizeof name, "f%u", f);
            set_string(duckdb_struct_vector_get_child(item, 0), at, info->names ? info->names[f] : name);
            float v[] = {x.weight, x.gain / x.weight, x.cover / x.weight, x.gain, x.cover};
            for (int k = 0; k < 5; k++) ((float *)duckdb_vector_get_data(duckdb_struct_vector_get_child(item, k + 1)))[at] = v[k];
            at++;
        }
    }
    return true;
}

static void describe(duckdb_function_info info, duckdb_data_chunk chunk, duckdb_vector out) {
    char err[ERR] = "";
    duckdb_vector v = duckdb_data_chunk_get_vector(chunk, 0);
    duckdb_logical_type type = duckdb_vector_get_column_type(v);
    Column c = column(v, type);
    Predict p = {.out = out};
    if (!each_model(info, &c, NULL, duckdb_data_chunk_get_size(chunk), out, duckdb_scalar_function_get_extra_info(info), &p, err)) duckdb_scalar_function_set_error(info, err);
    duckdb_destroy_logical_type(&type);
}

/* ---- Registration ---- */

static duckdb_logical_type type_of(duckdb_type t) { return duckdb_create_logical_type(t); }

static bool add_train(duckdb_connection db) {
    duckdb_aggregate_function_set set = duckdb_create_aggregate_function_set("orge_train");
    duckdb_logical_type any = type_of(DUCKDB_TYPE_ANY), blob = type_of(DUCKDB_TYPE_BLOB);
    for (int args = 2; args <= 3; args++) {
        duckdb_aggregate_function f = duckdb_create_aggregate_function();
        duckdb_aggregate_function_set_name(f, "orge_train");
        for (int i = 0; i < args; i++) duckdb_aggregate_function_add_parameter(f, any);
        duckdb_aggregate_function_set_return_type(f, blob);
        duckdb_aggregate_function_set_functions(f, state_size, state_init, train_update, train_combine, train_finalize);
        duckdb_aggregate_function_set_destructor(f, state_destroy);
        duckdb_aggregate_function_set_special_handling(f);
        duckdb_add_aggregate_function_to_set(set, f);
        duckdb_destroy_aggregate_function(&f);
    }
    bool ok = duckdb_register_aggregate_function_set(db, set) == DuckDBSuccess;
    duckdb_destroy_aggregate_function_set(&set);
    duckdb_destroy_logical_type(&any), duckdb_destroy_logical_type(&blob);
    return ok;
}

/* A function of a model (bytes or a path) and `more` arguments: features, output. */
static bool add_scalar(duckdb_connection db, const char *name, duckdb_logical_type result, duckdb_scalar_function_t run, void *extra, int least, int most) {
    duckdb_scalar_function_set set = duckdb_create_scalar_function_set(name);
    duckdb_type first[2] = {DUCKDB_TYPE_BLOB, DUCKDB_TYPE_VARCHAR}, more[2] = {DUCKDB_TYPE_ANY, DUCKDB_TYPE_VARCHAR};
    for (int path = 0; path < 2; path++) {
        for (int args = least; args <= most; args++) {
            duckdb_scalar_function f = duckdb_create_scalar_function();
            duckdb_scalar_function_set_name(f, name);
            for (int i = 0; i <= args; i++) {
                duckdb_logical_type t = type_of(i ? more[i - 1] : first[path]);
                duckdb_scalar_function_add_parameter(f, t);
                duckdb_destroy_logical_type(&t);
            }
            duckdb_scalar_function_set_return_type(f, result);
            duckdb_scalar_function_set_special_handling(f);
            if (path) duckdb_scalar_function_set_bind(f, model_bind);
            duckdb_scalar_function_set_init(f, recent_init);
            duckdb_scalar_function_set_function(f, run);
            duckdb_scalar_function_set_extra_info(f, extra, NULL);
            duckdb_add_scalar_function_to_set(set, f);
            duckdb_destroy_scalar_function(&f);
        }
    }
    bool ok = duckdb_register_scalar_function_set(db, set) == DuckDBSuccess;
    duckdb_destroy_scalar_function_set(&set);
    return ok;
}

DUCKDB_EXTENSION_ENTRYPOINT(duckdb_connection db, duckdb_extension_info info, struct duckdb_extension_access *access) {
    duckdb_logical_type number = type_of(DUCKDB_TYPE_FLOAT), whole = type_of(DUCKDB_TYPE_INTEGER), text = type_of(DUCKDB_TYPE_VARCHAR);
    duckdb_logical_type numbers = duckdb_create_list_type(number), texts = duckdb_create_list_type(text);
    const char *info_names[] = {"booster", "objective", "rounds", "trees", "outputs", "features", "feature_names", "feature_types"};
    const char *item_names[] = {"feature", "weight", "gain", "cover", "total_gain", "total_cover"};
    duckdb_logical_type about = duckdb_create_struct_type((duckdb_logical_type[]){text, text, whole, whole, whole, whole, texts, texts}, info_names, INFO_COLUMNS);
    duckdb_logical_type item = duckdb_create_struct_type((duckdb_logical_type[]){text, number, number, number, number, number}, item_names, 6), items = duckdb_create_list_type(item);
    bool ok = add_train(db) && add_scalar(db, "orge_predict", number, predict, predict_values, 1, 2) && add_scalar(db, "orge_predict_list", numbers, predict, predict_lists, 1, 2) &&
              add_scalar(db, "orge_model_info", about, describe, info_of, 0, 0) && add_scalar(db, "orge_importance", items, describe, importance_of, 0, 0);
    duckdb_logical_type *types[] = {&number, &whole, &text, &numbers, &texts, &about, &item, &items};
    for (int i = 0; i < 8; i++) duckdb_destroy_logical_type(types[i]);
    if (!ok) access->set_error(info, "orge could not register its functions");
    return ok;
}
