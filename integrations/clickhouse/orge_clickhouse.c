/* orge for ClickHouse: a program that the server starts for executable functions. README.md describes the functions.

   orge-clickhouse predict [models=DIR]                  one Float32 per row
   orge-clickhouse predict_list [models=DIR]             Array(Float32) per row
   orge-clickhouse train label=COLUMN [name=value ...]   reads all rows, writes one model, or one for each value of by=COLUMN

   Blocks come and go in the Native format. An error ends the program with a message on stderr; ClickHouse fails the query and starts it anew. */
#define _GNU_SOURCE
#include "native.h"
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- Models ---- */

static int models = -1; /* the directory with the models */

static void open_models(const char *path) {
    models = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (models < 0) die("cannot open the directory with the models, `%s`", path);
}

/* A name is one file in the directory: no path, nothing hidden, no link. */
static bool good_name(Str s) {
    if (!s.len || s.len > 200 || s.p[0] == '.') return false;
    for (size_t i = 0; i < s.len; i++) if (!strchr("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.", s.p[i]) || !s.p[i]) return false;
    return true;
}

static int open_model(Str name) {
    if (!good_name(name)) die("a model is given by its bytes or by a file name made of letters, digits, `_`, `-` and `.`");
    static const char *endings[] = {"", ".ubj", ".orge", ".json"};
    for (int i = 0; i < 4; i++) {
        char file[256];
        snprintf(file, sizeof file, "%.*s%s", (int)name.len, name.p, endings[i]);
        int fd = models < 0 ? -1 : openat(models, file, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        struct stat st;
        if (fd >= 0 && !fstat(fd, &st) && S_ISREG(st.st_mode)) return fd;
        if (fd >= 0) close(fd);
    }
    die("there is no model `%.*s`", (int)name.len, name.p);
}

static char *read_all(int fd, size_t *size) {
    char *p = NULL;
    size_t used = 0;
    for (ssize_t n = 1; n > 0; used += n) {
        p = realloc(p, used + (1 << 20));
        if ((n = read(fd, p + used, 1 << 20)) < 0) die("cannot read the model file");
    }
    *size = used;
    return p;
}

/* The models of the last calls: by name, with what tells a new version of the file, or by bytes. */
typedef struct { char *name; struct stat st; Model *model; } Known;
enum { KNOWN = 16 };
static Known known[KNOWN];
static int next_known;

static Model *model_for(Str s) {
    char err[ERR];
    Model *m;
    Known *k = NULL;
    if (!s.p) die("the model is NULL");
    if (s.len && s.p[0] == '{') { /* every model file starts so, and no name does */
        if (!(m = model_get(s, err))) die("%s", err);
        k = &known[next_known++ % KNOWN];
        model_put(k->model), free(k->name);
        *k = (Known){.model = m};
        return m;
    }
    int fd = open_model(s);
    struct stat st;
    if (fstat(fd, &st)) die("cannot read the model file");
    for (int i = 0; i < KNOWN && !k; i++) if (known[i].name && strlen(known[i].name) == s.len && !memcmp(known[i].name, s.p, s.len)) k = &known[i];
    if (!k || k->st.st_ino != st.st_ino || k->st.st_size != st.st_size || k->st.st_mtim.tv_sec != st.st_mtim.tv_sec || k->st.st_mtim.tv_nsec != st.st_mtim.tv_nsec) {
        size_t size;
        char *bytes = read_all(fd, &size);
        if (!(m = model_get((Str){bytes, size}, err))) die("the model `%.*s`: %s", (int)s.len, s.p, err);
        free(bytes);
        if (!k) k = &known[next_known++ % KNOWN];
        model_put(k->model), free(k->name);
        *k = (Known){strndup(s.p, s.len), st, m};
    }
    close(fd);
    return k->model;
}

/* ---- Prediction ---- */

static float number_in(Str s) {
    char text[64], *end;
    if (!s.len) return NAN;
    if (s.len >= sizeof text) die("`%.*s` is not a number", 60, s.p);
    memcpy(text, s.p, s.len);
    text[s.len] = 0;
    float v = strtof(text, &end);
    if (*end) die("`%s` is not a number", text);
    return v;
}

/* Rows of a list: features by position. */
static Schema *rows_of_lists(const Column *c, const uint32_t *pick, uint32_t n, Rows *r) {
    uint64_t first = pick[0] ? c->ends[pick[0] - 1] : 0, cols = c->ends[pick[0]] - first;
    int kind = c->child->shape == STR ? TEXT : NUMBER;
    if (cols > 1 << 24 || (c->child->shape != NUM && kind != TEXT)) die("the features must be a list of numbers or of texts");
    Schema *s = schema_new(cols, false);
    memset(s->kind, kind, cols);
    s->texts = kind == TEXT ? cols : 0;
    *r = (Rows){s, n, malloc((n * cols + 1) * sizeof(float)), malloc((n * (uint64_t)s->texts + 1) * sizeof(Str))};
    for (uint32_t i = 0; i < n; i++) {
        uint64_t from = pick[i] ? c->ends[pick[i] - 1] : 0;
        if (c->ends[pick[i]] - from != cols) die("some rows have %zu features and others %zu", (size_t)cols, (size_t)(c->ends[pick[i]] - from));
        for (uint64_t j = 0; j < cols; j++) {
            r->x[i * cols + j] = kind == TEXT ? NAN : number_at(c->child, from + j);
            if (kind == TEXT) r->text[i * cols + j] = c->child->text[from + j];
        }
    }
    return s;
}

/* Rows of a map from name to value as text: features by name, in the model's order. */
static Schema *rows_of_maps(const Column *c, const ModelInfo *info, const uint32_t *pick, uint32_t n, Rows *r) {
    if (!info->names) die("the model has no feature names; pass the features as an array");
    if (c->child->shape != STR || c->values->shape != STR) die("the features must be a map from text to text");
    uint32_t cols = info->features;
    Schema *s = schema_new(cols, true);
    uint32_t *text = malloc((cols + 1) * sizeof *text), *guess = calloc(cols + 1, sizeof *guess);
    for (uint32_t f = 0; f < cols; f++) {
        s->names[f] = strdup(info->names[f]);
        s->kind[f] = info->reads[f] == TEXT_LABELS ? TEXT : NUMBER;
        text[f] = s->texts;
        s->texts += s->kind[f] == TEXT;
    }
    *r = (Rows){s, n, malloc(((size_t)n * cols + 1) * sizeof(float)), malloc(((size_t)n * s->texts + 1) * sizeof(Str))};
    for (uint32_t i = 0; i < n; i++) {
        uint64_t from = pick[i] ? c->ends[pick[i] - 1] : 0, to = c->ends[pick[i]];
        for (uint32_t f = 0; f < cols; f++) {
            /* rows mostly list their names in the same order */
            size_t len = strlen(s->names[f]);
            uint64_t k = from + guess[f];
            if (k >= to || c->child->text[k].len != len || memcmp(c->child->text[k].p, s->names[f], len))
                for (k = from; k < to && (c->child->text[k].len != len || memcmp(c->child->text[k].p, s->names[f], len)); k++) {}
            if (k == to) die("the model needs the feature `%s`", s->names[f]);
            guess[f] = k - from;
            r->x[(size_t)i * cols + f] = s->kind[f] == TEXT ? NAN : number_in(c->values->text[k]);
            if (s->kind[f] == TEXT) r->text[(size_t)i * s->texts + text[f]] = c->values->text[k];
        }
    }
    free(text), free(guess);
    return s;
}

/* Predicts the rows `pick`, which share a model; returns how many values each has. */
static size_t predict_rows(Model *m, const Column *features, const uint32_t *pick, uint32_t n, int kind, bool one, float **out) {
    char err[ERR];
    Rows r;
    Schema *s = features->shape == DICT ? rows_of_maps(features, model_info(m), pick, n, &r) : rows_of_lists(features, pick, n, &r);
    size_t width = one ? 1 : model_width(m, kind);
    uint32_t *map = malloc((model_info(m)->features + 1) * sizeof *map);
    *out = malloc((n * width + 1) * sizeof(float));
    if (!model_match(m, s, map, err) || !(one ? model_predict_one : model_predict)(m, map, &r, NULL, n, kind, *out, err)) die("%s", err);
    free(map), free(r.x), free(r.text);
    schema_free(s);
    return width;
}

static void predict(const Block *b, bool one) {
    if (b->cols != (one ? 2 : 3)) die("expected the columns model and features%s", one ? "" : " and output");
    const Column *models_ = b->col[0], *features = b->col[1];
    uint64_t n = b->rows;
    int kind = VALUE;
    if (n && (models_->shape != STR || (features->shape != LIST && features->shape != DICT))) die("the model must be a String and the features an Array or a Map");
    if (n && !one) {
        const Str *t = b->col[2]->text;
        if (b->col[2]->shape != STR || (kind = kind_of(t[0])) < 0) die("unknown output; use value, margin, contribs, approx_contribs, interactions or leaf");
        for (uint64_t i = 1; i < n; i++) if (kind_of(t[i]) != kind) die("the output must be the same for all rows");
    }
    uint32_t *pick = malloc((n + 1) * sizeof *pick);
    float **values = calloc(n + 1, sizeof *values), **parts = calloc(n + 1, sizeof *parts);
    uint64_t *ends = malloc((n + 1) * sizeof *ends), parts_used = 0;
    /* a run of rows with the same model is predicted at once */
    for (uint64_t from = 0, to; from < n; from = to) {
        const Str *s = models_->text;
        for (to = from; to < n && s[to].len == s[from].len && (s[to].p == s[from].p || !memcmp(s[to].p, s[from].p, s[from].len)); to++) pick[to - from] = to;
        float *out;
        size_t width = predict_rows(model_for(s[from]), features, pick, to - from, kind, one, &out);
        parts[parts_used++] = out;
        for (uint64_t i = from; i < to; i++) values[i] = out + (i - from) * width, ends[i] = (i ? ends[i - 1] : 0) + width;
    }
    write_varint(stdout, 1), write_varint(stdout, n);
    write_text(stdout, "result", 6);
    if (one) write_text(stdout, "Float32", 7);
    else write_text(stdout, "Array(Float32)", 14), fwrite(ends, 8, n, stdout);
    for (uint64_t i = 0; i < n; i++) fwrite(values[i], sizeof(float), ends[i] - (i ? ends[i - 1] : 0), stdout);
    for (uint64_t i = 0; i < parts_used; i++) free(parts[i]);
    free(pick), free(values), free(parts), free(ends);
}

/* ---- Training ---- */

enum { BY = FLOATS, GROUP, ORDER, ROLES };
static const char *const role_names[ROLES] = {"label", "weight", "base_margin", "label_lower_bound", "label_upper_bound", "by", "group", "order"};

typedef struct { char *key; size_t len; Table *table; } Part;
static Part *parts;
static size_t part_count, *part_index, index_size; /* open addressing: 0 is empty, otherwise the part's number plus 1 */

static uint64_t text_hash(Str s) {
    uint64_t h = 14695981039346656037u;
    for (size_t i = 0; i < s.len; i++) h = (h ^ (uint8_t)s.p[i]) * 1099511628211u;
    return h ^ h >> 31;
}

static Table *part_for(Str key) {
    if (part_count * 2 >= index_size) {
        index_size = index_size ? index_size * 2 : 64;
        free(part_index);
        part_index = calloc(index_size, sizeof *part_index);
        for (size_t i = 0; i < part_count; i++) {
            size_t at = text_hash((Str){parts[i].key, parts[i].len}) % index_size;
            while (part_index[at]) at = (at + 1) % index_size;
            part_index[at] = i + 1;
        }
        parts = realloc(parts, index_size * sizeof *parts);
    }
    size_t at = text_hash(key) % index_size;
    for (; part_index[at]; at = (at + 1) % index_size) {
        Part *p = &parts[part_index[at] - 1];
        if (p->len == key.len && !memcmp(p->key, key.p ? key.p : "", key.len)) return p->table;
    }
    parts[part_count] = (Part){memcpy(malloc(key.len + 1), key.p ? key.p : "", key.len), key.len, table_new()};
    part_index[at] = ++part_count;
    return parts[part_count - 1].table;
}

static int64_t *whole_column(const Column *c, const char *role, bool text) {
    int64_t *out = malloc((c->rows + 1) * sizeof *out);
    for (uint64_t i = 0; i < c->rows; i++) {
        if (text && c->shape == STR && c->text[i].p) out[i] = text_hash(c->text[i]);
        else if (!whole_at(c, i, &out[i])) die("`%s` must be a whole number, a date or a time%s, and not NULL", role, text ? " or a text" : "");
    }
    return out;
}

static float *float_column(const Column *c, const char *role, bool needed) {
    if (c->shape != NUM) die("`%s` must be a number", role);
    float *out = malloc((c->rows + 1) * sizeof *out);
    for (uint64_t i = 0; i < c->rows; i++) {
        out[i] = number_at(c, i);
        if (isfinite(out[i])) continue;
        if (needed) die("`%s` is NULL or not finite in some row; leave such rows out", role);
        out[i] = 0;
    }
    return out;
}

/* The features are all columns without a role. */
static Schema *feature_schema(const Block *b, char *const *roles) {
    Schema *s = schema_new(b->cols, true);
    s->cols = 0;
    for (uint64_t i = 0; i < b->cols; i++) {
        bool role = false;
        for (int k = 0; k < ROLES; k++) role = role || (roles[k] && !strcmp(roles[k], b->col[i]->name));
        if (role) continue;
        if (b->col[i]->shape != NUM && b->col[i]->shape != STR) die("the feature `%s` is neither number nor text; cast it", b->col[i]->name);
        s->names[s->cols] = strdup(b->col[i]->name);
        s->kind[s->cols++] = b->col[i]->shape == STR ? TEXT : NUMBER;
        s->texts += b->col[i]->shape == STR;
    }
    if (!s->cols) die("there are no features");
    return s;
}

static void add_block(const Block *b, Schema *s, char *const *roles, Str params, Str model) {
    char err[ERR];
    Extras e = {.label_cols = 1};
    const Column *role[ROLES] = {0};
    for (int k = 0; k < ROLES; k++) if (roles[k] && !(role[k] = block_find(b, roles[k]))) die("there is no column `%s`, which %s= names", roles[k], role_names[k]);
    for (int k = 0; k < FLOATS; k++) if (role[k]) e.floats[k] = float_column(role[k], role_names[k], k != LABEL || !(role[LOWER] && role[UPPER]));
    if (role[ORDER]) e.order = whole_column(role[ORDER], "order", false);
    if (role[GROUP]) {
        e.group = (uint64_t *)whole_column(role[GROUP], "group", true);
        if (role[GROUP]->shape == NUM) for (uint64_t i = 0; i < b->rows; i++) e.group[i] ^= 1ull << 63;
    }
    size_t cols = s->cols, texts = s->texts;
    Rows r = {s, b->rows, malloc((b->rows * cols + 1) * sizeof(float)), malloc((b->rows * texts + 1) * sizeof(Str))};
    for (size_t f = 0, t = 0; f < cols; f++) {
        const Column *c = block_find(b, s->names[f]);
        if (!c || c->shape != (s->kind[f] == TEXT ? STR : NUM)) die("the columns changed between blocks");
        for (uint64_t i = 0; i < b->rows; i++) {
            float v = c->shape == NUM ? number_at(c, i) : NAN;
            if (isinf(v)) die("the feature `%s` is infinite or too large for a 32-bit float", s->names[f]);
            r.x[i * cols + f] = v;
            if (c->shape == STR) r.text[i * texts + t] = c->text[i];
        }
        t += c->shape == STR;
    }
    if (role[BY] && role[BY]->shape != STR) die("`by` must be a String");
    for (uint64_t from = 0, to; from < b->rows; from = to) {
        const Str *k = role[BY] ? role[BY]->text : NULL;
        for (to = k ? from + 1 : b->rows; to < b->rows && k[to].len == k[from].len && !memcmp(k[to].p ? k[to].p : "", k[from].p ? k[from].p : "", k[from].len); to++) {}
        if (!table_add(part_for(k ? k[from] : (Str){0}), &r, &e, from, to, params, model, err)) die("%s", err);
    }
    for (int k = 0; k < FLOATS; k++) free(e.floats[k]);
    free(e.order), free(e.group), free(r.x), free(r.text);
}

/* Writes the result for a part, or an empty block. */
static void write_model(const char *by, const Part *p, const uint8_t *bytes, size_t size) {
    write_varint(stdout, by ? 2 : 1), write_varint(stdout, p != NULL);
    if (by) write_text(stdout, by, strlen(by)), write_text(stdout, "String", 6);
    if (by && p) write_text(stdout, p->key, p->len);
    write_text(stdout, "model", 5), write_text(stdout, "String", 6);
    if (p) write_text(stdout, (const char *)bytes, size);
    if (fflush(stdout)) die("cannot write the result");
}

/* While training lasts, an empty block goes out every second. Without it ClickHouse would give up after command_read_timeout, and would
   not see that a query was cancelled; when it was, writing the block ends the program. */
static pthread_mutex_t output = PTHREAD_MUTEX_INITIALIZER;

static void *keep_alive(void *by) {
    for (;;) {
        sleep(1);
        pthread_mutex_lock(&output);
        write_model(by, NULL, NULL, 0);
        pthread_mutex_unlock(&output);
    }
    return NULL;
}

static void train(int count, char **args) {
    char *roles[ROLES] = {0}, *params = NULL, err[ERR];
    size_t len = 0;
    Str model = {0};
    const char *continued = NULL;
    FILE *out = open_memstream(&params, &len);
    for (int i = 0; i < count; i++) {
        char *value = strchr(args[i], '=');
        if (!value) die("expected name=value, found `%s`", args[i]);
        *value++ = 0;
        int k = 0;
        while (k < ROLES && strcmp(args[i], role_names[k])) k++;
        if (k < ROLES) roles[k] = value;
        else if (!strcmp(args[i], "models")) open_models(value);
        else if (!strcmp(args[i], "model")) continued = value;
        else fprintf(out, "%s=%s\n", args[i], value);
    }
    fclose(out);
    if (!roles[LABEL]) die("name the column with the label: label=...");
    if (continued) { int fd = open_model((Str){continued, strlen(continued)}); model.p = read_all(fd, &model.len); close(fd); }
    pthread_t alive;
    signal(SIGPIPE, SIG_DFL);
    if (pthread_create(&alive, NULL, keep_alive, roles[BY])) die("cannot start a thread");
    Block b;
    Schema *s = NULL;
    while (block_read(stdin, &b)) {
        if (b.rows) {
            if (!s) s = feature_schema(&b, roles);
            add_block(&b, s, roles, (Str){params, len}, model);
        }
        block_free(&b);
    }
    for (size_t i = 0; i < part_count; i++) {
        size_t size;
        uint8_t *bytes = table_train(parts[i].table, &size, err);
        if (!bytes) die("%s", err);
        table_free(parts[i].table);
        pthread_mutex_lock(&output);
        write_model(roles[BY], &parts[i], bytes, size);
        pthread_mutex_unlock(&output);
        free(bytes);
    }
    pthread_mutex_lock(&output); /* nothing may follow */
}

int main(int argc, char **argv) {
    static char in[1 << 16];
    setvbuf(stdin, in, _IOFBF, sizeof in);
    const char *what = argc > 1 ? argv[1] : "";
    bool one = !strcmp(what, "predict");
    if (!strcmp(what, "train")) return drain = true, train(argc - 2, argv + 2), 0;
    if (!one && strcmp(what, "predict_list")) die("usage: orge-clickhouse predict|predict_list [models=DIR], or train label=COLUMN [name=value ...]");
    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], "models=", 7)) die("unknown argument `%s`", argv[i]);
        open_models(argv[i] + 7);
    }
    Block b;
    while (block_read(stdin, &b)) {
        predict(&b, one);
        if (fflush(stdout)) die("cannot write the result");
        block_free(&b);
    }
    return 0;
}
