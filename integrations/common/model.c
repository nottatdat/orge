#define _GNU_SOURCE
#include "orge_sql.h"
#include "orge.h"
#include <math.h>
#include <stdio.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>

/* ---- What a model expects ---- */

/* A field of orge's description of a model, to be released with free(). */
static char *field(uint64_t model, const char *name, size_t *len) {
    *len = orge_model_describe(model, (const uint8_t *)name, strlen(name), NULL, 0);
    char *out = malloc(*len + 1);
    orge_model_describe(model, (const uint8_t *)name, strlen(name), (uint8_t *)out, *len);
    out[*len] = 0;
    return out;
}

static uint32_t number(uint64_t model, const char *name) {
    size_t len;
    char *text = field(model, name, &len);
    double v = strtod(text, NULL); /* the functions for whole numbers would need glibc 2.38 */
    free(text);
    return v >= 0 && v < UINT32_MAX ? v : UINT32_MAX;
}

static void word(uint64_t model, const char *name, char *out, size_t size) {
    size_t len;
    char *text = field(model, name, &len);
    snprintf(out, size, "%s", text);
    free(text);
}

enum { MOST_FEATURES = 1 << 24 }; /* a damaged model can announce any number */

static bool describe(ModelInfo *m, uint64_t model, char *err) {
    word(model, "objective", m->objective, sizeof m->objective);
    word(model, "booster", m->booster, sizeof m->booster);
    m->features = number(model, "features"), m->trees = number(model, "trees");
    m->outputs = orge_model_outputs(model), m->rounds = orge_model_rounds(model);
    if (m->features > MOST_FEATURES) return fail(err, "the model has %u features, more than any table", m->features);
    size_t names_len, kinds_len;
    char *names = field(model, "feature_names", &names_len), *kinds = field(model, "feature_kinds", &kinds_len);
    if (names_len) m->names = calloc(m->features + 1, sizeof(char *));
    m->reads = calloc(m->features + 1, 1);
    /* Every element ends with a zero byte. */
    const char *n = names, *k = kinds;
    for (uint32_t f = 0; f < m->features && k < kinds + kinds_len; f++, k += strlen(k) + 1) m->reads[f] = !strcmp(k, "text") ? TEXT_LABELS : !strcmp(k, "integer") ? INTEGERS : !strcmp(k, "code") ? CODES : NO_LABELS;
    uint32_t named = 0;
    for (; n < names + names_len && named < m->features; n += strlen(n) + 1) m->names[named++] = strdup(n);
    bool ok = !names_len || (named == m->features && n == names + names_len) || fail(err, "a feature name of the model contains a zero byte");
    free(names), free(kinds);
    if (!ok || !strcmp(m->booster, "gblinear")) return ok;
    m->importance = calloc(m->features + 1, sizeof *m->importance);
    float *v = malloc((m->features + 1) * sizeof *v);
    static const char *sums[] = {"weight", "total_gain", "total_cover"};
    for (int i = 0; i < 3 && ok; i++) {
        ok = orge_model_importance(model, (const uint8_t *)sums[i], strlen(sums[i]), v, m->features, (uint8_t *)err, ERR) == m->features;
        for (uint32_t f = 0; f < m->features && ok; f++) if (!isnan(v[f])) ((float *)&m->importance[f])[i] = v[f];
    }
    free(v);
    return ok;
}

/* ---- Models in use ----
   All threads and connections share the models of the process, found by their bytes. */

struct Model {
    ModelInfo info;
    int refs;
    uint64_t hash;
    char *bytes;
    size_t size;
    uint64_t handle;
    uint64_t predictor; /* takes rows as they are; 0 for a model that needs a dataset. All threads share it. */
    bool softmax;
    Model *next;
};

enum { KEEP = 4 }; /* models kept without a user, for the next query */
static pthread_mutex_t all_lock = PTHREAD_MUTEX_INITIALIZER;
static Model *all; /* the last one used comes first */

static uint64_t hash(Str s) {
    uint64_t h = s.len, v = 0;
    for (; s.len >= 8; s.p += 8, s.len -= 8) memcpy(&v, s.p, 8), h = (h ^ v) * 0x9e3779b97f4a7c15u, h ^= h >> 29;
    v = 0;
    memcpy(&v, s.p, s.len);
    return (h ^ v) * 0x9e3779b97f4a7c15u;
}

static void destroy(Model *m) {
    blood_thread_enter();
    if (m->predictor) orge_predictor_free(m->predictor);
    if (m->handle) orge_model_free(m->handle);
    for (uint32_t i = 0; m->info.names && i < m->info.features; i++) free(m->info.names[i]);
    free(m->info.names), free(m->info.reads), free(m->info.importance), free(m->bytes);
    free(m);
}

static bool load(Model *m, char *err) {
    err[0] = 0;
    blood_thread_enter();
    m->handle = orge_model_load((uint8_t *)m->bytes, m->size, (uint8_t *)err, ERR);
    if (!m->handle || !describe(&m->info, m->handle, err)) return err[0] ? false : fail(err, "the model cannot be read: %s", blood_last_trap_msg());
    m->softmax = !strcmp(m->info.objective, "multi:softmax");
    bool plain = strcmp(m->info.booster, "gblinear");
    for (uint32_t i = 0; i < m->info.features; i++) plain = plain && (m->info.reads[i] == NO_LABELS || m->info.reads[i] == CODES);
    if (plain) m->predictor = orge_predictor_new(m->handle, (uint8_t *)err, ERR);
    return !plain || m->predictor;
}

static Model *find(uint64_t h, Str bytes) {
    for (Model **p = &all; *p; p = &(*p)->next) {
        Model *m = *p;
        if (m->hash != h || m->size != bytes.len || memcmp(m->bytes, bytes.p, bytes.len)) continue;
        *p = m->next, m->next = all, all = m;
        m->refs++;
        return m;
    }
    return NULL;
}

Model *model_get(Str bytes, char *err) {
    uint64_t h = hash(bytes);
    pthread_mutex_lock(&all_lock); /* held while loading, so that threads that start together load it once */
    Model *m = find(h, bytes);
    if (!m) {
        m = calloc(1, sizeof *m);
        *m = (Model){.refs = 1, .hash = h, .size = bytes.len, .bytes = memcpy(malloc(bytes.len + 1), bytes.p, bytes.len)};
        if (load(m, err)) m->next = all, all = m;
        else destroy(m), m = NULL;
    }
    pthread_mutex_unlock(&all_lock);
    return m;
}

Model *model_share(Model *m) {
    pthread_mutex_lock(&all_lock);
    m->refs++;
    pthread_mutex_unlock(&all_lock);
    return m;
}

void model_put(Model *m) {
    if (!m) return;
    pthread_mutex_lock(&all_lock);
    m->refs--;
    int unused = 0;
    for (Model **p = &all; *p;) {
        Model *x = *p;
        if (!x->refs && ++unused > KEEP) *p = x->next, destroy(x);
        else p = &x->next;
    }
    pthread_mutex_unlock(&all_lock);
}

const ModelInfo *model_info(const Model *m) { return &m->info; }

/* ---- Prediction ---- */

bool model_match(const Model *m, const Schema *s, uint32_t *map, char *err) {
    const ModelInfo *i = &m->info;
    bool named = i->names && s->names;
    if (!named && s->cols != i->features) return fail(err, "there are %u features, but the model has %u", s->cols, i->features);
    for (uint32_t f = 0; f < i->features; f++) {
        uint32_t c = f;
        if (named) {
            for (c = 0; c < s->cols && strcmp(s->names[c], i->names[f]); c++) {}
            if (c == s->cols) for (c = 0; c < s->cols && strcasecmp(s->names[c], i->names[f]); c++) {}
            if (c == s->cols) return fail(err, "the model needs the feature `%s`", i->names[f]);
        }
        char number[16];
        snprintf(number, sizeof number, "%u", f + 1);
        const char *name = i->names ? i->names[f] : number;
        if (s->kind[c] == OTHER) return fail(err, "the feature %s has a type that is neither number nor text", name);
        if (s->kind[c] == TEXT && i->reads[f] != TEXT_LABELS) return fail(err, "the feature %s is text, but the model was trained with numbers", name);
        if (s->kind[c] == NUMBER && i->reads[f] == TEXT_LABELS) return fail(err, "the feature %s is a number, but the model was trained with text", name);
        map[f] = c;
    }
    return true;
}

int kind_of(Str name) {
    static const char *names[KINDS] = {"value", "margin", "contribs", "approx_contribs", "interactions", "leaf"};
    for (int k = 0; k < KINDS; k++) if (strlen(names[k]) == name.len && !memcmp(names[k], name.p, name.len)) return k;
    return -1;
}

size_t model_width(const Model *m, int kind) {
    size_t f = m->info.features + 1, k = m->info.outputs;
    return kind == CONTRIBS || kind == APPROX_CONTRIBS ? k * f : kind == INTERACTIONS ? k * f * f : kind == LEAF ? m->info.trees : k;
}

/* A category that is a whole number: the values that are there become labels, and the numbers in `x` their codes. */
static int64_t *labels_of(float *x, uint32_t f, uint32_t n, uint32_t cols, uint32_t *count, char *err) {
    int64_t *labels = malloc((n + 1) * sizeof *labels);
    *count = 0;
    for (uint32_t i = 0; i < n; i++) {
        float *v = x + (size_t)i * cols + f;
        if (isnan(*v)) continue;
        if (*v != floorf(*v) || fabsf(*v) > 0x1p24f) { /* above, 32-bit floats cannot tell neighbours apart */
            fail(err, "feature %u is a category that is a whole number up to 16777216, but a row has %.9g", f + 1, *v);
            free(labels);
            return NULL;
        }
        labels[*count] = *v, *v = (*count)++;
    }
    return labels;
}

/* The calls that run now share the processors. A database often has fewer threads at work than it could: DuckDB gives each at least 122,880 rows. */
static int calls;

static uint64_t fair_share(int running) {
    cpu_set_t set;
    int all_processors = sched_getaffinity(0, sizeof set, &set) ? 1 : CPU_COUNT(&set);
    return all_processors > running ? all_processors / running : 1;
}

/* Predictions that need a dataset: categories with labels, linear models, and everything but value and margin. */
static bool predict_data(Model *m, const uint32_t *map, const Rows *r, const uint32_t *pick, uint32_t n, float *x, int kind, float *out, size_t want, char *err) {
    uint32_t cols = m->info.features;
    int64_t **labels = calloc(cols + 1, sizeof *labels);
    uint32_t *count = calloc(cols + 1, sizeof *count);
    bool ok = true;
    for (uint32_t f = 0; f < cols && ok; f++) if (m->info.reads[f] == INTEGERS) ok = (labels[f] = labels_of(x, f, n, cols, &count[f], err));
    uint64_t d = ok ? orge_data_dense(x, (size_t)n * cols, n, cols, NAN, (uint8_t *)err, ERR) : 0;
    ok = d;
    for (uint32_t f = 0; f < cols; f++) if (labels[f]) ok = ok && orge_data_set_integers(d, f, labels[f], count[f], (uint8_t *)err, ERR), free(labels[f]);
    free(labels), free(count);
    uint32_t *nth = calloc(r->schema->cols + 1, sizeof *nth); /* column to place in `text` */
    for (uint32_t c = 0, at = 0; c < r->schema->cols; c++) nth[c] = r->schema->kind[c] == TEXT ? at++ : 0;
    uint64_t *offsets = malloc((n + 1) * sizeof *offsets);
    for (uint32_t f = 0; f < cols && ok; f++) {
        if (r->schema->kind[map[f]] != TEXT) continue;
        offsets[0] = 0;
        const Str *t = r->text + nth[map[f]];
        size_t texts = r->schema->texts;
        for (uint32_t i = 0; i < n; i++) offsets[i + 1] = offsets[i] + t[(pick ? pick[i] : i) * texts].len;
        char *bytes = malloc(offsets[n] + 1);
        for (uint32_t i = 0; i < n; i++) { Str s = t[(pick ? pick[i] : i) * texts]; if (s.len) memcpy(bytes + offsets[i], s.p, s.len); }
        ok = orge_data_set_strings(d, f, offsets, n + 1, (uint8_t *)bytes, offsets[n], (uint8_t *)err, ERR);
        free(bytes);
    }
    free(offsets), free(nth);
    if (ok) {
        uint64_t threads = fair_share(__atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED));
        uint64_t got = orge_model_predict_on(m->handle, d, kind, 0, 0, threads, out, want, (uint8_t *)err, ERR);
        __atomic_sub_fetch(&calls, 1, __ATOMIC_RELAXED);
        if (got && got != want) fail(err, "orge returned %zu values instead of %zu", (size_t)got, want);
        ok = got == want;
    }
    if (d) orge_data_free(d);
    return ok;
}

bool model_predict(Model *m, const uint32_t *map, const Rows *r, const uint32_t *pick, uint32_t n, int kind, float *out, char *err) {
    if (!n) return true;
    err[0] = 0;
    blood_thread_enter();
    size_t cols = m->info.features, from = r->schema->cols;
    bool as_is = !pick && cols == from;
    for (size_t f = 0; f < cols && as_is; f++) as_is = map[f] == f && m->info.reads[f] != INTEGERS; /* those get codes in place */
    float *x = r->x;
    if (!as_is) {
        x = malloc((n * cols + 1) * sizeof *x);
        for (size_t i = 0; i < n; i++) {
            const float *row = r->x + (pick ? pick[i] : i) * from;
            for (size_t f = 0; f < cols; f++) x[i * cols + f] = row[map[f]];
        }
    }
    bool ok = true;
    for (size_t i = 0; i < n * cols && ok; i++) if (isinf(x[i])) ok = fail(err, "a feature is infinite or too large for a 32-bit float");
    if (ok && m->predictor && kind <= OUT_MARGIN) ok = orge_predictor_batch(m->predictor, x, n * cols, kind == OUT_MARGIN, 1, out, n * model_width(m, kind), (uint8_t *)err, ERR);
    else if (ok) {
        /* orge gives the class for multi:softmax, not the probabilities */
        bool classes = m->softmax && kind == VALUE;
        ok = predict_data(m, map, r, pick, n, x, classes ? OUT_MARGIN : kind, out, n * model_width(m, kind), err);
        for (size_t i = 0, k = m->info.outputs; i < n && ok && classes; i++) {
            float *v = out + i * k, top = v[0], sum = 0;
            for (size_t j = 1; j < k; j++) if (v[j] > top) top = v[j];
            for (size_t j = 0; j < k; j++) sum += v[j] = expf(v[j] - top);
            for (size_t j = 0; j < k; j++) v[j] /= sum;
        }
    }
    if (!ok && !err[0]) fail(err, "orge stopped with trap %d: %s", blood_last_trap_code(), blood_last_trap_msg());
    if (!as_is) free(x);
    return ok;
}

bool model_predict_one(Model *m, const uint32_t *map, const Rows *r, const uint32_t *pick, uint32_t n, int kind, float *out, char *err) {
    size_t k = m->info.outputs;
    if (k == 1) return model_predict(m, map, r, pick, n, kind, out, err);
    if (!m->softmax || kind != VALUE) return fail(err, "the model has %zu outputs; use orge_predict_list", k);
    float *all_outputs = malloc((n * k + 1) * sizeof(float));
    bool ok = model_predict(m, map, r, pick, n, OUT_MARGIN, all_outputs, err);
    for (size_t i = 0; i < n && ok; i++) {
        size_t best = 0;
        for (size_t j = 1; j < k; j++) if (all_outputs[i * k + j] > all_outputs[i * k + best]) best = j;
        out[i] = best;
    }
    free(all_outputs);
    return ok;
}
