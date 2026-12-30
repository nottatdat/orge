#define _GNU_SOURCE
#include "orge_sql.h"
#include "orge.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool fail(char *err, const char *format, ...) {
    va_list a;
    va_start(a, format);
    vsnprintf(err, ERR, format, a);
    va_end(a);
    return false;
}

Schema *schema_new(uint32_t cols, bool named) {
    Schema *s = calloc(1, sizeof *s);
    *s = (Schema){.refs = 1, .cols = cols, .names = named ? calloc(cols + 1, sizeof(char *)) : NULL, .kind = calloc(cols + 1, 1)};
    return s;
}

void schema_free(Schema *s) {
    if (!s || __atomic_sub_fetch(&s->refs, 1, __ATOMIC_ACQ_REL)) return;
    for (uint32_t i = 0; s->names && i < s->cols; i++) free(s->names[i]);
    free(s->names);
    free(s->kind);
    free(s);
}

/* Rows lie in blocks that never change once they are shared, so merging tables copies nothing. */
typedef struct {
    int refs;
    uint32_t rows, cap;
    float *x, *floats[FLOATS];
    uint64_t *group;
    int64_t *order;
    size_t *text_end; /* per row and text column, where its text ends in `bytes`; it starts where the one before ends */
    char *bytes;
    size_t used, room;
} Block;

struct Table {
    Block **blocks;
    size_t count, cap;
    uint64_t rows;
    Schema *schema;
    uint32_t label_cols;
    bool shared; /* the last block belongs to another table, too */
    char *params, *model;
    size_t params_len, model_len;
};

enum { FIRST_ROWS = 8, BLOCK_ROWS = 8192 };
static const size_t BLOCK_BYTES = 64 << 20;

static void block_free(Block *b) {
    if (__atomic_sub_fetch(&b->refs, 1, __ATOMIC_ACQ_REL)) return;
    free(b->x);
    for (int i = 0; i < FLOATS; i++) free(b->floats[i]);
    free(b->group), free(b->order), free(b->text_end), free(b->bytes), free(b);
}

Table *table_new(void) { return calloc(1, sizeof(Table)); }
uint64_t table_rows(const Table *t) { return t->rows; }

void table_free(Table *t) {
    if (!t) return;
    for (size_t i = 0; i < t->count; i++) block_free(t->blocks[i]);
    schema_free(t->schema);
    free(t->blocks), free(t->params), free(t->model), free(t);
}

static void push(Table *t, Block *b) {
    if (t->count == t->cap) t->blocks = realloc(t->blocks, (t->cap = t->cap * 2 + 1) * sizeof *t->blocks);
    t->blocks[t->count++] = b;
}

static Block *room(Table *t, const Extras *e) {
    Block *last = t->count ? t->blocks[t->count - 1] : NULL;
    if (last && !t->shared && last->rows < last->cap && last->used < BLOCK_BYTES) return last;
    size_t cap = last ? last->cap * 2 : FIRST_ROWS;
    if (cap > BLOCK_ROWS) cap = BLOCK_ROWS;
    Block *b = calloc(1, sizeof *b);
    b->refs = 1, b->cap = cap;
    b->x = malloc(cap * t->schema->cols * sizeof(float));
    for (int i = 0; i < FLOATS; i++) if (e->floats[i]) b->floats[i] = malloc(cap * (i == LABEL ? e->label_cols : 1) * sizeof(float));
    if (e->group) b->group = malloc(cap * sizeof *b->group);
    if (e->order) b->order = malloc(cap * sizeof *b->order);
    if (t->schema->texts) b->text_end = malloc(cap * t->schema->texts * sizeof *b->text_end);
    push(t, b);
    t->shared = false;
    return b;
}

static char *copy(const char *p, size_t n) {
    char *out = malloc(n + 1);
    if (n) memcpy(out, p, n);
    out[n] = 0;
    return out;
}

static bool same(const char *a, size_t a_len, const char *b, size_t b_len) { return a_len == b_len && !memcmp(a, b, a_len); }

static bool agree(const Table *t, const Schema *s, uint32_t label_cols, const char *params, size_t params_len, const char *model, size_t model_len, char *err) {
    if (t->schema->cols != s->cols) return fail(err, "some rows have %u features and others %u", t->schema->cols, s->cols);
    if (t->label_cols != label_cols) return fail(err, "some rows have %u labels and others %u", t->label_cols, label_cols);
    if (!same(t->params, t->params_len, params, params_len) || !same(t->model, t->model_len, model, model_len))
        return fail(err, "the parameters differ between the rows of one model; only weight, group, order, base_margin and the label bounds may");
    return true;
}

bool table_add(Table *t, const Rows *r, const Extras *e, uint32_t from, uint32_t to, Str params, Str model, char *err) {
    const char *model_p = model.p ? model.p : "";
    if (!t->schema) {
        t->schema = (Schema *)r->schema;
        __atomic_add_fetch(&t->schema->refs, 1, __ATOMIC_RELAXED);
        t->label_cols = e->label_cols;
        t->params = copy(params.p, t->params_len = params.len);
        t->model = copy(model_p, t->model_len = model.len);
    } else if (!agree(t, r->schema, e->label_cols, params.p, params.len, model_p, model.len, err)) return false;
    size_t cols = t->schema->cols, texts = t->schema->texts;
    while (from < to) {
        Block *b = room(t, e);
        uint32_t n = to - from, at = b->rows;
        if (n > b->cap - at) n = b->cap - at;
        memcpy(b->x + at * cols, r->x + from * cols, n * cols * sizeof(float));
        for (int i = 0; i < FLOATS; i++) {
            size_t w = i == LABEL ? e->label_cols : 1;
            if (e->floats[i]) memcpy(b->floats[i] + at * w, e->floats[i] + from * w, n * w * sizeof(float));
        }
        if (e->group) memcpy(b->group + at, e->group + from, n * sizeof *b->group);
        if (e->order) memcpy(b->order + at, e->order + from, n * sizeof *b->order);
        for (size_t i = 0; i < n * texts; i++) {
            Str s = r->text[from * texts + i];
            if (b->used + s.len > b->room) b->bytes = realloc(b->bytes, b->room = (b->used + s.len) * 2);
            if (s.len) memcpy(b->bytes + b->used, s.p, s.len);
            b->text_end[at * texts + i] = b->used += s.len;
        }
        b->rows += n, t->rows += n, from += n;
    }
    return true;
}

bool table_merge(Table *to, const Table *from, char *err) {
    if (!from->rows) return true;
    if (!to->schema) {
        to->schema = from->schema;
        __atomic_add_fetch(&to->schema->refs, 1, __ATOMIC_RELAXED);
        to->label_cols = from->label_cols;
        to->params = copy(from->params, to->params_len = from->params_len);
        to->model = copy(from->model, to->model_len = from->model_len);
    } else if (!agree(to, from->schema, from->label_cols, from->params, from->params_len, from->model, from->model_len, err)) return false;
    for (size_t i = 0; i < from->count; i++) {
        __atomic_add_fetch(&from->blocks[i]->refs, 1, __ATOMIC_RELAXED);
        push(to, from->blocks[i]);
    }
    to->rows += from->rows;
    to->shared = true;
    __atomic_store_n(&((Table *)from)->shared, true, __ATOMIC_RELAXED);
    return true;
}

/* ---- Training ---- */

typedef struct { uint64_t group, order, hash; const Block *block; uint32_t row; } Key;

static int by_key(const void *a, const void *b) {
    const Key *x = a, *y = b;
    if (x->group != y->group) return x->group < y->group ? -1 : 1;
    if (x->order != y->order) return x->order < y->order ? -1 : 1;
    return x->hash < y->hash ? -1 : x->hash > y->hash;
}

static uint64_t mix(uint64_t h, const void *p, size_t n) {
    const char *c = p;
    for (; n; ) {
        uint64_t v = 0;
        size_t k = n < 8 ? n : 8;
        memcpy(&v, c, k);
        h = (h ^ v ^ n) * 0x9e3779b97f4a7c15u;
        h ^= h >> 32;
        c += k, n -= k;
    }
    return h;
}

static Str text_at(const Block *b, size_t i) {
    size_t from = i ? b->text_end[i - 1] : 0;
    return (Str){b->bytes + from, b->text_end[i] - from};
}

static uint64_t finish(uint64_t h) {
    h = (h ^ h >> 33) * 0xff51afd7ed558ccdu;
    h = (h ^ h >> 33) * 0xc4ceb9fe1a85ec53u;
    return h ^ h >> 33;
}

/* The database may deliver rows in any order. Their order in training comes from the rows alone: group, then `order`, then a hash of the
   content, which is as good as random. Equal rows are numbered and the number goes into the hash: side by side they would tell a target
   statistic, which looks at the rows before, their own label. */
static Key *sorted(const Table *t) {
    Key *keys = malloc(t->rows * sizeof *keys), *k = keys;
    size_t cols = t->schema->cols, texts = t->schema->texts;
    for (size_t i = 0; i < t->count; i++) {
        const Block *b = t->blocks[i];
        for (uint32_t r = 0; r < b->rows; r++, k++) {
            uint64_t h = mix(1, b->x + r * cols, cols * sizeof(float));
            for (size_t j = 0; j < texts; j++) { Str s = text_at(b, r * texts + j); h = mix(h + s.len, s.p, s.len); }
            for (int f = 0; f < FLOATS; f++) {
                size_t w = f == LABEL ? t->label_cols : 1;
                if (b->floats[f]) h = mix(h, b->floats[f] + r * w, w * sizeof(float));
            }
            *k = (Key){b->group ? b->group[r] : 0, b->order ? (uint64_t)b->order[r] ^ (1ull << 63) : 0, finish(h), b, r};
        }
    }
    qsort(keys, t->rows, sizeof *keys, by_key);
    bool repeated = false;
    uint64_t before = keys[0].hash, nth = 0;
    for (size_t i = 1; i < t->rows; i++) {
        bool again = keys[i].hash == before && keys[i].order == keys[i - 1].order && keys[i].group == keys[i - 1].group;
        before = keys[i].hash;
        nth = again ? nth + 1 : 0;
        if (again) keys[i].hash = finish(before + nth), repeated = true;
    }
    if (repeated) qsort(keys, t->rows, sizeof *keys, by_key);
    return keys;
}

typedef struct { uint64_t data, trainer, model; } Job;

#define TEXT_ARG(s) (const uint8_t *)(s), strlen(s)
#define ERR_ARG (uint8_t *)err, ERR

static bool set_column(uint64_t data, const char *name, const Table *t, const Key *keys, int which, uint32_t w, char *err) {
    if (!keys[0].block->floats[which]) return true;
    float *v = malloc(t->rows * w * sizeof *v);
    for (size_t i = 0; i < t->rows; i++) memcpy(v + i * w, keys[i].block->floats[which] + keys[i].row * w, w * sizeof *v);
    bool ok = orge_data_set_floats(data, TEXT_ARG(name), v, t->rows * w, w, ERR_ARG);
    free(v);
    return ok;
}

/* Groups, and with them the weights: orge takes one weight for each group. */
static bool set_groups(uint64_t data, const Table *t, const Key *keys, char *err) {
    uint32_t *sizes = malloc(t->rows * sizeof *sizes);
    float *weights = malloc(t->rows * sizeof *weights);
    size_t n = 0;
    bool weighted = keys[0].block->floats[WEIGHT], ok = true;
    for (size_t i = 0; i < t->rows && ok; i++) {
        float w = weighted ? keys[i].block->floats[WEIGHT][keys[i].row] : 1;
        if (!i || keys[i].group != keys[i - 1].group) sizes[n] = 1, weights[n++] = w;
        else if (sizes[n - 1]++, w != weights[n - 1]) ok = fail(err, "the rows of a group must have the same weight");
    }
    ok = ok && orge_data_set_groups(data, sizes, n, ERR_ARG) && (!weighted || orge_data_set_floats(data, TEXT_ARG("weight"), weights, n, 1, ERR_ARG));
    free(sizes), free(weights);
    return ok;
}

static bool set_text(uint64_t data, uint32_t col, uint32_t at, const Table *t, const Key *keys, char *err) {
    size_t texts = t->schema->texts, used = 0;
    uint64_t *offsets = malloc((t->rows + 1) * sizeof *offsets);
    offsets[0] = 0;
    for (size_t i = 0; i < t->rows; i++) offsets[i + 1] = used += text_at(keys[i].block, keys[i].row * texts + at).len;
    char *bytes = malloc(used + 1);
    for (size_t i = 0; i < t->rows; i++) {
        Str s = text_at(keys[i].block, keys[i].row * texts + at);
        if (s.len) memcpy(bytes + offsets[i], s.p, s.len);
    }
    bool ok = orge_data_set_strings(data, col, offsets, t->rows + 1, (uint8_t *)bytes, used, ERR_ARG);
    free(offsets), free(bytes);
    return ok;
}

static bool set_names(uint64_t data, const Schema *s, char *err) {
    if (!s->names) return true;
    uint64_t *offsets = calloc(s->cols + 1, sizeof *offsets);
    for (uint32_t i = 0; i < s->cols; i++) offsets[i + 1] = offsets[i] + strlen(s->names[i]);
    char *all = malloc(offsets[s->cols] + 1);
    for (uint32_t i = 0; i < s->cols; i++) memcpy(all + offsets[i], s->names[i], offsets[i + 1] - offsets[i]);
    bool ok = orge_data_set_names(data, offsets, s->cols + 1, (uint8_t *)all, offsets[s->cols], ERR_ARG);
    free(offsets), free(all);
    return ok;
}

static bool fill(Job *j, const Table *t, char *err) {
    const Schema *s = t->schema;
    size_t cols = s->cols;
    Key *keys = sorted(t);
    float *x = malloc(t->rows * cols * sizeof *x);
    for (size_t i = 0; i < t->rows; i++) memcpy(x + i * cols, keys[i].block->x + keys[i].row * cols, cols * sizeof *x);
    j->data = orge_data_dense(x, t->rows * cols, t->rows, cols, NAN, ERR_ARG);
    free(x);
    bool ok = j->data, grouped = keys[0].block->group;
    for (uint32_t c = 0, at = 0; c < cols && ok; c++) if (s->kind[c] == TEXT) ok = set_text(j->data, c, at++, t, keys, err);
    ok = ok && set_names(j->data, s, err) && set_column(j->data, "label", t, keys, LABEL, t->label_cols, err) && set_column(j->data, "base_margin", t, keys, MARGIN, 1, err) &&
         set_column(j->data, "label_lower_bound", t, keys, LOWER, 1, err) && set_column(j->data, "label_upper_bound", t, keys, UPPER, 1, err) &&
         (grouped ? set_groups(j->data, t, keys, err) : set_column(j->data, "weight", t, keys, WEIGHT, 1, err));
    free(keys);
    return ok;
}

/* Takes `rounds` out of the parameters. */
static bool rounds_of(const char *params, uint64_t *rounds, char *rest, char *err) {
    *rounds = 10; /* as the command does */
    while (*params) {
        size_t n = strcspn(params, "\n");
        if (!strncmp(params, "rounds=", 7)) {
            char *end;
            double v = strtod(params + 7, &end);
            if (end != params + n || !(v >= 1 && v <= 1e9) || v != floor(v)) return fail(err, "rounds must be a whole number from 1");
            *rounds = v;
        } else rest = mempcpy(rest, params, n + (params[n] == '\n'));
        params += n + (params[n] == '\n');
    }
    *rest = 0;
    return true;
}

static uint8_t *run(Job *j, const Table *t, size_t *size, char *err) {
    if (!fill(j, t, err)) return NULL;
    uint64_t rounds = 0, from = 0;
    char *rest = malloc(t->params_len + 1), *params = NULL;
    bool ok = rounds_of(t->params, &rounds, rest, err);
    /* orge derives a learning rate from the number of rounds; the caller's own value comes later and wins */
    if (ok && !t->blocks[0]->order && strstr(rest, "has_time=") && !strstr(rest, "has_time=0")) ok = fail(err, "has_time needs a column with the time: 'order': ...");
    ok = ok && asprintf(&params, "planned_rounds=%llu\n%s", (unsigned long long)rounds, rest) > 0;
    free(rest);
    if (ok && t->model_len) ok = (from = orge_model_load((uint8_t *)t->model, t->model_len, ERR_ARG));
    if (ok) ok = (j->trainer = orge_trainer_new(TEXT_ARG(params), j->data, from, ERR_ARG));
    if (from) orge_model_free(from);
    free(params);
    for (uint64_t i = 0; i < rounds && ok; i++) ok = orge_trainer_update(j->trainer, j->data, NULL, 0, ERR_ARG);
    if (!ok || !(j->model = orge_trainer_model(j->trainer, ERR_ARG))) return NULL;
    /* XGBoost's format if it can hold the model, otherwise orge's own */
    int format = 0;
    if (!(*size = orge_model_save(j->model, format, NULL, 0))) *size = orge_model_save(j->model, format = 2, NULL, 0);
    if (!*size) return NULL;
    uint8_t *bytes = malloc(*size);
    orge_model_save(j->model, format, bytes, *size);
    return bytes;
}

uint8_t *table_train(const Table *t, size_t *size, char *err) {
    Job j = {0};
    err[0] = 0;
    blood_thread_enter();
    uint8_t *bytes = run(&j, t, size, err);
    if (!bytes && !err[0]) fail(err, "orge stopped with trap %d: %s", blood_last_trap_code(), blood_last_trap_msg());
    if (j.model) orge_model_free(j.model);
    if (j.trainer) orge_trainer_free(j.trainer);
    if (j.data) orge_data_free(j.data);
    return bytes;
}
