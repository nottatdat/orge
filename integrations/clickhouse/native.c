#include "native.h"
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The message goes to stderr, which ClickHouse puts into the error of the query. The `executable` table function ignores both stderr and
   the exit code unless told otherwise, and would take a failed training for an empty result. So the output gets a column whose type is the
   message: no type has such a name, and the query fails with it. */
bool drain;

void die(const char *format, ...) {
    char message[600] = "orge: ";
    va_list a;
    va_start(a, format);
    vsnprintf(message + 6, sizeof message - 6, format, a);
    va_end(a);
    fprintf(stderr, "%s\n", message);
    for (char *c = message; *c; c++) if (*c == ';') *c = ','; /* the server's message would end there */
    write_varint(stdout, 1), write_varint(stdout, 1);
    write_text(stdout, "error", 5), write_text(stdout, message, strlen(message));
    fflush(stdout);
    /* A server that is still sending would report a broken pipe instead of the message. */
    char rest[1 << 12];
    while (drain && read(0, rest, sizeof rest) > 0) {}
    exit(1);
}

static void need(FILE *in, void *p, size_t n) { if (n && fread(p, 1, n, in) != n) die("the input ends inside a block"); }

/* Memory grows with what really arrives, so that a broken length cannot ask for too much at once. */
static uint8_t *take(FILE *in, uint64_t n) {
    uint8_t *p = NULL;
    for (uint64_t got = 0, step; got < n || !p; got += step) {
        step = n - got < 1 << 26 ? n - got : 1 << 26;
        if (!(p = realloc(p, got + step + 1))) die("out of memory");
        need(in, p + got, step);
    }
    return p;
}

static uint64_t times(uint64_t n, uint64_t size) {
    uint64_t v;
    if (__builtin_mul_overflow(n, size, &v)) die("the input is broken");
    return v;
}

static uint64_t varint(FILE *in, bool *end) {
    uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        int c = getc(in);
        if (c == EOF) { if (end && !shift) return *end = true, 0; die("the input ends inside a block"); }
        v |= (uint64_t)(c & 127) << shift;
        if (!(c & 128)) return v;
    }
    die("the input is broken");
}

static uint64_t fixed(FILE *in) { uint64_t v; need(in, &v, 8); return v; }

static char *name(FILE *in) {
    uint64_t n = varint(in, NULL);
    if (n > 1 << 24) die("the input is broken");
    char *s = (char *)take(in, n);
    s[n] = 0;
    return s;
}

/* If `type` is `what(...)`, returns a copy of what stands between the brackets. */
static char *inside(const char *type, const char *what) {
    size_t n = strlen(what), len = strlen(type);
    return !strncmp(type, what, n) && type[n] == '(' && type[len - 1] == ')' ? strndup(type + n + 1, len - n - 2) : NULL;
}

static bool number_type(Column *c, const char *t) {
    static const struct { const char *name; char number; int size; } known[] = {
        {"Float32", 'f', 4}, {"Float64", 'f', 8}, {"Bool", 'u', 1}, {"UInt8", 'u', 1}, {"UInt16", 'u', 2}, {"UInt32", 'u', 4}, {"UInt64", 'u', 8}, {"UInt128", 'u', 16},
        {"Int8", 'i', 1}, {"Int16", 'i', 2}, {"Int32", 'i', 4}, {"Int64", 'i', 8}, {"Int128", 'i', 16}, {"Date", 'u', 2}, {"Date32", 'i', 4}, {"DateTime", 'u', 4},
    };
    int digits, scale;
    if (sscanf(t, "Decimal(%d, %d)", &digits, &scale) == 2 && digits <= 38) { c->number = 'i', c->size = digits <= 9 ? 4 : digits <= 18 ? 8 : 16, c->scale = scale; return true; }
    if (!strncmp(t, "DateTime64(", 11)) { c->number = 'i', c->size = 8; return true; }
    if (!strncmp(t, "DateTime(", 9)) t = "DateTime";
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) if (!strcmp(t, known[i].name)) { c->number = known[i].number, c->size = known[i].size; return true; }
    return false;
}

static void read_strings(FILE *in, Column *c) {
    size_t used = 0, room = 0;
    for (uint64_t i = 0; i < c->rows; i++) {
        if (i % 65536 == 0) c->text = realloc(c->text, (i + 65536 < c->rows ? i + 65536 : c->rows) * sizeof(Str));
        uint64_t n = varint(in, NULL);
        if (n > 1ull << 40) die("the input is broken");
        if (used + n > room) c->data = realloc(c->data, room = (used + n) * 2 > 256 ? (used + n) * 2 : 256);
        need(in, c->data + used, n);
        c->text[i].len = n;
        used += n;
    }
    if (!c->text) c->text = calloc(1, sizeof(Str));
    const char *p = c->data ? (char *)c->data : "";
    for (uint64_t i = 0; i < c->rows; p += c->text[i++].len) c->text[i].p = p;
}

static Column *read_column(FILE *in, const char *type, uint64_t rows, bool top);

/* A dictionary, then a number for each row. Only at the top level: inside other types the parts come in another order. */
static void read_low_cardinality(FILE *in, Column *c, const char *of) {
    char *plain = inside(of, "Nullable");
    fixed(in); /* version */
    if (!c->rows) { free(plain); c->shape = UNKNOWN; return; }
    uint64_t flags = fixed(in), keys = fixed(in);
    if ((flags & 255) > 3) die("the input is broken");
    Column *dict = read_column(in, plain ? plain : of, keys, false);
    if (dict->shape != STR) die("the column `%s` has the type %s; cast it to a plain type", c->name, c->type);
    int size = 1 << (flags & 255);
    if (fixed(in) != c->rows) die("the input is broken");
    uint8_t *index = take(in, times(c->rows, size));
    c->shape = STR, c->child = dict, c->text = malloc(c->rows * sizeof(Str));
    for (uint64_t i = 0; i < c->rows; i++) {
        uint64_t k = 0;
        memcpy(&k, index + i * size, size);
        if (k >= keys) die("the input is broken");
        c->text[i] = plain && !k ? (Str){0} : dict->text[k];
    }
    free(index), free(plain);
}

static Column *read_column(FILE *in, const char *type, uint64_t rows, bool top) {
    Column *c = calloc(1, sizeof *c);
    c->type = strdup(type), c->rows = rows, c->name = strdup("");
    char *of;
    if (top && (of = inside(type, "LowCardinality"))) {
        read_low_cardinality(in, c, of);
    } else if ((of = inside(type, "Array")) || (of = inside(type, "Map"))) {
        c->shape = type[0] == 'A' ? LIST : DICT;
        c->ends = (uint64_t *)take(in, times(rows, 8));
        for (uint64_t i = 1; i < rows; i++) if (c->ends[i] < c->ends[i - 1]) die("the input is broken");
        uint64_t n = rows ? c->ends[rows - 1] : 0;
        char *value = c->shape == DICT ? strstr(of, ", ") : NULL;
        if (value) *value = 0;
        c->child = read_column(in, of, n, false);
        if (value) c->values = read_column(in, value + 2, n, false);
    } else {
        if ((of = inside(type, "Nullable"))) c->nulls = take(in, rows), type = of;
        if (!strcmp(type, "String")) {
            c->shape = STR;
            read_strings(in, c);
            for (uint64_t i = 0; c->nulls && i < rows; i++) if (c->nulls[i]) c->text[i] = (Str){0};
        } else if (number_type(c, type)) c->shape = NUM, c->data = take(in, times(rows, c->size));
        else die("orge cannot read the type %s; cast it to a number or to String", c->type);
    }
    free(of);
    return c;
}

static void column_free(Column *c) {
    if (!c) return;
    column_free(c->child), column_free(c->values);
    free(c->name), free(c->type), free(c->nulls), free(c->data), free(c->text), free(c->ends), free(c);
}

bool block_read(FILE *in, Block *b) {
    bool end = false;
    *b = (Block){.cols = varint(in, &end)};
    if (end) return false;
    b->rows = varint(in, NULL);
    if (b->cols > 1 << 20) die("the input is broken");
    b->col = calloc(b->cols + 1, sizeof *b->col);
    for (uint64_t i = 0; i < b->cols; i++) {
        char *n = name(in), *type = name(in);
        if (!b->rows) { /* nothing follows for an empty column */
            b->col[i] = calloc(1, sizeof(Column));
            *b->col[i] = (Column){.name = n, .type = type, .shape = UNKNOWN};
            continue;
        }
        b->col[i] = read_column(in, type, b->rows, true);
        free(b->col[i]->name), free(type);
        b->col[i]->name = n;
    }
    return true;
}

void block_free(Block *b) {
    for (uint64_t i = 0; i < b->cols; i++) column_free(b->col[i]);
    free(b->col);
}

Column *block_find(const Block *b, const char *name) {
    for (uint64_t i = 0; i < b->cols; i++) if (!strcmp(b->col[i]->name, name)) return b->col[i];
    return NULL;
}

static __int128 integer(const Column *c, uint64_t row) {
    const uint8_t *p = c->data + row * c->size;
    __int128 v = 0;
    memcpy(&v, p, c->size);
    int unused = 128 - 8 * c->size;
    return c->number == 'i' && unused ? (__int128)((unsigned __int128)v << unused) >> unused : v;
}

double number_at(const Column *c, uint64_t row) {
    if (c->nulls && c->nulls[row]) return NAN;
    if (c->number == 'f') {
        if (c->size == 4) { float v; memcpy(&v, c->data + 4 * row, 4); return v; }
        double v; memcpy(&v, c->data + 8 * row, 8); return v;
    }
    double v = c->number == 'u' && c->size == 16 ? (double)(unsigned __int128)integer(c, row) : (double)integer(c, row), unit = 1;
    for (int i = c->scale; i--;) unit *= 10;
    return v / unit;
}

bool whole_at(const Column *c, uint64_t row, int64_t *out) {
    if (c->shape != NUM || c->number == 'f' || c->size > 8 || c->scale || (c->nulls && c->nulls[row])) return false;
    *out = integer(c, row);
    if (c->number == 'u' && c->size == 8) *out ^= INT64_MIN; /* keeps the order of large unsigned numbers */
    return true;
}

void write_varint(FILE *out, uint64_t v) {
    for (; v > 127; v >>= 7) putc((v & 127) | 128, out);
    putc(v, out);
}

void write_text(FILE *out, const char *p, size_t n) { write_varint(out, n); fwrite(p, 1, n, out); }
