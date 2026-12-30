/* What the database integrations share: rows gathered for training, models kept ready for prediction.
   It knows no database, only orge.h. Functions that can fail return false or NULL and write a message to `err`. */
#ifndef ORGE_SQL_H
#define ORGE_SQL_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { ERR = 400 }; /* the size of every `err` */
bool fail(char *err, const char *format, ...) __attribute__((format(printf, 2, 3)));

typedef struct { const char *p; size_t len; } Str; /* a NULL `p` is a missing text */

/* The columns of the features. */
enum { NUMBER, TEXT, OTHER };
typedef struct {
    int refs;
    uint32_t cols, texts;
    char **names; /* NULL if they have none */
    uint8_t *kind;
} Schema;
Schema *schema_new(uint32_t cols, bool named); /* all numbers, names to be filled in with strdup */
void schema_free(Schema *s);                   /* drops one reference */

/* Rows on their way into a table or a model. `x` is row by row; text columns are NaN there and stand in `text`, row by row as well. */
typedef struct {
    const Schema *schema;
    uint32_t rows;
    float *x;
    Str *text;
} Rows;

/* ---- Training ---- */

/* What a row has besides its features. */
enum { LABEL, WEIGHT, MARGIN, LOWER, UPPER, FLOATS };
typedef struct {
    float *floats[FLOATS]; /* NULL if not given; `label` has `label_cols` values per row */
    uint32_t label_cols;
    uint64_t *group; /* rows of a group have the same number */
    int64_t *order;
} Extras;

typedef struct Table Table;
Table *table_new(void);
void table_free(Table *t);
/* Adds the rows `from..to`. `params` has one name=value per line and must be the same in every call. */
bool table_add(Table *t, const Rows *r, const Extras *e, uint32_t from, uint32_t to, Str params, Str model, char *err);
/* Adds the rows of `from`, which stays as it is; the two share the memory. */
bool table_merge(Table *to, const Table *from, char *err);
uint64_t table_rows(const Table *t);
/* Trains and returns the model as bytes, to be released with free(). The order in which rows were added does not matter. */
uint8_t *table_train(const Table *t, size_t *size, char *err);

/* ---- Prediction ---- */

enum { NO_LABELS, TEXT_LABELS, INTEGERS, CODES }; /* how a model reads a feature: as a number, or as a category that is a text, a whole number, or a code without a label */
typedef struct { float weight, gain, cover; } Importance; /* number of splits, and sums over them */
typedef struct {
    uint32_t features, outputs, rounds, trees;
    char **names;        /* NULL if the model has none */
    uint8_t *reads;      /* per feature: NO_LABELS, ... */
    char objective[64], booster[16];
    Importance *importance; /* per feature; NULL for a linear model */
} ModelInfo;

typedef struct Model Model;
/* A model for these bytes: the one in use anywhere in the process, or a new one. Release it with model_put. */
Model *model_get(Str bytes, char *err);
Model *model_share(Model *m); /* one more reference */
void model_put(Model *m);
const ModelInfo *model_info(const Model *m);

/* Finds the model's features in `s`: by name if both have names, otherwise by position. `map` gets a column for each feature. */
bool model_match(const Model *m, const Schema *s, uint32_t *map, char *err);

/* The numbers are orge's kinds of prediction. */
enum { VALUE, OUT_MARGIN, CONTRIBS, APPROX_CONTRIBS, INTERACTIONS, LEAF, KINDS };
int kind_of(Str name); /* -1 if unknown */
size_t model_width(const Model *m, int kind); /* values per row */
/* Predicts the rows named in `pick`, or all if it is NULL, into `out`. */
bool model_predict(Model *m, const uint32_t *map, const Rows *r, const uint32_t *pick, uint32_t n, int kind, float *out, char *err);
/* One value per row: the prediction of a model with one output, or the class for multi:softmax. */
bool model_predict_one(Model *m, const uint32_t *map, const Rows *r, const uint32_t *pick, uint32_t n, int kind, float *out, char *err);
#endif
