/* ClickHouse's Native format, as executable functions get and return it: blocks of columns that name their types. */
#ifndef NATIVE_H
#define NATIVE_H
#include "orge_sql.h"
#include <stdio.h>

typedef struct Column {
    char *name, *type;
    enum { NUM, STR, LIST, DICT, UNKNOWN } shape;
    uint64_t rows;
    uint8_t *nulls;                /* per row, NULL if the type is not Nullable */
    char number;                   /* NUM: i, u or f for signed, unsigned, float */
    int size;                      /* NUM: bytes per value */
    int scale;                     /* NUM: digits after the point of a Decimal */
    uint8_t *data;                 /* NUM: the values; STR: the bytes behind `text` */
    Str *text;                     /* STR; a NULL is {NULL, 0} */
    uint64_t *ends;                /* LIST, DICT: where the elements of each row end */
    struct Column *child, *values; /* LIST: elements; DICT: keys and values */
} Column;

typedef struct { uint64_t cols, rows; Column **col; } Block;

/* The next block, false at the end of the input. A broken input ends the program through `die`. */
bool block_read(FILE *in, Block *b);
void block_free(Block *b);
Column *block_find(const Block *b, const char *name); /* NULL if there is none */

double number_at(const Column *c, uint64_t row); /* NaN for NULL */
bool whole_at(const Column *c, uint64_t row, int64_t *out); /* false for NULL or a type that is not whole */

void write_varint(FILE *out, uint64_t v);
void write_text(FILE *out, const char *p, size_t n);

/* Whether the input ends by itself, so that die can read what is left of it. */
extern bool drain;
_Noreturn void die(const char *format, ...) __attribute__((format(printf, 1, 2)));
#endif
