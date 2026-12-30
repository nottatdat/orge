/* The cost of the row order alone: time and memory of `sorted` for ROWS rows with COLS numbers. sort_cost ROWS COLS */
#include "../common/train.c"
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

int main(int argc, char **argv) {
    uint32_t rows = argc > 1 ? atoi(argv[1]) : 1000000, cols = argc > 2 ? atoi(argv[2]) : 28, chunk = 2048;
    char err[ERR];
    Schema *s = schema_new(cols, false);
    Table *t = table_new();
    Rows r = {s, chunk, malloc(chunk * cols * sizeof(float)), NULL};
    float *label = calloc(chunk, sizeof *label);
    Extras e = {.floats = {label}, .label_cols = 1};
    for (uint32_t i = 0; i < rows; i += chunk) {
        for (uint32_t k = 0; k < chunk * cols; k++) r.x[k] = rand();
        table_add(t, &r, &e, 0, rows - i < chunk ? rows - i : chunk, (Str){"", 0}, (Str){0}, err);
    }
    double from = now();
    Key *keys = sorted(t);
    printf("%u rows, %u columns: %.3f s, %.1f MB of keys\n", rows, cols, now() - from, rows * sizeof *keys / 1e6);
}
