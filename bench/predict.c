/* Prediction speed through the C interfaces: predict LIB LIBRARY.so MODEL DATA.npy ROWS,... THREADS [SECONDS]
   LIB is orge (one row: orge_predictor_row, more: orge_predictor_rows), xgboost (XGBoosterPredictFromDense) or
   lightgbm (one row: LGBM_BoosterPredictForMatSingleRowFast, more: LGBM_BoosterPredictForMat). DATA has float32 rows. Each call takes the next rows. Prints per size: rows, calls, median and 99th
   percentile of a call in microseconds, and a sum of the predictions of the first 4096 rows, which must not depend on the size.
   Build: cc -O2 -o .build/bench-predict bench/predict.c -ldl -lm */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void *lib; static char err[300]; static uint64_t orge_p, orge_m; static void *xgb, *lgb, *fast; static int threads;
static void *sym(const char *n) { void *p = dlsym(lib, n); if (!p) { fprintf(stderr, "no %s\n", n); exit(1); } return p; }
static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "%s failed %s\n", what, err); exit(1); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }
static int (*o_row)(uint64_t, const float *, size_t, int, float *, size_t), (*o_rows)(uint64_t, const float *, size_t, int, uint64_t, float *, size_t);
static int (*x_dense)(void *, const char *, const char *, void *, const uint64_t **, uint64_t *, const float **);
static int (*l_mat)(void *, const void *, int, int32_t, int32_t, int, int, int, int, const char *, int64_t *, double *), (*l_fast)(void *, const void *, int64_t *, double *);
static void call(const char *k, const float *x, size_t n, size_t w, float *out, double *wide) {
    if (!strcmp(k, "orge")) { need(n == 1 ? o_row(orge_p, x, w, 0, out, 1) : o_rows(orge_p, x, n * w, 0, threads, out, n), "orge"); return; }
    if (!strcmp(k, "xgboost")) {
        char a[200]; const uint64_t *shape; uint64_t dim; const float *r;
        snprintf(a, sizeof a, "{\"data\": [%zu, true], \"shape\": [%zu, %zu], \"typestr\": \"<f4\", \"version\": 3}", (size_t)x, n, w);
        need(!x_dense(xgb, a, "{\"type\": 0, \"training\": false, \"iteration_begin\": 0, \"iteration_end\": 0, \"strict_shape\": false, \"missing\": NaN, \"cache_id\": 0}", NULL, &shape, &dim, &r), "xgboost");
        memcpy(out, r, n * 4); return;
    }
    int64_t len; char p[40]; snprintf(p, sizeof p, "num_threads=%d", threads);
    need(!(n == 1 ? l_fast(fast, x, &len, wide) : l_mat(lgb, x, 0, (int)n, (int)w, 1, 0, 0, -1, p, &len, wide)), "lightgbm");
    for (size_t i = 0; i < n; i++) out[i] = (float)wide[i];
}
int main(int c, char **v) {
    if (c < 7) return 2;
    const char *k = v[1]; lib = dlopen(v[2], RTLD_NOW); if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    threads = atoi(v[6]); double seconds = c > 7 ? atof(v[7]) : 1;
    FILE *f = fopen(v[4], "rb"); need(f != NULL, "data"); unsigned char h[10]; need(fread(h, 1, 10, f) == 10, "header"); size_t hl = h[8] + 256 * h[9]; char *head = calloc(hl + 1, 1); need(fread(head, 1, hl, f) == hl, "header");
    size_t rows, w; need(strstr(head, "<f4") && sscanf(strstr(head, "'shape': ("), "'shape': (%zu, %zu)", &rows, &w) == 2, "shape");
    float *x = malloc(rows * w * 4), *out = malloc(rows * 4); double *wide = malloc(rows * 8); need(fread(x, 4 * w, rows, f) == rows, "rows"); fclose(f);
    if (!strncmp(k, "orge", 4)) {
        uint64_t (*load)(const char *, size_t, char *, size_t) = sym("orge_model_load"), (*new)(uint64_t, char *, size_t) = sym("orge_predictor_new");
        FILE *m = fopen(v[3], "rb"); need(m != NULL, "model"); fseek(m, 0, SEEK_END); size_t n = ftell(m); rewind(m); char *b = malloc(n); need(fread(b, 1, n, m) == n, "model"); fclose(m);
        orge_m = load(b, n, err, 300); need(orge_m != 0, "load"); orge_p = new(orge_m, err, 300); need(orge_p != 0, "predictor"); o_row = sym("orge_predictor_row");
        o_rows = sym("orge_predictor_rows");
    } else if (!strcmp(k, "xgboost")) {
        int (*new)(const void *, uint64_t, void **) = sym("XGBoosterCreate"), (*load)(void *, const char *) = sym("XGBoosterLoadModel"), (*set)(void *, const char *, const char *) = sym("XGBoosterSetParam");
        char t[20]; snprintf(t, sizeof t, "%d", threads); need(!new(NULL, 0, &xgb) && !load(xgb, v[3]) && !set(xgb, "nthread", t), "xgboost load"); x_dense = sym("XGBoosterPredictFromDense");
    } else {
        int (*load)(const char *, int *, void **) = sym("LGBM_BoosterCreateFromModelfile"), (*init)(void *, int, int, int, int, int32_t, const char *, void **) = sym("LGBM_BoosterPredictForMatSingleRowFastInit"); int it;
        need(!load(v[3], &it, &lgb) && !init(lgb, 0, 0, -1, 0, (int)w, "num_threads=1", &fast), "lightgbm load"); l_mat = sym("LGBM_BoosterPredictForMat"); l_fast = sym("LGBM_BoosterPredictForMatSingleRowFast");
    }
    for (char *s = strtok(v[5], ","); s; s = strtok(NULL, ",")) {
        size_t n = strtoul(s, NULL, 10), at = 0, done = 0, most = 2000000; if (n > rows) { printf("%zu skipped\n", n); continue; }
        double *t = malloc(most * 8), sum = 0, seen = 0, start = now();
        /* The sum: all sizes see the same rows. */
        for (size_t i = 0; i < 4096 && i < rows; ) { size_t m = n < rows - i ? n : rows - i; call(k, x + i * w, m, w, out, wide); for (size_t j = 0; j < m && i + j < 4096 && i + j < rows; j++) sum += out[j]; i += m; }
        while (now() - start < 2e5 * seconds) { call(k, x + at * w, n, w, out, wide); at = at + 2 * n <= rows ? at + n : 0; }
        start = now();
        while (done < most && (now() - start < 1e6 * seconds || done < 5)) { double a = now(); call(k, x + at * w, n, w, out, wide); t[done++] = now() - a; seen += out[n - 1]; at = at + 2 * n <= rows ? at + n : 0; }
        qsort(t, done, 8, cmp); printf("%zu %zu %.3f %.3f %.6f\n", n, done, t[done / 2], t[done * 99 / 100], sum); if (seen == 12345.678) puts(""); free(t); fflush(stdout);
    }
    return 0;
}
