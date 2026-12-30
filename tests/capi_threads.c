/* One model and one predictor for many threads of a C program, while others describe, change and free them. By hand, under the thread and the address sanitizer (SAN is tsan or asan, WORD thread or address):
   blood build orge_c --SAN --emit staticlib --emit-header .build/SAN/orge.h -o .build/SAN/liborge.a
   cc -g -fsanitize=WORD -I.build/SAN tests/capi_threads.c .build/SAN/liborge.a -lm -lpthread -ldl -o .build/SAN/threads && .build/SAN/threads */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "orge.h"
enum { ROWS = 600, COLS = 4, THREADS = 8 };
static float x[ROWS * COLS], y[ROWS], want[ROWS], part[ROWS];
static uint64_t model, predictor, data[THREADS];
static int wrong, gone, freed;
#define B(s) (const uint8_t *)(s), strlen(s)
static void check(int ok, const char *what, const uint8_t *e) { if (!ok) __atomic_add_fetch(&wrong, 1, __ATOMIC_RELAXED), fprintf(stderr, "%s: %s\n", what, e); }

static void *work(void *arg) {
    int k = (int)(intptr_t)arg;
    float out[ROWS];
    for (int i = 0;; i++) {
        uint8_t e[300] = "", text[400];
        int over = __atomic_load_n(&freed, __ATOMIC_ACQUIRE);
        int first = i % 3 == 0; /* the first two rounds, so that the packed trees that the model keeps are replaced all the time */
        uint64_t n = orge_model_predict_on(model, data[k], 1, 0, first ? 2 : 0, 1 + i % 2, out, ROWS, e, sizeof e);
        if (n) check(n == ROWS && !memcmp(out, first ? part : want, sizeof out), "model", e);
        else check(strstr((char *)e, "invalid handle") != NULL, "model gone", e);
        int m = orge_predictor_batch(predictor, x, 64 * COLS, 1, 1, out, 64, e, sizeof e);
        check(m ? !memcmp(out, want, 64 * sizeof *out) : strstr((char *)e, "invalid handle") != NULL, "predictor", e);
        if (k == 1) orge_model_describe(model, B("attributes"), text, sizeof text);
        if (k == 2) orge_model_set_attribute(model, B("note"), B("x"), i % 2, e, sizeof e);
        if (k == 3) { uint64_t q = orge_predictor_new(model, e, sizeof e); if (q) orge_predictor_free(q); }
        if (k == 4) { uint64_t q = orge_model_slice(model, 0, 1, 1, e, sizeof e); if (q) orge_model_free(q); }
        if (over) { check(!n && !m, "still there", e); __atomic_add_fetch(&gone, 1, __ATOMIC_RELAXED); return NULL; }
    }
}

int main(void) {
    uint8_t e[300] = "";
    for (int i = 0; i < ROWS * COLS; i++) x[i] = i % 7 ? rand() / (float)RAND_MAX : NAN;
    for (int i = 0; i < ROWS; i++) y[i] = x[i * COLS + 1] > 0.5f;
    for (int round = 0; round < 20; round++) {
        uint64_t d = orge_data_dense(x, ROWS * COLS, ROWS, COLS, NAN, e, sizeof e);
        orge_data_set_floats(d, B("label"), y, ROWS, 1, e, sizeof e);
        uint64_t t = orge_trainer_new(B("objective=binary:logistic\nmax_depth=3\nnthread=2"), d, 0, e, sizeof e);
        for (int i = 0; i < 5; i++) check(orge_trainer_update(t, d, NULL, 0, e, sizeof e), "update", e);
        model = orge_trainer_model(t, e, sizeof e), predictor = orge_predictor_new(model, e, sizeof e);
        check(orge_model_predict(model, d, 1, 0, 0, want, ROWS, e, sizeof e) == ROWS && orge_model_predict(model, d, 1, 0, 2, part, ROWS, e, sizeof e) == ROWS, "alone", e);
        pthread_t h[THREADS];
        __atomic_store_n(&freed, 0, __ATOMIC_RELEASE);
        for (int k = 0; k < THREADS; k++) data[k] = orge_data_dense(x, ROWS * COLS, ROWS, COLS, NAN, e, sizeof e);
        for (int k = 0; k < THREADS; k++) pthread_create(&h[k], NULL, work, (void *)(intptr_t)k);
        struct timespec pause = {0, 30000000};
        nanosleep(&pause, NULL);
        orge_model_free(model), orge_predictor_free(predictor);
        __atomic_store_n(&freed, 1, __ATOMIC_RELEASE);
        for (int k = 0; k < THREADS; k++) pthread_join(h[k], NULL), orge_data_free(data[k]);
        orge_trainer_free(t), orge_data_free(d);
    }
    printf("%d threads found their handles gone, %d wrong\n", gone, wrong);
    return wrong != 0;
}
