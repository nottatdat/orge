/* orge on threads that the host program creates and ends itself, as a database does.
   threads ENTER WAVES: waves of 24 short-lived threads; each trains a small model, saves, loads and predicts, and compares with the
   main thread's result. ENTER: 0 no enter/leave, 1 enter only, 2 enter and leave. Prints the memory in use after each quarter. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "orge.h"
enum { R = 3000, C = 6, T = 24 };
static float x[R * C], y[R], want[R];
static uint64_t shared;
static int enter, bad;
static void fail(const char *what, const uint8_t *e) {
    __atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED);
    fprintf(stderr, "%s: %s (trap %d %s)\n", what, e, blood_last_trap_code(), blood_last_trap_msg());
}
static void job(float *out, int threads) {
    uint8_t e[300] = "";
    char p[120];
    int n = snprintf(p, sizeof p, "objective=binary:logistic\nmax_depth=5\nnthread=%d\n", threads);
    uint64_t d = orge_data_dense(x, R * C, R, C, NAN, e, sizeof e);
    if (!d || !orge_data_set_floats(d, (const uint8_t *)"label", 5, y, R, 1, e, sizeof e)) return fail("data", e);
    uint64_t t = orge_trainer_new((const uint8_t *)p, n, d, 0, e, sizeof e);
    if (!t) return fail("trainer", e);
    for (int i = 0; i < 10; i++) if (!orge_trainer_update(t, d, NULL, 0, e, sizeof e)) return fail("update", e);
    uint64_t m = orge_trainer_model(t, e, sizeof e);
    size_t size = orge_model_save(m, 0, NULL, 0);
    uint8_t *b = malloc(size);
    orge_model_save(m, 0, b, size);
    uint64_t again = orge_model_load(b, size, e, sizeof e);
    uint64_t q = orge_predictor_new(again, e, sizeof e);
    if (!q || orge_predictor_rows(q, x, R * C, 0, threads, out, R) != 1) return fail("predict", e);
    if (orge_model_load(b, size / 2, e, sizeof e)) fail("half a model was accepted", e);
    free(b);
    orge_predictor_free(q); orge_model_free(again); orge_model_free(m); orge_trainer_free(t); orge_data_free(d);
}
static void *run(void *arg) {
    if (enter) blood_thread_enter();
    float *out = calloc(R, 4);
    job(out, (int)(intptr_t)arg % 3 + 1);
    if (memcmp(out, want, sizeof want)) fail("another result", (const uint8_t *)"");
    uint8_t e[300] = "";
    uint64_t q = orge_predictor_new(shared, e, sizeof e); /* one model, asked by all at once: busy is allowed */
    if (q) { for (int i = 0; i < R; i += 7) { float v; if (orge_predictor_row(q, x + i * C, C, 0, &v, 1) != 1 || v != want[i]) { fail("row", e); break; } } orge_predictor_free(q); }
    free(out);
    if (enter == 2) blood_thread_leave();
    return NULL;
}
static long rss(void) { long a, b; FILE *f = fopen("/proc/self/statm", "r"); if (fscanf(f, "%ld %ld", &a, &b) != 2) b = 0; fclose(f); return b * sysconf(_SC_PAGESIZE) / 1024; }
int main(int argc, char **argv) {
    enter = argc > 1 ? atoi(argv[1]) : 2;
    int waves = argc > 2 ? atoi(argv[2]) : 40;
    srand(1);
    for (int i = 0; i < R * C; i++) x[i] = rand() % 50 ? rand() / (float)RAND_MAX : NAN;
    for (int i = 0; i < R; i++) y[i] = (x[i * C] > 0.5f) ^ (x[i * C + 1] > 0.3f);
    job(want, 4);
    uint8_t e[300];
    uint64_t d = orge_data_dense(x, R * C, R, C, NAN, e, sizeof e);
    orge_data_set_floats(d, (const uint8_t *)"label", 5, y, R, 1, e, sizeof e);
    const char *p = "objective=binary:logistic\nmax_depth=5\n";
    uint64_t t = orge_trainer_new((const uint8_t *)p, strlen(p), d, 0, e, sizeof e);
    for (int i = 0; i < 10; i++) orge_trainer_update(t, d, NULL, 0, e, sizeof e);
    shared = orge_trainer_model(t, e, sizeof e);
    for (int w = 0; w < waves; w++) {
        pthread_t h[T];
        for (intptr_t i = 0; i < T; i++) pthread_create(&h[i], NULL, run, (void *)i);
        for (int i = 0; i < T; i++) pthread_join(h[i], NULL);
        if (w % ((waves + 3) / 4) == 0 || w == waves - 1) printf("wave %d: %ld KB, %d bad\n", w, rss(), bad);
    }
    return bad != 0;
}
