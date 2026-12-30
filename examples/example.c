/* Trains a model through the C interface, saves it and predicts single rows.
   blood build orge_c --release --emit cdylib --emit-header .build/orge.h -o .build/liborge.so
   cc -Wall -I.build examples/example.c -o .build/example -L.build -lorge -Wl,-rpath,'$ORIGIN' -lm */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "orge.h"

#define ROWS 1000
#define COLS 3

static uint8_t error[256];
static void check(int ok) { if (!ok) { fprintf(stderr, "orge: %s\n", (const char *)error); exit(1); } }

int main(void) {
    static float x[ROWS * COLS], y[ROWS];
    srand(1);
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) x[i * COLS + j] = rand() / (float)RAND_MAX;
        y[i] = x[i * COLS] + x[i * COLS + 1] > 1.0f;
    }
    uint64_t data = orge_data_dense(x, ROWS * COLS, ROWS, COLS, NAN, error, sizeof error);
    check(data != 0);
    check(orge_data_set_floats(data, (const uint8_t *)"label", 5, y, ROWS, 1, error, sizeof error));

    static const char params[] = "objective=binary:logistic\nmax_depth=4\n";
    uint64_t trainer = orge_trainer_new((const uint8_t *)params, sizeof params - 1, data, 0, error, sizeof error);
    check(trainer != 0);
    for (int i = 0; i < 20; i++) check(orge_trainer_update(trainer, data, NULL, 0, error, sizeof error));
    uint64_t model = orge_trainer_model(trainer, error, sizeof error);
    check(model != 0);

    uint64_t size = orge_model_save(model, 1, NULL, 0); /* the size first, then the bytes */
    uint8_t *bytes = malloc(size);
    orge_model_save(model, 1, bytes, size);
    uint64_t again = orge_model_load(bytes, size, error, sizeof error);
    check(again != 0);

    uint64_t predictor = orge_predictor_new(again, error, sizeof error); /* one per thread */
    check(predictor != 0);
    float out;
    int right = 0;
    for (int i = 0; i < ROWS; i++) right += orge_predictor_row(predictor, x + i * COLS, COLS, 0, &out, 1) == 1 && (out > 0.5f) == (y[i] > 0.5f);
    printf("%d of %d rows right\n", right, ROWS);

    free(bytes);
    orge_predictor_free(predictor); orge_model_free(again); orge_model_free(model); orge_trainer_free(trainer); orge_data_free(data);
    return right < ROWS * 95 / 100;
}
