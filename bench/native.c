/* native LIB LIBRARY.so DIR ROUNDS OUT "k=v k=v ...": trains through the C interface, no Python in the process.
   DIR has x.npy, y.npy, xt.npy (float32), optionally group.npy, and cats.txt (one line, "c" or "q" per feature).
   Prints prepare (dataset from arrays in memory) and train (all rounds) in seconds; writes predictions of xt to OUT as raw float32. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void *L; static void *sym(const char *n) { void *p = dlsym(L, n); if (!p) { fprintf(stderr, "no %s\n", n); exit(1); } return p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static const char *(*lasterr)(void); static void ck(int r, const char *w) { if (r) { fprintf(stderr, "%s: %s\n", w, lasterr()); exit(1); } }
static float *npy(const char *d, const char *f, uint64_t *r, uint64_t *c) {
    char p[999]; snprintf(p, 999, "%s%s", d, f); FILE *h = fopen(p, "rb"); if (!h) return 0; unsigned char b[10]; if (fread(b, 1, 10, h) != 10 || b[6] != 1) exit(3);
    int n = b[8] + 256 * b[9]; char *t = calloc(n + 1, 1); if (fread(t, 1, n, h) != n || !strstr(t, "'<f4'") || strstr(t, "'fortran_order': True")) { fprintf(stderr, "bad %s\n", p); exit(3); }
    char *s = strchr(strstr(t, "shape"), '('); *r = strtoull(s + 1, &s, 10); while (*s == ',' || *s == ' ') s++; *c = *s == ')' ? 1 : strtoull(s, 0, 10);
    float *v = aligned_alloc(64, (*r * *c * 4 + 127) / 64 * 64); if (fread(v, 4, *r * *c, h) != *r * *c) exit(3); fclose(h); return v; }
static uint64_t n, w, m, g, one; static float *x, *y, *xt, *grp; static char *cats;
/* XGBoost: a quantile matrix from one batch, as its Python package makes it */
static void *proxy; static int done; static char arr[300], yarr[300];
static int (*p_dense)(void *, const char *), (*p_info)(void *, const char *, const char *), (*p_str)(void *, const char *, const char **, uint64_t);
static const char **types;
static int next(void *h) { (void)h; if (done) return 0; done = 1; ck(p_dense(proxy, arr), "dense"); ck(p_info(proxy, "label", yarr), "label"); if (types) ck(p_str(proxy, "feature_type", types, w), "types"); return 1; }
static void reset(void *h) { (void)h; done = 0; }
int main(int c, char **v) {
    if (c != 7) return 2;
    int lg = !strcmp(v[1], "lightgbm"); L = dlopen(v[2], RTLD_NOW); if (!L) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    lasterr = sym(lg ? "LGBM_GetLastError" : "XGBGetLastError"); const char *d = v[3]; int rounds = atoi(v[4]);
    x = npy(d, "x.npy", &n, &w); y = npy(d, "y.npy", &one, &m); xt = npy(d, "xt.npy", &m, &one); grp = npy(d, "group.npy", &g, &one);
    char p[999]; snprintf(p, 999, "%scats.txt", d); FILE *f = fopen(p, "r"); cats = calloc(w + 2, 1); if (!f || fread(cats, 1, w, f) != w) return 3; fclose(f);
    int any = strchr(cats, 'c') != 0; double a, b, e; float *out = 0; uint64_t len = 0; double *wide = 0;
    char *kv = strdup(v[6]);
    if (lg) {
        int32_t *gi = 0; if (grp) { gi = malloc(g * 4); for (uint64_t i = 0; i < g; i++) gi[i] = grp[i]; }
        char *ps = malloc(strlen(kv) + w * 8 + 99); strcpy(ps, kv);
        if (any) { strcat(ps, " categorical_feature="); int k = 0; for (uint64_t i = 0; i < w; i++) if (cats[i] == 'c') sprintf(ps + strlen(ps), k++ ? ",%lu" : "%lu", i); }
        int (*mk)(const void *, int, int32_t, int32_t, int, const char *, void *, void **) = sym("LGBM_DatasetCreateFromMat"), (*sf)(void *, const char *, const void *, int, int) = sym("LGBM_DatasetSetField");
        int (*bc)(void *, const char *, void **) = sym("LGBM_BoosterCreate"), (*up)(void *, int *) = sym("LGBM_BoosterUpdateOneIter");
        int (*pr)(void *, const void *, int, int32_t, int32_t, int, int, int, int, const char *, int64_t *, double *) = sym("LGBM_BoosterPredictForMat"), (*nc)(void *, int *) = sym("LGBM_BoosterGetNumClasses");
        void *D, *B; int fin = 0, k; int64_t ol;
        a = now(); ck(mk(x, 0, n, w, 1, ps, 0, &D), "dataset"); ck(sf(D, "label", y, n, 0), "label"); if (gi) ck(sf(D, "group", gi, g, 2), "group");
        b = now(); ck(bc(D, ps, &B), "booster"); for (int i = 0; i < rounds && !fin; i++) ck(up(B, &fin), "update"); e = now();
        ck(nc(B, &k), "classes"); wide = malloc(m * k * 8); ck(pr(B, xt, 0, m, w, 1, 0, 0, -1, "", &ol, wide), "predict"); len = ol; out = malloc(len * 4); for (uint64_t i = 0; i < len; i++) out[i] = wide[i];
    } else {
        int (*pc)(void **) = sym("XGProxyDMatrixCreate"), (*q)(void *, void *, void *, void (*)(void *), int (*)(void *), const char *, void **) = sym("XGQuantileDMatrixCreateFromCallback");
        int (*gset)(void *, const char *, const char *) = sym("XGDMatrixSetInfoFromInterface");
        int (*bc)(void *const *, uint64_t, void **) = sym("XGBoosterCreate"), (*sp)(void *, const char *, const char *) = sym("XGBoosterSetParam"), (*up)(void *, int, void *) = sym("XGBoosterUpdateOneIter");
        int (*pd)(void *, const char *, const char *, void *, uint64_t const **, uint64_t *, const float **) = sym("XGBoosterPredictFromDense");
        p_dense = sym("XGProxyDMatrixSetDataDense"); p_info = gset; p_str = sym("XGDMatrixSetStrFeatureInfo");
        snprintf(arr, 300, "{\"data\":[%zu,true],\"shape\":[%lu,%lu],\"typestr\":\"<f4\",\"version\":3}", (size_t)x, n, w); snprintf(yarr, 300, "{\"data\":[%zu,true],\"shape\":[%lu],\"typestr\":\"<f4\",\"version\":3}", (size_t)y, n);
        if (any) { types = malloc(w * sizeof *types); for (uint64_t i = 0; i < w; i++) types[i] = cats[i] == 'c' ? "c" : "q"; }
        char *mb = strstr(kv, "max_bin="), *th = strstr(kv, "nthread="), cfg[200]; snprintf(cfg, 200, "{\"missing\":NaN,\"nthread\":%d,\"max_bin\":%d}", atoi(th + 8), atoi(mb + 8));
        void *D, *B; a = now(); ck(pc(&proxy), "proxy"); ck(q(0, proxy, 0, reset, next, cfg, &D), "matrix");
        if (grp) { uint32_t *gu = malloc(g * 4); for (uint64_t i = 0; i < g; i++) gu[i] = grp[i]; char ga[200]; snprintf(ga, 200, "{\"data\":[%zu,true],\"shape\":[%lu],\"typestr\":\"<u4\",\"version\":3}", (size_t)gu, g); ck(gset(D, "group", ga), "group"); }
        b = now(); ck(bc(&D, 1, &B), "booster"); char *obj = 0; for (char *t = strtok(kv, " "); t; t = strtok(0, " ")) { char *s = strchr(t, '='); *s = 0; if (!strcmp(t, "objective")) obj = s + 1; else ck(sp(B, t, s + 1), t); } ck(sp(B, "objective", obj), "objective"); /* checked at once, so num_class has to come first */
        for (int i = 0; i < rounds; i++) ck(up(B, i, D), "update"); e = now();
        const uint64_t *sh; uint64_t dim; const float *r; void *X = 0;
        int (*md)(const char *, const char *, void **) = sym("XGDMatrixCreateFromDense"); int (*pm)(void *, void *, const char *, uint64_t const **, uint64_t *, const float **) = sym("XGBoosterPredictFromDMatrix"); (void)pd;
        snprintf(arr, 300, "{\"data\":[%zu,true],\"shape\":[%lu,%lu],\"typestr\":\"<f4\",\"version\":3}", (size_t)xt, m, w); ck(md(arr, "{\"missing\":NaN}", &X), "test"); if (types) ck(p_str(X, "feature_type", types, w), "types");
        ck(pm(B, X, "{\"type\":0,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,\"strict_shape\":false}", &sh, &dim, &r), "predict"); len = 1; for (uint64_t i = 0; i < dim; i++) len *= sh[i]; out = malloc(len * 4); memcpy(out, r, len * 4);
    }
    FILE *o = fopen(v[5], "wb"); fwrite(out, 4, len, o); fclose(o); printf("%.6f %.6f\n", b - a, e - b); return 0; }
