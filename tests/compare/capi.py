"""The C interface, called through ctypes, against XGBoost: training, custom gradients, all prediction kinds, single rows, several threads on
one handle, descriptions, errors, wrong handles and lengths."""
import ctypes as C, json, os, threading, time
import numpy as np, xgboost as xgb

L = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.build/liborge.so"))
Z, U, F, I = C.c_size_t, C.c_uint64, C.c_float, C.c_int32
P = C.c_void_p
for name, args, res in [
    ("data_dense", [P, Z, U, U, F, P, Z], U), ("data_csr", [P, Z, P, Z, P, Z, U, F, P, Z], U), ("data_free", [U], None),
    ("data_set_floats", [U, C.c_char_p, Z, P, Z, U, P, Z], I), ("data_set_groups", [U, P, Z, P, Z], I), ("data_set_text", [U, C.c_char_p, Z, C.c_char_p, Z, P, Z], I),
    ("data_set_strings", [U, U, P, Z, P, Z, P, Z], I),
    ("trainer_new", [C.c_char_p, Z, U, U, P, Z], U), ("trainer_update", [U, U, P, Z, P, Z], I), ("trainer_margins", [U, P, Z], U), ("trainer_model", [U, P, Z], U), ("trainer_free", [U], None),
    ("model_load", [C.c_char_p, Z, P, Z], U), ("model_save", [U, I, P, Z], U), ("model_outputs", [U], U), ("model_rounds", [U], U), ("model_free", [U], None),
    ("model_predict", [U, U, I, U, U, P, Z, P, Z], U), ("predictor_new", [U, P, Z], U), ("predictor_row", [U, P, Z, I, P, Z], I), ("predictor_rows", [U, P, Z, I, U, P, Z], I), ("predictor_free", [U], None),
    ("predictor_batch", [U, P, Z, I, U, P, Z, P, Z], I), ("model_predict_on", [U, U, I, U, U, U, P, Z, P, Z], U), ("model_describe", [U, C.c_char_p, Z, P, Z], U), ("model_set_attribute", [U, C.c_char_p, Z, C.c_char_p, Z, I, P, Z], I),
    ("model_slice", [U, U, U, U, P, Z], U), ("model_average", [P, Z, P, Z], U), ("model_report", [U, U, U, P, Z, C.c_char_p, Z, U, P, Z, P, Z], U), ("model_dump", [U, C.c_char_p, Z, I, C.c_char_p, Z, P, Z, P, Z], U), ("model_importance", [U, C.c_char_p, Z, P, Z, P, Z], U),
    ("data_set_names", [U, P, Z, C.c_char_p, Z, P, Z], I), ("data_set_categories", [U, U, P, Z, C.c_char_p, Z, P, Z], I), ("data_set_integers", [U, U, P, Z, P, Z], I), ("data_select", [U, P, Z, I, P, Z], U),
    ("trainer_set_learning_rate", [U, F, P, Z], I), ("trainer_plan", [U, U, I], I), ("trainer_metrics", [U, P, Z], U), ("trainer_score", [U, U, U, P, Z, P, Z], I), ("trainer_predictions", [U, U, I, P, Z], U),
    ("watch_new", [U, U, P, Z], U), ("watch_free", [U], None),
]:
    f = getattr(L, "orge_" + name); f.argtypes, f.restype = args, res
err = C.create_string_buffer(300)
E = (err, 300)
bad = 0


def report(name, ok, note=""):
    global bad
    bad += not ok
    print(f"{name:40s}", "OK" if ok else "BAD", "" if ok else note)


def good(x):
    if not x: raise RuntimeError(err.value.decode())
    return x


def arr(a, t): a = np.ascontiguousarray(a, t); return a, a.ctypes.data, a.size


def data(X, **meta):
    a, p, n = arr(X, "f4")
    h = good(L.orge_data_dense(p, n, *X.shape, np.nan, *E))
    for k, v in meta.items():
        v = np.asarray(v); a, p, n = arr(v, "f4")
        good(L.orge_data_set_floats(h, k.encode(), len(k), p, n, v.shape[1] if v.ndim > 1 else 1, *E))
    return h


def model(t): return good(L.orge_trainer_model(t, *E))


def save(m, json=0):
    n = L.orge_model_save(m, json, None, 0)
    b = C.create_string_buffer(n); assert L.orge_model_save(m, json, b, n) == n
    return b.raw


def predict(m, d, kind, size, first=0, last=0):
    out = np.zeros(size, "f4")
    n = good(L.orge_model_predict(m, d, kind, first, last, out.ctypes.data, out.size, *E))
    return out[:n]


r = np.random.RandomState(0)
X = r.normal(size=(3000, 6)).astype("f4"); X[r.rand(*X.shape) < 0.1] = np.nan
y = (np.nan_to_num(X[:, 0] + X[:, 1] ** 2) + r.normal(size=3000) > 1).astype("f4")
w = r.rand(3000).astype("f4")
params = {"objective": "binary:logistic", "max_depth": 4, "nthread": 4}
text = "\n".join(f"{k}={v}" for k, v in params.items()).encode()
d = data(X, label=y, weight=w); D = xgb.DMatrix(X, label=y, weight=w)
t = good(L.orge_trainer_new(text, len(text), d, 0, *E))
for _ in range(6): good(L.orge_trainer_update(t, d, None, 0, *E))
b = xgb.train(params, D, 6)
m = model(t)
report("training", np.array_equal(predict(m, d, 1, 3000), b.predict(D, output_margin=True)))
report("saved model in XGBoost", np.array_equal(xgb.Booster(model_file=bytearray(save(m))).predict(D), b.predict(D)))
for kind, name, kw, width in [(0, "value", {}, 1), (1, "margin", {"output_margin": True}, 1), (2, "contributions", {"pred_contribs": True}, 7), (3, "approximate contributions", {"pred_contribs": True, "approx_contribs": True}, 7),
                              (4, "interactions", {"pred_interactions": True}, 49), (5, "leaves", {"pred_leaf": True}, 6)]:
    report(name, np.allclose(predict(m, d, kind, 3000 * width), b.predict(D, **kw).reshape(-1), atol=2e-5))
report("round range", np.array_equal(predict(m, d, 1, 3000, 1, 3), b.predict(D, output_margin=True, iteration_range=(1, 3))))

# Custom gradients, continuing a model that was loaded from XGBoost's bytes.
def loss(p, y): s = 1 / (1 + np.exp(-p)); return (s - y) * w, s * (1 - s) * w
raw = bytes(b.save_raw("ubj"))
m2 = good(L.orge_model_load(raw, len(raw), *E))
t2 = good(L.orge_trainer_new(text, len(text), d, m2, *E))
b2 = xgb.Booster(model_file=bytearray(raw)); b2.set_param(params)
for i in range(4):
    cur = np.zeros(3000, "f4"); assert L.orge_trainer_margins(t2, cur.ctypes.data, 3000) == 3000
    g, h = loss(cur, y)
    a, p, n = arr(np.stack([g, h], 1), "f4")
    good(L.orge_trainer_update(t2, d, p, n, *E))
    g, h = loss(b2.predict(D, output_margin=True), y)
    b2.boost(D, grad=g, hess=h, iteration=6 + i)
m3 = model(t2)
report("custom gradients", np.allclose(predict(m3, d, 1, 3000), b2.predict(D, output_margin=True), atol=1e-6) and L.orge_model_rounds(m3) == 10)

# Sparse input, groups, categorical features, several outputs.
from scipy.sparse import random
S = random(2000, 30, 0.1, "csr", "f4", random_state=1); S.sort_indices()
ys = r.randint(0, 3, 2000).astype("f4")
a1, p1, n1 = arr(S.indptr, "u8"); a2, p2, n2 = arr(S.indices, "u4"); a3, p3, n3 = arr(S.data, "f4")
s = good(L.orge_data_csr(p1, n1, p2, n2, p3, n3, 30, np.nan, *E))
a, p, n = arr(ys, "f4"); good(L.orge_data_set_floats(s, b"label", 5, p, n, 1, *E))
a, p, n = arr([20] * 100, "u4"); good(L.orge_data_set_groups(s, p, n, *E))
for name, q in [("sparse multiclass", {"objective": "multi:softprob", "num_class": 3, "nthread": 4}), ("sparse ranking", {"objective": "rank:ndcg", "nthread": 4})]:
    qt = "\n".join(f"{k}={v}" for k, v in q.items()).encode()
    u = good(L.orge_trainer_new(qt, len(qt), s, 0, *E))
    for _ in range(3): good(L.orge_trainer_update(u, s, None, 0, *E))
    ds = xgb.DMatrix(S, label=ys, group=[20] * 100)
    mm = model(u); want = xgb.train(q, ds, 3).predict(ds).reshape(-1)
    report(name, np.allclose(predict(mm, s, 0, want.size), want, atol=1e-6))
    L.orge_trainer_free(u); L.orge_model_free(mm)
Xc = X.copy(); Xc[:, 0] = r.randint(0, 9, 3000); types = "c,q,q,q,q,q"
dc = data(Xc, label=y); good(L.orge_data_set_text(dc, b"feature_types", 13, types.encode(), len(types), *E))
u = good(L.orge_trainer_new(text, len(text), dc, 0, *E)); good(L.orge_trainer_update(u, dc, None, 0, *E))
Dc = xgb.DMatrix(Xc, label=y, feature_types=types.split(",")); mc = model(u)
report("categorical", np.allclose(predict(mc, dc, 0, 3000), xgb.train(params, Dc, 1).predict(Dc), atol=1e-6))

# Text categories, target statistics and orge's own files.
def strings(h, f, words):
    raw_ = [w_.encode() for w_ in words]; off = np.cumsum([0] + [len(v) for v in raw_]).astype("u8"); b_ = np.frombuffer(b"".join(raw_), "u1")
    good(L.orge_data_set_strings(h, f, off.ctypes.data, off.size, b_.ctypes.data, b_.size, *E))
names = np.array(["Hu\u1ebf", "oslo", "lima", "", "rome", "kyiv"]); city = r.randint(0, 6, 3000); yt_ = ((city % 2) ^ (r.rand(3000) < .1)).astype("f4")
dt = data(X, label=yt_); strings(dt, 2, names[city]); perm = r.permutation(3000); du = data(X[perm]); strings(du, 2, names[city[perm]])
for extra in (b"grow_policy=symmetric\nlearning_rate=0.3", b"cat_encoding=ctr"):
    tx = b"objective=binary:logistic\nplanned_rounds=20\n" + extra; tt = good(L.orge_trainer_new(tx, len(tx), dt, 0, *E))
    for _ in range(20): good(L.orge_trainer_update(tt, dt, None, 0, *E))
    mt = model(tt); p1 = predict(mt, dt, 0, 3000); own = save(mt, 2); again = good(L.orge_model_load(own, len(own), *E))
    report("text categories " + extra.decode()[:22].strip(), np.mean((p1 > .5) == yt_) > .87 and np.array_equal(predict(again, du, 0, 3000), p1[perm]) and L.orge_model_save(mt, 1, None, 0) == 0)

# Single rows, from several threads with a predictor each.
full, prob = predict(m, d, 1, 3000), predict(m, d, 0, 3000)
wrong = []
def rows(k):
    q = good(L.orge_predictor_new(m, *E)) if k == 0 else handles[k]
    o = np.zeros(1, "f4")
    for i in range(k, 3000, 4):
        for margin, want in ((1, full), (0, prob)):
            if L.orge_predictor_row(q, X[i].ctypes.data, 6, margin, o.ctypes.data, 1) != 1 or o[0] != want[i]: wrong.append(i)
handles = [good(L.orge_predictor_new(m, *E)) for _ in range(4)]
ts = [threading.Thread(target=rows, args=(k,)) for k in range(4)]; [x.start() for x in ts]; [x.join() for x in ts]
report("single rows on 4 threads", not wrong, wrong[:5])

# Small dense batches.
for size in (1, 5, 8, 16, 27, 3000):
    o = np.zeros(3000, "f4"); ok = True
    for i in range(0, 3000, size): e = min(i + size, 3000); ok &= L.orge_predictor_rows(handles[0], X[i:].ctypes.data, (e - i) * 6, 1, size % 3, o[i:].ctypes.data, e - i) == 1
    report(f"batches of {size}", ok and np.array_equal(o, full))
report("wrong batch", L.orge_predictor_rows(handles[0], X.ctypes.data, 11, 0, 1, o.ctypes.data, 2) == 0 and L.orge_predictor_rows(handles[0], X.ctypes.data, 0, 0, 1, o.ctypes.data, 0) == 1)

# Errors give a message and never a crash.
def fails(x, part): return x == 0 and part in err.value.decode()
def averaged(models):
    numbers = np.array(models, "u8")
    return L.orge_model_average(numbers.ctypes.data, numbers.size, *E)
def page(m, d, rows=50, show=(), title=b"T", room=0, out=None):
    numbers = np.array(show, "u8")
    return L.orge_model_report(m, d, rows, numbers.ctypes.data, numbers.size, title, len(title), 0, out, room, *E)
a, p, n = arr(X, "f4")
report("wrong size", fails(L.orge_data_dense(p, n, 3000, 7, np.nan, *E), "expected 3000 x 7"))
report("bad parameter", fails(L.orge_trainer_new(b"max_depth=x", 11, d, 0, *E), "max_depth"))
report("bad label count", fails(L.orge_data_set_floats(d, b"label", 5, p, 10, 1, *E), "labels"))
report("bad model", fails(L.orge_model_load(raw[:500], 500, *E), ""))
report("other data", fails(L.orge_trainer_update(t, s, None, 0, *E), "not the data"))
report("bad gradients", fails(L.orge_trainer_update(t, d, p, 10, *E), "gradient"))
report("bad handle", fails(L.orge_trainer_update(12345, d, None, 0, *E), "invalid handle") and fails(L.orge_model_predict(d, d, 0, 0, 0, p, 0, *E), "invalid handle"))
report("small output", fails(L.orge_model_predict(m, d, 0, 0, 0, p, 10, *E), "3000 values"))
report("wrong row", L.orge_predictor_row(handles[0], p, 5, 0, p, 1) == 0)

# One model and one predictor for many threads.
def on(m, d, kind, size, threads, first=0, last=0):
    out = np.zeros(size, "f4"); n = L.orge_model_predict_on(m, d, kind, first, last, threads, out.ctypes.data, out.size, *E)
    return out[:good(n)]
want = {k: predict(m, d, k, 3000 * 49) for k in range(6)}
report("predict_on is predict", all(np.array_equal(on(m, d, k, 3000 * 49, t), want[k]) for k in range(6) for t in (0, 1, 3)))
ranges = {q: predict(m, d, 1, 3000, *q) for q in ((0, 0), (0, 2), (1, 3), (5, 6))}
report("predict_on with changing rounds", all(np.array_equal(on(m, d, 1, 3000, 2, *q), v) for _ in range(2) for q, v in ranges.items()))
linear = b"booster=gblinear"; tl = good(L.orge_trainer_new(linear, len(linear), d, 0, *E)); good(L.orge_trainer_update(tl, d, None, 0, *E)); ml = model(tl)
report("predict_on, linear", np.array_equal(on(ml, d, 0, 3000, 2), predict(ml, d, 0, 3000)))
p1 = predict(mt, dt, 0, 3000)
report("predict_on, statistics", np.array_equal(on(mt, dt, 0, 3000, 2), p1) and np.array_equal(on(mt, du, 0, 3000, 2), p1[perm]))
wrong, stop, shared, batchwise = [], time.time() + 3, handles[0], [data(X[i * 300:i * 300 + 300]) for i in range(8)]
def many(k):
    i, e = 0, C.create_string_buffer(300)
    while time.time() < stop:
        i += 1; q = list(ranges)[(i + k) % 4 if k < 4 else 0]; o = np.zeros(300, "f4"); part = slice(k * 300, k * 300 + 300)
        if L.orge_model_predict_on(m, batchwise[k], 1, *q, 1, o.ctypes.data, 300, e, 300) != 300 or not np.array_equal(o, ranges[q][part]): wrong.append((k, "model", e.value))
        if L.orge_predictor_batch(shared, X[part].ctypes.data, 1800, 1, 1, o.ctypes.data, 300, e, 300) != 1 or not np.array_equal(o, full[part]): wrong.append((k, "batch", e.value))
        if L.orge_predictor_row(shared, X[k].ctypes.data, 6, 1, o.ctypes.data, 1) != 1 or o[0] != full[k]: wrong.append((k, "row"))
        if L.orge_model_outputs(m) != 1 or L.orge_model_rounds(m) != 6: wrong.append((k, "outputs"))
        if k == 7 and L.orge_model_set_attribute(m, b"note", 4, b"%d" % i, len(b"%d" % i), 1, e, 300) != 1: wrong.append((k, "attribute", e.value))
ts = [threading.Thread(target=many, args=(k,)) for k in range(8)]; [x.start() for x in ts]; [x.join() for x in ts]
report("one model and one predictor on 8 threads", not wrong, wrong[:3])
late = good(L.orge_model_load(save(m), len(save(m)), *E)); lp = good(L.orge_predictor_new(late, *E)); seen = []
def until_gone(k):
    e, o = C.create_string_buffer(300), np.zeros(300, "f4")
    while L.orge_model_predict_on(late, batchwise[k], 1, 0, 0, 1, o.ctypes.data, 300, e, 300) and L.orge_predictor_batch(lp, X.ctypes.data, 1800, 1, 1, o.ctypes.data, 300, e, 300): pass
    seen.append(e.value)
ts = [threading.Thread(target=until_gone, args=(k,)) for k in range(8)]; [x.start() for x in ts]; time.sleep(.3); (L.orge_model_free(late), L.orge_predictor_free(lp)); [x.join(20) for x in ts]
report("freed while others predict", len(seen) == 8 and all(b"invalid handle" in v for v in seen), seen)

# What a model expects.
def about(m, field=b""):
    n = L.orge_model_describe(m, field, len(field), None, 0); b_ = C.create_string_buffer(n + 1); assert L.orge_model_describe(m, field, len(field), b_, n) == n; return b_.raw[:n]
def integers(h, f, v): a, p, n = arr(v, "i8"); return L.orge_data_set_integers(h, f, p, n, *E)
def categories(h, f, words):
    b_ = [v.encode() for v in words]; a, p, n = arr(np.cumsum([0] + [len(v) for v in b_]), "u8"); return L.orge_data_set_categories(h, f, p, n, b"".join(b_), len(b"".join(b_)), *E)
def named(h, words):
    b_ = [v.encode() for v in words]; a, p, n = arr(np.cumsum([0] + [len(v) for v in b_]), "u8"); return L.orge_data_set_names(h, p, n, b"".join(b_), len(b"".join(b_)), *E)
def fit(params, h, rounds=3, start=0):
    params = params.encode(); t_ = good(L.orge_trainer_new(params, len(params), h, start, *E))
    for _ in range(rounds): good(L.orge_trainer_update(t_, h, None, 0, *E))
    out = model(t_); L.orge_trainer_free(t_); return out
kinds = "q,c,c,c,q,q"; Xk = X.copy(); Xk[:, 1], Xk[:, 2], Xk[:, 3] = r.randint(0, 4, (3, 3000)); yk = (Xk[:, 1] + Xk[:, 2] + Xk[:, 3] > 4).astype("f4")
def mixed(x=Xk, **more):
    h = data(x, label=yk[:len(x)]); good(L.orge_data_set_text(h, b"feature_types", 13, kinds.encode(), len(kinds), *E)); good(categories(h, 1, ["a", "b", "c", "d"])); good(integers(h, 2, [70, 5, 9, -3])); return h
hk = mixed(); good(named(hk, ["x", "a,b", "na\u00efve", "code", "u", "v"])); mk = fit("objective=binary:logistic", hk); j = json.loads(about(mk))
report("description", (j["features"], j["outputs"], j["rounds"], j["trees"], j["booster"], j["objective"], j["statistics"], j["max_categories"]) == (6, 1, 3, 3, "gbtree", "binary:logistic", False, 0) and j["feature_names"][1:3] == ["a,b", "na\u00efve"]
       and j["categories"] == [None, ["a", "b", "c", "d"], [70, 5, 9, -3], None, None, None] and j["feature_kinds"] == ["number", "text", "integer", "code", "number", "number"], j)
report("fields of the description", about(mk, b"feature_kinds") == b"number\0text\0integer\0code\0number\0number\0" and about(mk, b"objective") == b"binary:logistic" and about(mk, b"trees") == b"3" and about(mk, b"statistics") == b"false"
       and about(mk, b"feature_names").split(b"\0")[1:3] == [b"a,b", "na\u00efve".encode()] and about(mk, b"nothing") == b"" and about(mk, b"\xff\xfe") == b"" and about(m, b"feature_names") == b"" and b"true" == about(mt, b"statistics"))

# Text against numbers, by the library. Bare numbers without types are the model's own codes.
def refused(m, h, part): return fails(L.orge_model_predict_on(m, h, 0, 0, 0, 1, o.ctypes.data, 3000, *E), part) and fails(L.orge_model_predict(m, h, 0, 0, 0, o.ctypes.data, 3000, *E), part)
base = predict(mk, hk, 0, 3000); o = np.zeros(3000, "f4"); typed = data(Xk); good(L.orge_data_set_text(typed, b"feature_types", 13, b"q,q,q,q,q,q", 11, *E))
report("numbers where the model has text", refused(mk, typed, "feature 1 has categories in the model"))
report("bare codes", np.array_equal(predict(mk, data(Xk), 0, 3000), base))
th = data(Xk); good(categories(th, 0, list("abcdefgh"))); report("text where the model has numbers", refused(mk, th, "feature 0") and refused(m, th, "feature 0"))
th = mixed(); good(integers(th, 1, [1, 2, 3, 4])); report("whole numbers where the model has text", refused(mk, th, "feature 1 has numeric categories"))
th = mixed(); good(categories(th, 2, ["70", "5", "9", "-3"])); report("text where the model has whole numbers", refused(mk, th, "feature 2 has string categories"))
th = mixed(); good(categories(th, 1, ["a", "b", "c", "new"])); report("an unseen text", refused(mk, th, "feature 1 has the category `new`"))
tx = b"objective=binary:logistic"; th = data(Xk, label=yk); good(categories(th, 0, list("abcdefgh")))
report("text in continued training", L.orge_trainer_new(tx, len(tx), th, mk, *E) == 0 and "feature 0" in err.value.decode(), err.value)
tk = good(L.orge_trainer_new(tx, len(tx), hk, 0, *E)); good(L.orge_trainer_update(tk, hk, None, 0, *E)); wk = good(L.orge_watch_new(tk, th, *E)); sc = np.zeros(1)
report("text in evaluation data", fails(L.orge_trainer_score(tk, wk, th, sc.ctypes.data, 1, *E), "feature 0"))

# max_categories: as training on data that was limited by hand, with the kept categories numbered from 0. Rare and unseen categories count as missing.
def limited(x, keep): x = x.copy(); known = np.isin(x[:, 2], keep); x[:, 2] = np.where(known, np.searchsorted(keep, x[:, 2]), np.nan); return x
Xl = X.copy(); Xl[:, 2] = np.minimum(r.geometric(.08, 3000), 60) * 3; Xn = Xl[:500].copy(); Xn[::5, 2] = 7; Xn[1::5, 2] = 5000
codes, count = np.unique(Xl[:, 2], return_counts=True); keep = np.sort(codes[np.lexsort((codes, -count))[:8]]); yl = (np.sin(Xl[:, 2]) + np.nan_to_num(X[:, 0]) > 0).astype("f4")
def one_cat(x, words=None, **meta):
    h = data(x, **meta); good(L.orge_data_set_text(h, b"feature_types", 13, b"q,q,c,q,q,q", 11, *E))
    if words is not None: strings(h, 2, words)
    return h
word = lambda x: np.array([f"w{int(v):05d}" for v in x[:, 2]]); lt = "objective=binary:logistic\nmax_cat_to_onehot=2\nnthread=3\n"
hl, hn, byhand = one_cat(Xl, label=yl), one_cat(Xn), one_cat(limited(Xl, keep), label=yl)
ml = fit(lt + "max_categories=8", hl, 5); mh = fit(lt, byhand, 5); mt8 = fit(lt + "max_categories=8", one_cat(Xl, word(Xl), label=yl), 5); hw = one_cat(Xn, word(Xn)); plain = fit(lt, hl, 5)
again = good(L.orge_model_load(save(ml), len(save(ml)), *E))
for kind, width in ((0, 1), (1, 1), (2, 7), (3, 7), (4, 49), (5, 5)):
    want8 = predict(mh, one_cat(limited(Xn, keep)), kind, 500 * width)
    report(f"max_categories, kind {kind}", all(np.array_equal(v, want8) for q in (ml, again) for v in (predict(q, hn, kind, 500 * width), on(q, hn, kind, 500 * width, 2), on(q, data(Xn), kind, 500 * width, 1))) and np.array_equal(on(mt8, hw, kind, 500 * width, 3), want8))
want8, o = predict(mh, one_cat(limited(Xn, keep)), 0, 500), np.zeros(500, "f4"); pl = good(L.orge_predictor_new(ml, *E)); ok = True
for size in (1, 7, 64, 500):
    for i in range(0, 500, size): e = min(i + size, 500); ok &= L.orge_predictor_batch(pl, Xn[i:].ctypes.data, (e - i) * 6, 0, size % 3, o[i:].ctypes.data, e - i, *E) == 1
    ok &= np.array_equal(o, want8)
for i in range(500): ok &= L.orge_predictor_row(pl, Xn[i].ctypes.data, 6, 0, o[i:].ctypes.data, 1) == 1
report("max_categories, predictor", ok and np.array_equal(o, want8))
odd = Xn.copy(); odd[:, 2] = np.resize(np.array([-1, 2.5, 1e9, 16777215, np.inf, -np.inf, 7, np.nan], "f4"), 500); none = odd.copy(); none[:, 2] = np.nan; o2 = o.copy()
good(L.orge_predictor_batch(pl, odd.ctypes.data, 3000, 0, 1, o.ctypes.data, 500, *E)); good(L.orge_predictor_batch(pl, none.ctypes.data, 3000, 0, 1, o2.ctypes.data, 500, *E)); report("max_categories, values that are no codes", np.array_equal(o, o2))
report("max_categories in the description", about(ml, b"max_categories") == b"8" and about(plain, b"max_categories") == b"0" and json.loads(about(mt8))["categories"][2] == [f"w{int(v):05d}" for v in keep])
yn = (np.sin(Xn[:, 2]) > 0).astype("f4"); he, hb = one_cat(Xn, label=yn), one_cat(limited(Xn, keep), label=yn); got8 = []
for params, train, ev in ((lt + "max_categories=8", hl, he), (lt, byhand, hb)):
    t_ = good(L.orge_trainer_new(params.encode(), len(params), train, 0, *E)); w_ = good(L.orge_watch_new(t_, ev, *E)); v = np.zeros(1); line = []
    for _ in range(4): good(L.orge_trainer_update(t_, train, None, 0, *E)); good(L.orge_trainer_score(t_, w_, ev, v.ctypes.data, 1, *E)); line.append(v[0])
    got8.append(line)
report("max_categories, scores of evaluation data", got8[0] == got8[1], got8)
more8 = fit(lt, hl, 2, ml); report("max_categories stays in continued training", about(more8, b"max_categories") == b"8" and L.orge_model_rounds(more8) == 7)
def no_trainer(params, h, start=0): return L.orge_trainer_new(params.encode(), len(params), h, start, *E) == 0 and "max_categories" in err.value.decode() or err.value
report("max_categories, refusals", [no_trainer(lt + "max_categories=-1", hl), no_trainer(lt + "max_categories=9", hl, ml), no_trainer(lt + "max_categories=9\ngrow_policy=symmetric", hl)] == [True] * 3, err.value)
o = np.zeros(3000, "f4")

# The messages of a predictor, which orge_predictor_row and _rows do not give.
bp = lambda h, n, out: L.orge_predictor_batch(h, X.ctypes.data, n, 0, 1, o.ctypes.data, out, *E)
report("messages of a predictor", fails(bp(shared, 11, 2), "11 values") and fails(bp(0, 12, 2), "invalid handle") and fails(bp(m, 12, 2), "invalid handle") and bp(shared, 12, 2) == 1 and bp(shared, 0, 0) == 1)
report("no room for a message", L.orge_predictor_batch(shared, X.ctypes.data, 11, 0, 1, o.ctypes.data, 2, None, 0) == 0 and L.orge_model_predict_on(0, d, 0, 0, 0, 1, None, 0, None, 0) == 0)

# Wrong handles: none, made up, of another kind, freed. Then wrong lengths and contents.
gone = data(X[:5]); L.orge_data_free(gone); a8, p8, n8 = arr([0, 1], "u8"); a4, p4, n4 = arr([0, 1], "u4"); ai, pi, ni = arr([1, 2], "i8"); sc2 = np.zeros(2); buf = C.create_string_buffer(9)
handle_calls = {
    "data": [lambda h: L.orge_data_set_names(h, p8, 2, b"a", 1, *E), lambda h: L.orge_data_set_categories(h, 0, p8, 2, b"a", 1, *E), lambda h: L.orge_data_set_integers(h, 0, pi, 2, *E), lambda h: L.orge_data_select(h, p4, 2, 0, *E),
             lambda h: L.orge_watch_new(tk, h, *E), lambda h: L.orge_trainer_score(tk, 0, h, sc.ctypes.data, 1, *E), lambda h: L.orge_model_predict_on(m, h, 0, 0, 0, 1, o.ctypes.data, 3000, *E), lambda h: L.orge_model_predict_on(m, h, 5, 0, 0, 1, o.ctypes.data, 3000, *E), lambda h: page(m, h)],
    "trainer": [lambda h: L.orge_trainer_set_learning_rate(h, .1, *E), lambda h: L.orge_watch_new(h, d, *E), lambda h: L.orge_trainer_score(h, 0, d, sc.ctypes.data, 1, *E), lambda h: L.orge_trainer_plan(h, 5, 0), lambda h: L.orge_trainer_metrics(h, None, 0), lambda h: L.orge_trainer_predictions(h, 0, 1, None, 0)],
    "watch": [lambda h: L.orge_trainer_score(tk, h or 77, hk, sc.ctypes.data, 1, *E), lambda h: L.orge_trainer_predictions(tk, h or 77, 1, None, 0)],
    "model": [lambda h: L.orge_model_describe(h, b"", 0, None, 0), lambda h: L.orge_model_set_attribute(h, b"a", 1, b"b", 1, 1, *E), lambda h: L.orge_model_slice(h, 0, 1, 1, *E), lambda h: averaged([m, h]), lambda h: L.orge_model_dump(h, b"text", 4, 0, b"", 0, None, 0, *E),
              lambda h: L.orge_model_importance(h, b"gain", 4, o.ctypes.data, 3000, *E), lambda h: L.orge_model_predict_on(h, d, 0, 0, 0, 1, o.ctypes.data, 3000, *E), lambda h: page(h, d), lambda h: L.orge_predictor_new(h, *E), lambda h: L.orge_trainer_new(tx, len(tx), hk, h or 77, *E)],
    "predictor": [lambda h: L.orge_predictor_batch(h, X.ctypes.data, 12, 0, 1, o.ctypes.data, 2, *E), lambda h: L.orge_predictor_rows(h, X.ctypes.data, 12, 0, 1, o.ctypes.data, 2), lambda h: L.orge_predictor_row(h, X.ctypes.data, 6, 0, o.ctypes.data, 1)]}
of_kind = dict(data=d, trainer=t, watch=wk, model=m, predictor=shared)
for kind, calls in handle_calls.items():
    strange = [0, 1, 12345, 2**64 - 1, gone, of_kind[kind] + 2**20, of_kind[kind] ^ 1 << 40] + [h for k, h in of_kind.items() if k != kind]
    report(f"wrong handles for a {kind}", not [(i, h) for i, f in enumerate(calls) for h in strange if f(h)], [(i, h) for i, f in enumerate(calls) for h in strange if f(h)])
for f in ("data", "trainer", "watch", "model", "predictor"):
    for h in (0, 1, 2**64 - 1, gone): getattr(L, f"orge_{f}_free")(h)
fresh = data(X[:5]); down = arr([0, 3, 1], "u8"); far = arr([0, 1, 2, 3, 4, 5, 99], "u8"); seven = arr(range(7), "u8"); big = arr([2**64 - 1, 2**64 - 1], "u8")
report("offsets of texts", all(fails(L.orge_data_set_names(fresh, x[1], x[2], b"abcdef", 6, *E), "offsets") and fails(L.orge_data_set_categories(fresh, 0, x[1], x[2], b"abcdef", 6, *E), "offsets") for x in (down, far, big))
       and fails(L.orge_data_set_names(fresh, p8, 2, b"a", 1, *E), "1 feature names for 6") and fails(L.orge_data_set_names(fresh, None, 0, None, 0, *E), "0 feature names") and fails(L.orge_data_set_names(fresh, seven[1], 7, b"\xffbcdef", 6, *E), "UTF-8") and L.orge_data_set_names(fresh, seven[1], 7, b"abcdef", 6, *E) == 1)
report("no such feature", fails(L.orge_data_set_categories(fresh, 6, p8, 2, b"a", 1, *E), "no feature 6") and fails(L.orge_data_set_integers(fresh, 2**63, pi, 2, *E), "no feature"))
out5 = arr([5], "u4")
sel = good(L.orge_data_select(d, *arr([7, 7, 2999], "u4")[1:], 0, *E)); report("selected rows", np.array_equal(on(m, sel, 1, 3, 1), full[[7, 7, 2999]]))
report("rows that are not there", L.orge_data_select(fresh, out5[1], 1, 0, *E) == 0 and L.orge_data_select(fresh, out5[1], 1, 1, *E) == 0 and L.orge_data_select(fresh, None, 0, 1, *E) == 0, err.value)
report("too little room", fails(L.orge_model_predict_on(m, d, 0, 0, 0, 1, o.ctypes.data, 10, *E), "3000 values") and L.orge_trainer_predictions(t, 0, 1, o.ctypes.data, 10) == 3000 and fails(L.orge_trainer_score(tk, 0, hk, sc2.ctypes.data, 2, *E), "room for 2")
       and L.orge_model_importance(m, b"gain", 4, o.ctypes.data, 1, *E) == 6 and L.orge_model_describe(m, b"", 0, buf, 9) > 9 and buf.raw == b"\0" * 9)
report("wrong arguments", fails(L.orge_model_predict_on(m, d, 9, 0, 0, 1, o.ctypes.data, 3000, *E), "unknown kind") and fails(L.orge_model_predict_on(m, d, 1, 5, 2, 1, o.ctypes.data, 3000, *E), "round range") and fails(L.orge_model_predict_on(m, s, 0, 0, 0, 1, o.ctypes.data, 3000, *E), "30 features")
       and fails(L.orge_model_slice(m, 0, 99, 1, *E), "slice") and fails(L.orge_model_slice(m, 0, 2, 0, *E), "slice") and fails(L.orge_model_dump(m, b"xml", 3, 0, b"", 0, None, 0, *E), "") and fails(L.orge_model_importance(m, b"\xff", 1, None, 0, *E), "UTF-8")
       and fails(L.orge_model_set_attribute(m, b"orge_max_categories", 19, b"3", 1, 1, *E), "max_categories") and fails(L.orge_model_set_attribute(m, b"a", 1, b"\xff", 1, 1, *E), "UTF-8") and fails(L.orge_trainer_set_learning_rate(t, np.nan, *E), ""))
good(L.orge_model_set_attribute(m, b"best_iteration", 14, b"4", 1, 1, *E)); cut = good(L.orge_model_slice(m, 1, 3, 1, *E))
report("attributes and slices", json.loads(about(m))["attributes"]["best_iteration"] == "4" and np.array_equal(predict(cut, d, 1, 3000), ranges[1, 3]) and good(L.orge_model_set_attribute(m, b"best_iteration", 14, None, 0, 0, *E)) and "best_iteration" not in json.loads(about(m))["attributes"])

size = page(m, d, show=[7]); html = C.create_string_buffer(size); less = C.create_string_buffer(9)
report("a report", size > 9000 and page(m, d, show=[7], room=size, out=html) == size and html.raw.startswith(b"<!DOCTYPE html>") and html.raw.rstrip().endswith(b"</html>") and page(m, d, show=[7], room=9, out=less) == size and less.raw == b"\0" * 9)
report("no report", fails(page(m, d, rows=0), "at least one row") and fails(page(m, d, show=[3000]), "no row 3000") and fails(page(m, d, show=[2**64 - 1]), "no row") and fails(page(m, d, title=b"\xff"), "UTF-8") and fails(page(m, s), "30 features"))
twice = good(averaged([m, m]))
report("the average of models", np.allclose(predict(twice, d, 1, 3000), predict(m, d, 1, 3000), atol=1e-5) and fails(averaged([]), "no model"))

L.orge_model_free(m); L.orge_model_free(m)
report("freed twice", L.orge_model_outputs(m) == 0)
print("bad", bad); raise SystemExit(bad > 0)
