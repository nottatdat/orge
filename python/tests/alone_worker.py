"""Uses all of the package and prints what comes out, as JSON. The names of packages that are to be missing come as an argument. For test_alone.py."""

import json
import pickle
import random
import sys
import tempfile
import warnings

for name in filter(None, sys.argv[1].split(",")):
    sys.modules[name] = None  # An import of it fails, as if it were not installed.

import orge  # noqa: E402
from orge import ensemble, linear_model, tree  # noqa: E402

out = {}


def plain(v):
    """A result as JSON has it."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if hasattr(v, "toarray"):
        return ["sparse", plain(v.toarray())]
    if hasattr(v, "dtype") and hasattr(v, "tolist"):
        name = str(v.dtype)
        return [name if v.dtype.kind in "biuf" else "other", list(v.shape), plain(v.tolist())] if v.shape else plain(v.tolist())
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return type(v).__name__


def note(name, f):
    """The result of a call, its warnings, or the type and the beginning of its error."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = plain(f())
        except Exception as e:  # noqa: BLE001
            result = ["error", type(e).__name__, str(e).split("\n")[0][:90]]
    out[name] = [result, sorted({type(w.message).__name__ for w in seen})]


r = random.Random(0)
X = [[r.random() for _ in range(4)] for _ in range(120)]
value = [1 + 2 * a - 3 * b + a * c + 0.1 * r.random() for a, b, c, _ in X]
two = [int(v > 0.6) for v in value]
three = ["low" if v < 0 else "mid" if v < 1.2 else "high" for v in value]
many = [[v, 2 * v - x[2]] for v, x in zip(value, X)]
weight = [1 + (i % 3) for i in range(len(X))]
hole = [[*x[:3], None if i % 7 == 0 else x[3]] for i, x in enumerate(X)]
hole = [[float("nan") if v is None else v for v in x] for x in hole]

orge.set_config(backend="builtin")
for module in (linear_model, tree, ensemble):
    for name in module.__all__:
        cls = getattr(module, name)
        if not isinstance(cls, type) or name == "BaseDecisionTree":
            continue
        usual = {"n_estimators": 5, "random_state": 0, "max_iter": 5 if "Hist" in name else None, "alpha": 0.01 if name == "QuantileRegressor" else None}
        usual = {k: v for k, v in usual.items() if v is not None and k in cls().get_params()}
        labels = [two, three] if hasattr(cls, "predict_proba") or "Classifier" in name or name == "Perceptron" else [many] if name.startswith("MultiTask") else [[v + 3 for v in value]] if name in ("GammaRegressor", "PoissonRegressor") else [value]
        for i, y in enumerate(labels):
            model = cls(**usual)
            key = f"{name}{i}"
            note(key + " fit", lambda: type(model.fit(X, y)).__name__)
            for a in sorted(k for k in dir(model) if k.endswith("_") and not k.startswith("_") and hasattr(model, k)):
                note(f"{key} {a}", lambda: getattr(model, a))
            for m in ("predict", "predict_proba", "predict_log_proba", "decision_function", "apply", "decision_path", "staged_predict"):
                if hasattr(model, m):
                    note(f"{key} {m}", lambda: list(getattr(model, m)(X[:7])) if m[0] == "s" else getattr(model, m)(X[:7]))
            note(key + " score", lambda: model.score(X, y))
            note(key + " score with weights", lambda: model.score(X, y, weight))
            note(key + " pickle", lambda: pickle.loads(pickle.dumps(model)).predict(X[:5]))
            note(key + " other width", lambda: model.predict([[1.0, 2.0]]))
            note(key + " NaN", lambda: model.predict(hole[:3]))
            note(key + " one dimension", lambda: model.predict([1.0, 2.0]))
        note(name + " weights", lambda: cls(**usual).fit(X, labels[0], sample_weight=weight).predict(X[:7]))
        note(name + " not fitted", lambda: cls(**usual).predict(X))
        note(name + " NaN in fit", lambda: cls(**usual).fit(hole, labels[0]).predict(hole[:7]))
        note(name + " lengths", lambda: cls(**usual).fit(X, labels[0][:-1]))
        note(name + " no y", lambda: cls(**usual).fit(X, None))
        note(name + " text", lambda: cls(**usual).fit([["a", "b"]] * 5, labels[0][:5]))
        note(name + " params", lambda: cls(**usual).get_params())
        for p in cls().get_params():
            if p in getattr(cls, "_parameter_constraints", {}):
                note(f"{name} bad {p}", lambda: type(cls(**{**usual, p: "nonsense"}).fit(X, labels[0])).__name__)
                note(f"{name} negative {p}", lambda: type(cls(**{**usual, p: -7}).fit(X, labels[0])).__name__)

note("class weights", lambda: linear_model.LogisticRegression(class_weight={"low": 2, "mid": 1, "high": 3}).fit(X, three).coef_)
note("several targets", lambda: ensemble.RandomForestRegressor(5, random_state=1).fit(X, many).predict(X[:5]))
note("several classes", lambda: ensemble.RandomForestClassifier(5, random_state=1).fit(X, [[a, b] for a, b in zip(two, two[::-1])]).predict_proba(X[:5]))
note("oob", lambda: vars(ensemble.RandomForestClassifier(30, oob_score=True, random_state=1).fit(X, two))["oob_score_"])
note("samples", lambda: ensemble.RandomForestRegressor(3, random_state=1).fit(X, value).estimators_samples_)
note("partial_fit", lambda: linear_model.SGDClassifier(random_state=0).partial_fit(X, three, classes=["high", "low", "mid"]).partial_fit(X, three).coef_)
note("partial_fit without classes", lambda: linear_model.SGDClassifier(random_state=0).partial_fit(X, three))
note("sparsify", lambda: linear_model.SGDClassifier(random_state=0).fit(X, three).sparsify().predict(X[:5]))
note("export_text", lambda: tree.export_text(tree.DecisionTreeClassifier(max_depth=2).fit(X, three), feature_names=list("abcd")))
note("tree arrays", lambda: {k: getattr(tree.DecisionTreeClassifier(max_depth=3).fit(X, three).tree_, k) for k in ("children_left", "feature", "threshold", "value", "n_leaves", "max_depth")})
note("pruning", lambda: dict(tree.DecisionTreeRegressor(max_depth=3).fit(X, value).cost_complexity_pruning_path(X, value)))
note("changed coefficients", lambda: (lambda m: (setattr(m, "coef_", m.coef_ * 2), m.predict(X[:5]))[1])(linear_model.Ridge().fit(X, value)))
note("monotonic", lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, monotonic_cst=[1, -1, 0, 0]).fit(X, value).predict(X[:5]))
note("monotonic wrong", lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, monotonic_cst=[1, -1]).fit(X, value))
note("early stopping", lambda: ensemble.HistGradientBoostingRegressor(max_iter=20, early_stopping=True, random_state=3).fit(X, value).predict(X[:5]))
note("names of parameters", lambda: ensemble.BaggingRegressor(tree.DecisionTreeRegressor(max_depth=2)).set_params(estimator__max_depth=3).get_params()["estimator__max_depth"])
note("wrong parameter", lambda: linear_model.Ridge().set_params(nonsense=1))
note("own folds", lambda: linear_model.LassoCV(cv=[(list(range(60)), list(range(60, 120))), (list(range(60, 120)), list(range(60)))]).fit(X, value).alpha_)
note("lasso_path", lambda: linear_model.lasso_path(X, value))
note("ridge_regression", lambda: linear_model.ridge_regression(X, value, 1.0))
note("continuous classes", lambda: linear_model.LogisticRegression().fit(X, value))
mixed = [["xy"[i % 2], "abc"[i % 3]] for i in range(120)]
note("categories", lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, categorical_features=[1]).fit([[x[0], i % 5, x[2]] for i, x in enumerate(X)], value).predict([[0.5, k, 0.5] for k in range(7)]))
note("categories as texts", lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, categorical_features=[0, 1]).fit(mixed, value).predict([["x", k] for k in "abcz"]))

# ---- boosting ----

for i, (params, y) in enumerate([
    ({"objective": "binary:logistic"}, two), ({"objective": "reg:squarederror", "subsample": 0.7}, value), ({"objective": "multi:softmax", "num_class": 3}, [i % 3 for i in range(120)]),
    ({"objective": "multi:softprob", "num_class": 3, "max_leaves": 6, "grow_policy": "lossguide"}, [i % 3 for i in range(120)]), ({"objective": "reg:squarederror"}, many), ({"booster": "gblinear"}, value),
]):
    booster = orge.train(params, orge.Dataset(X, y, weight=weight), 6)
    note(f"train{i} predict", lambda: booster.predict(X[:9]))
    note(f"train{i} one row", lambda: booster.predict([X[3]]))
    for kind in ("output_margin", "pred_leaf", "pred_contribs", "pred_interactions"):
        note(f"train{i} {kind}", lambda: booster.predict(X[:4], **{kind: True}))
    note(f"train{i} dump", booster.get_dump)
    note(f"train{i} score", lambda: booster.get_score("gain" if i < 5 else "weight"))
    note(f"train{i} copy", lambda: pickle.loads(pickle.dumps(booster)).predict(X[:3]))
data = orge.Dataset(hole, two, feature_names=list("abcd"))
note("missing", lambda: orge.train({"max_depth": 3}, data, 5).predict(hole[:9]))
note("other missing", lambda: orge.train({"max_depth": 3}, orge.Dataset([[-1 if v != v else v for v in x] for x in hole], two, missing=-1), 5).predict(hole[:9]))
note("slice", lambda: orge.train({"max_depth": 3}, data.slice([5, 3, 8, 1] * 9), 5).predict(X[:3]))
note("info", lambda: [data.label, data.shape, data.num_row(), data.feature_names, data.slice([1, 2]).label])
note("wrong label", lambda: orge.Dataset(X, two[:-1]))
note("text label", lambda: orge.Dataset(X, three))
note("wrong shape", lambda: orge.Dataset(X[0]))
note("rows of different length", lambda: orge.Dataset([[1.0, 2.0], [3.0]]))
note("infinity", lambda: orge.Dataset([[1.0, float("inf")]]))
note("wrong width", lambda: orge.train({}, data, 2).predict([[1.0]]))
note("text features", lambda: (lambda b: [b.get_categories(), b.predict([["y", k] for k in "abc"])])(orge.train({"max_depth": 3}, orge.Dataset(mixed, value), 5)))
note("unknown category", lambda: orge.train({"max_depth": 3}, orge.Dataset(mixed, value), 5).predict([["x", "z"]]))
note("unknown category missing", lambda: orge.train({"max_depth": 3}, orge.Dataset(mixed, value), 5).predict([["x", "z"]], unseen_categories="missing"))
note("numbers as categories", lambda: orge.train({"max_depth": 3}, orge.Dataset([[x[0], i % 5, x[2]] for i, x in enumerate(X)], value, cat_features=[1]), 5).predict([[0.5, k, 0.5] for k in range(5)]))
note("statistics", lambda: orge.train({"cat_encoding": "ctr"}, orge.Dataset(mixed, two), 5).predict([["x", k] for k in "abz"]))
note("groups", lambda: orge.train({"objective": "rank:ndcg"}, orge.Dataset(X, [i % 4 for i in range(120)], group=[20] * 6), 5).predict(X[:9]))
note("query ids", lambda: orge.Dataset(X, two, qid=[i // 7 for i in range(120)]).group)
note("query ids apart", lambda: orge.Dataset(X, two, qid=[i % 7 for i in range(120)]))
note("group slices", lambda: (lambda d: [d.shape, d.group, d.label])(orge.Dataset(X, two, group=[20] * 6).slice_groups([4, 1])))
note("cv", lambda: orge.cv({"max_depth": 3}, data, 5, nfold=4, seed=3, as_pandas=False))
note("train_folds", lambda: (lambda m: [m.predict(X[:7]), m.best_score, m.num_boosted_rounds()])(orge.train_folds({"max_depth": 3}, data, 40, nfold=3, early_stopping_rounds=3)))
note("stratified cv", lambda: orge.cv({"objective": "binary:logistic"}, data, 5, nfold=5, stratified=True, seed=3, as_pandas=False))
note("stratified cv in order", lambda: orge.cv({"objective": "binary:logistic"}, data, 5, stratified=True, shuffle=False, as_pandas=False))
note("early stopping of train", lambda: orge.train({"eta": 1.0}, data, 50, evals=[(orge.Dataset(X[::3], two[::3], feature_names=list("abcd")), "v")], early_stopping_rounds=3, verbose_eval=False).best_iteration)


def squares(margins, d):
    return [p - t for p, t in zip(margins.tolist(), d.label.tolist())], [1.0] * d.num_row()


def distance(predictions, d):
    return "distance", sum(abs(p - t) for p, t in zip(predictions.tolist(), d.label.tolist()))


log = {}
note("own objective", lambda: [orge.train({}, orge.Dataset(X, value), 4, obj=squares, custom_metric=distance, evals=[(orge.Dataset(X, value), "t")], evals_result=log, verbose_eval=False).predict(X[:5]), log])
for cls, y in ((orge.OrgeRegressor, value), (orge.OrgeRegressor, many), (orge.OrgeClassifier, two), (orge.OrgeClassifier, three)):
    key = f"{cls.__name__} {type(y[0]).__name__}"
    model = cls(n_estimators=5, max_depth=3)
    note(key, lambda: type(model.fit(hole, y, eval_set=[(X, y)])).__name__)
    for m in ("predict", "predict_proba", "apply"):
        if hasattr(model, m):
            note(f"{key} {m}", lambda: getattr(model, m)(X[:7]))
    note(key + " more", lambda: [model.score(X, y), model.feature_importances_, model.evals_result(), model.n_features_in_, repr(model)])
    note(key + " NaN", lambda: model.fit(X, [float("nan"), *y[1:]]) if y is value else None)
note("ranker", lambda: orge.OrgeRanker(n_estimators=5).fit(X, [i % 4 for i in range(120)], qid=[i // 10 for i in range(120)]).predict(X[:9]))
note("saved labels", lambda: (lambda m, path: (m.save_model(path), orge.OrgeClassifier().load_model(path).predict(X[:9]))[1])(orge.OrgeClassifier(n_estimators=5).fit(X, three), sys.argv[2]))

# ---- files ----

folder = tempfile.mkdtemp(dir=".")
with open(f"{folder}/x.csv", "w", encoding="utf-8") as f:
    f.write("a,b,kind,y,q\n" + "".join(f"{x[0]!r},{'' if i % 7 == 0 else x[1]},{'abc'[i % 3]},{two[i]},{i // 10}\n" for i, x in enumerate(X)))
of_csv = {"label": "y", "ignore": ["q"], "cat_features": ["kind"], "header": True}
stored = orge.Dataset(f"{folder}/x.csv", **of_csv)
note("file", lambda: [stored.shape, stored.label, stored.weight, stored.group, stored.feature_names, stored.feature_types])
note("file groups", lambda: orge.Dataset(f"{folder}/x.csv", label="y", qid="q", header=True, cat_features=["kind"]).group)
note("file by number", lambda: orge.Dataset(f"{folder}/x.csv", label=3, header=True, cat_features=["kind"]).label)
note("file with weights", lambda: orge.Dataset(f"{folder}/x.csv", weight=weight, **of_csv).weight)
for i, how in enumerate(({}, {"bins": True}, {"bins": True, "keep_values": True, "max_bin": 16})):
    note(f"save{i}", lambda: stored.save(f"{folder}/{i}.orgedata", **how))
    again = orge.Dataset(f"{folder}/{i}.orgedata")
    note(f"saved{i}", lambda: [again.shape, again.label, again.feature_names, again.feature_types])
    booster = orge.train({"objective": "binary:logistic", "max_depth": 3}, again, 5)
    note(f"saved{i} model", booster.get_dump)
    note(f"saved{i} predict", lambda: [booster.predict(f"{folder}/{i}.orgedata"), booster.predict(f"{folder}/x.csv"), booster.predict(again, pred_contribs=True)])
note("file with several labels", lambda: (orge.Dataset(X, many).save(f"{folder}/m.orgedata"), orge.Dataset(f"{folder}/m.orgedata").label)[1])
note("bins of other data", lambda: (stored.slice([3, 5, 8]).save(f"{folder}/s.orgedata", bins=True, reference=stored), orge.Dataset(f"{folder}/s.orgedata").label)[1])
note("no file", lambda: orge.Dataset(f"{folder}/none.parquet"))
note("no column", lambda: orge.Dataset(f"{folder}/x.csv", label="price", header=True))
note("bins without values", lambda: orge.Dataset(f"{folder}/1.orgedata").slice([1]))

# ---- tables and buffers ----

columns = {"n": [x[0] for x in X], "k": [None if i % 9 == 0 else i % 6 for i in range(120)], "t": [("abc"[i % 3]) for i in range(120)], "b": [i % 4 == 0 for i in range(120)]}
for library in ("polars", "pyarrow"):
    try:
        make = __import__(library).DataFrame if library == "polars" else __import__(library).table
    except ImportError:
        continue
    table = make(columns)
    note(library, lambda: (lambda b: [b.get_categories(), b.feature_types, b.predict(table)])(orge.train({"max_depth": 3}, orge.Dataset(table, table["n"]), 5)))
    numbers = make({k: columns[k] for k in ("n", "b")})
    note(library + " Ridge", lambda: (lambda m: [m.coef_, m.feature_names_in_, m.predict(numbers)[:5]])(linear_model.Ridge().fit(numbers, value)))
    note(library + " other names", lambda: linear_model.Ridge().fit(numbers, value).predict(make({"n": columns["n"], "c": columns["n"]})))
    note(library + " text", lambda: linear_model.Ridge().fit(table, value))
    note(library + " categories", lambda: ensemble.HistGradientBoostingRegressor(max_iter=5, categorical_features=["t"]).fit(make({k: columns[k] for k in ("n", "t")}), value).predict(make({k: columns[k] for k in ("n", "t")}))[:9] if library == "polars" else None)
from array import array  # noqa: E402

flat = memoryview(array("d", [v for x in X for v in x])).cast("B").cast("d", (120, 4))
note("buffer", lambda: orge.train({}, orge.Dataset(flat, array("f", value)), 5).predict(flat)[:5])
info = orge.backend_info()
out["info"] = [{"numpy": "numpy" in sys.modules and sys.modules["numpy"] is not None, "sklearn": bool(sys.modules.get("sklearn")), "library": info["library"]}, []]
print(json.dumps(out))
