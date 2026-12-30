"""The package against the reference command line program: the same files and predictions, byte for byte."""

import json

import numpy as np
import pytest

import orge

T = {"nthread": 2}
RUNS = {
    "regression": ("real", {}),
    "binary": ("binary", {"objective": "binary:logistic", "max_depth": 4, "eta": 0.2, "scale_pos_weight": 1.5}),
    "sampling": ("binary", {"objective": "binary:logistic", "subsample": 0.7, "colsample_bytree": 0.5, "seed": 3}),
    "softprob": ("classes", {"objective": "multi:softprob", "num_class": 3}),
    "softmax": ("classes", {"objective": "multi:softmax", "num_class": 3}),
    "vector leaves": ("classes", {"objective": "multi:softprob", "num_class": 3, "multi_strategy": "multi_output_tree"}),
    "quantiles": ("real", {"objective": "reg:quantileerror", "quantile_alpha": [0.1, 0.5, 0.9]}),
    "lossguide": ("real", {"grow_policy": "lossguide", "max_leaves": 20, "max_depth": 0}),
    "exact": ("real", {"tree_method": "exact"}),
    "approx": ("real", {"tree_method": "approx"}),
    "dart": ("binary", {"objective": "binary:logistic", "booster": "dart", "rate_drop": 0.3}),
    "linear": ("real", {"booster": "gblinear"}),
    "symmetric": ("binary", {"objective": "binary:logistic", "grow_policy": "symmetric"}),
    "constraints": ("real", {"monotone_constraints": (1, 0, -1), "interaction_constraints": [[0, 1], [2, 3, 4]]}),
    "forest": ("real", {"num_parallel_tree": 4, "subsample": 0.6, "colsample_bynode": 0.6, "eta": 1}),
}


def words(params):
    return {k: str(v).replace(" ", "") for k, v in {**params, **T}.items()}


def approximate(b, X):
    """Approximate contributions by their definition, for trees on numbers with one output: on a row's way down, a split's feature gets the
    difference between the mean values below the two nodes. A node without rows counts its children alike."""
    out = np.zeros((len(X), X.shape[1] + 1))
    out[:, -1] = b.predict(X[:1], output_margin=True)[0] - sum(float(t["split_conditions"][leaf]) for t, leaf in zip(trees_of(b), b.predict(X[:1], pred_leaf=True)[0].astype(int)))
    for t in trees_of(b):
        left, right, on, value, cover = (t[k] for k in ("left_children", "right_children", "split_indices", "split_conditions", "sum_hessian"))

        def mean(n):
            if left[n] < 0:
                return value[n]
            (a, u), (c, v) = ((mean(k), cover[k]) for k in (left[n], right[n]))
            return (a * u + c * v) / (u + v) if u + v else (a + c) / 2

        means = [mean(n) for n in range(len(left))]
        out[:, -1] += means[0]
        for row, own in zip(X, out):
            n = 0
            while left[n] >= 0:
                v = row[on[n]]
                to = left[n] if (t["default_left"][n] if v != v else v < value[n]) else right[n]
                own[on[n]] += means[to] - means[n]
                n = to
    return out


def trees_of(b):
    return json.loads(b.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"]


@pytest.mark.parametrize("name", RUNS)
def test_same_model_and_predictions(reference, data, name):
    label, params = RUNS[name]
    X, y, w = data["X"], data[label], data["weight"]
    log = {}
    b = orge.train({**params, **T}, orge.Dataset(X[:2000], y[:2000], weight=w[:2000]), 12, evals=[(orge.Dataset(X[2000:], y[2000:]), "valid")],
                   early_stopping_rounds=4, evals_result=log, verbose_eval=False)
    out, model = reference.dir / "p.npy", reference.dir / "m.orge"
    printed = reference("train", data=X[:2000], label=y[:2000], weight=w[:2000], eval__valid__data=X[2000:], eval__valid__label=y[2000:],
                        rounds=12, early_stopping_rounds=4, digits=9, model_out=model, **words(params))
    assert b.save_raw("orge") == model.read_bytes()
    scores = [[float(s.rpartition(":")[2]) for s in line.split("\t")[1:]] for line in printed.splitlines() if line.startswith("[")]
    np.testing.assert_allclose(np.array(list(log["valid"].values())).T, scores, atol=1e-9)
    kinds = {"value": {}, "margin": {"output_margin": True}, "contribs": {"pred_contribs": True}}
    if name != "linear":
        kinds["leaf"] = {"pred_leaf": True}
    if name != "vector leaves":
        kinds.update(approx_contribs={"approx_contribs": True}, interactions={"pred_interactions": True})
    for output, kind in kinds.items():
        reference("predict", model=model, data=X, output=output, out=out)
        want, got = np.load(out), b.predict(X, **kind)
        if name == "symmetric" and output == "approx_contribs" and np.isnan(want).any():
            # The reference build has a fault here: NaN for trees with empty leaves.
            np.testing.assert_allclose(got, approximate(b, X), atol=2e-5)
            want = np.where(np.isnan(want.reshape(got.shape)), got, want.reshape(got.shape))
        assert np.array_equal(got.reshape(-1), want.reshape(-1)), output
        assert np.array_equal(b.predict(orge.Dataset(X), **kind), got), output


@pytest.mark.parametrize("params", [{}, {"cat_encoding": "ctr"}, {"grow_policy": "symmetric"}, {"grow_policy": "symmetric", "boosting_type": "Ordered"}])
def test_text_categories(reference, towns, params):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"x": towns["x"].astype("f4"), "city": towns["city"], "kind": towns["kind"]})
    y = towns["y"]
    params = {"objective": "binary:logistic", **params}

    def csv(name, part):
        pd.concat([pd.Series(y[part].astype(int)), frame[part].reset_index(drop=True)], axis=1).to_csv(reference.dir / name, header=False, index=False)
        return reference.dir / name

    a, b = slice(0, 2000), slice(2000, None)
    # The command reads quoted fields literally, so the comma in a city's name has to go.
    frame["city"] = frame["city"].str.replace(",", "-")
    model = orge.train({**params, **T}, orge.Dataset(frame[a], y[a]), 20)
    reference("train", data=csv("a.csv", a), text_features="1,2", feature_names="x,city,kind", feature_types="float,c,c", rounds=20, model_out=reference.dir / "m.orge", **words(params))
    assert model.save_raw("orge") == (reference.dir / "m.orge").read_bytes()
    reference("predict", model=reference.dir / "m.orge", data=csv("b.csv", b), text_features="1,2", out=reference.dir / "p.npy")
    assert np.array_equal(model.predict(frame[b]), np.load(reference.dir / "p.npy"))
    assert np.array_equal(model.predict(orge.Dataset(frame[b])), np.load(reference.dir / "p.npy"))


def test_ranking(reference, data):
    X, y, g = data["X"], data["rank"], data["group"]
    params = {"objective": "rank:ndcg", "eval_metric": "ndcg@5"}
    b = orge.train({**params, **T}, orge.Dataset(X, y, group=g), 10)
    reference("train", data=X, label=y, group=g, rounds=10, model_out=reference.dir / "m.orge", **words(params))
    assert b.save_raw("orge") == (reference.dir / "m.orge").read_bytes()


def test_dump_importance_and_cv(reference, data):
    X, y = data["X"], data["real"]
    b = orge.train(T, orge.Dataset(X, y), 5)
    b.save_model(reference.dir / "m.json")
    b.save_model(reference.dir / "m.ubj")
    for form in ("text", "json", "dot"):
        b.dump_model(reference.dir / "own", with_stats=True, dump_format=form)
        reference("dump", model=reference.dir / "m.ubj", format=form, stats=1, out=reference.dir / "theirs")
        assert (reference.dir / "own").read_text() == (reference.dir / "theirs").read_text()
    for kind in ("weight", "gain", "total_gain", "cover", "total_cover"):
        lines = [line.split("\t") for line in reference("importance", model=reference.dir / "m.json", output=kind).splitlines()]
        assert {k: float(v) for k, v in lines} == pytest.approx(b.get_score(importance_type=kind), rel=1e-6)
    printed = reference("cv", data=X, label=y, rounds=6, folds=4, cv_seed=5, digits=9, nthread=2)
    own = orge.cv(T, orge.Dataset(X, y), 6, nfold=4, seed=5, as_pandas=False)
    pairs = [[p.rpartition(":")[2].split("+") for p in line.split("\t")[1:]] for line in printed.splitlines()]
    np.testing.assert_allclose([[own["train-rmse-mean"][i], own["test-rmse-mean"][i]] for i in range(6)], [[float(p[0]) for p in row] for row in pairs], atol=2e-9)
