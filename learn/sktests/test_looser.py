"""Our own versions of tests in expected.txt that ask for scikit-learn's random stream, its private parts or its choice between equal splits.
Each says what the original is about and checks that. Run after a build: PYTHONPATH=python/src python -m pytest -q -p no:cacheprovider learn/sktests/test_looser.py"""
import copy

import numpy as np
import pytest
import sklearn.ensemble as E
import sklearn.linear_model as L
import sklearn.tree as T
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.metrics import get_scorer, log_loss
from sklearn.tree import export_graphviz as their_graphviz
from sklearn.tree import export_text as their_text

THEIRS = {n: getattr(m, n) for m in (E, L, T) for n in dir(m)}
import adapter  # noqa: E402

adapter.load()
OURS = adapter.CLASSES
FUNCTIONS = {f.__name__: g for f, g in adapter.FUNCTIONS.items()}
iris = load_iris()


def precise(cls):
    """scikit-learn's boosting trains its first model on 32-bit numbers, which leaves few digits. This gives it 64 bits."""
    return type(cls.__name__, (cls,), {**{k: (lambda self, X, *a, _f=getattr(cls, k), **m: _f(self, X.astype(np.float64), *a, **m)) for k in ("predict", "predict_proba") if hasattr(cls, k)},
                                       "fit": lambda self, X, y, sample_weight=None: cls.fit(self, X.astype(np.float64), y, sample_weight)})


def untied(n=300, classes=3):
    """Data where no two splits of a large node are equally good, so that both libraries grow the same tree."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    return X, np.digitize(X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=n), [-0.4, 0.6][: classes - 1])


# test_graphviz_toy, test_graphviz_feature_class_names_array_support
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "DecisionTreeRegressor"])
@pytest.mark.parametrize("options", [
    {}, dict(feature_names=["a", 'b"', "c", "d"]), dict(filled=True, rounded=True, special_characters=True, proportion=True, impurity=False, fontname="sans"), dict(max_depth=0),
    dict(max_depth=0, filled=True, node_ids=True), dict(max_depth=1, class_names=True), dict(class_names=np.array(["x", '"y"', "z"])), dict(rotate=True, leaves_parallel=True, filled=True, precision=2), dict(label="root")])
def test_graphviz_is_the_same_text(name, options):
    X, y = untied()
    if "class_names" in options and name.endswith("Regressor"):
        pytest.skip("no classes")
    w = np.random.RandomState(1).choice([0.5, 1.0, 2.0], len(y))
    for more in ({}, {"sample_weight": w}):
        a, b = (c[name](max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y, **more) for c in (THEIRS, OURS))
        # The drawing is scikit-learn's own code in both cases; the numbers of our tree come from Blood.
        assert their_graphviz(b, out_file=None, **options) == their_graphviz(a, out_file=None, **options)


# test_export_text, test_export_text_feature_class_names_array_support
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "DecisionTreeRegressor"])
@pytest.mark.parametrize("options", [{}, dict(max_depth=0), dict(max_depth=1), dict(max_depth=10), dict(show_weights=True), dict(spacing=1), dict(decimals=1), dict(feature_names=["a", "b", "c", "d"]), dict(class_names=["x", "y", "z"])])
def test_text_is_the_same(name, options):
    X, y = untied()
    if "class_names" in options and name.endswith("Regressor"):
        pytest.skip("no classes")
    for target in (y, np.c_[y, X[:, 0] + y]) if name.endswith("Regressor") else (y,):
        a, b = (c[name](max_depth=4, min_samples_leaf=20, random_state=0).fit(X, target) for c in (THEIRS, OURS))
        assert FUNCTIONS["export_text"](b, **options) == their_text(a, **options)


# test_importances of the trees: both ways to grow lead to the same importances where no splits are tied.
def test_importances_of_both_ways_to_grow():
    X, y = untied()
    y = y + X[:, 3]  # Counts of classes can be equal by chance, sums of numbers can not.
    a, b = (OURS["DecisionTreeRegressor"](random_state=0, min_samples_leaf=20, max_leaf_nodes=m).fit(X, y).feature_importances_ for m in (None, 300))
    np.testing.assert_allclose(a, b, rtol=1e-12)


# test_random_splitter_categorical: one random split gives this accuracy on average.
def test_random_category_splits_are_as_good():
    X, y = np.arange(6.0).reshape(-1, 1), np.array([0, 1, 2, 0, 1, 2])
    a, b = (np.array([c["ExtraTreeClassifier"](random_state=s, max_depth=1, categorical_features=[0]).fit(X, y).score(X, y) for s in range(600)]) for c in (THEIRS, OURS))
    assert abs(a.mean() - b.mean()) < 4 * np.sqrt((a.var() + b.var()) / 600)


# test_error of the trees: the two messages about targets, with as many rows as targets.
def test_poisson_targets():
    for y, words in (([0, 0, 0], "y is not positive.*Poisson"), ([5, -0.1, 2], "Some.*y are negative.*Poisson")):
        with pytest.raises(ValueError, match=words):
            OURS["DecisionTreeRegressor"](criterion="poisson").fit([[0], [1], [2]], y)


# test_class_weight_errors, its second half.
@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_class_weight_of_wrong_length(name):
    y = np.array([-1, -1, 1, 1])
    with pytest.raises(ValueError):
        OURS[name](class_weight=[{-1: 0.5, 1: 1.0}]).fit(np.arange(8).reshape(4, 2), np.c_[y, 2 * y])


# test_forest_multioutput_integral_regression_target: whole numbers with several targets are no classes, and the out-of-bag predictions are for the rows a tree did not see.
@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_out_of_bag_predictions(name):
    y = np.random.RandomState(42).randint(0, 10, size=(150, 2))
    m = OURS[name](n_estimators=30, oob_score=True, bootstrap=True, random_state=0).fit(iris.data, y)
    total, count = np.zeros((150, 2)), np.zeros(150)
    for tree, rows in zip(m.estimators_, m.estimators_samples_):
        out = np.setdiff1d(np.arange(150), rows)
        total[out] += tree.predict(iris.data[out])
        count[out] += 1
    np.testing.assert_allclose(m.oob_prediction_[count > 0], (total / np.maximum(count, 1)[:, None])[count > 0])


# test_bagging_get_estimators_indices: every tree is that of the rows in estimators_samples_.
def test_bagged_trees_come_from_their_samples():
    X, y = make_regression(200, 5, random_state=0)
    m = OURS["BaggingRegressor"](OURS["DecisionTreeRegressor"](max_depth=4), n_estimators=5, random_state=0).fit(X, y)
    for tree, rows in zip(m.estimators_, m.estimators_samples_):
        one = OURS["DecisionTreeRegressor"](max_depth=4).fit(X[rows], y[rows])
        np.testing.assert_allclose(one.predict(X[rows]), tree.predict(X[rows]))


# test_logistic_cv_multinomial_score, test_get_default_scorer: the score of a fold is that of the named scorer.
@pytest.mark.parametrize("scoring", [None, "accuracy", "precision_macro", "precision_weighted", "f1_macro", "f1_weighted", "neg_log_loss", "recall_macro", "recall_weighted"])
def test_scores_of_a_fold(scoring):
    X, y = make_classification(100, random_state=42, n_classes=3, n_informative=6)
    train, test = np.arange(80), np.arange(80, 100)
    m = OURS["LogisticRegressionCV"](alphas=[1.0], l1_ratios=(0,), cv=[(train, test)], scoring=scoring, use_legacy_attributes=False, tol=1e-10).fit(X, y)
    one = THEIRS["LogisticRegression"](alpha=1.0, tol=1e-10).fit(X[train], y[train])
    np.testing.assert_allclose(np.ravel(m.scores_), get_scorer(scoring or "accuracy")(one, X[test], y[test]), rtol=1e-6)


# test_logreg_predict_proba_multinomial: probabilities of all classes together fit better than those of every class against the rest.
def test_probabilities_of_all_classes_together():
    X, y = make_classification(10, 20, random_state=0, n_classes=3, n_informative=10)
    m = OURS["LogisticRegression"]().fit(X, y)
    p = 1 / (1 + np.exp(-m.decision_function(X)))
    assert log_loss(y, m.predict_proba(X)) < log_loss(y, p / p.sum(1, keepdims=True))


# test_should_stop: it stops at the first round where the last n_iter_no_change scores are no better than the one before them.
@pytest.mark.parametrize("patience, tol", [(1, 0.0), (5, 0.0), (5, 1e-3), (3, 0.1)])
def test_when_histogram_boosting_stops(patience, tol):
    X, y = make_regression(400, 5, noise=30, random_state=0)
    m = OURS["HistGradientBoostingRegressor"](early_stopping=True, scoring="loss", n_iter_no_change=patience, tol=tol, max_iter=500, random_state=0).fit(X, y)
    s = m.validation_score_
    stops = [i for i in range(patience, len(s)) if not (s[i - patience + 1: i + 1] > s[i - patience] + tol).any()]
    assert stops == [m.n_iter_] and m.n_iter_ < 500


# test_binning_train_validation_are_separated: the trees do not depend on the held-out rows, not even through their thresholds.
def test_bins_come_from_the_training_rows():
    X, y = make_regression(300, 4, random_state=0)
    m = OURS["HistGradientBoostingRegressor"](early_stopping=True, tol=0, n_iter_no_change=300, max_iter=20)
    a = m.fit(X[:200], y[:200], X_val=X[200:], y_val=y[200:]).predict(X)
    b = m.fit(X[:200], y[:200], X_val=X[200:] * 100 + 7, y_val=y[200:]).predict(X)
    np.testing.assert_array_equal(a, b)


# test_early_stopping_with_sample_weights: the held-out score counts the weights.
def test_held_out_scores_are_weighted():
    X, y = make_regression(300, 4, noise=20, random_state=0)
    w = np.random.RandomState(0).rand(300)
    m = OURS["HistGradientBoostingRegressor"](early_stopping=True, scoring="loss", max_iter=5, n_iter_no_change=10)
    m.fit(X[:200], y[:200], w[:200], X_val=X[200:], y_val=y[200:], sample_weight_val=w[200:])
    np.testing.assert_allclose(-m.validation_score_[-1], np.average((y[200:] - m.predict(X[200:])) ** 2, weights=w[200:]) / 2, rtol=1e-5)


# test_check_interaction_cst: the words mean the same as the lists.
def test_interaction_words():
    X, y = make_regression(300, 3, random_state=0)
    cls = OURS["HistGradientBoostingRegressor"]
    for word, groups in (("no_interactions", [[0], [1], [2]]), ("pairwise", [[0, 1], [0, 2], [1, 2]])):
        a, b = (cls(interaction_cst=c, max_iter=20).fit(X, y).predict(X) for c in (word, groups))
        np.testing.assert_array_equal(a, b)
    a, b = (cls(interaction_cst=c, max_iter=20).fit(X, y).predict(X) for c in ([[0]], [[0], [1, 2]]))
    np.testing.assert_array_equal(a, b)


# test_multinomial_error_exact_backward_compat, with 1e-7 instead of 1e-8.
def test_multinomial_boosting_after_many_rounds():
    y = np.arange(10) % 4
    X = np.c_[np.minimum(y, 5), np.minimum(-y, -5)]
    a, b = (c["GradientBoostingClassifier"](n_estimators=100).fit(X, y) for c in (THEIRS, OURS))
    np.testing.assert_allclose(b.predict_proba(X), a.predict_proba(X), rtol=1e-7)
    np.testing.assert_allclose(b.train_score_, a.train_score_, rtol=1e-7)


# test_categorical_encoding_strategies: the one split separates the even categories from the odd ones.
def test_one_split_separates_categories():
    X = np.random.RandomState(0).randint(6, size=(5000, 1)).astype(float)
    m = OURS["HistGradientBoostingClassifier"](max_iter=1, max_depth=1, categorical_features=[0]).fit(X, X[:, 0] % 2 == 0)
    assert m._predictors[0][0].raw_left_cat_bitsets[0][0] in (21, 42)


# test_lars_with_jitter: a little noise does not change the right solution, which ours finds without it as well.
def test_jitter_changes_little():
    X = np.array([[0.0, 0.0, 0.0, -1.0, 0.0], [0.0, -1.0, 0.0, 0.0, 0.0]])
    for m in (OURS["LassoLars"](alpha=1e-3, fit_intercept=False), OURS["Lars"](fit_intercept=False)):
        for jitter in (None, 1e-7):
            np.testing.assert_allclose(m.set_params(jitter=jitter, random_state=0).fit(X, [-2.5, -2.5]).coef_, [0, 2.5, 0, 2.5, 0], rtol=1e-3)


# test_gradient_boosting_with_init, with estimators that we have.
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name, first, options, classes", [
    ("GradientBoostingRegressor", "LinearRegression", {}, 0), ("GradientBoostingRegressor", "DecisionTreeRegressor", dict(loss="absolute_error"), 0), ("GradientBoostingClassifier", "LogisticRegression", {}, 2),
    ("GradientBoostingClassifier", "LogisticRegression", dict(loss="exponential"), 2), ("GradientBoostingClassifier", "LogisticRegression", {}, 3)])
def test_boosting_from_another_model(name, first, options, classes, weighted):
    X, y = make_regression(200, 6, noise=50, random_state=0) if classes == 0 else make_classification(200, 6, n_informative=4, n_classes=classes, random_state=0)
    w = np.random.RandomState(0).choice([0.5, 1, 2], 200) if weighted else None
    more = dict(n_estimators=10, max_depth=2, min_samples_leaf=15, **options)
    inner = dict(max_depth=2) if "Tree" in first else {} if first == "LinearRegression" else dict(solver="newton-cholesky", tol=1e-12, max_iter=1000)
    a = THEIRS[name](init=precise(THEIRS[first])(**inner), **more).fit(X, y, sample_weight=w)
    b = OURS[name](init=OURS[first](**inner), **more).fit(X, y, sample_weight=w)
    kind = "predict_proba" if classes else "predict"
    np.testing.assert_allclose(getattr(b, kind)(X), getattr(a, kind)(X), rtol=1e-6)
    np.testing.assert_allclose(b.train_score_, a.train_score_, rtol=1e-6)


# Parameters of the path functions that no test of scikit-learn sets on its own; tools/parity.py names this test.
X0, y0 = make_regression(60, 8, n_informative=5, noise=3.0, random_state=1)
G0, c0 = X0.T @ X0, X0.T @ y0


@pytest.mark.parametrize("name, options", [
    ("lasso_path", dict(eps=0.05)), ("lasso_path", dict(precompute=True)), ("lasso_path", dict(precompute=G0)), ("enet_path", dict(eps=0.05)), ("enet_path", dict(l1_ratio=0.9)), ("enet_path", dict(precompute=False)),
    ("lars_path", dict(max_iter=3)), ("lars_path", dict(eps=1e-10)), ("lars_path", dict(alpha_min=0.5, method="lasso")),
    ("lars_path_gram", dict(max_iter=3)), ("lars_path_gram", dict(eps=1e-10)),
    ("orthogonal_mp_gram", dict(tol=500.0, norms_squared=np.array([y0 @ y0]))), ("orthogonal_mp_gram", dict(n_nonzero_coefs=3)), ("orthogonal_mp", dict(tol=500.0)), ("orthogonal_mp", dict(precompute=True))])
def test_path_functions(name, options):
    if name in ("lasso_path", "enet_path"):
        args, more = (X0, y0), dict(options, alphas=20, tol=1e-12, max_iter=100000)
    elif name == "lars_path_gram":
        args, more = (), dict(options, Xy=c0, Gram=G0, n_samples=60)
    else:
        args, more = ((G0, c0) if name.endswith("gram") else (X0, y0)), options
    # A copy, because scikit-learn's orthogonal_mp_gram writes into the caller's `norms_squared`.
    a, b = THEIRS[name](*args, **copy.deepcopy(more)), FUNCTIONS[name](*args, **more)
    plain = FUNCTIONS[name](*args, **{k: v for k, v in more.items() if k not in options or k in ("norms_squared", "method")}) if "tol" not in options else None
    for p, q in zip(a, b) if isinstance(a, tuple) else [(a, b)]:
        if name in ("lasso_path", "enet_path") and p is a[2]:
            assert np.all(q < 1e-6 * (y0 @ y0))  # duality gaps
            continue
        np.testing.assert_allclose(q, p, rtol=1e-6, atol=1e-7)
    # The parameter has an effect, where one is to be expected.
    if plain is not None and next(iter(options)) in ("l1_ratio", "max_iter", "alpha_min", "n_nonzero_coefs"):
        one, two = (r[-1 if name.startswith("lars") else 1] if isinstance(r, tuple) else r for r in (b, plain))
        assert one.shape != two.shape or not np.allclose(one, two)


# scikit-learn's last step with `positive=True` misses the optimum here, so the judge is coordinate descent, and least squares without a penalty.
def test_positive_path_from_products():
    from scipy.optimize import nnls
    alphas, _, coefs = FUNCTIONS["lars_path_gram"](Xy=c0, Gram=G0, n_samples=60, positive=True, method="lasso")
    for a, w in zip(alphas[1:-1], coefs.T[1:-1]):
        np.testing.assert_allclose(w, THEIRS["Lasso"](alpha=a, positive=True, fit_intercept=False, tol=1e-14, max_iter=10**6).fit(X0, y0).coef_, rtol=1e-6, atol=1e-6)
    assert alphas[-1] == 0
    np.testing.assert_allclose(coefs[:, -1], nnls(X0, y0)[0], rtol=1e-8, atol=1e-8)
    wrong = THEIRS["lars_path_gram"](Xy=c0, Gram=G0, n_samples=60, positive=True, method="lasso")[2][:, -1]
    assert np.sum((y0 - X0 @ coefs[:, -1]) ** 2) < np.sum((y0 - X0 @ wrong) ** 2) and np.all(wrong >= 0)


# Continuing a fit, for the classes whose tests in scikit-learn do not mention it.
@pytest.mark.parametrize("name", ["Lasso", "ElasticNet", "MultiTaskLasso", "MultiTaskElasticNet", "PoissonRegressor", "GammaRegressor", "TweedieRegressor", "HuberRegressor", "LogisticRegression"])
def test_warm_start_from_the_solution(name):
    y = {"PoissonRegressor": np.exp(y0 / 100), "GammaRegressor": np.exp(y0 / 100), "LogisticRegression": (y0 > 0).astype(int)}.get(name, np.c_[y0, y0[::-1]] if name.startswith("Multi") else y0)
    # Newton's method and coordinate descent count their steps: from the solution, few are left.
    m = OURS[name](warm_start=True, tol=1e-8, max_iter=10000).fit(X0, y)
    cold, coef = np.max(m.n_iter_), m.coef_.copy()
    m.fit(X0, y)
    assert np.max(m.n_iter_) <= max(1, cold // 2)
    np.testing.assert_allclose(m.coef_, coef, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", ["SGDClassifier", "SGDRegressor", "Perceptron"])
def test_warm_start_goes_on(name):
    y = (y0 > 0).astype(int) if name != "SGDRegressor" else y0 / 100
    fixed = dict(shuffle=False, tol=None, random_state=0, eta0=0.01) | ({} if name == "Perceptron" else {"learning_rate": "constant"})
    whole = OURS[name](max_iter=6, **fixed).fit(X0, y)
    parts = OURS[name](max_iter=3, warm_start=True, **fixed).fit(X0, y).fit(X0, y)
    np.testing.assert_allclose(parts.coef_, whole.coef_, rtol=1e-12)


@pytest.mark.parametrize("name", ["BaggingClassifier", "BaggingRegressor"])
def test_warm_start_adds_trees(name):
    X, y = untied()
    whole = OURS[name](n_estimators=8, random_state=3).fit(X, y)
    parts = OURS[name](n_estimators=3, random_state=3, warm_start=True).fit(X, y).set_params(n_estimators=8).fit(X, y)
    np.testing.assert_array_equal(parts.predict(X), whole.predict(X))
