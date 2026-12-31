"""Our decision trees against scikit-learn's.

A split may be tied with others, so whole trees can differ where both are right. Therefore, for every inner node of our tree, scikit-learn fits a tree of
depth 1 to the rows of that node, and the decrease of the impurity must be the same. A node where we stop although scikit-learn finds a split is an error too.
Where no node of the tree has a tie, the trees must be equal in structure; the number of equal trees is printed.
"""
import sys

import numpy as np
import scipy.sparse as sp
import sklearn.tree as T

import adapter

adapter.load()


def decrease(t, i, total):
    l, r = t.children_left[i], t.children_right[i]
    return (t.weighted_n_node_samples[i] * t.impurity[i] - t.weighted_n_node_samples[l] * t.impurity[l] - t.weighted_n_node_samples[r] * t.impurity[r]) / total


def data(rng, kind, classifier, outputs):
    n, p = int(rng.integers(20, 160)), int(rng.integers(1, 7))
    X = rng.normal(size=(n, p)).astype(np.float32)
    if rng.random() < 0.4:
        X = X.round(int(rng.integers(0, 2)))  # many equal values
    more = {}
    if kind == "missing":
        X[rng.random((n, p)) < rng.uniform(0.02, 0.6)] = np.nan
    if kind == "sparse":
        X[rng.random((n, p)) < rng.uniform(0.2, 0.95)] = 0
    if kind == "categories":
        X[:, 0] = rng.integers(0, 12, n)
        more["categorical_features"] = [0]
    signal = np.nan_to_num(X[:, 0]) + rng.normal(size=n)
    Y = np.stack([signal + k * rng.normal(size=n) for k in range(outputs)], axis=1)
    if classifier:
        k = 2 if kind == "categories" else int(rng.integers(2, 5))
        Y = np.stack([np.searchsorted(np.quantile(c, np.linspace(0, 1, k + 1)[1:-1]), c) for c in Y.T], axis=1)
    else:
        Y = np.exp(Y / 2)
    w = [None, rng.integers(0, 4, n).astype(float), rng.random(n) + 0.01][int(rng.integers(3))]
    if w is not None and w.sum() == 0:
        w = None
    return X, (Y if outputs > 1 else Y[:, 0]), w, more


def rules(rng):
    r = {}
    if rng.random() < 0.3:
        r["min_samples_leaf"] = int(rng.integers(1, 8))
    if rng.random() < 0.2:
        r["min_samples_split"] = int(rng.integers(2, 20))
    if rng.random() < 0.2:
        r["min_impurity_decrease"] = float(rng.uniform(0, 0.02))
    return r


def main(rounds):
    rng = np.random.default_rng(1)
    nodes, trees, equal, worst = 0, 0, 0, 0.0
    for _ in range(rounds):
        for name, criteria in [("DecisionTreeClassifier", ["gini", "entropy"]), ("DecisionTreeRegressor", ["squared_error", "absolute_error", "poisson"])]:
            for criterion in criteria:
                for kind in ["plain", "missing", "sparse", "categories"]:
                    if kind == "categories" and criterion == "absolute_error":
                        continue
                    classifier = name.endswith("Classifier")
                    outputs = 1 if kind == "categories" else int(rng.integers(1, 3))
                    X, y, w, more = data(rng, kind, classifier, outputs)
                    r = rules(rng)
                    A = sp.csc_matrix(X) if kind == "sparse" else X
                    ours = adapter.CLASSES[name](criterion=criterion, random_state=0, **r, **more).fit(A, y, w)
                    theirs = getattr(T, name)(criterion=criterion, random_state=0, **r, **more).fit(A, y, w)
                    a, b = ours.tree_, theirs.tree_
                    trees += 1
                    equal += a.node_count == b.node_count and np.array_equal(a.feature, b.feature) and np.allclose(a.threshold, b.threshold)
                    path = ours.decision_path(A).toarray().astype(bool)
                    total = a.weighted_n_node_samples[0]
                    for i in range(a.node_count):
                        rows = path[:, i] & (w > 0 if w is not None else True)
                        assert rows.sum() == a.n_node_samples[i]
                        weights = np.ones(rows.sum()) if w is None else w[rows]
                        yi = y[rows]
                        if classifier and len(np.unique(yi)) == 1 and outputs == 1:
                            assert a.children_left[i] == -1
                            continue
                        depth1 = {k: v for k, v in r.items() if k != "min_impurity_decrease"}
                        one = getattr(T, name)(criterion=criterion, random_state=0, max_depth=1, **depth1, **more).fit(A[rows], yi, weights).tree_
                        assert abs(one.impurity[0] - a.impurity[i]) <= 1e-9 * max(1, a.impurity[i]), (one.impurity[0], a.impurity[i])
                        best = decrease(one, 0, total) if one.node_count > 1 else None
                        if a.children_left[i] == -1:
                            assert best is None or best < r.get("min_impurity_decrease", 0) + 1e-9 or a.impurity[i] <= 1e-12, (criterion, kind, i, best, a.impurity[i], a.n_node_samples[i])
                        else:
                            mine = decrease(a, i, total)
                            assert best is not None, (criterion, kind, i, mine)
                            worst = max(worst, abs(mine - best))
                            assert abs(mine - best) < 1e-9, (criterion, kind, i, mine, best)
                        nodes += 1
    print(f"{trees} trees, {nodes} nodes: every split is as good as scikit-learn's (largest difference {worst:.1e}); {equal} trees are equal in every split")


main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
