"""Trees as text and drawings. The rules come from Blood; the drawings are scikit-learn's, made from the arrays of `tree_`."""

from __future__ import annotations

import functools
import inspect
from numbers import Integral

from .._sk import OWN, Interval, check_is_fitted, validate_params
from ._tree import BaseDecisionTree

__all__ = ["export_graphviz", "export_text", "plot_tree"]


@validate_params(
    {
        "decision_tree": [BaseDecisionTree],
        "feature_names": ["array-like", None],
        "class_names": ["array-like", None],
        "max_depth": [Interval(Integral, 0, None, closed="left"), None],
        "spacing": [Interval(Integral, 1, None, closed="left"), None],
        "decimals": [Interval(Integral, 0, None, closed="left"), None],
        "show_weights": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def export_text(decision_tree, *, feature_names=None, class_names=None, max_depth=10, spacing=3, decimals=2, show_weights=False) -> str:
    """The rules of a tree as indented text."""
    check_is_fitted(decision_tree)
    if class_names is None:
        class_names = getattr(decision_tree, "classes_", [])
    features = [] if feature_names is None else [str(n) for n in feature_names]
    classes = [str(n) for n in class_names] if decision_tree.n_outputs_ == 1 else []
    return decision_tree._model.rules(features, classes, max_depth, spacing, decimals, show_weights)


if OWN:
    from .._own.learn import export_graphviz, plot_tree
else:
    from sklearn.tree import export_graphviz
    from sklearn.tree import plot_tree as _theirs

    @functools.wraps(_theirs)
    def plot_tree(decision_tree, **options):
        # Without scikit-learn's decorator, which asks for its own classes.
        return inspect.unwrap(_theirs)(decision_tree, **options)
