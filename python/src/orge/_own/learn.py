"""Stands in for scikit-learn where it is not installed: the base classes and the checks of input and parameters that this package uses, under
scikit-learn's names. Where it is installed, its own are used, so that our estimators work in its pipelines and searches.

Left out is what only means something together with scikit-learn: metadata routing, drawings, HTML.
"""

import copy
import functools
import inspect
import math
import numbers
import re
import warnings
from types import SimpleNamespace

from .. import _table
from .._np import PLAIN, np, sp

# ---- exceptions ----


class NotFittedError(ValueError, AttributeError):
    """An estimator is asked before `fit`."""


class ConvergenceWarning(UserWarning):
    """An iteration ended before its goal."""


class DataConversionWarning(UserWarning):
    """The data had to be changed to fit."""


class LinAlgWarning(RuntimeWarning):
    """A matrix is so ill-conditioned that the result may be inexact."""


class InvalidParameterError(ValueError, TypeError):
    """A parameter has a value or a type that it must not have."""


class Bunch(dict):
    """A dictionary whose entries are attributes too."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


# ---- parameters ----


class _Rule:
    hidden = False

    def __init__(self, text, holds):
        self.text, self.holds = text, holds

    def __str__(self):
        return self.text


class RealNotInt(numbers.Real):
    """Real numbers that are not integers, for `Interval`."""


def Interval(kind, left, right, *, closed):
    low = (lambda v: True) if left is None else (lambda v: v >= left) if closed in ("left", "both") else (lambda v: v > left)
    high = (lambda v: True) if right is None else (lambda v: v <= right) if closed in ("right", "both") else (lambda v: v < right)
    text = f"{'[' if closed in ('left', 'both') else '('}{'-inf' if left is None else left}, {'inf' if right is None else right}{']' if closed in ('right', 'both') else ')'}"

    def holds(v):
        own = isinstance(v, numbers.Real) and not isinstance(v, numbers.Integral) if kind is RealNotInt else isinstance(v, kind)
        return own and v == v and low(v) and high(v)

    return _Rule(f"{'an int' if kind is numbers.Integral else 'a float'} in the range {text}", holds)


def Options(kind, options, *, deprecated=None):
    names = ", ".join(sorted(map(repr, options)))
    return _Rule(f"a {kind.__name__} among {{{names}}}", lambda v: isinstance(v, kind) and v in options)


def StrOptions(options, *, deprecated=None):
    return Options(str, options)


def HasMethods(methods):
    methods = [methods] if isinstance(methods, str) else list(methods)
    return _Rule(f"an object implementing {' and '.join(map(repr, methods))}", lambda v: all(callable(getattr(v, m, None)) for m in methods))


def Hidden(rule):
    out = _rule(rule)
    out = _Rule(out.text, out.holds)
    out.hidden = True
    return out


def _is_bool(v):
    return isinstance(v, (bool, np.bool_))


def _array_like(v):
    return hasattr(v, "__len__") and not isinstance(v, (str, bytes, dict)) or hasattr(v, "shape") or hasattr(v, "__array__")


def _folds(v):
    return isinstance(v, numbers.Integral) and v >= 2 and not _is_bool(v) or hasattr(v, "split") and hasattr(v, "get_n_splits") or hasattr(v, "__iter__") and not isinstance(v, str) or v is None


_NAMED = {
    "array-like": _Rule("an array-like", _array_like),
    "sparse matrix": _Rule("a sparse matrix", sp.issparse),
    "boolean": _Rule("a bool", _is_bool),
    "verbose": _Rule("an int in the range [0, inf) or a bool", lambda v: _is_bool(v) or isinstance(v, numbers.Integral) and v >= 0),
    "random_state": _Rule(
        "an int in the range [0, 4294967295], an instance of 'numpy.random.mtrand.RandomState' or None",
        lambda v: v is None or isinstance(v, np.random.RandomState) or isinstance(v, numbers.Integral) and 0 <= v < 1 << 32,
    ),
    "cv_object": _Rule("an int in the range [2, inf), an object with `split` and `get_n_splits`, an iterable or None", _folds),
    "nan": _Rule("nan", lambda v: isinstance(v, float) and v != v),
}


def _rule(r):
    if isinstance(r, _Rule):
        return r
    if isinstance(r, str):
        return _NAMED[r]
    if r is None:
        return _Rule("None", lambda v: v is None)
    if r is callable:
        return _Rule("a callable", callable)
    if isinstance(r, type):
        return _Rule(f"an instance of {r.__name__!r}", lambda v: isinstance(v, r))
    raise ValueError(f"unknown rule: {r}")


def validate_parameter_constraints(rules, params, owner):
    for name, value in params.items():
        if name not in rules or rules[name] == "no_validation":
            continue
        own = [_rule(r) for r in rules[name]]
        if any(r.holds(value) for r in own):
            continue
        shown = [str(r) for r in own if not r.hidden]
        text = shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} or {shown[-1]}"
        raise InvalidParameterError(f"The {name!r} parameter of {owner} must be {text}. Got {value!r} instead.")


def validate_params(rules, *, prefer_skip_nested_validation=True):
    def decorate(f):
        signature = inspect.signature(f)

        @functools.wraps(f)
        def checked(*args, **kwargs):
            given = signature.bind(*args, **kwargs)
            given.apply_defaults()
            validate_parameter_constraints(rules, {k: v for k, v in given.arguments.items() if signature.parameters[k].kind is not inspect.Parameter.VAR_KEYWORD}, f.__qualname__)
            try:
                return f(*args, **kwargs)
            except InvalidParameterError as e:
                raise InvalidParameterError(re.sub(r"parameter of \w+ must be", f"parameter of {f.__qualname__} must be", str(e))) from None

        return checked

    return decorate


def check_scalar(x, name, target_type, *, min_val=None, max_val=None, include_boundaries="both"):
    if not isinstance(x, target_type):
        raise TypeError(f"{name} must be an instance of {getattr(target_type, '__name__', target_type)}, not {type(x).__name__}.")
    if min_val is not None and (x < min_val or x == min_val and include_boundaries in ("right", "neither")):
        raise ValueError(f"{name} == {x}, must be {'>' if include_boundaries in ('right', 'neither') else '>='} {min_val}.")
    if max_val is not None and (x > max_val or x == max_val and include_boundaries in ("left", "neither")):
        raise ValueError(f"{name} == {x}, must be {'<' if include_boundaries in ('left', 'neither') else '<='} {max_val}.")
    return x


# ---- estimators ----


def _tags():
    return SimpleNamespace(
        estimator_type=None,
        target_tags=SimpleNamespace(required=False, one_d_labels=False, two_d_labels=False, positive_only=False, multi_output=False, single_output=True),
        transformer_tags=None, classifier_tags=None, regressor_tags=None, array_api_support=False, no_validation=False, non_deterministic=False, requires_fit=True,
        input_tags=SimpleNamespace(one_d_array=False, two_d_array=True, three_d_array=False, sparse=False, categorical=False, string=False, dict=False, positive_only=False,
                                   allow_nan=False, pairwise=False),
    )


class BaseEstimator:
    """Parameters by name: `get_params`, `set_params` and a short `repr`."""

    @classmethod
    def _get_param_names(cls):
        if cls.__init__ is object.__init__:
            return []
        parameters = inspect.signature(cls.__init__).parameters.values()
        return sorted(p.name for p in parameters if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL))

    def get_params(self, deep=True):
        """The parameters of this estimator, with `deep` also those of estimators inside, as `outer__inner`."""
        out = {}
        for name in self._get_param_names():
            value = getattr(self, name)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                out.update((f"{name}__{k}", v) for k, v in value.get_params().items())
            out[name] = value
        return out

    def set_params(self, **params):
        """Changes parameters; `outer__inner` reaches into an estimator inside."""
        known, inside = self.get_params(), {}
        for name, value in params.items():
            own, _, rest = name.partition("__")
            if own not in known:
                raise ValueError(f"Invalid parameter {own!r} for estimator {self}. Valid parameters are: {self._get_param_names()!r}.")
            if rest:
                inside.setdefault(own, {})[rest] = value
            else:
                setattr(self, name, value)
                known[name] = value
        for name, own in inside.items():
            known[name].set_params(**own)
        return self

    def __repr__(self):
        usual = {k: p.default for k, p in inspect.signature(type(self).__init__).parameters.items()}
        changed = [f"{k}={v!r}" for k, v in self.get_params(deep=False).items() if k not in usual or repr(v) != repr(usual[k])]
        return f"{type(self).__name__}({', '.join(changed)})"

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __sklearn_tags__(self):
        return _tags()

    def _validate_params(self):
        validate_parameter_constraints(self._parameter_constraints, self.get_params(deep=False), type(self).__name__)


class ClassifierMixin:
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type, tags.target_tags.required = "classifier", True
        tags.classifier_tags = SimpleNamespace(poor_score=False, multi_class=True, multi_label=False)
        return tags

    def score(self, X, y, sample_weight=None):
        """The share of rows whose class is right."""
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)


class RegressorMixin:
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type, tags.target_tags.required = "regressor", True
        tags.regressor_tags = SimpleNamespace(poor_score=False)
        return tags

    def score(self, X, y, sample_weight=None):
        """R²: 1 for perfect predictions, 0 for no better than the mean."""
        return r2_score(y, self.predict(X), sample_weight=sample_weight)


class MetaEstimatorMixin:
    pass


def get_tags(estimator):
    return estimator.__sklearn_tags__()


def is_classifier(estimator) -> bool:
    return get_tags(estimator).estimator_type == "classifier"


def clone(estimator, *, safe=True):
    """A new estimator with the same parameters, not fitted."""
    if isinstance(estimator, (list, tuple, set, frozenset)):
        return type(estimator)(clone(e, safe=safe) for e in estimator)
    if not hasattr(estimator, "get_params") or isinstance(estimator, type):
        if not safe:
            return copy.deepcopy(estimator)
        raise TypeError(f"Cannot clone object {estimator!r} (type {type(estimator)}): it has no `get_params`")
    return type(estimator)(**{k: clone(v, safe=False) for k, v in estimator.get_params(deep=False).items()})


class available_if:
    """A method that exists only while `check(self)` holds."""

    def __init__(self, check):
        self.check = check

    def __call__(self, f):
        self.f, self.__doc__ = f, f.__doc__
        return self

    def __set_name__(self, _owner, name):
        self.name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self.f
        why = AttributeError(f"This {owner.__name__!r} has no attribute {self.name!r}")
        try:
            if not self.check(instance):
                raise why
        except AttributeError as e:
            raise why from (None if e is why else e)
        return self.f.__get__(instance, owner)


def check_is_fitted(estimator, *_, **__):
    if not (estimator.__sklearn_is_fitted__() if hasattr(estimator, "__sklearn_is_fitted__") else any(k.endswith("_") and not k.startswith("__") for k in vars(estimator))):
        raise NotFittedError(f"This {type(estimator).__name__} instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")


def has_fit_parameter(estimator, name) -> bool:
    return name in inspect.signature(estimator.fit).parameters


# ---- input ----


def _num_samples(x) -> int:
    if hasattr(x, "fit") and callable(x.fit):
        raise TypeError(f"Expected sequence or array-like, got estimator {x}")
    shape = getattr(x, "shape", None)
    if shape is not None:
        if not len(shape):
            raise TypeError(f"Input should have at least 1 dimension i.e. satisfy `len(x.shape) > 0`, got scalar {x!r} instead.")
        return int(shape[0])
    if not hasattr(x, "__len__"):
        raise TypeError(f"Expected sequence or array-like, got {type(x)}")
    return len(x)


def check_consistent_length(*arrays):
    sizes = [_num_samples(x) for x in arrays if x is not None]
    if len(set(sizes)) > 1:
        raise ValueError(f"Found input variables with inconsistent numbers of samples: {sizes}")


def _wrong(values, allow_nan):
    """What is wrong with some numbers, or None."""
    if values.dtype.kind != "f":
        return None
    if PLAIN:
        nans, infinite = np.not_finite(values)
    elif math.isfinite(float(values.sum())):  # Quick, and enough for clean data.
        return None
    else:
        nans, infinite = bool((values != values).any()), bool((abs(values) == math.inf).any())
    if infinite:
        return f"infinity or a value too large for dtype('{values.dtype}')" if not nans or allow_nan else "NaN"
    return "NaN" if nans and not allow_nan else None


def assert_all_finite(x, *, allow_nan=False, estimator_name=None, input_name=""):
    wrong = _wrong(x.data if sp.issparse(x) else np.asarray(x), allow_nan)
    if wrong:
        raise ValueError(f"{'Input ' + input_name if input_name else 'Input'} contains {wrong}." + (f"\n{estimator_name} does not accept missing values encoded as NaN." if wrong == "NaN" and estimator_name else ""))


def _matrix(x):
    """The values of a table or of anything that numpy, or our stand-in, reads."""
    names = _table.names_of(x)
    if names is None or type(x).__module__.partition(".")[0] == "pandas":
        return np.asarray(x)
    return np.column_stack([_table.plain_column(c) for c in _table._columns_of(x, names)]) if names else np.zeros((x.shape[0], 0))


def _typed(x, dtype):
    if isinstance(dtype, str) and dtype == "numeric":
        dtype = np.float64 if x.dtype.kind == "O" else None
        if x.dtype.kind in "US":
            raise ValueError("dtype='numeric' is not compatible with arrays of bytes/strings. Convert your data to numeric values explicitly instead.")
    elif isinstance(dtype, (list, tuple)):
        dtype = None if any(x.dtype == t for t in dtype) else dtype[0]
    if dtype is None or x.dtype == dtype:
        return x
    try:
        with np.errstate(over="ignore"):
            return x.astype(dtype)
    except TypeError as e:
        raise (TypeError if x.dtype.kind == "O" else ValueError)(str(e)) from None


def check_array(x, accept_sparse=False, *, accept_large_sparse=True, dtype="numeric", order=None, copy=False, ensure_all_finite=True, ensure_2d=True, allow_nd=False, ensure_min_samples=1,
                ensure_min_features=1, estimator=None, input_name="", **_):
    """The data as an array of a wanted type, or an error that says what is wrong with it."""
    owner = estimator if isinstance(estimator, str) or estimator is None else type(estimator).__name__
    context = f" by {owner}" if owner else ""
    if sp.issparse(x):
        if accept_sparse is False:
            raise TypeError(f"Sparse data was passed{' for ' + input_name if input_name else ''}, but dense data is required. Use '.toarray()' to convert to a dense numpy array.")
        formats = [accept_sparse] if isinstance(accept_sparse, str) else accept_sparse
        if formats is not True and x.format not in formats:
            x = x.asformat(formats[0])
        data = _typed(x.data, dtype)
        if data is not x.data:
            x = x.astype(data.dtype)
        shape = x.shape
    else:
        x = _matrix(x)
        if ensure_2d and x.ndim < 2:
            what = "scalar array" if x.ndim == 0 else "1D array"
            raise ValueError(f"Expected 2D array, got {what} instead:\narray={x}.\nReshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample.")
        if x.ndim > 2 and not allow_nd:
            raise ValueError(f"Found array with dim {x.ndim}, while dim <= 2 is required{context}.")
        x = _typed(x, dtype)
        shape = x.shape
    if ensure_all_finite is not True and ensure_all_finite is not False and ensure_all_finite != "allow-nan":
        raise ValueError("ensure_all_finite must be True, False or 'allow-nan'")
    if ensure_all_finite:
        assert_all_finite(x, allow_nan=ensure_all_finite == "allow-nan", estimator_name=owner, input_name=input_name)
    if ensure_min_samples and _num_samples(x) < ensure_min_samples:
        raise ValueError(f"Found array with {shape[0]} sample(s) (shape={shape}) while a minimum of {ensure_min_samples} is required{context}.")
    if ensure_min_features and len(shape) == 2 and shape[1] < ensure_min_features:
        raise ValueError(f"Found array with {shape[1]} feature(s) (shape={shape}) while a minimum of {ensure_min_features} is required{context}.")
    return x if sp.issparse(x) else np.ascontiguousarray(x) if order == "C" else x


def column_or_1d(y, *, warn=False, dtype=None, **_):
    y = np.asarray(y, dtype)
    if y.ndim == 1:
        return y
    if y.ndim == 2 and y.shape[1] == 1:
        if warn:
            warnings.warn("A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples,), for example using ravel().", DataConversionWarning, stacklevel=2)
        return y.reshape(-1)
    raise ValueError(f"y should be a 1d array, got an array of shape {y.shape} instead.")


def _check_y(y, multi_output=False, y_numeric=False, estimator=None):
    if y is None:
        raise ValueError(f"{'This estimator' if estimator is None else type(estimator).__name__} requires y to be passed, but the target y is None.")
    if multi_output:
        y = check_array(y, accept_sparse="csr", ensure_all_finite=True, ensure_2d=False, dtype=None, input_name="y", estimator=estimator)
    else:
        y = column_or_1d(_matrix(y), warn=True)
        assert_all_finite(y, input_name="y")
    return y.astype(np.float64) if y_numeric and y.dtype.kind == "O" else y


def _names(x):
    names = _table.names_of(x)
    if names is None or type(x).__module__.partition(".")[0] == "pandas" and not all(isinstance(c, str) for c in x.columns):
        return None
    return names


def _check_feature_names(estimator, x, *, reset):
    names = _names(x)
    if reset:
        if names is not None:
            estimator.feature_names_in_ = np.array(names, dtype=object)
        elif hasattr(estimator, "feature_names_in_"):
            del estimator.feature_names_in_
        return
    fitted = list(getattr(estimator, "feature_names_in_", ())) or None
    if names is None and fitted is None or fitted == names:
        return
    if fitted is None:
        warnings.warn(f"X has feature names, but {type(estimator).__name__} was fitted without feature names", stacklevel=2)
    elif names is None:
        warnings.warn(f"X does not have valid feature names, but {type(estimator).__name__} was fitted with feature names", stacklevel=2)
    else:
        new, lost = sorted(set(names) - set(fitted)), sorted(set(fitted) - set(names))
        more = "".join(f"{title}\n" + "".join(f"- {n}\n" for n in some[:5]) for title, some in (("Feature names unseen at fit time:", new), ("Feature names seen at fit time, yet now missing:", lost)) if some)
        raise ValueError("The feature names should match those that were passed during fit.\n" + (more or "Feature names must be in the same order as they were in fit.\n"))


def _check_n_features(estimator, x, *, reset):
    shape = getattr(x, "shape", None) or np.shape(x)
    if len(shape) < 2:
        return
    if reset:
        estimator.n_features_in_ = int(shape[1])
    elif hasattr(estimator, "n_features_in_") and shape[1] != estimator.n_features_in_:
        raise ValueError(f"X has {shape[1]} features, but {type(estimator).__name__} is expecting {estimator.n_features_in_} features as input.")


def validate_data(estimator, X, y="none", *, reset=True, validate_separately=False, skip_check_array=False, multi_output=False, y_numeric=False, **checks):
    """Checks X, and y if it is given, and sets or compares the number and the names of the features."""
    _check_feature_names(estimator, X, reset=reset)
    alone = isinstance(y, str) and y == "none"
    if y is None and estimator.__sklearn_tags__().target_tags.required:
        raise ValueError(f"This {type(estimator).__name__} estimator requires y to be passed, but the target y is None.")
    if not skip_check_array:
        if alone:
            X = check_array(X, input_name="X", estimator=estimator, **checks)
        elif validate_separately:
            for_x, for_y = validate_separately
            X, y = check_array(X, input_name="X", estimator=estimator, **for_x), check_array(y, input_name="y", estimator=estimator, **for_y)
        else:
            X = check_array(X, input_name="X", estimator=estimator, **checks)
            y = _check_y(y, multi_output, y_numeric, estimator)
            check_consistent_length(X, y)
    if skip_check_array or not sp.issparse(X) or len(X.shape) == 2:
        _check_n_features(estimator, X, reset=reset)
    return X if alone else (X, y)


def _check_sample_weight(sample_weight, X, *, dtype=None, ensure_non_negative=False, allow_all_zero_weights=True, **_):
    n = _num_samples(X)
    dtype = dtype if dtype is not None and any(dtype == t for t in (np.float32, np.float64)) else np.float64
    if sample_weight is None:
        return np.ones(n, dtype=dtype)
    if isinstance(sample_weight, numbers.Number):
        return np.full(n, sample_weight, dtype=dtype)
    out = check_array(sample_weight, ensure_2d=False, dtype=[np.float64, np.float32] if dtype is None else dtype, input_name="sample_weight")
    if out.ndim != 1:
        raise ValueError(f"Sample weights must be 1D array or scalar, got {out.ndim}D array.")
    if out.shape != (n,):
        raise ValueError(f"sample_weight.shape == {out.shape}, expected {(n,)}!")
    if ensure_non_negative and (out < 0).any():
        raise ValueError("Negative values in data passed to `sample_weight`")
    if not allow_all_zero_weights and not (out != 0).any():
        raise ValueError("Sample weights must contain at least one non-zero number.")
    return out


def check_classification_targets(y):
    y = np.asarray(y)
    if y.dtype.kind == "f" and not np.array_equal(y, np.floor(y)):
        raise ValueError("Unknown label type: continuous. Maybe you are trying to fit a classifier, which expects discrete classes on a regression target with continuous values.")
    if y.dtype.kind == "O" and not all(isinstance(v, str) for v in y.ravel().tolist()):
        raise ValueError("Unknown label type: unknown. Maybe you are trying to fit a classifier, which expects discrete classes on a regression target with continuous values.")


def _check_partial_fit_first_call(estimator, classes=None) -> bool:
    known = getattr(estimator, "classes_", None)
    if known is None and classes is None:
        raise ValueError("classes must be passed on the first call to partial_fit.")
    if classes is None:
        return False
    if known is not None:
        if not np.array_equal(known, np.unique(np.asarray(classes))):
            raise ValueError(f"`classes={classes!r}` is not the same as on last call to partial_fit, was: {known!r}")
        return False
    estimator.classes_ = np.unique(np.asarray(classes))
    return True


def _check_monotonic_cst(estimator, given=None):
    n = estimator.n_features_in_
    if given is None:
        return np.zeros(n, dtype=np.int8)
    if hasattr(given, "keys"):
        names = list(getattr(estimator, "feature_names_in_", ()))
        if not names:
            raise ValueError(f"{type(estimator).__name__} was not fitted on data with feature names. Pass monotonic_cst as an integer array instead.")
        lost = sorted(set(given) - set(names))
        if lost:
            raise ValueError(f"monotonic_cst contains {len(lost)} unexpected feature names: {lost[:5]}.")
        given = [given.get(name, 0) for name in names]
    signs = np.asarray(given)
    if signs.ndim != 1 or len(signs) != n:
        raise ValueError(f"monotonic_cst has shape {signs.shape} but the input data X has {n} features.")
    if not set(signs.tolist()) <= {-1, 0, 1}:
        raise ValueError("monotonic_cst must be an array-like of -1, 0 or 1.")
    return signs.astype(np.int8)


# ---- scores ----


def accuracy_score(y_true, y_pred, *, sample_weight=None) -> float:
    a, b = np.asarray(y_true), np.asarray(y_pred)
    check_consistent_length(a, b, sample_weight)
    a, b = (v.reshape(-1) if v.ndim == 2 and v.shape[1] == 1 else v for v in (a, b))
    right = a == b if a.ndim == 1 else (a == b).all(axis=1)
    if sample_weight is None:
        return float(right.mean())
    weight = np.asarray(sample_weight, np.float64)
    return float((right.astype(np.float64) * weight).sum() / weight.sum())


def r2_score(y_true, y_pred, *, sample_weight=None) -> float:
    a, b = (np.asarray(v, np.float64) for v in (y_true, y_pred))
    check_consistent_length(a, b, sample_weight)
    a, b = (v.reshape(-1, 1) if v.ndim == 1 else v for v in (a, b))
    weight = np.ones((len(a), 1)) if sample_weight is None else np.asarray(sample_weight, np.float64).reshape(-1, 1)
    mean = (a * weight).sum(axis=0) / float(weight.sum())
    lost, spread = (((a - b) * (a - b)) * weight).sum(axis=0).tolist(), (((a - mean) * (a - mean)) * weight).sum(axis=0).tolist()
    each = [1 - x / s if s else float(x == 0) for x, s in zip(lost, spread)]
    return math.fsum(each) / len(each)


def get_scorer_names():
    return []


def get_scorer(name):
    raise ValueError(f"{name!r} needs scikit-learn")


# ---- what only scikit-learn has ----


def _needs(what):
    def missing(*_, **__):
        raise ImportError(f"{what} needs scikit-learn: pip install scikit-learn")

    missing.__name__ = missing.__qualname__ = what
    return missing


MetadataRouter, MethodMapping, process_routing, check_cv = map(_needs, ("MetadataRouter", "MethodMapping", "process_routing", "check_cv"))
export_graphviz, plot_tree = _needs("export_graphviz"), _needs("plot_tree")


def _routing_enabled() -> bool:
    return False


def _raise_for_params(params, owner, method):
    if params:
        raise ValueError(f"Passing extra keyword arguments to {type(owner).__name__}.{method} needs scikit-learn's metadata routing: {sorted(params)}")


# ---- categories ----


class Codes:
    """Learns the categories of the marked columns. Missing values and categories that were not there become NaN."""

    def __init__(self, X, mask, dtype):
        self.mask, self.dtype = mask, dtype
        self.known = []
        for column, marked in zip(self._columns(X), mask.tolist()):
            if marked:
                there = {v for v in map(_table.label, self._values(column)) if not _missing(v)}
                try:
                    self.known.append({v: i for i, v in enumerate(sorted(there))})
                except TypeError:
                    raise TypeError(f"Encoders require their input argument must be uniformly strings or numbers. Got {sorted(t.__name__ for t in set(map(type, there)))}") from None
            else:
                self.known.append(None)
        self.first = self(X)
        # How many categories every column has; -1 for the others.
        self.counts = np.array([-1 if k is None else len(k) for k in self.known], dtype=np.intp)

    @staticmethod
    def _columns(X):
        names = _table.names_of(X)
        if names is not None:
            return _table._columns_of(X, names)
        X = np.asarray(X)
        return [X[:, i] for i in range(X.shape[1])]

    @staticmethod
    def _values(column):
        for name in ("tolist", "to_list", "to_pylist"):
            if hasattr(column, name):
                return getattr(column, name)()
        return list(column)

    def take_first(self):
        """The codes of the data that the categories come from, which are given away once."""
        out, self.first = self.first, None
        return out

    def __call__(self, X):
        out = []
        for column, known in zip(self._columns(X), self.known):
            if known is None:
                out.append(np.asarray([math.nan if _missing(v) else float(v) for v in self._values(column)], self.dtype))
            else:
                out.append(np.asarray([math.nan if _missing(v) else known.get(_table.label(v), math.nan) for v in self._values(column)], self.dtype))
        return np.column_stack(out)


def _missing(v) -> bool:
    return v is None or _table._is_na(v)


__all__ = [k for k in dir() if not k.startswith("__") and k not in ("copy", "functools", "inspect", "math", "numbers", "re", "warnings", "SimpleNamespace", "np", "sp")]
