"""Training runs and cross-validation."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from . import _params
from ._np import np
from ._booster import Booster, ModelFile, Params
from ._data import Dataset
from .callback import EarlyStopping, EvaluationMonitor, TrainingCallback


def train(params: Params | None, dtrain: Dataset, num_boost_round: int = 10, *, evals: Iterable[tuple[Dataset, str]] | None = (),
          obj: Callable | None = None, custom_metric: Callable | None = None, maximize: bool | None = None,
          early_stopping_rounds: int | None = None, evals_result: dict | None = None, verbose_eval: bool | int | None = True,
          xgb_model: Booster | ModelFile | None = None, callbacks: Sequence[TrainingCallback] | None = ()) -> Booster:
    """Trains a model.

    params: XGBoost's and CatBoost's names, as a dictionary or a list of pairs. An unknown name is an error.
    evals: pairs of a Dataset and its name, to be scored after every round. `evals_result`, a dictionary, receives the scores.
    obj: your own objective, a function of the margins and the Dataset that returns gradients and hessians.
    custom_metric: a function of the predictions (margins if there is an `obj`) and the Dataset that returns a name and a value.
    early_stopping_rounds: stop when the last metric of the last evaluation set has not improved for that many rounds. The result
        has all rounds; its `best_iteration` tells the best one. See `orge.callback.EarlyStopping` for more choices.
    xgb_model: a model to continue, as a Booster, a path or bytes.
    """
    if not isinstance(dtrain, Dataset):
        raise TypeError(f"train needs an orge.Dataset, not {type(dtrain).__name__}")
    evals = list(evals or ())
    names = [name for _, name in evals]
    if len(set(names)) != len(names):
        raise ValueError("the names of the evaluation sets must differ")
    callbacks = _callbacks(callbacks, early_stopping_rounds, maximize, verbose_eval if evals else False)
    booster = Booster(params, xgb_model.save_raw("orge") if isinstance(xgb_model, Booster) else xgb_model)
    keep_best = any(isinstance(c, EarlyStopping) and c.save_best for c in callbacks)
    booster._start_training(dtrain, [d for d, _ in evals], num_boost_round, keep_best, obj is not None)

    def score():
        return _score(booster, evals, custom_metric, obj is not None)

    log = {} if evals_result is None else evals_result
    log.clear()
    booster = _run(booster, num_boost_round, callbacks, log, lambda: booster.update(dtrain, obj), score)
    booster._stop_training()
    return booster


def _callbacks(given, rounds, maximize, verbose, show_stdv=False):
    out = list(given or ())
    if verbose:
        out.insert(0, EvaluationMonitor(1 if verbose is True else verbose, show_stdv))
    if rounds:
        out.append(EarlyStopping(rounds=rounds, maximize=maximize))
    return out


def _run(model, rounds, callbacks, log, update, score):
    for c in callbacks:
        model = c.before_training(model)
    for epoch in range(rounds):
        if any([c.before_iteration(model, epoch, log) for c in callbacks]):
            break
        update()
        for data, metric, value in score():
            log.setdefault(data, {}).setdefault(metric, []).append(value)
        if any([c.after_iteration(model, epoch, log) for c in callbacks]):
            break
    for c in callbacks:
        model = c.after_training(model)
    return model


def _score(booster, evals, custom_metric, margin):
    """Data, metric and value for all evaluation sets after a round."""
    training, out = booster._training, []
    for data, name in evals:
        out += [(name, metric, value) for metric, value in zip(training.metrics, training.scores(data))]
        if custom_metric is not None:
            result = custom_metric(training.predictions(data, margin), data)
            out += [(name, metric, float(value)) for metric, value in (result if isinstance(result, list) else [result])]
    return out


def train_folds(params: Params | None, dtrain: Dataset, num_boost_round: int = 1000, *, nfold: int = 5, stratified: bool = False, folds: Any = None,
                obj: Callable | None = None, custom_metric: Callable | None = None, maximize: bool | None = None, early_stopping_rounds: int | None = 50,
                evals_result: dict | None = None, verbose_eval: bool | int | None = False, seed: int = 0, shuffle: bool = True) -> Booster:
    """Trains a model per fold, each on the rows of the other folds, and returns one model that predicts the mean of their margins.

    Every model stops early on its own fold and keeps its rounds up to the best one. So all rows are used for training, and no data has to be set
    aside. The result is an ordinary model with the trees of all folds, and predicts as slowly as that many trees do. Its round `i` has the
    trees of round `i` of every fold. `best_score` is the mean of the folds' best scores; there is no `best_iteration`.

    nfold, stratified, folds, seed, shuffle: the folds, as in `orge.cv`; `folds` may be any pairs of rows for training and for early stopping.
    early_stopping_rounds: None trains all rounds in every fold.
    evals_result: a dictionary that receives the scores of every round: `{"fold 0": {"rmse": [...]}, ...}`.
    The rest is as in `orge.train`. Not for `max_categories` and `booster="gblinear"`.
    """
    given = _params.pairs(params)
    for name, wrong in (("max_categories", lambda v: str(v) != "0"), ("booster", lambda v: v == "gblinear")):
        if any(k == name and wrong(v) for k, v in given):
            raise ValueError(f"train_folds does not work with {name}: such models cannot be averaged")
    cut = dtrain.slice if dtrain.group is None else dtrain.slice_groups
    log = {} if evals_result is None else evals_result
    log.clear()
    boosters = []
    for k, (rows, rest) in enumerate(_folds(dtrain, nfold, stratified, folds, seed, shuffle)):
        name, scores = f"fold {k}", {}
        stop = [EarlyStopping(rounds=early_stopping_rounds, maximize=maximize, save_best=True)] if early_stopping_rounds else []
        boosters.append(train(given, cut(rows), num_boost_round, evals=[(cut(rest), name)], obj=obj, custom_metric=custom_metric, callbacks=stop,
                              evals_result=scores, verbose_eval=verbose_eval))
        log.update(scores)
    out = Booster._average(given, boosters)
    if early_stopping_rounds and num_boost_round:
        out.set_attr(best_score=float(np.mean(np.array([b.best_score for b in boosters]))))
    return out


class _Folds:
    """What callbacks see as the model during cross-validation."""

    def __init__(self, boosters):
        self.boosters, self.attributes = boosters, {}

    def set_param(self, params, value=None):
        for b in self.boosters:
            b.set_param(params, value)

    def set_attr(self, **values):
        self.attributes.update(values)

    def attr(self, key):
        return self.attributes.get(key)

    def num_boosted_rounds(self):
        return self.boosters[0].num_boosted_rounds()

    @property
    def best_iteration(self):
        return self.attributes["best_iteration"]

    def __getitem__(self, rounds):
        return self


def cv(params: Params | None, dtrain: Dataset, num_boost_round: int = 10, *, nfold: int = 3, stratified: bool = False, folds: Any = None,
       metrics: str | Sequence[str] = (), obj: Callable | None = None, custom_metric: Callable | None = None, maximize: bool | None = None,
       early_stopping_rounds: int | None = None, as_pandas: bool = True, verbose_eval: bool | int | None = None, show_stdv: bool = True,
       seed: int = 0, callbacks: Sequence[TrainingCallback] | None = (), shuffle: bool = True) -> Any:
    """Cross-validation: trains a model per fold and gives the mean and the standard deviation of each score by round, as a pandas
    data frame or, without pandas or `as_pandas`, a dictionary of lists.

    The folds are those of XGBoost's `cv`. With query groups they consist of whole groups. `folds` takes your own: a scikit-learn
    splitter, or a list of pairs of row numbers (group numbers with query groups) for training and test. With early stopping, the
    result ends at the best round.
    """
    given = _params.pairs(params)
    if metrics:
        given = [p for p in given if p[0] != "eval_metric"] + [("eval_metric", [metrics] if isinstance(metrics, str) else list(metrics))]
    cut = dtrain.slice if dtrain.group is None else dtrain.slice_groups
    parts = [(cut(a), cut(b)) for a, b in _folds(dtrain, nfold, stratified, folds, seed, shuffle)]
    boosters = [Booster(given) for _ in parts]
    for booster, own in zip(boosters, parts):
        booster._start_training(own[0], own, num_boost_round, own_objective=obj is not None)

    def update():
        for booster, own in zip(boosters, parts):
            booster.update(own[0], obj)

    def score():
        each = [_score(b, [(own[0], "train"), (own[1], "test")], custom_metric, obj is not None) for b, own in zip(boosters, parts)]
        values = np.array([[value for _, _, value in scores] for scores in each])
        return [(data, metric, (float(np.mean(v)), float(np.std(v)))) for (data, metric, _), v in zip(each[0], values.T)]

    log: dict = {}
    callbacks = _callbacks(callbacks, early_stopping_rounds, maximize, verbose_eval, show_stdv)
    model = _run(_Folds(boosters), num_boost_round, callbacks, log, update, score)
    end = model.attributes["best_iteration"] + 1 if "best_iteration" in model.attributes else None
    out = {}
    for data, scores in log.items():
        for metric, values in scores.items():
            out[f"{data}-{metric}-mean"] = [v[0] for v in values[:end]]
            out[f"{data}-{metric}-std"] = [v[1] for v in values[:end]]
    if as_pandas:
        try:
            import pandas
        except ImportError:
            return out
        return pandas.DataFrame(out)
    return out


def _folds(data, nfold, stratified, folds, seed, shuffle):
    """Pairs of row numbers, or of group numbers if there are query groups."""
    count = data.num_row() if data.group is None else len(data.group)
    if folds is not None:
        return list(folds.split(np.zeros((count, 1)), data.label if data.group is None else None) if hasattr(folds, "split") else folds)
    if not 2 <= nfold <= count:
        raise ValueError(f"nfold must be from 2 to {count}, the number of {'rows' if data.group is None else 'groups'}")
    if stratified:
        if data.group is not None:
            raise ValueError("folds of query groups cannot be stratified")
        return _stratified(data.label.tolist(), nfold, np.random.RandomState(seed) if shuffle else None)
    order = np.random.RandomState(seed).permutation(count) if shuffle else np.arange(count)
    tests = np.array_split(order, nfold)
    return [(np.concatenate(tests[:k] + tests[k + 1 :]), tests[k]) for k in range(nfold)]


def _stratified(labels, nfold, random):
    """Folds with the same share of each class: those of scikit-learn's StratifiedKFold."""
    classes = {c: k for k, c in enumerate(dict.fromkeys(labels))}  # by their first rows
    if any(c != int(c) for c in classes):
        raise ValueError("stratified folds need labels that are classes, not continuous values")
    codes = [classes[c] for c in labels]
    rows = [codes.count(k) for k in range(len(classes))]
    if nfold > max(rows):
        raise ValueError(f"nfold={nfold} cannot be greater than the number of members in each class.")
    if nfold > min(rows):
        warnings.warn(f"The least populated class has only {min(rows)} members, which is less than nfold={nfold}.", UserWarning, stacklevel=4)
    # How many rows of each class every fold gets, if the sorted classes are dealt out one after the other.
    dealt = sorted(codes)
    waiting = []
    for k in range(len(classes)):
        own = np.array([f for f in range(nfold) for _ in range(dealt[f::nfold].count(k))], np.int64)
        if random is not None:
            random.shuffle(own)
        waiting.append(iter(own.tolist()))
    folds = np.array([next(waiting[k]) for k in codes], np.int64)
    return [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in range(nfold)]
