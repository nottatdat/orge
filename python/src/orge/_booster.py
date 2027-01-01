"""Models: training step by step, prediction, files and inspection."""

from __future__ import annotations

import ctypes
import json
import math
import operator
import os
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from . import _params, _table
from ._np import np
from ._data import Dataset, is_path, of_file
from ._lib import F32, Handle, OrgeError, array, call, lib, message, read_bytes

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

Params = dict[str, Any] | list[tuple[str, Any]]
ModelFile = str | os.PathLike | bytes | bytearray

_FORMATS = {"ubj": 0, "json": 1, "orge": 2}
_VALUE, _MARGIN, _CONTRIBS, _APPROX_CONTRIBS, _INTERACTIONS, _LEAVES = range(6)


class Booster:
    """A model. `orge.train` makes one; `Booster(model_file=...)` loads one from a path or from bytes.

    `booster[a:b]` is a model of the rounds from a up to b.
    """

    def __init__(self, params: Params | None = None, model_file: ModelFile | None = None) -> None:
        self._params = _params.pairs(params)
        self._training = None  # While training, the state inside orge.
        self._changes: dict[str, str | None] = {}  # Attributes set during training, which the state inside orge does not know.
        self._set_model(None)
        if model_file is not None:
            self.load_model(model_file)

    # ---- The model inside orge ----

    def _set_model(self, handle):
        self._model, self._about, self._predictors = handle, None, {}

    def _handle(self):
        """The model, brought up to date if it is in training."""
        if self._model is None:
            if self._training is None:
                raise OrgeError("this booster has not been trained yet")
            self._set_model(self._training.model())
            for name, value in self._changes.items():
                self._store_attribute(name, value)
        return self._model

    @property
    def _info(self):
        if self._about is None:
            handle = self._handle()
            about = json.loads(read_bytes(lambda out, size: lib.orge_model_describe(handle.value, b"", 0, out, size)))
            labels = about["categories"]
            names = about["feature_names"] or None
            about["reader"] = _table.Categories(labels, names, about["statistics"], about["max_categories"]) if any(c is not None for c in labels) else None
            self._about = about
        return self._about

    # ---- Training ----

    def set_param(self, params: Params | str, value: Any = None) -> None:
        """Changes parameters: a dictionary, a list of pairs, or one name with its value. A run that is under way only changes its
        learning rate at once; for anything else it starts anew from the current model."""
        given = _params.pairs({params: value} if isinstance(params, str) else params)
        self._params += given
        if self._training is not None:
            if all(k in ("eta", "learning_rate") for k, _ in given):
                for _, rate in given:
                    self._training.set_learning_rate(rate)
            else:
                self._stop_training()

    def _start_training(self, data, watched=(), rounds=1000, best=False, own_objective=False):
        if self._training is None or self._training.data is not data:
            self._stop_training()
            params = self._params
            if own_objective and not any(k in ("base_score", "boost_from_average") for k, _ in params):
                # The best start is only known for the built-in objectives. As in XGBoost, others start at 0.5.
                params = [*params, ("boost_from_average", False)]
            self._training = Training(params, data, self._model, watched, rounds, best)
        return self._training

    def _stop_training(self):
        if self._training is not None:
            self._handle()
            self._training, self._changes = None, {}

    def update(self, dtrain: Dataset, fobj: Callable | None = None) -> None:
        """Trains one more round, with your own objective if `fobj` is given (see `orge.train`)."""
        training = self._start_training(dtrain, own_objective=fobj is not None)
        if fobj is not None:
            return self.boost(dtrain, *fobj(training.predictions(margin=True), dtrain))
        training.update()
        self._set_model(None)

    def boost(self, dtrain: Dataset, grad: ArrayLike, hess: ArrayLike) -> None:
        """Trains one more round with your own gradients: one per row, or rows x outputs."""
        training = self._start_training(dtrain, own_objective=True)
        pairs = np.stack([np.asarray(grad, F32).reshape(-1), np.asarray(hess, F32).reshape(-1)], axis=1)
        training.update(pairs)
        self._set_model(None)

    # ---- Prediction ----

    def predict(self, data: Any, *, output_margin: bool = False, pred_leaf: bool = False, pred_contribs: bool = False,
                approx_contribs: bool = False, pred_interactions: bool = False, iteration_range: tuple[int, int] = (0, 0),
                missing: float | None = math.nan, unseen_categories: str | None = None, nthread: int | None = None) -> np.ndarray:
        """Predicts every row of `data`: a Dataset, or directly an array or a table, which is faster, or the path of a file.

        The result has one value per row, or rows x outputs. `output_margin` leaves out the objective's transform, `pred_leaf` gives
        the leaf of each tree, `pred_contribs` the contribution of each feature (SHAP) and the bias as last column, `pred_interactions`
        those of pairs. `iteration_range=(a, b)` uses the rounds from a up to b; b = 0 means all. In a file with named columns, the features are
        found by their names. `unseen_categories` tells what a
        category is that the model does not know: "missing", a missing value, or "error". The default is "missing" for a model with
        `max_categories` and otherwise "error"; models with target statistics have a use for such categories.
        """
        kind = (_LEAVES if pred_leaf else _INTERACTIONS if pred_interactions else _APPROX_CONTRIBS if approx_contribs
                else _CONTRIBS if pred_contribs else _MARGIN if output_margin else _VALUE)
        threads = _params.threads(self._params) if nthread is None else max(0, nthread)
        about = self._info
        if is_path(data):
            if unseen_categories is not None or missing is not None and missing == missing:
                raise ValueError("missing and unseen_categories do not work with files")
            data = of_file(data, self._handle().value, about["feature_names"], threads)
        if not isinstance(data, Dataset):
            # The shortest way for what needs no conversion; the general one gives the same.
            ready = type(data) is np.ndarray and data.dtype is F32 and data.ndim == 2 and data.flags.c_contiguous
            if not ready or about["reader"] is not None or missing == missing:
                data = self._read(data, missing, unseen_categories)
            if kind <= _MARGIN and about["booster"] != "gblinear" and not _table.is_sparse(data):
                return self._predict_rows(about, data, kind, iteration_range, threads)
            data = Dataset(_table.Table(data))
        return self._predict_dataset(data, kind, iteration_range, threads)

    def _read(self, data, missing, unseen):
        """The features as the model wants them."""
        about = self._info
        names, own = about["feature_names"], _table.names_of(data)
        if names and own and names != own:
            wrong = next((f"{a!r} where the model has {b!r}" for a, b in zip(own, names) if a != b), f"{len(own)} instead of {len(names)}")
            raise ValueError(f"the features differ from those in training: {wrong}")
        table = _table.read(data, missing) if about["reader"] is None else about["reader"].read(data, missing, unseen)
        types = about["feature_types"]
        for i in table.labels:
            if i >= len(types) or types[i] != "c":
                raise ValueError(f"feature {table.names[i] if table.names else i} holds categories, but it was not categorical in training")
        return table.values

    def _predict_rows(self, about, x, kind, rounds, threads):
        rows, features = x.shape
        if features != about["features"]:
            raise ValueError(f"the data has {features} features, the model {about['features']}")
        outputs = about["outputs"]
        out = np.empty(rows if outputs == 1 else (rows, outputs), F32)
        if rows:
            predictor = self._predictors.get(tuple(rounds)) or self._predictors.setdefault(tuple(rounds), self._new_predictor(*rounds))
            # The function for one row is the fastest, but has no message for a failure.
            if rows > 1 or not lib.orge_predictor_row(predictor.value, x.ctypes.data, features, kind, out.ctypes.data, outputs):
                call("predictor_batch", predictor.value, x.ctypes.data, x.size, kind, threads, out.ctypes.data, out.size)
        return out.argmax(axis=1).astype(F32) if kind == _VALUE and about["objective"] == "multi:softmax" and outputs > 1 else out

    def _new_predictor(self, first, last):
        count = self.num_boosted_rounds()
        if not 0 <= first <= last <= count and not (last == 0 <= first <= count):
            raise ValueError(f"invalid iteration_range ({first}, {last}): the model has {count} rounds")
        model = self._handle() if first == 0 and last in (0, count) else self[first : last or None]._model
        return Handle("predictor", call("predictor_new", model.value))

    def _predict_dataset(self, data, kind, rounds, threads):
        about, model = self._info, self._handle()
        rows, features, outputs = data.num_row(), about["features"], about["outputs"]
        shape = {
            _VALUE: (outputs,), _MARGIN: (outputs,), _CONTRIBS: (outputs, features + 1), _APPROX_CONTRIBS: (outputs, features + 1),
            _INTERACTIONS: (outputs, features + 1, features + 1), _LEAVES: (max(1, about["trees"]),),
        }[kind]
        out = np.empty(rows * math.prod(shape), F32)
        if not rows:
            return out.reshape(0, *shape[outputs == 1 and kind != _LEAVES :])
        with data._handle.lock:
            size = call("model_predict_on", model.value, data._handle.value, kind, *rounds, threads, *array(out, F32))
        if kind == _LEAVES:
            return out[:size].reshape(rows, -1)
        if size == rows:
            return out[:size]
        return out.reshape(rows, *(shape[1:] if outputs == 1 else shape))

    # ---- Files and copies ----

    def save_raw(self, raw_format: str = "ubj") -> bytes:
        """The model as bytes: "ubj" and "json" are XGBoost's formats, "orge" also holds target statistics."""
        if raw_format not in _FORMATS:
            raise ValueError(f"unknown format {raw_format!r}: use ubj, json or orge")
        handle = self._handle()
        data = read_bytes(lambda out, size: lib.orge_model_save(handle.value, _FORMATS[raw_format], out, size))
        if not data:
            raise OrgeError("XGBoost's formats cannot hold this model's target statistics: save it as `.orge`, or use the format \"orge\"")
        return data

    def save_model(self, fname: str | os.PathLike) -> None:
        """Saves the model. The name decides the format: `.json`, `.orge`, otherwise XGBoost's UBJSON."""
        name = os.fspath(fname)
        data = self.save_raw("json" if name.endswith(".json") else "orge" if name.endswith(".orge") else "ubj")
        with open(name, "wb") as f:
            f.write(data)

    def load_model(self, fname: ModelFile) -> None:
        """Loads a model from a path or from bytes: orge's format, or XGBoost's JSON or UBJSON."""
        if isinstance(fname, (bytes, bytearray, memoryview)):
            data = bytes(fname)
        else:
            with open(fname, "rb") as f:
                data = f.read()
        self._training, self._changes = None, {}
        self._set_model(Handle("model", call("model_load", data, len(data))))

    def __getstate__(self):
        trained = self._model is not None or self._training is not None
        return {"params": self._params, "model": self.save_raw("orge") if trained else None}

    def __setstate__(self, state):
        self.__init__(state["params"], state["model"])

    def copy(self) -> Booster:
        """An independent copy."""
        out = object.__new__(type(self))
        out.__setstate__(self.__getstate__())
        return out

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, _memo):
        return self.copy()

    def __getitem__(self, rounds: int | slice) -> Booster:
        count = self.num_boosted_rounds()
        if not isinstance(rounds, slice):
            i = operator.index(rounds)
            if not -count <= i < count:
                raise IndexError(f"there is no round {i}: the model has {count}")
            rounds = slice(i % count, i % count + 1)
        first, last, step = rounds.indices(count)
        if step < 1 or first >= last:
            raise ValueError("a slice of a model must go forward and hold at least one round")
        out, handle = Booster(self._params), self._handle()
        out._set_model(Handle("model", call("model_slice", handle.value, first, last, step)))
        return out

    @classmethod
    def _average(cls, params, models):
        """One model that predicts the mean of the margins of `models`."""
        out, handles = cls(params), [m._handle() for m in models]
        numbers = np.array([h.value for h in handles], np.uint64)
        out._set_model(Handle("model", call("model_average", *array(numbers, np.uint64))))
        return out

    # ---- Inspection ----

    def num_boosted_rounds(self) -> int:
        """The number of rounds."""
        return self._info["rounds"]

    def num_features(self) -> int:
        """The number of features."""
        return self._info["features"]

    @property
    def feature_names(self) -> list[str] | None:
        """The names of the features, or None."""
        return self._info["feature_names"] or None

    @property
    def feature_types(self) -> list[str] | None:
        """XGBoost's types of the features, or None."""
        return self._info["feature_types"] or None

    def get_categories(self) -> dict[str | int, list]:
        """The categories of each categorical feature that came with labels, by the feature's name or position."""
        names = self.feature_names
        return {names[i] if names else i: list(c) for i, c in enumerate(self._info["categories"]) if c is not None}

    def attributes(self) -> dict[str, str]:
        """All attributes: texts that are saved with the model."""
        return dict(self._info["attributes"])

    def attr(self, key: str) -> str | None:
        """One attribute, or None."""
        return self._changes[key] if key in self._changes else self._info["attributes"].get(key)

    def set_attr(self, **values: Any) -> None:
        """Sets attributes; None removes one."""
        for name, value in values.items():
            value = None if value is None else str(value)
            if self._training is not None:
                self._changes[name] = value
            if self._model is not None:
                self._store_attribute(name, value)

    def _store_attribute(self, name, value):
        key, text, handle = name.encode(), (value or "").encode(), self._model
        call("model_set_attribute", handle.value, key, len(key), text, len(text), value is not None)
        self._about = None

    @property
    def best_iteration(self) -> int:
        """The best round found by early stopping."""
        return int(self._best("best_iteration"))

    @property
    def best_score(self) -> float:
        """The score of the best round."""
        return float(self._best("best_score"))

    def _best(self, key):
        value = self.attr(key)
        if value is None:
            raise AttributeError(f"`{key}` is only defined when early stopping is used")
        return value

    def get_dump(self, fmap: str | os.PathLike = "", with_stats: bool = False, dump_format: str = "text") -> list[str]:
        """Each tree as text, in XGBoost's format: "text", "json" or "dot". `fmap` is the path of a feature map."""
        names = b""
        if fmap:
            with open(fmap, "rb") as f:
                names = f.read()
        kind, error, handle = dump_format.encode(), ctypes.create_string_buffer(1000), self._handle()
        data = read_bytes(lambda out, size: lib.orge_model_dump(
            handle.value, kind, len(kind), with_stats, names, len(names), out, size, error, len(error)))
        if not data:
            raise OrgeError(message(error))
        return json.loads(data)

    def dump_model(self, fout: str | os.PathLike, fmap: str | os.PathLike = "", with_stats: bool = False, dump_format: str = "text") -> None:
        """Writes all trees to a text file."""
        trees = self.get_dump(fmap, with_stats, dump_format)
        text = "[\n" + ",\n".join(trees) + "\n]" if dump_format == "json" else "".join(f"booster[{i}]:\n{t}" for i, t in enumerate(trees))
        with open(fout, "w", encoding="utf-8") as f:
            f.write(text)

    def report(self, data: Any, out: str | os.PathLike | None = None, *, rows: int = 2000, show: Sequence[int] = (), title: str = "Model report",
               missing: float | None = math.nan, unseen_categories: str | None = None, nthread: int | None = None) -> str | None:
        """Explains the model on one page of HTML: what matters, the effect of every feature, what pairs of features do together, and how
        single predictions come about. Writes the page to the file `out`, or returns it.

        data: as for `predict`, best with rows that were not used for training. With a `Dataset` that has a label, the page shows the largest error too.
        rows: how many rows to explain; they are spread over the data.
        show: rows, counted from 0, whose predictions the page shows besides the highest, the lowest and a typical one.

        For a model of `train_folds`, the page also shows how far the models of the folds disagree. It needs no network and no other files.
        It contains values of the explained rows, so share it only with people who may see the data.
        """
        if rows < 1 or any(r < 0 for r in show):
            raise ValueError("rows must be positive, and show must name rows counted from 0")
        threads = _params.threads(self._params) if nthread is None else max(0, nthread)
        if is_path(data):
            if unseen_categories is not None or missing is not None and missing == missing:
                raise ValueError("missing and unseen_categories do not work with files")
            data = of_file(data, self._handle().value, self._info["feature_names"], threads)
        elif not isinstance(data, Dataset):
            data = Dataset(_table.Table(self._read(data, missing, unseen_categories)))
        model, numbers, text = self._handle(), np.array(list(show), np.uint64), title.encode()

        def write(buffer, size):
            with data._handle.lock:
                return call("model_report", model.value, data._handle.value, rows, *array(numbers, np.uint64), text, len(text), threads, buffer, size)

        page = read_bytes(write, 1 << 23).decode()
        if out is None:
            return page
        with open(out, "w", encoding="utf-8") as f:
            f.write(page)
        return None

    def get_score(self, importance_type: str = "weight") -> dict[str, float | list[float]]:
        """The importance of each feature that is used, by name: "weight", "gain", "cover", "total_gain" or "total_cover".
        A linear model has only weights, one per output."""
        values, names = self._importance(importance_type), self.feature_names
        used = {names[i] if names else f"f{i}": v.tolist() for i, v in enumerate(values) if not np.isnan(v).all()}
        return {k: v[0] if len(v) == 1 else v for k, v in used.items()}

    def _importance(self, kind):
        """Features x outputs for a linear model, otherwise features x 1."""
        handle, kind = self._handle(), kind.encode()
        out = np.empty(self.num_features() * self._info["outputs"], F32)
        size = call("model_importance", handle.value, kind, len(kind), *array(out, F32))
        return out[:size].reshape(self.num_features(), -1)


class Training:
    """A run inside orge, with the evaluation sets that are watched."""

    def __init__(self, params, data, model, watched, rounds, best):
        text = _params.text(params, data.feature_names)
        self.data = data
        with data._handle.lock:
            self._handle = Handle("trainer", call("trainer_new", text, len(text), data._handle.value, model.value if model else 0))
        lib.orge_trainer_plan(self._handle.value, rounds, best)
        self._watches = {id(d): (Handle("watch", self._call("watch_new", d)), d) for d in watched if d is not data}
        self.metrics = read_bytes(lambda out, size: lib.orge_trainer_metrics(self._handle.value, out, size)).decode().split()

    def _call(self, name, data, *arguments):
        with self._handle.lock, data._handle.lock:
            return call(name, self._handle.value, data._handle.value, *arguments)

    def _watch(self, data):
        return 0 if data is self.data else self._watches[id(data)][0].value

    def update(self, pairs=np.empty(0, F32)):
        self._call("trainer_update", self.data, *array(pairs, F32))

    def set_learning_rate(self, rate):
        with self._handle.lock:
            call("trainer_set_learning_rate", self._handle.value, rate)

    def model(self):
        with self._handle.lock:
            return Handle("model", call("trainer_model", self._handle.value))

    def scores(self, data):
        """The value of each metric on one dataset."""
        out = np.empty(len(self.metrics))
        with self._handle.lock, data._handle.lock:
            try:
                call("trainer_score", self._handle.value, self._watch(data), data._handle.value, *array(out, np.float64))
            except OrgeError as e:
                unseen = re.match(r"feature (\d+) has the category `(.*)`, which was not in the training data", str(e), re.DOTALL)
                if unseen is None:
                    raise
                names = self.data.feature_names
                raise _table.unseen_error(names[int(unseen[1])] if names else int(unseen[1]), unseen[2]) from None
        return out.tolist()

    def predictions(self, data=None, margin=False):
        """The current predictions for the training data, or for a watched dataset as of its last evaluation."""
        watch = 0 if data is None else self._watch(data)
        with self._handle.lock:
            out = np.empty(lib.orge_trainer_predictions(self._handle.value, watch, True, None, 0), F32)
            size = lib.orge_trainer_predictions(self._handle.value, watch, margin, *array(out, F32))
        rows = (data or self.data).num_row()
        return out[:size] if size == rows else out[:size].reshape(rows, -1)
