"""Models as files and copies, threads, forks, interrupts, damaged input and memory."""

import copy
import multiprocessing
import os
import pathlib
import pickle
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import orge

T = {"nthread": 2}


@pytest.fixture(scope="module")
def trained(data):
    return orge.train({**T, "objective": "binary:logistic"}, orge.Dataset(data["X"], data["binary"], feature_names=list("abcdef")), 20)


def test_copies(data, trained, tmp_path):
    X, want = data["X"], trained.predict(data["X"])
    for c in (pickle.loads(pickle.dumps(trained)), copy.copy(trained), copy.deepcopy(trained), trained.copy(), trained[:], trained[0:20]):
        assert np.array_equal(c.predict(X), want) and c.feature_names == list("abcdef") and c._params == trained._params
    for name in ("m.json", "m.ubj", "m.orge", "m.model"):
        trained.save_model(tmp_path / name)
        assert orge.Booster(model_file=str(tmp_path / name)).save_raw() == trained.save_raw()
    for form in ("ubj", "json", "orge"):
        assert np.array_equal(orge.Booster(model_file=trained.save_raw(form)).predict(X), want)
    assert pickle.loads(pickle.dumps(orge.Booster({"eta": 1})))._params == [("eta", 1)]
    parts = trained[:5].predict(X, output_margin=True), trained[4], trained[::2]
    assert np.array_equal(parts[0], trained.predict(X, output_margin=True, iteration_range=(0, 5)))
    assert parts[1].num_boosted_rounds() == 1 and parts[2].num_boosted_rounds() == 10 and len(list(trained)) == 20


def test_attributes(trained):
    b = trained.copy()
    b.set_attr(note="größe", n=3)
    assert b.attr("note") == "größe" and orge.Booster(model_file=b.save_raw()).attributes() == {"note": "größe", "n": "3"}
    b.set_attr(note=None)
    assert b.attr("note") is None and b.attributes() == {"n": "3"} and trained.attributes() == {}
    with pytest.raises(AttributeError):
        b.best_iteration
    with pytest.raises(orge.OrgeError, match="not been trained"):
        orge.Booster().predict(np.zeros((1, 1)))


def test_step_by_step(data):
    X, y = data["X"], data["binary"]
    params, d = {**T, "objective": "binary:logistic", "subsample": 0.5}, orge.Dataset(X, y)
    b = orge.Booster(params)
    for i in range(6):
        b.update(d)
        assert b.num_boosted_rounds() == i + 1
    whole = orge.train(params, d, 6)
    assert b.save_raw() == whole.save_raw()
    b.set_param("eta", 0.0)
    b.update(d)
    np.testing.assert_allclose(b.predict(X), whole.predict(X), atol=1e-7)
    b.set_param({"max_depth": 1, "eta": 0.3})
    b.update(d)
    assert b.num_boosted_rounds() == 8 and b.get_dump()[-1].count("\n") == 3


def test_callbacks(data, tmp_path):
    X, y = data["X"], data["real"]
    a, b = orge.Dataset(X[:2000], y[:2000]), orge.Dataset(X[2000:], y[2000:])
    calls = []

    class Mine(orge.callback.TrainingCallback):
        def before_iteration(self, model, epoch, evals_log):
            calls.append(("before", epoch))

        def after_iteration(self, model, epoch, evals_log):
            calls.append(("after", len(evals_log["valid"]["rmse"]), model.num_boosted_rounds()))
            return epoch == 4

    m = orge.train(T, a, 50, evals=[(b, "valid")], verbose_eval=False, callbacks=[Mine(), orge.callback.TrainingCheckPoint(tmp_path, interval=2)])
    assert m.num_boosted_rounds() == 5 and calls[:2] == [("before", 0), ("after", 1, 1)] and len(calls) == 10
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_1.ubj", "model_3.ubj"]
    assert orge.Booster(model_file=tmp_path / "model_3.ubj").save_raw() == m[:4].save_raw()
    rates = orge.train(T, a, 3, callbacks=[orge.callback.LearningRateScheduler([0.3, 0.1, 0.0])])
    np.testing.assert_allclose(rates.predict(X), rates[:2].predict(X), atol=1e-7)
    best = orge.train({**T, "eta": 1}, a, 50, evals=[(b, "valid")], verbose_eval=False, callbacks=[orge.callback.EarlyStopping(rounds=3, save_best=True)])
    assert best.num_boosted_rounds() == best.best_iteration + 1
    with pytest.raises(ValueError, match="evaluation set"):
        orge.train(T, a, 3, early_stopping_rounds=2)


def test_printing(data, capsys):
    a = orge.Dataset(data["X"], data["real"])
    orge.train({**T, "eta": 0.3}, a, 5, evals=[(a, "t")], verbose_eval=3)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in lines] == ["[0]", "[3]", "[4]"] and lines[0].split("\t")[1].startswith("t-rmse:")


def test_threads(data, trained):
    """Many threads predict with one model and train on one dataset, and get what one thread gets."""
    X, want, d = data["X"], trained.predict(data["X"]), orge.Dataset(data["X"], data["real"])
    model, wrong = orge.train({"nthread": 1}, d, 5).save_raw(), []

    def work(k):
        for i in range(k, 1500, 8):
            if trained.predict(X[i : i + 1])[0] != want[i]:
                wrong.append(i)
        for _ in range(5):
            if not np.array_equal(trained.predict(X), want) or not np.array_equal(trained.predict(X, pred_contribs=True).shape, (3000, 7)):
                wrong.append("batch")
            if not np.array_equal(trained.predict(X, iteration_range=(0, 3)), trained[:3].predict(X)):
                wrong.append("range")
        if orge.train({"nthread": 1}, d, 5).save_raw() != model:
            wrong.append("training")

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not wrong


def test_other_threads_run_during_training(rng):
    """Training releases the interpreter lock: another thread gets on meanwhile."""
    X = rng.normal(size=(200000, 20)).astype("f4")
    d, ticks, done = orge.Dataset(X, X[:, 0]), [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    t = threading.Thread(target=tick)
    t.start()
    b = orge.Booster({"nthread": 1, "max_depth": 10})
    begin = time.perf_counter()
    b.update(d)
    end = time.perf_counter()
    done.set()
    t.join()
    during = [x for x in ticks if begin < x < end]
    assert end - begin > 0.05 and len(during) > (end - begin) * 100


def _forked(trained, X, y, pipe):
    b = orge.train({"nthread": 3}, orge.Dataset(X, y), 5)
    pipe.send((trained.predict(X), trained.predict(X[:1]), b.predict(X)))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork(data, trained):
    X, y = data["X"], data["real"]
    want = trained.predict(X), trained.predict(X[:1]), orge.train({}, orge.Dataset(X, y), 5).predict(X)
    context = multiprocessing.get_context("fork")
    for _ in range(3):
        a, b = context.Pipe()
        child = context.Process(target=_forked, args=(trained, X, y, b))
        child.start()
        assert a.poll(60), "the child hangs"
        assert all(np.array_equal(p, q) for p, q in zip(a.recv(), want))
        child.join(10)
        assert child.exitcode == 0
    assert np.array_equal(trained.predict(X), want[0])


def test_interrupt():
    """Ctrl-C ends training between two rounds, and the process lives on."""
    code = """
import numpy as np, orge
X = np.random.RandomState(0).normal(size=(50000, 20)).astype("f4")
d = orge.Dataset(X, X[:, 0])
class Say(orge.callback.TrainingCallback):
    def after_iteration(self, model, epoch, log):
        if epoch == 3: print("ready", flush=True)
try: orge.train({"nthread": 2}, d, 10**6, callbacks=[Say()])
except KeyboardInterrupt: print("stopped", len(orge.train({"nthread": 2}, d, 3).predict(X)), flush=True)
"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "ready\n"
    p.send_signal(signal.SIGINT)
    out, _ = p.communicate(timeout=30)
    assert out == "stopped 50000\n" and p.returncode == 0


def test_damaged_models(trained, rng):
    raw = {form: trained.save_raw(form) for form in ("ubj", "json", "orge")}
    for form, good in raw.items():
        for bad in (b"", b"{", b"nonsense", good[: len(good) // 2], good[:-1], good[1:]):
            with pytest.raises(orge.OrgeError):
                orge.Booster(model_file=bad)
        for _ in range(300):  # Loads or raises, and what loads can predict.
            hurt = bytearray(good)
            for at in rng.randint(0, len(hurt), 3):
                hurt[at] = rng.randint(256)
            try:
                b = orge.Booster(model_file=hurt)
                b.predict(np.zeros((9, b.num_features()), "f4")) if b.num_features() < 1000 else None
            except (orge.OrgeError, ValueError, MemoryError):
                pass
    with pytest.raises(FileNotFoundError):
        orge.Booster(model_file="/does/not/exist")


def _resident():
    return int(pathlib.Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory(data):
    X, y = data["X"], data["binary"]

    def once():
        d = orge.Dataset(X, y)
        b = orge.train({"nthread": 2, "objective": "binary:logistic"}, d, 5, evals=[(d, "t"), (orge.Dataset(X, y), "e")], verbose_eval=False)
        b.predict(X), b.predict(X, pred_contribs=True), b.get_dump(), b[:2], pickle.loads(pickle.dumps(b))
        try:
            orge.train({"nope": 1}, d)
        except ValueError:
            pass

    for _ in range(50):
        once()
    before = _resident()
    for _ in range(300):
        once()
    assert _resident() - before < 8  # MB; one dataset alone has 0.07 MB, so 300 lost ones would show.
